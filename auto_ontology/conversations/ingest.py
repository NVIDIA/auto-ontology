# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The conversation write path -- the chat counterpart of tabular ingest.

Same three straight-line steps as
:func:`auto_ontology.ingestion_service.ingest.run_ingest`, against a different
source: the store write (:func:`ingest_conversation`), the embedding rows
(:class:`~auto_ontology.conversations.embedding_rows.ConversationEmbeddingRowsOp`),
and the embed (:func:`auto_ontology.utils.embedding.batch_embed_chunks`).

It takes a :class:`~auto_ontology.conversations.model.Conversation` rather than
a connector. Nothing about a transcript is introspectable the way a schema is
-- there are no tables to list, no types to read, no rows to sample -- so the
extraction half of the tabular path has no counterpart here and the caller
hands over the parsed turns directly.

**``database_name`` is the memory scope, not a database.** Conversational
memory is built per transcript: what the assistant may recall when answering
about one chat is that chat, and letting a vector search cross into another
user's history is a leak rather than a feature. Giving each conversation its
own ``database_name`` buys that isolation from machinery that already exists
-- pgvector rows are filtered by it, and ``delete_all_data`` is scoped to it.
Passing one name for several conversations is supported and pools them;
``conversation_id`` still keeps the transcripts apart on the rows.
"""

from __future__ import annotations

import logging
import time

import pandas as pd

from auto_ontology.catalog.constants import Labels
from auto_ontology.catalog.store.rows import upsert_row
from auto_ontology.conversations.embedding_rows import ConversationEmbeddingRowsOp
from auto_ontology.conversations.model import Conversation
from auto_ontology.dal.session import write_transaction
from auto_ontology.utils import get_embed_params
from auto_ontology.utils.embedding import batch_embed_chunks
from auto_ontology.vdb import get_conversation_vdb
from auto_ontology.vdb.records import to_vdb_records

logger = logging.getLogger(__name__)

__all__ = ["ingest_conversation", "run_conversation_ingest"]

#: Columns on the DataFrame :func:`ingest_conversation` returns. Named once so
#: the empty case has the same shape as the populated one -- a caller that
#: indexes a column should not have to care which it got.
TURN_COLUMNS = [
    "id",
    "conversation_id",
    "turn_index",
    "session_index",
    "question",
    "answer",
    "time_anchor",
]


def ingest_conversation(
    conversation: Conversation, *, database_name: str
) -> pd.DataFrame:
    """Write *conversation*'s turns to the store, return what landed.

    The returned DataFrame carries the id assigned to each turn, so the embed
    step can build its text without a round trip back to the store -- the same
    contract :func:`auto_ontology.catalog.ingest_catalog` has.

    Upserts rather than inserts, keyed on ``(conversation_id, turn_index)``
    within the database. Re-ingesting an edited transcript updates the turns
    in place; inserting would leave the previous run's rows behind, and a
    retrieval that returns both copies of an exchange looks exactly like a
    conversation in which it happened twice. Turns the new transcript no
    longer has are deleted, with their vectors.

    The whole transcript is written in one transaction. A half-written
    conversation is worse than none: the gap is invisible to retrieval, which
    returns the turns that made it and nothing to say others are missing.
    """
    if not conversation.turns:
        return pd.DataFrame(columns=TURN_COLUMNS)
    if not conversation.source:
        raise ValueError(
            f"Conversation {conversation.conversation_id!r} has no source; say "
            "which format it was read from (e.g. 'chat', 'slack')."
        )

    rows: list[dict[str, object]] = []
    with write_transaction():
        database_id = upsert_row(
            Labels.DB, {"name": database_name}, {"name": database_name}
        )
        before = _stored_turns(database_id, conversation.conversation_id)
        for turn in conversation.turns:
            match = {
                "conversation_id": conversation.conversation_id,
                "turn_index": turn.index,
            }
            values = {
                **match,
                "source": conversation.source,
                "session_index": turn.session_index,
                "question": turn.question,
                "answer": turn.answer,
                "time_anchor": turn.time_anchor,
            }
            turn_id = upsert_row(
                Labels.CONVERSATION,
                match,
                values,
                parent_id=database_id,
                # The text is the whole row. Without on_match an upsert of an
                # existing turn resolves its id and writes nothing, so an
                # edited transcript would report success and change nothing.
                on_match=values,
            )
            rows.append({"id": turn_id, **values})
        # The upsert only reaches turns the new transcript has. A shorter or
        # re-split one would otherwise leave the old tail behind, and retrieval
        # would answer from turns that are no longer in the conversation.
        removed = _delete_turns_not_in(
            database_id=database_id,
            conversation_id=conversation.conversation_id,
            keep=[turn.index for turn in conversation.turns],
        )
        # The notes cite turns by index and quote what they said, so notes on
        # a transcript whose stored turns changed would describe turns it no
        # longer has. Turns only appended leave every note true.
        after = _as_stored(rows)
        if any(after.get(index) != turn for index, turn in before.items()):
            _delete_notes(database_id, conversation.conversation_id)

    # After the commit: a rolled-back write still has these turns, and their
    # vectors with them.
    if removed:
        _forget_turn_vectors(database_name=database_name, turn_ids=removed)
    return pd.DataFrame(rows, columns=TURN_COLUMNS)


_COMPARED = ("turn_index", "session_index", "question", "answer", "time_anchor")


def _as_stored(rows: list[dict[str, object]]) -> dict[object, tuple[object, ...]]:
    return {row["turn_index"]: tuple(row[c] for c in _COMPARED) for row in rows}


def _stored_turns(
    database_id: str, conversation_id: str
) -> dict[object, tuple[object, ...]]:
    """The conversation's turns as stored, keyed by index, to tell an edit."""
    from sqlalchemy import select

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    c = s.conversation
    rows = store().query_read(
        select(*(c.c[name] for name in _COMPARED)).where(
            c.c.database_id == database_id, c.c.conversation_id == conversation_id
        )
    )
    return _as_stored([dict(row) for row in rows])


def _delete_notes(database_id: str, conversation_id: str) -> None:
    from sqlalchemy import delete

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    d = s.conversation_digest
    store().query_write(
        delete(d).where(
            d.c.database_id == database_id, d.c.conversation_id == conversation_id
        )
    )


def _delete_turns_not_in(
    *, database_id: str, conversation_id: str, keep: list[int]
) -> list[str]:
    """Delete the conversation's turns outside *keep*, returning their ids."""
    from sqlalchemy import and_, delete

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    rows = store().query_write(
        delete(s.conversation)
        .where(
            and_(
                s.conversation.c.database_id == database_id,
                s.conversation.c.conversation_id == conversation_id,
                s.conversation.c.turn_index.notin_(keep),
            )
        )
        .returning(s.conversation.c.id)
    )
    return [str(row["id"]) for row in rows]


def _forget_turn_vectors(*, database_name: str, turn_ids: list[str]) -> None:
    """Delete the vectors of removed turns, by id.

    By id rather than relying on a reset, because a ``database_name`` shared by
    several conversations is ingested with ``reset=False``.
    """
    try:
        vdb = get_conversation_vdb()
        for turn_id in turn_ids:
            vdb.delete_by_id(turn_id)
    except Exception:
        logger.exception(
            "Could not drop the vectors of %d removed turn(s) -- search may "
            "spend slots on them, but their text is read from Postgres by id "
            "and those rows are gone, so it cannot return them.",
            len(turn_ids),
        )
        return
    logger.info("Dropped %d removed turn(s) and their vectors.", len(turn_ids))


def run_conversation_ingest(
    conversation: Conversation,
    *,
    database_name: str,
    reset: bool = True,
) -> int:
    """Write, embed and index one conversation. Returns the rows written.

    A turn's vector is written under its turn's id, so a re-ingest replaces it
    rather than adding a copy. *reset* also clears this conversation's other
    vectors before the first write; the other conversations sharing the
    ``database_name`` keep theirs either way.
    """
    database_name = database_name.strip()
    if not database_name:
        raise ValueError("database_name is required: it is what scopes the memory")

    started = time.monotonic()
    logger.info(
        "Conversation ingestion started for %s (database %s)",
        conversation.conversation_id,
        database_name,
    )

    turns_df = ingest_conversation(conversation, database_name=database_name)
    embed_rows = ConversationEmbeddingRowsOp(database_name=database_name)(turns_df)

    vdb = None
    rows_written = 0
    if reset:
        # Collect all embedded chunks before deciding whether to clear the
        # conversation's existing vectors. If any chunk had refused rows,
        # skip delete_by_conversation so refused turns retain their previous
        # vectors while embedded turns are still updated via upsert.
        record_batches: list[list[list[dict]]] = []
        had_refusal = False
        for chunk in batch_embed_chunks(
            embed_rows, get_embed_params(), label=database_name
        ):
            records = to_vdb_records(chunk)
            if sum(len(batch) for batch in records) < len(chunk):
                had_refusal = True
            if records:
                record_batches.append(records)

        if record_batches:
            vdb = get_conversation_vdb()
            if not had_refusal:
                vdb.delete_by_conversation(
                    database_name, str(conversation.conversation_id)
                )
            else:
                logger.warning(
                    "Conversation %s had unembedded turn(s); skipping full "
                    "vector reset to preserve previous vectors.",
                    conversation.conversation_id,
                )
            for records in record_batches:
                rows_written += vdb.run(records, upsert=True)
    else:
        for chunk in batch_embed_chunks(
            embed_rows, get_embed_params(), label=database_name
        ):
            records = to_vdb_records(chunk)
            if not records:
                # Every row in the chunk came back without an embedding. Already
                # logged as a warning by the embed step; nothing to write.
                continue
            if vdb is None:
                vdb = get_conversation_vdb()
            rows_written += vdb.run(records, upsert=True)

    logger.info(
        "Conversation ingestion finished for %s -- %d turn(s), "
        "%d embedding row(s) in %.1fs",
        conversation.conversation_id,
        len(turns_df),
        rows_written,
        time.monotonic() - started,
    )
    return rows_written
