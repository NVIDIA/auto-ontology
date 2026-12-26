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
from collections.abc import Sequence
from typing import Any

import pandas as pd

from auto_ontology.catalog.constants import Labels
from auto_ontology.catalog.store.rows import resolve_id, upsert_row
from auto_ontology.conversations.embedding_rows import ConversationEmbeddingRowsOp
from auto_ontology.conversations.model import Conversation, Turn
from auto_ontology.dal.session import write_transaction
from auto_ontology.utils import get_embed_params
from auto_ontology.utils.embedding import batch_embed_chunks
from auto_ontology.vdb import get_conversation_vdb
from auto_ontology.vdb.records import to_vdb_records

logger = logging.getLogger(__name__)

__all__ = ["ingest_conversation", "only_adds_turns", "run_conversation_ingest"]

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
        # longer has. Turns only appended leave every note true. Notes found
        # where no turn is stored are a deleted transcript's.
        if not _only_adds(before, _as_stored(rows)):
            _delete_notes(database_id, conversation.conversation_id)

    # After the commit: a rolled-back write still has these turns, and their
    # vectors with them.
    if removed:
        _forget_turn_vectors(database_name=database_name, turn_ids=removed)
    return pd.DataFrame(rows, columns=TURN_COLUMNS)


_COMPARED = ("turn_index", "session_index", "question", "answer", "time_anchor")


def _as_stored(rows: Sequence[dict[str, Any]]) -> dict[int, tuple[object, ...]]:
    return {row["turn_index"]: tuple(row[c] for c in _COMPARED) for row in rows}


def _only_adds(
    before: dict[int, tuple[object, ...]], after: dict[int, tuple[object, ...]]
) -> bool:
    """Whether *after* is *before*, unchanged, with any new turns past its last.

    Past its last, not only absent from it: a turn put between two stored ones
    leaves both as they were and still changes the stretch a note covers.
    ``False`` when *before* is empty: nothing says what was built on it.
    """
    last = max(before, default=-1)
    return (
        bool(before)
        and all(after.get(index) == turn for index, turn in before.items())
        and all(index in before or index > last for index in after)
    )


def only_adds_turns(
    database_name: str, conversation_id: str, turns: Sequence[Turn]
) -> bool:
    """Whether writing *turns* would leave every stored turn as it is.

    What was built on the stored turns then still cites the right ones, and is
    only behind. An exact replay adds none and counts. ``False`` for a
    transcript with no stored turns.
    """
    database_id = resolve_id(Labels.DB, {"name": database_name})
    if database_id is None:
        return False
    before = _stored_turns(database_id, conversation_id)
    after = _as_stored(
        [
            {
                "turn_index": turn.index,
                "session_index": turn.session_index,
                "question": turn.question,
                "answer": turn.answer,
                "time_anchor": turn.time_anchor,
            }
            for turn in turns
        ]
    )
    return _only_adds(before, after)


def _stored_turns(
    database_id: str, conversation_id: str
) -> dict[int, tuple[object, ...]]:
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
    """Delete the conversation's notes, in the transaction that changes its turns.

    The database row is locked first, as storing notes locks it: notes being
    stored on the old turns are then either in place to be deleted here, or
    checked against the turns once these are committed.
    """
    from sqlalchemy import delete, select

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    d, database = s.conversation_digest, s.catalog_database
    # The lock inserting a turn takes, so an edit waits for no more than that.
    store().query_read(
        select(database.c.id)
        .where(database.c.id == database_id)
        .with_for_update(read=True, key_share=True)
    )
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


def _indexable_turn_ids(database_name: str, conversation_id: str) -> list[str]:
    """The ids of the conversation's stored turns that have something said.

    The turns that should have a vector, whichever run wrote them last. A turn
    the embed endpoint refused is one of them; an emptied turn is not. Blank is
    decided in Python, by the helper :class:`ConversationEmbeddingRowsOp` uses,
    so the prune and the embedder cannot disagree on what is whitespace.
    """
    from sqlalchemy import select

    from auto_ontology.conversations.embedding_rows import _as_text
    from auto_ontology.dal import schema as s
    from auto_ontology.dal.session import store

    turn, database = s.conversation, s.catalog_database
    rows = store().query_read(
        select(turn.c.id, turn.c.question, turn.c.answer)
        .select_from(turn.join(database, database.c.id == turn.c.database_id))
        .where(
            database.c.name == database_name,
            turn.c.conversation_id == conversation_id,
        )
        .order_by(turn.c.turn_index)
    )
    return [
        str(row["id"])
        for row in rows
        if _as_text(row["question"]) or _as_text(row["answer"])
    ]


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
    vectors, once every chunk is written: those whose id is not one of its
    current, non-empty turns. A turn the embed endpoint refused is still one,
    so it keeps its previous vector (#967). The other conversations sharing the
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

    if reset and vdb is not None:
        # After the writes, and only of ids that are not current turns. Clearing
        # the conversation before writing dropped the previous vector of any
        # turn the endpoint refused, and left nothing if a write failed in
        # between (#967). A dead endpoint writes nothing and so deletes nothing,
        # leaving retrieval the previous run rather than an empty index.
        #
        # The ids kept are read from the store now, not taken from this run's
        # transcript: an attempt that outlived its lease and was replaced by a
        # longer upload would otherwise delete the newer turns' vectors.
        #
        # Best effort: every turn is indexed by now, so a failed prune leaves
        # stale vectors for the next reset to clear rather than failing an
        # upload whose transcript is already searchable.
        conversation_id = str(conversation.conversation_id)
        try:
            vdb.delete_by_conversation(
                database_name,
                conversation_id,
                keep_ids=_indexable_turn_ids(database_name, conversation_id),
            )
        except Exception:
            logger.exception(
                "Could not prune the stale vectors of conversation %s "
                "(database %s); its turns are indexed, the next reset retries.",
                conversation_id,
                database_name,
            )

    logger.info(
        "Conversation ingestion finished for %s -- %d turn(s), "
        "%d embedding row(s) in %.1fs",
        conversation.conversation_id,
        len(turns_df),
        rows_written,
        time.monotonic() - started,
    )
    return rows_written
