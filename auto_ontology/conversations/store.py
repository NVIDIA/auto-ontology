# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reads over the ``conversation`` table.

The vector store holds a copy of each turn's text, but it is the *embedding*
text -- a header plus the pair, shaped for a similarity match. The rows here
are the transcript as it was said, and that is what should reach a model.
Reading them back also means retrieval can return a turn nobody searched for:
a neighbour pulled in to give a hit its context has no vector of its own to
come from.

**``database_name`` of ``None`` reads every memory.** Transcript ids are only
unique within one memory -- two uploads of ``notes.json`` under different
scopes are both ``notes`` -- so a read across memories names each transcript
:func:`transcript_id` style, ``<memory>/<conversation_id>`` with the memory's
name escaped, and takes spans in the same form. Everything keyed by ``(conversation_id, turn_index)`` then
stays unique without learning about memories at all.

**Every read is one owner's.** A transcript belongs to whoever its upload row
names in ``uploaded_by`` -- the admin who uploaded the file, or the user whose
app chat it is -- and a read returns only *owner*'s transcripts. A Slack
channel's is the exception: it belongs to the channel's members who are app
users (``slack_channel_reader``), not to whoever chose it. ``None`` owns
nothing, so a read for no one returns nothing rather than everyone's memory;
:data:`EVERYONE` is for the code that writes memory and reads it back, never
for a question being answered.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

from sqlalchemy import (
    ColumnElement,
    Select,
    Table,
    and_,
    exists,
    false,
    func,
    literal_column,
    or_,
    select,
    true,
)

from auto_ontology.conversations.sources.slack_api import SLACK_PREFIX
from auto_ontology.dal import schema as s
from auto_ontology.dal.schema import ConversationOrigin
from auto_ontology.dal.session import store
from auto_ontology.infra.feature_flags import (
    SLACK_CONVERSATION_ENABLED_KEY,
    is_memory_source_enabled,
)

__all__ = [
    "EVERYONE",
    "MEMORY_SEPARATOR",
    "Memory",
    "Owner",
    "SLACK_MEMORY",
    "fetch_turns",
    "in_memory",
    "is_one_memory",
    "matches_transcript",
    "memory_label",
    "owned_by",
    "owned_transcripts",
    "split_transcript_id",
    "transcript_column",
    "transcript_id",
    "turn_anchors",
    "turn_versions",
    "turn_count",
]


class _Everyone:
    def __repr__(self) -> str:
        return "EVERYONE"


#: Reads every owner's transcripts: for a graph build reading back the
#: transcript it is building, never for a question being answered.
EVERYONE: Final = _Everyone()

#: Whose transcripts a read returns: a user id, :data:`EVERYONE`, or ``None``
#: for no one's.
Owner = str | _Everyone | None

#: Which memories a read covers: one by name, several, or ``None`` for every
#: one. A read of several names its transcripts as a read of every one does.
Memory = str | tuple[str, ...] | None

#: Between a memory's name and a transcript id, in a read across memories.
MEMORY_SEPARATOR = "/"

#: The memory every chosen Slack channel is learned into. Searched beside the
#: chosen database while learning from Slack is on, and read only by the
#: members of the channel a transcript came from.
SLACK_MEMORY = "slack"

# Escaped in the memory's name, so the first separator in a qualified id is
# always the one between the two parts; "%" first, or "%2F" would not round-trip.
_ESCAPES = (("%", "%25"), (MEMORY_SEPARATOR, "%2F"))


def transcript_id(database_name: str, conversation_id: str) -> str:
    """How a read across every memory names *conversation_id* of *database_name*."""
    for raw, escaped in _ESCAPES:
        database_name = database_name.replace(raw, escaped)
    return f"{database_name}{MEMORY_SEPARATOR}{conversation_id}"


def split_transcript_id(qualified: str) -> tuple[str, str] | None:
    """``(database_name, conversation_id)`` of a :func:`transcript_id`, if it is one."""
    database_name, separator, conversation_id = qualified.partition(MEMORY_SEPARATOR)
    if not separator:
        return None
    for raw, escaped in reversed(_ESCAPES):
        database_name = database_name.replace(escaped, raw)
    return database_name, conversation_id


def is_one_memory(database_name: Memory) -> bool:
    """Whether a read of *database_name* is of one memory, naming ids unqualified."""
    return isinstance(database_name, str)


def memory_label(database_name: Memory) -> str:
    """*database_name* as one string: the memory's name, or several joined."""
    if database_name is None:
        return ""
    if isinstance(database_name, str):
        return database_name
    return ",".join(database_name)


def transcript_column(
    database_name: Memory, conversation_id: ColumnElement[Any]
) -> ColumnElement[Any]:
    """*conversation_id* as a read scoped by *database_name* names it.

    The stored id inside one memory; across several or every memory, prefixed
    with the memory's name as :func:`transcript_id` writes it. The query must
    join ``catalog_database`` for the second.
    """
    if is_one_memory(database_name):
        return conversation_id
    name: ColumnElement[Any] = s.catalog_database.c.name
    for raw, escaped in _ESCAPES:
        name = func.replace(name, raw, escaped)
    return name + MEMORY_SEPARATOR + conversation_id


def matches_transcript(
    database_name: Memory, conversation_id: ColumnElement[Any], named: str
) -> ColumnElement[bool]:
    """Whether a row is the transcript *named* as :func:`transcript_column` names it.

    Matched on the stored columns rather than the qualified expression, which
    no index covers. The query must join ``catalog_database``.
    """
    if is_one_memory(database_name):
        return conversation_id == named
    parts = split_transcript_id(named)
    if parts is None:
        return false()
    return and_(s.catalog_database.c.name == parts[0], conversation_id == parts[1])


def in_memory(query: Select[Any], database_name: Memory) -> Select[Any]:
    """*query* limited to *database_name*'s memories, or left across all of them."""
    if database_name is None:
        return query
    if isinstance(database_name, str):
        return query.where(s.catalog_database.c.name == database_name)
    return query.where(s.catalog_database.c.name.in_(list(database_name)))


def owned_by(owner: Owner, table: Table) -> ColumnElement[bool]:
    """Whether a row of *table* is in one of *owner*'s transcripts.

    *table* is any table keyed by ``database_id`` and ``conversation_id``. A
    transcript with no upload row, such as one ingested outside the app, is
    no one's.
    """
    if isinstance(owner, _Everyone):
        return true()
    if not owner:
        return false()
    upload = s.conversation_upload
    return exists(
        select(upload.c.id).where(
            upload.c.database_id == table.c.database_id,
            upload.c.conversation_id == table.c.conversation_id,
            _reads(owner),
        )
    )


def _reads(owner: str) -> ColumnElement[bool]:
    """Whether *owner* may read the transcript of a ``conversation_upload`` row.

    A Slack channel's is read by the channel's readers, its members as of the
    last sync, and not by whoever chose the channel unless they are one, and
    by nobody while learning from Slack is off, whatever memory is searched.
    Any other is read by its uploader.
    """
    upload = s.conversation_upload
    slack = upload.c.origin == ConversationOrigin.SLACK.value
    mine = and_(~slack, upload.c.uploaded_by == owner)
    if not is_memory_source_enabled(SLACK_CONVERSATION_ENABLED_KEY):
        return mine
    reader = s.slack_channel_reader
    channel = s.slack_channel_sync
    connection = s.slack_connection
    member = exists(
        select(reader.c.channel_sync_id)
        .select_from(
            reader.join(channel, channel.c.id == reader.c.channel_sync_id).join(
                connection, connection.c.id == channel.c.connection_id
            )
        )
        .where(
            reader.c.user_id == owner,
            channel.c.database_id == upload.c.database_id,
            upload.c.conversation_id
            == SLACK_PREFIX + connection.c.team_id + ":" + channel.c.channel_id,
        )
    )
    return or_(mine, and_(slack, member))


def owned_transcripts(
    owner: Owner, database_name: Memory
) -> set[tuple[str, str]] | None:
    """*owner*'s transcripts as ``(database_name, conversation_id)``; ``None`` for all.

    For filtering what a vector search returned, whose rows carry the two
    names and nothing about who owns them.
    """
    if isinstance(owner, _Everyone):
        return None
    if not owner:
        return set()
    upload = s.conversation_upload
    rows = store().query_read(
        in_memory(
            select(s.catalog_database.c.name, upload.c.conversation_id)
            .select_from(
                upload.join(
                    s.catalog_database,
                    s.catalog_database.c.id == upload.c.database_id,
                )
            )
            .where(_reads(owner)),
            database_name,
        )
    )
    return {(str(row["name"]), str(row["conversation_id"])) for row in rows}


def _joined(database_name: Memory, owner: Owner, *columns: Any) -> Select[Any]:
    """*columns* over *owner*'s turns in one memory, or in every memory."""
    return in_memory(
        select(*columns)
        .select_from(
            s.conversation.join(
                s.catalog_database,
                s.catalog_database.c.id == s.conversation.c.database_id,
            )
        )
        .where(owned_by(owner, s.conversation)),
        database_name,
    )


def fetch_turns(
    database_name: Memory,
    *,
    owner: Owner,
    spans: Sequence[tuple[str, int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Read *owner*'s turns from one memory, or every one, in conversation order.

    *spans* is a sequence of ``(conversation_id, low, high)`` windows, each
    inclusive; omit it to read everything. Windows rather than a list of
    indexes because the caller that needs this is widening a hit to its
    neighbours, and a range is both what that means and one predicate instead
    of one per turn.

    Several windows per conversation are expected and are not merged here --
    two hits at opposite ends of a transcript are two windows, and collapsing
    them into one would read every turn in between.

    Always ordered by ``(conversation_id, turn_index)``. Transcript order is
    the only order these rows are useful in -- a reader has to know what was
    said before what -- so it is not left to the caller to remember.
    """
    transcript = transcript_column(database_name, s.conversation.c.conversation_id)
    query = _joined(
        database_name,
        owner,
        s.conversation.c.id,
        transcript.label("conversation_id"),
        s.conversation.c.turn_index,
        s.conversation.c.session_index,
        s.conversation.c.question,
        s.conversation.c.answer,
        s.conversation.c.time_anchor,
    )
    if spans is not None:
        if not spans:
            return []
        query = query.where(
            or_(
                *[
                    and_(
                        matches_transcript(
                            database_name,
                            s.conversation.c.conversation_id,
                            conversation_id,
                        ),
                        s.conversation.c.turn_index >= low,
                        s.conversation.c.turn_index <= high,
                    )
                    for conversation_id, low, high in spans
                ]
            )
        )
    query = query.order_by(transcript, s.conversation.c.turn_index)
    return store().query_read(query)


def turn_anchors(
    database_name: Memory, *, owner: Owner
) -> dict[tuple[str, int], str | None]:
    """Each of *owner*'s turns' ``time_anchor``, by ``(conversation_id, turn_index)``.

    The whole memory in one read of three columns: a graph node cites turns
    anywhere in its transcript, and fetching their full text to learn their
    dates would read every answer to use none of it.
    """
    rows = store().query_read(
        _joined(
            database_name,
            owner,
            transcript_column(database_name, s.conversation.c.conversation_id).label(
                "conversation_id"
            ),
            s.conversation.c.turn_index,
            s.conversation.c.time_anchor,
        )
    )
    return {
        (str(row["conversation_id"]), int(row["turn_index"])): row["time_anchor"]
        for row in rows
    }


def turn_versions(
    database_name: Memory, *, owner: Owner
) -> dict[tuple[str, int], tuple[str, str]]:
    """Short-lived change detector for a single cutoff read, never a durable ID.

    PostgreSQL's xmin changes even when an edit restores the original date.
    Include the row ID for deletion and recreation, and apply ownership on
    both reads. Never hold a database transaction over query embedding.
    """
    turn = s.conversation
    rows = store().query_read(
        _joined(
            database_name,
            owner,
            transcript_column(database_name, turn.c.conversation_id).label(
                "transcript"
            ),
            turn.c.turn_index,
            turn.c.id,
            literal_column("conversation.xmin::text").label("revision"),
        )
    )
    return {
        (str(r["transcript"]), int(r["turn_index"])): (str(r["id"]), str(r["revision"]))
        for r in rows
    }


def turn_count(database_name: Memory, *, owner: Owner) -> int:
    """How many of *owner*'s turns this memory, or every memory, holds."""
    rows = store().query_read(
        _joined(database_name, owner, func.count().label("turns"))
    )
    return int(rows[0]["turns"]) if rows else 0
