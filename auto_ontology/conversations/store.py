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
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import ColumnElement, Select, and_, false, func, or_, select

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store

__all__ = [
    "MEMORY_SEPARATOR",
    "fetch_turns",
    "in_memory",
    "matches_transcript",
    "split_transcript_id",
    "transcript_column",
    "transcript_id",
    "turn_anchors",
    "turn_count",
]

#: Between a memory's name and a transcript id, in a read across memories.
MEMORY_SEPARATOR = "/"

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


def transcript_column(
    database_name: str | None, conversation_id: ColumnElement[Any]
) -> ColumnElement[Any]:
    """*conversation_id* as a read scoped by *database_name* names it.

    The stored id inside one memory; across every memory, prefixed with the
    memory's name as :func:`transcript_id` writes it. The query must join
    ``catalog_database`` for the second.
    """
    if database_name is not None:
        return conversation_id
    name: ColumnElement[Any] = s.catalog_database.c.name
    for raw, escaped in _ESCAPES:
        name = func.replace(name, raw, escaped)
    return name + MEMORY_SEPARATOR + conversation_id


def matches_transcript(
    database_name: str | None, conversation_id: ColumnElement[Any], named: str
) -> ColumnElement[bool]:
    """Whether a row is the transcript *named* as :func:`transcript_column` names it.

    Matched on the stored columns rather than the qualified expression, which
    no index covers. The query must join ``catalog_database``.
    """
    if database_name is not None:
        return conversation_id == named
    parts = split_transcript_id(named)
    if parts is None:
        return false()
    return and_(s.catalog_database.c.name == parts[0], conversation_id == parts[1])


def in_memory(query: Select[Any], database_name: str | None) -> Select[Any]:
    """*query* limited to *database_name*'s memory, or left across all of them."""
    if database_name is None:
        return query
    return query.where(s.catalog_database.c.name == database_name)


def _joined(database_name: str | None, *columns: Any) -> Select[Any]:
    """*columns* over the turns of one memory, or of every memory."""
    return in_memory(
        select(*columns).select_from(
            s.conversation.join(
                s.catalog_database,
                s.catalog_database.c.id == s.conversation.c.database_id,
            )
        ),
        database_name,
    )


def fetch_turns(
    database_name: str | None,
    *,
    spans: Sequence[tuple[str, int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Read turns from one memory, or every one, ordered as the conversation ran.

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


def turn_anchors(database_name: str | None) -> dict[tuple[str, int], str | None]:
    """Each turn's ``time_anchor``, keyed by ``(conversation_id, turn_index)``.

    The whole memory in one read of three columns: a graph node cites turns
    anywhere in its transcript, and fetching their full text to learn their
    dates would read every answer to use none of it.
    """
    rows = store().query_read(
        _joined(
            database_name,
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


def turn_count(database_name: str | None) -> int:
    """How many turns this memory, or every memory, holds."""
    rows = store().query_read(_joined(database_name, func.count().label("turns")))
    return int(rows[0]["turns"]) if rows else 0
