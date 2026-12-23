# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What one memory's transcripts covered, session by session, in order.

``list_subjects`` names the things a transcript is about, and that is not
enough for a question about the conversation itself. Asked to summarise how a
portfolio project went, the agent listed subjects, ran five searches, and left
out the React gallery, the Flask backend and the palette generator -- all three
sitting in the graph as statements, none of them a thing with a name of its
own. Asked for five topics in the order they came up, it picked five it had
happened to find. Both questions are about the shape of the whole
conversation, and a search returns pieces of it.

The outline is that shape, read from rows ingest already wrote: every
statement node, placed at the first turn it cites, grouped under the session
that turn belongs to. No model call and no new row. A line carries the
statement's name and not what was said; the content stays behind a search or
``read_turn``, where the superseding and contradiction edges come with it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import any_, literal, not_, select

from auto_ontology.conversations.store import (
    Memory,
    Owner,
    in_memory,
    owned_by,
    transcript_column,
)
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store

logger = logging.getLogger(__name__)

__all__ = ["OutlineEntry", "conversation_outline", "format_outline", "outline_listing"]


@dataclass(frozen=True)
class OutlineEntry:
    """One statement, placed at the first turn that cites it."""

    conversation_id: str
    turn_index: int
    session_index: int | None
    time_anchor: str | None
    name: str
    #: Code or a plan someone put forward. The first thing dropped when the
    #: outline has to shrink: what was proposed is the bulkiest kind and the
    #: one a summary of what happened needs least.
    proposed: bool = False


def conversation_outline(
    database_name: Memory, *, owner: Owner
) -> tuple[OutlineEntry, ...]:
    """Every statement *owner*'s transcripts in *database_name* hold, in order.

    *database_name* of ``None`` reads every memory, naming each transcript as
    :func:`~auto_ontology.conversations.store.transcript_id` writes it. Empty when there is no conversation graph, and on a failure to read: this
    answers one optional tool call, and an episode that can still search must
    not die because the outline behind it could not be built.

    ``object`` nodes are left out: they are the subjects ``list_subjects``
    names, and a thing is not something that was said at a point in time.
    """
    n, c, db = s.conversation_node, s.conversation, s.catalog_database
    try:
        nodes = store().query_read(
            in_memory(
                select(
                    transcript_column(database_name, n.c.conversation_id).label(
                        "conversation_id"
                    ),
                    n.c.name,
                    n.c.kinds,
                    n.c.turn_indexes,
                )
                .select_from(n.join(db, db.c.id == n.c.database_id))
                .where(
                    owned_by(owner, n),
                    not_(literal("object") == any_(n.c.kinds)),
                    n.c.turn_indexes.is_not(None),
                ),
                database_name,
            )
        )
        turns = store().query_read(
            in_memory(
                select(
                    transcript_column(database_name, c.c.conversation_id).label(
                        "conversation_id"
                    ),
                    c.c.turn_index,
                    c.c.session_index,
                    c.c.time_anchor,
                )
                .select_from(c.join(db, db.c.id == c.c.database_id))
                .where(owned_by(owner, c)),
                database_name,
            )
        )
    except Exception:  # noqa: BLE001 - an outline is never worth an episode
        logger.exception("Could not read the outline for %s", database_name)
        return ()
    turn_of = {(str(t["conversation_id"]), int(t["turn_index"])): t for t in turns}
    entries = []
    for node in nodes:
        if not node["turn_indexes"]:
            continue
        conversation_id, first = str(node["conversation_id"]), min(node["turn_indexes"])
        turn = turn_of.get((conversation_id, first), {})
        session = turn.get("session_index")
        entries.append(
            OutlineEntry(
                conversation_id=conversation_id,
                turn_index=int(first),
                session_index=None if session is None else int(session),
                time_anchor=turn.get("time_anchor"),
                name=str(node["name"]),
                proposed="proposed" in (node["kinds"] or ()),
            )
        )
    entries.sort(key=lambda e: (e.conversation_id, e.turn_index, e.name))
    return tuple(entries)


_HEADING = (
    "What these past conversations covered, in the order it was said. Each "
    "line is a turn and the statements first recorded from it. A line says "
    "something came up and nothing about what was said: search it with "
    "purpose=conversation, or read the turn, before you report it."
)


def format_outline(entries: Sequence[OutlineEntry], limit: int) -> str:
    """*entries* as one observation of at most about *limit* characters.

    Over the limit, proposals go first -- the code and plans someone put
    forward, the bulkiest kind and the one a summary of what happened needs
    least -- and the outline says so. If it is still over, it is cut at a
    turn, and says where, rather than thinned out evenly: a list with holes
    in it reads as complete.
    """
    if not entries:
        return (
            "No statements are recorded for this database's past "
            "conversations. There may be no transcripts, or none may be indexed."
        )
    note = ""
    text = _render(entries)
    if len(text) > limit:
        kept = [e for e in entries if not e.proposed]
        if kept:
            entries = kept
            text = _render(entries)
            note = "\n\nCode and plans that were proposed are left out to fit."
    if len(text) + len(note) > limit:
        cut = text[: max(0, limit - len(note) - 80)].rsplit("\n", 1)[0]
        last = cut.rsplit("turn ", 1)[-1].split(":", 1)[0]
        note += (
            f"\n\nCut after turn {last} to fit; later turns are not listed. "
            "Search for what you need from them."
        )
        text = cut
    return text + note


def _render(entries: Sequence[OutlineEntry]) -> str:
    several = len({e.conversation_id for e in entries}) > 1
    lines = [_HEADING]
    heading: tuple[str, int | None] | None = None
    turn: tuple[str, int] | None = None
    for entry in entries:
        if (entry.conversation_id, entry.session_index) != heading:
            heading = (entry.conversation_id, entry.session_index)
            lines.append("")
            lines.append(_session_heading(entry, several))
        if (entry.conversation_id, entry.turn_index) == turn:
            lines[-1] += f"; {entry.name}"
        else:
            turn = (entry.conversation_id, entry.turn_index)
            lines.append(f"- turn {entry.turn_index}: {entry.name}")
    return "\n".join(lines)


def _session_heading(entry: OutlineEntry, several: bool) -> str:
    parts = []
    if several:
        parts.append(f"Conversation {entry.conversation_id}")
    if entry.session_index is not None:
        parts.append(f"session {entry.session_index + 1}")
    heading = ", ".join(parts) or "Turns"
    heading = heading[0].upper() + heading[1:]
    if entry.time_anchor:
        heading += f" ({entry.time_anchor})"
    return heading + ":"


def outline_listing(database_name: Memory, limit: int, *, owner: Owner) -> str:
    """:func:`conversation_outline` as one tool observation."""
    return format_outline(conversation_outline(database_name, owner=owner), limit)
