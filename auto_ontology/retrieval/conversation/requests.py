# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the user asked for in past conversations about how to be answered.

"Always format dates as MM/DD/YYYY when I ask about scheduling" is extracted
into the graph as a ``preference`` node, and a search never returns it: the
question is about a meeting, the request is about date formats, and the two
share no words. On BEAM 100K every instruction-following miss of this kind had
the request sitting in the graph and absent from every observation.

So these are not searched for. Every preference of the database goes into the
system prompt, and the model applies the ones whose condition fits the
question. The list is short -- about fifteen sentences a transcript -- and its
cost is paid on every question, which is the price of a request that has to
hold whether or not anyone thinks to look for it.

Built before the episode starts, so a recorded-time cutoff set during it does
not narrow the list. A request shapes how an answer is written, never what it
claims, so one stated after the cutoff changes the form of an answer and
admits no evidence the cutoff excludes.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import any_, literal, select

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

__all__ = ["format_standing_requests", "standing_requests", "standing_requests_section"]


def standing_requests(database_name: Memory, *, owner: Owner) -> list[dict[str, Any]]:
    """*owner*'s ``preference`` nodes in *database_name*, in the order they were said.

    Empty on any failure to read: this is one optional section of a prompt,
    and an episode that can still search must not die because it could not
    be built.
    """
    n, db = s.conversation_node, s.catalog_database
    query = in_memory(
        select(
            transcript_column(database_name, n.c.conversation_id).label(
                "conversation_id"
            ),
            n.c.description,
            n.c.turn_indexes,
        )
        .select_from(n.join(db, db.c.id == n.c.database_id))
        .where(literal("preference") == any_(n.c.kinds), owned_by(owner, n)),
        database_name,
    )
    try:
        rows = store().query_read(query)
    except Exception:  # noqa: BLE001 - a prompt section is never worth an episode
        logger.exception("Could not read the standing requests for %s", database_name)
        return []
    return sorted(rows, key=_first_said)


def _first_said(row: Mapping[str, Any]) -> tuple[str, int]:
    turns = row.get("turn_indexes") or []
    return str(row.get("conversation_id") or ""), min(turns) if turns else -1


def format_standing_requests(
    rows: Sequence[Mapping[str, Any]], heading: str, limit: int
) -> str:
    """*rows* under *heading*, one line each, in at most *limit* characters.

    Cut at a whole line rather than mid-sentence: half a request is a
    different request.
    """
    lines: list[str] = []
    size = len(heading)
    for row in rows:
        text = " ".join(str(row.get("description") or "").split())
        if not text:
            continue
        turns = row.get("turn_indexes") or []
        line = f"- {text} (turn {min(turns)})" if turns else f"- {text}"
        if size + len(line) + 1 > limit:
            break
        lines.append(line)
        size += len(line) + 1
    return f"{heading}\n" + "\n".join(lines) if lines else ""


def standing_requests_section(
    database_name: Memory, heading: str, limit: int, *, owner: Owner
) -> str:
    """The system-prompt section for *owner* in *database_name*, or ``""`` when it has none."""
    return format_standing_requests(
        standing_requests(database_name, owner=owner), heading, limit
    )
