# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the user asked for in past conversations about how to be answered.

"Always format dates as MM/DD/YYYY when I ask about scheduling" is extracted
into the graph as a ``preference`` node, and a search never returns it: the
question is about a meeting, the request is about date formats, and the two
share no words, so the request sits in the graph and never reaches the
answer.

So these are not searched for. Every preference of the memory goes into the
system prompt, and the model applies the ones whose condition fits the
question. Not from Slack transcripts: a request is said to the agent, and a
Slack channel is people talking to each other, so what one member asks of
another stays a fact to search for rather than an instruction to the agent.

Not from the uploads memory either. Uploaded files share one memory, read
beside whichever database is chosen, and nothing records which database an
uploaded chat was about: "leave out test rows in this database" would filter
every other one too. What was said there is still found by search, whose
result says that its rules do not apply. An app chat is remembered under the
database it was asked of, so its requests hold there. Left out by memory
rather than by the ``upload`` origin, which a transcript uploaded under its
own database, before uploads shared one, also has.

The list is short -- about fifteen sentences a transcript -- and its cost is
paid on every question, which is the price of a request that has to hold
whether or not anyone thinks to look for it.

Built before the episode starts, so a recorded-time cutoff set during it does
not narrow the list. A request shapes how an answer is written, never what it
claims, so one stated after the cutoff changes the form of an answer and
admits no evidence the cutoff excludes.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import any_, exists, literal, select

from auto_ontology.conversations.store import (
    Memory,
    Owner,
    in_memory,
    owned_by,
    transcript_column,
)
from auto_ontology.dal import schema as s
from auto_ontology.dal.schema import ConversationOrigin
from auto_ontology.dal.session import store
from auto_ontology.dal.uploaded_files import UPLOADS_SCOPE

logger = logging.getLogger(__name__)

__all__ = ["format_standing_requests", "standing_requests", "standing_requests_section"]


def standing_requests(database_name: Memory, *, owner: Owner) -> list[dict[str, Any]]:
    """*owner*'s ``preference`` nodes in *database_name*, in the order they were said.

    Those of Slack channels and of uploaded files are left out, whichever
    memories are read.

    Empty on any failure to read: this is one optional section of a prompt,
    and an episode that can still search must not die because it could not
    be built.
    """
    n, db, upload = s.conversation_node, s.catalog_database, s.conversation_upload
    from_slack = exists(
        select(upload.c.id).where(
            upload.c.database_id == n.c.database_id,
            upload.c.conversation_id == n.c.conversation_id,
            upload.c.origin == ConversationOrigin.SLACK.value,
        )
    )
    query = in_memory(
        select(
            transcript_column(database_name, n.c.conversation_id).label(
                "conversation_id"
            ),
            n.c.description,
            n.c.turn_indexes,
        )
        .select_from(n.join(db, db.c.id == n.c.database_id))
        .where(
            literal("preference") == any_(n.c.kinds),
            owned_by(owner, n),
            ~from_slack,
            db.c.name != UPLOADS_SCOPE,
        ),
        database_name,
    )
    try:
        rows = store().query_read(query)
    except Exception:  # noqa: BLE001 - a prompt section is never worth an episode
        logger.exception("Could not read the standing requests for %s", database_name)
        return []
    return sorted(rows, key=_first_said)


def _first_said(row: Mapping[str, Any]) -> tuple[list[str | int], int]:
    """Transcript, then the turn it was first said in.

    The transcript's name compares its numbers as numbers, so ``session_2``
    comes before ``session_10``.
    """
    turns = row.get("turn_indexes") or []
    name = str(row.get("conversation_id") or "")
    parts: list[str | int] = [
        int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)
    ]
    return [(0, p) if isinstance(p, int) else (1, p) for p in parts], (
        min(turns) if turns else -1
    )


def format_standing_requests(
    rows: Sequence[Mapping[str, Any]], heading: str, limit: int
) -> str:
    """*rows*, in the order said, under *heading*, one line each, in at most *limit* characters.

    Over the limit the oldest go: a later request often replaces an earlier
    one. Cut at a whole line rather than mid-sentence: half a request is a
    different request.
    """
    lines: list[str] = []
    size = len(heading)
    several = len({row.get("conversation_id") for row in rows}) > 1
    for row in reversed(rows):
        text = " ".join(str(row.get("description") or "").split())
        if not text:
            continue
        turns = row.get("turn_indexes") or []
        said = [f"conversation {row.get('conversation_id')}"] if several else []
        said += [f"turn {min(turns)}"] if turns else []
        line = f"- {text} ({', '.join(said)})" if said else f"- {text}"
        if size + len(line) + 1 > limit:
            break
        lines.append(line)
        size += len(line) + 1
    return f"{heading}\n" + "\n".join(reversed(lines)) if lines else ""


def standing_requests_section(
    database_name: Memory, heading: str, limit: int, *, owner: Owner
) -> str:
    """The system-prompt section for *owner* in *database_name*, or ``""`` when it has none."""
    return format_standing_requests(
        standing_requests(database_name, owner=owner), heading, limit
    )
