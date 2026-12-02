# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversation evidence reader: open a turn by conversation ID and index.

Uses the existing :func:`auto_ontology.conversations.store.fetch_turns` with a
single-turn span, so the read is scoped to the caller's database and returns
the transcript text as it was said — not the embedding text.
"""

from __future__ import annotations

import logging

from auto_ontology.conversations.store import fetch_turns
from auto_ontology.retrieval.evidence.models import EvidenceRef, EvidenceResult

logger = logging.getLogger(__name__)

#: Maximum excerpt length. The full turn body is returned when it fits; longer
#: turns are truncated with a marker so the agent knows text was cut.
_MAX_EXCERPT = 2000


def open_conversation_evidence(
    ref: EvidenceRef, *, database_name: str
) -> EvidenceResult:
    """Resolve a conversation evidence reference to the turn body.

    *ref.source_id* is the conversation ID and *ref.locator["turn_index"]* is
    the 0-based turn index within that conversation. The read is scoped to
    *database_name*, so a reference from one database cannot read turns in
    another.

    Returns ``available=False`` when the turn does not exist or the reference
    names a revision that is not the current one.
    """
    if ref.source_kind != "conversation":
        return EvidenceResult(
            label=f"not a conversation reference: {ref.source_kind!r}",
            excerpt="",
            available=False,
        )

    turn_index = ref.locator.get("turn_index")
    if not isinstance(turn_index, int):
        return EvidenceResult(
            label="missing or invalid turn_index in locator",
            excerpt="",
            available=False,
        )

    conversation_id = ref.source_id
    rows = fetch_turns(
        database_name,
        spans=[(conversation_id, turn_index, turn_index)],
    )
    if not rows:
        return EvidenceResult(
            label=f"turn {turn_index} of {conversation_id} not found",
            excerpt="",
            available=False,
        )

    row = rows[0]
    # When a revision is specified, it must match the stored row's revision
    # (if one exists). A mismatch means the reference is stale; citing newer
    # content would mislead.
    if ref.revision is not None:
        stored_revision = str(row.get("id", ""))
        if stored_revision and ref.revision != stored_revision:
            return EvidenceResult(
                label=(
                    f"turn {turn_index} of {conversation_id} revision "
                    f"{ref.revision} is unavailable (current: {stored_revision})"
                ),
                excerpt="",
                available=False,
            )

    question = str(row.get("question") or "")
    answer = str(row.get("answer") or "")
    session_index = row.get("session_index")
    time_anchor = row.get("time_anchor")

    label_parts = [f"turn {turn_index} of {conversation_id}"]
    if session_index is not None:
        label_parts.append(f"session {session_index}")
    if time_anchor:
        label_parts.append(f"recorded {time_anchor}")
    label = " ".join(label_parts)

    body = f"ASKED: {question}\nANSWERED: {answer}"
    truncated = False
    if len(body) > _MAX_EXCERPT:
        body = body[:_MAX_EXCERPT] + " [truncated]"
        truncated = True

    return EvidenceResult(
        label=label,
        excerpt=body,
        truncated=truncated,
        metadata={
            "conversation_id": conversation_id,
            "turn_index": turn_index,
            "session_index": session_index,
            "time_anchor": time_anchor,
        },
    )
