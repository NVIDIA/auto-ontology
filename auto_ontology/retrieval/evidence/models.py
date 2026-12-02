# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared data structures for evidence references and results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["EvidenceRef", "EvidenceResult"]


@dataclass(frozen=True)
class EvidenceRef:
    """A reference to a piece of evidence the agent can open and cite.

    *source_kind* identifies the source (``"conversation"``, ``"document"``,
    ``"log"``, ``"json"``). *source_id* is the identifier within that source.
    *revision* is an optional version identifier; when a reference names a
    revision that cannot be read, the reader reports unavailable rather than
    silently citing newer content. *locator* is a source-specific dict
    interpreted by that source's reader — e.g. ``{"turn_index": 3}`` for a
    conversation turn, or ``{"page": 5, "selector": "p:nth-child(2)"}`` for a
    document passage.

    The shared code does not interpret *locator* or require source-specific
    fields. A test reader using a record ID and JSON Pointer can resolve and
    cite through the same path.
    """

    source_kind: str
    source_id: str
    locator: dict[str, Any] = field(default_factory=dict)
    revision: str | None = None

    @classmethod
    def conversation(
        cls,
        conversation_id: str,
        turn_index: int,
        *,
        revision: str | None = None,
    ) -> "EvidenceRef":
        """Convenience constructor for a conversation turn."""
        return cls(
            source_kind="conversation",
            source_id=conversation_id,
            locator={"turn_index": turn_index},
            revision=revision,
        )


@dataclass(frozen=True)
class EvidenceResult:
    """What a reader returns for an :class:`EvidenceRef`.

    *label* is a human-readable identifier for the source (e.g. "turn 3 of
    h2h_documents"). *excerpt* is the cited text. *truncated* is set when the
    excerpt was cut to fit a payload limit. *available* is ``False`` when the
    reference names a revision or scope that cannot be read; in that case
    *excerpt* is empty and *label* explains what was unavailable.
    """

    label: str
    excerpt: str
    available: bool = True
    truncated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
