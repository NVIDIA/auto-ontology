# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat-route helpers: request models, node labels, and Message-2 formatting."""

from __future__ import annotations

import json
import math
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

# Re-exported so the router (and any other server-side consumer) can keep
# importing NODE_LABELS from here. The dict itself now lives next to the
# pipeline definition (``auto_ontology.retrieval.text_to_sql.node_labels``) so the agent
# pipeline can also use it — e.g. when building the final run's ``thoughts``
# summary in ``stream_agent_response`` — without the retrieval layer having
# to depend on the server layer.
from auto_ontology.retrieval.text_to_sql.node_labels import NODE_LABELS

__all__ = [
    "NODE_LABELS",
    "ChatRequest",
    "build_result_message",
    "charts_to_fenced_content",
    "stringify_sql_response",
]


class ChatRequest(BaseModel):
    """Payload sent by the frontend to start a chat completion."""

    question: str = Field(..., min_length=1)
    evidence: str | None = Field(
        default=None,
        description=(
            "Optional authoritative evidence supplied separately from the question."
        ),
    )
    conversation_id: UUID | None = Field(
        default=None,
        description=(
            "Stable thread UUID. When supplied, prior completed turns for it are "
            "loaded and the new turn — including the chart/table bubble, once "
            "ready — is persisted to it. An unknown UUID creates the "
            "conversation; one owned by another user is rejected with 404. "
            "Omitting it runs the question statelessly, with no history and no "
            "chart step."
        ),
    )
    # Control prediction routing while preserving information classification:
    # True  -> force the KumoRFM prediction flow
    # False -> exclude prediction; classify as information or calculation
    # None  -> classify among all intents (default)
    prediction: bool | None = None
    # Scope retrieval/SQL to one connected database. When omitted (and more
    # than one connector is loaded), the pipeline does not pin a database.
    target_db: str | None = Field(
        default=None,
        description=(
            "Catalog database UUID or database name used to scope retrieval and SQL."
        ),
    )
    deadline_s: float | None = Field(
        default=None,
        gt=0,
        le=3600,
        strict=True,
        description=(
            "Seconds the server may spend on this question, counted from when it "
            "receives the request and including any wait for a worker. When they "
            "run out the run is stopped and the stream ends with one `error` "
            "event whose `code` is `deadline_exceeded`, then `[DONE]`. Omitted or "
            "null means no deadline."
        ),
    )

    @field_validator("deadline_s", mode="before")
    @classmethod
    def _echo_non_finite_as_text(cls, value: Any) -> Any:
        # The 422 body repeats the rejected value, and NaN and Infinity cannot be
        # written as JSON: as floats they would turn the 422 into a 500.
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value


# Message 2 (the chart, or the raw result table when there's nothing to plot)
# is built here and here alone — ``_pump`` calls these directly and persists
# the result itself, so there is no separate client-side formatter to keep in
# sync with anymore (see ``auto_ontology/server/chat/router.py``'s ``_build_charts_event``).


def stringify_sql_response(value: Any) -> str | None:
    """Normalise an executed-SQL result into the string persisted to Postgres.

    ``value`` is usually a one-item list containing a JSON-records string
    (``sql_response_from_db``), but may already be a plain string. Compact
    JSON for anything else, matching ``stringifySqlResponse`` in
    ``answerMessages.ts`` so the DB format is identical either way.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value if value.strip() else None
    try:
        return json.dumps(value)
    except (TypeError, ValueError):
        return None


def charts_to_fenced_content(charts: list[dict[str, Any]]) -> str:
    """Embed each chart spec in a ```chart fenced block the UI knows to render."""
    return "\n\n".join(f"```chart\n{json.dumps(spec)}\n```" for spec in charts)


def build_result_message(
    sql_response_from_db: Any,
    charts: list[dict[str, Any]] | None,
    table_title: str | None = None,
) -> tuple[str, str | None] | None:
    """Build Message 2's ``(content, sql_response)`` for persistence + SSE.

    A result table has no prose, so its ``content`` carries the table's short
    title (empty when none could be made); the client shows it as the card title.

    Returns ``None`` when there is nothing to show — no chart and no
    executed result to fall back to as a table.
    """
    if charts:
        return charts_to_fenced_content(charts), None
    sql_response = stringify_sql_response(sql_response_from_db)
    if sql_response:
        return (table_title or "").strip(), sql_response
    return None
