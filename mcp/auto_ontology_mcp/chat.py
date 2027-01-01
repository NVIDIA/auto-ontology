# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``ask_question`` — the text-to-SQL agent as a single MCP tool.

Hand-written rather than generated, because ``POST /api/chat/completions``
answers with ``text/event-stream``: the agent emits a step event per graph node
and only then a result. ``FastMCP.from_openapi`` produces request/response
tools and has nothing useful to say about a stream.

Streaming is not merely an obstacle here. A run is many sequential model calls
and routinely takes tens of seconds, which is long enough that a silent tool
looks hung, so the step events are forwarded as MCP progress notifications and
the caller sees the same reasoning trace the web UI shows.

The response the UI receives is markdown with fenced SQL, shaped for a renderer.
This returns the parts separately instead, so a calling agent can use the SQL
and the rows without parsing prose.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import json
import logging
from typing import Any

import httpx
from fastmcp import Context, FastMCP
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, Field, ValidationError

from auto_ontology_mcp.config import Settings

logger = logging.getLogger(__name__)

# An agent's context is finite and a question can legitimately match thousands
# of rows. Return a readable prefix and say how much was withheld, rather than
# flooding the caller or silently truncating.
MAX_ROWS = 100

_SSE_DATA_PREFIX = "data:"
_SSE_DONE = "[DONE]"


class CheckedCitations(BaseModel):
    """Checked conversation citations reported by the answering agent.

    A receipt of what the answering agent saw for each conversation reference
    it submitted, not verification of the claim itself. The four status lists
    are disjoint and partition ``cited``.
    """

    cited: list[str] = Field(
        default_factory=list,
        description=(
            "Conversation locators submitted by the answering agent, in order."
        ),
    )
    read: list[str] = Field(
        default_factory=list,
        description=(
            "Cited references whose full text (or the conversation note) reached "
            "the answering agent."
        ),
    )
    noted: list[str] = Field(
        default_factory=list,
        description=(
            "Cited turns named by a conversation note the answering agent read, "
            "without opening the turn in full."
        ),
    )
    unread: list[str] = Field(
        default_factory=list,
        description=(
            "Cited turns shown only as a preview or clipped excerpt, never read "
            "in full."
        ),
    )
    unseen: list[str] = Field(
        default_factory=list,
        description=(
            "Cited references never shown during the run, or strings that do not "
            "match any shown reference."
        ),
    )


class DocumentCitation(BaseModel):
    """A passage of an uploaded document that the answer uses."""

    label: str = Field(description="The file name, and where in it the passage is.")
    document_key: str = Field(description="Identifies the document.")
    ordinal: int = Field(description="The passage's position in the document.")
    content_hash: str = Field(
        description="Identifies the text cited, which may have changed since."
    )


class DataAnswer(BaseModel):
    """Structured result of one ``ask_question`` call."""

    answer: str = Field(description="Natural-language answer to the question.")
    sql: str = Field(default="", description="The SQL that produced the rows.")
    rows: list[dict[str, Any]] = Field(
        default_factory=list,
        description=f"Result rows, at most {MAX_ROWS} of them.",
    )
    row_count: int = Field(
        default=0, description="Rows returned by the query before truncation."
    )
    truncated: bool = Field(
        default=False, description=f"True when more than {MAX_ROWS} rows matched."
    )
    reasoning: str = Field(
        default="",
        description="What the agent did, one line per step it took.",
    )
    citations: CheckedCitations | None = Field(
        default=None,
        description=(
            "Checked conversation citations submitted with the answer, "
            "distinguishing read, note-derived, previewed (unread), and unseen "
            "references. None when no conversation locators remain."
        ),
    )
    document_citations: list[DocumentCitation] = Field(
        default_factory=list,
        description=(
            "The passages of uploaded documents the answer uses. Empty when it "
            "uses none."
        ),
    )


# Keep in sync with retrieval/evidence/reference.py. Unknown sources are
# allowed, so this bounds each opaque locator, not what its source ID means.
_MAX_CITATION_CHARS = 512


def _is_locator(item: object) -> bool:
    if (
        type(item) is not str
        or len(item) > _MAX_CITATION_CHARS
        or not item.isprintable()
    ):
        return False
    if item.lower() == "note":
        return True
    # Like _cited_reference, split at the last #; IDs may contain spaces and #.
    source, _, turn = item.rpartition("#")
    return bool(source.strip()) and turn.isdecimal()


def _locators(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    # The episode resolves a stripped locator. Normalize every bucket alike.
    return [
        item.strip() for item in raw if type(item) is str and _is_locator(item.strip())
    ]


def _parse_citations(raw: Any) -> CheckedCitations | None:
    """Normalise checked conversation citations from a ``result`` answer payload.

    Keep only conversation locators in the five citation reference buckets
    and fail closed toward lower-trust buckets so
    unseen or unclassified locators are never promoted to evidence.
    """
    if not isinstance(raw, Mapping):
        return None
    cited = _locators(raw.get("cited"))
    if not cited:
        return None

    remaining = Counter(cited)

    def _take(key: str) -> list[str]:
        kept: list[str] = []
        for item in _locators(raw.get(key)):
            if remaining[item] > 0:
                kept.append(item)
                remaining[item] -= 1
        return kept

    unseen = _take("unseen")
    unread = _take("unread")
    noted = _take("noted")
    read = _take("read")
    for item in cited:
        if remaining[item] > 0:
            unseen.append(item)
            remaining[item] -= 1

    return CheckedCitations(
        cited=cited,
        read=read,
        noted=noted,
        unread=unread,
        unseen=unseen,
    )


def _parse_document_citations(raw: Any) -> list[DocumentCitation]:
    """The well-formed document citations of a ``result`` answer payload."""
    parsed: list[DocumentCitation] = []
    for item in raw if isinstance(raw, list) else []:
        try:
            parsed.append(DocumentCitation.model_validate(item))
        except ValidationError:
            logger.warning("Dropping a malformed document citation")
    return parsed


def _parse_rows(raw: Any) -> list[dict[str, Any]]:
    """Normalise the agent's result payload into a list of row dicts.

    The backend sends either a one-item list holding a JSON-records string or
    the records themselves, depending on which path produced the answer.
    """
    if raw is None:
        return []

    if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], str):
        try:
            raw = json.loads(raw[0])
        except json.JSONDecodeError:
            logger.warning("Result payload was a string but not JSON; dropping rows")
            return []

    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    return [row for row in raw if isinstance(row, dict)]


def _build_answer(payload: dict[str, Any]) -> DataAnswer:
    # A successful run reports rows under `sql_response_from_db`. `result` is
    # only present in the failure shape `_extract_answer` falls back to, where
    # it is None — so reading it first would discard every real answer.
    rows = _parse_rows(payload.get("sql_response_from_db") or payload.get("result"))
    return DataAnswer(
        answer=str(payload.get("response") or ""),
        sql=str(payload.get("sql_code") or ""),
        rows=rows[:MAX_ROWS],
        row_count=len(rows),
        truncated=len(rows) > MAX_ROWS,
        reasoning=str(payload.get("thoughts") or ""),
        citations=_parse_citations(payload.get("citations")),
        document_citations=_parse_document_citations(payload.get("document_citations")),
    )


def _decode_event(line: str) -> dict[str, Any] | None:
    """Return the JSON object on an SSE ``data:`` line, if there is one.

    Heartbeats arrive as ``: ping`` comments and blank lines separate events;
    both are skipped. A malformed payload is dropped rather than failing the
    run — losing one progress update is better than losing the answer.
    """
    if not line.startswith(_SSE_DATA_PREFIX):
        return None
    payload = line[len(_SSE_DATA_PREFIX) :].strip()
    if not payload or payload == _SSE_DONE:
        return None
    try:
        event = json.loads(payload)
    except json.JSONDecodeError:
        logger.warning("Skipping unparseable SSE payload: %.200s", payload)
        return None
    return event if isinstance(event, dict) else None


async def _raise_for_status(response: httpx.Response) -> None:
    """Turn a non-200 chat response into a ToolError the caller can act on."""
    if response.status_code == 200:
        return

    await response.aread()
    try:
        detail = response.json().get("detail") or response.json().get("error")
    except (json.JSONDecodeError, ValueError):
        detail = response.text.strip()[:300]

    if response.status_code in (401, 403):
        raise ToolError(
            "Auto Ontology rejected the credentials for this question. Sign in again, "
            "and check that the account is allowed to use chat. "
            f"({detail})"
        )
    if response.status_code == 409:
        # Either the semantic layer was never built, or this conversation
        # already has a turn in flight. The backend's detail distinguishes them.
        raise ToolError(f"Auto Ontology cannot answer right now: {detail}")
    raise ToolError(f"Auto Ontology returned HTTP {response.status_code}: {detail}")


def register(mcp: FastMCP, settings: Settings, client: httpx.AsyncClient) -> None:
    """Attach ``ask_question`` to *mcp*."""

    @mcp.tool(
        name="ask_question",
        description=(
            "Ask a natural-language question about the data connected to this "
            "Auto Ontology deployment. Auto Ontology resolves the question against its semantic "
            "layer, writes SQL, runs it, and returns the answer together with "
            "the SQL it used.\n\n"
            "This is the primary tool and the reason Auto Ontology exists. It is also "
            "slow — many sequential model calls, typically tens of seconds — "
            "so prefer one well-formed question over several narrow ones."
        ),
    )
    async def ask_question(
        question: str,
        ctx: Context,
        conversation_id: str | None = None,
        evidence: str | None = None,
    ) -> DataAnswer:
        """Run one text-to-SQL turn and return its structured result.

        The API also accepts ``target_db`` to pin retrieval to one database.
        It is not exposed here: it exists for benchmarking, the web UI never
        sends it, and letting the deployment choose is what the semantic layer
        is for.

        Args:
            question: The question, in plain language.
            conversation_id: Continue an existing thread, so follow-up
                questions resolve against earlier turns. Requires the caller
                to hold conversation-write permission, and rejects a second
                question while the first is still running.
            evidence: Optional authoritative evidence supplied separately
                from the question.
        """
        body: dict[str, Any] = {"question": question}
        if conversation_id:
            body["conversation_id"] = conversation_id
        if evidence:
            body["evidence"] = evidence

        answer: DataAnswer | None = None
        steps = 0

        try:
            async with client.stream(
                "POST",
                "/api/chat/completions",
                json=body,
                headers={"Accept": "text/event-stream"},
                timeout=settings.chat_timeout_s,
            ) as response:
                await _raise_for_status(response)

                async for line in response.aiter_lines():
                    event = _decode_event(line)
                    if event is None:
                        continue

                    kind = event.get("type")
                    if kind == "step":
                        steps += 1
                        label = event.get("label") or event.get("node") or "working"
                        thought = event.get("thought")
                        # No total: the graph's path depends on the question,
                        # so the step count is not known ahead of time.
                        await ctx.report_progress(
                            progress=steps,
                            message=f"{label}: {thought}" if thought else str(label),
                        )
                    elif kind == "result":
                        raw_answer = event.get("answer")
                        answer = _build_answer(
                            raw_answer if isinstance(raw_answer, dict) else {}
                        )
                    elif kind == "error":
                        raise ToolError(
                            f"Auto Ontology agent failed: {event.get('message') or 'unknown'}"
                        )
        except httpx.TimeoutException as exc:
            raise ToolError(
                f"Auto Ontology did not answer within {settings.chat_timeout_s:.0f}s. "
                "Raise AUTO_ONTOLOGY_MCP_CHAT_TIMEOUT_S, or ask a narrower question."
            ) from exc
        except httpx.HTTPError as exc:
            # The address actually dialled may be an internal one: it goes to
            # the server log, and the caller sees the public address only.
            logger.warning(
                "Could not reach Auto Ontology at %s: %s", settings.upstream_url, exc
            )
            if not settings.internal_api_url:
                # The address dialled is the public one, so the cause is safe
                # to show and usually names the fix (DNS, refused, TLS).
                raise ToolError(
                    f"Could not reach Auto Ontology at {settings.api_url}: {exc}"
                ) from exc
            raise ToolError(
                f"Could not reach Auto Ontology at {settings.api_url} "
                f"({type(exc).__name__})."
            ) from exc

        if answer is None:
            # The stream ended with no result and no error. This is what a
            # cancelled run looks like from the outside.
            raise ToolError(
                "Auto Ontology ended the run without producing an answer. It may have "
                "been cancelled, or the question may not map to the data."
            )
        return answer


__all__ = ["CheckedCitations", "DataAnswer", "MAX_ROWS", "register"]
