# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``ask_question`` turns the agent's SSE stream into a structured answer."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any, Callable

import httpx
import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from auto_ontology_mcp import chat
from auto_ontology_mcp.config import DEFAULT_SPEC_PATH, Settings

_ANSWER = {
    "response": "There are 42 active customers.",
    "sql_code": "SELECT count(*) FROM customers WHERE active",
    "sql_response_from_db": ['[{"count": 42}]'],
    "thoughts": "- Retrieval: found the customers table",
}

# Captured verbatim from a live run, so the field names here are observed
# rather than assumed. Reading rows from `result` instead looks correct against
# a hand-written fixture and silently returns nothing against the real backend.
_LIVE_ANSWER = {
    "response": (
        "This counts the total number of customers by counting the customer "
        "identifiers in the Customers table."
    ),
    "sql_code": 'SELECT COUNT("CustomerID") AS customer_count FROM "SALES"."CUSTOMERS"',
    "sql_columns": [],
    "custom_analyses_used": [],
    "sql_response_from_db": ['[{"CUSTOMER_COUNT":663}]'],
    "thoughts": "- Constructing SQL: Count all rows in the Customers table.",
}


def _settings(chat_timeout_s: float = 900.0) -> Settings:
    return Settings(
        api_url="http://auto_ontology.test",
        spec_path=DEFAULT_SPEC_PATH,
        host="127.0.0.1",
        port=3003,
        timeout_s=30.0,
        chat_timeout_s=chat_timeout_s,
    )


def _sse(*events: dict[str, Any], done: bool = True) -> str:
    """Render events the way the backend streams them, heartbeats included."""
    body = ": ping\n\n"
    for event in events:
        body += f"data: {json.dumps(event)}\n\n"
    if done:
        body += "data: [DONE]\n\n"
    return body


def _server(
    handler: Callable[[httpx.Request], httpx.Response],
    chat_timeout_s: float = 900.0,
) -> FastMCP:
    settings = _settings(chat_timeout_s)
    client = httpx.AsyncClient(
        base_url=settings.api_url, transport=httpx.MockTransport(handler)
    )
    mcp: FastMCP = FastMCP(name="test")
    chat.register(mcp, settings, client)
    return mcp


def _stream(body: str, status: int = 200) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            content=body.encode(),
            headers={"content-type": "text/event-stream"},
        )

    return handler


def _call(mcp: FastMCP, arguments: dict[str, Any], progress: Any = None) -> Any:
    async def run() -> Any:
        async with Client(mcp, progress_handler=progress) as client:
            return await client.call_tool("ask_question", arguments)

    return asyncio.run(run())


def test_returns_answer_sql_and_rows() -> None:
    mcp = _server(_stream(_sse({"type": "result", "answer": _ANSWER})))

    result = _call(mcp, {"question": "How many active customers?"})

    assert result.data.answer == "There are 42 active customers."
    assert result.data.sql == "SELECT count(*) FROM customers WHERE active"
    assert result.data.rows == [{"count": 42}]
    assert result.data.row_count == 1
    assert result.data.truncated is False
    assert "found the customers table" in result.data.reasoning


def test_forwards_agent_steps_as_progress() -> None:
    # A run takes tens of seconds. Without these the caller cannot tell a slow
    # answer from a hung one.
    seen: list[str] = []

    async def on_progress(
        progress: float, total: float | None, message: str | None
    ) -> None:
        seen.append(message or "")

    mcp = _server(
        _stream(
            _sse(
                {"type": "step", "node": "retrieve", "label": "Retrieving context"},
                {
                    "type": "step",
                    "node": "generate",
                    "label": "Writing SQL",
                    "thought": "joining orders",
                },
                {"type": "result", "answer": _ANSWER},
            )
        )
    )

    _call(mcp, {"question": "q"}, progress=on_progress)

    assert seen == ["Retrieving context", "Writing SQL: joining orders"]


def test_returns_the_rows_from_a_real_backend_payload() -> None:
    # Guards the field name itself: the answer prose does not state the number,
    # so if rows are dropped the tool returns a description of a count with no
    # count in it.
    mcp = _server(_stream(_sse({"type": "result", "answer": _LIVE_ANSWER})))

    result = _call(mcp, {"question": "How many customers are there?"})

    assert result.data.rows == [{"CUSTOMER_COUNT": 663}]
    assert result.data.row_count == 1


def test_falls_back_to_the_failure_shapes_result_field() -> None:
    # `_extract_answer`'s fallback reports `result` instead, so both are read.
    answer = {"response": "SQL can't be constructed.", "result": [{"count": 7}]}
    mcp = _server(_stream(_sse({"type": "result", "answer": answer})))

    assert _call(mcp, {"question": "q"}).data.rows == [{"count": 7}]


def test_accepts_rows_sent_as_plain_records() -> None:
    # The backend sends a one-item list holding JSON in the common path, but
    # records directly on others; both have to land as rows.
    answer = dict(_ANSWER, sql_response_from_db=[{"count": 1}, {"count": 2}])
    mcp = _server(_stream(_sse({"type": "result", "answer": answer})))

    result = _call(mcp, {"question": "q"})

    assert result.data.rows == [{"count": 1}, {"count": 2}]


def test_reports_no_rows_when_the_query_returned_none() -> None:
    answer = dict(_ANSWER, sql_response_from_db=None)
    mcp = _server(_stream(_sse({"type": "result", "answer": answer})))

    result = _call(mcp, {"question": "q"})

    assert result.data.rows == []
    assert result.data.row_count == 0


def test_truncates_large_result_sets_and_says_so() -> None:
    rows = [{"n": n} for n in range(chat.MAX_ROWS + 25)]
    answer = dict(_ANSWER, sql_response_from_db=[json.dumps(rows)])
    mcp = _server(_stream(_sse({"type": "result", "answer": answer})))

    result = _call(mcp, {"question": "q"})

    assert len(result.data.rows) == chat.MAX_ROWS
    assert result.data.row_count == chat.MAX_ROWS + 25
    assert result.data.truncated is True


def test_survives_heartbeats_and_unparseable_lines() -> None:
    body = (
        ": ping\n\n"
        "data: {not json\n\n"
        "\n"
        f"data: {json.dumps({'type': 'result', 'answer': _ANSWER})}\n\n"
        "data: [DONE]\n\n"
    )
    mcp = _server(_stream(body))

    result = _call(mcp, {"question": "q"})

    assert result.data.answer == "There are 42 active customers."


def test_surfaces_an_agent_error_event() -> None:
    mcp = _server(
        _stream(_sse({"type": "error", "message": "no tables matched the question"}))
    )

    with pytest.raises(ToolError, match="no tables matched the question"):
        _call(mcp, {"question": "q"})


def test_reports_a_stream_that_ends_without_an_answer() -> None:
    mcp = _server(_stream(_sse({"type": "step", "node": "retrieve"})))

    with pytest.raises(ToolError, match="without producing an answer"):
        _call(mcp, {"question": "q"})


def test_explains_a_rejected_token() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid token"})

    with pytest.raises(ToolError, match="rejected the credentials"):
        _call(_server(handler), {"question": "q"})


def test_passes_through_a_conflict_detail() -> None:
    # 409 means either an uncompiled semantic layer or a turn already running;
    # only the backend's detail distinguishes them, so it must survive.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"detail": "semantic layer not compiled"})

    with pytest.raises(ToolError, match="semantic layer not compiled"):
        _call(_server(handler), {"question": "q"})


def test_reports_an_unreachable_deployment() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(
        ToolError,
        match="Could not reach Auto Ontology at http://auto_ontology.test: "
        "connection refused",
    ):
        _call(_server(handler), {"question": "q"})


def test_an_unreachable_deployment_does_not_reveal_the_internal_address() -> None:
    # The caller signs in at the public address; the internal one is this
    # deployment's network layout and stays in the server log.
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("cannot connect to frontend.internal:3000")

    settings = replace(_settings(), internal_api_url="http://frontend.internal:3000")
    client = httpx.AsyncClient(
        base_url=settings.upstream_url, transport=httpx.MockTransport(handler)
    )
    mcp: FastMCP = FastMCP(name="test")
    chat.register(mcp, settings, client)

    with pytest.raises(ToolError) as caught:
        _call(mcp, {"question": "q"})

    assert "http://auto_ontology.test" in str(caught.value)
    assert "frontend.internal" not in str(caught.value)


def test_names_the_knob_when_a_run_times_out() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow")

    with pytest.raises(ToolError, match="AUTO_ONTOLOGY_MCP_CHAT_TIMEOUT_S"):
        _call(_server(handler, chat_timeout_s=5.0), {"question": "q"})


def test_sends_only_the_question_when_nothing_else_is_given() -> None:
    # conversation_id changes backend behaviour and permissions; sending it as
    # a null is not the same as omitting it.
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            content=_sse({"type": "result", "answer": _ANSWER}).encode(),
            headers={"content-type": "text/event-stream"},
        )

    _call(_server(handler), {"question": "how many?"})

    assert captured == {"question": "how many?"}


def test_forwards_the_conversation_when_given() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            content=_sse({"type": "result", "answer": _ANSWER}).encode(),
            headers={"content-type": "text/event-stream"},
        )

    _call(
        _server(handler),
        {
            "question": "how many?",
            "conversation_id": "3f2504e0-4f89-41d3-9a0c-0305e82c3301",
        },
    )

    assert captured["conversation_id"] == "3f2504e0-4f89-41d3-9a0c-0305e82c3301"


def test_requests_sql_without_execution() -> None:
    draft = {
        "response": "Counts customers.",
        "sql_code": "SELECT COUNT(*) FROM customers",
        "execution_disabled": True,
        "assumptions": "All statuses.",
        "sql_response_from_db": [],
        "citations": {"cited": ["c1#14"], "read": ["c1#14"]},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {
            "question": "How many?",
            "execute": False,
        }
        return _stream(_sse({"type": "result", "answer": draft, "target_db": "shop"}))(
            request
        )

    result = _call(_server(handler), {"question": "How many?", "execute": False})

    assert result.data.execution_disabled is True
    assert result.data.target_db == "shop"
    assert result.data.citations is not None
    assert result.data.citations.read == ["c1#14"]
    assert result.data.sql == draft["sql_code"]
    assert result.data.assumptions == draft["assumptions"]
    assert result.data.answer == draft["response"]
    assert result.data.rows == []
    assert result.data.row_count == 0


def test_does_not_forward_a_legacy_servers_executed_answer() -> None:
    mcp = _server(_stream(_sse({"type": "result", "answer": _ANSWER})))

    with pytest.raises(ToolError, match="may already have run"):
        _call(mcp, {"question": "How many?", "execute": False})


def test_forwards_evidence_separately_from_question() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            content=_sse({"type": "result", "answer": _ANSWER}).encode(),
            headers={"content-type": "text/event-stream"},
        )

    _call(
        _server(handler),
        {
            "question": "how many?",
            "evidence": "active refers to customers.status",
        },
    )

    assert captured == {
        "question": "how many?",
        "evidence": "active refers to customers.status",
    }


def test_the_database_cannot_be_pinned_by_a_caller() -> None:
    # target_db exists on the API for benchmarking. Exposing it would invite an
    # agent to route around the semantic layer, so the tool has no such
    # parameter and a caller passing one is rejected rather than silently
    # ignored.
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("the request should never be sent")

    with pytest.raises(ToolError):
        _call(_server(handler), {"question": "how many?", "target_db": "sales"})


def test_forwards_checked_conversation_citations() -> None:
    answer = {
        "response": "The agreed cap is 4,800.",
        "sql_code": "",
        "citations": {
            "cited": ["c1#14", "c1#33", "note", "c1#15", "c1#99"],
            "read": ["c1#14", "note"],
            "noted": ["c1#33"],
            "unread": ["c1#15"],
            "unseen": ["c1#99"],
        },
    }
    mcp = _server(_stream(_sse({"type": "result", "answer": answer})))

    result = _call(mcp, {"question": "What cap did we agree?"})

    assert result.data.citations is not None
    assert result.data.citations.cited == ["c1#14", "c1#33", "note", "c1#15", "c1#99"]
    assert result.data.citations.read == ["c1#14", "note"]
    assert result.data.citations.noted == ["c1#33"]
    assert result.data.citations.unread == ["c1#15"]
    assert result.data.citations.unseen == ["c1#99"]


@pytest.mark.parametrize(
    "raw_citations",
    [
        None,
        {},
        {"cited": [], "read": [], "noted": [], "unread": [], "unseen": []},
        {"cited": [], "read": ["c1#14"]},
        {"cited": "c1#14", "read": "c1#14"},
        "c1#14",
        ["c1#14"],
    ],
)
def test_absent_empty_or_malformed_citations_yield_none(raw_citations: Any) -> None:
    answer = dict(_ANSWER)
    if raw_citations is not None:
        answer["citations"] = raw_citations
    mcp = _server(_stream(_sse({"type": "result", "answer": answer})))

    result = _call(mcp, {"question": "q"})

    assert result.data.citations is None


def test_sanitizes_citations_without_transcript_text_or_promoting_unseen() -> None:
    answer = {
        "response": "The agreed cap is 4,800.",
        "sql_code": "",
        "citations": {
            "cited": ["c1#14", "c1#99", "c1#15", {"text": "SECRET TURN"}],
            "read": ["c1#14", "c1#99", "c1#fabricated"],
            "noted": [],
            "unread": ["c1#15"],
            "unseen": ["c1#99"],
            "text": "TOP SECRET TRANSCRIPT",
            "excerpt": "ASKED: secret",
        },
    }
    mcp = _server(_stream(_sse({"type": "result", "answer": answer})))

    result = _call(mcp, {"question": "q"})

    assert result.data.citations is not None
    assert result.data.citations.cited == ["c1#14", "c1#99", "c1#15"]
    assert result.data.citations.read == ["c1#14"]
    assert result.data.citations.noted == []
    assert result.data.citations.unread == ["c1#15"]
    assert result.data.citations.unseen == ["c1#99"]
    assert result.structured_content["citations"] == {
        "cited": ["c1#14", "c1#99", "c1#15"],
        "read": ["c1#14"],
        "noted": [],
        "unread": ["c1#15"],
        "unseen": ["c1#99"],
    }
    assert "SECRET" not in json.dumps(result.structured_content)


def test_receipt_filters_prose_even_in_unseen_without_rewriting_locators() -> None:
    prose = "The fictional booking moved to Elm."
    turn = "東京 予約/Été#A#01"
    citations = {
        "cited": ["booking#1", prose, turn, "note", turn, "unknown#404"],
        "read": ["booking#1", prose, "note", turn, turn],
        "unseen": [prose, turn],
    }
    answer = {**_ANSWER, "citations": citations}
    mcp = _server(_stream(_sse({"type": "result", "answer": answer})))
    result = _call(mcp, {"question": "q"})
    assert result.structured_content["citations"] == {
        "cited": ["booking#1", turn, "note", turn, "unknown#404"],
        "read": ["booking#1", "note", turn],
        "noted": [],
        "unread": [],
        "unseen": [turn, "unknown#404"],
    }


def test_checked_locator_whitespace_matches_the_episode() -> None:
    cited = ["  note ", "  booking#1  ", "  unknown#7 ", " unverified prose "]
    raw = {"cited": cited, "read": cited[:2], "unseen": cited[2:]}
    receipt = chat._parse_citations(raw)
    assert receipt is not None
    assert receipt.read == ["note", "booking#1"]
    assert receipt.unseen == ["unknown#7"]


def test_receipt_rejects_malformed_or_disguised_locators() -> None:
    class Disguised(str):
        def __str__(self) -> str:
            return "private prose"

    invalid = [
        Disguised("booking#1"),
        "#1",
        "   #1",
        "booking#",
        "booking#1 private prose",
        "private\nbooking#1",
        "private\u202ebooking#1",
        "booking#²",
        "x" * 512 + "#1",
    ]
    assert chat._parse_citations({"cited": invalid, "unseen": invalid}) is None


def test_unclassified_cited_locator_lands_in_unseen_not_evidence() -> None:
    answer = {
        "response": "Unbacked claim.",
        "sql_code": "",
        "citations": {"cited": ["c1#404"]},
    }
    mcp = _server(_stream(_sse({"type": "result", "answer": answer})))

    result = _call(mcp, {"question": "q"})

    assert result.data.citations is not None
    assert result.data.citations.read == []
    assert result.data.citations.noted == []
    assert result.data.citations.unread == []
    assert result.data.citations.unseen == ["c1#404"]


def test_sequential_calls_do_not_carry_prior_citations_into_next_reply() -> None:
    responses = iter(
        [
            _sse(
                {
                    "type": "result",
                    "answer": {
                        "response": "First.",
                        "citations": {
                            "cited": ["c1#14"],
                            "read": ["c1#14"],
                            "noted": [],
                            "unread": [],
                            "unseen": [],
                        },
                    },
                }
            ),
            _sse({"type": "result", "answer": _ANSWER}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=next(responses).encode(),
            headers={"content-type": "text/event-stream"},
        )

    mcp = _server(handler)

    first = _call(mcp, {"question": "first?"})
    second = _call(mcp, {"question": "second?"})

    assert first.data.citations is not None
    assert first.data.citations.read == ["c1#14"]
    assert second.data.citations is None


def test_error_after_result_raises_instead_of_returning_citations() -> None:
    mcp = _server(
        _stream(
            _sse(
                {
                    "type": "result",
                    "answer": {
                        "response": "Partial.",
                        "citations": {
                            "cited": ["c1#14"],
                            "read": ["c1#14"],
                            "noted": [],
                            "unread": [],
                            "unseen": [],
                        },
                    },
                },
                {"type": "error", "message": "stream aborted"},
            )
        )
    )

    with pytest.raises(ToolError, match="stream aborted"):
        _call(mcp, {"question": "q"})


def test_non_dict_result_answer_degrades_cleanly_without_citations() -> None:
    mcp = _server(_stream(_sse({"type": "result", "answer": "not-a-dict"})))

    result = _call(mcp, {"question": "q"})

    assert result.data.answer == ""
    assert result.data.citations is None
