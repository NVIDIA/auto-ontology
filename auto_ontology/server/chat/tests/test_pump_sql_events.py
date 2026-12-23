# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``_pump``'s handling of the live ``sql`` event.

The event is what lets the UI show the query while it runs; the pump also
remembers the last one so the failure paths — which produce an answer with no
``sql_code`` at all — still persist the query the user watched.
"""

import threading
import uuid
from typing import Any, Iterator

import pytest

from auto_ontology.server.chat import router


@pytest.fixture(name="persisted")
def persisted_fixture(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Capture assistant-turn writes instead of hitting Postgres."""

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        router,
        "persist_assistant_result",
        lambda **kwargs: calls.append(kwargs),
    )
    # The chart step needs an executed result and an LLM; neither is under
    # test here, and `_release` would hand a fake worker back to the pool.
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(router, "_release", lambda _slot: None)
    return calls


def _run_pump(events: list[dict[str, Any]]) -> router._Slot:
    """Drain ``events`` through ``_pump`` and return the slot it filled."""

    class _FakeWorker:
        def events(self) -> Iterator[dict[str, Any]]:
            return iter(events)

    slot = router._Slot(
        key="user:conv",
        worker=_FakeWorker(),  # type: ignore[arg-type]
        user_id="user",
        conversation_id=uuid.uuid4(),
        analytics_id="analytics",
        question="how many orders?",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        question_message_id="question-row",
    )
    router._pump(slot)
    return slot


def test_sql_event_reaches_the_client_buffer(
    persisted: list[dict[str, Any]],
) -> None:
    """It is replayed like any other event, so a reattached tab sees it too."""

    slot = _run_pump(
        [
            {"type": "sql", "node": "construct_sql_from_candidates", "sql": "SELECT 1"},
            {"type": "result", "answer": {"response": "1", "sql_code": "SELECT 1"}},
        ]
    )

    assert {
        "type": "sql",
        "node": "construct_sql_from_candidates",
        "sql": "SELECT 1",
    } in slot.buffer


def test_error_persists_the_last_streamed_sql(
    persisted: list[dict[str, Any]],
) -> None:
    """An ``error`` event carries no SQL of its own — without the fallback the
    query the user just watched fail would vanish on reload."""

    _run_pump(
        [
            {"type": "sql", "node": "construct_sql_from_candidates", "sql": "SELECT a"},
            {"type": "sql", "node": "reconstruct_sql", "sql": "SELECT b"},
            {"type": "error", "message": "Agent failed: boom"},
        ]
    )

    assert persisted[0]["sql_code"] == "SELECT b"
    assert persisted[0]["response"] == "Agent failed: boom"


def test_answer_without_sql_falls_back_to_the_last_attempt(
    persisted: list[dict[str, Any]],
) -> None:
    """``unconstructable_sql_response`` answers prose only, after several
    attempts the user saw."""

    _run_pump(
        [
            {"type": "sql", "node": "construct_sql_from_candidates", "sql": "SELECT a"},
            {"type": "result", "answer": {"response": "SQL can't be constructed."}},
        ]
    )

    assert persisted[0]["sql_code"] == "SELECT a"


def test_answer_sql_wins_over_the_streamed_one(
    persisted: list[dict[str, Any]],
) -> None:
    """A successful run persists exactly what the answer reports."""

    _run_pump(
        [
            {"type": "sql", "node": "reconstruct_sql", "sql": "SELECT stale"},
            {
                "type": "result",
                "answer": {"response": "ok", "sql_code": "SELECT final"},
            },
        ]
    )

    assert persisted[0]["sql_code"] == "SELECT final"


class _FakePool:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def replace(self, _worker: object) -> None:
        self.calls.append("replace")

    def return_alive(self, _worker: object) -> None:
        self.calls.append("return_alive")


def _release_through(
    monkeypatch: pytest.MonkeyPatch, events: Iterator[dict[str, Any]]
) -> list[str]:
    """Run ``_pump`` with the real ``_release`` and report what the pool was told."""

    pool = _FakePool()
    monkeypatch.setattr(router, "persist_assistant_result", lambda **_kwargs: None)
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    class _FakeWorker:
        def events(self) -> Iterator[dict[str, Any]]:
            return events

    slot = router._Slot(
        key=f"user:{uuid.uuid4()}",
        worker=_FakeWorker(),  # type: ignore[arg-type]
        user_id="user",
        conversation_id=uuid.uuid4(),
        analytics_id="analytics",
        question="how many orders?",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    router._pump(slot)
    return pool.calls


def test_a_worker_error_retires_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed worker must not be handed to the next question, which may be
    another user's."""

    def failing() -> Iterator[dict[str, Any]]:
        yield {"type": "step", "phase": "start", "node": "react_sql_agent"}
        raise RuntimeError("boom")

    assert _release_through(monkeypatch, failing()) == ["replace"]


def test_a_finished_run_returns_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _release_through(
        monkeypatch, iter([{"type": "result", "answer": {"response": "ok"}}])
    )

    assert calls == ["return_alive"]


def test_result_persists_the_database_it_ran_against(
    persisted: list[dict[str, Any]],
) -> None:
    _run_pump(
        [
            {
                "type": "result",
                "answer": {"response": "ok", "sql_code": "SELECT 1"},
                "target_db": "sales",
            },
        ]
    )

    assert persisted[0]["target_db"] == "sales"


def test_error_persists_no_database(
    persisted: list[dict[str, Any]],
) -> None:
    """A stored database marks a turn as answered; an error message is not one."""

    _run_pump(
        [
            {"type": "sql", "node": "reconstruct_sql", "sql": "SELECT a"},
            {"type": "error", "message": "Agent failed: boom"},
        ]
    )

    assert persisted[0]["target_db"] is None


def test_no_sql_event_leaves_the_turn_unchanged(
    persisted: list[dict[str, Any]],
) -> None:
    """A run that never produced SQL persists none — not an empty string."""

    _run_pump([{"type": "error", "message": "boom"}])

    assert persisted[0]["sql_code"] is None


def test_explanation_event_lands_after_charts_and_persists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Message 3 runs after Message 2 and lands in the slot buffer + Postgres."""

    persisted_m3: list[dict[str, Any]] = []
    monkeypatch.setattr(router, "persist_assistant_result", lambda **_kwargs: None)
    monkeypatch.setattr(router, "persist_result_message", lambda **_kwargs: None)
    monkeypatch.setattr(
        router,
        "persist_explanation_message",
        lambda **kwargs: persisted_m3.append(kwargs) or True,
    )
    monkeypatch.setattr(
        router, "is_flag_enabled", lambda key: key == "result_explanation_enabled"
    )
    monkeypatch.setattr(
        router,
        "_build_charts_event",
        lambda _slot, _ans: {
            "type": "charts",
            "content": "",
            "sql_response": '[{"x": 1}]',
        },
    )
    monkeypatch.setattr(
        router,
        "explain_sql_results",
        lambda **_kwargs: "**Explanation:** One row where x = 1.",
    )
    monkeypatch.setattr(router, "_non_reasoning_llm", object())
    monkeypatch.setattr(router, "_release", lambda _slot: None)

    slot = _run_pump(
        [
            {
                "type": "result",
                "answer": {
                    "response": "x = 1.",
                    "sql_code": "SELECT 1 AS x",
                    "sql_response_from_db": ['[{"x": 1}]'],
                },
            }
        ]
    )

    event_types = [e.get("type") for e in slot.buffer]
    assert event_types == ["result", "charts", "explanation"]
    assert persisted_m3[0]["content"] == "**Explanation:** One row where x = 1."
    assert persisted_m3[0]["question_message_id"] == "question-row"


def test_explanation_is_skipped_when_flag_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off by default: no model call and no Message 3 without the flag."""

    calls: list[dict[str, Any]] = []

    monkeypatch.setattr(router, "persist_assistant_result", lambda **_kwargs: None)
    monkeypatch.setattr(
        router,
        "_build_charts_event",
        lambda _slot, _ans: {
            "type": "charts",
            "content": "",
            "sql_response": '[{"x": 1}]',
        },
    )
    monkeypatch.setattr(
        router, "explain_sql_results", lambda **kwargs: calls.append(kwargs) or "x"
    )
    monkeypatch.setattr(router, "is_flag_enabled", lambda _key: False)
    monkeypatch.setattr(router, "_non_reasoning_llm", object())
    monkeypatch.setattr(router, "_release", lambda _slot: None)

    slot = _run_pump(
        [
            {
                "type": "result",
                "answer": {
                    "response": "x = 1.",
                    "sql_code": "SELECT 1 AS x",
                    "sql_response_from_db": ['[{"x": 1}]'],
                },
            }
        ]
    )

    assert calls == []
    assert [e.get("type") for e in slot.buffer] == ["result", "charts"]


def test_explanation_is_not_streamed_after_a_newer_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write refused because the conversation moved on is not streamed either."""

    monkeypatch.setattr(router, "persist_assistant_result", lambda **_kwargs: None)
    monkeypatch.setattr(router, "persist_explanation_message", lambda **_kwargs: False)
    monkeypatch.setattr(
        router,
        "_build_charts_event",
        lambda _slot, _ans: {
            "type": "charts",
            "content": "",
            "sql_response": '[{"x": 1}]',
        },
    )
    monkeypatch.setattr(router, "explain_sql_results", lambda **_kwargs: "Late.")
    monkeypatch.setattr(router, "is_flag_enabled", lambda _key: True)
    monkeypatch.setattr(router, "_non_reasoning_llm", object())
    monkeypatch.setattr(router, "_release", lambda _slot: None)

    slot = _run_pump(
        [
            {
                "type": "result",
                "answer": {
                    "response": "x = 1.",
                    "sql_code": "SELECT 1 AS x",
                    "sql_response_from_db": ['[{"x": 1}]'],
                },
            }
        ]
    )

    assert [e.get("type") for e in slot.buffer] == ["result", "charts"]


def test_explanation_is_not_streamed_when_persisting_it_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explanation a reload could not bring back is not shown live either."""

    def _store_down(**_kwargs: Any) -> bool:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(router, "persist_assistant_result", lambda **_kwargs: None)
    monkeypatch.setattr(router, "persist_explanation_message", _store_down)
    monkeypatch.setattr(
        router,
        "_build_charts_event",
        lambda _slot, _ans: {
            "type": "charts",
            "content": "",
            "sql_response": '[{"x": 1}]',
        },
    )
    monkeypatch.setattr(router, "explain_sql_results", lambda **_kwargs: "Lost.")
    monkeypatch.setattr(router, "is_flag_enabled", lambda _key: True)
    monkeypatch.setattr(router, "_non_reasoning_llm", object())
    monkeypatch.setattr(router, "_release", lambda _slot: None)

    slot = _run_pump(
        [
            {
                "type": "result",
                "answer": {
                    "response": "x = 1.",
                    "sql_code": "SELECT 1 AS x",
                    "sql_response_from_db": ['[{"x": 1}]'],
                },
            }
        ]
    )

    assert [e.get("type") for e in slot.buffer] == ["result", "charts"]
