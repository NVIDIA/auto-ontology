# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""``_pump``'s handling of the live ``sql`` event.

The event is what lets the UI show the query while it runs; the pump also
remembers the last one so the failure paths - which produce an answer with no
``sql_code`` at all - still persist the query the user watched.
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


def _row(
    role: str,
    content: str,
    *,
    sql_code: str | None = None,
    sql_response: str | None = None,
) -> dict:
    return {
        "role": role,
        "content": content,
        "sql_code": sql_code,
        "sql_response": sql_response,
    }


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
    """An ``error`` event carries no SQL of its own - without the fallback the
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


def test_generation_stored_on_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that the slot's generation field is set correctly when
    prepare_conversation returns a generation, and that _pump passes it
    to persist_assistant_result.

    This is a structural test that confirms the generation flow works.
    """

    import uuid

    calls: list[dict[str, Any]] = []

    def mock_persist_assistant_result(
        *,
        conversation_id: uuid.UUID,
        user_id: str,
        analytics_id: str,
        response: str,
        sql_code: str | None,
        target_db: str | None = None,
        generation: uuid.UUID | None = None,
    ) -> None:
        calls.append(
            {
                "conversation_id": str(conversation_id),
                "user_id": user_id,
                "response": response,
                "sql_code": sql_code,
                "target_db": target_db,
                "generation": str(generation) if generation else None,
            }
        )

    # Monkeypatch persist_assistant_result before running _pump
    monkeypatch.setattr(router, "persist_assistant_result", mock_persist_assistant_result)
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(router, "_release", lambda _slot: None)

    # Create a slot with a generation (simulating what chat_completions does
    # after prepare_conversation returns). Use a fresh conversation_id so
    # the slot is not in _active_slots.
    generation = uuid.uuid4()
    slot = router._Slot(
        key=f"user:{uuid.uuid4()}",
        worker=lambda: None,  # type: ignore[arg-type]
        user_id="user",
        conversation_id=uuid.uuid4(),
        analytics_id="analytics",
        question="how many orders?",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        generation=generation,
    )

    # Run _pump with events that would trigger persistence
    class _FakeWorker:
        def events(self):
            return iter(
                [
                    {"type": "sql", "node": "construct_sql_from_candidates", "sql": "SELECT 1"},
                    {
                        "type": "result",
                        "answer": {"response": "1", "sql_code": "SELECT 1"},
                    },
                ]
            )

    slot.worker = _FakeWorker()
    router._pump(slot)

    # The mock should have captured the generation
    assert len(calls) == 1, f"Expected 1 persistence call, got {len(calls)}"
    assert calls[0]["generation"] == str(generation), (
        f"Expected generation {generation} in persistence call, "
        f"got {calls[0].get('generation')}"
    )


def test_generation_mismatch_rejects_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a conversation's generation UUID changes (e.g. deleted and recreated),
    late assistant answers from the old generation are rejected.

    This reproduces the race condition from issue #1115: an in-flight request
    that started with generation G1 continues running after the conversation
    is deleted and recreated with generation G2. When the old request's
    ``_pump`` calls ``persist_assistant_result``, the generation check fails
    and the answer is not persisted to the new conversation.
    """

    import uuid

    calls: list[dict[str, Any]] = []

    def mock_persist_assistant_result(
        *,
        conversation_id: uuid.UUID,
        user_id: str,
        analytics_id: str,
        response: str,
        sql_code: str | None,
        target_db: str | None = None,
        generation: uuid.UUID | None = None,
    ) -> None:
        # Generation mismatch — reject the persistence
        if generation is not None:
            raise Exception(
                f"ConversationAccessError: generation {generation} does not match "
                "(stale generation from deleted chat)"
            )
        # No generation provided — allow (backward compatibility)
        calls.append(
            {
                "conversation_id": str(conversation_id),
                "user_id": user_id,
                "response": response,
                "sql_code": sql_code,
                "target_db": target_db,
            }
        )

    # Monkeypatch persist_assistant_result before running _pump
    monkeypatch.setattr(router, "persist_assistant_result", mock_persist_assistant_result)
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(router, "_release", lambda _slot: None)

    # Create a slot with a stale generation (simulating old generation
    # before conversation was deleted and recreated)
    stale_gen = uuid.uuid4()
    slot = router._Slot(
        key=f"user:{uuid.uuid4()}",
        worker=lambda: None,  # type: ignore[arg-type]
        user_id="user",
        conversation_id=uuid.uuid4(),
        analytics_id="analytics",
        question="how many orders?",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        generation=stale_gen,  # Slot has stale generation
    )

    # Run _pump with events that would trigger persistence
    class _FakeWorker:
        def events(self):
            return iter(
                [
                    {"type": "sql", "node": "construct_sql_from_candidates", "sql": "SELECT 1"},
                    {
                        "type": "result",
                        "answer": {"response": "1", "sql_code": "SELECT 1"},
                    },
                ]
            )

    slot.worker = _FakeWorker()
    router._pump(slot)

    # Persistence should have been REJECTED due to generation mismatch
    # (the mock raises Exception when generation is not None)
    # Since _pump catches the Exception internally, no call should have been added
    assert len(calls) == 0, (
        f"Expected 0 persistence calls due to generation mismatch, "
        f"but got {len(calls)}: {calls}"
    )
