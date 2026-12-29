# SPDX-FileCopyrightText: Copyright (c) 2026 deepinsight coder
# SPDX-License-Identifier: Apache-2.0

"""``deadline_s`` on a chat question: what the client gets, and only once.

The clock is a fake unless a test says otherwise, so nothing here waits for a
deadline. ``test_worker.py`` has the tests with a real worker process.
"""

import json
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.infra import deadline
from auto_ontology.retrieval.text_to_sql.visualization import Visualization
from auto_ontology.server.chat import router
from auto_ontology.server.chat.conversation_dal import (
    PreparedConversation,
    _rows_to_history,
)

STEP = {"type": "step", "phase": "start", "node": "react_sql_agent"}
SQL = {"type": "sql", "node": "react_sql_agent", "sql": "SELECT 1"}
RESULT = {
    "type": "result",
    "answer": {
        "response": "one",
        "sql_code": "SELECT 1",
        "sql_response_from_db": "[1]",
    },
    "target_db": "sales",
}
TIMED_OUT = {
    "type": "error",
    "code": "deadline_exceeded",
    "message": "Agent failed: the question was not answered within its 8s deadline.",
    "deadline_s": 8.0,
}


class _Clock:
    """Stands in for ``time`` in the router and in ``deadline``; only a test moves it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, _seconds: float) -> None:
        time.sleep(0.001)


class _Worker:
    """Yields *script*, a list of (seconds it took, item), moving the clock."""

    def __init__(self, clock: _Clock, script: list[tuple[float, Any]]) -> None:
        self.clock = clock
        self.script = script
        self.submitted: list[dict[str, Any]] = []
        # What happens while the worker is given time to stop its statement.
        self.while_winding_down: Callable[[], None] = lambda: None
        self.wound_down = False

    def submit(self, _question: str, **kwargs: Any) -> None:
        self.submitted.append(kwargs)

    def events(self) -> Iterator[dict[str, Any] | None]:
        for seconds, item in self.script:
            self.clock.now += seconds
            yield item

    def wind_down(self) -> None:
        self.wound_down = True
        self.while_winding_down()


class _Pool:
    """Hands out *workers* in order, ``None`` standing for a missed deadline."""

    def __init__(self, workers: list[_Worker | None]) -> None:
        self.workers = workers
        self.acquired_with: list[float | None] = []
        self.calls: list[tuple[str, Any]] = []

    def acquire(self, deadline_at: float | None = None) -> _Worker | None:
        self.acquired_with.append(deadline_at)
        return self.workers.pop(0)

    def replace(self, worker: _Worker) -> None:
        self.calls.append(("replace", worker))

    def return_alive(self, worker: _Worker) -> None:
        self.calls.append(("return_alive", worker))


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(router, "time", fake)
    monkeypatch.setattr(deadline, "time", fake)
    return fake


@pytest.fixture
def persisted(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Every message written for a turn, the chart or table bubble included."""
    calls: list[dict[str, Any]] = []
    for name in (
        "persist_assistant_result",
        "persist_analytics_result",
        "persist_result_message",
    ):
        monkeypatch.setattr(router, name, lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(router, "is_flag_enabled", lambda _key: True)
    monkeypatch.setattr(router, "_non_reasoning_llm", object())
    monkeypatch.setattr(
        router, "analyze_and_visualize", lambda **_kwargs: Visualization()
    )
    return calls


@pytest.fixture
def pool(monkeypatch: pytest.MonkeyPatch) -> _Pool:
    fake = _Pool([])
    monkeypatch.setattr(router, "get_pool", lambda: fake)
    return fake


def _slot(worker: _Worker | None, now: float, deadline_s: float | None) -> router._Slot:
    slot = router._Slot(
        key=f"user:{uuid.uuid4()}",
        worker=worker,  # type: ignore[arg-type]
        user_id="user",
        conversation_id=uuid.uuid4(),
        analytics_id="analytics",
        question="how many orders?",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        deadline_s=deadline_s,
        deadline_at=None if deadline_s is None else now + deadline_s,
    )
    slot.client_alive.set()
    return slot


def _pump(
    clock: _Clock, script: list[tuple[float, Any]], deadline_s: float | None = 8.0
) -> tuple[router._Slot, _Worker]:
    worker = _Worker(clock, script)
    slot = _slot(worker, clock.now, deadline_s)
    router._pump(slot)
    return slot, worker


# ----------------------------------------------------------------------
# One outcome per run
# ----------------------------------------------------------------------


def test_a_question_past_its_deadline_ends_in_one_timeout(
    clock: _Clock, persisted: list[dict[str, Any]], pool: _Pool
) -> None:
    slot, worker = _pump(clock, [(1, STEP), (1, SQL), (5, None), (1, None), (1, STEP)])

    assert [event["type"] for event in slot.buffer] == ["step", "sql", "error"]
    assert slot.buffer[-1] == TIMED_OUT
    assert worker.wound_down
    assert pool.calls == [("replace", worker)]


def test_the_client_does_not_wait_for_the_worker_to_wind_down(
    clock: _Clock, persisted: list[dict[str, Any]], pool: _Pool
) -> None:
    """The worker may be cancelling its statement; the question is over anyway."""
    worker = _Worker(clock, [(8, None)])
    slot = _slot(worker, clock.now, 8.0)
    router._active_slots[slot.key] = slot
    seen: list[tuple[Any, ...]] = []
    worker.while_winding_down = lambda: seen.append(
        (
            list(slot.buffer),
            len(persisted),
            slot.key in router._active_slots,
            slot.finished.is_set(),
            list(pool.calls),
        )
    )

    router._pump(slot)

    assert seen == [([TIMED_OUT], 1, False, True, [])]
    assert pool.calls == [("replace", worker)]


def test_a_stop_that_lands_while_the_worker_winds_down_changes_nothing(
    clock: _Clock, persisted: list[dict[str, Any]], pool: _Pool
) -> None:
    """It, or a question taking the slot over, found the run just before it ended."""
    worker = _Worker(clock, [(8, None)])
    slot = _slot(worker, clock.now, 8.0)

    def late_stop() -> None:
        slot.cancelled.set()
        router._release(slot)

    worker.while_winding_down = late_stop
    router._pump(slot)

    assert slot.buffer == [TIMED_OUT]
    assert len(persisted) == 1
    assert pool.calls == [("replace", worker)]


def test_a_timed_out_turn_is_kept_but_not_used_as_context(
    clock: _Clock, persisted: list[dict[str, Any]], pool: _Pool
) -> None:
    """Fed back to the model, the timeout message would read as an answer."""
    _pump(clock, [(1, SQL), (8, None)])

    [turn] = persisted
    assert turn["sql_code"] == "SELECT 1"
    assert turn["target_db"] is None
    row = {"sql_code": turn["sql_code"], "sql_response": None}
    assert (
        _rows_to_history(
            [
                {**row, "role": "user", "content": "how many orders?"},
                {**row, "role": "assistant", "content": turn["response"]},
            ]
        )
        == []
    )


def test_a_result_read_after_the_deadline_is_not_delivered(
    clock: _Clock, persisted: list[dict[str, Any]], pool: _Pool
) -> None:
    slot, _ = _pump(clock, [(8, RESULT)])

    assert slot.buffer == [TIMED_OUT]
    assert [turn["response"] for turn in persisted] == [TIMED_OUT["message"]]


def test_a_result_read_in_time_is_the_only_outcome(
    clock: _Clock, persisted: list[dict[str, Any]], pool: _Pool
) -> None:
    """The deadline passing before the worker says it is done changes nothing."""
    slot, worker = _pump(clock, [(7.9, RESULT), (60, None)])

    assert [event["type"] for event in slot.buffer] == ["result", "charts"]
    assert not worker.wound_down
    assert pool.calls == [("return_alive", worker)]


def test_a_failure_in_time_is_the_only_outcome(
    clock: _Clock, persisted: list[dict[str, Any]], pool: _Pool
) -> None:
    failure = {"type": "error", "message": "Agent failed after react_sql_agent: x"}

    slot, _ = _pump(clock, [(7.9, failure), (60, None)])

    assert slot.buffer == [failure]


def test_without_a_deadline_a_run_may_take_any_time(
    clock: _Clock, persisted: list[dict[str, Any]], pool: _Pool
) -> None:
    slot, worker = _pump(clock, [(1e6, None), (1e6, RESULT)], deadline_s=None)

    assert slot.buffer[0] == RESULT
    assert pool.calls == [("return_alive", worker)]


def test_a_worker_that_gives_up_early_is_a_timeout_too(
    clock: _Clock, persisted: list[dict[str, Any]], pool: _Pool
) -> None:
    """It stops as soon as the next retry could not finish in time."""
    gave_up = {"type": "error", "code": deadline.DEADLINE_EXCEEDED}

    slot, worker = _pump(clock, [(3, gave_up)])

    assert slot.buffer == [TIMED_OUT]
    assert pool.calls == [("replace", worker)]


@pytest.mark.parametrize("error", [None, RuntimeError("worker exited")])
def test_a_worker_lost_at_the_deadline_is_a_timeout(
    clock: _Clock,
    persisted: list[dict[str, Any]],
    pool: _Pool,
    error: Exception | None,
) -> None:
    worker = _Worker(clock, [])
    slot = _slot(worker, clock.now, 8.0)

    def lost() -> Iterator[Any]:
        yield STEP
        clock.now += 8
        if error is not None:
            raise error

    worker.events = lost  # type: ignore[method-assign]
    router._pump(slot)

    assert [event["type"] for event in slot.buffer] == ["step", "error"]
    assert slot.buffer[-1] == TIMED_OUT
    assert pool.calls == [("replace", worker)]


@pytest.mark.parametrize(
    ("script", "deadline_s", "until"),
    [
        # An answer is saved in two steps, its table being the second.
        ([(2, RESULT)], 8.0, [1008.0, 1008.0]),
        ([(7.5, RESULT)], 8.0, [1008.5, 1008.5]),
        ([(9, None)], 8.0, [1010.0]),
        ([(9, RESULT)], None, [None, None]),
    ],
)
@pytest.mark.parametrize("stateless", [False, True])
def test_a_turn_is_saved_by_the_deadline_or_within_a_moment(
    clock: _Clock,
    persisted: list[dict[str, Any]],
    pool: _Pool,
    script: list[tuple[float, Any]],
    deadline_s: float | None,
    until: list[float | None],
    stateless: bool,
) -> None:
    """The stream waits for it, so a stuck database must not hold it up."""
    slot = _slot(_Worker(clock, script), clock.now, deadline_s)
    if stateless:
        # Without a conversation there is no table to save.
        slot.conversation_id = None
        until = until[:1]

    router._pump(slot)

    assert [turn["until"] for turn in persisted] == until


@pytest.mark.parametrize(
    ("script", "silent", "events"),
    [
        ([(9, None)], "persist_assistant_result", ["error"]),
        ([(7.95, RESULT)], "persist_assistant_result", ["result", "charts"]),
        ([(7.95, RESULT)], "is_flag_enabled", ["result", "charts"]),
        ([(7.95, RESULT)], "persist_result_message", ["result", "charts"]),
    ],
)
def test_a_database_that_never_answers_holds_nothing_up(
    clock: _Clock,
    persisted: list[dict[str, Any]],
    pool: _Pool,
    monkeypatch: pytest.MonkeyPatch,
    script: list[tuple[float, Any]],
    silent: str,
    events: list[str],
) -> None:
    """Its own limit is no help when the connection to it has gone silent."""
    hang_up, returned = threading.Event(), threading.Event()

    def never_answers(*_args: Any, **_kwargs: Any) -> None:
        hang_up.wait(5)
        returned.set()

    monkeypatch.setattr(router, silent, never_answers)
    monkeypatch.setattr(router, "_LATE_SAVE_S", 0.05)

    slot, _worker = _pump(clock, script)

    assert not returned.is_set()
    assert [event["type"] for event in slot.buffer] == events
    assert slot.finished.is_set()
    hang_up.set()


@pytest.mark.parametrize("fails", [False, True])
def test_only_a_failed_save_is_followed_by_another(
    clock: _Clock,
    persisted: list[dict[str, Any]],
    pool: _Pool,
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
) -> None:
    """After one left behind, both would end up in the conversation later on."""
    hang_up = threading.Event()
    saved: list[str] = []

    def save(*, response: str, **_kwargs: Any) -> None:
        saved.append(response)
        if fails:
            raise ConnectionError
        hang_up.wait(5)

    def answers_and_crashes() -> Iterator[Any]:
        clock.now += 7.95
        yield RESULT
        raise RuntimeError("the worker is gone")

    monkeypatch.setattr(router, "persist_assistant_result", save)
    monkeypatch.setattr(router, "_LATE_SAVE_S", 0.05)
    worker = _Worker(clock, [])
    worker.events = answers_and_crashes  # type: ignore[method-assign]

    router._pump(_slot(worker, clock.now, 8.0))

    failure = "Agent stream failed: the worker is gone"
    assert saved == [RESULT["answer"]["response"]] + [failure] * fails
    hang_up.set()


def test_a_disconnected_client_does_not_lift_the_deadline(
    clock: _Clock, persisted: list[dict[str, Any]], pool: _Pool
) -> None:
    slot = _slot(_Worker(clock, [(9, None)]), clock.now, 8.0)
    slot.client_alive.clear()

    router._pump(slot)

    assert slot.buffer == [TIMED_OUT]


def test_stop_before_the_deadline_leaves_no_timeout(
    clock: _Clock, persisted: list[dict[str, Any]], pool: _Pool
) -> None:
    """Stop frees the slot itself; the pump then finds the deadline passed."""
    worker = _Worker(clock, [])
    slot = _slot(worker, clock.now, 8.0)

    def stopped_at_the_deadline() -> Iterator[None]:
        slot.cancelled.set()
        router._release(slot)
        clock.now += 8
        yield None

    worker.events = stopped_at_the_deadline  # type: ignore[method-assign]
    router._pump(slot)

    assert slot.buffer == []
    assert persisted == []
    assert pool.calls == [("replace", worker)]


def test_a_slot_released_from_many_threads_is_released_once(pool: _Pool) -> None:
    """Stop and the deadline can both get there at the same moment."""
    for _ in range(50):
        slot = _slot(_Worker(_Clock(), []), 0.0, 8.0)
        together = threading.Barrier(4)

        def release(slot: router._Slot = slot, gate: Any = together) -> None:
            gate.wait()
            router._release(slot)

        threads = [threading.Thread(target=release) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert len(pool.calls) == 1
        pool.calls.clear()


def test_a_watching_tab_gets_the_same_timeout(
    clock: _Clock, persisted: list[dict[str, Any]], pool: _Pool
) -> None:
    gate = threading.Event()
    worker = _Worker(clock, [])
    slot = _slot(worker, clock.now, 8.0)
    streams: list[list[str]] = []

    def events() -> Iterator[Any]:
        yield STEP
        gate.wait(10)
        clock.now += 8
        yield None

    worker.events = events  # type: ignore[method-assign]
    tabs = [
        threading.Thread(target=lambda: streams.append(list(router._stream_slot(slot))))
        for _ in range(2)
    ]
    pump = threading.Thread(target=router._pump, args=(slot,))
    for thread in (*tabs, pump):
        thread.start()
    gate.set()
    for thread in (*tabs, pump):
        thread.join(10)

    first, second = [
        [frame for frame in stream if frame.startswith("data:")] for stream in streams
    ]
    assert first == second
    assert first[-2:] == [router._sse(TIMED_OUT), "data: [DONE]\n\n"]


# ----------------------------------------------------------------------
# The chart step after an answer
# ----------------------------------------------------------------------


PLAIN_TABLE = {"type": "charts", "content": "", "sql_response": "[1]"}


def _charts_event(slot: router._Slot) -> dict[str, Any] | None:
    return router._build_charts_event(slot, RESULT["answer"])


def test_no_chart_is_written_once_time_is_up(
    clock: _Clock, persisted: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[dict[str, Any]] = []

    def chart(**kwargs: Any) -> Visualization:
        # Recorded, not raised: the chart step swallows whatever fails in it.
        asked.append(kwargs)
        return Visualization()

    monkeypatch.setattr(router, "analyze_and_visualize", chart)
    slot = _slot(None, clock.now, 8.0)
    clock.now += 8

    assert _charts_event(slot) == PLAIN_TABLE
    assert asked == []


def test_a_chart_still_being_written_at_the_deadline_is_left_out(
    persisted: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real clock: the model call cannot be stopped, so it is not waited for."""
    answered, refused = threading.Event(), threading.Event()

    def slow_chart(**_kwargs: Any) -> Visualization:
        answered.wait(30)
        try:
            deadline.check()
        except deadline.DeadlineExceeded:
            refused.set()
            raise
        return Visualization(table_title="Too late")

    monkeypatch.setattr(router, "analyze_and_visualize", slow_chart)

    assert _charts_event(_slot(None, time.monotonic(), 0.2)) == PLAIN_TABLE
    assert not refused.is_set()
    answered.set()
    assert refused.wait(10), "the next model call was not refused"


def test_a_chart_gets_exactly_the_time_its_question_has_left(
    clock: _Clock, persisted: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its thread can start late, or pause between any two readings of the clock."""
    ends_at: list[float] = []

    def reading_takes_a_second() -> float:
        clock.now += 1
        return clock.now

    def chart(**_kwargs: Any) -> Visualization:
        left = deadline.remaining()
        assert left is not None
        ends_at.append(clock.now + left)
        return Visualization()

    monkeypatch.setattr(clock, "monotonic", reading_takes_a_second)
    monkeypatch.setattr(router, "analyze_and_visualize", chart)
    slot = _slot(None, clock.now, 8.0)

    assert _charts_event(slot) == PLAIN_TABLE
    assert ends_at == [slot.deadline_at]


@pytest.mark.parametrize(
    ("made", "content", "sql_response"),
    [
        (Visualization(charts=[{"a": 1}]), "```chart", None),
        (Visualization(table_title="Recent invoices"), "Recent invoices", "[1]"),
    ],
    ids=["chart", "table title"],
)
def test_a_chart_or_table_title_made_in_time_is_sent(
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    made: Visualization,
    content: str,
    sql_response: str | None,
) -> None:
    monkeypatch.setattr(router, "analyze_and_visualize", lambda **_kwargs: made)

    event = _charts_event(_slot(None, time.monotonic(), 60.0))

    assert event is not None and event["content"].startswith(content)
    assert event["sql_response"] == sql_response


@pytest.mark.parametrize("deadline_s", [None, 8.0])
def test_no_chart_is_made_with_charts_turned_off(
    clock: _Clock,
    persisted: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    deadline_s: float | None,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(router, "is_flag_enabled", lambda _key: False)
    monkeypatch.setattr(
        router, "analyze_and_visualize", lambda **kwargs: calls.append(kwargs)
    )

    event = _charts_event(_slot(None, clock.now, deadline_s))

    assert calls == []
    assert event is not None and event["content"] == ""


# ----------------------------------------------------------------------
# The request
# ----------------------------------------------------------------------


@pytest.fixture
def client(
    monkeypatch: pytest.MonkeyPatch,
    clock: _Clock,
    persisted: list[dict[str, Any]],
    pool: _Pool,
) -> TestClient:
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(router, "_subject_token", lambda _request: None)
    monkeypatch.setattr(
        router,
        "prepare_conversation",
        lambda **_kwargs: PreparedConversation(history=[], analytics_id="a"),
    )
    app = FastAPI()
    app.include_router(router.router)
    return TestClient(app)


def _ask(client: TestClient, **body: Any) -> list[Any]:
    """The events of one question's stream, ``[DONE]`` included."""
    response = client.post(
        "/chat/completions",
        json={"question": "q", **body},
        headers={"x-auto-ontology-user-id": "user"},
    )
    assert response.status_code == 200, response.text
    return _events(response.text)


def _events(stream: str) -> list[Any]:
    frames = [
        line.removeprefix("data: ")
        for line in stream.splitlines()
        if line.startswith("data: ")
    ]
    return [frame if frame == "[DONE]" else json.loads(frame) for frame in frames]


@pytest.mark.parametrize(
    "value",
    ["0", "-1", "3600.5", "NaN", "Infinity", "-Infinity", "1e999"]
    + ["true", "false", '"60"', '"soon"', "[60]"],
)
def test_an_unusable_deadline_is_refused(client: TestClient, value: str) -> None:
    """Python reads NaN and Infinity from JSON but will not write them back, and
    would take ``true`` for one second."""
    response = client.post(
        "/chat/completions",
        content=f'{{"question": "q", "deadline_s": {value}}}',
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["body", "deadline_s"]
    assert "should be" in error["msg"]


@pytest.mark.parametrize("value", [8, 8.0, 0.5, 3600])
def test_whole_and_fractional_seconds_are_accepted(
    client: TestClient, clock: _Clock, pool: _Pool, value: float
) -> None:
    worker = _Worker(clock, [(0, RESULT)])
    pool.workers = [worker]

    assert _ask(client, deadline_s=value) == [RESULT, "[DONE]"]
    assert worker.submitted[0]["deadline_s"] == value


@pytest.mark.parametrize("body", [{}, {"deadline_s": None}])
def test_no_deadline_reaches_the_worker_unless_one_is_asked_for(
    client: TestClient, clock: _Clock, pool: _Pool, body: dict[str, Any]
) -> None:
    worker = _Worker(clock, [(1e6, RESULT)])
    pool.workers = [worker]

    assert _ask(client, **body) == [RESULT, "[DONE]"]
    assert pool.acquired_with == [None]
    assert worker.submitted[0]["deadline_s"] is None


def test_the_worker_is_told_the_seconds_left(
    client: TestClient,
    clock: _Clock,
    pool: _Pool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counted from the request's arrival, so time spent getting ready is gone."""
    worker = _Worker(clock, [(1, RESULT)])
    pool.workers = [worker]

    def slow_setup(**_kwargs: Any) -> PreparedConversation:
        clock.now += 3
        return PreparedConversation(history=[], analytics_id="a")

    monkeypatch.setattr(router, "prepare_conversation", slow_setup)

    events = _ask(client, conversation_id=str(uuid.uuid4()), deadline_s=8)

    assert events[0] == RESULT
    assert pool.acquired_with == [1008.0]
    assert worker.submitted[0]["deadline_s"] == 5.0


def test_a_deadline_missed_waiting_for_a_worker_is_a_timeout(
    client: TestClient,
    clock: _Clock,
    pool: _Pool,
    persisted: list[dict[str, Any]],
) -> None:
    pool.workers = [None]

    assert _ask(client, conversation_id=str(uuid.uuid4()), deadline_s=8) == [
        TIMED_OUT,
        "[DONE]",
    ]
    assert [turn["response"] for turn in persisted] == [TIMED_OUT["message"]]
    assert pool.calls == []


def test_a_deadline_missed_during_setup_never_reaches_the_worker(
    client: TestClient,
    clock: _Clock,
    pool: _Pool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker did nothing for this question, so it is as good as new."""
    worker = _Worker(clock, [(0, RESULT)])
    pool.workers = [worker]

    def slow_setup(**_kwargs: Any) -> PreparedConversation:
        clock.now += 8
        return PreparedConversation(history=[], analytics_id="a")

    monkeypatch.setattr(router, "prepare_conversation", slow_setup)

    assert _ask(client, conversation_id=str(uuid.uuid4()), deadline_s=8) == [
        TIMED_OUT,
        "[DONE]",
    ]
    assert worker.submitted == []
    assert not worker.wound_down
    assert pool.calls == [("return_alive", worker)]


@pytest.mark.parametrize(
    ("setup", "body", "status"),
    [
        # Without its conversation a question cannot run; without analytics it can.
        ("prepare_conversation", {"conversation_id": str(uuid.uuid4())}, 503),
        ("create_stateless_analytics", {}, 200),
    ],
)
def test_a_database_stuck_during_setup_holds_nothing_up(
    client: TestClient,
    clock: _Clock,
    pool: _Pool,
    monkeypatch: pytest.MonkeyPatch,
    setup: str,
    body: dict[str, Any],
    status: int,
) -> None:
    worker = _Worker(clock, [(0, RESULT)])
    pool.workers = [worker]
    moments: list[float] = []

    def stuck(*, until: float, **_kwargs: Any) -> None:
        moments.append(until)
        clock.now += 3
        raise TimeoutError

    monkeypatch.setattr(router, setup, stuck)

    response = client.post(
        "/chat/completions",
        json={"question": "q", "deadline_s": 8, **body},
        headers={"x-auto-ontology-user-id": "user"},
    )

    assert response.status_code == status
    assert moments == [1008.0]
    assert [asked["deadline_s"] for asked in worker.submitted] == [5.0] * (
        status == 200
    )
    assert pool.calls == [("return_alive", worker)]


@pytest.mark.parametrize(
    ("setup", "body", "status", "stream"),
    [
        ("prepare_conversation", {"conversation_id": str(uuid.uuid4())}, 503, []),
        ("create_stateless_analytics", {}, 200, ["deadline_exceeded", "[DONE]"]),
    ],
)
def test_a_database_that_never_answers_does_not_hold_up_the_request(
    client: TestClient,
    clock: _Clock,
    pool: _Pool,
    monkeypatch: pytest.MonkeyPatch,
    setup: str,
    body: dict[str, Any],
    status: int,
    stream: list[str],
) -> None:
    hang_up, returned = threading.Event(), threading.Event()

    def never_answers(**_kwargs: Any) -> None:
        # The request gives up at the deadline, which is this far away.
        clock.now += 0.05
        hang_up.wait(5)
        returned.set()

    monkeypatch.setattr(router, setup, never_answers)
    monkeypatch.setattr(router, "_LATE_SAVE_S", 0.05)
    worker = _Worker(clock, [(0, RESULT)])
    pool.workers = [worker]

    # Keeps the event loop, which would wait for the thread before it closes.
    with client:
        response = client.post(
            "/chat/completions",
            json={"question": "q", "deadline_s": 0.05, **body},
            headers={"x-auto-ontology-user-id": "user"},
        )
        held_up = returned.is_set()
        hang_up.set()

    assert not held_up
    assert worker.submitted == []
    assert response.status_code == status
    events = _events(response.text)
    assert [event if event == "[DONE]" else event["code"] for event in events] == stream


def test_without_a_deadline_loading_takes_as_long_as_it_needs(
    client: TestClient,
    clock: _Clock,
    pool: _Pool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moments: list[float | None] = []

    def load(*, until: float | None, **_kwargs: Any) -> PreparedConversation:
        moments.append(until)
        return PreparedConversation(history=[], analytics_id="a")

    monkeypatch.setattr(router, "prepare_conversation", load)
    pool.workers = [_Worker(clock, [(1, RESULT)])]

    assert _ask(client, conversation_id=str(uuid.uuid4()))[0] == RESULT
    assert moments == [None]


def test_the_conversation_takes_its_next_question_at_once(
    client: TestClient, clock: _Clock, pool: _Pool
) -> None:
    conversation_id = str(uuid.uuid4())
    pool.workers = [_Worker(clock, [(9, RESULT)]), _Worker(clock, [(1, RESULT)])]

    first = _ask(client, conversation_id=conversation_id, deadline_s=8)
    second = _ask(client, conversation_id=conversation_id, deadline_s=8)

    assert first == [TIMED_OUT, "[DONE]"]
    assert second[0] == RESULT


def test_stop_and_the_next_question_work_while_the_last_worker_winds_down(
    client: TestClient, clock: _Clock, pool: _Pool
) -> None:
    conversation_id = str(uuid.uuid4())
    timed_out = _Worker(clock, [(9, RESULT)])
    after = _Worker(clock, [(1, RESULT)])
    pool.workers = [timed_out, after]
    during: list[Any] = []

    def meanwhile() -> None:
        stop = client.post(
            "/chat/cancel",
            params={"conversation_id": conversation_id},
            headers={"x-auto-ontology-user-id": "user"},
        )
        during.append(stop.json())
        during.append(_ask(client, conversation_id=conversation_id, deadline_s=8)[0])
        during.append(list(pool.calls))
        done.set()

    done = threading.Event()
    timed_out.while_winding_down = meanwhile

    assert _ask(client, conversation_id=conversation_id, deadline_s=8) == [
        TIMED_OUT,
        "[DONE]",
    ]
    assert done.wait(20)
    # Nothing is running to stop, and the new question has a worker of its own.
    assert during == [{"cancelled": False}, RESULT, [("return_alive", after)]]


def test_the_slot_is_free_before_the_stream_can_end(
    clock: _Clock,
    persisted: list[dict[str, Any]],
    pool: _Pool,
) -> None:
    """A client may ask again the moment it reads ``[DONE]``."""
    slot = _slot(_Worker(clock, [(9, None)]), clock.now, 8.0)
    router._active_slots[slot.key] = slot
    held_at_the_end: list[bool] = []
    finished = SimpleNamespace(
        set=lambda: held_at_the_end.append(slot.key in router._active_slots)
    )
    slot.finished = finished  # type: ignore[assignment]

    router._pump(slot)

    assert held_at_the_end and not any(held_at_the_end)
