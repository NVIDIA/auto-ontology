# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the prewarmed chat worker's request loop."""

import contextlib
import os
import queue
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from pytest import MonkeyPatch, raises

from auto_ontology.infra import deadline
from auto_ontology.server.chat import worker as worker_module


class _FakeQueue:
    """Queue stub: yields queued messages, then ends the loop like a closed pipe."""

    def __init__(self, items: list[Any] | None = None) -> None:
        self._items = list(items or [])
        self.puts: list[Any] = []

    def get(self) -> Any:
        if self._items:
            return self._items.pop(0)
        # The real loop returns when the pipe closes; this ends the test cleanly.
        raise EOFError

    def put(self, item: Any) -> None:
        self.puts.append(item)


def _run_loop(
    monkeypatch: MonkeyPatch,
    connector_batches: list[list[str]],
    *,
    evidence: str | None = None,
    user_id: str | None = "u1",
    deadlines: tuple[float | None, ...] = (None,),
    stream: Callable[[], Any] | None = None,
    out_q: _FakeQueue | None = None,
) -> dict:
    """Drive one ASK through ``_worker_loop`` and return the agent payload it built.

    *deadlines* asks once per entry. *stream* stands in for the agent run.

    ``connector_batches`` is what successive ``get_connectors()`` calls return, so a
    worker that booted before the store was reachable can be simulated with ``[[], [...]]``.
    """
    # Importing the agent module builds LLM clients at import time and lets an
    # EnvironmentError escape when no key is configured. Stub the factories before that
    # import is triggered below; the clients are never used, since stream_agent_response
    # is replaced too. (Patching the env instead is not enough — model config resolution
    # is cached, so an earlier import in the same session wins.)
    monkeypatch.setattr(
        "auto_ontology.utils.llm_invoke.get_llm_client", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "auto_ontology.utils.llm_invoke.get_non_reasoning_llm_client",
        lambda *a, **k: None,
    )

    remaining = list(connector_batches)

    def fake_get_connectors() -> list[str]:
        return remaining.pop(0) if remaining else []

    captured: dict = {}

    def fake_stream(payload: dict) -> Any:
        captured.update(payload)
        return stream() if stream else iter(())

    monkeypatch.setattr("auto_ontology.connectors.get_connectors", fake_get_connectors)
    monkeypatch.setattr(
        "auto_ontology.utils.get_data_objects_retriever", lambda: "data"
    )
    monkeypatch.setattr(
        "auto_ontology.utils.get_semantic_objects_retriever", lambda: "semantic"
    )
    monkeypatch.setattr(
        "auto_ontology.server.chat.settings_dal.fetch_acronyms", lambda: []
    )
    monkeypatch.setattr(
        "auto_ontology.server.chat.settings_dal.fetch_custom_prompts", lambda: ""
    )
    monkeypatch.setattr(
        "auto_ontology.retrieval.text_to_sql.main.stream_agent_response", fake_stream
    )

    asks = [
        (worker_module._MSG_ASK, ("q", None, None, None, [], evidence, user_id, left))
        for left in deadlines
    ]
    worker_module._worker_loop(_FakeQueue(asks), out_q or _FakeQueue())
    return captured


def test_worker_reresolves_connectors_before_building_the_payload(
    monkeypatch: MonkeyPatch,
) -> None:
    """A worker that booted with no connections must heal on the next question.

    Regression: the payload was built from a reference captured *before* the lazy
    re-resolve, so rebinding the local did not reach it and every question kept
    failing with "missing required 'connectors'" until the pod restarted.
    """
    payload = _run_loop(monkeypatch, connector_batches=[[], ["healed-connector"]])

    assert payload["connectors"] == ["healed-connector"]


def test_worker_reuses_the_boot_connectors_when_they_are_present(
    monkeypatch: MonkeyPatch,
) -> None:
    """The healthy path must not re-resolve — that would query the store per question."""
    payload = _run_loop(monkeypatch, connector_batches=[["boot-connector"]])

    assert payload["connectors"] == ["boot-connector"]
    assert payload["question"] == "q"
    assert payload["evidence"] == ""


def test_a_flag_read_that_fails_answers_without_conversation_memory(
    monkeypatch: MonkeyPatch,
) -> None:
    def unreadable(_key: str) -> bool:
        raise ConnectionError("store unreachable")

    monkeypatch.setattr("auto_ontology.infra.feature_flags.is_flag_enabled", unreadable)

    payload = _run_loop(monkeypatch, connector_batches=[["boot-connector"]])

    assert payload["question"] == "q"
    assert "conversation" not in payload


def test_the_conversation_flag_turns_conversation_memory_on(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "auto_ontology.infra.feature_flags.is_flag_enabled", lambda _key: True
    )

    payload = _run_loop(monkeypatch, connector_batches=[["boot-connector"]])

    assert payload["conversation"] is True
    assert payload["user_id"] == "u1"


def test_a_question_with_no_user_is_answered_without_conversation_memory(
    monkeypatch: MonkeyPatch,
) -> None:
    """Memory is read as the asking user's; with no one asking, there is none."""
    monkeypatch.setattr(
        "auto_ontology.infra.feature_flags.is_flag_enabled", lambda _key: True
    )

    payload = _run_loop(
        monkeypatch, connector_batches=[["boot-connector"]], user_id=None
    )

    assert "conversation" not in payload
    assert "user_id" not in payload


def test_worker_forwards_evidence_without_changing_question(
    monkeypatch: MonkeyPatch,
) -> None:
    payload = _run_loop(
        monkeypatch,
        connector_batches=[["boot-connector"]],
        evidence="status means accounts.status",
    )

    assert payload["question"] == "q"
    assert payload["processing_question"] == "q"
    assert payload["evidence"] == "status means accounts.status"


class _FakeProc:
    """Process stub whose liveness and exit code the test controls."""

    def __init__(self, alive: bool, exitcode: int | None = None) -> None:
        self.alive = alive
        self.exitcode = exitcode

    def is_alive(self) -> bool:
        return self.alive

    def terminate(self) -> None:
        self.alive = False

    def kill(self) -> None:
        self.alive = False

    def join(self, timeout: float | None = None) -> None:
        pass


class _FakeOutQueue:
    """Outbound queue stub with the timeout semantics ``drain_until_ready`` uses."""

    def __init__(self, items: list[Any] | None = None) -> None:
        self._items = list(items or [])

    def get(self, timeout: float | None = None) -> Any:
        if self._items:
            return self._items.pop(0)
        raise worker_module.Empty

    def get_nowait(self) -> Any:
        return self.get(timeout=0)


# Captured before tests swap ``worker_module.PrewarmedWorker`` for a factory.
_PrewarmedWorker = worker_module.PrewarmedWorker


def _fake_worker(
    proc: _FakeProc, out_items: list[Any] | None = None
) -> "worker_module.PrewarmedWorker":
    """A ``PrewarmedWorker`` wired to stubs instead of a real subprocess."""
    worker = _PrewarmedWorker.__new__(_PrewarmedWorker)
    worker._proc = proc  # type: ignore[assignment]
    worker._out_q = _FakeOutQueue(out_items)  # type: ignore[assignment]
    worker._in_q = _FakeQueue()  # type: ignore[assignment]
    worker._ready = False
    worker._startup_error = None
    return worker


def test_drain_returns_when_the_worker_exits_before_ready() -> None:
    """Regression: a child that died during startup left the wait blocked forever."""
    worker = _fake_worker(_FakeProc(alive=False, exitcode=1))

    assert worker.drain_until_ready() is False
    assert worker.startup_error == "worker exited during startup (exit code 1)"


def test_drain_reads_an_error_queued_just_before_the_worker_exited() -> None:
    """The child's init-error message must win over the bare exit code."""
    proc = _FakeProc(alive=False, exitcode=0)
    worker = _fake_worker(proc)
    queue = worker._out_q
    gets = iter([worker_module.Empty, (worker_module._TAG_ERROR, "boom")])

    def get(timeout: float | None = None) -> Any:
        item = next(gets)
        if item is worker_module.Empty:
            raise worker_module.Empty
        return item

    queue.get = get  # type: ignore[method-assign]
    queue.get_nowait = lambda: get(0)  # type: ignore[method-assign]

    assert worker.drain_until_ready() is False
    assert worker.startup_error == "boom"


def test_drain_records_a_reported_init_error() -> None:
    worker = _fake_worker(
        _FakeProc(alive=True),
        [
            (worker_module._TAG_ERROR, "Worker init failed: no model"),
            (worker_module._TAG_DONE, None),
        ],
    )

    assert worker.drain_until_ready() is False
    assert worker.startup_error == "Worker init failed: no model"


def test_drain_returns_true_on_ready() -> None:
    worker = _fake_worker(_FakeProc(alive=True), [(worker_module._TAG_READY, None)])

    assert worker.drain_until_ready() is True
    assert worker.startup_error is None


def test_drain_times_out_while_the_worker_is_still_warming() -> None:
    worker = _fake_worker(_FakeProc(alive=True))

    assert worker.drain_until_ready(timeout=0.01) is False
    assert worker.startup_error is None


def test_submit_queues_nothing_after_a_failed_startup() -> None:
    """No child reads the input pipe, so a large payload could block the feeder."""
    worker = _fake_worker(_FakeProc(alive=False, exitcode=1))
    worker.drain_until_ready()

    worker.submit("q", evidence="x" * 1_000_000)

    assert worker._in_q.puts == []


def test_submit_carries_who_is_asking() -> None:
    worker = _fake_worker(_FakeProc(alive=True))

    worker.submit("q", user_id="u1")

    [(kind, ask)] = worker._in_q.puts
    assert kind == worker_module._MSG_ASK
    assert ask[-2:] == ("u1", None)


def test_events_raise_the_startup_error_instead_of_waiting() -> None:
    worker = _fake_worker(_FakeProc(alive=False, exitcode=1))
    worker.drain_until_ready()

    try:
        next(worker.events())
    except RuntimeError as exc:
        assert str(exc) == (
            "chat worker failed to start: worker exited during startup (exit code 1)"
        )
    else:
        raise AssertionError("events() should raise the startup error")


def test_a_failed_question_leaves_nothing_for_the_next_one() -> None:
    """Regression: raising on the error left the child's ``done`` queued, so the
    next question on the reused worker ended at once and every later one got
    the answer to the question before it."""
    worker = _fake_worker(
        _FakeProc(alive=True),
        [
            (worker_module._TAG_EVENT, {"type": "step", "node": "first"}),
            (worker_module._TAG_ERROR, "boom"),
            (worker_module._TAG_DONE, None),
            (worker_module._TAG_EVENT, {"type": "result", "answer": "second"}),
            (worker_module._TAG_DONE, None),
        ],
    )

    first: list[Any] = []
    with raises(RuntimeError, match="boom"):
        for event in worker.events():
            first.append(event)

    assert first == [{"type": "step", "node": "first"}]
    assert list(worker.events()) == [{"type": "result", "answer": "second"}]


def test_an_error_still_raises_when_the_worker_dies_before_done() -> None:
    worker = _fake_worker(
        _FakeProc(alive=False, exitcode=1), [(worker_module._TAG_ERROR, "boom")]
    )

    with raises(RuntimeError, match="boom"):
        list(worker.events())


def test_acquire_cold_start_fails_fast_when_the_worker_dies(
    monkeypatch: MonkeyPatch,
) -> None:
    """``acquire()`` must hand back a worker whose events report the failure."""
    monkeypatch.setattr(worker_module.WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(
        worker_module,
        "PrewarmedWorker",
        lambda: _fake_worker(_FakeProc(alive=False, exitcode=1)),
    )
    pool = worker_module.WarmPool()

    worker = pool.acquire()

    assert worker.startup_error is not None
    assert not worker.is_alive()


def test_standby_that_fails_to_start_is_not_kept(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(worker_module.WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(
        worker_module,
        "PrewarmedWorker",
        lambda: _fake_worker(_FakeProc(alive=False, exitcode=1)),
    )
    pool = worker_module.WarmPool()

    pool._spawn_sync()

    assert pool._standby is None


# ----------------------------------------------------------------------
# Deadlines
# ----------------------------------------------------------------------


def test_each_question_runs_under_its_own_deadline(monkeypatch: MonkeyPatch) -> None:
    """One without a deadline must not inherit the one before it."""
    seen: list[float | None] = []

    def stream() -> Any:
        seen.append(deadline.remaining())
        return iter(())

    _run_loop(monkeypatch, [["c"]], deadlines=(60.0, None), stream=stream)

    [first, second] = seen
    assert first is not None and 0 < first <= 60
    assert second is None


def test_running_out_of_time_is_reported_as_such(monkeypatch: MonkeyPatch) -> None:
    """Not as an agent failure: the router has its own message for it."""
    out_q = _FakeQueue()

    def stream() -> Any:
        yield {"type": "step"}
        raise deadline.DeadlineExceeded

    _run_loop(monkeypatch, [["c"]], stream=stream, out_q=out_q)

    assert out_q.puts == [
        (worker_module._TAG_READY, None),
        (worker_module._TAG_EVENT, {"type": "step"}),
        (
            worker_module._TAG_EVENT,
            {"type": "error", "code": deadline.DEADLINE_EXCEEDED},
        ),
        (worker_module._TAG_DONE, None),
    ]


def test_a_worker_still_starting_at_the_deadline_is_kept_for_the_next_question(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_module.WarmPool, "_spawn_async", lambda self: None)
    started: list[Any] = []

    def start() -> Any:
        started.append(_fake_worker(_FakeProc(alive=True)))
        return started[-1]

    monkeypatch.setattr(worker_module, "PrewarmedWorker", start)
    pool = worker_module.WarmPool()

    assert pool.acquire(time.monotonic() + 0.01) is None
    assert pool.acquire(time.monotonic() - 1) is None
    started[0]._out_q._items.append((worker_module._TAG_READY, None))
    assert pool.acquire() is started[0]
    assert len(started) == 1


def test_a_ready_worker_replaces_a_standby_still_starting(
    monkeypatch: MonkeyPatch,
) -> None:
    """Otherwise the next question waits for a start-up it need not wait for."""
    monkeypatch.setattr(worker_module.WarmPool, "_spawn_async", lambda self: None)
    starting = _fake_worker(_FakeProc(alive=True))
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: starting)
    pool = worker_module.WarmPool()
    assert pool.acquire(time.monotonic() + 0.01) is None

    finished, late = (
        _fake_worker(_FakeProc(alive=True), [(worker_module._TAG_READY, None)])
        for _ in range(2)
    )
    for worker in (finished, late):
        worker.drain_until_ready()
        pool.return_alive(worker)

    assert not starting.is_alive()
    assert not late.is_alive()
    assert pool.acquire(time.monotonic()) is finished


def test_a_warm_worker_is_handed_out_under_a_deadline(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(worker_module.WarmPool, "_spawn_async", lambda self: None)
    warm = _fake_worker(_FakeProc(alive=True), [(worker_module._TAG_READY, None)])
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: warm)
    pool = worker_module.WarmPool()
    pool._spawn_sync()

    assert pool.acquire(time.monotonic() + 60) is warm


class _EndlessQueue:
    """A worker that never says it is done; each read takes *step* seconds."""

    def __init__(self, item: Any, step: float) -> None:
        self.item = item
        self.step = step
        self.now = 0.0

    def get(self, timeout: float | None = None) -> Any:
        self.now += self.step
        if self.item is None:
            raise worker_module.Empty
        return self.item


@pytest.mark.parametrize(
    "item", [None, (worker_module._TAG_EVENT, {"type": "step"})], ids=["silent", "busy"]
)
def test_winding_down_is_bounded(monkeypatch: MonkeyPatch, item: Any) -> None:
    worker = _fake_worker(_FakeProc(alive=True))
    out_q = _EndlessQueue(item, worker_module._QUEUE_POLL_S)
    worker._out_q = out_q  # type: ignore[assignment]
    monkeypatch.setattr(
        worker_module, "time", SimpleNamespace(monotonic=lambda: out_q.now)
    )

    worker.wind_down()

    limit = worker_module._WIND_DOWN_S
    assert limit <= out_q.now <= limit + worker_module._QUEUE_POLL_S


@pytest.mark.parametrize(
    ("alive", "last"),
    [
        (True, [(worker_module._TAG_DONE, None)]),
        (True, [(worker_module._TAG_ERROR, "boom"), (worker_module._TAG_DONE, None)]),
        (False, []),
    ],
    ids=["done", "failed", "exited"],
)
def test_winding_down_ends_with_the_worker(alive: bool, last: list[Any]) -> None:
    """No limit is given, so this would hang if it waited for one."""
    worker = _fake_worker(
        _FakeProc(alive=alive), [(worker_module._TAG_EVENT, {"type": "step"}), *last]
    )

    worker.wind_down(float("inf"))

    assert worker._out_q._items == []


def test_output_after_the_timeout_goes_nowhere(monkeypatch: MonkeyPatch) -> None:
    result = {"type": "result", "answer": {"response": "late", "sql_code": "SELECT 1"}}
    late = [{"type": "sql", "sql": "SELECT 1"}, result, {"type": "error"}]
    worker = _fake_worker(
        _FakeProc(alive=True),
        [
            (worker_module._TAG_EVENT, {"type": "step"}),
            *((worker_module._TAG_EVENT, event) for event in late),
            (worker_module._TAG_ERROR, "late failure"),
            (worker_module._TAG_DONE, None),
        ],
    )
    pool = _Released()
    persisted: list[dict[str, Any]] = []
    from auto_ontology.server.chat import router

    monkeypatch.setattr(
        router, "persist_analytics_result", lambda **kwargs: persisted.append(kwargs)
    )
    slot = _slot(monkeypatch, pool, worker, "q", deadline_s=0.0)
    slot.user_id = slot.analytics_id = "u1"

    router._pump(slot)

    assert [event["code"] for event in slot.buffer] == ["deadline_exceeded"]
    assert [turn["response"] for turn in persisted] == [slot.buffer[0]["message"]]
    assert slot.last_sql is None
    assert worker._out_q._items == []
    assert pool.calls == ["replace"]


class _Released:
    """Pool stub: kills what it is told to replace, as the real one does."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def replace(self, worker: Any) -> None:
        self.calls.append("replace")
        worker.kill()

    def return_alive(self, _worker: Any) -> None:
        self.calls.append("return_alive")


# Longer than the router takes to notice a deadline, so a worker killed on sight
# never gets this far, and far shorter than the time it has to wind down.
_CANCEL_ROUND_TRIP_S = 0.5


def _heavydb(cancel: Callable[[], None]) -> Any:
    """The real connector, talking to a server that runs a statement forever."""
    from auto_ontology.connectors import heavydb

    @contextlib.contextmanager
    def connect() -> Iterator[Any]:
        yield SimpleNamespace(
            _session="session",
            _client=SimpleNamespace(interrupt=lambda *_sessions: cancel()),
            cursor=lambda: contextlib.nullcontext(
                SimpleNamespace(execute=lambda *_args: time.sleep(10))
            ),
        )

    database = heavydb.HeavyDBDatabase.__new__(heavydb.HeavyDBDatabase)
    database._schema_qualifier_re = heavydb._build_schema_qualifier_re("db")
    database._connect = connect  # type: ignore[method-assign]
    return database


def _kyuubi(cancel: Callable[[], None]) -> Any:
    from TCLIService.ttypes import TOperationState

    from auto_ontology.connectors.kyuubi import KyuubiDatabase

    running = SimpleNamespace(operationState=TOperationState.RUNNING_STATE)

    @contextlib.contextmanager
    def cursor() -> Iterator[Any]:
        yield SimpleNamespace(
            execute=lambda *_args, **_kwargs: None, poll=lambda: running, cancel=cancel
        )

    database = KyuubiDatabase.__new__(KyuubiDatabase)
    database._lock = threading.RLock()
    database._cursor = cursor  # type: ignore[method-assign]
    return database


@pytest.mark.parametrize("connect", [_heavydb, _kyuubi])
def test_a_cancel_the_connector_sends_itself_gets_out(
    monkeypatch: MonkeyPatch, connect: Callable[[Callable[[], None]], Any]
) -> None:
    """These servers have no statement timeout: a cancel that is not sent leaves
    the query running. The worker is a thread here, dead once its process is."""
    from auto_ontology.retrieval.text_to_sql import chat_sql

    monkeypatch.setattr(chat_sql, "get_sql_query_timeout_seconds", lambda: 30)
    proc = _FakeProc(alive=True)
    worker = _fake_worker(proc)
    in_q, out_q = queue.Queue(), queue.Queue()
    worker._in_q, worker._out_q = in_q, out_q  # type: ignore[assignment]
    alive_at_cancel: list[bool] = []

    def cancel() -> None:
        time.sleep(_CANCEL_ROUND_TRIP_S)
        alive_at_cancel.append(proc.is_alive())

    connector = connect(cancel)
    # The first statement a process checks loads the parser for its dialect.
    chat_sql.assert_read_only_sql("SELECT 1", connector.dialect)

    def work() -> None:
        _tag, ask = in_q.get()
        deadline.start(ask[-1])
        with contextlib.suppress(TimeoutError):
            chat_sql.execute_chat_sql(connector, ask[0])
        out_q.put((worker_module._TAG_DONE, None))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    pool = _Released()
    slot, pump = _start_run(monkeypatch, pool, worker, "SELECT 1", deadline_s=1)
    pump.join(20)
    thread.join(20)

    assert [event["code"] for event in slot.buffer] == ["deadline_exceeded"]
    assert alive_at_cancel == [True]
    assert pool.calls == ["replace"]
    assert not proc.is_alive()


def _hanging_worker(in_q: Any, out_q: Any) -> None:
    """Worker process that takes a question and never answers it."""
    out_q.put((worker_module._TAG_READY, None))
    in_q.get()
    time.sleep(120)


def _querying_worker(in_q: Any, out_q: Any) -> None:
    """Worker process that runs the question as SQL, the way the agent runs its own."""
    from auto_ontology.connectors.postgres import PostgresDatabase
    from auto_ontology.infra.postgres import get_postgres_connection_string
    from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql

    connector = PostgresDatabase(get_postgres_connection_string())
    # Everything a first statement loads or connects happens before READY, so
    # the question's own statement starts well inside a short deadline.
    execute_chat_sql(connector, "SELECT 1")
    out_q.put((worker_module._TAG_READY, None))
    _tag, ask = in_q.get()
    deadline.start(ask[-1])
    execute_chat_sql(connector, ask[0])


def _wait_for(condition: Callable[[], Any], seconds: float = 20.0) -> Any:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if value := condition():
            return value
        time.sleep(0.02)
    raise AssertionError("timed out waiting")


def _slot(
    monkeypatch: MonkeyPatch, pool: Any, worker: Any, question: str, deadline_s: float
) -> Any:
    from auto_ontology.server.chat import router

    monkeypatch.setattr(router, "get_pool", lambda: pool)
    return router._Slot(
        key=str(uuid.uuid4()),
        worker=worker,
        user_id=None,
        conversation_id=None,
        analytics_id=None,
        question=question,
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        deadline_s=deadline_s,
        deadline_at=time.monotonic() + deadline_s,
    )


def _start_run(
    monkeypatch: MonkeyPatch, pool: Any, worker: Any, question: str, deadline_s: float
) -> tuple[Any, threading.Thread]:
    """Submit *question* to *worker* and pump it as the router does."""
    from auto_ontology.server.chat import router

    slot = _slot(monkeypatch, pool, worker, question, deadline_s)
    worker.submit(question, deadline_s=slot.time_left())
    pump = threading.Thread(target=router._pump, args=(slot,))
    pump.start()
    return slot, pump


def test_the_deadline_kills_the_worker_and_a_new_one_takes_its_place(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_module, "_worker_loop", _hanging_worker)
    pool = worker_module.WarmPool()
    try:
        _wait_for(lambda: pool._standby)
        worker = pool.acquire()

        slot, pump = _start_run(monkeypatch, pool, worker, "q", deadline_s=0.3)
        pump.join(20)

        assert not worker.is_alive()
        assert [event["code"] for event in slot.buffer] == ["deadline_exceeded"]
        replacement = _wait_for(lambda: pool._standby)
        assert replacement is not worker and replacement.is_alive()
    finally:
        pool.shutdown()


@pytest.mark.skipif(not os.environ.get("POSTGRES_USER"), reason="POSTGRES_* not set")
def test_a_query_running_at_the_deadline_stops_in_the_database(
    monkeypatch: MonkeyPatch,
) -> None:
    """Killing the worker alone leaves its query running to the end in Postgres."""
    import psycopg

    from auto_ontology.infra.postgres import get_postgres_connection_string

    marker = f"deadline-{uuid.uuid4()}"
    monkeypatch.setattr(worker_module, "_worker_loop", _querying_worker)
    monkeypatch.setattr(worker_module.WarmPool, "_spawn_async", lambda self: None)
    pool = worker_module.WarmPool()
    with psycopg.connect(get_postgres_connection_string(), autocommit=True) as conn:

        def running() -> int:
            return conn.execute(
                "SELECT count(*) FROM pg_stat_activity WHERE state = 'active' "
                "AND pid <> pg_backend_pid() AND query LIKE %s",
                (f"%{marker}%",),
            ).fetchone()[0]

        worker = pool.acquire()
        try:
            slot, pump = _start_run(
                monkeypatch,
                pool,
                worker,
                f"SELECT pg_sleep(120), '{marker}'",
                deadline_s=2,
            )
            _wait_for(running)
            pump.join(20)

            assert not worker.is_alive()
            assert [event["code"] for event in slot.buffer] == ["deadline_exceeded"]
            _wait_for(lambda: not running())
        finally:
            worker.kill()
