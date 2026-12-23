# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the prewarmed chat worker's request loop."""

from typing import Any

from pytest import MonkeyPatch, raises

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
    rejected: int = 0,
    user_id: str | None = "u1",
    subject_token: str | None = None,
    exchange_connectors: list | None = None,
) -> dict:
    """Drive one ASK through ``_worker_loop`` and return the agent payload it built.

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
        return iter(())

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

    if exchange_connectors is not None:
        monkeypatch.setattr(
            "auto_ontology.connectors.registry.get_connectors_for_subject_token",
            lambda _token: exchange_connectors,
        )

    in_q = _FakeQueue(
        [
            (
                worker_module._MSG_ASK,
                ("q", None, None, subject_token, [], evidence, user_id),
            )
        ]
    )
    out_q = _FakeQueue()
    worker_module._worker_loop(in_q, out_q)
    captured["_puts"] = out_q.puts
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


def test_worker_refreshes_connectors_on_every_request(
    monkeypatch: MonkeyPatch,
) -> None:
    """A heal between requests must reach the next question.

    The registry serves its cache and retries rejected connections in
    the background, so re-resolving per request is cheap. Guarding the
    refresh on the rejection count missed a heal done by another path
    (the subject-token lookup) after the guard ran: the count fell to
    zero and the worker kept its partial list until it respawned.
    """
    payload = _run_loop(
        monkeypatch,
        connector_batches=[["boot-connector"], ["boot-connector", "healed"]],
    )

    assert payload["connectors"] == ["boot-connector", "healed"]
    assert payload["question"] == "q"
    assert payload["evidence"] == ""


def test_a_flag_read_that_fails_answers_without_conversation_memory(
    monkeypatch: MonkeyPatch,
) -> None:
    def unreadable(_key: str) -> bool:
        raise ConnectionError("store unreachable")

    monkeypatch.setattr("auto_ontology.infra.feature_flags.is_flag_enabled", unreadable)

    payload = _run_loop(
        monkeypatch, connector_batches=[["boot-connector"], ["boot-connector"]]
    )

    assert payload["question"] == "q"
    assert "conversation" not in payload


def test_the_conversation_flag_turns_conversation_memory_on(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "auto_ontology.infra.feature_flags.is_flag_enabled", lambda _key: True
    )

    payload = _run_loop(
        monkeypatch, connector_batches=[["boot-connector"], ["boot-connector"]]
    )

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
    assert ask[-1] == "u1"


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


def _pool_with_captured_spawns(monkeypatch: MonkeyPatch) -> tuple[Any, list]:
    """A WarmPool whose background spawns are captured, not run."""
    spawns: list = []
    monkeypatch.setattr(
        worker_module.WarmPool, "_spawn_async", lambda self: spawns.append(self)
    )
    return worker_module.WarmPool(), spawns


def test_checked_out_worker_returned_after_refresh_is_not_reused(
    monkeypatch: MonkeyPatch,
) -> None:
    """A settings edit must retire workers checked out before it.

    Regression: refresh only killed the standby. A worker serving a
    question during the edit finished afterwards, reclaimed the empty
    standby slot, and the fresh replacement was discarded, so later
    questions kept the old connection settings until the pod restarted.
    """
    pool, spawns = _pool_with_captured_spawns(monkeypatch)
    stale = _fake_worker(_FakeProc(alive=True))
    stale.generation = pool._generation  # type: ignore[attr-defined]
    pool._standby = stale
    checked_out = pool.acquire()
    assert checked_out is stale

    pool.refresh()
    pool.return_alive(checked_out)

    assert pool._standby is None
    assert not stale.is_alive()
    assert len(spawns) == 2  # boot spawn plus the refresh replacement


def test_spawn_stamped_before_refresh_is_discarded_when_it_finishes(
    monkeypatch: MonkeyPatch,
) -> None:
    """A replacement still warming when the edit lands must not install."""
    pool, _spawns = _pool_with_captured_spawns(monkeypatch)
    stale = _fake_worker(_FakeProc(alive=True), [(worker_module._TAG_READY, None)])
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: stale)
    generation_at_spawn = pool._generation

    pool.refresh()
    pool._spawn_sync(generation_at_spawn)

    assert pool._standby is None
    assert not stale.is_alive()


def test_current_generation_worker_returned_is_reused(
    monkeypatch: MonkeyPatch,
) -> None:
    pool, spawns = _pool_with_captured_spawns(monkeypatch)
    worker = _fake_worker(_FakeProc(alive=True))
    worker.generation = pool._generation  # type: ignore[attr-defined]
    pool._standby = worker
    checked_out = pool.acquire()

    pool.return_alive(checked_out)

    assert pool._standby is worker
    assert worker.is_alive()
    assert len(spawns) == 1  # only the boot spawn


def test_worker_returned_after_shutdown_is_not_kept(
    monkeypatch: MonkeyPatch,
) -> None:
    pool, _spawns = _pool_with_captured_spawns(monkeypatch)
    worker = _fake_worker(_FakeProc(alive=True))
    worker.generation = pool._generation  # type: ignore[attr-defined]
    pool._standby = worker
    checked_out = pool.acquire()

    pool.shutdown()
    pool.return_alive(checked_out)

    assert pool._standby is None
    assert not worker.is_alive()


class _FlaggedConnector:
    """Shared-cache connector built from a federated connection."""

    requires_sso_federation = True


def test_worker_refuses_a_recovered_federated_connector_without_a_token(
    monkeypatch: MonkeyPatch,
) -> None:
    """Recovery must not let a tokenless request run under the stored PAT.

    The router admits from its own cached federation check, which can
    predate the catalog recovery this worker just adopted. The guard
    binds to the snapshot that would execute: no payload is built.
    """
    payload = _run_loop(
        monkeypatch,
        connector_batches=[["env-connector"], [_FlaggedConnector()]],
    )

    assert "connectors" not in payload
    errors = [item for tag, item in payload["_puts"] if tag == worker_module._TAG_ERROR]
    assert errors and "no SSO token" in errors[0]


def test_worker_refuses_a_flagged_connector_from_the_exchange_path(
    monkeypatch: MonkeyPatch,
) -> None:
    """A token does not bless a shared PAT connector either.

    If the exchange path's fresh catalog read misses the federation and
    hands back the shared connector, it is still tagged and refused. An
    untagged exchanged connector proceeds.
    """
    payload = _run_loop(
        monkeypatch,
        connector_batches=[["env-connector"], ["env-connector"]],
        subject_token="jwt",
        exchange_connectors=[_FlaggedConnector()],
    )
    assert "connectors" not in payload
    errors = [item for tag, item in payload["_puts"] if tag == worker_module._TAG_ERROR]
    assert errors and "stored credential cannot serve" in errors[0]

    payload = _run_loop(
        monkeypatch,
        connector_batches=[["env-connector"], ["env-connector"]],
        subject_token="jwt",
        exchange_connectors=["exchanged-connector"],
    )
    assert payload["connectors"] == ["exchanged-connector"]
