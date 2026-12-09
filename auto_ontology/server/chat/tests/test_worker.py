# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the prewarmed chat worker's request loop."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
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
    target_db: str | None = None,
    file_access: bool = False,
    stream: Callable[[dict], Iterator[dict]] | None = None,
    asks: int = 1,
) -> dict:
    """Drive ASK messages through ``_worker_loop`` and return the agent payload it built.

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

    def fake_get_connectors(
        *, include_managed_files: bool = True, target_db: str | None = None
    ) -> list[str]:
        return remaining.pop(0) if len(remaining) > 1 else remaining[0]

    captured: dict = {}

    def fake_stream(payload: dict) -> Any:
        captured.update(payload)
        return iter(())

    monkeypatch.setattr(
        "auto_ontology.connectors.registry.warm_chat_connectors", fake_get_connectors
    )
    monkeypatch.setattr(
        "auto_ontology.connectors.registry.get_connectors", fake_get_connectors
    )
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
        "auto_ontology.retrieval.text_to_sql.main.stream_agent_response",
        stream or fake_stream,
    )

    in_q = _FakeQueue(
        [
            (
                worker_module._MSG_ASK,
                ("q", None, target_db, None, [], evidence, file_access),
            )
            for _ in range(asks)
        ]
    )
    worker_module._worker_loop(in_q, _FakeQueue())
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
    """A cache with no change returns the prewarmed connectors."""
    payload = _run_loop(monkeypatch, connector_batches=[["boot-connector"]])

    assert payload["connectors"] == ["boot-connector"]
    assert payload["question"] == "q"
    assert payload["evidence"] == ""


def test_worker_can_use_a_recovered_file_alongside_healthy_connectors(
    monkeypatch: MonkeyPatch,
) -> None:
    payload = _run_loop(monkeypatch, [["healthy"], ["healthy", "recovered"]])
    assert payload["connectors"] == ["healthy", "recovered"]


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


def test_worker_checks_tokenless_authority_before_streaming(
    monkeypatch: MonkeyPatch,
) -> None:
    from unittest.mock import Mock
    from auto_ontology.connectors.databricks_oauth import DatabricksOAuthError

    resolve = Mock(side_effect=DatabricksOAuthError("Sign-in required"))
    monkeypatch.setattr(
        "auto_ontology.connectors.registry.get_connectors_for_subject_token", resolve
    )
    assert _run_loop(monkeypatch, [["cached-connector"]], target_db="sales") == {}
    resolve.assert_called_once_with(
        None, target_db="sales", include_managed_files=False
    )


@pytest.mark.parametrize("kind", ["duckdb", "sqlite"])
def test_snapshot_requires_a_chat_grant_at_worker_selection(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    kind: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import sqlite3
    import duckdb
    from contextlib import closing
    from auto_ontology.connectors.registry import create_connector

    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    filename = f"inventory.{kind}"
    driver = duckdb.connect if kind == "duckdb" else sqlite3.connect
    with closing(driver(str(tmp_path / filename))) as database:
        database.execute("CREATE TABLE inventory (quantity INTEGER)")
        database.commit()
    with create_connector(f"{kind}+file:///{filename}") as snapshot:
        from unittest.mock import Mock

        resolve = Mock(return_value=[snapshot])
        monkeypatch.setattr(
            "auto_ontology.connectors.registry.get_connectors_for_subject_token",
            resolve,
        )
        for target in ("inventory", None):
            caplog.clear()
            assert _run_loop(monkeypatch, [[]], target_db=target) == {}
            resolve.assert_called_once_with(
                None, target_db=target, include_managed_files=False
            )
            resolve.reset_mock()
            assert (
                "Query managed database files through the authenticated chat API"
                in caplog.text
            )
            payload = _run_loop(monkeypatch, [[]], target_db=target, file_access=True)
            assert payload["connectors"] == [snapshot]
            resolve.assert_called_once_with(
                None, target_db=target, include_managed_files=True
            )
            resolve.reset_mock()


def test_next_ask_opens_replacement_after_a_duckdb_stream(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    from contextlib import closing
    import hashlib
    import duckdb
    from auto_ontology.connectors import registry
    from auto_ontology.dal import connections

    current, replacement = tmp_path / "orders.duckdb", tmp_path / "replacement.duckdb"
    for path, value in ((current, 1), (replacement, 2)):
        with closing(duckdb.connect(str(path))) as db:
            db.execute("CREATE TABLE orders AS SELECT ? AS quantity", [value])
    first = "first:" + hashlib.sha256(current.read_bytes()).hexdigest()
    second = "second:" + hashlib.sha256(replacement.read_bytes()).hexdigest()
    revision = first
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(
        connections,
        "list_connections",
        lambda: [
            {
                "type": "duckdb",
                "database": "orders",
                "file_path": current.name,
                "_file_revision": revision,
            }
        ],
    )
    monkeypatch.setattr(
        connections,
        "file_ingestion_revisions",
        lambda: {"orders": (revision, revision)},
    )
    select = registry.get_connectors
    monkeypatch.setattr(
        registry,
        "get_connectors_for_subject_token",
        lambda _token, **kwargs: select(**kwargs),
    )
    quantities = []

    def stream(payload: dict) -> Iterator[dict]:
        nonlocal revision
        (source,) = payload["connectors"]
        quantities.append(int(source.execute("SELECT quantity FROM orders").iloc[0, 0]))
        if revision == first:
            replacement.replace(current)
            revision = second
        yield {"type": "answer"}

    try:
        _run_loop(
            monkeypatch,
            [[]],
            file_access=True,
            target_db="orders",
            stream=stream,
            asks=2,
        )
        assert quantities == [1, 2]
    finally:
        registry.invalidate_connectors_cache()
