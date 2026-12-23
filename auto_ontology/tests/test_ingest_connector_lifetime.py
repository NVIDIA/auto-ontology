# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Periodic ingestion owns its connections, never a semantic worker's cache."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Iterator

import pytest

from auto_ontology.connectors import registry
from auto_ontology.dal import connections
from auto_ontology.ingestion_service import data_scheduler


class Connection:
    def __init__(self, name: str) -> None:
        self.database_name = name
        self.owner_thread = threading.get_ident()
        self.close_threads: list[int] = []
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.execute("create table sample (value integer)")
        self.db.execute("insert into sample values (42)")

    def read(self) -> int:
        return self.db.execute("select value from sample").fetchone()[0]

    def close(self) -> None:
        self.close_threads.append(threading.get_ident())
        self.db.close()


@pytest.fixture
def connector_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Connection, list[Connection]]]:
    shared = Connection("shared")
    owned: list[Connection] = []

    def create(url: str, **_: object) -> Connection:
        connector = Connection(url)
        owned.append(connector)
        return connector

    monkeypatch.setattr(registry, "_connectors", [shared])
    monkeypatch.setattr(registry, "create_connector", create)
    monkeypatch.setattr(connections, "list_connections", lambda: [])
    monkeypatch.setenv("CONNECTION_STRINGS", "sqlite:///first")
    monkeypatch.setattr(data_scheduler, "is_flag_enabled", lambda key: True)
    try:
        yield shared, owned
    finally:
        shared.close()
        for connector in owned:
            connector.close()


@pytest.mark.parametrize("ingest_fails", [False, True])
def test_passes_preserve_borrowed_cache_and_close_owned_connections(
    monkeypatch: pytest.MonkeyPatch,
    connector_pool: tuple[Connection, list[Connection]],
    ingest_fails: bool,
) -> None:
    shared, owned = connector_pool
    borrowed = registry.get_connectors()[0]
    ingested: list[str] = []

    def ingest(connector: Connection) -> None:
        assert borrowed.read() == connector.read() == 42
        ingested.append(connector.database_name)
        if ingest_fails:
            raise RuntimeError("ingest failed")

    monkeypatch.setattr(data_scheduler, "run_ingest", ingest)

    async def scenario() -> None:
        scheduler = data_scheduler.DataScheduler()
        for name in ["first", "second", "third"]:
            monkeypatch.setenv("CONNECTION_STRINGS", f"sqlite:///{name}")
            await scheduler._run_once()
            # The borrowed connector stays open, but the cache is dropped so
            # other readers see connections added since the last pass.
            assert borrowed.read() == 42
            assert registry._connectors is None
            monkeypatch.setattr(registry, "_connectors", [shared])
            with pytest.raises(sqlite3.ProgrammingError):
                owned[-1].read()
            assert owned[-1].close_threads == [owned[-1].owner_thread]

    asyncio.run(scenario())
    assert ingested == ["sqlite:///first", "sqlite:///second", "sqlite:///third"]


def test_pass_drops_cache_without_closing_it(
    monkeypatch: pytest.MonkeyPatch,
    connector_pool: tuple[Connection, list[Connection]],
) -> None:
    shared, _ = connector_pool
    monkeypatch.setattr(data_scheduler, "run_ingest", lambda connector: None)

    asyncio.run(data_scheduler.DataScheduler()._run_once())

    assert registry._connectors is None
    assert shared.read() == 42


def test_partial_load_failure_closes_only_owned_connections(
    monkeypatch: pytest.MonkeyPatch,
    connector_pool: tuple[Connection, list[Connection]],
) -> None:
    shared, owned = connector_pool
    create = registry.create_connector

    def fail_second(url: str, **kwargs: object) -> Connection:
        if url.endswith("second"):
            raise RuntimeError("connection failed")
        return create(url, **kwargs)

    monkeypatch.setattr(registry, "create_connector", fail_second)
    monkeypatch.setenv("CONNECTION_STRINGS", "sqlite:///first,sqlite:///second")
    with pytest.raises(RuntimeError, match="connection failed"):
        asyncio.run(data_scheduler.DataScheduler()._run_once())
    assert shared.read() == 42
    assert registry.get_connectors()[0] is shared
    with pytest.raises(sqlite3.ProgrammingError):
        owned[0].read()
    assert owned[0].close_threads == [owned[0].owner_thread]


@pytest.mark.parametrize("worker_fails", [False, True])
@pytest.mark.parametrize("cancellation_count", [1, 3])
def test_cancelled_pass_waits_for_worker_before_closing(
    monkeypatch: pytest.MonkeyPatch,
    connector_pool: tuple[Connection, list[Connection]],
    worker_fails: bool,
    cancellation_count: int,
) -> None:
    shared, owned = connector_pool
    entered = threading.Event()
    release = threading.Event()
    worker_reads: list[int] = []
    monkeypatch.setenv("CONNECTION_STRINGS", "sqlite:///first,sqlite:///second")

    def ingest(connector: Connection) -> None:
        entered.set()
        if not release.wait(timeout=5):
            raise RuntimeError("worker was not released")
        worker_reads.append(connector.read())
        if worker_fails:
            raise RuntimeError("ingest failed while cancelling")

    monkeypatch.setattr(data_scheduler, "run_ingest", ingest)

    async def scenario() -> None:
        task = asyncio.create_task(data_scheduler.DataScheduler()._run_once())
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            for _ in range(cancellation_count):
                task.cancel()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                assert not task.done()
                assert owned[0].read() == 42
                assert all(not connector.close_threads for connector in owned)
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert worker_reads == [42]
        assert shared.read() == 42
        for connector in owned:
            assert connector.close_threads == [connector.owner_thread]
            with pytest.raises(sqlite3.ProgrammingError):
                connector.read()

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel_during_close", [False, True])
@pytest.mark.parametrize("close_fails", [False, True])
def test_slow_close_yields_and_keeps_connector_thread_ownership(
    monkeypatch: pytest.MonkeyPatch,
    cancel_during_close: bool,
    close_fails: bool,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    owned: list[ThreadBoundConnection] = []
    operations: list[tuple[str, int]] = []

    class ThreadBoundConnection:
        database_name = "thread-bound"

        def __init__(self) -> None:
            self.db = sqlite3.connect(":memory:")
            self.close_calls = 0
            operations.append(("create", threading.get_ident()))

        def read(self) -> None:
            assert self.db.execute("select 42").fetchone() == (42,)
            operations.append(("ingest", threading.get_ident()))

        def close(self) -> None:
            self.close_calls += 1
            operations.append(("close", threading.get_ident()))
            entered.set()
            assert release.wait(timeout=2), "event loop did not release close"
            self.db.close()
            if close_fails:
                raise RuntimeError("close failed")

    def connectors(*, fresh: bool = False) -> list[ThreadBoundConnection]:
        assert fresh
        owned.extend([ThreadBoundConnection(), ThreadBoundConnection()])
        return owned

    monkeypatch.setattr(data_scheduler, "get_connectors", connectors)
    monkeypatch.setattr(data_scheduler, "run_ingest", lambda c: c.read())
    monkeypatch.setattr(data_scheduler, "is_flag_enabled", lambda key: True)

    async def scenario() -> None:
        loop_thread = threading.get_ident()
        task = asyncio.create_task(data_scheduler.DataScheduler()._run_once())
        # Bound a broken synchronous-close implementation without relying on
        # the event loop (which is the behavior under test) for its timeout.
        watchdog = threading.Timer(1, release.set)
        watchdog.start()
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            assert not release.is_set(), "connector.close blocked the event loop"
            assert not task.done()
            if cancel_during_close:
                for _ in range(3):
                    task.cancel()
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    assert not task.done()
            release.set()
            if cancel_during_close:
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                await task
        finally:
            release.set()
            watchdog.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert [c.close_calls for c in owned] == [1, 1]
        assert [op for op, _ in operations] == [
            "create",
            "create",
            "ingest",
            "ingest",
            "close",
            "close",
        ]
        assert len({thread for _, thread in operations}) == 1
        assert operations[0][1] != loop_thread

    asyncio.run(scenario())
