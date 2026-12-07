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
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.execute("create table sample (value integer)")
        self.db.execute("insert into sample values (42)")

    def read(self) -> int:
        return self.db.execute("select value from sample").fetchone()[0]

    def close(self) -> None:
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
    monkeypatch.setattr(data_scheduler, "is_semantic_compilation_enabled", lambda: True)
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
            assert borrowed.read() == 42
            assert registry.get_connectors()[0] is shared
            with pytest.raises(sqlite3.ProgrammingError):
                owned[-1].read()

    asyncio.run(scenario())
    assert ingested == ["sqlite:///first", "sqlite:///second", "sqlite:///third"]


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


@pytest.mark.parametrize("worker_fails", [False, True])
def test_cancelled_pass_waits_for_worker_before_closing(
    monkeypatch: pytest.MonkeyPatch,
    connector_pool: tuple[Connection, list[Connection]],
    worker_fails: bool,
) -> None:
    shared, owned = connector_pool
    entered = threading.Event()
    release = threading.Event()
    worker_reads: list[int] = []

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
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert owned[0].read() == 42
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert worker_reads == [42]
        assert shared.read() == 42
        with pytest.raises(sqlite3.ProgrammingError):
            owned[0].read()

    asyncio.run(scenario())
