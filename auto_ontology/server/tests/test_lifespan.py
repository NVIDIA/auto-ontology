# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for FastAPI lifespan teardown in ``auto_ontology.server.__main__``."""

from __future__ import annotations

import asyncio
import importlib
import logging
import sys
import threading
import time
import types
from typing import Any

from fastapi import FastAPI
import pytest

_NON_LIFESPAN_ROUTERS = (
    "auto_ontology.server.connections.router",
    "auto_ontology.server.conversation_uploads.router",
    "auto_ontology.server.datasources.router",
    "auto_ontology.server.exploration.router",
    "auto_ontology.server.health.router",
    "auto_ontology.server.metadata.router",
    "auto_ontology.server.rules.router",
    "auto_ontology.server.semantic_compilation.router",
    "auto_ontology.server.sql_attributes.router",
    "auto_ontology.server.users.router",
    "auto_ontology.server.zones.router",
    "auto_ontology.server.tags.router",
    "auto_ontology.server.terms.router",
    "auto_ontology.server.model_interchange.router",
    "auto_ontology.server.search.router",
)


def _load_server_main(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import ``auto_ontology.server.__main__``, stubbing unrelated routers only if optional drivers are absent."""
    try:
        return importlib.import_module("auto_ontology.server.__main__")
    except ModuleNotFoundError:
        pass

    monkeypatch.delitem(sys.modules, "auto_ontology.server.__main__", raising=False)
    for mod_name in _NON_LIFESPAN_ROUTERS:
        parent = mod_name.rsplit(".", 1)[0]
        if parent not in sys.modules:
            pkg = types.ModuleType(parent)
            pkg.__path__ = []  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, parent, pkg)
        stub = types.ModuleType(mod_name)
        stub.router = object()  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, mod_name, stub)

    module = importlib.import_module("auto_ontology.server.__main__")
    monkeypatch.delitem(sys.modules, "auto_ontology.server.__main__", raising=False)
    return module


@pytest.mark.asyncio
async def test_lifespan_runs_shutdown_pool_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Blocking ``shutdown_pool()`` must run off the event loop so async tasks keep advancing."""
    server_main = _load_server_main(monkeypatch)
    loop_thread_id = threading.get_ident()

    shutdown_started = threading.Event()
    shutdown_gate = threading.Event()
    shutdown_finished = threading.Event()
    shutdown_thread_id: int | None = None
    calls: list[str] = []

    def blocking_shutdown_pool() -> int:
        nonlocal shutdown_thread_id
        shutdown_thread_id = threading.get_ident()
        calls.append("shutdown_pool")
        shutdown_started.set()
        shutdown_gate.wait(timeout=2.0)
        shutdown_finished.set()
        return 2

    monkeypatch.setattr(server_main, "require_current_schema", lambda: None)
    monkeypatch.setattr(server_main, "get_pool", lambda: None)
    monkeypatch.setattr(server_main, "shutdown_pool", blocking_shutdown_pool)
    monkeypatch.setattr(server_main, "close_store", lambda: calls.append("close_store"))
    monkeypatch.setattr(
        server_main, "dispose_engine", lambda: calls.append("dispose_engine")
    )

    entered = asyncio.Event()
    release_lifespan = asyncio.Event()

    async def run_lifespan() -> None:
        async with server_main.lifespan(FastAPI()):
            entered.set()
            await release_lifespan.wait()

    ticks_while_blocked = 0

    async def probe_loop() -> None:
        nonlocal ticks_while_blocked
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and not shutdown_started.is_set():
            await asyncio.sleep(0.01)
        if not shutdown_started.is_set():
            return
        for _ in range(3):
            if shutdown_finished.is_set() or lifespan_task.done():
                break
            await asyncio.sleep(0.01)
            if not shutdown_finished.is_set() and not lifespan_task.done():
                ticks_while_blocked += 1
        shutdown_gate.set()

    with caplog.at_level(logging.ERROR, logger=server_main.logger.name):
        lifespan_task = asyncio.create_task(run_lifespan())
        await entered.wait()
        probe_task = asyncio.create_task(probe_loop())
        release_lifespan.set()
        try:
            await asyncio.wait_for(
                asyncio.gather(lifespan_task, probe_task),
                timeout=3.0,
            )
        finally:
            shutdown_gate.set()

    assert shutdown_thread_id is not None
    assert shutdown_thread_id != loop_thread_id
    assert ticks_while_blocked >= 3
    assert calls == ["shutdown_pool", "close_store", "dispose_engine"]
    assert any(
        "surviving child(ren)" in record.getMessage() for record in caplog.records
    )


@pytest.mark.asyncio
async def test_lifespan_closes_store_and_disposes_engine_when_shutdown_pool_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``close_store()`` and ``dispose_engine()`` still run if ``shutdown_pool()`` raises."""
    server_main = _load_server_main(monkeypatch)
    calls: list[str] = []

    def failing_shutdown_pool() -> int:
        calls.append("shutdown_pool")
        raise RuntimeError("pool teardown boom")

    monkeypatch.setattr(server_main, "require_current_schema", lambda: None)
    monkeypatch.setattr(server_main, "get_pool", lambda: None)
    monkeypatch.setattr(server_main, "shutdown_pool", failing_shutdown_pool)
    monkeypatch.setattr(server_main, "close_store", lambda: calls.append("close_store"))
    monkeypatch.setattr(
        server_main, "dispose_engine", lambda: calls.append("dispose_engine")
    )

    with pytest.raises(RuntimeError, match="pool teardown boom"):
        async with server_main.lifespan(FastAPI()):
            pass

    assert calls == ["shutdown_pool", "close_store", "dispose_engine"]
