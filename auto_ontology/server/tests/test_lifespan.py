# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for FastAPI lifespan teardown in ``auto_ontology.server.__main__``."""

from __future__ import annotations

import asyncio
import contextlib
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


_SERVER_PKG_MODULE = "auto_ontology.server"
_SERVER_MAIN_MODULE = "auto_ontology.server.__main__"
_MISSING = object()


def _load_server_main(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import ``auto_ontology.server.__main__``, stubbing unrelated routers only if optional drivers are absent."""
    del monkeypatch  # Fallback restores pre-fallback import state explicitly.
    prev_main = sys.modules.get(_SERVER_MAIN_MODULE, _MISSING)
    server_pkg = sys.modules.get(_SERVER_PKG_MODULE)
    prev_pkg_attr = (
        getattr(server_pkg, "__main__", _MISSING)
        if server_pkg is not None
        else _MISSING
    )

    try:
        return importlib.import_module(_SERVER_MAIN_MODULE)
    except ModuleNotFoundError:
        pass

    saved_modules: dict[str, Any] = {}
    saved_attrs: list[tuple[types.ModuleType, str, Any]] = []
    seen_attr_keys: set[tuple[int, str]] = set()

    def _record_attr(mod: types.ModuleType, attr: str) -> None:
        key = (id(mod), attr)
        if key not in seen_attr_keys:
            seen_attr_keys.add(key)
            saved_attrs.append((mod, attr, getattr(mod, attr, _MISSING)))

    try:
        sys.modules.pop(_SERVER_MAIN_MODULE, None)
        current_server_pkg = sys.modules.get(_SERVER_PKG_MODULE)
        if current_server_pkg is not None and hasattr(current_server_pkg, "__main__"):
            delattr(current_server_pkg, "__main__")

        for mod_name in _NON_LIFESPAN_ROUTERS:
            parent_name, child_attr = mod_name.rsplit(".", 1)
            if parent_name not in saved_modules:
                saved_modules[parent_name] = sys.modules.get(parent_name, _MISSING)
            parent_mod = sys.modules.get(parent_name)
            if parent_mod is None:
                grandparent_name, parent_attr = parent_name.rsplit(".", 1)
                grandparent_mod = sys.modules.get(grandparent_name)
                if grandparent_mod is not None:
                    _record_attr(grandparent_mod, parent_attr)
                pkg = types.ModuleType(parent_name)
                pkg.__path__ = []  # type: ignore[attr-defined]
                sys.modules[parent_name] = pkg
            else:
                _record_attr(parent_mod, child_attr)
            if mod_name not in saved_modules:
                saved_modules[mod_name] = sys.modules.get(mod_name, _MISSING)
            stub = types.ModuleType(mod_name)
            stub.router = object()  # type: ignore[attr-defined]
            sys.modules[mod_name] = stub

        return importlib.import_module(_SERVER_MAIN_MODULE)
    finally:
        for mod_name, prev in saved_modules.items():
            if prev is _MISSING:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev
        for owner_mod, attr_name, prev_attr in saved_attrs:
            if prev_attr is _MISSING:
                if hasattr(owner_mod, attr_name):
                    delattr(owner_mod, attr_name)
            else:
                setattr(owner_mod, attr_name, prev_attr)
        if prev_main is _MISSING:
            sys.modules.pop(_SERVER_MAIN_MODULE, None)
        else:
            sys.modules[_SERVER_MAIN_MODULE] = prev_main
        restored_pkg = sys.modules.get(_SERVER_PKG_MODULE)
        if restored_pkg is not None:
            if prev_pkg_attr is _MISSING:
                if hasattr(restored_pkg, "__main__"):
                    delattr(restored_pkg, "__main__")
            else:
                setattr(restored_pkg, "__main__", prev_pkg_attr)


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
        entered_task = asyncio.create_task(entered.wait())
        probe_task: asyncio.Task[None] | None = None
        try:
            done, _ = await asyncio.wait(
                {entered_task, lifespan_task},
                timeout=3.0,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if lifespan_task in done:
                # Startup raised (or exited before yielding); propagate cleanly
                # instead of hanging forever on ``entered.wait()``.
                await lifespan_task
                raise AssertionError(
                    "lifespan exited before entering application context"
                )
            if entered_task not in done:
                raise TimeoutError("Timed out waiting for lifespan startup")

            probe_task = asyncio.create_task(probe_loop())
            release_lifespan.set()
            await asyncio.wait_for(
                asyncio.gather(lifespan_task, probe_task),
                timeout=3.0,
            )
        finally:
            shutdown_gate.set()
            release_lifespan.set()
            if not entered_task.done():
                entered_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await entered_task
            if probe_task is not None and not probe_task.done():
                probe_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await probe_task
            if not lifespan_task.done():
                lifespan_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await lifespan_task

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


def test_load_server_main_fallback_restores_pre_fallback_import_state() -> None:
    """Fallback loading must not restore a stub-bound ``__main__`` on monkeypatch teardown."""
    server_pkg = importlib.import_module("auto_ontology.server")
    had_main = "auto_ontology.server.__main__" in sys.modules
    prev_main = sys.modules.get("auto_ontology.server.__main__")
    had_attr = hasattr(server_pkg, "__main__")
    prev_attr = getattr(server_pkg, "__main__", None)
    real_import_module = importlib.import_module

    try:
        sys.modules.pop("auto_ontology.server.__main__", None)
        if hasattr(server_pkg, "__main__"):
            delattr(server_pkg, "__main__")

        # 1) Fallback path: first import fails with missing optional driver,
        #    triggering stubbed import. After monkeypatch.undo(), neither
        #    sys.modules nor auto_ontology.server.__main__ may hold the stub module.
        inner_mp = pytest.MonkeyPatch()
        failed_once = False

        def fail_first_import(name: str, package: str | None = None) -> Any:
            nonlocal failed_once
            if name == "auto_ontology.server.__main__" and not failed_once:
                failed_once = True
                raise ModuleNotFoundError("No module named 'optional_driver'")
            return real_import_module(name, package)

        inner_mp.setattr(importlib, "import_module", fail_first_import)
        try:
            stub_mod = _load_server_main(inner_mp)
            assert stub_mod is not None
            assert "auto_ontology.server.__main__" not in sys.modules
            assert not hasattr(server_pkg, "__main__")
        finally:
            inner_mp.undo()

        # Critical check: teardown undo() must NOT re-insert the stub-bound module!
        assert "auto_ontology.server.__main__" not in sys.modules
        assert not hasattr(server_pkg, "__main__")

        # 2) Normal import path: leaves cached module and package attribute untouched.
        sentinel = types.ModuleType("auto_ontology.server.__main__")
        sys.modules["auto_ontology.server.__main__"] = sentinel
        setattr(server_pkg, "__main__", sentinel)
        normal_mp = pytest.MonkeyPatch()
        try:
            loaded = _load_server_main(normal_mp)
            assert loaded is sentinel
            assert sys.modules.get("auto_ontology.server.__main__") is sentinel
            assert getattr(server_pkg, "__main__", None) is sentinel
        finally:
            normal_mp.undo()
        assert sys.modules.get("auto_ontology.server.__main__") is sentinel
        assert getattr(server_pkg, "__main__", None) is sentinel
    finally:
        if had_main:
            sys.modules["auto_ontology.server.__main__"] = prev_main  # type: ignore[assignment]
        else:
            sys.modules.pop("auto_ontology.server.__main__", None)
        if had_attr:
            setattr(server_pkg, "__main__", prev_attr)
        elif hasattr(server_pkg, "__main__"):
            delattr(server_pkg, "__main__")
