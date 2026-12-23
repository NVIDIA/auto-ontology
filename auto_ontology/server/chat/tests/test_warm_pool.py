# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for bounded concurrency, lifecycle release, and configuration of ``WarmPool``."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import threading
import time
import types
from typing import Any

import pytest

from auto_ontology.server.chat import worker as worker_module
from auto_ontology.server.chat.worker import (
    CHAT_WORKER_ACQUIRE_TIMEOUT_ENV,
    CHAT_WORKER_STARTUP_TIMEOUT_ENV,
    DEFAULT_ACQUIRE_TIMEOUT_S,
    DEFAULT_MAX_CHAT_WORKERS,
    DEFAULT_STARTUP_TIMEOUT_S,
    MAX_CHAT_WORKERS_ENV,
    WarmPool,
    WorkerLease,
    WorkerPoolExhaustedError,
    WorkerStartupTimeoutError,
)


class _StubWorker:
    """Lightweight worker stub with deterministic serial IDs and controllable lifecycle."""

    def __init__(
        self,
        serial: int,
        *,
        alive: bool = True,
        ready: bool = True,
        startup_error: str | None = None,
        ready_gate: threading.Event | None = None,
        ready_error: BaseException | None = None,
        kill_gate: threading.Event | None = None,
        kill_error: BaseException | None = None,
        alive_on_kill_error: bool = False,
        alive_after_kill: bool = False,
        kill_unblocks_ready: bool = False,
    ) -> None:
        self.serial = serial
        self._alive = alive
        self._ready = ready
        self._startup_error = startup_error
        self._ready_gate = ready_gate
        self._ready_error = ready_error
        self._kill_gate = kill_gate
        self._kill_error = kill_error
        self._alive_on_kill_error = alive_on_kill_error
        self._alive_after_kill = alive_after_kill
        self._kill_unblocks_ready = kill_unblocks_ready
        self.kill_calls = 0

    @property
    def startup_error(self) -> str | None:
        return self._startup_error

    def is_alive(self) -> bool:
        return self._alive

    def drain_until_ready(self, timeout: float | None = None) -> bool:
        if self._ready_gate is not None:
            self._ready_gate.wait(timeout=timeout or 5.0)
        if self._ready_error is not None:
            raise self._ready_error
        if not self._alive:
            if self._startup_error is None:
                self._startup_error = "worker killed during startup"
            return False
        if not self._ready and self._startup_error is None:
            self._startup_error = "stub init failed"
        return self._ready

    def kill(self) -> None:
        self.kill_calls += 1
        if self._kill_gate is not None:
            self._kill_gate.wait(timeout=5.0)
        if self._kill_error is not None:
            if not self._alive_on_kill_error:
                self._alive = False
                if self._kill_unblocks_ready and self._ready_gate is not None:
                    self._ready_gate.set()
            raise self._kill_error
        if not self._alive_after_kill:
            self._alive = False
            if self._kill_unblocks_ready and self._ready_gate is not None:
                self._ready_gate.set()


class _WorkerFactory:
    """Thread-safe factory counting every spawned worker."""

    def __init__(self, **kwargs: Any) -> None:
        self._lock = threading.Lock()
        self._kwargs = kwargs
        self.created: list[_StubWorker] = []

    def __call__(self) -> _StubWorker:
        with self._lock:
            serial = len(self.created) + 1
            worker = _StubWorker(serial=serial, **self._kwargs)
            self.created.append(worker)
            return worker


def _disable_background_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)


def test_acquire_caps_concurrent_workers_and_rejects_excess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """25 concurrent acquires with ``max_workers=4`` spawn at most 4 workers."""
    _disable_background_spawn(monkeypatch)
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool(max_workers=4, acquire_timeout=0.0)
    barrier = threading.Barrier(25)

    def try_acquire() -> _StubWorker | str:
        barrier.wait()
        try:
            return pool.acquire()  # type: ignore[return-value]
        except WorkerPoolExhaustedError:
            return "exhausted"

    with ThreadPoolExecutor(max_workers=25) as executor:
        results = list(executor.map(lambda _: try_acquire(), range(25)))

    acquired = [r for r in results if isinstance(r, _StubWorker)]
    rejected = [r for r in results if r == "exhausted"]

    assert len(acquired) == 4
    assert len(rejected) == 21
    assert len({w.serial for w in acquired}) == 4
    assert len(factory.created) == 4
    assert pool.active_count == 4

    for w in acquired:
        pool.return_alive(w)  # type: ignore[arg-type]
    assert pool.active_count == 0


def test_default_pool_caps_fanout_below_25_concurrent_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression for #1040: default ``WarmPool()`` cannot fan out unboundedly."""
    _disable_background_spawn(monkeypatch)
    monkeypatch.delenv(MAX_CHAT_WORKERS_ENV, raising=False)
    monkeypatch.delenv(CHAT_WORKER_ACQUIRE_TIMEOUT_ENV, raising=False)
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool()
    assert pool.max_workers == DEFAULT_MAX_CHAT_WORKERS

    acquired: list[_StubWorker] = []
    rejected = 0
    for _ in range(25):
        try:
            acquired.append(pool.acquire())  # type: ignore[arg-type]
        except WorkerPoolExhaustedError:
            rejected += 1

    assert len(acquired) == DEFAULT_MAX_CHAT_WORKERS
    assert rejected == 25 - DEFAULT_MAX_CHAT_WORKERS
    assert len(factory.created) == DEFAULT_MAX_CHAT_WORKERS


def test_cold_start_reserves_slot_before_spawning_subprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-flight cold starts count toward capacity so excess callers never spawn."""
    _disable_background_spawn(monkeypatch)
    gate = threading.Event()
    started = threading.Event()
    created_count = 0
    lock = threading.Lock()

    def slow_worker() -> _StubWorker:
        nonlocal created_count
        with lock:
            created_count += 1
            serial = created_count
            if created_count == 2:
                started.set()
        return _StubWorker(serial=serial, ready_gate=gate)

    monkeypatch.setattr(worker_module, "PrewarmedWorker", slow_worker)
    pool = WarmPool(max_workers=2, acquire_timeout=0.0)

    with ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(pool.acquire)
        f2 = executor.submit(pool.acquire)
        assert started.wait(timeout=2.0)

        # Both slots are reserved in cold-start; a 3rd request must fail fast
        # without ever constructing a 3rd worker.
        with pytest.raises(WorkerPoolExhaustedError):
            pool.acquire()

        assert created_count == 2
        assert pool.active_count == 2

        gate.set()
        w1 = f1.result(timeout=2.0)
        w2 = f2.result(timeout=2.0)

    assert pool.active_count == 2
    pool.return_alive(w1)
    pool.return_alive(w2)
    assert pool.active_count == 0


def test_standby_spare_does_not_reduce_active_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prewarmed standby lets ``max_workers`` requests run concurrently."""
    _disable_background_spawn(monkeypatch)
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool(max_workers=3, acquire_timeout=0.0)
    pool._spawn_sync()
    assert pool._standby is not None
    assert pool.active_count == 0
    standby_serial = pool._standby.serial  # type: ignore[attr-defined]

    workers = [pool.acquire() for _ in range(3)]
    assert workers[0].serial == standby_serial  # type: ignore[attr-defined]
    assert len(factory.created) == 3
    assert pool.active_count == 3

    with pytest.raises(WorkerPoolExhaustedError):
        pool.acquire()


def test_return_alive_reuses_warm_worker_and_kills_excess_standby(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_background_spawn(monkeypatch)
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool(max_workers=2, acquire_timeout=0.0)
    w1 = pool.acquire()
    w2 = pool.acquire()
    assert pool.active_count == 2

    pool.return_alive(w1)
    assert pool.active_count == 1
    assert pool._standby is w1
    assert w1.kill_calls == 0  # type: ignore[attr-defined]

    # Standby is already occupied by w1, so returning w2 kills w2 and frees its slot.
    pool.return_alive(w2)
    assert pool.active_count == 0
    assert pool._standby is w1
    assert w2.kill_calls == 1  # type: ignore[attr-defined]

    # Next acquire reuses w1 warm without spawning a 3rd worker.
    w3 = pool.acquire()
    assert w3 is w1
    assert len(factory.created) == 2


def test_return_alive_on_dead_worker_frees_slot_and_replenishes_standby(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn_calls: list[bool] = []
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: spawn_calls.append(True))
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    spawn_calls.clear()

    w1 = pool.acquire()
    w1._alive = False  # type: ignore[attr-defined]
    pool.return_alive(w1)

    assert pool.active_count == 0
    assert pool._standby is None
    assert len(spawn_calls) == 1

    # Slot is genuinely available again.
    w2 = pool.acquire()
    assert w2 is not w1
    assert pool.active_count == 1


def test_replace_kills_worker_and_frees_capacity_even_if_kill_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn_calls: list[bool] = []
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: spawn_calls.append(True))
    workers = [
        _StubWorker(serial=1, kill_error=OSError("kill failed")),
        _StubWorker(serial=2),
    ]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: workers.pop(0))

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    spawn_calls.clear()

    w1 = pool.acquire()
    with pytest.raises(OSError, match="kill failed"):
        pool.replace(w1)

    assert w1.kill_calls == 1  # type: ignore[attr-defined]
    assert pool.active_count == 0
    assert len(spawn_calls) == 1

    w2 = pool.acquire()
    assert w2.serial == 2  # type: ignore[attr-defined]


def test_replace_holds_slot_until_worker_terminates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_background_spawn(monkeypatch)
    kill_gate = threading.Event()
    kill_started = threading.Event()

    class _SlowKillWorker(_StubWorker):
        def kill(self) -> None:
            kill_started.set()
            super().kill()

    created = [
        _SlowKillWorker(serial=1, kill_gate=kill_gate),
        _StubWorker(serial=2),
    ]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: created.pop(0))

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    w1 = pool.acquire()

    retire_thread = threading.Thread(target=pool.replace, args=(w1,))
    retire_thread.start()
    assert kill_started.wait(timeout=2.0)

    # While w1 is still in SIGTERM grace, the slot remains occupied.
    assert pool.active_count == 1
    with pytest.raises(WorkerPoolExhaustedError):
        pool.acquire()

    kill_gate.set()
    retire_thread.join(timeout=2.0)

    assert pool.active_count == 0
    w2 = pool.acquire()
    assert w2.serial == 2  # type: ignore[attr-defined]


def test_cold_start_constructor_exception_does_not_leak_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_background_spawn(monkeypatch)
    attempts = 0

    def flaky_worker() -> _StubWorker:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("cannot fork")
        return _StubWorker(serial=attempts)

    monkeypatch.setattr(worker_module, "PrewarmedWorker", flaky_worker)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)

    with pytest.raises(OSError, match="cannot fork"):
        pool.acquire()

    assert pool.active_count == 0
    w = pool.acquire()
    assert w.serial == 2  # type: ignore[attr-defined]
    assert pool.active_count == 1


def test_failed_startup_worker_releases_slot_and_never_becomes_standby(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_background_spawn(monkeypatch)
    workers = [
        _StubWorker(serial=1, alive=False, ready=False, startup_error="import error"),
        _StubWorker(serial=2, alive=True, ready=True),
    ]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: workers.pop(0))

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    failed = pool.acquire()
    assert failed.startup_error == "import error"
    assert pool.active_count == 1

    with pytest.raises(WorkerPoolExhaustedError):
        pool.acquire()

    pool.return_alive(failed)
    assert pool.active_count == 0
    assert pool._standby is None

    healthy = pool.acquire()
    assert healthy.serial == 2  # type: ignore[attr-defined]


def test_double_release_is_idempotent_and_cannot_over_increment_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_background_spawn(monkeypatch)
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool(max_workers=2, acquire_timeout=0.0)
    w1 = pool.acquire()
    w2 = pool.acquire()

    # Concurrently release w1 multiple times via both return_alive and replace.
    barrier = threading.Barrier(6)

    def release_many(idx: int) -> None:
        barrier.wait()
        if idx % 2 == 0:
            pool.return_alive(w1)
        else:
            pool.replace(w1)

    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(release_many, range(6)))

    # Only w1's single slot was freed; w2 still occupies slot 2.
    assert pool.active_count == 1
    w3 = pool.acquire()
    assert pool.active_count == 2

    # Capacity is still strictly bounded to 2.
    with pytest.raises(WorkerPoolExhaustedError):
        pool.acquire()

    pool.return_alive(w2)
    pool.return_alive(w3)
    assert pool.active_count == 0


def test_checkout_context_manager_releases_on_normal_and_error_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_background_spawn(monkeypatch)
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)

    with pool.checkout() as w1:
        assert pool.active_count == 1
        with pytest.raises(WorkerPoolExhaustedError):
            pool.acquire()

    assert pool.active_count == 0
    assert pool._standby is w1
    assert w1.kill_calls == 0  # type: ignore[attr-defined]

    with pytest.raises(RuntimeError, match="boom"):
        with pool.checkout() as w2:
            assert w2 is w1
            raise RuntimeError("boom")

    assert pool.active_count == 0
    assert w1.kill_calls == 1  # type: ignore[attr-defined]


def test_acquire_timeout_waits_and_reuses_released_warm_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_background_spawn(monkeypatch)
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool(max_workers=1, acquire_timeout=0.5)
    w1 = pool.acquire()

    def release_soon() -> None:
        time.sleep(0.05)
        pool.return_alive(w1)

    threading.Thread(target=release_soon, daemon=True).start()

    start = time.monotonic()
    w2 = pool.acquire()
    elapsed = time.monotonic() - start

    assert w2 is w1
    assert elapsed < 0.4
    assert len(factory.created) == 1
    assert pool.active_count == 1
    pool.return_alive(w2)


def test_acquire_timeout_raises_after_deadline_when_pool_stays_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_background_spawn(monkeypatch)
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool(max_workers=1, acquire_timeout=0.05)
    w1 = pool.acquire()

    start = time.monotonic()
    with pytest.raises(WorkerPoolExhaustedError):
        pool.acquire()
    elapsed = time.monotonic() - start

    assert elapsed >= 0.04
    assert len(factory.created) == 1
    pool.return_alive(w1)


def test_shutdown_kills_standby_and_active_workers_and_wakes_waiters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_background_spawn(monkeypatch)
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool(max_workers=1, acquire_timeout=5.0)
    pool._spawn_sync()
    w1 = pool.acquire()
    pool._spawn_sync()
    standby = pool._standby
    assert standby is not None

    waiter_error: list[BaseException] = []
    waiter_started = threading.Event()

    def waiter() -> None:
        waiter_started.set()
        try:
            pool.acquire(timeout=5.0)
        except BaseException as exc:  # noqa: BLE001
            waiter_error.append(exc)

    thread = threading.Thread(target=waiter)
    thread.start()
    waiter_started.wait(timeout=1.0)
    time.sleep(0.03)

    start = time.monotonic()
    pool.shutdown()
    thread.join(timeout=1.0)
    elapsed = time.monotonic() - start

    assert elapsed < 1.0
    assert len(waiter_error) == 1
    assert isinstance(waiter_error[0], WorkerPoolExhaustedError)
    assert w1.kill_calls == 1  # type: ignore[attr-defined]
    assert standby.kill_calls == 1  # type: ignore[attr-defined]

    with pytest.raises(WorkerPoolExhaustedError):
        pool.acquire()


def test_refresh_discards_stale_inflight_standby(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A standby spawned before ``refresh()`` must be killed, not installed."""
    _disable_background_spawn(monkeypatch)
    gate = threading.Event()
    started = threading.Event()

    class _GatedWorker(_StubWorker):
        def drain_until_ready(self, timeout: float | None = None) -> bool:
            started.set()
            return super().drain_until_ready(timeout=timeout)

    stale = _GatedWorker(serial=1, ready_gate=gate)
    fresh = _StubWorker(serial=2)
    queue = [stale, fresh]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: queue.pop(0))

    pool = WarmPool(max_workers=2)
    gen0 = pool._standby_generation
    t = threading.Thread(target=pool._spawn_sync, args=(gen0,))
    t.start()
    assert started.wait(timeout=2.0)

    pool.refresh()
    gate.set()
    t.join(timeout=2.0)

    assert stale.kill_calls == 1
    assert pool._standby is None

    pool._spawn_sync()
    assert pool._standby is fresh


def test_shutdown_during_inflight_cold_start_kills_worker_and_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker finishing cold-start after ``shutdown()`` must be killed, not leaked."""
    _disable_background_spawn(monkeypatch)
    gate = threading.Event()
    started = threading.Event()

    class _SlowWorker(_StubWorker):
        def drain_until_ready(self, timeout: float | None = None) -> bool:
            started.set()
            return super().drain_until_ready(timeout=timeout)

    slow = _SlowWorker(serial=1, ready_gate=gate)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: slow)

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    errors: list[BaseException] = []

    def runner() -> None:
        try:
            pool.acquire()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=runner)
    t.start()
    assert started.wait(timeout=2.0)

    pool.shutdown()
    gate.set()
    t.join(timeout=2.0)

    assert len(errors) == 1
    assert isinstance(errors[0], WorkerPoolExhaustedError)
    assert slow.kill_calls == 1
    assert pool.active_count == 0


def test_concurrent_replaces_deduplicate_background_standby_spawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simultaneous ``replace()`` calls should spawn at most one standby worker."""
    gate = threading.Event()
    standby_spawns = 0
    lock = threading.Lock()
    active_mode = True

    def factory() -> _StubWorker:
        nonlocal standby_spawns
        with lock:
            if active_mode:
                return _StubWorker(serial=1)
            standby_spawns += 1
            return _StubWorker(serial=100 + standby_spawns, ready_gate=gate)

    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    # Suppress initial boot spawn, then restore real _spawn_async for replace().
    real_spawn_async = WarmPool._spawn_async
    _disable_background_spawn(monkeypatch)
    pool = WarmPool(max_workers=4, acquire_timeout=0.0)
    workers = [pool.acquire() for _ in range(4)]

    monkeypatch.setattr(WarmPool, "_spawn_async", real_spawn_async)
    active_mode = False

    barrier = threading.Barrier(4)

    def do_replace(w: _StubWorker) -> None:
        barrier.wait()
        pool.replace(w)  # type: ignore[arg-type]

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(do_replace, workers))

    # Give the single background spawn thread a moment to enter factory().
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and standby_spawns == 0:
        time.sleep(0.01)

    assert standby_spawns == 1
    gate.set()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and pool._standby is None:
        time.sleep(0.01)
    assert pool._standby is not None
    assert standby_spawns == 1
    assert pool.active_count == 0


def test_env_var_parsing_valid_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _disable_background_spawn(monkeypatch)

    monkeypatch.setenv(MAX_CHAT_WORKERS_ENV, " 6 ")
    monkeypatch.setenv(CHAT_WORKER_ACQUIRE_TIMEOUT_ENV, " 1.5 ")
    pool = WarmPool()
    assert pool.max_workers == 6
    assert pool.acquire_timeout == 1.5

    # Blank values fall back silently to defaults.
    monkeypatch.setenv(MAX_CHAT_WORKERS_ENV, "   ")
    monkeypatch.setenv(CHAT_WORKER_ACQUIRE_TIMEOUT_ENV, "")
    pool_blank = WarmPool()
    assert pool_blank.max_workers == DEFAULT_MAX_CHAT_WORKERS
    assert pool_blank.acquire_timeout == DEFAULT_ACQUIRE_TIMEOUT_S

    # Invalid / non-positive values log warnings and never disable the bound.
    for bad_workers in ("0", "-4", "abc", "2.5"):
        caplog.clear()
        monkeypatch.setenv(MAX_CHAT_WORKERS_ENV, bad_workers)
        with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
            p = WarmPool()
        assert p.max_workers == DEFAULT_MAX_CHAT_WORKERS
        assert any(MAX_CHAT_WORKERS_ENV in r.message for r in caplog.records)

    for bad_timeout in ("-1", "nan", "inf", "-inf", "nope", "1e100"):
        caplog.clear()
        monkeypatch.setenv(CHAT_WORKER_ACQUIRE_TIMEOUT_ENV, bad_timeout)
        with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
            p = WarmPool()
        assert p.acquire_timeout == DEFAULT_ACQUIRE_TIMEOUT_S
        assert any(CHAT_WORKER_ACQUIRE_TIMEOUT_ENV in r.message for r in caplog.records)


@pytest.mark.parametrize("bad_max", [0, -1, True, False])
def test_explicit_invalid_max_workers_raises(
    monkeypatch: pytest.MonkeyPatch, bad_max: Any
) -> None:
    _disable_background_spawn(monkeypatch)
    with pytest.raises(ValueError, match="max_workers"):
        WarmPool(max_workers=bad_max)


@pytest.mark.parametrize(
    "bad_timeout", [-0.1, float("nan"), float("inf"), float("-inf"), True, 1e100]
)
def test_explicit_invalid_timeout_raises(
    monkeypatch: pytest.MonkeyPatch, bad_timeout: Any
) -> None:
    _disable_background_spawn(monkeypatch)
    with pytest.raises(ValueError, match="acquire_timeout"):
        WarmPool(max_workers=2, acquire_timeout=bad_timeout)

    pool = WarmPool(max_workers=2)
    with pytest.raises(ValueError, match="timeout"):
        pool.acquire(timeout=bad_timeout)


def test_env_out_of_range_timeout_falls_back_to_exhaustion_without_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Out-of-range finite env timeouts (e.g. 1e100) must not raise OverflowError."""
    _disable_background_spawn(monkeypatch)
    monkeypatch.setenv(CHAT_WORKER_ACQUIRE_TIMEOUT_ENV, "1e100")
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool(max_workers=1)
    w1 = pool.acquire()
    try:
        with pytest.raises(WorkerPoolExhaustedError):
            pool.acquire()
    finally:
        pool.return_alive(w1)


def test_acquire_accepts_threading_timeout_max_without_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Waiting with ``threading.TIMEOUT_MAX`` wakes cleanly without OverflowError."""
    _disable_background_spawn(monkeypatch)
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    w1 = pool.acquire()

    def release_soon() -> None:
        time.sleep(0.05)
        pool.return_alive(w1)

    threading.Thread(target=release_soon, daemon=True).start()

    w2 = pool.acquire(timeout=threading.TIMEOUT_MAX)
    assert w2 is w1
    pool.return_alive(w2)


def test_stale_lease_release_after_worker_reuse_cannot_kill_new_checkout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Release idempotency is per checkout lease, not per ``id(worker)``."""
    _disable_background_spawn(monkeypatch)
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    lease_a = pool.acquire_lease()
    pool.return_alive(lease_a)

    lease_b = pool.acquire_lease()
    assert lease_b.worker is lease_a.worker
    assert lease_b.lease_id != lease_a.lease_id

    # Stale replace() and return_alive() from checkout A must be ignored.
    pool.replace(lease_a)
    pool.return_alive(lease_a)
    assert lease_b.worker.kill_calls == 0  # type: ignore[attr-defined]
    assert lease_b.worker.is_alive() is True
    assert pool.active_count == 1

    # Checkout B still releases its worker normally.
    pool.return_alive(lease_b)
    assert pool.active_count == 0
    assert pool._standby is lease_b.worker


def test_cold_start_readiness_exception_retires_spawned_child_and_frees_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If ``drain_until_ready()`` raises after spawn, the child must be killed."""
    _disable_background_spawn(monkeypatch)
    broken = _StubWorker(serial=1, ready_error=EOFError("ipc pipe broken"))
    healthy = _StubWorker(serial=2)
    queue = [broken, healthy]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: queue.pop(0))

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    with pytest.raises(EOFError, match="ipc pipe broken"):
        pool.acquire()

    assert broken.kill_calls == 1
    assert broken.is_alive() is False
    assert pool.active_count == 0

    w = pool.acquire()
    assert w is healthy
    pool.return_alive(w)


def test_replace_keeps_capacity_reserved_while_child_remains_alive_after_kill_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capacity must stay reserved when termination fails and child stays alive."""
    _disable_background_spawn(monkeypatch)
    stubborn = _StubWorker(
        serial=1,
        kill_error=OSError("EPERM"),
        alive_on_kill_error=True,
    )
    replacement = _StubWorker(serial=2)
    queue = [stubborn, replacement]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: queue.pop(0))

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    w1 = pool.acquire()
    try:
        with pytest.raises(OSError, match="EPERM"):
            pool.replace(w1)

        # Child is still alive: capacity stays occupied and acquisition fails.
        assert stubborn.is_alive() is True
        assert pool.active_count == 1
        with pytest.raises(WorkerPoolExhaustedError):
            pool.acquire()

        # Once the child exits and is reaped, capacity frees and acquire succeeds.
        stubborn._alive = False
        assert pool.active_count == 0
        w2 = pool.acquire()
        assert w2 is replacement
        pool.return_alive(w2)
    finally:
        stubborn._alive = False
        pool.shutdown()


def test_return_alive_retiring_excess_holds_slot_until_reaped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Excess workers retired by ``return_alive()`` keep capacity until exit."""
    _disable_background_spawn(monkeypatch)
    w1_stub = _StubWorker(serial=1)
    w2_stub = _StubWorker(serial=2, alive_after_kill=True)
    w3_stub = _StubWorker(serial=3)
    queue = [w1_stub, w2_stub, w3_stub]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: queue.pop(0))

    pool = WarmPool(max_workers=2, acquire_timeout=0.0)
    try:
        a = pool.acquire()
        b = pool.acquire()
        # First return fills standby; second return retires b.
        pool.return_alive(a)
        pool.return_alive(b)

        # b survived kill(), so 1 slot remains reserved until b exits.
        assert w2_stub.is_alive() is True
        assert pool.active_count == 1

        # Only 1 of 2 slots can be checked out while b is still alive.
        c = pool.acquire()
        assert c is w1_stub
        with pytest.raises(WorkerPoolExhaustedError):
            pool.acquire()

        # Allow the background reaper's retry kill() to terminate b.
        w2_stub._alive_after_kill = False
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool.active_count != 1:
            time.sleep(0.02)
        assert w2_stub.is_alive() is False
        assert pool.active_count == 1

        d = pool.acquire()
        assert d is w3_stub
        pool.return_alive(c)
        pool.return_alive(d)
    finally:
        w2_stub._alive_after_kill = False
        w2_stub._alive = False
        pool.shutdown()


def test_refresh_coalesces_generations_and_preserves_single_standby_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated ``refresh()`` calls coalesce and wait for prior standby exit."""
    ready_gate = threading.Event()
    kill_gate = threading.Event()
    gen0_started = threading.Event()
    created: list[_StubWorker] = []
    lock = threading.Lock()

    class _TrackedStandby(_StubWorker):
        def drain_until_ready(self, timeout: float | None = None) -> bool:
            if self.serial == 1:
                gen0_started.set()
            return super().drain_until_ready(timeout=timeout)

    def factory() -> _StubWorker:
        with lock:
            serial = len(created) + 1
            if serial == 1:
                w: _StubWorker = _TrackedStandby(
                    serial=serial,
                    ready_gate=ready_gate,
                    kill_gate=kill_gate,
                    kill_unblocks_ready=True,
                )
            else:
                w = _StubWorker(serial=serial)
            created.append(w)
            return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)
    pool = WarmPool(max_workers=2, acquire_timeout=0.0)
    try:
        assert gen0_started.wait(timeout=2.0)
        assert len(created) == 1

        # Trigger 4 refreshes concurrently while gen 0 is blocked in kill_gate.
        initial_gen = pool._standby_generation
        refresh_threads = [
            threading.Thread(target=pool.refresh, daemon=True) for _ in range(4)
        ]
        for t in refresh_threads:
            t.start()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with pool._cond:
                gen = pool._standby_generation
            if gen >= initial_gen + len(refresh_threads) and created[0].kill_calls >= 1:
                break
            time.sleep(0.005)
        with pool._cond:
            assert pool._standby_generation == initial_gen + len(refresh_threads)
        assert created[0].kill_calls == 1

        # Budget is preserved: no replacement spawns before gen 0 has exited.
        assert len(created) == 1
        assert created[0].is_alive() is True

        # Allow gen 0's kill to finish; all 4 refreshes coalesce to 1 fresh spawn.
        kill_gate.set()
        for t in refresh_threads:
            t.join(timeout=2.0)

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool._standby is None:
            time.sleep(0.01)

        assert created[0].kill_calls == 1
        assert created[0].is_alive() is False
        assert len(created) == 2
        assert pool._standby is created[1]
    finally:
        kill_gate.set()
        ready_gate.set()
        pool.shutdown()


def test_shutdown_terminates_hanging_starting_cold_start_and_standby_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``shutdown()`` must find and kill children still blocked in startup."""
    standby_gate = threading.Event()
    cold_gate = threading.Event()
    standby_started = threading.Event()
    cold_started = threading.Event()
    created: list[_StubWorker] = []
    lock = threading.Lock()

    class _HangingWorker(_StubWorker):
        def __init__(
            self,
            serial: int,
            started_evt: threading.Event,
            gate: threading.Event,
        ) -> None:
            super().__init__(
                serial=serial,
                ready_gate=gate,
                kill_unblocks_ready=True,
            )
            self._started_evt = started_evt

        def drain_until_ready(self, timeout: float | None = None) -> bool:
            self._started_evt.set()
            return super().drain_until_ready(timeout=timeout)

    def factory() -> _StubWorker:
        with lock:
            serial = len(created) + 1
            if serial == 1:
                w = _HangingWorker(serial, standby_started, standby_gate)
            else:
                w = _HangingWorker(serial, cold_started, cold_gate)
            created.append(w)
            return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    assert standby_started.wait(timeout=2.0)

    errors: list[BaseException] = []

    def run_cold_start() -> None:
        try:
            pool.acquire()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=run_cold_start)
    t.start()
    assert cold_started.wait(timeout=2.0)
    assert len(created) == 2

    start = time.monotonic()
    pool.shutdown()
    elapsed = time.monotonic() - start
    t.join(timeout=2.0)

    assert elapsed < 1.0
    assert created[0].kill_calls == 1
    assert created[0].is_alive() is False
    assert created[1].kill_calls == 1
    assert created[1].is_alive() is False
    assert len(errors) == 1
    assert isinstance(errors[0], WorkerPoolExhaustedError)
    assert pool.active_count == 0


def test_replace_and_acquire_lease_retains_slot_against_competing_callers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Atomic orphan replacement must not let another caller steal the freed slot."""
    _disable_background_spawn(monkeypatch)
    kill_gate = threading.Event()
    kill_started = threading.Event()

    class _GatedKillWorker(_StubWorker):
        def kill(self) -> None:
            kill_started.set()
            super().kill()

    old_w = _GatedKillWorker(serial=1, kill_gate=kill_gate)
    new_w = _StubWorker(serial=2)
    queue = [old_w, new_w]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: queue.pop(0))

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    old_lease = pool.acquire_lease()

    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            fut = executor.submit(pool.replace_and_acquire_lease, old_lease)
            assert kill_started.wait(timeout=2.0)

            # While old_w is retiring, a competing caller cannot steal the slot.
            with pytest.raises(WorkerPoolExhaustedError):
                pool.acquire()

            kill_gate.set()
            new_lease = fut.result(timeout=2.0)
        finally:
            kill_gate.set()

    assert old_w.kill_calls == 1
    assert new_lease.worker is new_w
    assert pool.active_count == 1
    pool.return_alive(new_lease)
    assert pool.active_count == 0


def test_stale_lease_from_shutdown_pool_cannot_release_checkout_in_recreated_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lease from an earlier pool must not match the same lease ID in a new pool."""
    _disable_background_spawn(monkeypatch)
    factory = _WorkerFactory()
    monkeypatch.setattr(worker_module, "PrewarmedWorker", factory)

    pool1 = WarmPool(max_workers=1, acquire_timeout=0.0)
    lease1 = pool1.acquire_lease()
    pool1.shutdown()

    pool2 = WarmPool(max_workers=1, acquire_timeout=0.0)
    lease2 = pool2.acquire_lease()
    assert lease1.lease_id == lease2.lease_id
    assert lease1.pool_id != lease2.pool_id

    # Stale lease from pool1 must be ignored by pool2 despite matching lease_id.
    pool2.replace(lease1)
    pool2.return_alive(lease1)
    assert pool2.active_count == 1
    assert lease2.worker.kill_calls == 0  # type: ignore[attr-defined]
    assert lease2.worker.is_alive() is True

    # Even a forged lease sharing pool_id + lease_id with a different worker is ignored.
    forged = WorkerLease(
        worker=lease1.worker,
        lease_id=lease2.lease_id,
        pool_id=lease2.pool_id,
    )
    pool2.replace(forged)
    assert pool2.active_count == 1
    assert lease2.worker.kill_calls == 0  # type: ignore[attr-defined]

    # The genuine checkout in pool2 still releases cleanly.
    pool2.return_alive(lease2)
    assert pool2.active_count == 0


def test_replace_and_acquire_lease_blocks_post_exit_competitor_at_cap_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A competitor arriving after old worker exit cannot steal or double-book cap 1."""
    _disable_background_spawn(monkeypatch)
    exited_evt = threading.Event()
    proceed_evt = threading.Event()

    class _PostExitPauseWorker(_StubWorker):
        def kill(self) -> None:
            self.kill_calls += 1
            self._alive = False
            exited_evt.set()
            proceed_evt.wait(timeout=5.0)

    old_w = _PostExitPauseWorker(serial=1)
    new_w = _StubWorker(serial=2)
    extra_w = _StubWorker(serial=3)
    queue = [old_w, new_w, extra_w]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: queue.pop(0))

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    old_lease = pool.acquire_lease()

    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            fut = executor.submit(pool.replace_and_acquire_lease, old_lease)
            assert exited_evt.wait(timeout=2.0)
            # Old child has already exited, BEFORE replacement re-acquires _cond.
            assert old_w.is_alive() is False
            assert pool.active_count == 1

            # Competing acquire must NOT reap the transfer slot or admit a 2nd lease.
            with pytest.raises(WorkerPoolExhaustedError):
                pool.acquire()

            proceed_evt.set()
            new_lease = fut.result(timeout=2.0)
        finally:
            proceed_evt.set()

    assert old_w.kill_calls == 1
    assert new_lease.worker is new_w
    assert extra_w in queue  # Never spawned a second concurrent worker.
    assert pool.active_count == 1
    pool.return_alive(new_lease)
    assert pool.active_count == 0


def test_replace_and_acquire_lease_retains_slot_across_delayed_exit_with_competitor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When exit is delayed past the first kill, replacement keeps its reservation."""
    _disable_background_spawn(monkeypatch)
    first_kill_done = threading.Event()

    class _DelayedExitWorker(_StubWorker):
        def kill(self) -> None:
            self.kill_calls += 1
            if self.kill_calls == 1:
                first_kill_done.set()
                return
            self._alive = False

    old_w = _DelayedExitWorker(serial=1, alive_after_kill=True)
    new_w = _StubWorker(serial=2)
    extra_w = _StubWorker(serial=3)
    queue = [old_w, new_w, extra_w]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: queue.pop(0))

    pool = WarmPool(max_workers=1, acquire_timeout=0.5)
    old_lease = pool.acquire_lease()

    with ThreadPoolExecutor(max_workers=2) as executor:
        replace_fut = executor.submit(pool.replace_and_acquire_lease, old_lease)
        assert first_kill_done.wait(timeout=2.0)

        # Dispatch a competing acquirer while old_w is still alive after kill #1.
        competing_fut = executor.submit(pool.acquire, 0.25)
        new_lease = replace_fut.result(timeout=2.0)
        with pytest.raises(WorkerPoolExhaustedError):
            competing_fut.result(timeout=2.0)

    assert old_w.kill_calls >= 2
    assert old_w.is_alive() is False
    assert new_lease.worker is new_w
    assert extra_w in queue
    assert pool.active_count == 1
    pool.return_alive(new_lease)
    assert pool.active_count == 0


def test_replace_and_acquire_lease_hands_off_to_reaper_when_abandoned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If replacement times out while old worker is alive, slot stays counted until exit."""
    _disable_background_spawn(monkeypatch)
    old_w = _StubWorker(serial=1, alive_after_kill=True)
    new_w = _StubWorker(serial=2)
    queue = [old_w, new_w]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: queue.pop(0))

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    old_lease = pool.acquire_lease()
    try:
        with pytest.raises(WorkerPoolExhaustedError):
            pool.replace_and_acquire_lease(old_lease)

        assert old_w.is_alive() is True
        assert pool.active_count == 1
        with pytest.raises(WorkerPoolExhaustedError):
            pool.acquire()

        # Once the reaper terminates old_w, the slot frees normally.
        old_w._alive_after_kill = False
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool.active_count != 0:
            time.sleep(0.02)
        assert pool.active_count == 0
        acquired = pool.acquire()
        assert acquired is new_w
        pool.return_alive(acquired)
    finally:
        old_w._alive_after_kill = False
        old_w._alive = False
        pool.shutdown()


class _FakeProcForReadiness:
    """Minimal process stub exercising real ``PrewarmedWorker.drain_until_ready``."""

    def __init__(
        self,
        *,
        alive: bool = True,
        alive_after_kill: bool = False,
        kill_error: BaseException | None = None,
    ) -> None:
        self.alive = alive
        self.exitcode: int | None = None
        self.alive_after_kill = alive_after_kill
        self.kill_error = kill_error
        self.kill_attempts = 0

    def is_alive(self) -> bool:
        return self.alive

    def terminate(self) -> None:
        self.kill_attempts += 1
        if self.kill_error is not None:
            raise self.kill_error
        if not self.alive_after_kill:
            self.alive = False

    def kill(self) -> None:
        self.terminate()

    def join(self, timeout: float | None = None) -> None:
        pass


class _BlockingOutQueue:
    """Queue stub simulating a child that either stalls forever or sends READY."""

    def __init__(
        self,
        ready_items: list[Any] | None = None,
        *,
        entered: threading.Event | None = None,
    ) -> None:
        self._items = list(ready_items or [])
        self._entered = entered

    def get(self, timeout: float | None = None) -> Any:
        if self._entered is not None:
            self._entered.set()
        if self._items:
            return self._items.pop(0)
        if timeout is not None and timeout > 0:
            time.sleep(min(timeout, 0.02))
        raise worker_module.Empty

    def get_nowait(self) -> Any:
        if self._items:
            return self._items.pop(0)
        raise worker_module.Empty


_RealPrewarmedWorker = worker_module.PrewarmedWorker


def _build_real_worker_with_stubs(
    proc: _FakeProcForReadiness,
    out_q: _BlockingOutQueue,
) -> worker_module.PrewarmedWorker:
    w = _RealPrewarmedWorker.__new__(_RealPrewarmedWorker)
    w._proc = proc  # type: ignore[assignment]
    w._out_q = out_q  # type: ignore[assignment]
    w._in_q = _BlockingOutQueue()  # type: ignore[assignment]
    w._startup_error = None
    return w


def test_stalled_cold_start_times_out_retires_child_and_holds_slot_until_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A live child that never sends READY must time out, retire, and free on exit."""
    _disable_background_spawn(monkeypatch)

    # 1) Stalled child that exits on kill() frees the slot immediately on timeout.
    stalled_proc = _FakeProcForReadiness(alive=True)
    healthy_proc = _FakeProcForReadiness(alive=True)
    stalled_worker = _build_real_worker_with_stubs(stalled_proc, _BlockingOutQueue())
    healthy_worker = _build_real_worker_with_stubs(
        healthy_proc, _BlockingOutQueue([(worker_module._TAG_READY, None)])
    )
    queue = [stalled_worker, healthy_worker]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: queue.pop(0))

    pool = WarmPool(max_workers=1, acquire_timeout=0.0, startup_timeout=0.06)
    start = time.monotonic()
    with pytest.raises(WorkerStartupTimeoutError):
        pool.acquire()
    elapsed = time.monotonic() - start

    assert elapsed < 1.0
    assert stalled_proc.kill_attempts >= 1
    assert stalled_proc.is_alive() is False
    assert pool.active_count == 0

    # A child that reports READY before the deadline receives its lease normally.
    lease = pool.acquire_lease()
    assert lease.worker is healthy_worker
    assert pool.active_count == 1
    pool.return_alive(lease)
    assert pool.active_count == 0

    # 2) Stalled child that survives kill() keeps its slot reserved until it exits.
    stubborn_proc = _FakeProcForReadiness(alive=True, alive_after_kill=True)
    stubborn_worker = _build_real_worker_with_stubs(stubborn_proc, _BlockingOutQueue())
    replacement_worker = _build_real_worker_with_stubs(
        _FakeProcForReadiness(alive=True),
        _BlockingOutQueue([(worker_module._TAG_READY, None)]),
    )
    queue2 = [stubborn_worker, replacement_worker]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: queue2.pop(0))

    pool2 = WarmPool(max_workers=1, acquire_timeout=0.0, startup_timeout=0.06)
    try:
        with pytest.raises(WorkerStartupTimeoutError):
            pool2.acquire()

        assert stubborn_proc.is_alive() is True
        assert pool2.active_count == 1
        with pytest.raises(WorkerPoolExhaustedError):
            pool2.acquire()

        stubborn_proc.alive_after_kill = False
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool2.active_count != 0:
            time.sleep(0.02)
        assert stubborn_proc.is_alive() is False
        assert pool2.active_count == 0

        next_lease = pool2.acquire_lease()
        assert next_lease.worker is replacement_worker
        pool2.return_alive(next_lease)
    finally:
        stubborn_proc.alive_after_kill = False
        stubborn_proc.alive = False
        pool2.shutdown()


def test_startup_timeout_env_var_and_validation(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _disable_background_spawn(monkeypatch)

    monkeypatch.setenv(CHAT_WORKER_STARTUP_TIMEOUT_ENV, " 45.5 ")
    assert WarmPool().startup_timeout == 45.5

    monkeypatch.setenv(CHAT_WORKER_STARTUP_TIMEOUT_ENV, "   ")
    assert WarmPool().startup_timeout == DEFAULT_STARTUP_TIMEOUT_S

    for bad_raw in ("0", "-5", "nan", "inf", "-inf", "abc", "1e100"):
        caplog.clear()
        monkeypatch.setenv(CHAT_WORKER_STARTUP_TIMEOUT_ENV, bad_raw)
        with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
            p = WarmPool()
        assert p.startup_timeout == DEFAULT_STARTUP_TIMEOUT_S
        assert any(
            CHAT_WORKER_STARTUP_TIMEOUT_ENV in rec.message for rec in caplog.records
        )

    for bad_val in (
        0,
        -0.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        1e100,
    ):
        with pytest.raises(ValueError, match="startup_timeout"):
            WarmPool(max_workers=1, startup_timeout=bad_val)  # type: ignore[arg-type]


def test_shutdown_unblocks_stalled_startup_and_retains_surviving_child_for_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown must unblock readiness waits and keep surviving children tracked."""
    _disable_background_spawn(monkeypatch)
    entered = threading.Event()
    proc = _FakeProcForReadiness(alive=True, kill_error=OSError("EPERM"))
    worker = _build_real_worker_with_stubs(proc, _BlockingOutQueue(entered=entered))
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: worker)

    pool = WarmPool(max_workers=1, acquire_timeout=0.0, startup_timeout=30.0)
    errors: list[BaseException] = []

    def run_acquire() -> None:
        try:
            pool.acquire()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=run_acquire, daemon=True)
    t.start()
    assert entered.wait(timeout=2.0)

    try:
        # First shutdown fails to kill the stubborn child, but must still unblock
        # the waiting acquisition thread and retain tracking of the survivor.
        start = time.monotonic()
        pool.shutdown()
        t.join(timeout=1.5)
        elapsed = time.monotonic() - start

        assert elapsed < 1.5
        assert not t.is_alive()
        assert len(errors) == 1
        assert isinstance(errors[0], WorkerPoolExhaustedError)
        assert proc.kill_attempts >= 1
        assert proc.is_alive() is True
        assert pool.active_count == 1

        # Once termination can succeed, a retry shutdown terminates and reaps it.
        proc.kill_error = None
        pool.shutdown()
        assert proc.is_alive() is False
        assert pool.active_count == 0
    finally:
        proc.kill_error = None
        proc.alive = False
        pool.shutdown()


def test_replace_and_acquire_lease_checks_deadline_before_both_reservation_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slow termination past ``acquire_timeout`` must not reserve a replacement slot."""
    _disable_background_spawn(monkeypatch)

    class _SlowExitWorker(_StubWorker):
        def __init__(self, serial: int, delay: float, **kw: Any) -> None:
            super().__init__(serial=serial, **kw)
            self._delay = delay

        def kill(self) -> None:
            self.kill_calls += 1
            time.sleep(self._delay)
            if not self._alive_after_kill:
                self._alive = False

    # 1) max_workers=1: exit confirmed after 0.15s (> 0.05s deadline) must NOT
    #    reserve or spawn a replacement child.
    slow_exited = _SlowExitWorker(serial=1, delay=0.15)
    unspawned = _StubWorker(serial=2)
    q1 = [slow_exited, unspawned]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q1.pop(0))

    pool1 = WarmPool(max_workers=1, acquire_timeout=0.05)
    old_lease = pool1.acquire_lease()
    with pytest.raises(WorkerPoolExhaustedError):
        pool1.replace_and_acquire_lease(old_lease)
    assert slow_exited.is_alive() is False
    assert unspawned in q1
    assert pool1.active_count == 0

    # 2) max_workers=2: unfinished termination past deadline must NOT reserve
    #    the second open slot either, and must hand the live child to the reaper.
    slow_alive = _SlowExitWorker(serial=10, delay=0.15, alive_after_kill=True)
    unspawned2 = _StubWorker(serial=11)
    q2 = [slow_alive, unspawned2]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q2.pop(0))

    pool2 = WarmPool(max_workers=2, acquire_timeout=0.05)
    try:
        old_lease2 = pool2.acquire_lease()
        with pytest.raises(WorkerPoolExhaustedError):
            pool2.replace_and_acquire_lease(old_lease2)
        assert slow_alive.is_alive() is True
        assert unspawned2 in q2
        assert pool2.active_count == 1  # Only live retiring orphan counted.

        slow_alive._alive_after_kill = False
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool2.active_count != 0:
            time.sleep(0.02)
        assert slow_alive.is_alive() is False
        assert pool2.active_count == 0
    finally:
        slow_alive._alive_after_kill = False
        slow_alive._alive = False
        pool2.shutdown()

    # 3) Timely exit before deadline still transfers the slot exclusively.
    fast_old = _SlowExitWorker(serial=20, delay=0.005)
    fast_new = _StubWorker(serial=21)
    q3 = [fast_old, fast_new]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q3.pop(0))

    pool3 = WarmPool(max_workers=1, acquire_timeout=0.5)
    lease3 = pool3.acquire_lease()
    new_lease3 = pool3.replace_and_acquire_lease(lease3)
    assert new_lease3.worker is fast_new
    assert pool3.active_count == 1
    pool3.return_alive(new_lease3)
    assert pool3.active_count == 0


def test_replace_and_acquire_lease_rolls_back_slot_and_standby_on_reaper_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If ``_ensure_reaper()`` fails after reserving a second slot, roll back cleanly."""
    _disable_background_spawn(monkeypatch)

    # 1) Standby position stays free: detached standby is restored and slot is freed.
    live_orphan = _StubWorker(serial=1, alive_after_kill=True)
    standby_w = _StubWorker(serial=2)
    extra_w = _StubWorker(serial=3)
    q1 = [live_orphan, standby_w, extra_w]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q1.pop(0))

    pool1 = WarmPool(max_workers=2, acquire_timeout=0.0)
    try:
        orphan_lease = pool1.acquire_lease()
        pool1._spawn_sync()
        assert pool1._standby is standby_w

        monkeypatch.setattr(
            pool1,
            "_ensure_reaper",
            lambda: (_ for _ in ()).throw(RuntimeError("can't start reaper")),
        )
        with pytest.raises(RuntimeError, match="can't start reaper"):
            pool1.replace_and_acquire_lease(orphan_lease)

        # Reserved slot rolled back; only the still-alive orphan holds capacity.
        assert pool1.active_count == 1
        assert pool1._standby is standby_w
        assert standby_w.is_alive() is True

        # Slot 2 is usable immediately and reuses the restored standby.
        lease2 = pool1.acquire_lease()
        assert lease2.worker is standby_w
        assert pool1.active_count == 2
        pool1.return_alive(lease2)

        # Once the orphan exits, both slots are free.
        live_orphan._alive = False
        assert pool1.active_count == 0
    finally:
        live_orphan._alive_after_kill = False
        live_orphan._alive = False
        pool1.shutdown()

    # 2) Pool refreshed before reaper fails: stale detached standby is retired,
    #    not restored into ``_standby``.
    live_orphan2 = _StubWorker(serial=10, alive_after_kill=True)
    stale_standby = _StubWorker(serial=11)
    q2 = [live_orphan2, stale_standby]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q2.pop(0))

    pool2 = WarmPool(max_workers=2, acquire_timeout=0.0)
    try:
        orphan_lease2 = pool2.acquire_lease()
        pool2._spawn_sync()
        assert pool2._standby is stale_standby

        def refresh_then_fail_reaper() -> None:
            pool2._standby_generation += 1
            raise RuntimeError("reaper failed after refresh")

        monkeypatch.setattr(pool2, "_ensure_reaper", refresh_then_fail_reaper)
        with pytest.raises(RuntimeError, match="reaper failed after refresh"):
            pool2.replace_and_acquire_lease(orphan_lease2)

        assert pool2.active_count == 1
        assert pool2._standby is None
        assert stale_standby.kill_calls == 1
        assert stale_standby.is_alive() is False
    finally:
        live_orphan2._alive_after_kill = False
        live_orphan2._alive = False
        pool2.shutdown()


def test_return_alive_enforces_single_standby_budget_across_retiring_and_warming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Returned workers must not become standby while a standby is retiring or warming."""
    real_spawn_async = WarmPool._spawn_async
    _disable_background_spawn(monkeypatch)

    # 1) Retiring standby (e.g., after refresh()): repeated refreshes + requests
    #    at max_workers=1 must never exceed 2 live subprocesses.
    standby_a = _StubWorker(serial=1, alive_after_kill=True)
    req_b = _StubWorker(serial=2)
    req_c = _StubWorker(serial=3)
    q = [standby_a, req_b, req_c]
    spawned: list[_StubWorker] = []

    def spawn_next() -> _StubWorker:
        w = q.pop(0)
        spawned.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", spawn_next)

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    try:
        pool._spawn_sync()
        assert pool._standby is standby_a
        pool.refresh()  # standby_a moves to _standby_retiring and remains alive.
        assert standby_a.is_alive() is True
        assert pool._standby is None

        lease_b = pool.acquire_lease()
        assert lease_b.worker is req_b
        assert sum(1 for w in spawned if w.is_alive()) == 2  # A + B only

        # Returning B while A is still retiring must retire B, NOT seat B as standby.
        pool.return_alive(lease_b)
        assert pool._standby is None
        assert req_b.kill_calls == 1
        assert req_b.is_alive() is False
        assert pool.active_count == 0

        # Refreshing again + acquiring C still keeps <= 2 live subprocesses (A + C).
        pool.refresh()
        lease_c = pool.acquire_lease()
        assert lease_c.worker is req_c
        assert sum(1 for w in spawned if w.is_alive()) == 2  # A + C only

        # Once retiring standby A exits, returning C preserves warm reuse.
        standby_a._alive_after_kill = False
        standby_a._alive = False
        pool.return_alive(lease_c)
        assert pool._standby is req_c
        assert req_c.kill_calls == 0
        reused = pool.acquire_lease()
        assert reused.worker is req_c
        pool.return_alive(reused)
    finally:
        standby_a._alive_after_kill = False
        standby_a._alive = False
        pool.shutdown()

    # 2) Warming standby: returning a request worker while a standby is warming
    #    retires the returned worker instead of seating a second standby.
    warm_gate = threading.Event()
    warm_started = threading.Event()

    class _WarmingStandby(_StubWorker):
        def drain_until_ready(self, timeout: float | None = None) -> bool:
            warm_started.set()
            return super().drain_until_ready(timeout=timeout)

    warming_a = _WarmingStandby(serial=10, ready_gate=warm_gate)
    req_d = _StubWorker(serial=11)
    q2 = [warming_a, req_d]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q2.pop(0))

    pool2 = WarmPool(max_workers=1, acquire_timeout=0.0)
    try:
        monkeypatch.setattr(WarmPool, "_spawn_async", real_spawn_async)
        pool2._spawn_async()
        assert warm_started.wait(timeout=2.0)

        lease_d = pool2.acquire_lease()
        assert lease_d.worker is req_d
        pool2.return_alive(lease_d)
        assert pool2._standby is None
        assert req_d.kill_calls == 1
        assert req_d.is_alive() is False

        warm_gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool2._standby is not warming_a:
            time.sleep(0.01)
        assert pool2._standby is warming_a
    finally:
        warm_gate.set()
        pool2.shutdown()


def test_shutdown_pool_retries_transient_and_retains_persistent_survivors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan ``shutdown_pool()`` retries surviving children within a bounded budget."""
    _disable_background_spawn(monkeypatch)
    monkeypatch.setattr(worker_module, "_pool", None)
    monkeypatch.setattr(worker_module, "_draining_pools", [])

    class _TransientFailWorker(_StubWorker):
        def __init__(self, serial: int, fail_times: int) -> None:
            super().__init__(serial=serial)
            self._fail_times = fail_times

        def kill(self) -> None:
            self.kill_calls += 1
            if self._fail_times > 0:
                self._fail_times -= 1
                raise OSError("transient EPERM")
            self._alive = False

    # 1) Single shutdown_pool() call retries a transient kill failure and reaps it.
    transient = _TransientFailWorker(serial=1, fail_times=1)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: transient)
    pool1 = worker_module.get_pool()
    pool1.acquire_lease()

    start = time.monotonic()
    survivors = worker_module.shutdown_pool()
    elapsed = time.monotonic() - start
    assert survivors == 0
    assert elapsed < 1.0
    assert transient.kill_calls == 2
    assert transient.is_alive() is False
    assert pool1.active_count == 0
    assert worker_module._draining_pools == []

    # 2) Persistent unkillable survivor stays tracked in _draining_pools so a
    #    follow-up shutdown_pool() call still owns and terminates it, while
    #    immediate completion path remains fast when children exit on pass 1.
    stubborn = _StubWorker(
        serial=2, kill_error=OSError("persistent EPERM"), alive_on_kill_error=True
    )
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: stubborn)
    pool2 = worker_module.get_pool()
    pool2.acquire_lease()

    try:
        survivors2 = worker_module.shutdown_pool(retry_timeout=0.08)
        assert survivors2 == 1
        assert stubborn.kill_calls >= 2
        assert stubborn.is_alive() is True
        assert pool2 in worker_module._draining_pools
        assert worker_module._pool is None

        # Once the error clears, a retry shutdown_pool() reaps the survivor.
        stubborn._kill_error = None
        assert worker_module.shutdown_pool(retry_timeout=0.08) == 0
        assert stubborn.is_alive() is False
        assert pool2.active_count == 0
        assert worker_module._draining_pools == []
    finally:
        stubborn._kill_error = None
        stubborn._alive = False
        worker_module.shutdown_pool(retry_timeout=0.0)

    # 3) Immediate completion path when child exits on pass 1.
    clean = _StubWorker(serial=3)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: clean)
    pool3 = worker_module.get_pool()
    pool3.acquire_lease()
    t0 = time.monotonic()
    assert worker_module.shutdown_pool() == 0
    assert time.monotonic() - t0 < 0.1
    assert clean.kill_calls == 1
    assert clean.is_alive() is False


def test_shutdown_pool_validates_retry_timeout_before_detaching_pools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid ``retry_timeout`` must fail before detaching ``_pool`` or ``_draining_pools``."""
    _disable_background_spawn(monkeypatch)
    monkeypatch.setattr(worker_module, "_pool", None)
    monkeypatch.setattr(worker_module, "_draining_pools", [])

    # Even with no pools registered, invalid retry_timeout must raise ValueError.
    with pytest.raises(ValueError, match="retry_timeout"):
        worker_module.shutdown_pool(retry_timeout=-1.0)

    w1 = _StubWorker(serial=1)
    w2 = _StubWorker(serial=2, alive_after_kill=True)
    workers = [w1, w2]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: workers.pop(0))

    live_pool = worker_module.get_pool()
    live_pool.acquire_lease()
    draining_pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    draining_pool.acquire_lease()
    assert draining_pool.shutdown(retry_timeout=0.0) == 1
    worker_module._draining_pools.append(draining_pool)

    try:
        for bad_timeout in (-0.1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="retry_timeout"):
                worker_module.shutdown_pool(retry_timeout=bad_timeout)  # type: ignore[arg-type]
            assert worker_module._pool is live_pool
            assert worker_module._draining_pools == [draining_pool]
            assert live_pool._closed is False
            assert w1.is_alive() is True
    finally:
        w2._alive_after_kill = False
        w2._alive = False
        assert worker_module.shutdown_pool(retry_timeout=0.0) == 0


def test_shutdown_retry_timeout_bounds_inner_kill_and_stops_at_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``shutdown(retry_timeout=...)`` passes remaining budget into ``kill()`` and stops on expiry."""
    _disable_background_spawn(monkeypatch)

    # 1) PrewarmedWorker.kill(timeout=...) splits budget across SIGTERM/SIGKILL joins.
    class _FakeProc:
        def __init__(self) -> None:
            self.terminated = 0
            self.killed = 0
            self.join_timeouts: list[float | None] = []

        def is_alive(self) -> bool:
            return True

        def terminate(self) -> None:
            self.terminated += 1

        def kill(self) -> None:
            self.killed += 1

        def join(self, timeout: float | None = None) -> None:
            self.join_timeouts.append(timeout)
            if timeout is not None and timeout > 0:
                time.sleep(timeout)

    real_w = object.__new__(worker_module.PrewarmedWorker)
    fake_proc = _FakeProc()
    real_w._proc = fake_proc  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="timeout"):
        real_w.kill(timeout=-0.1)
    assert fake_proc.terminated == 0
    assert fake_proc.killed == 0

    t0 = time.monotonic()
    real_w.kill(timeout=0.08)
    elapsed = time.monotonic() - t0
    assert fake_proc.terminated == 1
    assert fake_proc.killed == 1
    assert len(fake_proc.join_timeouts) == 2
    assert all(t is not None and t <= 0.08 for t in fake_proc.join_timeouts)
    assert sum(t for t in fake_proc.join_timeouts if t is not None) <= 0.085
    assert elapsed < 0.25

    fake_proc_zero = _FakeProc()
    real_w._proc = fake_proc_zero  # type: ignore[attr-defined]
    real_w.kill(timeout=0.0)
    assert fake_proc_zero.terminated == 1
    assert fake_proc_zero.killed == 1
    assert fake_proc_zero.join_timeouts == [0.0, 0.0]

    # 2) WarmPool.shutdown(retry_timeout=0.08) passes remaining timeout to retry kill()
    #    and breaks out of the survivor list once the retry deadline is exhausted.
    class _BudgetAwareStub(_StubWorker):
        def __init__(self, serial: int) -> None:
            super().__init__(serial=serial, alive_after_kill=True)
            self.received_timeouts: list[float | None] = []

        def kill(self, *, timeout: float | None = None) -> None:
            self.kill_calls += 1
            self.received_timeouts.append(timeout)
            if self.kill_calls == 1:
                # Initial kill pass finishes immediately while child stays alive.
                return
            # Retry pass sleeps for the provided timeout (or 0.6s if unbounded!).
            sleep_s = 0.6 if timeout is None else min(timeout, 0.05)
            time.sleep(sleep_s)

    s1 = _BudgetAwareStub(serial=1)
    s2 = _BudgetAwareStub(serial=2)
    q = [s1, s2]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q.pop(0))

    pool = WarmPool(max_workers=2, acquire_timeout=0.0)
    try:
        pool.acquire_lease()
        pool.acquire_lease()
        t0 = time.monotonic()
        survivors = pool.shutdown(retry_timeout=0.06)
        elapsed = time.monotonic() - t0
        assert survivors == 2
        assert elapsed < 0.35
        # Retry calls (after pass 1) must have received a finite bounded timeout <= 0.06.
        retry_timeouts = [t for w in (s1, s2) for t in w.received_timeouts[1:]]
        assert retry_timeouts
        assert all(t is not None and 0.0 < t <= 0.06 for t in retry_timeouts)
    finally:
        s1._alive_after_kill = False
        s1._alive = False
        s2._alive_after_kill = False
        s2._alive = False
        pool.shutdown(retry_timeout=0.0)


def test_admission_deadline_bounds_kill_and_blocks_post_deadline_acquire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expired admission deadlines never reserve a slot or run unbounded kill joins."""
    _disable_background_spawn(monkeypatch)

    # 1) replace_and_acquire_lease bounds kill() by remaining deadline and never reserves past expiry.
    class _BudgetKillWorker(_StubWorker):
        def __init__(self, serial: int) -> None:
            super().__init__(serial=serial, alive_after_kill=True)
            self.received_timeouts: list[float | None] = []

        def kill(self, *, timeout: float | None = None) -> None:
            self.kill_calls += 1
            self.received_timeouts.append(timeout)
            time.sleep(0.5 if timeout is None else timeout)
            self._alive = False

    w_old = _BudgetKillWorker(serial=1)
    w_unused = _StubWorker(serial=2)
    q1 = [w_old, w_unused]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q1.pop(0))

    pool1 = WarmPool(max_workers=1, acquire_timeout=0.06)
    try:
        lease1 = pool1.acquire_lease()
        t0 = time.monotonic()
        with pytest.raises(WorkerPoolExhaustedError):
            pool1.replace_and_acquire_lease(lease1, timeout=0.06)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25
        assert w_old.received_timeouts
        assert w_old.received_timeouts[0] is not None
        assert w_old.received_timeouts[0] <= 0.06
        assert w_unused in q1
    finally:
        w_old._alive = False
        pool1.shutdown(retry_timeout=0.0)

    # 2) acquire_lease waking after deadline expiry must reject even if a slot just freed.
    w_busy = _StubWorker(serial=10)
    w_next = _StubWorker(serial=11)
    q2 = [w_busy, w_next]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q2.pop(0))

    pool2 = WarmPool(max_workers=1, acquire_timeout=0.03)
    try:
        busy_lease = pool2.acquire_lease()
        real_wait = pool2._cond.wait

        def expire_then_free(timeout: float | None = None) -> bool:
            # Sleep slightly past the deadline, then mark the active worker released
            # right before returning to acquire_lease's while loop.
            time.sleep((timeout or 0.03) + 0.03)
            pool2._pop_active_locked(busy_lease)
            return False

        monkeypatch.setattr(pool2._cond, "wait", expire_then_free)
        with pytest.raises(WorkerPoolExhaustedError):
            pool2.acquire_lease(timeout=0.03)
        assert w_next in q2
        assert pool2.active_count == 0
        monkeypatch.setattr(pool2._cond, "wait", real_wait)
    finally:
        pool2.shutdown(retry_timeout=0.0)


def test_reaper_rollback_retiring_standby_respects_worker_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rolled-back stale standby surviving ``kill()`` holds request capacity so cap is never exceeded."""
    _disable_background_spawn(monkeypatch)

    live_orphan = _StubWorker(serial=1, alive_after_kill=True)
    stale_standby = _StubWorker(serial=2, alive_after_kill=True)
    new_standby = _StubWorker(serial=3)
    extra_worker = _StubWorker(serial=4)
    all_workers = [live_orphan, stale_standby, new_standby, extra_worker]
    q = [live_orphan, stale_standby, extra_worker]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q.pop(0))

    pool = WarmPool(max_workers=2, acquire_timeout=0.0)
    try:
        orphan_lease = pool.acquire_lease()
        pool._spawn_sync()
        assert pool._standby is stale_standby

        def refresh_with_new_standby_then_fail_reaper() -> None:
            with pool._cond:
                pool._standby_generation += 1
                pool._standby = new_standby
            raise RuntimeError("reaper failed after replacement standby seated")

        monkeypatch.setattr(
            pool, "_ensure_reaper", refresh_with_new_standby_then_fail_reaper
        )
        with pytest.raises(RuntimeError, match="reaper failed"):
            pool.replace_and_acquire_lease(orphan_lease)

        # stale_standby survived kill(), so it MUST hold request slot 2 alongside
        # live_orphan (slot 1) while new_standby occupies the single standby slot.
        # Total live subprocesses = 3 == max_workers + 1; acquiring again MUST fail.
        assert stale_standby.kill_calls == 1
        assert stale_standby.is_alive() is True
        assert pool.active_count == 2
        assert (
            sum(1 for w in all_workers if w.is_alive() and w is not extra_worker) == 3
        )

        with pytest.raises(WorkerPoolExhaustedError):
            pool.acquire_lease(timeout=0.0)
        assert extra_worker in q

        # Once stale_standby exits, slot 2 frees and reuses new_standby.
        stale_standby._alive_after_kill = False
        stale_standby._alive = False
        assert pool.active_count == 1
        lease2 = pool.acquire_lease(timeout=0.0)
        assert lease2.worker is new_standby
        assert extra_worker in q
        pool.return_alive(lease2)
    finally:
        for w in (live_orphan, stale_standby, new_standby):
            w._alive_after_kill = False
            w._alive = False
        pool.shutdown(retry_timeout=0.0)


def test_pool_recovers_stranded_retiring_slots_after_reaper_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient or persistent reaper startup failures must not permanently leak retiring slots."""
    _disable_background_spawn(monkeypatch)

    # 1) Abandoned preemption (finally: path) fails _ensure_reaper once; once
    #    reaper startup recovers, subsequent acquire_lease restarts reaper and recovers slot.
    orphan1 = _StubWorker(serial=1, alive_after_kill=True)
    replacement1 = _StubWorker(serial=2)
    q1 = [orphan1, replacement1]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q1.pop(0))

    pool1 = WarmPool(max_workers=1, acquire_timeout=0.04)
    real_ensure_reaper1 = pool1._ensure_reaper
    fail_once1 = {"fail": True}

    def flaky_reaper1() -> None:
        if fail_once1["fail"]:
            fail_once1["fail"] = False
            raise RuntimeError("transient thread limit")
        real_ensure_reaper1()

    monkeypatch.setattr(pool1, "_ensure_reaper", flaky_reaper1)
    try:
        lease1 = pool1.acquire_lease()
        with pytest.raises(WorkerPoolExhaustedError):
            pool1.replace_and_acquire_lease(lease1, timeout=0.04)
        assert pool1.active_count == 1
        assert pool1._reaper_running is False

        # Transient error cleared & next kill will succeed.
        orphan1._alive_after_kill = False
        recovered = pool1.acquire_lease(timeout=1.0)
        assert recovered.worker is replacement1
        assert orphan1.is_alive() is False
        pool1.return_alive(recovered)
    finally:
        orphan1._alive_after_kill = False
        orphan1._alive = False
        pool1.shutdown(retry_timeout=0.0)

    # 1b) Zero-timeout exhausted acquire_lease(timeout=0.0) also restarts the
    #     reaper outside _cond before raising WorkerPoolExhaustedError.
    orphan1b = _StubWorker(serial=5, alive_after_kill=True)
    replacement1b = _StubWorker(serial=6)
    q1b = [orphan1b, replacement1b]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q1b.pop(0))

    pool1b = WarmPool(max_workers=1, acquire_timeout=0.0)
    real_ensure_reaper1b = pool1b._ensure_reaper
    fail_once1b = {"fail": True}

    def flaky_reaper1b() -> None:
        if fail_once1b["fail"]:
            fail_once1b["fail"] = False
            raise RuntimeError("transient thread limit")
        real_ensure_reaper1b()

    monkeypatch.setattr(pool1b, "_ensure_reaper", flaky_reaper1b)
    try:
        lease1b = pool1b.acquire_lease()
        with pytest.raises(WorkerPoolExhaustedError):
            pool1b.replace_and_acquire_lease(lease1b, timeout=0.0)
        assert pool1b.active_count == 1
        assert pool1b._reaper_running is False

        # Immediate timeout=0.0 acquire raises WorkerPoolExhaustedError AND
        # restarts the background reaper outside _cond so orphan1b gets reaped.
        orphan1b._alive_after_kill = False
        with pytest.raises(WorkerPoolExhaustedError):
            pool1b.acquire_lease(timeout=0.0)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool1b.active_count != 0:
            time.sleep(0.02)
        assert orphan1b.is_alive() is False
        assert pool1b.active_count == 0
        recovered1b = pool1b.acquire_lease(timeout=0.0)
        assert recovered1b.worker is replacement1b
        pool1b.return_alive(recovered1b)
    finally:
        orphan1b._alive_after_kill = False
        orphan1b._alive = False
        pool1b.shutdown(retry_timeout=0.0)

    # 2) need_reaper_after_slot path fails _ensure_reaper once; next pool call
    #    restarts reaper and reaps the stranded retiring orphan.
    orphan2 = _StubWorker(serial=10, alive_after_kill=True)
    w_slot2 = _StubWorker(serial=11)
    q2 = [orphan2, w_slot2]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q2.pop(0))

    pool2 = WarmPool(max_workers=2, acquire_timeout=0.0)
    real_ensure_reaper2 = pool2._ensure_reaper
    fail_once2 = {"fail": True}

    def flaky_reaper2() -> None:
        if fail_once2["fail"]:
            fail_once2["fail"] = False
            raise RuntimeError("transient reaper failure")
        real_ensure_reaper2()

    monkeypatch.setattr(pool2, "_ensure_reaper", flaky_reaper2)
    try:
        lease2 = pool2.acquire_lease()
        with pytest.raises(RuntimeError, match="transient reaper failure"):
            pool2.replace_and_acquire_lease(lease2)
        assert pool2.active_count == 1
        assert pool2._reaper_running is False

        orphan2._alive_after_kill = False
        lease2_b = pool2.acquire_lease(timeout=0.0)
        pool2.return_alive(lease2_b)

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool2.active_count != 0:
            time.sleep(0.02)
        assert orphan2.is_alive() is False
        assert pool2.active_count == 0
    finally:
        orphan2._alive_after_kill = False
        orphan2._alive = False
        pool2.shutdown(retry_timeout=0.0)

    # 3) Even when _ensure_reaper keeps failing permanently, a waiting acquire_lease
    #    retries killing stranded retiring workers inline and recovers capacity.
    orphan3 = _StubWorker(serial=20, alive_after_kill=True)
    replacement3 = _StubWorker(serial=21)
    q3 = [orphan3, replacement3]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q3.pop(0))

    pool3 = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(
        pool3,
        "_ensure_reaper",
        lambda: (_ for _ in ()).throw(RuntimeError("permanent thread limit")),
    )
    try:
        lease3 = pool3.acquire_lease()
        with pytest.raises(RuntimeError, match="permanent thread limit"):
            pool3.replace(lease3)
        assert pool3.active_count == 1
        assert pool3._reaper_running is False

        orphan3._alive_after_kill = False
        recovered3 = pool3.acquire_lease(timeout=0.5)
        assert recovered3.worker is replacement3
        assert orphan3.is_alive() is False
        pool3.return_alive(recovered3)
    finally:
        orphan3._alive_after_kill = False
        orphan3._alive = False
        pool3.shutdown(retry_timeout=0.0)

    # 4) _reap_loop must not crash and wedge _reaper_running=True if _spawn_async raises.
    w_exiting = _StubWorker(serial=30, alive_after_kill=True)
    w_stubborn = _StubWorker(serial=31, alive_after_kill=True)
    q4 = [w_exiting, w_stubborn]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q4.pop(0))

    pool4 = WarmPool(max_workers=2, acquire_timeout=0.0)
    monkeypatch.setattr(
        pool4,
        "_spawn_async",
        lambda: (_ for _ in ()).throw(RuntimeError("cannot spawn standby")),
    )
    try:
        l_a = pool4.acquire_lease()
        l_b = pool4.acquire_lease()
        pool4.replace(l_a)
        pool4.replace(l_b)
        assert pool4.active_count == 2

        # w_exiting exits first -> triggers spawn_needed=True -> _spawn_async raises!
        # Reaper must survive and still reap w_stubborn once it becomes killable.
        w_exiting._alive_after_kill = False
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool4.active_count != 1:
            time.sleep(0.02)
        assert pool4.active_count == 1

        w_stubborn._alive_after_kill = False
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool4.active_count != 0:
            time.sleep(0.02)
        assert pool4.active_count == 0
        assert w_stubborn.is_alive() is False

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool4._reaper_running:
            time.sleep(0.02)
        assert pool4._reaper_running is False
    finally:
        w_exiting._alive_after_kill = False
        w_exiting._alive = False
        w_stubborn._alive_after_kill = False
        w_stubborn._alive = False
        pool4.shutdown(retry_timeout=0.0)


def test_acquire_lease_checks_positive_deadline_on_first_pass_under_cond(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A positive timeout that expires before entering ``_cond`` must not reserve a free slot."""
    _disable_background_spawn(monkeypatch)
    w_zero = _StubWorker(serial=1)
    q = [w_zero]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q.pop(0))

    fake_now = [100.0]
    monkeypatch.setattr(
        worker_module,
        "time",
        types.SimpleNamespace(monotonic=lambda: fake_now[0]),
    )

    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    real_cond = pool._cond
    cond_held = threading.Event()
    release_cond = threading.Event()
    acquire_entering_cond = threading.Event()

    class _SignallingCondition:
        def __init__(self, inner: threading.Condition) -> None:
            self._inner = inner

        def __enter__(self) -> bool:
            acquire_entering_cond.set()
            return self._inner.__enter__()

        def __exit__(self, *args: Any) -> None:
            return self._inner.__exit__(*args)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    def hold_cond() -> None:
        with real_cond:
            cond_held.set()
            release_cond.wait(timeout=2.0)

    holder = threading.Thread(target=hold_cond, daemon=True)
    holder.start()
    assert cond_held.wait(timeout=2.0)

    # Intercept acquire_lease entering _cond (after setting deadline = now + 0.03),
    # then advance the fake clock past that deadline before releasing real_cond.
    pool._cond = _SignallingCondition(real_cond)  # type: ignore[assignment]

    def advance_clock_and_release() -> None:
        if acquire_entering_cond.wait(timeout=2.0):
            fake_now[0] = 100.05
        release_cond.set()

    releaser = threading.Thread(target=advance_clock_and_release, daemon=True)
    releaser.start()
    try:
        # Pool has an available slot (active_count == 0 < 1), but the clock
        # expires past the 0.03s positive admission deadline before _cond is
        # acquired.
        with pytest.raises(WorkerPoolExhaustedError):
            pool.acquire_lease(timeout=0.03)
        assert acquire_entering_cond.is_set()
        assert fake_now[0] == 100.05
        assert w_zero in q
        assert pool.active_count == 0

        # Zero-timeout path preserves a single immediate capacity check.
        pool._cond = real_cond
        lease = pool.acquire_lease(timeout=0.0)
        assert lease.worker is w_zero
        assert pool.active_count == 1
        pool.return_alive(lease)
    finally:
        release_cond.set()
        pool._cond = real_cond
        holder.join(timeout=2.0)
        releaser.join(timeout=2.0)
        pool.shutdown(retry_timeout=0.0)


def test_shutdown_accounts_for_unfinished_cold_and_standby_startups_and_retains_draining_pool(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Shutdown must count unfinished cold/standby spawns separately and keep pool draining."""
    monkeypatch.setattr(worker_module, "_pool", None)
    monkeypatch.setattr(worker_module, "_draining_pools", [])
    monkeypatch.setattr(worker_module, "_SHUTDOWN_STARTUP_WAIT_S", 0.03)

    # 1) Cold-start constructor outlasts shutdown wait, then returns a child
    #    whose initial kill fails: pool must stay in _draining_pools for retry.
    cold_entered = threading.Event()
    cold_gate = threading.Event()
    cold_worker = _StubWorker(
        serial=1,
        kill_error=OSError("persistent EPERM"),
        alive_on_kill_error=True,
    )

    def slow_cold_factory() -> _StubWorker:
        cold_entered.set()
        cold_gate.wait(timeout=5.0)
        return cold_worker

    _disable_background_spawn(monkeypatch)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", slow_cold_factory)
    pool1 = worker_module.get_pool()

    cold_errors: list[BaseException] = []

    def run_cold() -> None:
        try:
            pool1.acquire_lease(timeout=0.0)
        except BaseException as exc:  # noqa: BLE001
            cold_errors.append(exc)

    cold_thread = threading.Thread(target=run_cold, daemon=True)
    cold_thread.start()
    assert cold_entered.wait(timeout=2.0)

    try:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
            remaining1 = worker_module.shutdown_pool(retry_timeout=0.0)

        assert remaining1 == 1
        assert pool1 in worker_module._draining_pools
        assert any(
            "unfinished startup(s)" in rec.message
            and "surviving child(ren)" not in rec.message
            for rec in caplog.records
        )

        # Now constructor returns; its closed-branch kill fails, leaving the
        # child in _retiring_workers without a reaper on the closed pool.
        cold_gate.set()
        cold_thread.join(timeout=2.0)
        assert not cold_thread.is_alive()
        assert len(cold_errors) == 1
        assert isinstance(cold_errors[0], WorkerPoolExhaustedError)
        assert cold_worker.is_alive() is True

        # Follow-up shutdown_pool() sees 1 confirmed surviving child (not unfinished startup).
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
            remaining2 = worker_module.shutdown_pool(retry_timeout=0.0)
        assert remaining2 == 1
        assert pool1 in worker_module._draining_pools
        assert any(
            "surviving child(ren)" in rec.message
            and "unfinished startup(s)" not in rec.message
            for rec in caplog.records
        )

        # Once termination succeeds, retry teardown kills, reaps, and drops the pool.
        cold_worker._kill_error = None
        assert worker_module.shutdown_pool(retry_timeout=0.0) == 0
        assert cold_worker.is_alive() is False
        assert worker_module._draining_pools == []
    finally:
        cold_worker._kill_error = None
        cold_worker._alive = False
        cold_gate.set()
        cold_thread.join(timeout=2.0)
        worker_module.shutdown_pool(retry_timeout=0.0)

    # 2) Standby-spawn constructor outlasts shutdown wait (plus a confirmed survivor
    #    on the same pool): both are counted and reported separately, without double-count.
    monkeypatch.undo()
    monkeypatch.setattr(worker_module, "_pool", None)
    monkeypatch.setattr(worker_module, "_draining_pools", [])
    monkeypatch.setattr(worker_module, "_SHUTDOWN_STARTUP_WAIT_S", 0.03)

    standby_entered = threading.Event()
    standby_gate = threading.Event()
    standby_worker = _StubWorker(
        serial=10,
        kill_error=OSError("standby EPERM"),
        alive_on_kill_error=True,
    )
    active_survivor = _StubWorker(
        serial=11,
        kill_error=OSError("active EPERM"),
        alive_on_kill_error=True,
    )
    factory_lock = threading.Lock()
    spawn_calls = 0

    def mixed_factory() -> _StubWorker:
        nonlocal spawn_calls
        with factory_lock:
            spawn_calls += 1
            call_no = spawn_calls
        if call_no == 1:
            standby_entered.set()
            standby_gate.wait(timeout=5.0)
            return standby_worker
        return active_survivor

    monkeypatch.setattr(worker_module, "PrewarmedWorker", mixed_factory)
    pool2 = worker_module.get_pool()
    assert standby_entered.wait(timeout=2.0)
    pool2.acquire_lease(timeout=0.0)

    try:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
            remaining_mixed = worker_module.shutdown_pool(retry_timeout=0.0)

        assert remaining_mixed == 2
        assert pool2 in worker_module._draining_pools
        assert any(
            "1 surviving child(ren)" in rec.message
            and "1 unfinished startup(s)" in rec.message
            for rec in caplog.records
        )

        # Unblock standby constructor: it registers into _standby_retiring and fails kill.
        standby_gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and standby_worker.kill_calls == 0:
            time.sleep(0.01)
        assert standby_worker.kill_calls >= 1

        # Next shutdown_pool() reports 2 confirmed survivors and 0 unfinished startups.
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=worker_module.__name__):
            remaining_confirmed = worker_module.shutdown_pool(retry_timeout=0.0)
        assert remaining_confirmed == 2
        assert pool2 in worker_module._draining_pools
        assert any(
            "2 surviving child(ren)" in rec.message
            and "unfinished startup(s)" not in rec.message
            for rec in caplog.records
        )

        # Once errors clear, retry teardown cleans up both children and drops pool2.
        standby_worker._kill_error = None
        active_survivor._kill_error = None
        assert worker_module.shutdown_pool(retry_timeout=0.0) == 0
        assert standby_worker.is_alive() is False
        assert active_survivor.is_alive() is False
        assert worker_module._draining_pools == []
    finally:
        standby_worker._kill_error = None
        standby_worker._alive = False
        active_survivor._kill_error = None
        active_survivor._alive = False
        standby_gate.set()
        worker_module.shutdown_pool(retry_timeout=0.0)
