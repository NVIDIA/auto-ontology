# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for bounded concurrency, lifecycle release, and configuration of ``WarmPool``."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import threading
import time
from typing import Any

import pytest

from auto_ontology.server.chat import worker as worker_module
from auto_ontology.server.chat.worker import (
    CHAT_WORKER_ACQUIRE_TIMEOUT_ENV,
    DEFAULT_ACQUIRE_TIMEOUT_S,
    DEFAULT_MAX_CHAT_WORKERS,
    MAX_CHAT_WORKERS_ENV,
    WarmPool,
    WorkerPoolExhaustedError,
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
        refresh_threads = [
            threading.Thread(target=pool.refresh, daemon=True) for _ in range(4)
        ]
        for t in refresh_threads:
            t.start()
        time.sleep(0.08)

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
