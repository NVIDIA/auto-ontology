# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP and lifecycle tests for bounded ``WarmPool`` handling in ``chat/router.py``."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Generator
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from auto_ontology.server.chat import conversation_dal, router
from auto_ontology.server.chat import worker as worker_module
from auto_ontology.server.chat.conversation_dal import ConversationAccessError
from auto_ontology.server.chat.tests.test_conversation_dal import _install_fake_db
from auto_ontology.server.chat.worker import WarmPool

_USER_HEADER = "x-auto-ontology-user-id"


class _StreamWorker:
    """Controllable worker double for exercising ``/api/chat/completions`` end-to-end."""

    def __init__(
        self,
        serial: int,
        *,
        gate: threading.Event | None = None,
        gate_timeout: float = 10.0,
        events: list[dict[str, Any]] | None = None,
        submit_error: BaseException | None = None,
        events_error: BaseException | None = None,
        kill_gate: threading.Event | None = None,
    ) -> None:
        self.serial = serial
        self._alive = True
        self._startup_error: str | None = None
        self._gate = gate
        self._gate_timeout = gate_timeout
        self._events = list(
            events
            if events is not None
            else [{"type": "result", "answer": {"response": f"ok-{serial}"}}]
        )
        self._submit_error = submit_error
        self._events_error = events_error
        self._kill_gate = kill_gate
        self.started = threading.Event()
        self.kill_started = threading.Event()
        self.kill_finished = threading.Event()
        self.kill_thread_id: int | None = None
        self.submitted = False
        self.kill_calls = 0

    @property
    def startup_error(self) -> str | None:
        return self._startup_error

    def is_alive(self) -> bool:
        return self._alive

    def drain_until_ready(self, timeout: float | None = None) -> bool:
        return True

    def submit(self, *args: Any, **kwargs: Any) -> None:
        if self._submit_error is not None:
            raise self._submit_error
        self.submitted = True

    def events(self) -> Generator[dict[str, Any] | None, None, None]:
        self.started.set()
        if self._gate is not None:
            deadline = time.monotonic() + self._gate_timeout
            while not self._gate.wait(timeout=0.02):
                if not self._alive:
                    return
                if time.monotonic() >= deadline:
                    raise TimeoutError("test stream gate timed out")
                yield None
        if not self._alive:
            return
        if self._events_error is not None:
            raise self._events_error
        for event in self._events:
            if not self._alive:
                return
            yield event

    def kill(self) -> None:
        self.kill_calls += 1
        self.kill_thread_id = threading.get_ident()
        self.kill_started.set()
        if self._kill_gate is not None:
            self._kill_gate.wait(timeout=5.0)
        self._alive = False
        if self._gate is not None:
            self._gate.set()
        self.kill_finished.set()


@dataclass
class _PreparedStub:
    analytics_id: str
    history: list[Any]


@pytest.fixture
def chat_client(monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient, None, None]:
    """FastAPI test client with chat router dependencies stubbed out."""
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(router, "_resolve_chat_target_db", lambda db: db)
    monkeypatch.setattr(router, "_subject_token", lambda _req: None)
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(router, "persist_assistant_result", lambda **_kw: None)
    monkeypatch.setattr(router, "persist_analytics_result", lambda **_kw: None)
    monkeypatch.setattr(router, "create_stateless_analytics", lambda **_kw: None)
    monkeypatch.setattr(
        router,
        "prepare_conversation",
        lambda **_kw: _PreparedStub(analytics_id="analytics-1", history=[]),
    )
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    router._active_slots.clear()

    app = FastAPI()
    app.include_router(router.router, prefix="/api")
    try:
        yield TestClient(app)
    finally:
        router._active_slots.clear()


def _wait_for_active(pool: WarmPool, expected: int, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pool.active_count == expected:
            return
        time.sleep(0.01)
    assert pool.active_count == expected


def test_stateless_completions_returns_503_with_retry_after_when_pool_saturated(
    chat_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = threading.Event()
    created: list[_StreamWorker] = []

    def make_worker() -> _StreamWorker:
        w = _StreamWorker(serial=len(created) + 1, gate=gate)
        created.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker)
    pool = WarmPool(max_workers=2, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    def post_stateless() -> tuple[int, str, str | None]:
        resp = chat_client.post("/api/chat/completions", json={"question": "hello"})
        return resp.status_code, resp.text, resp.headers.get("retry-after")

    with ThreadPoolExecutor(max_workers=2) as executor:
        try:
            f1 = executor.submit(post_stateless)
            f2 = executor.submit(post_stateless)

            # Wait until both bounded workers are actively running.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if len(created) == 2 and all(w.started.is_set() for w in created):
                    break
                time.sleep(0.01)
            assert len(created) == 2
            assert pool.active_count == 2

            # A 3rd concurrent stateless request must get 503 + Retry-After
            # immediately without spawning a 3rd worker.
            overflow = chat_client.post(
                "/api/chat/completions", json={"question": "burst"}
            )
            assert overflow.status_code == 503
            assert overflow.headers.get("retry-after") == "5"
            assert "busy" in overflow.json()["detail"].lower()
            assert len(created) == 2

            # Finish the 2 in-flight streams and verify both complete cleanly.
            gate.set()
            s1, body1, _ = f1.result(timeout=5.0)
            s2, body2, _ = f2.result(timeout=5.0)
            assert s1 == 200 and "[DONE]" in body1
            assert s2 == 200 and "[DONE]" in body2
        finally:
            gate.set()

    _wait_for_active(pool, 0)

    # Pool recovered: a subsequent request succeeds using the warm standby.
    follow_up = chat_client.post("/api/chat/completions", json={"question": "again"})
    assert follow_up.status_code == 200
    assert "[DONE]" in follow_up.text
    _wait_for_active(pool, 0)


def test_same_conversation_conflict_returns_409_even_when_pool_is_full(
    chat_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicate same-conversation requests must get 409 without touching the pool."""
    gate = threading.Event()
    created: list[_StreamWorker] = []

    def make_worker() -> _StreamWorker:
        w = _StreamWorker(serial=len(created) + 1, gate=gate)
        created.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    conv_id = str(uuid.uuid4())
    other_conv_id = str(uuid.uuid4())
    headers = {_USER_HEADER: "user-1"}

    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            running = executor.submit(
                chat_client.post,
                "/api/chat/completions",
                json={"question": "q1", "conversation_id": conv_id},
                headers=headers,
            )
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not (
                created and created[0].started.is_set()
            ):
                time.sleep(0.01)
            assert len(created) == 1

            # Same conversation gets 409 (not 503) and spawns nothing.
            dup = chat_client.post(
                "/api/chat/completions",
                json={"question": "q2", "conversation_id": conv_id},
                headers=headers,
            )
            assert dup.status_code == 409
            assert len(created) == 1

            # A *different* conversation hits the pool cap and gets 503 + Retry-After.
            other = chat_client.post(
                "/api/chat/completions",
                json={"question": "q3", "conversation_id": other_conv_id},
                headers=headers,
            )
            assert other.status_code == 503
            assert other.headers.get("retry-after") == "5"
            assert len(created) == 1

            gate.set()
            assert running.result(timeout=5.0).status_code == 200
        finally:
            gate.set()

    _wait_for_active(pool, 0)


def test_preempting_orphaned_conversation_succeeds_at_single_worker_cap(
    chat_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An orphaned slot releases its worker before acquiring for the new request."""
    created: list[_StreamWorker] = []

    def make_worker() -> _StreamWorker:
        w = _StreamWorker(serial=len(created) + 1)
        created.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    conv_id = uuid.uuid4()
    orphan_worker = pool.acquire()
    orphan_slot = router._Slot(
        key=f"user-1:{conv_id}",
        worker=orphan_worker,
        user_id="user-1",
        conversation_id=conv_id,
        analytics_id="a1",
        question="old",
        client_alive=threading.Event(),  # cleared -> orphaned
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    router._active_slots[orphan_slot.key] = orphan_slot
    assert pool.active_count == 1

    resp = chat_client.post(
        "/api/chat/completions",
        json={"question": "new", "conversation_id": str(conv_id)},
        headers={_USER_HEADER: "user-1"},
    )

    assert resp.status_code == 200
    assert "[DONE]" in resp.text
    assert orphan_slot.cancelled.is_set()
    assert orphan_worker.kill_calls == 1  # type: ignore[attr-defined]
    _wait_for_active(pool, 0)


def test_prepare_conversation_errors_release_worker_slot(
    chat_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        worker_module,
        "PrewarmedWorker",
        lambda: _StreamWorker(serial=1),
    )
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    def raise_access(**_kw: Any) -> Any:
        raise ConversationAccessError("nope")

    monkeypatch.setattr(router, "prepare_conversation", raise_access)
    resp_404 = chat_client.post(
        "/api/chat/completions",
        json={"question": "q", "conversation_id": str(uuid.uuid4())},
        headers={_USER_HEADER: "user-1"},
    )
    assert resp_404.status_code == 404
    assert pool.active_count == 0
    assert router._active_slots == {}

    def raise_db(**_kw: Any) -> Any:
        raise RuntimeError("db down")

    monkeypatch.setattr(router, "prepare_conversation", raise_db)
    resp_503 = chat_client.post(
        "/api/chat/completions",
        json={"question": "q", "conversation_id": str(uuid.uuid4())},
        headers={_USER_HEADER: "user-1"},
    )
    assert resp_503.status_code == 503
    assert pool.active_count == 0
    assert router._active_slots == {}


def test_submit_failure_retires_worker_and_releases_slot(
    chat_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failing_worker = _StreamWorker(serial=1, submit_error=OSError("broken pipe"))
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: failing_worker)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    with pytest.raises(OSError, match="broken pipe"):
        chat_client.post("/api/chat/completions", json={"question": "q"})

    assert failing_worker.kill_calls == 1
    assert pool.active_count == 0
    assert router._active_slots == {}


def test_chat_cancel_frees_pool_slot_for_next_request(
    chat_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = threading.Event()
    created: list[_StreamWorker] = []

    def make_worker() -> _StreamWorker:
        # First worker blocks on gate; second finishes immediately.
        w = _StreamWorker(serial=len(created) + 1, gate=gate if not created else None)
        created.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    conv_id = str(uuid.uuid4())
    headers = {_USER_HEADER: "user-1"}

    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            running = executor.submit(
                chat_client.post,
                "/api/chat/completions",
                json={"question": "long", "conversation_id": conv_id},
                headers=headers,
            )
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not (
                created and created[0].started.is_set()
            ):
                time.sleep(0.01)
            assert pool.active_count == 1

            cancel_resp = chat_client.post(
                f"/api/chat/cancel?conversation_id={conv_id}",
                headers=headers,
            )
            assert cancel_resp.status_code == 200
            assert cancel_resp.json() == {"cancelled": True}
            assert running.result(timeout=5.0).status_code == 200
        finally:
            gate.set()

    _wait_for_active(pool, 0)
    assert created[0].kill_calls == 1

    # Slot is free for a new request immediately.
    next_resp = chat_client.post("/api/chat/completions", json={"question": "after"})
    assert next_resp.status_code == 200
    assert "[DONE]" in next_resp.text
    _wait_for_active(pool, 0)


def test_pump_retires_worker_on_non_runtime_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """IPC/OS crashes in ``events()`` must retire the worker and release its slot."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(router, "persist_assistant_result", lambda **_kw: None)
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)

    crashing = _StreamWorker(serial=1, events_error=OSError("pipe closed"))
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: crashing)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    w = pool.acquire()
    slot = router._Slot(
        key="user:crash",
        worker=w,
        user_id="user",
        conversation_id=uuid.uuid4(),
        analytics_id="a1",
        question="q",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    router._pump(slot)

    assert slot.finished.is_set()
    assert slot.worker_failed is True
    assert crashing.kill_calls == 1
    assert pool.active_count == 0
    assert any(ev.get("type") == "error" for ev in slot.buffer)


@pytest.mark.asyncio
async def test_acquire_worker_reclaims_slot_when_cancelled_mid_acquire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling ``_acquire_worker`` while blocked in threadpool must never leak."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    gate = threading.Event()
    started = threading.Event()

    class _SlowStartWorker(_StreamWorker):
        def drain_until_ready(self, timeout: float | None = None) -> bool:
            started.set()
            gate.wait(timeout=2.0)
            return True

    monkeypatch.setattr(
        worker_module, "PrewarmedWorker", lambda: _SlowStartWorker(serial=1)
    )
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)

    task = asyncio.create_task(router._acquire_worker(pool))
    await asyncio.to_thread(started.wait, 2.0)
    assert pool.active_count == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Let the background cold-start complete; the reclaim callback must hand
    # the worker straight back to the pool.
    gate.set()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and pool.active_count != 0:
        await asyncio.sleep(0.01)

    assert pool.active_count == 0


@pytest.mark.asyncio
async def test_cancelled_error_during_prepare_conversation_releases_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``CancelledError`` while awaiting DB prep must clean up slot and pool."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(router, "_resolve_chat_target_db", lambda db: db)
    monkeypatch.setattr(router, "_subject_token", lambda _req: None)
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    worker = _StreamWorker(serial=1)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: worker)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    prep_started = threading.Event()
    prep_release = threading.Event()

    def slow_prepare(**_kw: Any) -> _PreparedStub:
        prep_started.set()
        prep_release.wait(timeout=2.0)
        return _PreparedStub(analytics_id="a1", history=[])

    monkeypatch.setattr(router, "prepare_conversation", slow_prepare)

    class _DummyRequest:
        headers: dict[str, str] = {}

    req = router.ChatRequest(question="q", conversation_id=uuid.uuid4())
    task = asyncio.create_task(router.chat_completions(req, _DummyRequest()))  # type: ignore[arg-type]
    await asyncio.to_thread(prep_started.wait, 2.0)
    assert pool.active_count == 1
    assert len(router._active_slots) == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    prep_release.set()

    assert pool.active_count == 0
    assert router._active_slots == {}


def test_cancel_during_prepare_conversation_skips_submit(
    chat_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``/chat/cancel`` arriving during DB prep must not submit to a killed worker."""
    submitted = False

    class _TrackingWorker(_StreamWorker):
        def submit(self, *args: Any, **kwargs: Any) -> None:
            nonlocal submitted
            submitted = True

    worker = _TrackingWorker(serial=1)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: worker)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    prep_entered = threading.Event()
    prep_continue = threading.Event()

    def slow_prepare(**_kw: Any) -> _PreparedStub:
        prep_entered.set()
        prep_continue.wait(timeout=2.0)
        return _PreparedStub(analytics_id="a1", history=[])

    monkeypatch.setattr(router, "prepare_conversation", slow_prepare)

    conv_id = str(uuid.uuid4())
    headers = {_USER_HEADER: "user-1"}

    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            running = executor.submit(
                chat_client.post,
                "/api/chat/completions",
                json={"question": "q", "conversation_id": conv_id},
                headers=headers,
            )
            assert prep_entered.wait(timeout=2.0)

            cancel_resp = chat_client.post(
                f"/api/chat/cancel?conversation_id={conv_id}",
                headers=headers,
            )
            assert cancel_resp.status_code == 200
            assert cancel_resp.json() == {"cancelled": True}

            prep_continue.set()
            resp = running.result(timeout=5.0)
            assert resp.status_code == 200
            assert resp.text == "data: [DONE]\n\n"
        finally:
            prep_continue.set()

    assert submitted is False
    assert worker.kill_calls == 1
    assert pool.active_count == 0
    assert router._active_slots == {}


def test_router_waits_within_acquire_timeout_and_succeeds(
    chat_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When ``acquire_timeout > 0``, a waiting request succeeds as soon as a slot frees."""
    gate = threading.Event()
    created: list[_StreamWorker] = []

    def make_worker() -> _StreamWorker:
        w = _StreamWorker(serial=len(created) + 1, gate=gate)
        created.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker)
    pool = WarmPool(max_workers=1, acquire_timeout=1.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    second_waiting = threading.Event()
    real_wait = pool._cond.wait

    def signal_capacity_wait(*args: Any, **kwargs: Any) -> bool:
        second_waiting.set()
        return real_wait(*args, **kwargs)

    monkeypatch.setattr(pool._cond, "wait", signal_capacity_wait)

    with ThreadPoolExecutor(max_workers=2) as executor:
        try:
            f1 = executor.submit(
                chat_client.post, "/api/chat/completions", json={"question": "first"}
            )
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and not (
                created and created[0].started.is_set()
            ):
                time.sleep(0.01)
            assert created and created[0].started.is_set()

            f2 = executor.submit(
                chat_client.post, "/api/chat/completions", json={"question": "second"}
            )
            assert second_waiting.wait(timeout=2.0)
            gate.set()

            r1 = f1.result(timeout=5.0)
            r2 = f2.result(timeout=5.0)
        finally:
            gate.set()

    assert r1.status_code == 200 and "[DONE]" in r1.text
    assert r2.status_code == 200 and "[DONE]" in r2.text
    assert len(created) == 1
    _wait_for_active(pool, 0)


def test_pump_thread_start_failure_after_submit_retires_worker(
    chat_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CWE-488: a submitted worker whose pump thread fails to start must be retired."""
    submitted_worker = _StreamWorker(serial=1)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: submitted_worker)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    class _FailingPumpThread(threading.Thread):
        def start(self) -> None:
            if getattr(self, "_target", None) is router._pump:
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(router.threading, "Thread", _FailingPumpThread)

    with pytest.raises(RuntimeError, match="can't start new thread"):
        chat_client.post("/api/chat/completions", json={"question": "secret query"})

    assert submitted_worker.submitted is True
    assert submitted_worker.kill_calls == 1
    assert submitted_worker.is_alive() is False
    assert pool._standby is None
    assert pool.active_count == 0
    assert router._active_slots == {}


def test_setup_failure_before_submit_still_returns_worker_alive(
    chat_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failures before ``submit()`` may still return the clean worker as standby."""
    clean_worker = _StreamWorker(serial=1)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: clean_worker)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    def raise_access(**_kw: Any) -> Any:
        raise ConversationAccessError("forbidden")

    monkeypatch.setattr(router, "prepare_conversation", raise_access)
    resp = chat_client.post(
        "/api/chat/completions",
        json={"question": "q", "conversation_id": str(uuid.uuid4())},
        headers={_USER_HEADER: "user-1"},
    )
    assert resp.status_code == 404
    assert clean_worker.submitted is False
    assert clean_worker.kill_calls == 0
    assert pool._standby is clean_worker
    assert pool.active_count == 0


@pytest.mark.asyncio
async def test_failed_setup_cleanup_runs_off_event_loop_and_survives_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed-setup ``_release()`` must not block the loop or be dropped on cancel."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(router, "_resolve_chat_target_db", lambda db: db)
    monkeypatch.setattr(router, "_subject_token", lambda _req: None)
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: None
    )
    router._active_slots.clear()

    kill_gate = threading.Event()
    failing = _StreamWorker(
        serial=1,
        submit_error=OSError("broken pipe"),
        kill_gate=kill_gate,
    )
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: failing)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    class _DummyRequest:
        headers: dict[str, str] = {}

    req = router.ChatRequest(question="q")
    task = asyncio.create_task(router.chat_completions(req, _DummyRequest()))  # type: ignore[arg-type]

    try:
        # Wait for cleanup kill() to start on the cleanup executor while
        # proving the event loop remains responsive.
        ticks = 0
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not failing.kill_started.is_set():
            await asyncio.sleep(0.01)
            ticks += 1
        assert failing.kill_started.is_set()

        # Run additional event-loop turns while kill() is still blocked.
        for _ in range(5):
            await asyncio.sleep(0.01)
            ticks += 1
        assert ticks >= 5

        # Even if the task is cancelled mid-cleanup, cleanup finishes off-loop.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        kill_gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool.active_count != 0:
            await asyncio.sleep(0.01)

        assert failing.kill_calls == 1
        assert pool.active_count == 0
        assert router._active_slots == {}
    finally:
        kill_gate.set()
        router._active_slots.clear()


@pytest.mark.asyncio
async def test_chat_cancel_runs_even_when_default_executor_and_pool_are_saturated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop (``chat_cancel``) stays independent of saturated acquire/default threads."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    loop = asyncio.get_running_loop()
    tiny_default = ThreadPoolExecutor(max_workers=1)
    tiny_acquire = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(tiny_default)
    monkeypatch.setattr(router, "_acquire_executor", tiny_acquire)

    default_blocker = threading.Event()
    default_entered = threading.Event()

    def occupy_default_executor() -> None:
        default_entered.set()
        default_blocker.wait(timeout=5.0)

    blocker_fut = loop.run_in_executor(None, occupy_default_executor)
    waiting_acquire: asyncio.Task[worker_module.WorkerLease] | None = None

    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not default_entered.is_set():
            await asyncio.sleep(0.01)
        assert default_entered.is_set()

        gate = threading.Event()
        created: list[_StreamWorker] = []

        def make_worker() -> _StreamWorker:
            w = _StreamWorker(
                serial=len(created) + 1,
                gate=gate if not created else None,
            )
            created.append(w)
            return w

        monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker)
        pool = WarmPool(max_workers=1, acquire_timeout=5.0)
        monkeypatch.setattr(router, "get_pool", lambda: pool)

        conv_id = uuid.uuid4()
        active_lease = pool.acquire_lease()
        slot = router._Slot(
            key=f"user-1:{conv_id}",
            worker=active_lease.worker,
            lease=active_lease,
            user_id="user-1",
            conversation_id=conv_id,
            analytics_id="a1",
            question="running",
            client_alive=threading.Event(),
            cancelled=threading.Event(),
            released=threading.Event(),
        )
        slot.client_alive.set()
        router._active_slots[slot.key] = slot

        # Saturate the 1-thread acquire executor with a waiter blocked on timeout=5.0.
        waiting_acquire = asyncio.create_task(router._acquire_worker(pool))
        await asyncio.sleep(0.05)

        class _DummyRequest:
            headers: dict[str, str] = {_USER_HEADER: "user-1"}

        # Stop must complete immediately without waiting for the 5s acquire
        # timeout, the saturated acquire executor, or the saturated default executor.
        start = time.monotonic()
        res = await router.chat_cancel(conv_id, _DummyRequest())  # type: ignore[arg-type]
        elapsed = time.monotonic() - start

        assert res == {"cancelled": True}
        assert elapsed < 1.0
        assert created[0].kill_calls == 1

        # And the waiting acquire unblocks immediately on the freed slot.
        next_lease = await asyncio.wait_for(waiting_acquire, timeout=2.0)
        assert next_lease.worker is created[1]
        pool.return_alive(next_lease)
        assert pool.active_count == 0
    finally:
        default_blocker.set()
        if waiting_acquire is not None and not waiting_acquire.done():
            waiting_acquire.cancel()
        await blocker_fut
        tiny_acquire.shutdown(wait=True)
        tiny_default.shutdown(wait=True)
        router._active_slots.clear()


def test_preempting_orphan_prevents_competing_request_from_stealing_slot(
    chat_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preempting an orphan must reserve its freed slot for the replacement."""
    kill_gate = threading.Event()
    created: list[_StreamWorker] = []

    def make_worker() -> _StreamWorker:
        w = _StreamWorker(
            serial=len(created) + 1,
            kill_gate=kill_gate if not created else None,
        )
        created.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    conv_id = uuid.uuid4()
    orphan_lease = pool.acquire_lease()
    orphan_worker = created[0]
    orphan_slot = router._Slot(
        key=f"user-1:{conv_id}",
        worker=orphan_lease.worker,
        lease=orphan_lease,
        user_id="user-1",
        conversation_id=conv_id,
        analytics_id="a1",
        question="old",
        client_alive=threading.Event(),  # cleared -> orphaned
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    router._active_slots[orphan_slot.key] = orphan_slot

    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            preempt_fut = executor.submit(
                chat_client.post,
                "/api/chat/completions",
                json={"question": "follow-up", "conversation_id": str(conv_id)},
                headers={_USER_HEADER: "user-1"},
            )
            assert orphan_worker.kill_started.wait(timeout=2.0)

            # A competing caller arriving mid-preemption gets 503 and cannot
            # steal the slot from the preempting follow-up.
            competing = chat_client.post(
                "/api/chat/completions", json={"question": "intruder"}
            )
            assert competing.status_code == 503

            kill_gate.set()
            resp = preempt_fut.result(timeout=5.0)
            assert resp.status_code == 200
            assert "[DONE]" in resp.text
        finally:
            kill_gate.set()

    assert orphan_worker.kill_calls == 1
    _wait_for_active(pool, 0)


@pytest.mark.asyncio
async def test_acquire_worker_counts_executor_queue_time_against_admission_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queueing behind busy acquire threads must count against ``acquire_timeout``."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    created: list[_StreamWorker] = []

    def make_worker() -> _StreamWorker:
        w = _StreamWorker(serial=len(created) + 1)
        created.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker)
    tiny_acquire = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(router, "_acquire_executor", tiny_acquire)

    pool = WarmPool(max_workers=1, acquire_timeout=0.18)
    held = pool.acquire_lease()

    try:
        # 1) Waiter 1 occupies the sole acquire thread for ~0.18s; Waiter 2
        # queues behind it and must NOT spend another full 0.18s after dequeue.
        t1 = asyncio.create_task(router._acquire_worker(pool))
        await asyncio.sleep(0.03)
        start_t2 = time.monotonic()
        t2 = asyncio.create_task(router._acquire_worker(pool))

        with pytest.raises(worker_module.WorkerPoolExhaustedError):
            await t1
        with pytest.raises(worker_module.WorkerPoolExhaustedError):
            await t2
        elapsed_t2 = time.monotonic() - start_t2
        assert elapsed_t2 < 0.28

        # 2) If a request's deadline expires while queued behind a longer task,
        # it must fail at its deadline and never start a late checkout even when
        # the pool slot frees immediately afterward.
        blocker_entered = threading.Event()
        blocker_release = threading.Event()

        def block_acquire_thread() -> None:
            blocker_entered.set()
            blocker_release.wait(timeout=5.0)

        blocker_fut = tiny_acquire.submit(block_acquire_thread)
        await asyncio.to_thread(blocker_entered.wait, 2.0)

        short_pool = WarmPool(max_workers=1, acquire_timeout=0.08)
        start_short = time.monotonic()
        with pytest.raises(worker_module.WorkerPoolExhaustedError):
            await router._acquire_worker(short_pool)
        elapsed_short = time.monotonic() - start_short
        assert elapsed_short < 0.30

        # Unblock the executor thread and verify the abandoned task never ran a
        # late checkout against short_pool.
        blocker_release.set()
        await asyncio.to_thread(blocker_fut.result, 2.0)
        await asyncio.sleep(0.03)
        assert short_pool.active_count == 0
        assert short_pool._standby is None

        # 3) At acquire_timeout=0.0, a saturated pool rejects immediately even
        # when _acquire_executor is completely occupied.
        blocker_entered.clear()
        blocker_release.clear()
        blocker_fut2 = tiny_acquire.submit(block_acquire_thread)
        await asyncio.to_thread(blocker_entered.wait, 2.0)
        zero_pool = WarmPool(max_workers=1, acquire_timeout=0.0)
        held_zero = zero_pool.acquire_lease()
        try:
            start_zero = time.monotonic()
            with pytest.raises(worker_module.WorkerPoolExhaustedError):
                await router._acquire_worker(zero_pool)
            assert time.monotonic() - start_zero < 0.2
        finally:
            zero_pool.return_alive(held_zero)
            blocker_release.set()
            await asyncio.to_thread(blocker_fut2.result, 2.0)
    finally:
        pool.return_alive(held)
        tiny_acquire.shutdown(wait=True)


@pytest.mark.asyncio
async def test_orphan_preemption_does_not_queue_behind_saturated_acquire_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Orphan preemption must bypass capacity waiters saturating ``_acquire_executor``."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(router, "_resolve_chat_target_db", lambda db: db)
    monkeypatch.setattr(router, "_subject_token", lambda _req: None)
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(router, "persist_assistant_result", lambda **_kw: None)
    monkeypatch.setattr(
        router,
        "prepare_conversation",
        lambda **_kw: _PreparedStub(analytics_id="a2", history=[]),
    )
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    kill_gate = threading.Event()
    created: list[_StreamWorker] = []

    def make_worker() -> _StreamWorker:
        w = _StreamWorker(
            serial=len(created) + 1,
            kill_gate=kill_gate if not created else None,
        )
        created.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker)
    tiny_acquire = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(router, "_acquire_executor", tiny_acquire)

    pool = WarmPool(max_workers=1, acquire_timeout=5.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    conv_id = uuid.uuid4()
    orphan_lease = pool.acquire_lease()
    orphan_worker = created[0]
    orphan_slot = router._Slot(
        key=f"user-1:{conv_id}",
        worker=orphan_lease.worker,
        lease=orphan_lease,
        pool=pool,
        user_id="user-1",
        conversation_id=conv_id,
        analytics_id="a1",
        question="old",
        client_alive=threading.Event(),  # cleared -> orphaned
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    router._active_slots[orphan_slot.key] = orphan_slot

    # Saturate _acquire_executor with an ordinary capacity waiter blocked on 5.0s.
    waiter = asyncio.create_task(router._acquire_worker(pool))
    await asyncio.sleep(0.05)

    class _DummyRequest:
        headers: dict[str, str] = {_USER_HEADER: "user-1"}

        async def is_disconnected(self) -> bool:
            return False

    try:
        req = router.ChatRequest(question="follow-up", conversation_id=conv_id)
        preempt_task = asyncio.create_task(
            router.chat_completions(req, _DummyRequest())  # type: ignore[arg-type]
        )

        # Orphan retirement must start immediately on _preempt_executor despite
        # _acquire_executor being completely saturated.
        assert await asyncio.to_thread(orphan_worker.kill_started.wait, 1.0)

        start = time.monotonic()
        kill_gate.set()
        response = await asyncio.wait_for(preempt_task, timeout=1.5)
        elapsed = time.monotonic() - start
        assert elapsed < 1.5
        assert response.status_code == 200
        assert orphan_worker.kill_calls == 1
        assert len(created) == 2

        # Replacement worker runs and finishes cleanly without being stolen by waiter.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not created[1].started.is_set():
            await asyncio.sleep(0.01)
        assert created[1].started.is_set()
        assert created[1].submitted is True
    finally:
        kill_gate.set()
        waiter.cancel()
        try:
            await waiter
        except BaseException:
            pass
        pool.shutdown()
        tiny_acquire.shutdown(wait=True)
        router._active_slots.clear()


@pytest.mark.asyncio
async def test_failed_executor_submit_reclaims_late_lease_and_retires_orphan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If ``submit()`` raises after queuing work, late leases and orphans never leak."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    created: list[_StreamWorker] = []

    def make_worker() -> _StreamWorker:
        w = _StreamWorker(serial=len(created) + 1)
        created.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker)

    # 1) _acquire_worker: executor runs callable after submit() raises.
    pool1 = WarmPool(max_workers=1, acquire_timeout=0.0)
    late_ran = threading.Event()

    class _LateRunRaisingExecutor:
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            def runner() -> None:
                time.sleep(0.03)
                try:
                    fn(*args, **kwargs)
                except BaseException:
                    pass
                finally:
                    late_ran.set()

            threading.Thread(target=runner, daemon=True).start()
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(router, "_acquire_executor", _LateRunRaisingExecutor())
    with pytest.raises(RuntimeError, match="can't start new thread"):
        await router._acquire_worker(pool1)
    assert await asyncio.to_thread(late_ran.wait, 2.0)
    await asyncio.sleep(0.05)
    assert pool1.active_count == 0

    # 2) _acquire_worker: callable already finished acquiring BEFORE submit() raises.
    pool2 = WarmPool(max_workers=1, acquire_timeout=0.0)

    class _SyncRunThenRaiseExecutor:
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            fn(*args, **kwargs)
            raise RuntimeError("thread init failed after completion")

    monkeypatch.setattr(router, "_acquire_executor", _SyncRunThenRaiseExecutor())
    with pytest.raises(RuntimeError, match="thread init failed after completion"):
        await router._acquire_worker(pool2)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and pool2.active_count != 0:
        await asyncio.sleep(0.01)
    assert pool2.active_count == 0

    # 3) _replace_and_acquire_worker: submit() raises BEFORE the queued callable
    # starts — must leave the orphan untouched AND leak no replacement lease.
    pool3 = WarmPool(max_workers=1, acquire_timeout=0.0)
    orphan_lease = pool3.acquire_lease()
    orphan_worker = created[-1]
    orphan_slot = router._Slot(
        key="u:c",
        worker=orphan_lease.worker,
        lease=orphan_lease,
        pool=pool3,
        user_id="u",
        conversation_id=uuid.uuid4(),
        analytics_id="a",
        question="old",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    preempt_ran = threading.Event()

    class _LatePreemptRaisingExecutor:
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            def runner() -> None:
                time.sleep(0.03)
                try:
                    fn(*args, **kwargs)
                except BaseException:
                    pass
                finally:
                    preempt_ran.set()

            threading.Thread(target=runner, daemon=True).start()
            raise RuntimeError("can't start preempt thread")

    monkeypatch.setattr(router, "_preempt_executor", _LatePreemptRaisingExecutor())
    with pytest.raises(RuntimeError, match="can't start preempt thread"):
        await router._replace_and_acquire_worker(pool3, orphan_slot)
    assert await asyncio.to_thread(preempt_ran.wait, 2.0)
    await asyncio.sleep(0.03)
    assert orphan_worker.kill_calls == 0
    assert orphan_slot.cancelled.is_set() is False
    assert orphan_slot.released.is_set() is False
    assert pool3.active_count == 1
    pool3.return_alive(orphan_lease)
    assert pool3.active_count == 0

    # 4) _replace_and_acquire_worker: callable already started and completed
    # BEFORE submit() raises — must retire the orphan AND reclaim the new lease.
    pool4 = WarmPool(max_workers=1, acquire_timeout=0.0)
    orphan_lease4 = pool4.acquire_lease()
    orphan_worker4 = created[-1]
    orphan_slot4 = router._Slot(
        key="u:c4",
        worker=orphan_lease4.worker,
        lease=orphan_lease4,
        pool=pool4,
        user_id="u",
        conversation_id=uuid.uuid4(),
        analytics_id="a4",
        question="old4",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )

    class _SyncPreemptThenRaiseExecutor:
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            fn(*args, **kwargs)
            raise RuntimeError("preempt thread failed after completion")

    monkeypatch.setattr(router, "_preempt_executor", _SyncPreemptThenRaiseExecutor())
    with pytest.raises(RuntimeError, match="preempt thread failed after completion"):
        await router._replace_and_acquire_worker(pool4, orphan_slot4)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and pool4.active_count != 0:
        await asyncio.sleep(0.01)
    assert orphan_worker4.kill_calls == 1
    assert pool4.active_count == 0


def test_pump_does_not_persist_late_result_after_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancelled run whose child emits a late result before kill must not persist."""
    persisted: list[dict[str, Any]] = []
    monkeypatch.setattr(
        router, "persist_assistant_result", lambda **kw: persisted.append(kw)
    )
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(router, "_release", lambda _slot: None)

    worker = _StreamWorker(
        serial=1,
        events=[{"type": "result", "answer": {"response": "stale answer"}}],
    )
    cancelled = threading.Event()
    cancelled.set()
    slot = router._Slot(
        key="u:c",
        worker=worker,  # type: ignore[arg-type]
        user_id="u",
        conversation_id=uuid.uuid4(),
        analytics_id="a1",
        question="old question",
        client_alive=threading.Event(),
        cancelled=cancelled,
        released=threading.Event(),
    )
    router._pump(slot)
    assert persisted == []
    assert slot.finished.is_set()


def test_pump_commit_race_prevents_cancelled_answer_from_pairing_with_next_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gated race: pause after pump accepts result, cancel, commit B, then resume A."""
    db = _install_fake_db(monkeypatch)
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(router, "_release", lambda _slot: None)

    conv_id = uuid.uuid4()
    prep_a = conversation_dal.prepare_conversation(
        conversation_id=conv_id, user_id="u1", question="Question A", source="api"
    )

    persist_entered = threading.Event()
    persist_resume = threading.Event()
    real_persist = conversation_dal.persist_assistant_result

    def gated_persist(**kw: Any) -> bool:
        persist_entered.set()
        persist_resume.wait(timeout=5.0)
        return real_persist(**kw)

    monkeypatch.setattr(router, "persist_assistant_result", gated_persist)

    worker_a = _StreamWorker(
        serial=1,
        events=[{"type": "result", "answer": {"response": "Stale Answer A"}}],
    )
    slot_a = router._Slot(
        key=f"u1:{conv_id}",
        worker=worker_a,  # type: ignore[arg-type]
        user_id="u1",
        conversation_id=conv_id,
        analytics_id=prep_a.analytics_id,
        question="Question A",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        turn_id=prep_a.user_message_id,
    )
    pump_thread = threading.Thread(target=router._pump, args=(slot_a,), daemon=True)
    pump_thread.start()
    # Pump accepted the result and passed its outer slot.cancelled check.
    assert persist_entered.wait(timeout=2.0)

    # Stop cancels A and frees the slot; Question B commits before A enters DB txn.
    slot_a.cancelled.set()
    prep_b = conversation_dal.prepare_conversation(
        conversation_id=conv_id, user_id="u1", question="Question B", source="api"
    )

    # Allow A's paused persistence to continue.
    persist_resume.set()
    pump_thread.join(timeout=2.0)
    assert slot_a.finished.is_set()

    # Stale Answer A was rejected and never paired with Question B.
    assert not any(
        m["role"] == "assistant" and m["content"] == "Stale Answer A"
        for m in db.messages
    )
    assert conversation_dal._rows_to_history(db.messages) == []

    # Uncancelled Question B still persists normally.
    monkeypatch.setattr(router, "persist_assistant_result", real_persist)
    worker_b = _StreamWorker(
        serial=2,
        events=[{"type": "result", "answer": {"response": "Answer B"}}],
    )
    slot_b = router._Slot(
        key=f"u1:{conv_id}",
        worker=worker_b,  # type: ignore[arg-type]
        user_id="u1",
        conversation_id=conv_id,
        analytics_id=prep_b.analytics_id,
        question="Question B",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        turn_id=prep_b.user_message_id,
    )
    router._pump(slot_b)
    history = conversation_dal._rows_to_history(db.messages)
    assert len(history) == 1
    assert history[0].question == "Question B"
    assert history[0].response == "Answer B"


@pytest.mark.asyncio
async def test_cancelled_completion_during_prepare_does_not_insert_question_after_successor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling task A before DB lock must not let A insert Q_A after successor Q_B."""
    db = _install_fake_db(monkeypatch)
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(router, "_resolve_chat_target_db", lambda db_name: db_name)
    monkeypatch.setattr(router, "_subject_token", lambda _req: None)
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    created: list[_StreamWorker] = []

    def make_worker() -> _StreamWorker:
        w = _StreamWorker(
            serial=len(created) + 1,
            events=[{"type": "result", "answer": {"response": "Answer B"}}],
        )
        created.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker)
    pool = WarmPool(max_workers=2, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    prep_a_entered = threading.Event()
    prep_a_resume = threading.Event()
    prep_a_done = threading.Event()
    real_prepare = conversation_dal.prepare_conversation

    def gated_prepare(**kw: Any) -> Any:
        if kw["question"] == "Question A":
            prep_a_entered.set()
            prep_a_resume.wait(timeout=5.0)
            try:
                return real_prepare(**kw)
            finally:
                prep_a_done.set()
        return real_prepare(**kw)

    monkeypatch.setattr(router, "prepare_conversation", gated_prepare)
    monkeypatch.setattr(
        router, "persist_assistant_result", conversation_dal.persist_assistant_result
    )

    conv_id = uuid.uuid4()

    class _DummyRequest:
        headers: dict[str, str] = {_USER_HEADER: "user-1"}

        async def is_disconnected(self) -> bool:
            return False

    try:
        # Start Request A and pause before its thread acquires the DB lock.
        task_a = asyncio.create_task(
            router.chat_completions(
                router.ChatRequest(question="Question A", conversation_id=conv_id),
                _DummyRequest(),  # type: ignore[arg-type]
            )
        )
        assert await asyncio.to_thread(prep_a_entered.wait, 2.0)

        # Cancel Request A; its slot frees while its setup thread is still paused.
        task_a.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_a

        # Successor Request B saves Question B and runs to completion.
        resp_b = await router.chat_completions(
            router.ChatRequest(question="Question B", conversation_id=conv_id),
            _DummyRequest(),  # type: ignore[arg-type]
        )
        assert resp_b.status_code == 200

        # Let Request A's abandoned setup thread resume; it must abort cleanly
        # without inserting Question A after Question B.
        prep_a_resume.set()
        assert await asyncio.to_thread(prep_a_done.wait, 2.0)

        # Wait for Request B's pump to finish persisting Answer B.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool.active_count != 0:
            await asyncio.sleep(0.01)
        assert pool.active_count == 0

        assert all(m["content"] != "Question A" for m in db.messages)
        history = conversation_dal._rows_to_history(db.messages)
        assert len(history) == 1
        assert history[0].question == "Question B"
        assert history[0].response == "Answer B"
    finally:
        prep_a_resume.set()
        pool.shutdown()
        router._active_slots.clear()


@pytest.mark.asyncio
async def test_stop_during_preemption_cancels_pending_replacement_before_and_after_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop during preemption cancels the pending replacement so it never submits."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(router, "_resolve_chat_target_db", lambda db: db)
    monkeypatch.setattr(router, "_subject_token", lambda _req: None)
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    prepared_questions: list[str] = []
    persisted: list[dict[str, Any]] = []
    monkeypatch.setattr(
        router,
        "prepare_conversation",
        lambda **kw: (
            prepared_questions.append(kw["question"])
            or _PreparedStub(analytics_id="a-new", history=[])
        ),
    )
    monkeypatch.setattr(
        router, "persist_assistant_result", lambda **kw: persisted.append(kw)
    )

    class _DummyRequest:
        headers: dict[str, str] = {_USER_HEADER: "user-1"}

        async def is_disconnected(self) -> bool:
            return False

    # 1) Stop arrives AFTER preemption started (mid-kill of orphan).
    kill_gate = threading.Event()
    created: list[_StreamWorker] = []

    def make_worker() -> _StreamWorker:
        w = _StreamWorker(
            serial=len(created) + 1,
            kill_gate=kill_gate if not created else None,
        )
        created.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker)
    pool1 = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool1)

    conv_id1 = uuid.uuid4()
    orphan_lease1 = pool1.acquire_lease()
    orphan_worker1 = created[0]
    orphan_slot1 = router._Slot(
        key=f"user-1:{conv_id1}",
        worker=orphan_lease1.worker,
        lease=orphan_lease1,
        pool=pool1,
        user_id="user-1",
        conversation_id=conv_id1,
        analytics_id="a1",
        question="old",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    router._active_slots[orphan_slot1.key] = orphan_slot1

    try:
        preempt_task = asyncio.create_task(
            router.chat_completions(
                router.ChatRequest(question="cancelled-new", conversation_id=conv_id1),
                _DummyRequest(),  # type: ignore[arg-type]
            )
        )
        assert await asyncio.to_thread(orphan_worker1.kill_started.wait, 2.0)

        cancel_task = asyncio.create_task(
            router.chat_cancel(conv_id1, _DummyRequest())  # type: ignore[arg-type]
        )
        resp = await asyncio.wait_for(preempt_task, timeout=2.0)
        assert resp.status_code == 200
        chunks = [chunk async for chunk in resp.body_iterator]
        assert chunks == ["data: [DONE]\n\n"]
        assert not cancel_task.done()

        kill_gate.set()
        cancel_res = await asyncio.wait_for(cancel_task, timeout=2.0)
        assert cancel_res == {"cancelled": True}

        assert orphan_worker1.kill_calls == 1
        assert prepared_questions == []
        assert persisted == []
        assert not any(w.submitted for w in created[1:])
        assert pool1.active_count == 0
        assert router._active_slots == {}
    finally:
        kill_gate.set()
        pool1.shutdown()
        router._active_slots.clear()

    # 2) Stop arrives BEFORE preemption starts (still queued on _preempt_executor).
    orig_preempt_executor = router._preempt_executor
    tiny_preempt = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(router, "_preempt_executor", tiny_preempt)
    blocker_entered = threading.Event()
    blocker_release = threading.Event()

    def block_preempt() -> None:
        blocker_entered.set()
        blocker_release.wait(timeout=5.0)

    blocker_fut = tiny_preempt.submit(block_preempt)
    assert await asyncio.to_thread(blocker_entered.wait, 2.0)

    created2: list[_StreamWorker] = []

    def make_worker2() -> _StreamWorker:
        w = _StreamWorker(serial=len(created2) + 1)
        created2.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker2)
    pool2 = WarmPool(max_workers=1, acquire_timeout=5.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool2)

    conv_id2 = uuid.uuid4()
    orphan_lease2 = pool2.acquire_lease()
    orphan_worker2 = created2[0]
    orphan_slot2 = router._Slot(
        key=f"user-1:{conv_id2}",
        worker=orphan_lease2.worker,
        lease=orphan_lease2,
        pool=pool2,
        user_id="user-1",
        conversation_id=conv_id2,
        analytics_id="a2",
        question="old2",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    router._active_slots[orphan_slot2.key] = orphan_slot2

    try:
        preempt_task2 = asyncio.create_task(
            router.chat_completions(
                router.ChatRequest(
                    question="queued-cancelled", conversation_id=conv_id2
                ),
                _DummyRequest(),  # type: ignore[arg-type]
            )
        )
        await asyncio.sleep(0.05)

        cancel_res2 = await router.chat_cancel(conv_id2, _DummyRequest())  # type: ignore[arg-type]
        assert cancel_res2 == {"cancelled": True}

        resp2 = await asyncio.wait_for(preempt_task2, timeout=2.0)
        assert resp2.status_code == 200
        chunks2 = [chunk async for chunk in resp2.body_iterator]
        assert chunks2 == ["data: [DONE]\n\n"]
        assert orphan_worker2.kill_calls == 1
        assert pool2.active_count == 0

        blocker_release.set()
        await asyncio.to_thread(blocker_fut.result, 2.0)
        await asyncio.sleep(0.03)
        assert len(created2) == 1  # Never spawned replacement after Stop.
        assert prepared_questions == []
        assert router._active_slots == {}
    finally:
        blocker_release.set()
        monkeypatch.setattr(router, "_preempt_executor", orig_preempt_executor)
        tiny_preempt.shutdown(wait=True)
        pool2.shutdown()
        router._active_slots.clear()

    # 3) Stop arrives AFTER old worker exits and WHILE replacement is cold-starting
    #    (so a lease completes after Stop): lease must be reclaimed without submitting.
    repl_ready_gate = threading.Event()
    repl_ready_started = threading.Event()
    created3: list[_StreamWorker] = []

    class _SlowReplacementWorker(_StreamWorker):
        def drain_until_ready(self, timeout: float | None = None) -> bool:
            repl_ready_started.set()
            repl_ready_gate.wait(timeout=5.0)
            return True

    def make_worker3() -> _StreamWorker:
        idx = len(created3) + 1
        w: _StreamWorker = (
            _StreamWorker(serial=idx)
            if idx == 1
            else _SlowReplacementWorker(serial=idx)
        )
        created3.append(w)
        return w

    monkeypatch.setattr(worker_module, "PrewarmedWorker", make_worker3)
    pool3 = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool3)

    conv_id3 = uuid.uuid4()
    orphan_lease3 = pool3.acquire_lease()
    orphan_slot3 = router._Slot(
        key=f"user-1:{conv_id3}",
        worker=orphan_lease3.worker,
        lease=orphan_lease3,
        pool=pool3,
        user_id="user-1",
        conversation_id=conv_id3,
        analytics_id="a3",
        question="old3",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    router._active_slots[orphan_slot3.key] = orphan_slot3

    try:
        preempt_task3 = asyncio.create_task(
            router.chat_completions(
                router.ChatRequest(
                    question="late-lease-cancelled", conversation_id=conv_id3
                ),
                _DummyRequest(),  # type: ignore[arg-type]
            )
        )
        assert await asyncio.to_thread(repl_ready_started.wait, 2.0)

        cancel_res3 = await router.chat_cancel(conv_id3, _DummyRequest())  # type: ignore[arg-type]
        assert cancel_res3 == {"cancelled": True}

        resp3 = await asyncio.wait_for(preempt_task3, timeout=2.0)
        assert resp3.status_code == 200
        chunks3 = [chunk async for chunk in resp3.body_iterator]
        assert chunks3 == ["data: [DONE]\n\n"]

        # Unblock cold-start so the late lease arrives; it must be returned
        # cleanly without ever being submitted.
        repl_ready_gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool3.active_count != 0:
            await asyncio.sleep(0.01)

        assert created3[0].kill_calls == 1
        assert created3[1].submitted is False
        assert prepared_questions == []
        assert persisted == []
        assert pool3.active_count == 0
        assert router._active_slots == {}
    finally:
        repl_ready_gate.set()
        pool3.shutdown()
        router._active_slots.clear()


@pytest.mark.asyncio
async def test_preemption_queue_expiry_leaves_orphan_undisturbed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A follow-up expiring in ``_preempt_executor`` queue must not cancel/kill the orphan."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(router, "_resolve_chat_target_db", lambda db: db)
    monkeypatch.setattr(router, "_subject_token", lambda _req: None)
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    orphan_w = _StreamWorker(serial=1)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: orphan_w)
    pool = WarmPool(max_workers=1, acquire_timeout=0.06)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    tiny_preempt = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(router, "_preempt_executor", tiny_preempt)
    entered = threading.Event()
    release = threading.Event()

    def occupy() -> None:
        entered.set()
        release.wait(timeout=5.0)

    bfut = tiny_preempt.submit(occupy)
    assert await asyncio.to_thread(entered.wait, 2.0)

    conv_id = uuid.uuid4()
    orphan_lease = pool.acquire_lease()
    orphan_slot = router._Slot(
        key=f"user-1:{conv_id}",
        worker=orphan_lease.worker,
        lease=orphan_lease,
        pool=pool,
        user_id="user-1",
        conversation_id=conv_id,
        analytics_id="a1",
        question="old",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    router._active_slots[orphan_slot.key] = orphan_slot

    class _DummyRequest:
        headers: dict[str, str] = {_USER_HEADER: "user-1"}

    try:
        with pytest.raises(router.HTTPException) as exc_info:
            await router.chat_completions(
                router.ChatRequest(
                    question="timed-out-followup", conversation_id=conv_id
                ),
                _DummyRequest(),  # type: ignore[arg-type]
            )
        assert exc_info.value.status_code == 503

        # Release the executor queue so any abandoned callable runs and exits cleanly.
        release.set()
        await asyncio.to_thread(bfut.result, 2.0)
        await asyncio.sleep(0.05)

        assert orphan_slot.cancelled.is_set() is False
        assert orphan_slot.released.is_set() is False
        assert orphan_w.kill_calls == 0
        assert orphan_w.is_alive() is True
        assert router._active_slots.get(orphan_slot.key) is orphan_slot
        assert pool.active_count == 1
    finally:
        release.set()
        tiny_preempt.shutdown(wait=True)
        pool.shutdown()
        router._active_slots.clear()


@pytest.mark.asyncio
async def test_same_conversation_during_cold_start_gets_409_while_other_gets_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reserving conversation ownership before pool admission returns 409 for same conv."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(router, "_resolve_chat_target_db", lambda db: db)
    monkeypatch.setattr(router, "_subject_token", lambda _req: None)
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(router, "persist_assistant_result", lambda **_kw: None)
    monkeypatch.setattr(
        router,
        "prepare_conversation",
        lambda **_kw: _PreparedStub(analytics_id="a1", history=[]),
    )
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    ready_gate = threading.Event()
    ready_entered = threading.Event()

    class _SlowColdWorker(_StreamWorker):
        def drain_until_ready(self, timeout: float | None = None) -> bool:
            ready_entered.set()
            ready_gate.wait(timeout=5.0)
            return True

    slow_w = _SlowColdWorker(serial=1)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: slow_w)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    conv_a = uuid.uuid4()
    conv_b = uuid.uuid4()

    class _DummyRequest:
        headers: dict[str, str] = {_USER_HEADER: "user-1"}

        async def is_disconnected(self) -> bool:
            return False

    task_a = asyncio.create_task(
        router.chat_completions(
            router.ChatRequest(question="q1", conversation_id=conv_a),
            _DummyRequest(),  # type: ignore[arg-type]
        )
    )
    try:
        assert await asyncio.to_thread(ready_entered.wait, 2.0)

        # Same conversation while Request A is cold-starting -> 409 (not 503).
        with pytest.raises(router.HTTPException) as same_exc:
            await router.chat_completions(
                router.ChatRequest(question="q2", conversation_id=conv_a),
                _DummyRequest(),  # type: ignore[arg-type]
            )
        assert same_exc.value.status_code == 409

        # Unrelated conversation when pool is full -> 503 + Retry-After, and its
        # temporary pending slot is cleaned up immediately.
        with pytest.raises(router.HTTPException) as other_exc:
            await router.chat_completions(
                router.ChatRequest(question="q3", conversation_id=conv_b),
                _DummyRequest(),  # type: ignore[arg-type]
            )
        assert other_exc.value.status_code == 503
        assert other_exc.value.headers is not None
        assert other_exc.value.headers.get("Retry-After") == "5"
        assert f"user-1:{conv_b}" not in router._active_slots

        # Cancelling Request A cleans up its pending owner and reclaims the lease.
        task_a.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_a
        assert f"user-1:{conv_a}" not in router._active_slots

        ready_gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool.active_count != 0:
            await asyncio.sleep(0.01)
        assert pool.active_count == 0
    finally:
        ready_gate.set()
        if not task_a.done():
            task_a.cancel()
            try:
                await task_a
            except BaseException:
                pass
        pool.shutdown()
        router._active_slots.clear()


@pytest.mark.asyncio
async def test_cleanup_executor_failure_uses_idempotent_off_loop_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When ``_cleanup_executor.submit()`` fails, fallback releases off-loop exactly once."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(router, "_resolve_chat_target_db", lambda db: db)
    monkeypatch.setattr(router, "_subject_token", lambda _req: None)
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    # 1) Pump thread startup fails AND _cleanup_executor raises after queuing a
    #    late callback — fallback must run off-loop (loop stays responsive during
    #    gated kill()) and late callback must not double-release.
    kill_gate = threading.Event()
    w1 = _StreamWorker(serial=1, kill_gate=kill_gate)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: w1)
    pool1 = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool1)

    late_callback_done = threading.Event()

    class _LateCallbackRaisingCleanupExec:
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            def late_runner() -> None:
                time.sleep(0.03)
                try:
                    fn(*args, **kwargs)
                finally:
                    late_callback_done.set()

            threading.Thread(target=late_runner, daemon=True).start()
            raise RuntimeError("can't start cleanup thread")

    class _FailingPumpThread(threading.Thread):
        def start(self) -> None:
            if getattr(self, "_target", None) is router._pump:
                raise RuntimeError("can't start pump thread")
            super().start()

    monkeypatch.setattr(router, "_cleanup_executor", _LateCallbackRaisingCleanupExec())
    monkeypatch.setattr(router.threading, "Thread", _FailingPumpThread)

    class _DummyRequest:
        headers: dict[str, str] = {}

    loop_thread_id = threading.get_ident()
    task = asyncio.create_task(
        router.chat_completions(router.ChatRequest(question="secret"), _DummyRequest())  # type: ignore[arg-type]
    )
    try:
        # Verify kill() started on the fallback thread while the event loop keeps
        # advancing independent async work while kill() is blocked on kill_gate.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not w1.kill_started.is_set():
            await asyncio.sleep(0.01)
        assert w1.kill_started.is_set()
        assert w1.kill_thread_id is not None
        assert w1.kill_thread_id != loop_thread_id
        assert not w1.kill_finished.is_set()
        assert not task.done()
        assert w1.is_alive() is True

        ticks_while_blocked = 0

        async def _loop_probe() -> None:
            nonlocal ticks_while_blocked
            for _ in range(3):
                assert not w1.kill_finished.is_set()
                assert not task.done()
                await asyncio.sleep(0.01)
                if not w1.kill_finished.is_set() and not task.done():
                    ticks_while_blocked += 1

        await _loop_probe()
        assert ticks_while_blocked >= 3
        assert not w1.kill_finished.is_set()
        assert not task.done()
        assert w1.is_alive() is True

        kill_gate.set()
        with pytest.raises(RuntimeError, match="can't start pump thread"):
            await task
        assert w1.kill_finished.is_set()
        assert await asyncio.to_thread(late_callback_done.wait, 2.0)

        assert w1.kill_calls == 1
        assert pool1.active_count == 0
        assert router._active_slots == {}
    finally:
        kill_gate.set()
        pool1.shutdown()
        router._active_slots.clear()

    # 2) Stop (chat_cancel) also recovers cleanly when _cleanup_executor fails.
    w2 = _StreamWorker(serial=2)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: w2)
    pool2 = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool2)

    class _HardFailCleanupExec:
        def submit(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("cleanup executor shut down")

    monkeypatch.setattr(router, "_cleanup_executor", _HardFailCleanupExec())

    conv_id = uuid.uuid4()
    lease2 = pool2.acquire_lease()
    slot2 = router._Slot(
        key=f"user-1:{conv_id}",
        worker=lease2.worker,
        lease=lease2,
        pool=pool2,
        user_id="user-1",
        conversation_id=conv_id,
        analytics_id="a2",
        question="q2",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    slot2.client_alive.set()
    router._active_slots[slot2.key] = slot2

    res = await router.chat_cancel(conv_id, _DummyRequest())  # type: ignore[arg-type]
    assert res == {"cancelled": True}
    assert w2.kill_calls == 1
    assert pool2.active_count == 0
    assert router._active_slots == {}


@pytest.mark.asyncio
async def test_chat_cancel_logs_unexpected_wake_callback_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Stop logs unexpected wake-callback errors while still waking others and releasing."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    w = _StreamWorker(serial=1)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: w)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    conv_id = uuid.uuid4()
    lease = pool.acquire_lease()
    second_called = False

    def failing_cb() -> None:
        raise RuntimeError("boom wake callback")

    def second_cb() -> None:
        nonlocal second_called
        second_called = True

    slot = router._Slot(
        key=f"user-1:{conv_id}",
        worker=lease.worker,
        lease=lease,
        pool=pool,
        user_id="user-1",
        conversation_id=conv_id,
        analytics_id="a1",
        question="q1",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    slot.client_alive.set()
    slot.cancel_callbacks.extend([failing_cb, second_cb])
    router._active_slots[slot.key] = slot

    class _DummyRequest:
        headers: dict[str, str] = {}

    try:
        with caplog.at_level(logging.ERROR, logger=router.logger.name):
            res = await router.chat_cancel(conv_id, _DummyRequest())  # type: ignore[arg-type]

        assert res == {"cancelled": True}
        assert second_called is True
        assert w.kill_calls == 1
        assert pool.active_count == 0
        assert router._active_slots == {}
        assert any(
            "boom wake callback" in (record.exc_text or "")
            or "wake callback" in record.getMessage().lower()
            for record in caplog.records
        )
    finally:
        pool.shutdown()
        router._active_slots.clear()


@pytest.mark.asyncio
async def test_chat_cancel_schedules_preempted_orphan_release_before_awaiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling ``chat_cancel`` during the first release await must not leak the orphan."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    kill_gate = threading.Event()
    w_slot = _StreamWorker(serial=1, kill_gate=kill_gate)
    w_orphan = _StreamWorker(serial=2)
    queue_workers = [w_slot, w_orphan]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: queue_workers.pop(0))
    pool = WarmPool(max_workers=2, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    conv_id = uuid.uuid4()
    lease_slot = pool.acquire_lease()
    lease_orphan = pool.acquire_lease()

    orphan_slot = router._Slot(
        key=f"user-1:{conv_id}",
        worker=lease_orphan.worker,
        lease=lease_orphan,
        pool=pool,
        user_id="user-1",
        conversation_id=conv_id,
        analytics_id="a-orphan",
        question="q-orphan",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    active_slot = router._Slot(
        key=f"user-1:{conv_id}",
        worker=lease_slot.worker,
        lease=lease_slot,
        pool=pool,
        user_id="user-1",
        conversation_id=conv_id,
        analytics_id="a-new",
        question="q-new",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        preempting=orphan_slot,
    )
    active_slot.client_alive.set()
    router._active_slots[active_slot.key] = active_slot

    class _DummyRequest:
        headers: dict[str, str] = {}

    cancel_task = asyncio.create_task(
        router.chat_cancel(conv_id, _DummyRequest())  # type: ignore[arg-type]
    )
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not w_slot.kill_started.is_set():
            await asyncio.sleep(0.01)
        assert w_slot.kill_started.is_set()

        # Cancel Stop while the first slot's release is still blocked in kill().
        cancel_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancel_task

        # Even while w_slot is still blocked on kill_gate, the orphan's release
        # must already have been scheduled and completed without leaking.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not w_orphan.kill_finished.is_set():
            await asyncio.sleep(0.01)
        assert orphan_slot.released.is_set()
        assert w_orphan.kill_calls == 1
        assert w_orphan.is_alive() is False

        kill_gate.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and pool.active_count != 0:
            await asyncio.sleep(0.01)
        assert w_slot.kill_calls == 1
        assert pool.active_count == 0
        assert router._active_slots == {}
    finally:
        kill_gate.set()
        if not cancel_task.done():
            cancel_task.cancel()
            try:
                await cancel_task
            except BaseException:
                pass
        pool.shutdown()
        router._active_slots.clear()


@pytest.mark.asyncio
async def test_pump_setup_failure_after_submit_preserves_cleanup_when_all_executors_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If pump startup and every cleanup executor fail after submit(), lease still retires."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(router, "_resolve_chat_target_db", lambda db: db)
    monkeypatch.setattr(router, "_subject_token", lambda _req: None)
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    w = _StreamWorker(serial=1)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: w)
    pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool)

    class _HardFailExec:
        def submit(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("can't start cleanup thread")

    class _FailingPumpThread(threading.Thread):
        def start(self) -> None:
            if getattr(self, "_target", None) is router._pump:
                raise RuntimeError("can't start pump thread")
            super().start()

    monkeypatch.setattr(router, "_cleanup_executor", _HardFailExec())
    monkeypatch.setattr(router, "_fallback_cleanup_worker", _HardFailExec())
    monkeypatch.setattr(router.threading, "Thread", _FailingPumpThread)

    loop = asyncio.get_running_loop()
    real_run_in_executor = loop.run_in_executor

    def failing_default_executor(executor: Any, func: Any, *args: Any) -> Any:
        if func is router._release:
            raise RuntimeError("can't start default executor thread")
        return real_run_in_executor(executor, func, *args)

    monkeypatch.setattr(loop, "run_in_executor", failing_default_executor)

    class _DummyRequest:
        headers: dict[str, str] = {}

    try:
        with pytest.raises(RuntimeError, match="can't start pump thread"):
            await router.chat_completions(
                router.ChatRequest(question="secret"),
                _DummyRequest(),  # type: ignore[arg-type]
            )

        assert w.submitted is True
        assert w.kill_calls == 1
        assert w.is_alive() is False
        assert pool.active_count == 0
        assert router._active_slots == {}
    finally:
        pool.shutdown()
        router._active_slots.clear()


@pytest.mark.asyncio
async def test_chat_cancel_waits_for_pump_owned_release_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop must wait for an already-owned ``_release()`` before reporting cancelled."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    class _DummyRequest:
        headers: dict[str, str] = {}

    class _TrackedEvent(threading.Event):
        def __init__(self) -> None:
            super().__init__()
            self.wait_entered = threading.Event()

        def wait(self, timeout: float | None = None) -> bool:
            self.wait_entered.set()
            return super().wait(timeout=timeout)

    async def _await_release_wait_entered(
        release_done: _TrackedEvent,
        cancel_task: asyncio.Task[dict[str, bool]],
        timeout: float = 2.0,
    ) -> None:
        wait_task = asyncio.create_task(
            asyncio.to_thread(release_done.wait_entered.wait, timeout)
        )
        try:
            done, _ = await asyncio.wait(
                {wait_task, cancel_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done:
                release_done.wait_entered.set()
                raise AssertionError(
                    "chat_cancel returned before waiting on release_done"
                )
            assert wait_task in done and wait_task.result() is True
            await asyncio.sleep(0)
            assert not cancel_task.done()
        finally:
            release_done.wait_entered.set()
            if not wait_task.done():
                await wait_task

    # 1) Pump enters _release() first after Stop sets slot.cancelled; Stop must
    #    wait until pool.replace() finishes so a follow-up acquire with cap=1
    #    and timeout=0 immediately succeeds instead of 503.
    kill_gate = threading.Event()
    w1 = _StreamWorker(serial=1, kill_gate=kill_gate)
    w_next = _StreamWorker(serial=2)
    q1 = [w1, w_next]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q1.pop(0))
    pool1 = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool1)

    conv_id = uuid.uuid4()
    lease1 = pool1.acquire_lease()
    done1 = _TrackedEvent()
    slot1 = router._Slot(
        key=f"user-1:{conv_id}",
        worker=lease1.worker,
        lease=lease1,
        pool=pool1,
        user_id="user-1",
        conversation_id=conv_id,
        analytics_id="a1",
        question="q1",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        release_done=done1,
    )
    slot1.client_alive.set()
    router._active_slots[slot1.key] = slot1

    # Simulate the pump thread winning _release() right after chat_cancel sets
    # slot.cancelled under _slot_lock (before chat_cancel dispatches _release).
    pump_release_thread: list[threading.Thread] = []

    def wake_pump_before_stop_release() -> None:
        t = threading.Thread(target=router._release, args=(slot1,), daemon=True)
        pump_release_thread.append(t)
        t.start()
        assert w1.kill_started.wait(timeout=2.0)

    slot1.cancel_callbacks.append(wake_pump_before_stop_release)

    cancel_task = asyncio.create_task(
        router.chat_cancel(conv_id, _DummyRequest())  # type: ignore[arg-type]
    )
    try:
        assert await asyncio.to_thread(w1.kill_started.wait, 2.0)

        # Wait deterministically until Stop's dispatched _release() enters
        # slot1.release_done.wait(); if that wait were missing, this fails.
        await _await_release_wait_entered(done1, cancel_task)
        assert pool1.active_count == 1

        # Once retirement finishes, chat_cancel reports cancelled and the single
        # pool slot is immediately available for the next request.
        kill_gate.set()
        res = await asyncio.wait_for(cancel_task, timeout=2.0)
        assert res == {"cancelled": True}
        assert w1.kill_calls == 1
        assert w1.is_alive() is False
        assert pool1.active_count == 0
        next_lease = pool1.acquire_lease(timeout=0.0)
        assert next_lease.worker is w_next
        pool1.return_alive(next_lease)
    finally:
        kill_gate.set()
        for t in pump_release_thread:
            t.join(timeout=2.0)
        pool1.shutdown()
        router._active_slots.clear()

    # 2) If the owning _release()'s pool.replace() raises an error, completion
    #    must still be signalled so Stop does not hang forever.
    err_gate = threading.Event()
    err_started = threading.Event()

    class _ErrorKillWorker(_StreamWorker):
        def kill(self) -> None:
            self.kill_calls += 1
            err_started.set()
            err_gate.wait(timeout=5.0)
            self._alive = False
            raise OSError("transient kill failure")

    w2 = _ErrorKillWorker(serial=10)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: w2)
    pool2 = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool2)

    conv_id2 = uuid.uuid4()
    lease2 = pool2.acquire_lease()
    done2 = _TrackedEvent()
    slot2 = router._Slot(
        key=f"user-1:{conv_id2}",
        worker=lease2.worker,
        lease=lease2,
        pool=pool2,
        user_id="user-1",
        conversation_id=conv_id2,
        analytics_id="a2",
        question="q2",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        release_done=done2,
    )
    slot2.client_alive.set()
    router._active_slots[slot2.key] = slot2

    owner_errors: list[BaseException] = []
    owner_threads: list[threading.Thread] = []

    def run_failing_owner() -> None:
        try:
            router._release(slot2)
        except BaseException as exc:  # noqa: BLE001
            owner_errors.append(exc)

    def trigger_failing_owner() -> None:
        t = threading.Thread(target=run_failing_owner, daemon=True)
        owner_threads.append(t)
        t.start()
        assert err_started.wait(timeout=2.0)

    slot2.cancel_callbacks.append(trigger_failing_owner)
    cancel_task2 = asyncio.create_task(
        router.chat_cancel(conv_id2, _DummyRequest())  # type: ignore[arg-type]
    )
    try:
        assert await asyncio.to_thread(err_started.wait, 2.0)
        await _await_release_wait_entered(done2, cancel_task2)

        err_gate.set()
        res2 = await asyncio.wait_for(cancel_task2, timeout=2.0)
        assert res2 == {"cancelled": True}
        for t in owner_threads:
            t.join(timeout=2.0)
        assert len(owner_errors) == 1
        assert isinstance(owner_errors[0], OSError)
        assert w2.kill_calls == 1
        assert pool2.active_count == 0
    finally:
        err_gate.set()
        for t in owner_threads:
            t.join(timeout=2.0)
        pool2.shutdown()
        router._active_slots.clear()

    # 3) A child that survives kill() must still count against the worker cap
    #    after Stop finishes waiting for pool.replace().
    surv_gate = threading.Event()
    surv_started = threading.Event()

    class _SurvivingKillWorker(_StreamWorker):
        def __init__(self, serial: int) -> None:
            super().__init__(serial=serial)
            self.survive = True

        def kill(self) -> None:
            self.kill_calls += 1
            surv_started.set()
            surv_gate.wait(timeout=5.0)
            if not self.survive:
                self._alive = False

    w3 = _SurvivingKillWorker(serial=20)
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: w3)
    pool3 = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool3)

    conv_id3 = uuid.uuid4()
    lease3 = pool3.acquire_lease()
    done3 = _TrackedEvent()
    slot3 = router._Slot(
        key=f"user-1:{conv_id3}",
        worker=lease3.worker,
        lease=lease3,
        pool=pool3,
        user_id="user-1",
        conversation_id=conv_id3,
        analytics_id="a3",
        question="q3",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        release_done=done3,
    )
    slot3.client_alive.set()
    router._active_slots[slot3.key] = slot3

    surv_threads: list[threading.Thread] = []

    def trigger_surviving_owner() -> None:
        t = threading.Thread(target=router._release, args=(slot3,), daemon=True)
        surv_threads.append(t)
        t.start()
        assert surv_started.wait(timeout=2.0)

    slot3.cancel_callbacks.append(trigger_surviving_owner)
    cancel_task3 = asyncio.create_task(
        router.chat_cancel(conv_id3, _DummyRequest())  # type: ignore[arg-type]
    )
    try:
        assert await asyncio.to_thread(surv_started.wait, 2.0)
        await _await_release_wait_entered(done3, cancel_task3)

        surv_gate.set()
        res3 = await asyncio.wait_for(cancel_task3, timeout=2.0)
        assert res3 == {"cancelled": True}
        assert w3.is_alive() is True
        assert pool3.active_count == 1
        with pytest.raises(worker_module.WorkerPoolExhaustedError):
            pool3.acquire_lease(timeout=0.0)
    finally:
        w3.survive = False
        w3._alive = False
        surv_gate.set()
        for t in surv_threads:
            t.join(timeout=2.0)
        pool3.shutdown()
        router._active_slots.clear()


@pytest.mark.asyncio
async def test_chat_cancel_waits_for_preemption_claimed_orphan_retirement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop must wait for an orphan that preemption already claimed without double-retiring."""
    monkeypatch.setattr(WarmPool, "_spawn_async", lambda self: None)
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    monkeypatch.setattr(router, "_resolve_chat_target_db", lambda db: db)
    monkeypatch.setattr(router, "_subject_token", lambda _req: None)
    monkeypatch.setattr(router, "_build_charts_event", lambda *_args: None)
    monkeypatch.setattr(
        router, "resolve_internal_user", lambda _req, required=False: "user-1"
    )
    router._active_slots.clear()

    class _DummyRequest:
        headers: dict[str, str] = {_USER_HEADER: "user-1"}

        async def is_disconnected(self) -> bool:
            return False

    class _TrackedEvent(threading.Event):
        def __init__(self) -> None:
            super().__init__()
            self.wait_entered = threading.Event()
            self.wait_count = 0

        def wait(self, timeout: float | None = None) -> bool:
            self.wait_count += 1
            self.wait_entered.set()
            return super().wait(timeout=timeout)

    async def _await_orphan_wait_entered(
        release_done: _TrackedEvent,
        cancel_task: asyncio.Task[dict[str, bool]],
        timeout: float = 2.0,
    ) -> None:
        wait_task = asyncio.create_task(
            asyncio.to_thread(release_done.wait_entered.wait, timeout)
        )
        try:
            done, _ = await asyncio.wait(
                {wait_task, cancel_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done:
                release_done.wait_entered.set()
                raise AssertionError(
                    "chat_cancel returned before waiting for preemption-claimed orphan"
                )
            assert wait_task in done and wait_task.result() is True
            await asyncio.sleep(0)
            assert not cancel_task.done()
        finally:
            release_done.wait_entered.set()
            if not wait_task.done():
                await wait_task

    # 1) Same-pool preemption at max_workers=1: Stop arrives AFTER preemption
    #    claimed the orphan and started killing it. Stop must wait for the
    #    orphan's retirement to finish so an immediate follow-up acquire with
    #    timeout=0 succeeds, and the orphan worker is only killed once.
    kill_gate1 = threading.Event()
    orphan_w1 = _StreamWorker(serial=1, kill_gate=kill_gate1)
    next_w1 = _StreamWorker(serial=2)
    q1 = [orphan_w1, next_w1]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q1.pop(0))
    pool1 = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool1)

    conv_id1 = uuid.uuid4()
    orphan_lease1 = pool1.acquire_lease()
    orphan_done1 = _TrackedEvent()
    orphan_slot1 = router._Slot(
        key=f"user-1:{conv_id1}",
        worker=orphan_lease1.worker,
        lease=orphan_lease1,
        pool=pool1,
        user_id="user-1",
        conversation_id=conv_id1,
        analytics_id="a1",
        question="old-1",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        release_done=orphan_done1,
    )
    router._active_slots[orphan_slot1.key] = orphan_slot1

    preempt_task1 = asyncio.create_task(
        router.chat_completions(
            router.ChatRequest(question="new-1", conversation_id=conv_id1),
            _DummyRequest(),  # type: ignore[arg-type]
        )
    )
    cancel_task1: asyncio.Task[dict[str, bool]] | None = None
    try:
        assert await asyncio.to_thread(orphan_w1.kill_started.wait, 2.0)
        assert orphan_slot1.released.is_set()
        assert not orphan_done1.is_set()

        cancel_task1 = asyncio.create_task(
            router.chat_cancel(conv_id1, _DummyRequest())  # type: ignore[arg-type]
        )
        await _await_orphan_wait_entered(orphan_done1, cancel_task1)
        assert pool1.active_count == 1
        assert orphan_w1.kill_calls == 1

        kill_gate1.set()
        cancel_res1 = await asyncio.wait_for(cancel_task1, timeout=2.0)
        assert cancel_res1 == {"cancelled": True}

        # Single pool slot must ALREADY be free immediately after Stop returns.
        assert orphan_w1.kill_calls == 1
        assert orphan_w1.is_alive() is False
        assert pool1.active_count == 0
        immediate_lease = pool1.acquire_lease(timeout=0.0)
        assert immediate_lease.worker is next_w1
        pool1.return_alive(immediate_lease)

        resp1 = await asyncio.wait_for(preempt_task1, timeout=2.0)
        assert resp1.status_code == 200
        assert [c async for c in resp1.body_iterator] == ["data: [DONE]\n\n"]
        assert router._active_slots == {}
    finally:
        kill_gate1.set()
        if cancel_task1 is not None and not cancel_task1.done():
            cancel_task1.cancel()
            try:
                await cancel_task1
            except BaseException:
                pass
        if not preempt_task1.done():
            preempt_task1.cancel()
            try:
                await preempt_task1
            except BaseException:
                pass
        pool1.shutdown()
        router._active_slots.clear()

    # 2) Cross-pool preemption when _cleanup_executor falls back to the
    #    single-threaded _fallback_cleanup_worker: Stop must wait for the
    #    prior-pool orphan retirement without deadlocking or double-retiring.
    kill_gate2 = threading.Event()
    orphan_w2 = _StreamWorker(serial=10, kill_gate=kill_gate2)
    next_w2 = _StreamWorker(serial=11)
    q2 = [orphan_w2, next_w2]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q2.pop(0))
    old_pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    new_pool = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: new_pool)

    class _FailingCleanupExec:
        def submit(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("cleanup executor unavailable")

    orig_cleanup_executor = router._cleanup_executor
    monkeypatch.setattr(router, "_cleanup_executor", _FailingCleanupExec())

    conv_id2 = uuid.uuid4()
    orphan_lease2 = old_pool.acquire_lease()
    orphan_done2 = _TrackedEvent()
    orphan_slot2 = router._Slot(
        key=f"user-1:{conv_id2}",
        worker=orphan_lease2.worker,
        lease=orphan_lease2,
        pool=old_pool,
        user_id="user-1",
        conversation_id=conv_id2,
        analytics_id="a2",
        question="old-2",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        release_done=orphan_done2,
    )
    router._active_slots[orphan_slot2.key] = orphan_slot2

    preempt_task2 = asyncio.create_task(
        router.chat_completions(
            router.ChatRequest(question="new-2", conversation_id=conv_id2),
            _DummyRequest(),  # type: ignore[arg-type]
        )
    )
    cancel_task2: asyncio.Task[dict[str, bool]] | None = None
    try:
        assert await asyncio.to_thread(orphan_w2.kill_started.wait, 2.0)
        assert orphan_slot2.released.is_set()
        assert not orphan_done2.is_set()

        cancel_task2 = asyncio.create_task(
            router.chat_cancel(conv_id2, _DummyRequest())  # type: ignore[arg-type]
        )
        await _await_orphan_wait_entered(orphan_done2, cancel_task2)
        assert old_pool.active_count == 1
        assert orphan_w2.kill_calls == 1

        kill_gate2.set()
        cancel_res2 = await asyncio.wait_for(cancel_task2, timeout=2.0)
        assert cancel_res2 == {"cancelled": True}
        assert orphan_w2.kill_calls == 1
        assert orphan_w2.is_alive() is False
        assert old_pool.active_count == 0
        assert new_pool.active_count == 0

        resp2 = await asyncio.wait_for(preempt_task2, timeout=2.0)
        assert resp2.status_code == 200
        assert [c async for c in resp2.body_iterator] == ["data: [DONE]\n\n"]
        assert router._active_slots == {}
    finally:
        kill_gate2.set()
        if cancel_task2 is not None and not cancel_task2.done():
            cancel_task2.cancel()
            try:
                await cancel_task2
            except BaseException:
                pass
        if not preempt_task2.done():
            preempt_task2.cancel()
            try:
                await preempt_task2
            except BaseException:
                pass
        monkeypatch.setattr(router, "_cleanup_executor", orig_cleanup_executor)
        old_pool.shutdown()
        new_pool.shutdown()
        router._active_slots.clear()

    # 3) Concurrent double-Stop while preemption is retiring the orphan:
    #    neither Stop may return early, and the orphan worker is only killed once.
    kill_gate3 = threading.Event()
    orphan_w3 = _StreamWorker(serial=20, kill_gate=kill_gate3)
    next_w3 = _StreamWorker(serial=21)
    q3 = [orphan_w3, next_w3]
    monkeypatch.setattr(worker_module, "PrewarmedWorker", lambda: q3.pop(0))
    pool3 = WarmPool(max_workers=1, acquire_timeout=0.0)
    monkeypatch.setattr(router, "get_pool", lambda: pool3)

    conv_id3 = uuid.uuid4()
    orphan_lease3 = pool3.acquire_lease()
    both_waiting = threading.Event()

    class _CountingEvent(_TrackedEvent):
        def wait(self, timeout: float | None = None) -> bool:
            self.wait_count += 1
            self.wait_entered.set()
            if self.wait_count >= 2:
                both_waiting.set()
            return threading.Event.wait(self, timeout=timeout)

    orphan_done3 = _CountingEvent()
    orphan_slot3 = router._Slot(
        key=f"user-1:{conv_id3}",
        worker=orphan_lease3.worker,
        lease=orphan_lease3,
        pool=pool3,
        user_id="user-1",
        conversation_id=conv_id3,
        analytics_id="a3",
        question="old-3",
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
        release_done=orphan_done3,
    )
    router._active_slots[orphan_slot3.key] = orphan_slot3

    preempt_task3 = asyncio.create_task(
        router.chat_completions(
            router.ChatRequest(question="new-3", conversation_id=conv_id3),
            _DummyRequest(),  # type: ignore[arg-type]
        )
    )
    cancel_task3a: asyncio.Task[dict[str, bool]] | None = None
    cancel_task3b: asyncio.Task[dict[str, bool]] | None = None
    pending_release_gate = threading.Event()
    real_release = router._release
    try:
        assert await asyncio.to_thread(orphan_w3.kill_started.wait, 2.0)
        pending_slot3 = router._active_slots[orphan_slot3.key]
        assert pending_slot3 is not orphan_slot3

        def gated_release(slot_arg: router._Slot) -> None:
            if slot_arg is pending_slot3:
                pending_release_gate.wait(timeout=2.0)
            real_release(slot_arg)

        monkeypatch.setattr(router, "_release", gated_release)

        # Create both Stop tasks back-to-back before yielding so both enter
        # chat_cancel while pending_slot3 is still in _active_slots (before
        # preempt_task3's wake callback removes it and while gated_release
        # holds _release(pending_slot3)). Both must wait on orphan_done3.
        cancel_task3a = asyncio.create_task(
            router.chat_cancel(conv_id3, _DummyRequest())  # type: ignore[arg-type]
        )
        cancel_task3b = asyncio.create_task(
            router.chat_cancel(conv_id3, _DummyRequest())  # type: ignore[arg-type]
        )
        both_wait_task = asyncio.create_task(asyncio.to_thread(both_waiting.wait, 2.0))
        try:
            done, _ = await asyncio.wait(
                {both_wait_task, cancel_task3a, cancel_task3b},
                timeout=2.0,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task3a in done or cancel_task3b in done:
                both_waiting.set()
                raise AssertionError(
                    "a concurrent chat_cancel returned before orphan retirement completed"
                )
            assert both_wait_task in done and both_wait_task.result() is True
        finally:
            both_waiting.set()
            if not both_wait_task.done():
                await both_wait_task
        pending_release_gate.set()
        await asyncio.sleep(0)
        assert not cancel_task3a.done()
        assert not cancel_task3b.done()

        kill_gate3.set()
        res3a, res3b = await asyncio.wait_for(
            asyncio.gather(cancel_task3a, cancel_task3b), timeout=2.0
        )
        assert res3a == {"cancelled": True}
        assert res3b == {"cancelled": True}
        assert orphan_w3.kill_calls == 1
        assert pool3.active_count == 0

        resp3 = await asyncio.wait_for(preempt_task3, timeout=2.0)
        assert [c async for c in resp3.body_iterator] == ["data: [DONE]\n\n"]
        assert router._active_slots == {}
    finally:
        pending_release_gate.set()
        kill_gate3.set()
        monkeypatch.setattr(router, "_release", real_release)
        for t in (cancel_task3a, cancel_task3b, preempt_task3):
            if t is not None and not t.done():
                t.cancel()
                try:
                    await t
                except BaseException:
                    pass
        pool3.shutdown()
        router._active_slots.clear()
