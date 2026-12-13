# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP and lifecycle tests for bounded ``WarmPool`` handling in ``chat/router.py``."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading
import time
from typing import Any, Generator
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from auto_ontology.server.chat import router
from auto_ontology.server.chat import worker as worker_module
from auto_ontology.server.chat.conversation_dal import ConversationAccessError
from auto_ontology.server.chat.worker import WarmPool

_USER_HEADER = "x-auto-ontology-user-id"


class _StreamWorker:
    """Controllable worker double for exercising ``/api/chat/completions`` end-to-end."""

    def __init__(
        self,
        serial: int,
        *,
        gate: threading.Event | None = None,
        events: list[dict[str, Any]] | None = None,
        submit_error: BaseException | None = None,
        events_error: BaseException | None = None,
    ) -> None:
        self.serial = serial
        self._alive = True
        self._startup_error: str | None = None
        self._gate = gate
        self._events = list(
            events
            if events is not None
            else [{"type": "result", "answer": {"response": f"ok-{serial}"}}]
        )
        self._submit_error = submit_error
        self._events_error = events_error
        self.started = threading.Event()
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

    def events(self) -> Generator[dict[str, Any] | None, None, None]:
        self.started.set()
        if self._gate is not None:
            while not self._gate.wait(timeout=0.02):
                if not self._alive:
                    return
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
        self._alive = False
        if self._gate is not None:
            self._gate.set()


@dataclass
class _PreparedStub:
    analytics_id: str
    history: list[Any]


@pytest.fixture
def chat_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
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

        # A 3rd concurrent stateless request must get 503 + Retry-After immediately
        # without spawning a 3rd worker.
        overflow = chat_client.post("/api/chat/completions", json={"question": "burst"})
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

    def release_soon() -> None:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not (
            created and created[0].started.is_set()
        ):
            time.sleep(0.01)
        time.sleep(0.05)
        gate.set()

    threading.Thread(target=release_soon, daemon=True).start()

    with ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(
            chat_client.post, "/api/chat/completions", json={"question": "first"}
        )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not (
            created and created[0].started.is_set()
        ):
            time.sleep(0.01)
        f2 = executor.submit(
            chat_client.post, "/api/chat/completions", json={"question": "second"}
        )
        r1 = f1.result(timeout=5.0)
        r2 = f2.result(timeout=5.0)

    assert r1.status_code == 200 and "[DONE]" in r1.text
    assert r2.status_code == 200 and "[DONE]" in r2.text
    assert len(created) == 1
    _wait_for_active(pool, 0)
