# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import threading
from collections.abc import Callable, Coroutine
from typing import Any

import httpx
import pytest

from auto_ontology.semantic import embed_transport as transport
from auto_ontology.utils.embedding import EmbedParams

_PARAMS = EmbedParams("test", "https://embedding.invalid/v1")


def _use_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], Coroutine[Any, Any, httpx.Response]],
) -> None:
    class TestClient(httpx.AsyncClient):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(transport.httpx, "AsyncClient", TestClient)


def _ok() -> httpx.Response:
    return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5]}]})


def test_read_timeout_retried_once_and_logged_without_status(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        trace = request.extensions["trace"]
        await trace("connection.connect_tcp.started", {})
        await trace("connection.connect_tcp.complete", {})
        await trace("http11.send_request_body.complete", {})
        if attempts == 1:
            raise httpx.ReadTimeout("idle gateway", request=request)
        return _ok()

    _use_transport(monkeypatch, handler)
    monkeypatch.setattr(transport, "_retry_delay", lambda *_args: 0)
    with caplog.at_level(logging.INFO, logger=transport.__name__):
        vectors = transport.embed_compiler_batch(["column"], _PARAMS, batch_id="test")

    assert vectors == [[0.5]]
    assert attempts == 2
    assert "attempt=1 outcome=read_timeout status=None" in caplog.text
    assert "attempt=2 outcome=success status=200" in caplog.text
    assert "queue_ms=" in caplog.text
    assert "connect_ms=" in caplog.text
    assert "response_ms=" in caplog.text


def test_deadline_cancels_a_stalled_request_before_returning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cancelled = False

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal cancelled
        try:
            await asyncio.Event().wait()
        finally:
            cancelled = True
        raise AssertionError("the request should have been cancelled")

    _use_transport(monkeypatch, handler)
    with pytest.raises(transport.EmbeddingDeadlineExceeded):
        transport.embed_compiler_batch(
            ["column"], _PARAMS, batch_id="test", budget_s=0.1
        )
    assert cancelled
    assert "outcome=deadline" in caplog.text


def test_a_stalled_resolver_does_not_hold_the_embedding_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def resolve() -> None:
        started.set()
        release.wait(2)
        finished.set()

    async def handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.get_running_loop().run_in_executor(None, resolve)
        return _ok()

    _use_transport(monkeypatch, handler)
    try:
        with pytest.raises(transport.EmbeddingDeadlineExceeded):
            transport.embed_compiler_batch(
                ["column"], _PARAMS, batch_id="dns", budget_s=0.2
            )
        assert started.is_set()
        assert not finished.is_set()
    finally:
        release.set()


def test_read_timeout_after_headers_preserves_http_status(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        await request.extensions["trace"](
            "http11.receive_response_headers.complete",
            {"return_value": (b"HTTP/1.1", 200, b"OK", [])},
        )
        raise httpx.ReadTimeout("incomplete body", request=request)

    _use_transport(monkeypatch, handler)
    monkeypatch.setattr(transport, "_ATTEMPTS", 1)
    with pytest.raises(transport.APIConnectionError):
        transport.embed_compiler_batch(["column"], _PARAMS, batch_id="partial-body")

    assert "attempt=1 outcome=read_timeout status=200" in caplog.text


@pytest.mark.parametrize(
    ("status", "headers"),
    [(503, {"Retry-After": "120"}), (409, {"retry-after-ms": "120000"})],
)
def test_queue_wait_and_retry_after_are_bounded(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    status: int,
    headers: dict[str, str],
) -> None:
    attempts = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status, headers=headers)

    _use_transport(monkeypatch, handler)
    with pytest.raises(transport.EmbeddingDeadlineExceeded):
        transport.embed_compiler_batch(
            ["column"], _PARAMS, batch_id="backoff", budget_s=1
        )
    assert attempts == 1

    slots = transport._SLOTS
    for _ in range(3):
        assert slots.acquire(blocking=False)
    try:
        with pytest.raises(transport.EmbeddingDeadlineExceeded):
            transport.embed_compiler_batch(
                ["column"], _PARAMS, batch_id="queue", budget_s=0.01
            )
    finally:
        for _ in range(3):
            slots.release()
    assert attempts == 1
    assert "outcome=queue_timeout" in caplog.text
