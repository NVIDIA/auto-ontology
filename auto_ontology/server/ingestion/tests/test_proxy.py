# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for authenticated backend-to-ingestion HTTP proxy calls."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.ingestion_service import router as ingestion_router_mod
from auto_ontology.ingestion_service.auth import INGESTION_AUTH_TOKEN_ENV
from auto_ontology.server.ingestion import proxy as proxy_mod

SECRET_TOKEN = "proxy-shared-secret-token-987654"


class _FakeSemanticScheduler:
    def __init__(self) -> None:
        self.running = True
        self.events: list[str] = []

    def start(self) -> bool:
        self.events.append("start")
        return False

    def trigger(self) -> None:
        self.events.append("trigger")


class _FakeGraphScheduler:
    def __init__(self) -> None:
        self.events: list[str] = []

    def start(self) -> bool:
        self.events.append("start")
        return False

    def trigger(self) -> None:
        self.events.append("trigger")


def _build_ingestion_app(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[TestClient, dict[str, Any]]:
    app = FastAPI()
    app.include_router(ingestion_router_mod.router)
    sem_sched = _FakeSemanticScheduler()
    graph_sched = _FakeGraphScheduler()
    app.state.semantic_scheduler = sem_sched
    app.state.conversation_graph_scheduler = graph_sched

    calls: dict[str, Any] = {
        "ingest": [],
        "delete": [],
        "reset": [],
        "semantic_scheduler": sem_sched,
        "graph_scheduler": graph_sched,
    }
    monkeypatch.setattr(
        ingestion_router_mod,
        "trigger_ingest",
        lambda conn: calls["ingest"].append(conn),
    )
    monkeypatch.setattr(
        ingestion_router_mod,
        "trigger_delete_ingest",
        lambda db: calls["delete"].append(db),
    )
    monkeypatch.setattr(
        ingestion_router_mod,
        "trigger_reset_semantic",
        lambda sched, db=None: calls["reset"].append(db),
    )
    monkeypatch.setattr(ingestion_router_mod, "get_last_successful_run", lambda: None)
    monkeypatch.setattr(
        ingestion_router_mod, "get_last_failure_if_most_recent", lambda: None
    )
    return TestClient(app), calls


def _wire_proxy_to_testclient(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> list[dict[str, Any]]:
    """Route proxy ``httpx.post``/``httpx.get`` calls into the ASGI TestClient.

    Wraps Starlette's response in a real ``httpx.Response`` so
    ``raise_for_status()`` raises ``httpx.HTTPStatusError`` identically to
    production even when ``TestClient`` uses ``httpx2`` internally.
    """
    recorded: list[dict[str, Any]] = []

    def _to_httpx_response(method: str, url: str, resp: Any) -> httpx.Response:
        return httpx.Response(
            status_code=resp.status_code,
            headers=dict(resp.headers),
            content=resp.content,
            request=httpx.Request(method, url),
        )

    def _post(url: str, **kwargs: Any) -> httpx.Response:
        path = httpx.URL(url).path
        recorded.append({"method": "POST", "path": path, **kwargs})
        resp = client.post(
            path,
            params=kwargs.get("params"),
            json=kwargs.get("json"),
            headers=kwargs.get("headers"),
        )
        return _to_httpx_response("POST", url, resp)

    def _get(url: str, **kwargs: Any) -> httpx.Response:
        path = httpx.URL(url).path
        recorded.append({"method": "GET", "path": path, **kwargs})
        resp = client.get(
            path,
            params=kwargs.get("params"),
            headers=kwargs.get("headers"),
        )
        return _to_httpx_response("GET", url, resp)

    monkeypatch.setattr(proxy_mod.httpx, "post", _post)
    monkeypatch.setattr(proxy_mod.httpx, "get", _get)
    return recorded


def test_proxy_forwards_bearer_token_to_every_ingestion_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, SECRET_TOKEN)
    client, calls = _build_ingestion_app(monkeypatch)
    recorded = _wire_proxy_to_testclient(monkeypatch, client)

    proxy_mod.trigger_ingest({"database": "sales"})
    proxy_mod.trigger_reset("sales")
    proxy_mod.trigger_semantic_reset("sales")
    proxy_mod.trigger_semantic_reset()
    proxy_mod.trigger_semantic_compile()
    proxy_mod._post_conversation_graph_build()
    assert proxy_mod.is_semantic_compilation_running() is True

    expected_header = {"Authorization": f"Bearer {SECRET_TOKEN}"}
    assert [r["path"] for r in recorded] == [
        "/ingest",
        "/ingest/delete",
        "/semantic/reset",
        "/semantic/reset",
        "/semantic/compile",
        "/conversations/graph/build",
        "/semantic/status",
    ]
    assert all(r["headers"] == expected_header for r in recorded)

    assert calls["ingest"] == [{"database": "sales"}]
    assert calls["delete"] == ["sales"]
    assert calls["reset"] == ["sales", None]
    assert calls["semantic_scheduler"].events == ["start", "trigger"]
    assert calls["graph_scheduler"].events == ["start", "trigger"]


def test_proxy_surfaces_401_auth_failure_without_leaking_token(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When backend and ingestion disagree on the token, handlers do not run
    and the proxy logs an actionable error without exposing the secret."""
    client, calls = _build_ingestion_app(monkeypatch)
    _wire_proxy_to_testclient(monkeypatch, client)

    # Server expects SECRET_TOKEN, but proxy sends a different token.
    wrong_token = "wrong-backend-token-do-not-log"
    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, SECRET_TOKEN)
    monkeypatch.setattr(
        proxy_mod,
        "build_ingestion_auth_headers",
        lambda: {"Authorization": f"Bearer {wrong_token}"},
    )

    with caplog.at_level(logging.WARNING):
        proxy_mod.trigger_ingest({"database": "sales"})
        proxy_mod.trigger_reset("sales")
        proxy_mod.trigger_semantic_reset("sales")
        proxy_mod.trigger_semantic_compile()
        proxy_mod._post_conversation_graph_build()
        running = proxy_mod.is_semantic_compilation_running()

    assert running is False
    assert calls["ingest"] == []
    assert calls["delete"] == []
    assert calls["reset"] == []
    assert calls["semantic_scheduler"].events == []
    assert calls["graph_scheduler"].events == []

    assert "HTTP 401" in caplog.text
    assert INGESTION_AUTH_TOKEN_ENV in caplog.text
    assert SECRET_TOKEN not in caplog.text
    assert wrong_token not in caplog.text


def test_proxy_omits_auth_header_and_surfaces_503_when_token_unset(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv(INGESTION_AUTH_TOKEN_ENV, raising=False)
    client, calls = _build_ingestion_app(monkeypatch)
    recorded = _wire_proxy_to_testclient(monkeypatch, client)

    with caplog.at_level(logging.WARNING):
        proxy_mod.trigger_semantic_reset()
        running = proxy_mod.is_semantic_compilation_running()

    assert running is False
    assert all(r["headers"] == {} for r in recorded)
    assert calls["reset"] == []
    assert "HTTP 503" in caplog.text
    assert INGESTION_AUTH_TOKEN_ENV in caplog.text


def test_proxy_warns_once_on_non_loopback_http_with_bearer_token(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Credential-bearing non-loopback HTTP hops warn once without breaking or leaking."""
    client, _calls = _build_ingestion_app(monkeypatch)
    _wire_proxy_to_testclient(monkeypatch, client)

    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, SECRET_TOKEN)
    monkeypatch.setenv(
        "INGESTION_SERVICE_URL",
        "http://user:secretpass@ingestion-service:3002",
    )
    monkeypatch.setattr(proxy_mod, "_warned_insecure_origins", set(), raising=False)

    with caplog.at_level(logging.WARNING, logger=proxy_mod.logger.name):
        proxy_mod.trigger_semantic_compile()
        proxy_mod.trigger_semantic_reset("sales")

    transport_warnings = [
        rec.getMessage()
        for rec in caplog.records
        if "HTTPS" in rec.getMessage() or "mTLS" in rec.getMessage()
    ]
    assert len(transport_warnings) == 1
    assert "ingestion-service:3002" in transport_warnings[0]
    assert "mTLS" in transport_warnings[0]
    assert "HTTPS" in transport_warnings[0]
    assert SECRET_TOKEN not in caplog.text
    assert "secretpass" not in caplog.text


@pytest.mark.parametrize(
    "url",
    [
        "https://ingestion-service:3002",
        "http://localhost:3002",
        "http://127.0.0.1:3002",
        "http://127.0.0.2:3002",
        "http://[::1]:3002",
        "http://[::ffff:127.0.0.1]:3002",
    ],
)
def test_proxy_does_not_warn_for_https_or_loopback_hops(
    url: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, _calls = _build_ingestion_app(monkeypatch)
    _wire_proxy_to_testclient(monkeypatch, client)

    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, SECRET_TOKEN)
    monkeypatch.setenv("INGESTION_SERVICE_URL", url)
    monkeypatch.setattr(proxy_mod, "_warned_insecure_origins", set(), raising=False)

    with caplog.at_level(logging.WARNING, logger=proxy_mod.logger.name):
        proxy_mod.trigger_semantic_compile()

    assert not [
        rec.getMessage()
        for rec in caplog.records
        if "HTTPS" in rec.getMessage() or "mTLS" in rec.getMessage()
    ]


def test_proxy_does_not_warn_on_non_loopback_http_when_token_unset(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    client, _calls = _build_ingestion_app(monkeypatch)
    _wire_proxy_to_testclient(monkeypatch, client)

    monkeypatch.delenv(INGESTION_AUTH_TOKEN_ENV, raising=False)
    monkeypatch.setenv("INGESTION_SERVICE_URL", "http://ingestion-service:3002")
    monkeypatch.setattr(proxy_mod, "_warned_insecure_origins", set(), raising=False)

    with caplog.at_level(logging.WARNING, logger=proxy_mod.logger.name):
        proxy_mod.trigger_semantic_compile()

    assert not [
        rec.getMessage()
        for rec in caplog.records
        if "HTTPS" in rec.getMessage() or "mTLS" in rec.getMessage()
    ]


def test_proxy_insecure_transport_warning_handles_ipv6_and_malformed_port(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Non-loopback IPv6 and malformed ports log safely without raising."""
    monkeypatch.setattr(proxy_mod, "_warned_insecure_origins", set(), raising=False)
    headers = {"Authorization": f"Bearer {SECRET_TOKEN}"}

    with caplog.at_level(logging.WARNING, logger=proxy_mod.logger.name):
        proxy_mod._warn_if_insecure_transport(
            "http://[2001:db8::1]:3002/ingest", headers
        )
        proxy_mod._warn_if_insecure_transport(
            "http://ingestion-service:notaport/ingest", headers
        )

    messages = [rec.getMessage() for rec in caplog.records]
    assert any("[2001:db8::1]:3002" in msg for msg in messages)
    assert any("ingestion-service" in msg for msg in messages)
    assert SECRET_TOKEN not in caplog.text
