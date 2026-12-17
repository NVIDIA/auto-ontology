# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authentication and fail-closed tests for the ingestion service HTTP API."""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from auto_ontology.ingestion_service import auth as auth_mod
from auto_ontology.ingestion_service import router as router_mod
from auto_ontology.ingestion_service.auth import (
    INGESTION_AUTH_TOKEN_ENV,
    build_ingestion_auth_headers,
    get_ingestion_auth_token,
)

VALID_TOKEN = "Test-Ingestion-Secret-Token_0123456789+/="

OPERATIONAL_ENDPOINTS: list[tuple[str, str, dict[str, Any], int]] = [
    ("POST", "/ingest", {"json": {"database": "sales"}}, 202),
    ("POST", "/ingest/delete", {"params": {"database_name": "sales"}}, 202),
    ("POST", "/semantic/reset", {}, 202),
    ("POST", "/semantic/reset", {"params": {"database_name": "sales"}}, 202),
    ("POST", "/semantic/compile", {}, 202),
    ("POST", "/semantic/stop", {}, 202),
    ("POST", "/conversations/graph/build", {}, 202),
    ("GET", "/semantic/status", {}, 200),
]


class _FakeSemanticScheduler:
    def __init__(self) -> None:
        self.running = True
        self.events: list[str] = []

    def start(self) -> bool:
        self.events.append("start")
        return False

    def trigger(self) -> None:
        self.events.append("trigger")

    def abort(self) -> None:
        self.events.append("abort")


class _FakeGraphScheduler:
    def __init__(self) -> None:
        self.events: list[str] = []

    def start(self) -> bool:
        self.events.append("start")
        return False

    def trigger(self) -> None:
        self.events.append("trigger")


@pytest.fixture
def ingestion_client(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[TestClient, dict[str, Any]]:
    """Build a FastAPI app mounting the ingestion router with stubbed handlers."""
    app = FastAPI()
    app.include_router(router_mod.router)

    sem_scheduler = _FakeSemanticScheduler()
    graph_scheduler = _FakeGraphScheduler()
    app.state.semantic_scheduler = sem_scheduler
    app.state.conversation_graph_scheduler = graph_scheduler

    calls: dict[str, Any] = {
        "ingest": [],
        "delete": [],
        "reset": [],
        "semantic_scheduler": sem_scheduler,
        "graph_scheduler": graph_scheduler,
    }

    monkeypatch.setattr(
        router_mod, "trigger_ingest", lambda conn: calls["ingest"].append(conn)
    )
    monkeypatch.setattr(
        router_mod, "trigger_delete_ingest", lambda db: calls["delete"].append(db)
    )
    monkeypatch.setattr(
        router_mod,
        "trigger_reset_semantic",
        lambda sched, db=None: calls["reset"].append((sched, db)),
    )
    monkeypatch.setattr(
        router_mod, "get_last_successful_run", lambda: "2026-01-01T00:00:00Z"
    )
    monkeypatch.setattr(router_mod, "get_last_failure_if_most_recent", lambda: None)
    monkeypatch.setattr(router_mod, "check_store", lambda: {"status": "ok"})
    monkeypatch.setattr(
        router_mod, "check_schema", lambda: {"status": "ok", "revision": "head"}
    )

    return TestClient(app), calls


def _assert_no_handlers_ran(calls: dict[str, Any]) -> None:
    assert calls["ingest"] == []
    assert calls["delete"] == []
    assert calls["reset"] == []
    assert calls["semantic_scheduler"].events == []
    assert calls["graph_scheduler"].events == []


# --------------------------------------------------------------------------
# Token parsing & header helpers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_value",
    [
        None,
        "",
        " ",
        "   \t\r\n  ",
        "token with space",
        "token\twith\ttab",
        "token\nwith-newline",
        "token\r\nX-Injected: yes",
        "token\x01ctrl",
        "token\x07bel",
        "token\x7fdel",
        "tokén-non-ascii",
    ],
)
def test_invalid_or_blank_env_tokens_fail_closed(
    monkeypatch: pytest.MonkeyPatch, raw_value: str | None
) -> None:
    if raw_value is None:
        monkeypatch.delenv(INGESTION_AUTH_TOKEN_ENV, raising=False)
    else:
        monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, raw_value)

    assert get_ingestion_auth_token() is None
    assert build_ingestion_auth_headers() == {}


def test_valid_token_strips_surrounding_whitespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, f"  {VALID_TOKEN}\n")
    assert get_ingestion_auth_token() == VALID_TOKEN
    assert build_ingestion_auth_headers() == {"Authorization": f"Bearer {VALID_TOKEN}"}


# --------------------------------------------------------------------------
# Route inventory invariant
# --------------------------------------------------------------------------


def _iter_api_routes(
    routes: list[Any], inherited_deps: tuple[Any, ...] = ()
) -> list[tuple[str, set[str], set[Any]]]:
    """Walk FastAPI routes across both flat (<0.160) and nested (_IncludedRouter) trees."""
    discovered: list[tuple[str, set[str], set[Any]]] = []
    for route in routes:
        if isinstance(route, APIRoute):
            dep_calls = set(inherited_deps) | {
                dep.call for dep in route.dependant.dependencies
            }
            discovered.append((route.path, set(route.methods or ()), dep_calls))
        elif hasattr(route, "original_router"):
            include_ctx = getattr(route, "include_context", None)
            ctx_deps = tuple(
                dep.dependency for dep in getattr(include_ctx, "dependencies", ()) or ()
            )
            sub_deps = tuple(
                dep.dependency
                for dep in getattr(route.original_router, "dependencies", ()) or ()
            )
            discovered.extend(
                _iter_api_routes(
                    route.original_router.routes,
                    inherited_deps + ctx_deps + sub_deps,
                )
            )
    return discovered


def test_every_non_health_route_requires_ingestion_auth() -> None:
    """Guard against new operational routes being mounted without auth."""
    app = FastAPI()
    app.include_router(router_mod.router)

    unauthenticated_paths: set[str] = set()
    authenticated_paths: set[str] = set()

    for path, _methods, dep_calls in _iter_api_routes(app.routes):
        if auth_mod.require_ingestion_auth in dep_calls:
            authenticated_paths.add(path)
        else:
            unauthenticated_paths.add(path)

    assert unauthenticated_paths == {"/health", "/health/live"}
    assert authenticated_paths == {
        "/ingest",
        "/ingest/delete",
        "/semantic/reset",
        "/semantic/compile",
        "/semantic/status",
        "/conversations/graph/build",
        "/semantic/stop",
    }


# --------------------------------------------------------------------------
# Fail-closed when unconfigured or blank
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path", "kwargs", "_ok_status"), OPERATIONAL_ENDPOINTS
)
def test_unconfigured_token_rejects_every_operational_route(
    monkeypatch: pytest.MonkeyPatch,
    ingestion_client: tuple[TestClient, dict[str, Any]],
    method: str,
    path: str,
    kwargs: dict[str, Any],
    _ok_status: int,
) -> None:
    monkeypatch.delenv(INGESTION_AUTH_TOKEN_ENV, raising=False)
    client, calls = ingestion_client

    response = client.request(method, path, **kwargs)

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Ingestion service authentication is not configured"
    )
    _assert_no_handlers_ran(calls)


@pytest.mark.parametrize("blank_secret", ["", "   ", "\t\n"])
@pytest.mark.parametrize(
    ("method", "path", "kwargs", "_ok_status"), OPERATIONAL_ENDPOINTS
)
def test_whitespace_secret_fails_closed_even_with_matching_header(
    monkeypatch: pytest.MonkeyPatch,
    ingestion_client: tuple[TestClient, dict[str, Any]],
    blank_secret: str,
    method: str,
    path: str,
    kwargs: dict[str, Any],
    _ok_status: int,
) -> None:
    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, blank_secret)
    client, calls = ingestion_client

    header_val = f"Bearer {blank_secret.strip()}"
    response = client.request(
        method, path, headers={"Authorization": header_val}, **kwargs
    )

    assert response.status_code == 503
    _assert_no_handlers_ran(calls)


# --------------------------------------------------------------------------
# Configured token: missing / malformed / wrong headers -> 401
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path", "kwargs", "_ok_status"), OPERATIONAL_ENDPOINTS
)
def test_missing_authorization_header_returns_401(
    monkeypatch: pytest.MonkeyPatch,
    ingestion_client: tuple[TestClient, dict[str, Any]],
    method: str,
    path: str,
    kwargs: dict[str, Any],
    _ok_status: int,
) -> None:
    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, VALID_TOKEN)
    client, calls = ingestion_client

    response = client.request(method, path, **kwargs)

    assert response.status_code == 401
    assert response.headers.get("www-authenticate") == "Bearer"
    _assert_no_handlers_ran(calls)


@pytest.mark.parametrize(
    "bad_header",
    [
        "",
        "   ",
        "Bearer",
        "Bearer ",
        "Bearer    ",
        f"Bearer  {VALID_TOKEN}",
        f"Bearer {VALID_TOKEN} ",
        f"Bearer \t{VALID_TOKEN}",
        f"Bearer {VALID_TOKEN}\t",
        f" Bearer {VALID_TOKEN}",
        f"Basic {VALID_TOKEN}",
        f"Token {VALID_TOKEN}",
        VALID_TOKEN,
        f"Bearer {VALID_TOKEN[:-1]}",
        f"Bearer {VALID_TOKEN}x",
        f"Bearer {VALID_TOKEN.lower()}",
        "Bearer wrong-token",
    ],
)
@pytest.mark.parametrize(
    ("method", "path", "kwargs", "_ok_status"), OPERATIONAL_ENDPOINTS
)
def test_adversarial_authorization_headers_return_401(
    monkeypatch: pytest.MonkeyPatch,
    ingestion_client: tuple[TestClient, dict[str, Any]],
    bad_header: str,
    method: str,
    path: str,
    kwargs: dict[str, Any],
    _ok_status: int,
) -> None:
    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, VALID_TOKEN)
    client, calls = ingestion_client

    response = client.request(
        method, path, headers={"Authorization": bad_header}, **kwargs
    )

    assert response.status_code == 401
    assert response.headers.get("www-authenticate") == "Bearer"
    _assert_no_handlers_ran(calls)


def test_non_ascii_authorization_header_returns_401_not_500(
    monkeypatch: pytest.MonkeyPatch,
    ingestion_client: tuple[TestClient, dict[str, Any]],
) -> None:
    """Latin-1 bytes in Authorization must not crash hmac.compare_digest."""
    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, VALID_TOKEN)
    client, calls = ingestion_client

    # Send raw ASGI request containing a Latin-1 non-ASCII byte (0xe9 = 'é')
    async def _send() -> httpx.Response:
        transport = httpx.ASGITransport(app=client.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as async_client:
            return await async_client.post(
                "/semantic/reset",
                headers=[(b"authorization", b"Bearer secret-\xe9")],
            )

    response = asyncio.run(_send())
    assert response.status_code == 401
    _assert_no_handlers_ran(calls)


@pytest.mark.parametrize(
    "header_pairs",
    [
        [
            (b"authorization", f"Bearer {VALID_TOKEN}".encode("ascii")),
            (b"authorization", b"Bearer wrong"),
        ],
        [
            (b"authorization", b"Bearer wrong"),
            (b"authorization", f"Bearer {VALID_TOKEN}".encode("ascii")),
        ],
        [
            (b"authorization", f"Bearer {VALID_TOKEN}".encode("ascii")),
            (b"authorization", f"Bearer {VALID_TOKEN}".encode("ascii")),
        ],
    ],
)
def test_duplicate_authorization_headers_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    ingestion_client: tuple[TestClient, dict[str, Any]],
    header_pairs: list[tuple[bytes, bytes]],
) -> None:
    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, VALID_TOKEN)
    client, calls = ingestion_client

    async def _send() -> httpx.Response:
        transport = httpx.ASGITransport(app=client.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as async_client:
            return await async_client.post("/semantic/reset", headers=header_pairs)

    response = asyncio.run(_send())
    assert response.status_code == 401
    _assert_no_handlers_ran(calls)


def test_auth_runs_before_missing_parameter_validation(
    monkeypatch: pytest.MonkeyPatch,
    ingestion_client: tuple[TestClient, dict[str, Any]],
) -> None:
    """Unauthenticated callers without required body/params get 401, not 422."""
    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, VALID_TOKEN)
    client, calls = ingestion_client

    assert client.post("/ingest").status_code == 401
    assert client.post("/ingest/delete").status_code == 401
    _assert_no_handlers_ran(calls)


# --------------------------------------------------------------------------
# Valid token -> succeeds on every operational endpoint
# --------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["Bearer", "bearer"])
@pytest.mark.parametrize(
    ("method", "path", "kwargs", "ok_status"), OPERATIONAL_ENDPOINTS
)
def test_valid_bearer_token_succeeds_on_every_operational_route(
    monkeypatch: pytest.MonkeyPatch,
    ingestion_client: tuple[TestClient, dict[str, Any]],
    scheme: str,
    method: str,
    path: str,
    kwargs: dict[str, Any],
    ok_status: int,
) -> None:
    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, VALID_TOKEN)
    client, _calls = ingestion_client

    response = client.request(
        method, path, headers={"Authorization": f"{scheme} {VALID_TOKEN}"}, **kwargs
    )

    assert response.status_code == ok_status


def test_valid_token_invokes_expected_handlers(
    monkeypatch: pytest.MonkeyPatch,
    ingestion_client: tuple[TestClient, dict[str, Any]],
) -> None:
    monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, VALID_TOKEN)
    client, calls = ingestion_client
    headers = {"Authorization": f"Bearer {VALID_TOKEN}"}

    assert (
        client.post("/ingest", json={"database": "sales"}, headers=headers).status_code
        == 202
    )
    assert (
        client.post(
            "/ingest/delete", params={"database_name": "sales"}, headers=headers
        ).status_code
        == 202
    )
    assert client.post("/semantic/reset", headers=headers).status_code == 202
    assert client.post("/semantic/compile", headers=headers).status_code == 202
    assert client.post("/semantic/stop", headers=headers).status_code == 202
    assert client.post("/conversations/graph/build", headers=headers).status_code == 202
    status_resp = client.get("/semantic/status", headers=headers)
    assert status_resp.status_code == 200
    assert status_resp.json() == {
        "running": True,
        "last_success_at": "2026-01-01T00:00:00Z",
        "last_failure_at": None,
    }

    assert calls["ingest"] == [{"database": "sales"}]
    assert calls["delete"] == ["sales"]
    assert calls["reset"] == [(calls["semantic_scheduler"], None)]
    assert calls["semantic_scheduler"].events == ["start", "trigger", "abort"]
    assert calls["graph_scheduler"].events == ["start", "trigger"]


# --------------------------------------------------------------------------
# Health probes stay accessible without credentials and leak no secret
# --------------------------------------------------------------------------


@pytest.mark.parametrize("token_value", [None, VALID_TOKEN])
def test_health_probes_remain_unauthenticated_and_do_not_leak_token(
    monkeypatch: pytest.MonkeyPatch,
    ingestion_client: tuple[TestClient, dict[str, Any]],
    token_value: str | None,
) -> None:
    if token_value is None:
        monkeypatch.delenv(INGESTION_AUTH_TOKEN_ENV, raising=False)
    else:
        monkeypatch.setenv(INGESTION_AUTH_TOKEN_ENV, token_value)
    client, _calls = ingestion_client

    live = client.get("/health/live")
    ready = client.get("/health")

    assert live.status_code == 200
    assert live.json() == {"status": "ok"}
    assert ready.status_code == 200
    assert ready.json()["status"] == "ok"
    assert VALID_TOKEN not in live.text
    assert VALID_TOKEN not in ready.text
    assert VALID_TOKEN not in str(live.headers)
    assert VALID_TOKEN not in str(ready.headers)


# --------------------------------------------------------------------------
# Startup lifespan warning when token is unconfigured
# --------------------------------------------------------------------------


def test_lifespan_warns_when_auth_token_is_not_configured(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from auto_ontology.ingestion_service import __main__ as main_mod

    monkeypatch.delenv(INGESTION_AUTH_TOKEN_ENV, raising=False)
    monkeypatch.setattr(main_mod, "require_current_schema", lambda: None)
    monkeypatch.setattr(main_mod, "is_flag_enabled", lambda _key: False)

    fake_scheduler = MagicMock()
    fake_scheduler.start.return_value = True

    async def _noop_stop() -> None:
        return None

    fake_scheduler.stop = _noop_stop
    monkeypatch.setattr(
        main_mod, "DataScheduler", lambda on_finished=None: fake_scheduler
    )
    monkeypatch.setattr(
        main_mod, "SemanticScheduler", lambda depends_on=None: fake_scheduler
    )
    monkeypatch.setattr(main_mod, "ConversationGraphScheduler", lambda: fake_scheduler)
    monkeypatch.setattr(
        main_mod,
        "AppChatMemoryScheduler",
        lambda on_remembered=None: fake_scheduler,
    )
    monkeypatch.setattr(main_mod, "dispose_engine", lambda: None)

    async def _enter_exit() -> None:
        app = FastAPI()
        async with main_mod.lifespan(app):
            pass

    with caplog.at_level(logging.WARNING):
        asyncio.run(_enter_exit())

    assert INGESTION_AUTH_TOKEN_ENV in caplog.text
    assert "HTTP 503" in caplog.text
