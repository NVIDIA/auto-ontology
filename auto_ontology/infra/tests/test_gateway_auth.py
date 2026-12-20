# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.infra.gateway_auth import (
    GATEWAY_TOKEN_HEADER,
    GatewayAuthMiddleware,
    gateway_headers,
    gateway_token,
    require_gateway_secret,
)


@pytest.fixture
def secret(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("AUTH_SECRET", "a-long-test-secret")
    return "a-long-test-secret"


@pytest.fixture
def client(secret: str) -> TestClient:
    app = FastAPI()
    app.add_middleware(GatewayAuthMiddleware, exempt_paths=("/health",))

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/data")
    def data() -> dict:
        return {"ok": True}

    @app.post("/write")
    def write() -> dict:
        return {"written": True}

    return TestClient(app)


def test_token_is_derived_not_the_secret(secret: str) -> None:
    token = gateway_token()
    assert token is not None
    assert token != secret
    assert secret not in token
    assert gateway_token() == token


def test_token_changes_with_the_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_SECRET", "one")
    first = gateway_token()
    monkeypatch.setenv("AUTH_SECRET", "two")
    assert gateway_token() != first


def test_no_secret_means_no_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTH_SECRET", raising=False)
    assert gateway_token() is None
    assert gateway_headers() == {}
    with pytest.raises(RuntimeError, match="AUTH_SECRET"):
        require_gateway_secret()


def test_blank_secret_is_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_SECRET", "   ")
    assert gateway_token() is None


def test_request_without_a_token_is_refused(client: TestClient) -> None:
    response = client.get("/data")
    assert response.status_code == 401
    assert response.json() == {"detail": "Gateway authentication required"}


def test_write_without_a_token_is_refused_even_with_a_user_header(
    client: TestClient,
) -> None:
    response = client.post("/write", headers={"x-auto-ontology-user-id": "admin-1"})
    assert response.status_code == 401


def test_wrong_token_is_refused(client: TestClient) -> None:
    response = client.get("/data", headers={GATEWAY_TOKEN_HEADER: "nope"})
    assert response.status_code == 401


def test_secret_itself_is_not_accepted_as_the_token(
    client: TestClient, secret: str
) -> None:
    response = client.get("/data", headers={GATEWAY_TOKEN_HEADER: secret})
    assert response.status_code == 401


def test_non_ascii_token_is_refused_not_an_error(client: TestClient) -> None:
    response = client.get(
        "/data", headers={GATEWAY_TOKEN_HEADER.encode(): "é".encode("latin-1")}
    )
    assert response.status_code == 401


def test_valid_token_passes(client: TestClient) -> None:
    response = client.get("/data", headers=gateway_headers())
    assert response.status_code == 200
    assert client.post("/write", headers=gateway_headers()).status_code == 200


def test_health_paths_need_no_token(client: TestClient) -> None:
    assert client.get("/health").status_code == 200


def test_exemption_is_exact(client: TestClient) -> None:
    assert client.get("/health/extra").status_code == 401


def test_secret_unset_at_request_time_refuses_everything(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = gateway_headers()
    monkeypatch.delenv("AUTH_SECRET")
    assert client.get("/data", headers=headers).status_code == 401


def test_token_matches_the_frontend_derivation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The same vector is asserted in frontend/lib/server/gatewayAuth.test.ts.
    monkeypatch.setenv("AUTH_SECRET", "a-long-test-secret")
    assert (
        gateway_token()
        == "1c25e07888233181080913d6a290a98c88f17ace4cf8b4360fb4a20bf7d88fc1"
    )
