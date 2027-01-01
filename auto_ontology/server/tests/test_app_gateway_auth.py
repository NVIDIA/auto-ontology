# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The real apps refuse a caller that is not the gateway."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from auto_ontology.infra.gateway_auth import gateway_headers
from auto_ontology.server.__main__ import create_app


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("AUTH_SECRET", "a-long-test-secret")
    return TestClient(create_app())


def test_admin_write_with_a_forged_user_header_is_refused(client: TestClient) -> None:
    response = client.post(
        "/api/groups",
        json={"name": "x", "color": "#000000", "role": "admin", "user_ids": []},
        headers={"x-auto-ontology-user-id": "admin-1"},
    )
    assert response.status_code == 401


def test_anonymous_catalog_write_is_refused(client: TestClient) -> None:
    assert client.patch("/api/terms/1", json={"description": "x"}).status_code == 401


def test_owner_directory_is_refused(client: TestClient) -> None:
    assert client.get("/api/owners").status_code == 401


def test_gateway_token_alone_does_not_admit_the_owner_directory(
    client: TestClient,
) -> None:
    # The token proves the gateway, not a user. The directory names admin
    # ids, so the route itself must still refuse without an identity header.
    response = client.get("/api/owners", headers=gateway_headers())
    assert response.status_code == 401
    assert response.json()["detail"] == "Authenticated user required"


def test_openapi_document_needs_the_token(client: TestClient) -> None:
    assert client.get("/openapi.json").status_code == 401


def test_liveness_probe_is_open(client: TestClient) -> None:
    assert client.get("/api/health/live").status_code == 200


def test_the_token_gets_a_request_past_the_gate(client: TestClient) -> None:
    # The OpenAPI document needs no store, so a 200 means the gate admitted it.
    assert client.get("/openapi.json").status_code == 401
    assert client.get("/openapi.json", headers=gateway_headers()).status_code == 200


def test_a_route_that_checks_identity_is_reached_with_the_token(
    client: TestClient,
) -> None:
    # No identity header, so the route itself answers 401 before touching the
    # store, with its own message rather than the gate's.
    response = client.get("/api/groups", headers=gateway_headers())
    assert response.status_code == 401
    assert response.json()["detail"] == "Authenticated user required"
