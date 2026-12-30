# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connection writes need an admin caller named by the gateway."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import Response

from auto_ontology.server import owners
from auto_ontology.server.connections import router as connections_router
from auto_ontology.server.identity import INTERNAL_USER_HEADER

_BODY = {"connection": {"database": "Sales", "type": "postgres"}}

_WRITES = [
    ("post", "/connections/test", {"json": _BODY}),
    ("post", "/connections", {"json": _BODY}),
    ("put", "/connections/Sales", {"json": _BODY}),
    ("patch", "/connections/Sales/sso-federation", {"json": {"enabled": True}}),
    ("delete", "/connections/Sales", {}),
    ("post", "/connections/Sales/detach", {}),
]


@pytest.fixture
def role(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    current = ["admin"]
    monkeypatch.setattr(
        owners.postgres_dal, "get_user_role", lambda _user_id: current[0]
    )
    return current


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    def reached(*_args: object, **_kwargs: object) -> None:
        pytest.fail("A refused request must not reach the service")

    for name in (
        "test_connection",
        "create_connection",
        "update_connection",
        "set_sso_federation",
        "delete_connection",
        "detach_connection",
    ):
        monkeypatch.setattr(connections_router.service, name, reached)
    app = FastAPI()
    app.include_router(connections_router.router)
    return TestClient(app)


@pytest.mark.parametrize(("method", "path", "kwargs"), _WRITES)
def test_a_write_naming_nobody_is_401(
    client: TestClient, role: list[str], method: str, path: str, kwargs: dict
) -> None:
    assert getattr(client, method)(path, **kwargs).status_code == 401


@pytest.mark.parametrize(("method", "path", "kwargs"), _WRITES)
def test_a_viewer_write_is_403(
    client: TestClient, role: list[str], method: str, path: str, kwargs: dict
) -> None:
    role[0] = "viewer"
    response = getattr(client, method)(
        path, headers={INTERNAL_USER_HEADER: "viewer-1"}, **kwargs
    )
    assert response.status_code == 403


def test_an_admin_may_delete(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        connections_router.service,
        "delete_connection",
        lambda name: {"database_name": name, "connection": {}},
    )
    response = client.delete(
        "/connections/Sales", headers={INTERNAL_USER_HEADER: "admin-1"}
    )
    assert response.status_code == 200


def _detach(client: TestClient) -> Response:
    return client.post(
        "/connections/Sales/detach", headers={INTERNAL_USER_HEADER: "admin-1"}
    )


def test_an_admin_may_detach(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        connections_router.service,
        "detach_connection",
        lambda name: {"database_name": name},
    )
    response = _detach(client)
    assert response.status_code == 200
    assert response.json()["data"]["database_name"] == "Sales"


def test_detaching_an_unknown_connection_is_404(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        connections_router.service, "detach_connection", lambda _name: None
    )
    response = _detach(client)
    assert response.status_code == 404
    assert response.json()["detail"] == "Connection not found"


def test_a_failed_detach_is_not_a_success(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def vault_down(_name: str) -> None:
        raise ConnectionError("vault down")

    monkeypatch.setattr(connections_router.service, "detach_connection", vault_down)
    response = _detach(client)
    assert response.status_code == 422
    assert "vault down" in response.json()["detail"]
