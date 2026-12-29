# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connection writes need an admin caller named by the gateway."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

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
        lambda name: {"database_name": name, "cleanup_warning": "Cleanup pending"},
    )
    response = client.delete(
        "/connections/Sales", headers={INTERNAL_USER_HEADER: "admin-1"}
    )
    assert response.status_code == 200
    assert response.json()["data"]["cleanup_warning"] == "Cleanup pending"


@pytest.mark.parametrize(("method", "path", "kwargs"), _WRITES[1:])
def test_busy_connection_change_returns_conflict(
    client: TestClient,
    role: list[str],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    kwargs: dict,
) -> None:
    def busy(*args: object, **kw: object) -> None:
        raise connections_router.ScopeBusy("Retry later")

    for name in (
        "create_connection",
        "update_connection",
        "set_sso_federation",
        "delete_connection",
    ):
        monkeypatch.setattr(connections_router.service, name, busy)
    response = getattr(client, method)(
        path, headers={INTERNAL_USER_HEADER: "admin-1"}, **kwargs
    )
    assert response.status_code == 409
    assert response.json()["detail"] == "Retry later"


def test_sql_server_picker_uses_ingestion_schema_matches(
    client: TestClient,
    role: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        connections_router.service,
        "test_connection",
        lambda *a, **kw: ["sales", "Straße", "STRASSE", "HR", "hr"],
    )
    response = client.post(
        "/connections/test",
        headers={INTERNAL_USER_HEADER: "admin-1"},
        json={
            "connection": {
                "type": "mssql",
                "schemas": ["Sales", "Strasse", "HR", "missing"],
            }
        },
    )
    assert response.json()["schema_matches"] == {
        "Sales": ["sales"],
        "Strasse": ["STRASSE", "Straße"],
    }
