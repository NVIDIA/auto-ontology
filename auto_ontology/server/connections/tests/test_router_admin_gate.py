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
        "test_connection_with_matches",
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
        lambda name: {"database_name": name, "connection": {}},
    )
    response = client.delete(
        "/connections/Sales", headers={INTERNAL_USER_HEADER: "admin-1"}
    )
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("conn_type", "requested", "discovered", "expected_matches"),
    [
        # Databricks folds case: saved "sales" matches discovered "Sales".
        ("databricks", ["sales"], ["Sales", "Billing"], {"sales": ["Sales"]}),
        # Snowflake folds to upper case.
        ("snowflake", ["public"], ["PUBLIC", "ANALYTICS"], {"public": ["PUBLIC"]}),
        # Kyuubi folds to lower case.
        ("kyuubi", ["SALES"], ["sales"], {"SALES": ["sales"]}),
        # Presto resolves case-insensitively before pushing metadata predicates.
        ("presto", ["Analytics"], ["analytics"], {"Analytics": ["analytics"]}),
        # Athena and ODBC match case-insensitively.
        ("athena", ["Sales"], ["sales"], {"Sales": ["sales"]}),
        ("odbc", ["Sales"], ["sales"], {"Sales": ["sales"]}),
        # Fabric prefers an exact match when present and falls back to casefold.
        (
            "fabric",
            ["Sales", "ops"],
            ["Sales", "sales", "OPS"],
            {"ops": ["OPS"]},
        ),
        # Oracle keeps quoted names exact without ALL_USERS; bare uppercase
        # fallback requires the live connector's ALL_USERS check (covered in
        # test_oracle.py and test_service.py).
        (
            "oracle",
            ["hr", '"mixed"', '"missing"'],
            ["HR", "mixed", "MIXED"],
            {'"mixed"': ["mixed"]},
        ),
        # PostgreSQL, Redshift, and Trino match exact schema spellings only.
        ("postgresql", ["Public"], ["public"], None),
        ("redshift", ["Public"], ["public"], None),
        ("trino", ["Sales"], ["sales"], None),
    ],
)
def test_connection_test_returns_connector_specific_schema_matches(
    client: TestClient,
    role: list[str],
    monkeypatch: pytest.MonkeyPatch,
    conn_type: str,
    requested: list[str],
    discovered: list[str],
    expected_matches: dict[str, list[str]] | None,
) -> None:
    monkeypatch.setattr(
        connections_router.service,
        "test_connection_with_matches",
        lambda connection, replacing=None: (
            discovered,
            connections_router.service.schema_matches_for_connection(
                connection, discovered, replacing=replacing
            ),
        ),
    )
    response = client.post(
        "/connections/test",
        headers={INTERNAL_USER_HEADER: "admin-1"},
        json={
            "connection": {
                "database": "main",
                "type": conn_type,
                "schemas": requested,
            }
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["schemas"] == discovered
    assert payload.get("schema_matches") == expected_matches


def test_connection_test_resolves_stored_schemas_when_replacing_even_if_unchecked(
    client: TestClient,
    role: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        connections_router.service,
        "test_connection_with_matches",
        lambda connection, replacing=None: (
            ["Sales", "Billing"],
            connections_router.service.schema_matches_for_connection(
                connection, ["Sales", "Billing"], replacing=replacing
            ),
        ),
    )
    monkeypatch.setattr(
        connections_router.service,
        "_stored_connection",
        lambda name: (
            {"database": "main", "type": "databricks", "schemas": ["sales"]}
            if name == "main"
            else None
        ),
    )
    response = client.post(
        "/connections/test",
        headers={INTERNAL_USER_HEADER: "admin-1"},
        json={
            "connection": {"database": "main", "type": "databricks"},
            "replacing": "main",
        },
    )
    assert response.status_code == 200
    assert response.json() == {
        "success": True,
        "schemas": ["Sales", "Billing"],
        "schema_matches": {"sales": ["Sales"]},
    }
