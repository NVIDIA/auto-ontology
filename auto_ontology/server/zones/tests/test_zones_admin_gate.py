# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zone writes trust the gateway's identity, never ``created_by``/``admin_uid``."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.server import owners
from auto_ontology.server.identity import INTERNAL_USER_HEADER
from auto_ontology.server.zones import router as zones_router

_CREATE = {"name": "Z", "color": "#fff", "items": [], "created_by": "admin-1"}

_WRITES = [
    ("post", "/zones", {"json": _CREATE}),
    ("patch", "/zones/z1", {"json": {"name": "New"}}),
    ("delete", "/zones/z1", {}),
    (
        "patch",
        "/zones/z1/status?admin_uid=admin-1",
        {"json": {"enabled": False}},
    ),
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
        pytest.fail("A refused request must not reach the store")

    for name in ("create_zone", "update_zone", "delete_zone", "set_zone_enabled"):
        monkeypatch.setattr(zones_router.dal, name, reached)
    app = FastAPI()
    app.include_router(zones_router.router)
    return TestClient(app)


@pytest.mark.parametrize(("method", "path", "kwargs"), _WRITES)
def test_a_caller_supplied_admin_id_is_not_an_identity(
    client: TestClient, role: list[str], method: str, path: str, kwargs: dict
) -> None:
    """The body and query name an admin, but the gateway named nobody."""
    assert getattr(client, method)(path, **kwargs).status_code == 401


@pytest.mark.parametrize(("method", "path", "kwargs"), _WRITES)
def test_a_viewer_is_refused_whatever_the_body_claims(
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
    monkeypatch.setattr(zones_router.dal, "delete_zone", lambda _id: True)
    response = client.delete("/zones/z1", headers={INTERNAL_USER_HEADER: "admin-1"})
    assert response.status_code == 200
