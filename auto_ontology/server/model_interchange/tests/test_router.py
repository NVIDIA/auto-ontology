# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authorization at the model-import HTTP boundary."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.server import owners
from auto_ontology.server.identity import (
    INTERNAL_AUTH_SECRET_ENV,
    INTERNAL_USER_HEADER,
    build_internal_identity_headers,
)
from auto_ontology.server.model_interchange import router as model_router

_TEST_SECRET = "model-interchange-test-secret"


@pytest.fixture(autouse=True)
def _internal_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(model_router.router, prefix="/api")
    return TestClient(app)


def test_unauthenticated_and_forged_replacing_import_are_rejected(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "admin")
    apply = MagicMock(return_value={})
    monkeypatch.setattr(model_router.service, "import_model", apply)

    no_header = client.post("/api/model/import?replace=true", content=b"model")
    forged = client.post(
        "/api/model/import?replace=true",
        content=b"model",
        headers={INTERNAL_USER_HEADER: "admin-1"},
    )

    assert no_header.status_code == 401
    assert forged.status_code == 401
    apply.assert_not_called()


def test_a_viewer_cannot_run_a_replacing_import(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "viewer")
    apply = MagicMock(return_value={})
    monkeypatch.setattr(model_router.service, "import_model", apply)

    response = client.post(
        "/api/model/import?replace=true",
        content=b"model",
        headers=build_internal_identity_headers("viewer-1"),
    )

    assert response.status_code == 403
    apply.assert_not_called()


def test_an_admin_can_run_a_replacing_import(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "admin")
    apply = MagicMock(return_value={"replace": True})
    monkeypatch.setattr(model_router.service, "import_model", apply)

    response = client.post(
        "/api/model/import?replace=true",
        content=b"model",
        headers=build_internal_identity_headers("admin-1"),
    )

    assert response.status_code == 200
    apply.assert_called_once_with("model", replace=True, embed=True)


def test_a_viewer_can_still_run_an_additive_import(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user_id: "viewer")
    apply = MagicMock(return_value={"replace": False})
    monkeypatch.setattr(model_router.service, "import_model", apply)

    response = client.post(
        "/api/model/import?replace=false",
        content=b"model",
        headers=build_internal_identity_headers("viewer-1"),
    )

    assert response.status_code == 200
    apply.assert_called_once_with("model", replace=False, embed=True)
