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
from auto_ontology.server.model_interchange import router as model_router

_USER_HEADER = "x-auto-ontology-user-id"


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(model_router.router, prefix="/api")
    return TestClient(app)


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
        headers={_USER_HEADER: "viewer-1"},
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
        headers={_USER_HEADER: "admin-1"},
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
        headers={_USER_HEADER: "viewer-1"},
    )

    assert response.status_code == 200
    apply.assert_called_once_with("model", replace=False, embed=True)


def test_a_file_that_is_not_yaml_is_refused_as_unreadable(client: TestClient) -> None:
    response = client.post(
        "/api/model/import?replace=false&embed=false",
        content=b"zones: [unclosed\n",
    )

    assert response.status_code == 422
    assert "not valid YAML" in response.json()["detail"]


def test_a_refused_document_holding_a_yaml_date_is_reported(
    client: TestClient,
) -> None:
    # YAML reads the unquoted value as a datetime.date, which the 422 body
    # echoes back as the offending input.
    response = client.post(
        "/api/model/import?replace=false&embed=false",
        content=b"zones:\n  - name: 2024-01-01\n",
    )

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["loc"] == ["zones", 0, "name"]
    assert error["input"] == "2024-01-01"
