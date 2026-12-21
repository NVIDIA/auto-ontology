# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Sql node's custom analyses are hidden from Exploration while the flag is off."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.server.exploration import router as exploration_router
from auto_ontology.server.exploration import service

_DETAILS: dict[str, Any] = {
    "custom_analyses": [{"id": "a1", "name": "Revenue", "description": None}],
    "columns": [],
    "tables": [],
    "sql_attributes": [],
}


def _get_details(monkeypatch: pytest.MonkeyPatch, *, enabled: bool) -> dict[str, Any]:
    monkeypatch.setattr(exploration_router, "is_flag_enabled", lambda key: enabled)
    monkeypatch.setattr(
        service, "fetch_sql_exploration_details", lambda _id, zone_ids=None: _DETAILS
    )
    app = FastAPI()
    app.include_router(exploration_router.router, prefix="/api")
    response = TestClient(app).get("/api/exploration/sql/s1/details")
    assert response.status_code == 200
    return response.json()["data"]


def test_custom_analyses_are_listed_when_the_flag_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _get_details(monkeypatch, enabled=True)

    assert [a["id"] for a in data["custom_analyses"]] == ["a1"]


def test_custom_analyses_are_empty_when_the_flag_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _get_details(monkeypatch, enabled=False)

    assert data["custom_analyses"] == []


def test_the_rest_of_the_details_are_untouched_when_the_flag_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _get_details(monkeypatch, enabled=False)

    assert set(data) == {"custom_analyses", "columns", "tables", "sql_attributes"}
