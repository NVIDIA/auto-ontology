# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The route that lists a source's catalog refresh reports."""

from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from auto_ontology.server.datasources import service
from auto_ontology.server.datasources.router import router


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(router, prefix="/api")
    return TestClient(app)


def test_lists_the_reports_newest_first(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    at = datetime(2026, 12, 8, tzinfo=timezone.utc)

    def fake(database_name: str, limit: int) -> list[dict]:
        calls.append((database_name, limit))
        return [
            {
                "id": 2,
                "database_name": database_name,
                "started_at": at,
                "finished_at": at,
                "report": {"summary": {"tables": {"added": 1}}},
            }
        ]

    monkeypatch.setattr(service, "list_refreshes", fake)

    with _client() as client:
        response = client.get("/api/datasources/shop/refreshes", params={"limit": 5})

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["data"][0]["id"] == 2
    assert body["data"][0]["report"] == {"summary": {"tables": {"added": 1}}}
    assert calls == [("shop", 5)]


def test_the_limit_is_bounded() -> None:
    with _client() as client:
        response = client.get("/api/datasources/shop/refreshes", params={"limit": 0})

    assert response.status_code == 422
