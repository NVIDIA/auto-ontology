# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Routes behind a feature flag answer 404 while it is off."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from auto_ontology.infra.feature_flags import get_flag
from auto_ontology.server import flags
from auto_ontology.server.datasources.router import router

_CUSTOM_ANALYSIS_ROUTES = [
    ("get", "/api/custom-analyses", None),
    ("post", "/api/custom-analyses/validate", {"sql": "SELECT 1"}),
    ("post", "/api/custom-analyses", {"name": "n", "sql": "SELECT 1"}),
    ("put", "/api/custom-analyses/a1", {"name": "n", "sql": "SELECT 1"}),
    ("delete", "/api/custom-analyses/a1", None),
]


def _set_flags(monkeypatch: pytest.MonkeyPatch, on: set[str]) -> MagicMock:
    read = MagicMock(side_effect=lambda key: key in on)
    monkeypatch.setattr(flags, "is_flag_enabled", read)
    return read


def _app_with(key: str) -> TestClient:
    app = FastAPI()

    @app.get("/probe", dependencies=[Depends(flags.require_flag(key))])
    def probe() -> dict[str, bool]:
        return {"ok": True}

    return TestClient(app)


def test_the_route_answers_when_the_flag_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_flags(monkeypatch, {"custom_analysis_enabled"})

    response = _app_with("custom_analysis_enabled").get("/probe")

    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_the_route_is_a_404_when_the_flag_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_flags(monkeypatch, set())

    response = _app_with("custom_analysis_enabled").get("/probe")

    assert response.status_code == 404
    name = get_flag("custom_analysis_enabled").name
    assert response.json() == {"detail": f"{name} is not enabled."}


def test_the_flag_is_read_on_every_request(monkeypatch: pytest.MonkeyPatch) -> None:
    read = _set_flags(monkeypatch, {"custom_analysis_enabled"})
    client = _app_with("custom_analysis_enabled")

    client.get("/probe")
    client.get("/probe")

    assert read.call_count == 2


def test_an_unregistered_flag_fails_when_the_route_is_declared() -> None:
    with pytest.raises(KeyError):
        flags.require_flag("no_such_flag_enabled")


@pytest.mark.parametrize(("method", "path", "body"), _CUSTOM_ANALYSIS_ROUTES)
def test_every_custom_analysis_route_is_a_404_when_the_flag_is_off(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str, body: dict | None
) -> None:
    _set_flags(monkeypatch, set())
    app = FastAPI()
    app.include_router(router, prefix="/api")

    response = TestClient(app).request(method, path, json=body)

    assert response.status_code == 404
    assert "not enabled" in response.json()["detail"]


_PQL_ROUTES = [
    ("get", "/api/pql-analyses", None),
    ("post", "/api/pql-analyses", {"name": "n", "pql": "PREDICT x"}),
    ("put", "/api/pql-analyses/a1", {"name": "n", "pql": "PREDICT x"}),
    ("delete", "/api/pql-analyses/a1", None),
]


@pytest.mark.parametrize(("method", "path", "body"), _PQL_ROUTES)
def test_every_pql_route_is_a_404_when_kumo_prediction_is_off(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str, body: dict | None
) -> None:
    # Custom analysis being on makes no difference: PQL follows the Kumo flag.
    _set_flags(monkeypatch, {"custom_analysis_enabled"})
    app = FastAPI()
    app.include_router(router, prefix="/api")

    response = TestClient(app).request(method, path, json=body)

    assert response.status_code == 404
    assert "not enabled" in response.json()["detail"]


def test_pql_routes_are_reachable_when_only_kumo_prediction_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_flags(monkeypatch, {"kumo_prediction_enabled"})
    app = FastAPI()
    app.include_router(router, prefix="/api")

    # An empty body fails validation (422), which only happens once the flag
    # dependency has let the request through.
    response = TestClient(app).post("/api/pql-analyses", json={})

    assert response.status_code == 422


def test_custom_analysis_routes_stay_off_when_only_kumo_prediction_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_flags(monkeypatch, {"kumo_prediction_enabled"})
    app = FastAPI()
    app.include_router(router, prefix="/api")

    response = TestClient(app).get("/api/custom-analyses")

    assert response.status_code == 404


def test_only_the_analysis_routes_carry_a_flag_dependency() -> None:
    gated = {
        route.path for route in router.routes if getattr(route, "dependencies", None)
    }

    assert gated == {
        "/custom-analyses",
        "/custom-analyses/validate",
        "/custom-analyses/{analysis_id}",
        "/pql-analyses",
        "/pql-analyses/{analysis_id}",
    }
