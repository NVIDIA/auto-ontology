# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ingestion service has no auth of its own, so the gate is all it has."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from auto_ontology.infra.gateway_auth import gateway_headers
from auto_ontology.ingestion_service.__main__ import app


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("AUTH_SECRET", "a-long-test-secret")
    # No `with`: the lifespan starts schedulers and needs a database.
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("post", "/ingest"),
        ("post", "/ingest/delete"),
        ("post", "/semantic/reset"),
        ("post", "/semantic/compile"),
    ],
)
def test_state_changing_endpoints_refuse_a_caller_without_the_token(
    client: TestClient, method: str, path: str
) -> None:
    assert getattr(client, method)(path).status_code == 401


def test_probes_are_open(client: TestClient) -> None:
    assert client.get("/health/live").status_code == 200


def test_token_gets_past_the_gate(client: TestClient) -> None:
    # The schedulers are not running here, so the route itself fails with a
    # 500 -- which is past the gate, the only thing under test.
    response = client.post("/semantic/reset", headers=gateway_headers())
    assert response.status_code != 401


def test_reset_handoff_uses_the_same_gateway_auth_as_status(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from auto_ontology.ingestion_service import router

    calls: list[str] = []
    monkeypatch.setattr(router, "trigger_delete_ingest", calls.append)
    assert client.get("/semantic/status").status_code == 401
    assert (
        client.post("/ingest/delete", params={"database_name": "Sales"}).status_code
        == 401
    )
    assert not calls
    # Bypass the scheduler lifespan and history database for the read-only preflight.
    monkeypatch.setattr(
        client.app.state,
        "semantic_scheduler",
        SimpleNamespace(running=False),
        raising=False,
    )
    monkeypatch.setattr(router, "get_last_successful_run", lambda: None)
    monkeypatch.setattr(router, "get_last_failure_if_most_recent", lambda: None)
    headers = gateway_headers()
    assert client.get("/semantic/status", headers=headers).status_code == 200
    assert (
        client.post(
            "/ingest/delete", headers=headers, params={"database_name": "Sales"}
        ).status_code
        == 202
    )
    assert calls == ["Sales"]
