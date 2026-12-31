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
        ("post", "/ingest/delete-disconnected"),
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


def test_disconnect_handoff_guards_the_background_delete(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from httpx import Response
    from threading import Event
    from unittest.mock import Mock
    from auto_ontology.ingestion_service import ingest
    from auto_ontology.server.ingestion import proxy

    done = Event()
    delete = Mock(side_effect=lambda *args, **kwargs: done.set())
    monkeypatch.setattr(ingest, "delete_all_data", delete)
    monkeypatch.setattr(proxy, "_base_url", lambda: "http://testserver")

    def send(
        url: str, *, params: dict[str, str], headers: dict[str, str], timeout: float
    ) -> Response:
        return client.post(url, params=params, headers=headers)

    post = Mock(side_effect=send)
    monkeypatch.setattr(proxy.httpx, "post", post)
    assert proxy.trigger_reset("Sales") is True
    assert post.call_args.args[0].endswith("/ingest/delete-disconnected")
    assert done.wait(timeout=3)
    delete.assert_called_once_with("Sales", only_if_disconnected=True)


def test_guarded_delete_worker_retries_transient_guard_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from threading import Event
    from auto_ontology.ingestion_service import ingest

    done = Event()
    attempts: list[tuple[str | None, bool]] = []
    waits: list[float] = []

    def flaky_delete(
        database_name: str | None = None,
        *,
        only_if_disconnected: bool = False,
    ) -> None:
        attempts.append((database_name, only_if_disconnected))
        if len(attempts) == 1:
            raise RuntimeError("vault temporarily unreachable")
        done.set()

    monkeypatch.setattr(ingest, "delete_all_data", flaky_delete)
    monkeypatch.setattr(ingest, "_DISCONNECT_DELETE_RETRY_DELAYS_S", (5.0, 10.0))
    monkeypatch.setattr(ingest, "_wait_for_delete_retry", waits.append)

    ingest.trigger_delete_ingest("Sales", only_if_disconnected=True)

    assert done.wait(timeout=3)
    assert attempts == [("Sales", True), ("Sales", True)]
    assert waits == [5.0]
