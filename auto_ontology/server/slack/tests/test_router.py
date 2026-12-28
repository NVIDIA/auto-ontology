# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Slack routes: who may call them and how outcomes map to HTTP.

The service and the ingestion proxy are replaced; Slack is never called.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from urllib.error import URLError

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from slack_sdk.errors import SlackApiError

from auto_ontology.conversations.slack_api import SlackAuthError
from auto_ontology.server import owners
from auto_ontology.server.slack import router as slack_router
from auto_ontology.server.slack import service

_USER = {"x-auto-ontology-user-id": "admin-1"}
_NOW = datetime(2026, 12, 18, tzinfo=timezone.utc)

CONNECTION = {
    "id": "c1",
    "name": "nvidia",
    "team_id": "T1",
    "team_name": "NVIDIA",
    "bot_user_id": "U1",
    "workspace_url": "https://nvidia.slack.com/",
    "created_by": "admin-1",
    "created_at": _NOW,
}
CHANNEL = {
    "id": "s1",
    "connection_id": "c1",
    "connection_name": "nvidia",
    "channel_id": "C1",
    "channel_name": "oncall",
    "is_private": False,
    "database_id": "d1",
    "database_name": "ops",
    "enabled": True,
    "created_by": "admin-1",
    "oldest_ts": "1766000000.000000",
    "unreadable_since": None,
    "status": "ok",
    "error": None,
    "threads": 3,
    "last_run_at": _NOW,
    "last_success_at": _NOW,
}


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(slack_router.router, prefix="/api")
    return TestClient(app)


@pytest.fixture
def role(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    current = ["admin"]
    monkeypatch.setattr(
        owners.postgres_dal, "get_user_role", lambda _user_id: current[0]
    )
    return current


def _patch(monkeypatch: pytest.MonkeyPatch, name: str, value: Any) -> None:
    monkeypatch.setattr(service, name, value)


def test_create_connection_never_returns_the_token(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch(monkeypatch, "create_connection", lambda **kw: CONNECTION)
    response = client.post(
        "/api/slack/connections",
        json={"workspace": "nvidia.slack.com", "token": "xoxb-secret"},
        headers=_USER,
    )
    assert response.status_code == 201
    body = response.json()["data"]
    assert body["connection"]["team_name"] == "NVIDIA"
    assert "xoxb-secret" not in response.text


def test_create_connection_needs_a_signed_in_user(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch(monkeypatch, "create_connection", lambda **kw: CONNECTION)
    response = client.post(
        "/api/slack/connections",
        json={"workspace": "nvidia.slack.com", "token": "xoxb-x"},
    )
    assert response.status_code == 401


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (service.SlackConnectionExistsError("exists"), 409),
        (service.InvalidSlackRequestError("bad"), 422),
        (SlackAuthError("invalid_auth"), 502),
    ],
)
def test_create_connection_failures_map_to_http(
    client: TestClient,
    role: list[str],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    status: int,
) -> None:
    def fail(**_kw: Any) -> None:
        raise error

    _patch(monkeypatch, "create_connection", fail)
    response = client.post(
        "/api/slack/connections",
        json={"workspace": "nvidia.slack.com", "token": "xoxb-x"},
        headers=_USER,
    )
    assert response.status_code == status


def test_viewer_may_not_manage_but_may_read(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    role[0] = "viewer"
    _patch(monkeypatch, "list_connections", lambda: [{**CONNECTION, "channels": 1}])
    assert client.get("/api/slack/connections", headers=_USER).status_code == 403
    assert (
        client.post(
            "/api/slack/connections",
            json={"workspace": "nvidia.slack.com", "token": "xoxb-x"},
            headers=_USER,
        ).status_code
        == 403
    )
    assert client.delete("/api/slack/connections/c1", headers=_USER).status_code == 403


def test_list_connections(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch(monkeypatch, "list_connections", lambda: [{**CONNECTION, "channels": 2}])
    response = client.get("/api/slack/connections", headers=_USER)
    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert response.json()["data"][0]["channels"] == 2


def test_channel_rows_hide_the_watermark(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slack_router, "_list_chosen", lambda: [CHANNEL])
    response = client.get("/api/slack/channels", headers=_USER)
    row = response.json()["data"][0]
    assert row["channel_name"] == "oncall"
    assert "oldest_ts" not in row
    assert "database_id" not in row


def test_choose_channel_unavailable_is_422(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(**_kw: Any) -> None:
        raise service.SlackChannelUnavailableError("invite the bot")

    _patch(monkeypatch, "choose_channel", fail)
    response = client.post(
        "/api/slack/channels",
        json={"connection_id": "c1", "channel_id": "C9"},
        headers=_USER,
    )
    assert response.status_code == 422
    assert "invite" in response.json()["detail"]


@pytest.mark.parametrize(
    ("error", "detail"),
    [
        (
            SlackApiError("limited", {"ok": False, "error": "ratelimited"}),
            "ratelimited",
        ),
        (URLError("connection refused"), "could not be reached"),
        (TimeoutError(), "could not be reached"),
    ],
)
def test_slack_failing_to_answer_is_502(
    client: TestClient,
    role: list[str],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    detail: str,
) -> None:
    def fail(*_a: Any, **_kw: Any) -> None:
        raise error

    _patch(monkeypatch, "available_channels", fail)
    _patch(monkeypatch, "choose_channel", fail)
    listed = client.get("/api/slack/connections/c1/channels", headers=_USER)
    chosen = client.post(
        "/api/slack/channels",
        json={"connection_id": "c1", "channel_id": "C1"},
        headers=_USER,
    )
    for response in (listed, chosen):
        assert response.status_code == 502
        assert detail in response.json()["detail"]


def test_choose_channel_owner_is_the_caller(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def choose(**kw: Any) -> dict[str, Any]:
        seen.update(kw)
        return CHANNEL

    _patch(monkeypatch, "choose_channel", choose)
    response = client.post(
        "/api/slack/channels",
        json={"connection_id": "c1", "channel_id": "C1"},
        headers=_USER,
    )
    assert response.status_code == 201
    assert seen["created_by"] == "admin-1"


def test_update_and_missing_channel(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch(
        monkeypatch,
        "set_channel_enabled",
        lambda _id, enabled: {**CHANNEL, "enabled": enabled},
    )
    response = client.patch(
        "/api/slack/channels/s1", json={"enabled": False}, headers=_USER
    )
    assert response.json()["data"]["enabled"] is False

    def missing(*_a: Any) -> None:
        raise service.SlackNotFoundError("Slack channel not found")

    _patch(monkeypatch, "set_channel_enabled", missing)
    assert (
        client.patch(
            "/api/slack/channels/zz", json={"enabled": True}, headers=_USER
        ).status_code
        == 404
    )


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (service.SlackNotFoundError("none"), 404),
        (service.uploads_service.UploadInProgressError("ops", "slack:T1:C1"), 409),
    ],
)
def test_delete_channel_failures(
    client: TestClient,
    role: list[str],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    status: int,
) -> None:
    def fail(_id: str) -> None:
        raise error

    _patch(monkeypatch, "delete_channel", fail)
    assert client.delete("/api/slack/channels/s1", headers=_USER).status_code == status


def test_delete_channel_ok(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch(monkeypatch, "delete_channel", lambda _id: None)
    assert client.delete("/api/slack/channels/s1", headers=_USER).status_code == 200


def test_sync_refused_while_the_flag_is_off(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slack_router, "is_memory_source_enabled", lambda _key: False)
    assert client.post("/api/slack/sync", headers=_USER).status_code == 409


def test_sync_passes_channel_and_since_through(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str | None, str | None]] = []
    monkeypatch.setattr(slack_router, "is_memory_source_enabled", lambda _key: True)
    monkeypatch.setattr(
        slack_router,
        "trigger_slack_sync",
        lambda channel=None, since=None: calls.append((channel, since)) or True,
    )
    response = client.post("/api/slack/sync?channel=s1&since=2026-11-01", headers=_USER)
    assert response.status_code == 202
    assert calls == [("s1", "2026-11-01")]


def test_a_since_that_is_not_a_date_is_refused_here(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slack_router, "is_memory_source_enabled", lambda _key: True)

    def never(**_kw: object) -> bool:
        raise AssertionError("nothing is forwarded")

    monkeypatch.setattr(slack_router, "trigger_slack_sync", never)
    response = client.post("/api/slack/sync?since=2026/12/01", headers=_USER)
    assert response.status_code == 422


def test_sync_reports_an_unreachable_ingestion_service(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slack_router, "is_memory_source_enabled", lambda _key: True)
    monkeypatch.setattr(slack_router, "trigger_slack_sync", lambda **_kw: False)
    assert client.post("/api/slack/sync", headers=_USER).status_code == 502
