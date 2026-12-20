# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Slack service's decisions, with the DAL, Vault and Slack replaced."""

from __future__ import annotations

from typing import Any

import pytest

from auto_ontology.conversations.slack_api import SlackChannel, SlackWorkspace
from auto_ontology.server.slack import service

_WORKSPACE = SlackWorkspace("T1", "Acme", "UBOT", "https://acme.slack.com/")


class FakeClient:
    def __init__(self, *_a: Any, **_kw: Any) -> None:
        pass

    def auth_test(self) -> SlackWorkspace:
        return _WORKSPACE

    def list_channels(self) -> list[SlackChannel]:
        return [SlackChannel("C1", "oncall", False)]


@pytest.fixture
def fake_slack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "SlackApiClient", FakeClient)
    monkeypatch.setattr(service, "client_for", lambda _c: FakeClient())


@pytest.mark.parametrize("name", ["", "Has Space", "-lead", "x" * 41])
def test_bad_names_are_refused(name: str, fake_slack: None) -> None:
    with pytest.raises(service.InvalidSlackRequestError):
        service.create_connection(name=name, token="xoxb-1", created_by="u")


def test_only_bot_tokens_are_taken(fake_slack: None) -> None:
    with pytest.raises(service.InvalidSlackRequestError, match="xoxb-"):
        service.create_connection(name="acme", token="xoxp-user", created_by="u")


def test_connection_is_rolled_back_when_the_token_cannot_be_kept(
    fake_slack: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    deleted: list[str] = []
    monkeypatch.setattr(
        service.slack_dal, "add_connection", lambda **kw: {"id": "c1", **kw}
    )
    monkeypatch.setattr(service.slack_dal, "delete_connection", deleted.append)

    def boom(*_a: Any) -> bool:
        raise RuntimeError("vault down")

    monkeypatch.setattr(service.slack_token, "store_token", boom)
    with pytest.raises(RuntimeError):
        service.create_connection(name="acme", token="xoxb-1", created_by="u")
    assert deleted == ["c1"]


def test_choosing_a_channel_the_bot_is_not_in_is_refused(
    fake_slack: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        service.slack_dal, "get_connection", lambda _id: {"id": "c1", "name": "acme"}
    )
    with pytest.raises(service.SlackChannelUnavailableError, match="invite"):
        service.choose_channel(
            connection_id="c1", channel_id="C9", database_name="ops", created_by="u"
        )


def test_choosing_attaches_to_the_stored_spelling_of_the_database(
    fake_slack: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    added: dict[str, Any] = {}
    monkeypatch.setattr(
        service.slack_dal, "get_connection", lambda _id: {"id": "c1", "name": "acme"}
    )
    monkeypatch.setattr(service.uploads_dal, "find_database_name", lambda _n: "Ops")
    monkeypatch.setattr(
        service.slack_dal, "ensure_database", lambda name: f"id-of-{name}"
    )

    def add_channel(**kw: Any) -> dict[str, Any]:
        added.update(kw)
        return {"id": "s1"}

    monkeypatch.setattr(service.slack_dal, "add_channel", add_channel)
    monkeypatch.setattr(service.slack_dal, "get_channel", lambda _id: {"id": "s1"})
    service.choose_channel(
        connection_id="c1", channel_id="C1", database_name=" ops ", created_by="u"
    )
    assert added["database_id"] == "id-of-Ops"
    assert added["created_by"] == "u"
    assert added["channel_name"] == "oncall"


def test_deleting_a_channel_forgets_only_its_own_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gone: list[str] = []
    order: list[str] = []
    channel = {
        "id": "s1",
        "connection_id": "c1",
        "channel_id": "C1",
        "database_name": "ops",
    }
    monkeypatch.setattr(service.slack_dal, "get_channel", lambda _id: channel)
    monkeypatch.setattr(
        service.slack_dal, "get_connection", lambda _id: {"id": "c1", "team_id": "T1"}
    )
    monkeypatch.setattr(
        service.uploads_dal,
        "list_uploads",
        lambda: [
            {"id": "u1", "database_name": "ops", "conversation_id": "slack:T1:C1"},
            {"id": "u2", "database_name": "ops", "conversation_id": "slack:T1:C2"},
            {"id": "u3", "database_name": "other", "conversation_id": "slack:T1:C1"},
        ],
    )

    def forget(upload_id: str) -> None:
        gone.append(upload_id)
        order.append("memory")

    monkeypatch.setattr(service.uploads_service, "delete_conversation_upload", forget)
    monkeypatch.setattr(
        service.slack_dal, "delete_channel", lambda _id: order.append("row")
    )
    service.delete_channel("s1")
    assert gone == ["u1"]
    assert order == ["memory", "row"]


def test_deleting_a_connection_drops_its_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        service.slack_dal,
        "get_connection",
        lambda _id: {"id": "c1", "name": "acme", "team_id": "T1"},
    )
    monkeypatch.setattr(service.slack_dal, "list_channels", lambda _id: [])
    monkeypatch.setattr(
        service.slack_dal, "delete_connection", lambda _id: calls.append("row")
    )
    monkeypatch.setattr(
        service.slack_token, "delete_token", lambda name: calls.append(f"token:{name}")
    )
    service.delete_connection("c1")
    assert calls == ["row", "token:acme"]
