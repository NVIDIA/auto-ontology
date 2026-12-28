# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Slack service's decisions, with the DAL, Vault and Slack replaced."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import pytest

from auto_ontology.conversations.slack_api import SlackChannel, SlackWorkspace
from auto_ontology.server.slack import service

_WORKSPACE = SlackWorkspace("T1", "NVIDIA", "UBOT", "https://nvidia.slack.com/")


class FakeClient:
    def __init__(self, *_a: Any, **_kw: Any) -> None:
        pass

    def auth_test(self) -> SlackWorkspace:
        return _WORKSPACE

    def list_channels(self) -> list[SlackChannel]:
        return [SlackChannel("C1", "oncall", False)]


@pytest.fixture(autouse=True)
def no_locks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        service.slack_dal, "connection_lock", lambda _name: nullcontext()
    )
    monkeypatch.setattr(service.slack_dal, "database_exists", lambda _name: False)
    monkeypatch.setattr(service.slack_dal, "database_is_catalog", lambda _name: False)
    monkeypatch.setattr(service.vault, "has_secret", lambda _name: False)


@pytest.fixture
def fake_slack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "SlackApiClient", FakeClient)
    monkeypatch.setattr(service, "client_for", lambda _c: FakeClient())


@pytest.mark.parametrize(
    ("url", "name"),
    [
        ("https://nvidia.slack.com/", "nvidia"),
        ("https://nvidia.enterprise.slack.com/", "nvidia"),
        ("https://My_Team.slack.com/", "my_team"),
        ("https://example.com/", "t1"),
        ("", "t1"),
    ],
)
def test_the_workspace_address_names_the_connection(url: str, name: str) -> None:
    workspace = SlackWorkspace("T1", "NVIDIA", "UBOT", url)
    assert service.connection_name(workspace) == name


@pytest.mark.parametrize(
    ("raw", "configured"),
    [
        ("nvidia.slack.com", "nvidia.slack.com"),
        (" https://NVIDIA.slack.com/ ", "nvidia.slack.com"),
        ("nvidia", "nvidia.slack.com"),
        ("nvidia.enterprise.slack.com", "nvidia.enterprise.slack.com"),
        ("T0123ABCD", "T0123ABCD"),
    ],
)
def test_a_configured_workspace_is_an_address_or_a_team_id(
    raw: str, configured: str
) -> None:
    assert service.configured_workspace(raw) == configured


@pytest.mark.parametrize(
    "raw", ["", "example.com", "https://slack.com/", ".slack.com", "https://["]
)
def test_a_workspace_that_is_not_slack_is_refused(raw: str) -> None:
    with pytest.raises(service.InvalidSlackRequestError, match="workspace"):
        service.configured_workspace(raw)


def test_a_token_for_another_workspace_is_refused(
    fake_slack: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(**_kw: Any) -> None:
        raise AssertionError("nothing is recorded for the wrong workspace")

    monkeypatch.setattr(service.slack_dal, "add_connection", never)
    with pytest.raises(service.InvalidSlackRequestError, match="belongs to NVIDIA"):
        service.create_connection(
            workspace="other.slack.com", token="xoxb-1", created_by="u"
        )


@pytest.mark.parametrize("configured", ["nvidia.slack.com", "T1"])
def test_the_workspace_matches_by_address_or_team_id(configured: str) -> None:
    assert service.matches(_WORKSPACE, configured)


def test_the_connection_is_named_for_its_workspace(
    fake_slack: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    added: dict[str, Any] = {}
    monkeypatch.setattr(
        service.slack_dal,
        "add_connection",
        lambda **kw: added.update(kw) or {"id": "c1", **kw},
    )
    kept: list[str] = []

    def store(name: str, _token: str) -> bool:
        kept.append(name)
        return True

    monkeypatch.setattr(service.slack_token, "store_token", store)
    connection = service.create_connection(
        workspace="nvidia.slack.com", token="xoxb-1", created_by="u"
    )
    assert added["name"] == "nvidia"
    assert added["team_name"] == "NVIDIA"
    assert kept == ["nvidia"]
    assert connection["token_in_database"] is False


def test_without_vault_the_connection_says_its_token_is_in_the_database(
    fake_slack: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        service.slack_dal, "add_connection", lambda **kw: {"id": "c1", **kw}
    )
    monkeypatch.setattr(service.slack_token, "store_token", lambda *_a: False)
    connection = service.create_connection(
        workspace="nvidia.slack.com", token="xoxb-1", created_by="u"
    )
    assert connection["token_in_database"] is True


def test_only_bot_tokens_are_taken(fake_slack: None) -> None:
    with pytest.raises(service.InvalidSlackRequestError, match="xoxb-"):
        service.create_connection(
            workspace="nvidia.slack.com", token="xoxp-user", created_by="u"
        )


def test_a_workspace_whose_token_key_a_database_holds_is_refused(
    fake_slack: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        service.slack_dal, "database_exists", lambda name: name == "slack-nvidia"
    )

    def never(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("a database's credentials are not overwritten")

    monkeypatch.setattr(service.slack_dal, "add_connection", never)
    monkeypatch.setattr(service.slack_token, "store_token", never)
    with pytest.raises(service.InvalidSlackRequestError, match="slack-nvidia"):
        service.create_connection(
            workspace="nvidia.slack.com", token="xoxb-1", created_by="u"
        )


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
    monkeypatch.setattr(
        service.slack_token, "delete_token", lambda name: deleted.append(name)
    )
    with pytest.raises(RuntimeError):
        service.create_connection(
            workspace="nvidia.slack.com", token="xoxb-1", created_by="u"
        )
    assert deleted == ["nvidia", "c1"]


def test_choosing_a_channel_the_bot_is_not_in_is_refused(
    fake_slack: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        service.slack_dal, "get_connection", lambda _id: {"id": "c1", "name": "nvidia"}
    )
    with pytest.raises(service.SlackChannelUnavailableError, match="invite"):
        service.choose_channel(connection_id="c1", channel_id="C9", created_by="u")


@pytest.mark.parametrize("where", ["catalog", "vault"])
def test_choosing_a_channel_is_refused_while_a_database_is_called_slack(
    fake_slack: None, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """A database connection named before the name was reserved."""
    monkeypatch.setattr(
        service.slack_dal, "get_connection", lambda _id: {"id": "c1", "name": "nvidia"}
    )
    target = service.slack_dal if where == "catalog" else service.vault
    name = "database_is_catalog" if where == "catalog" else "has_secret"
    monkeypatch.setattr(target, name, lambda n: n == "slack")

    def never(**_kw: Any) -> None:
        raise AssertionError("must not choose")

    monkeypatch.setattr(service.slack_dal, "add_channel", never)
    with pytest.raises(service.InvalidSlackRequestError, match="rename it"):
        service.choose_channel(connection_id="c1", channel_id="C1", created_by="u")


def test_every_channel_is_learned_into_the_slack_memory(
    fake_slack: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    added: dict[str, Any] = {}
    monkeypatch.setattr(
        service.slack_dal, "get_connection", lambda _id: {"id": "c1", "name": "nvidia"}
    )
    monkeypatch.setattr(
        service.slack_dal, "ensure_database", lambda name: f"id-of-{name}"
    )

    def add_channel(**kw: Any) -> dict[str, Any]:
        added.update(kw)
        return {"id": "s1"}

    monkeypatch.setattr(service.slack_dal, "add_channel", add_channel)
    monkeypatch.setattr(service.slack_dal, "get_channel", lambda _id: {"id": "s1"})
    service.choose_channel(connection_id="c1", channel_id="C1", created_by="u")
    assert added["database_id"] == "id-of-slack"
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

    def row(
        id_: str, database: str, conversation: str, origin: str = "slack"
    ) -> dict[str, str]:
        return {
            "id": id_,
            "database_name": database,
            "conversation_id": conversation,
            "origin": origin,
        }

    uploads = [
        row("u1", "ops", "slack:T1:C1"),
        row("u2", "ops", "slack:T1:C2"),
        row("u3", "other", "slack:T1:C1"),
        # Uploaded by hand under the channel's id: not the channel's to delete.
        row("u5", "ops", "slack:T1:C1", origin="upload"),
    ]
    monkeypatch.setattr(service.uploads_dal, "list_uploads", lambda: list(uploads))

    def forget(upload_id: str) -> None:
        gone.append(upload_id)
        order.append("memory")
        uploads[:] = [u for u in uploads if u["id"] != upload_id]

    monkeypatch.setattr(service.uploads_service, "delete_conversation_upload", forget)

    def delete_row(_id: str) -> None:
        order.append("row")
        # A sync that wrote between the first sweep and the row's delete.
        uploads.append(row("u4", "ops", "slack:T1:C1"))

    monkeypatch.setattr(service.slack_dal, "delete_channel", delete_row)
    service.delete_channel("s1")
    assert gone == ["u1", "u4"]
    assert order == ["memory", "row", "memory"]


def test_deleting_a_connection_drops_its_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        service.slack_dal,
        "get_connection",
        lambda _id: {"id": "c1", "name": "nvidia", "team_id": "T1"},
    )
    monkeypatch.setattr(service.slack_dal, "list_channels", lambda _id: [])
    monkeypatch.setattr(
        service.slack_dal, "delete_connection", lambda _id: calls.append("row")
    )
    monkeypatch.setattr(
        service.slack_token, "delete_token", lambda name: calls.append(f"token:{name}")
    )
    service.delete_connection("c1")
    assert calls == ["token:nvidia", "row"]


def test_a_connection_removed_while_waiting_leaves_the_name_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = iter([{"id": "c1", "name": "nvidia", "team_id": "T1"}, None])
    monkeypatch.setattr(service.slack_dal, "get_connection", lambda _id: next(rows))
    monkeypatch.setattr(service.slack_dal, "list_channels", lambda _id: [])

    def never(_arg: str) -> None:
        raise AssertionError("another connection's token and row stay")

    monkeypatch.setattr(service.slack_dal, "delete_connection", never)
    monkeypatch.setattr(service.slack_token, "delete_token", never)
    service.delete_connection("c1")


def test_a_connection_whose_token_cannot_be_deleted_stays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deleted: list[str] = []
    monkeypatch.setattr(
        service.slack_dal,
        "get_connection",
        lambda _id: {"id": "c1", "name": "nvidia", "team_id": "T1"},
    )
    monkeypatch.setattr(service.slack_dal, "list_channels", lambda _id: [])
    monkeypatch.setattr(service.slack_dal, "delete_connection", deleted.append)

    def boom(_name: str) -> None:
        raise RuntimeError("vault down")

    monkeypatch.setattr(service.slack_token, "delete_token", boom)
    with pytest.raises(RuntimeError):
        service.delete_connection("c1")
    assert deleted == []
