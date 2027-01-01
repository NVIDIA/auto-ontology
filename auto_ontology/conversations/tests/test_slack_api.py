# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.conversations.slack_api`.

Slack is a fake that answers the way the Web API does, pages included. CI never
calls Slack.
"""

from __future__ import annotations

from typing import Any

import pytest
from slack_sdk.errors import SlackApiError

from auto_ontology.conversations.slack_api import (
    SlackAccessError,
    SlackApiClient,
    SlackAuthError,
    SlackWorkspace,
    render_text,
    stamp,
)

_ROOT = "1765000000.000100"
_REPLY = "1765000100.000200"
#: The stored version of the thread _threaded() holds: one reply, unedited.
_VERSION = f"{_REPLY}+1"


class _Response(dict):
    """A Slack response: a dict that also answers ``response["error"]``."""


def _error(code: str, **extra: Any) -> SlackApiError:
    return SlackApiError(code, _Response(ok=False, error=code, **extra))


class _FakeSlack:
    """The calls the client makes, answering from canned data."""

    def __init__(self) -> None:
        self.history_pages: list[list[dict[str, Any]]] = []
        self.replies: dict[str, list[dict[str, Any]]] = {}
        self.users = {
            "U1": {"real_name": "Ada Lovelace"},
            "U2": {"profile": {"display_name": "grace"}},
        }
        self.channels: list[dict[str, Any]] = []
        self.members: list[str] = []
        self.by_email: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail: dict[str, SlackApiError] = {}

    def _maybe_fail(self, method: str) -> None:
        if method in self.fail:
            raise self.fail[method]

    def auth_test(self) -> dict[str, Any]:
        self._maybe_fail("auth_test")
        return {
            "team_id": "T1",
            "team": "NVIDIA",
            "user_id": "UBOT",
            "url": "https://nvidia.slack.com/",
        }

    def users_conversations(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("users_conversations", params))
        return {"channels": self.channels}

    def conversations_members(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("conversations_members", params))
        self._maybe_fail("conversations_members")
        return {"members": self.members}

    def users_lookupByEmail(self, **params: Any) -> dict[str, Any]:  # noqa: N802
        self.calls.append(("users_lookupByEmail", params))
        self._maybe_fail("users_lookupByEmail")
        return {"user": self.by_email[params["email"]]}

    def conversations_history(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("conversations_history", params))
        self._maybe_fail("conversations_history")
        index = 0 if params.get("cursor") is None else int(params["cursor"])
        page = self.history_pages[index]
        more = index + 1 < len(self.history_pages)
        return {
            "messages": page,
            "response_metadata": {"next_cursor": str(index + 1) if more else ""},
        }

    def conversations_replies(self, **params: Any) -> dict[str, Any]:
        self.calls.append(("conversations_replies", params))
        self._maybe_fail("conversations_replies")
        return {"messages": self.replies[params["ts"]]}

    def users_info(self, user: str) -> dict[str, Any]:
        self.calls.append(("users_info", {"user": user}))
        if user not in self.users:
            raise _error("user_not_found")
        return {"user": {"id": user, **self.users[user]}}


def _client(fake: _FakeSlack) -> SlackApiClient:
    return SlackApiClient("xoxb-test", client=fake)  # type: ignore[arg-type]


def _threaded() -> _FakeSlack:
    fake = _FakeSlack()
    fake.history_pages = [
        [
            {
                "ts": _ROOT,
                "user": "U1",
                "text": "Deploy <@U2> failed, see <https://ci/x|the run>",
                "reply_count": 1,
                "latest_reply": _REPLY,
            },
            {"ts": "1765000050.000300", "subtype": "channel_join", "user": "U2"},
        ]
    ]
    fake.replies[_ROOT] = [
        {"ts": _ROOT, "user": "U1", "text": "root", "latest_reply": _REPLY},
        {"ts": _REPLY, "user": "U2", "text": "fixed &amp; redeployed"},
    ]
    return fake


def test_auth_test_names_the_workspace() -> None:
    assert _client(_threaded()).auth_test() == SlackWorkspace(
        "T1", "NVIDIA", "UBOT", "https://nvidia.slack.com/"
    )


def test_a_rejected_token_is_an_auth_error() -> None:
    fake = _threaded()
    fake.fail["auth_test"] = _error("invalid_auth")
    with pytest.raises(SlackAuthError) as raised:
        _client(fake).auth_test()
    assert raised.value.code == "invalid_auth"


def test_only_channels_the_bot_is_in_are_listed() -> None:
    fake = _FakeSlack()
    fake.channels = [
        {"id": "C2", "name": "b-private", "is_private": True},
        {"id": "C1", "name": "a-public"},
    ]
    channels = _client(fake).list_channels()
    assert [(c.id, c.is_private) for c in channels] == [("C1", False), ("C2", True)]
    # Only the bot's own channels are asked for, not every channel in the workspace.
    assert [name for name, _ in fake.calls] == ["users_conversations"]


def test_channel_members_are_slack_user_ids() -> None:
    fake = _FakeSlack()
    fake.members = ["U1", "U2", "UBOT"]
    assert _client(fake).channel_members("C1") == {"U1", "U2", "UBOT"}


def test_members_of_a_channel_the_bot_left_is_an_access_error() -> None:
    fake = _FakeSlack()
    fake.fail["conversations_members"] = _error("not_in_channel")
    with pytest.raises(SlackAccessError):
        _client(fake).channel_members("C1")


def test_a_user_is_found_by_email_unless_gone_or_a_bot() -> None:
    fake = _FakeSlack()
    fake.by_email = {
        "ada@nvidia.com": {"id": "U1"},
        "left@nvidia.com": {"id": "U2", "deleted": True},
        "bot@nvidia.com": {"id": "U3", "is_bot": True},
    }
    client = _client(fake)
    assert client.user_id_for_email("ada@nvidia.com") == "U1"
    assert client.user_id_for_email("left@nvidia.com") is None
    assert client.user_id_for_email("bot@nvidia.com") is None


def test_an_unknown_email_is_no_one_and_a_missing_scope_is_an_auth_error() -> None:
    fake = _FakeSlack()
    fake.fail["users_lookupByEmail"] = _error("users_not_found")
    assert _client(fake).user_id_for_email("nobody@nvidia.com") is None
    fake.fail["users_lookupByEmail"] = _error(
        "missing_scope", needed="users:read.email"
    )
    with pytest.raises(SlackAuthError, match="users:read.email"):
        _client(fake).user_id_for_email("ada@nvidia.com")


def test_a_thread_is_its_root_and_replies_with_names_and_utc_stamps() -> None:
    [thread] = list(_client(_threaded()).threads("C1", oldest=0))
    assert thread.thread_ts == _ROOT
    assert thread.latest_reply_ts == _VERSION
    root, reply = thread.messages
    assert (root.author, reply.author) == ("Ada Lovelace", "grace")
    assert (root.is_reply, reply.is_reply) == (False, True)
    assert reply.stamp == stamp(_REPLY) == "2025-12-06 05:48:20"
    assert reply.text == "fixed & redeployed"


def test_noise_subtypes_are_skipped() -> None:
    threads = list(_client(_threaded()).threads("C1", oldest=0))
    assert [t.thread_ts for t in threads] == [_ROOT]


def test_a_reply_also_sent_to_the_channel_is_kept_only_in_its_thread() -> None:
    fake = _threaded()
    fake.history_pages[0].append(
        {
            "ts": _REPLY,
            "thread_ts": _ROOT,
            "subtype": "thread_broadcast",
            "user": "U2",
            "text": "fixed & redeployed",
        }
    )
    seen: set[str] = set()
    threads = list(_client(fake).threads("C1", oldest=0, seen=seen))
    assert [t.thread_ts for t in threads] == [_ROOT] and seen == {_ROOT}


def test_a_deleted_older_reply_has_the_thread_fetched_again() -> None:
    fake = _threaded()
    fake.history_pages[0][0]["reply_count"] = 2
    fake.replies[_ROOT].insert(1, {"ts": "1765000090.000100", "text": "gone soon"})
    [first] = _client(fake).threads("C1", oldest=0)
    fake.history_pages[0][0]["reply_count"] = 1
    del fake.replies[_ROOT][1]
    [again] = _client(fake).threads(
        "C1", oldest=0, known_latest_reply={_ROOT: first.latest_reply_ts}
    )
    assert "gone soon" not in [m.text for m in again.messages]


def test_a_deleted_root_is_dropped_and_its_replies_kept() -> None:
    fake = _threaded()
    root = fake.history_pages[0][0]
    root.update(subtype="tombstone", text="This message was deleted.")
    fake.replies[_ROOT][0].update(subtype="tombstone", text="This message was deleted.")
    [thread] = _client(fake).threads(
        "C1", oldest=0, known_latest_reply={_ROOT: _VERSION}
    )
    assert thread.latest_reply_ts == f"{_VERSION}~deleted"
    assert [m.text for m in thread.messages] == ["fixed & redeployed"]


def test_a_thread_left_with_nothing_is_not_seen() -> None:
    fake = _FakeSlack()
    fake.history_pages = [
        [{"ts": _ROOT, "subtype": "tombstone", "text": "This message was deleted."}]
    ]
    seen: set[str] = set()
    assert list(_client(fake).threads("C1", oldest=0, seen=seen)) == []
    assert seen == set()


def test_history_is_followed_across_pages() -> None:
    fake = _threaded()
    fake.history_pages.insert(
        0, [{"ts": "1764000000.000100", "user": "U1", "text": "earlier"}]
    )
    found = [t.thread_ts for t in _client(fake).threads("C1", oldest=0)]
    assert found == ["1764000000.000100", _ROOT]


def test_replies_are_fetched_only_for_a_root_that_has_them() -> None:
    fake = _threaded()
    fake.history_pages = [[{"ts": "1.1", "user": "U1", "text": "alone"}]]
    list(_client(fake).threads("C1", oldest=0))
    assert not [call for call in fake.calls if call[0] == "conversations_replies"]


def test_an_unchanged_thread_is_not_fetched_again() -> None:
    fake = _threaded()
    found = list(
        _client(fake).threads("C1", oldest=0, known_latest_reply={_ROOT: _VERSION})
    )
    assert found == []
    assert not [call for call in fake.calls if call[0] == "conversations_replies"]


def test_a_thread_with_a_new_reply_is_fetched_again() -> None:
    fake = _threaded()
    found = list(
        _client(fake).threads("C1", oldest=0, known_latest_reply={_ROOT: "1.0"})
    )
    assert [t.thread_ts for t in found] == [_ROOT]


def test_a_thread_whose_root_was_edited_is_fetched_again() -> None:
    fake = _threaded()
    fake.history_pages[0][0]["edited"] = {"user": "U1", "ts": "1765000099.000000"}
    found = list(
        _client(fake).threads("C1", oldest=0, known_latest_reply={_ROOT: _VERSION})
    )
    assert [t.latest_reply_ts for t in found] == [f"{_VERSION}~1765000099.000000"]
    again = list(
        _client(fake).threads(
            "C1", oldest=0, known_latest_reply={_ROOT: found[0].latest_reply_ts}
        )
    )
    assert again == []


def test_every_root_in_the_window_is_seen_changed_or_not() -> None:
    fake = _threaded()
    seen: set[str] = set()
    list(
        _client(fake).threads(
            "C1", oldest=0, known_latest_reply={_ROOT: _VERSION}, seen=seen
        )
    )
    assert seen == {_ROOT}


def test_the_window_is_sent_as_epoch_seconds() -> None:
    fake = _threaded()
    list(_client(fake).threads("C1", oldest=1765000000.0, latest=1765100000.0))
    history = next(p for name, p in fake.calls if name == "conversations_history")
    assert history["oldest"] == "1765000000.000000"
    assert history["latest"] == "1765100000.000000"
    assert history.get("inclusive", False) is True


@pytest.mark.parametrize("code", ["not_in_channel", "channel_not_found"])
def test_a_channel_the_bot_cannot_read_raises_one_access_error(code: str) -> None:
    fake = _threaded()
    fake.fail["conversations_history"] = _error(code)
    with pytest.raises(SlackAccessError) as raised:
        list(_client(fake).threads("C9", oldest=0))
    assert (raised.value.channel_id, raised.value.code) == ("C9", code)


def test_a_missing_scope_names_what_is_needed() -> None:
    fake = _threaded()
    fake.fail["conversations_history"] = _error(
        "missing_scope", needed="channels:history"
    )
    with pytest.raises(SlackAuthError) as raised:
        list(_client(fake).threads("C1", oldest=0))
    assert raised.value.needed == "channels:history"


def test_any_other_error_is_raised_not_retried() -> None:
    fake = _threaded()
    fake.fail["conversations_history"] = _error("internal_error")
    with pytest.raises(SlackApiError):
        list(_client(fake).threads("C1", oldest=0))
    assert len([c for c in fake.calls if c[0] == "conversations_history"]) == 1


def test_a_vanished_thread_is_none() -> None:
    fake = _threaded()
    fake.fail["conversations_replies"] = _error("thread_not_found")
    assert _client(fake).thread("C1", _ROOT) is None


def test_one_thread_can_be_read_by_its_ts() -> None:
    thread = _client(_threaded()).thread("C1", _ROOT)
    assert thread is not None and len(thread.messages) == 2


def test_each_user_is_asked_of_slack_once() -> None:
    fake = _threaded()
    list(_client(fake).threads("C1", oldest=0))
    asked = [p["user"] for name, p in fake.calls if name == "users_info"]
    assert sorted(asked) == sorted(set(asked))


def test_an_unknown_user_keeps_their_id_instead_of_failing_the_thread() -> None:
    fake = _threaded()
    fake.history_pages = [[{"ts": "1.1", "user": "UGONE", "text": "hi"}]]
    [thread] = list(_client(fake).threads("C1", oldest=0))
    assert thread.messages[0].author == "UGONE"


def test_a_post_with_no_user_and_a_workflow_bot_is_authorless() -> None:
    fake = _threaded()
    fake.history_pages = [
        [
            {
                "ts": "1.1",
                "subtype": "bot_message",
                "bot_profile": {"name": "Workflow"},
                "text": ":update: Grace Hopper",
            },
            {
                "ts": "2.1",
                "subtype": "bot_message",
                "username": "CI bot",
                "text": "build green",
            },
        ]
    ]
    first, second = list(_client(fake).threads("C1", oldest=0))
    assert first.messages[0].author == "Unknown User"
    assert second.messages[0].author == "CI bot"


def test_permalink_drops_the_dot() -> None:
    workspace = SlackWorkspace("T1", "NVIDIA", "UBOT", "https://nvidia.slack.com/")
    link = _client(_FakeSlack()).permalink(workspace, "C1", _ROOT)
    assert link == "https://nvidia.slack.com/archives/C1/p1765000000000100"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("hi <@U1>", "hi @Ada"),
        ("see <#C1|general>", "see #general"),
        ("<https://x.io|docs>", "docs (https://x.io)"),
        ("<https://x.io>", "https://x.io"),
        ("<!subteam^S1|@oncall> look", "@oncall look"),
        ("<!subteam^S1> look", "look"),
        ("<!here> deploy", "deploy"),
        ("a &lt; b &amp;&amp; c &gt; d", "a < b && c > d"),
    ],
)
def test_slack_markup_becomes_plain_text(raw: str, expected: str) -> None:
    assert render_text(raw, lambda _id: "Ada") == expected
