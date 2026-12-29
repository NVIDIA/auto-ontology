# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.conversations.sources.slack_api`.

The cached threads are faked. What is tested is that a channel read live comes
out as the turns the same channel gets from an export, since the two share
everything after the fetch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.conversations.slack_api import stamp
from auto_ontology.conversations.sources import create_source
from auto_ontology.conversations.sources import slack_api as mod
from auto_ontology.conversations.sources.slack import SlackSource

_CHANNEL = {"id": "cs-1", "connection_id": "conn-1", "channel_id": "C9"}
_CONNECTION = {
    "id": "conn-1",
    "team_id": "T1",
    "workspace_url": "https://nvidia.slack.com/",
}

_MONDAY = "1765180800.000100"  # 2025-12-08 08:00:00 UTC
_MONDAY_REPLY = "1765181400.000200"
_TUESDAY = "1765267200.000300"  # 2025-12-09 08:00:00 UTC
_ASSIGNED_EARLY = "1765180000.000050"  # a reply stamped before its root


def _msg(ts: str, author: str, text: str, *, reply: bool = False) -> dict[str, Any]:
    return {"ts": ts, "author": author, "text": text, "is_reply": reply}


def _thread(ts: str, *messages: dict[str, Any]) -> dict[str, Any]:
    return {
        "thread_ts": ts,
        "latest_reply_ts": messages[-1]["ts"],
        "messages": list(messages),
    }


@pytest.fixture
def cached(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    monkeypatch.setattr(mod.slack_dal, "get_channel", lambda _id: _CHANNEL)
    monkeypatch.setattr(mod.slack_dal, "get_connection", lambda _id: _CONNECTION)
    monkeypatch.setattr(mod.slack_dal, "channel_threads", lambda _id: rows)
    return rows


def _source() -> mod.SlackApiSource:
    return mod.SlackApiSource("cs-1")


def _turns() -> list[Any]:
    source = _source()
    return source.get_turns(source.conversation_id)


def test_a_conversation_is_a_channel_named_by_ids(cached: list[dict[str, Any]]) -> None:
    assert _source().get_conversations() == ["slack:T1:C9"]


def test_it_reports_its_key_and_stores_the_format_slack(
    cached: list[dict[str, Any]],
) -> None:
    assert _source().source == "slack_live"
    assert mod.STORED_SOURCE == "slack"


def test_one_turn_per_thread_dated_from_its_earliest_message(
    cached: list[dict[str, Any]],
) -> None:
    cached += [
        _thread(
            _MONDAY,
            _msg(_MONDAY, "Ada", "deploy failed"),
            _msg(_MONDAY_REPLY, "Grace", "rolled back", reply=True),
        ),
        _thread(_TUESDAY, _msg(_TUESDAY, "Ada", "all green")),
    ]
    first, second = _turns()
    assert first.question == f"{stamp(_MONDAY)} Ada: deploy failed"
    assert first.answer == f"Reply {stamp(_MONDAY_REPLY)} Grace: rolled back"
    assert first.session_index != second.session_index
    assert (first.time_anchor, second.time_anchor) == (
        "December-08-2025",
        "December-09-2025",
    )


def test_a_thread_is_dated_by_its_earliest_message_not_its_root(
    cached: list[dict[str, Any]],
) -> None:
    cached.append(
        _thread(
            _MONDAY,
            _msg(_MONDAY, "Ada", "root"),
            _msg(_ASSIGNED_EARLY, "Grace", "first", reply=True),
        )
    )
    [turn] = _turns()
    assert turn.time_anchor == "December-08-2025"


def test_secrets_in_cached_text_are_redacted_again_when_rendered(
    cached: list[dict[str, Any]],
) -> None:
    cached.append(_thread(_MONDAY, _msg(_MONDAY, "Ada", "the password is hunter22xx")))
    [turn] = _turns()
    assert "hunter22xx" not in turn.question and "[REDACTED]" in turn.question


def test_the_workflow_app_is_named_from_its_body_and_its_reminder_dropped(
    cached: list[dict[str, Any]],
) -> None:
    cached += [
        _thread(
            _MONDAY, _msg(_MONDAY, "Unknown User", ":update: Grace Hopper\nshipped it")
        ),
        _thread(
            _TUESDAY, _msg(_TUESDAY, "Unknown User", "Please post your daily update")
        ),
    ]
    [turn] = _turns()
    assert turn.question == f"{stamp(_MONDAY)} Grace Hopper: shipped it"


def test_metadata_has_a_permalink_per_turn(cached: list[dict[str, Any]]) -> None:
    cached.append(_thread(_MONDAY, _msg(_MONDAY, "Ada", "hi")))
    [row] = _source().thread_metadata("slack:T1:C9")
    assert (
        row["thread_link"] == "https://nvidia.slack.com/archives/C9/p1765180800000100"
    )
    assert (row["author"], row["reply_count"], row["day"]) == ("Ada", 0, "2025-12-08")


def test_another_channels_id_is_refused(cached: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError, match="not this channel's"):
        _source().get_turns("slack:T1:C_OTHER")


def test_a_channel_that_is_not_chosen_is_refused_when_asked_not_when_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mod.slack_dal, "get_channel", lambda _id: None)
    source = mod.SlackApiSource("missing")
    with pytest.raises(ValueError, match="no Slack channel"):
        source.get_conversations()


def test_it_is_in_the_registry(cached: list[dict[str, Any]]) -> None:
    assert create_source("slack_live", "cs-1").source == "slack_live"


def test_a_live_channel_and_its_export_come_out_as_the_same_turns(
    cached: list[dict[str, Any]], tmp_path: Path
) -> None:
    threads = [
        _thread(
            _MONDAY,
            _msg(_MONDAY, "Ada", "deploy failed"),
            _msg(_MONDAY_REPLY, "Grace", "rolled back", reply=True),
        ),
        _thread(_TUESDAY, _msg(_TUESDAY, "Ada", "all green")),
    ]
    cached += threads
    records = []
    for thread in threads:
        lines = [
            f"{'Reply ' if m['is_reply'] else ''}{stamp(m['ts'])} {m['author']}: {m['text']}"
            for m in thread["messages"]
        ]
        records.append(
            {"text": "\n".join(lines), "source": {"ts": thread["thread_ts"]}}
        )
    channel = tmp_path / "export" / "C9"
    channel.mkdir(parents=True)
    (channel / "C9.json").write_text(json.dumps({"records": records}))

    assert _turns() == SlackSource(tmp_path).get_turns("C9")
