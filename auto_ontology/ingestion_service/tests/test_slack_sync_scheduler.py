# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.ingestion_service.slack_sync_scheduler`.

Slack, the store and the upload service are faked; what is tested is what a
pass fetches, what it keeps, when it writes a transcript, and what it leaves
alone.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from slack_sdk.errors import SlackApiError

from auto_ontology.conversations.slack_api import (
    SlackAccessError,
    SlackAuthError,
    SlackMessage,
    SlackThread,
)
from auto_ontology.ingestion_service import slack_sync_scheduler as mod

_NOW = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
#: Two roots inside the week before _NOW, so a trailing window holds both.
_TS = f"{(_NOW - timedelta(days=2)).timestamp():.6f}"
_TS_B = f"{(_NOW - timedelta(days=1)).timestamp():.6f}"


def _thread(ts: str, text: str = "hi", latest: str | None = None) -> SlackThread:
    return SlackThread(
        "C1", ts, latest or ts, (SlackMessage(ts, "Ada", text, is_reply=False),)
    )


class _FakeClient:
    """Answers ``threads`` from a list, honouring ``known_latest_reply`` and ``seen``."""

    def __init__(self, threads: list[SlackThread]) -> None:
        self.threads_ = threads
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None
        self.members: set[str] = set()
        self.emails: dict[str, str] = {}
        self.lookups: list[str] = []
        self.lookup_error: Exception | None = None

    def channel_members(self, channel_id: str) -> set[str]:
        return set(self.members)

    def user_id_for_email(self, email: str) -> str | None:
        self.lookups.append(email)
        if self.lookup_error is not None:
            raise self.lookup_error
        return self.emails.get(email)

    def threads(self, channel_id: str, **kw: Any) -> Iterator[SlackThread]:
        self.calls.append({"channel_id": channel_id, **kw})
        if self.error is not None:
            raise self.error
        for thread in self.threads_:
            kw["seen"].add(thread.thread_ts)
            if kw["known_latest_reply"].get(thread.thread_ts) == thread.latest_reply_ts:
                continue
            yield thread


class _World:
    """The tables a pass reads and writes, and the transcripts it writes."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.connections = [
            {"id": "conn-1", "name": "nvidia", "team_id": "T1", "workspace_url": ""}
        ]
        self.channels: dict[str, dict[str, Any]] = {}
        self.cache: dict[str, dict[str, dict[str, Any]]] = {}
        self.fetched_at: dict[str, datetime] = {}
        self.uploads: list[dict[str, Any]] = []
        self.remembered: list[dict[str, Any]] = []
        self.tokens: dict[str, str | None] = {"nvidia": "xoxb-test"}
        self.remember_error: Exception | None = None
        self.app_users: list[dict[str, str]] = []
        self.links: dict[str, dict[str, Any]] = {}
        self.readers: dict[str, set[str]] = {}
        self.forgotten: list[str] = []
        self.forget_error: Exception | None = None
        self.lock_free = True
        self.lock_waits: list[bool] = []
        self.during_remember: Callable[[], None] | None = None
        self.flag_on: Callable[[], bool] = lambda: True
        monkeypatch.setattr(
            mod, "is_memory_source_enabled", lambda _key: self.flag_on()
        )
        d = mod.slack_dal
        monkeypatch.setattr(d, "sync_lock", self._lock)
        monkeypatch.setattr(d, "verified_users", lambda: self.app_users)
        monkeypatch.setattr(d, "user_links", lambda cid: dict(self.links))
        monkeypatch.setattr(d, "set_user_link", self._link)
        monkeypatch.setattr(
            d,
            "set_channel_readers",
            lambda sid, ids: self.readers.update({sid: set(ids)}),
        )
        monkeypatch.setattr(d, "list_connections", lambda: self.connections)
        monkeypatch.setattr(
            d, "list_channels", lambda connection_id=None: list(self.channels.values())
        )
        monkeypatch.setattr(d, "get_channel", lambda sid: self.channels.get(sid))
        monkeypatch.setattr(
            d,
            "get_connection",
            lambda cid: next((c for c in self.connections if c["id"] == cid), None),
        )
        monkeypatch.setattr(
            d,
            "known_latest_replies",
            lambda sid: {
                ts: t["latest_reply_ts"] for ts, t in self.cache.get(sid, {}).items()
            },
        )
        monkeypatch.setattr(d, "delete_threads", self._delete)
        monkeypatch.setattr(d, "store_threads", self._store)
        monkeypatch.setattr(d, "latest_fetch", lambda sid: self.fetched_at.get(sid))
        monkeypatch.setattr(
            d,
            "channel_threads",
            lambda sid: sorted(
                self.cache.get(sid, {}).values(), key=lambda t: t["thread_ts"]
            ),
        )
        monkeypatch.setattr(d, "record_sync", self._record)
        monkeypatch.setattr(d, "set_channel_enabled", self._enable)
        monkeypatch.setattr(d, "turn_off_unreadable", self._turn_off)
        monkeypatch.setattr(mod, "read_token", lambda name: self.tokens.get(name))
        monkeypatch.setattr(mod.uploads_dal, "list_uploads", lambda: self.uploads)
        monkeypatch.setattr(
            mod.uploads_service, "remember_conversation", self._remember
        )
        monkeypatch.setattr(
            mod.uploads_service, "delete_conversation_upload", self._forget
        )

    def add_channel(self, sid: str = "cs-1", **values: Any) -> dict[str, Any]:
        channel = {
            "id": sid,
            "connection_id": "conn-1",
            "channel_id": "C1",
            "channel_name": "general",
            "database_name": "sales",
            "created_by": "user-1",
            "enabled": True,
            "oldest_ts": None,
            "status": "idle",
            "unreadable_since": None,
            **values,
        }
        self.channels[sid] = channel
        return channel

    @contextmanager
    def _lock(self, sid: str, *, wait: bool = False) -> Iterator[bool]:
        self.lock_waits.append(wait)
        yield wait or self.lock_free

    def _delete(self, sid: str, ts: list[str], *, now: datetime) -> int:
        gone = [t for t in ts if self.cache.get(sid, {}).pop(t, None) is not None]
        if gone and self.cache.get(sid):
            self.fetched_at[sid] = now
        elif not self.cache.get(sid):
            self.fetched_at.pop(sid, None)
        return len(gone)

    def _forget(
        self, upload_id: str, *, attempt: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        if self.forget_error is not None:
            raise self.forget_error
        row = next((u for u in self.uploads if u["id"] == upload_id), None)
        if attempt is not None and row != attempt:
            return None
        self.forgotten.append(upload_id)
        self.uploads = [u for u in self.uploads if u["id"] != upload_id]
        return row

    def _store(
        self,
        sid: str,
        threads: list[dict[str, Any]],
        *,
        oldest_ts: str | None,
        now: datetime,
    ) -> int:
        for thread in threads:
            self.cache.setdefault(sid, {})[thread["thread_ts"]] = thread
        if threads:
            self.fetched_at[sid] = now
        if oldest_ts is not None:
            self.channels[sid]["oldest_ts"] = oldest_ts
        return len(self.cache.get(sid, {}))

    def _record(
        self,
        sid: str,
        *,
        status: str,
        now: datetime,
        error: str | None = None,
        oldest_ts: str | None = None,
        unreadable_since: Any = mod.slack_dal._UNSET,
    ) -> None:
        channel = self.channels[sid]
        channel.update(status=status, error=error)
        if unreadable_since is not mod.slack_dal._UNSET:
            channel["unreadable_since"] = unreadable_since

    def _link(self, cid: str, user_id: str, **values: Any) -> None:
        self.links[user_id] = {"user_id": user_id, **values}

    def _enable(self, sid: str, enabled: bool) -> None:
        self.channels[sid]["enabled"] = enabled

    def _turn_off(self, sid: str, *, before: datetime) -> bool:
        channel = self.channels.get(sid)
        since = channel and channel.get("unreadable_since")
        if not (channel and channel["enabled"] and since and since <= before):
            return False
        channel["enabled"] = False
        self.readers[sid] = set()
        return True

    def _remember(self, turns: list[Any], **kw: Any) -> dict[str, Any]:
        if self.remember_error is not None:
            raise self.remember_error
        if self.during_remember is not None:
            self.during_remember()
        self.remembered.append({"turns": turns, **kw})
        self.uploads = [
            {
                "id": f"up-{len(self.remembered)}",
                "origin": "slack",
                "conversation_id": kw["transcript"],
                "database_name": kw["scope"],
                "status": "ingested",
                "turns": len(turns),
                "uploaded_at": _NOW,
                "source_version": kw["source_version"],
            }
        ]
        return {}


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    return _World(monkeypatch)


def _pass(
    world: _World, client: _FakeClient, *, now: datetime = _NOW, **kw: Any
) -> mod.SyncResult:
    return mod.sync_slack_channels(now=now, client_for=lambda _token: client, **kw)  # type: ignore[arg-type,return-value]


def test_a_first_sync_reads_the_backfill_window_keeps_the_threads_and_remembers(
    world: _World,
) -> None:
    channel = world.add_channel()
    client = _FakeClient([_thread(_TS)])
    result = _pass(world, client)
    assert result == mod.SyncResult(fetched=1, remembered=1)
    assert client.calls[0]["oldest"] == (_NOW - mod.DEFAULT_BACKFILL).timestamp()
    assert list(world.cache["cs-1"]) == [_TS]
    assert channel["oldest_ts"] == f"{_NOW.timestamp():.6f}"
    assert channel["status"] == "ok"
    [written] = world.remembered
    assert (
        written["scope"],
        written["owner"],
        written["origin"],
        written["source"],
    ) == (
        "sales",
        "user-1",
        "slack",
        "slack",
    )
    assert (
        written["transcript"] == "slack:T1:C1" and written["label"] == "Slack #general"
    )


def test_secrets_are_redacted_before_a_thread_is_kept(world: _World) -> None:
    world.add_channel()
    _pass(world, _FakeClient([_thread(_TS, "the password is hunter22xx")]))
    kept = world.cache["cs-1"][_TS]["messages"][0]["text"]
    assert "hunter22xx" not in kept and "[REDACTED]" in kept


def test_a_later_pass_rescans_a_trailing_week_not_only_since_the_watermark(
    world: _World,
) -> None:
    world.add_channel(oldest_ts=f"{(_NOW - timedelta(minutes=5)).timestamp():.6f}")
    client = _FakeClient([])
    _pass(world, client)
    assert client.calls[0]["oldest"] == (_NOW - mod.LOOKBACK).timestamp()


def test_a_watermark_older_than_a_week_is_kept(world: _World) -> None:
    old = _NOW - timedelta(days=10)
    world.add_channel(oldest_ts=f"{old.timestamp():.6f}")
    client = _FakeClient([])
    _pass(world, client)
    assert client.calls[0]["oldest"] == pytest.approx(old.timestamp())


def test_a_since_date_overrides_the_window(world: _World) -> None:
    world.add_channel(oldest_ts=f"{_NOW.timestamp():.6f}")
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    client = _FakeClient([])
    _pass(world, client, since=since)
    assert client.calls[0]["oldest"] == since.timestamp()


def test_a_backfill_reads_unchanged_threads_again(world: _World) -> None:
    world.add_channel()
    _pass(world, _FakeClient([_thread(_TS)]))
    edited = _FakeClient([_thread(_TS, "edited in place")])
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert _pass(world, edited, now=_NOW + timedelta(hours=1), since=since).fetched
    assert edited.calls[0]["known_latest_reply"] == {}
    assert world.cache["cs-1"][_TS]["messages"][0]["text"] == "edited in place"


def test_a_backfill_waits_for_a_pass_already_syncing_the_channel(
    world: _World,
) -> None:
    world.add_channel()
    world.lock_free = False
    client = _FakeClient([_thread(_TS)])
    assert _pass(world, client).fetched == 0
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert _pass(world, client, since=since).fetched == 1
    assert world.lock_waits == [False, True]


def test_an_unchanged_channel_is_not_written_again(world: _World) -> None:
    world.add_channel()
    client = _FakeClient([_thread(_TS)])
    _pass(world, client)
    later = _NOW + timedelta(hours=7)
    result = _pass(world, client, now=later)
    assert result.remembered == 0 and len(world.remembered) == 1


def test_a_changed_channel_waits_out_the_interval_then_is_written(
    world: _World,
) -> None:
    world.add_channel()
    _pass(world, _FakeClient([_thread(_TS)]))
    changed = _FakeClient([_thread(_TS, latest=_TS_B)])
    soon = _NOW + timedelta(minutes=30)
    assert _pass(world, changed, now=soon).remembered == 0
    due = _NOW + mod.REMEMBER_EVERY + timedelta(minutes=1)
    assert _pass(world, changed, now=due).remembered == 1
    assert len(world.remembered) == 2


def test_a_thread_slack_no_longer_lists_is_forgotten(world: _World) -> None:
    world.add_channel()
    _pass(world, _FakeClient([_thread(_TS), _thread(_TS_B)]))
    _pass(world, _FakeClient([_thread(_TS)]), now=_NOW + timedelta(hours=1))
    assert list(world.cache["cs-1"]) == [_TS]


def test_a_thread_older_than_the_window_is_not_taken_for_deleted(world: _World) -> None:
    world.add_channel()
    ancient = "1700000000.000100"
    world.cache["cs-1"] = {
        ancient: {"thread_ts": ancient, "latest_reply_ts": ancient, "messages": []}
    }
    _pass(world, _FakeClient([]))
    assert ancient in world.cache["cs-1"]


def test_a_sync_keeps_threads_newer_than_its_history_window(world: _World) -> None:
    world.add_channel()
    later = _NOW + timedelta(seconds=1)
    newer = f"{later.timestamp():.6f}"
    _pass(world, _FakeClient([_thread(_TS), _thread(newer)]), now=later)

    # A worker with an earlier clock cannot see the newer thread in its scan.
    _pass(world, _FakeClient([]), now=_NOW)

    assert list(world.cache["cs-1"]) == [newer]


def test_a_channel_the_bot_is_not_in_needs_an_invite_and_the_rest_go_on(
    world: _World,
) -> None:
    blocked = world.add_channel("cs-1")
    world.add_channel("cs-2", channel_id="C2")
    client = _FakeClient([_thread(_TS)])
    real = client.threads

    def threads(channel_id: str, **kw: Any) -> Iterator[SlackThread]:
        if channel_id == "C1":
            raise SlackAccessError("C1", "not_in_channel")
        return real(channel_id, **kw)

    client.threads = threads  # type: ignore[method-assign]
    result = _pass(world, client)
    assert (result.needs_invite, result.fetched) == (1, 1)
    assert blocked["status"] == "needs_invite" and blocked["unreadable_since"] == _NOW
    assert world.channels["cs-2"]["status"] == "ok"


def test_the_unreadable_clock_keeps_its_first_time(world: _World) -> None:
    first = _NOW - timedelta(days=2)
    channel = world.add_channel(unreadable_since=first)
    client = _FakeClient([])
    client.error = SlackAccessError("C1", "channel_not_found")
    _pass(world, client)
    assert channel["unreadable_since"] == first


def test_reading_again_clears_the_unreadable_clock(world: _World) -> None:
    channel = world.add_channel(
        unreadable_since=_NOW - timedelta(days=2), status="needs_invite"
    )
    _pass(world, _FakeClient([_thread(_TS)]))
    assert channel["unreadable_since"] is None and channel["status"] == "ok"


def test_a_channel_unreadable_past_the_grace_stops_syncing_and_keeps_what_it_has(
    world: _World,
) -> None:
    channel = world.add_channel(
        unreadable_since=_NOW - mod.UNREADABLE_GRACE - timedelta(hours=1)
    )
    world.cache["cs-1"] = {
        _TS: {"thread_ts": _TS, "latest_reply_ts": _TS, "messages": []}
    }
    client = _FakeClient([])
    client.error = SlackAccessError("C1", "not_in_channel")
    result = _pass(world, client)
    assert result.needs_invite == 1 and len(client.calls) == 1
    assert channel["enabled"] is False
    assert _TS in world.cache["cs-1"] and "turned off" in channel["error"]


def test_a_channel_readable_again_after_the_grace_is_not_turned_off(
    world: _World,
) -> None:
    """Invited while syncing was paused: the first read is tried, and works."""
    channel = world.add_channel(
        unreadable_since=_NOW - mod.UNREADABLE_GRACE - timedelta(days=1),
        status="needs_invite",
    )
    result = _pass(world, _FakeClient([_thread(_TS)]))
    assert (result.needs_invite, result.fetched) == (0, 1)
    assert channel["enabled"] is True and channel["unreadable_since"] is None


def test_a_connection_with_no_token_fails_its_channels_only(world: _World) -> None:
    world.connections.append(
        {"id": "conn-2", "name": "other", "team_id": "T2", "workspace_url": ""}
    )
    world.tokens["other"] = None
    bare = world.add_channel("cs-1", connection_id="conn-2")
    world.add_channel("cs-2", channel_id="C2")
    result = _pass(world, _FakeClient([_thread(_TS)]))
    assert (result.failed, result.fetched) == (1, 1)
    assert bare["status"] == "failed" and "No bot token" in bare["error"]


def test_a_rejected_token_fails_the_channel_with_slacks_reason(world: _World) -> None:
    channel = world.add_channel()
    client = _FakeClient([])
    client.error = SlackAuthError("token_revoked")
    assert _pass(world, client).failed == 1
    assert "token_revoked" in channel["error"]


def test_any_other_error_fails_the_channel_and_keeps_its_watermark(
    world: _World,
) -> None:
    channel = world.add_channel(oldest_ts="5.5")
    client = _FakeClient([])
    client.error = RuntimeError("boom")
    assert _pass(world, client).failed == 1
    assert channel["status"] == "failed" and "boom" in channel["error"]
    assert channel["oldest_ts"] == "5.5"


def test_a_channel_with_no_owner_is_not_remembered(world: _World) -> None:
    channel = world.add_channel(created_by=None)
    result = _pass(world, _FakeClient([_thread(_TS)]))
    assert result.failed == 1 and not world.remembered
    assert "no owner" in channel["error"]


def test_a_transcript_held_by_a_build_is_a_wait_not_a_failure(world: _World) -> None:
    channel = world.add_channel()
    world.remember_error = mod.uploads_service.UploadInProgressError(
        "sales", "slack:T1:C1"
    )
    result = _pass(world, _FakeClient([_thread(_TS)]))
    assert (result.failed, result.remembered) == (0, 0)
    assert channel["status"] == "ok"
    world.remember_error = None
    assert (
        _pass(
            world, _FakeClient([_thread(_TS)]), now=_NOW + timedelta(hours=1)
        ).remembered
        == 1
    )


def test_a_disabled_channel_is_left_alone(world: _World) -> None:
    world.add_channel(enabled=False)
    client = _FakeClient([_thread(_TS)])
    assert _pass(world, client) == mod.SyncResult()
    assert client.calls == []


def test_one_channel_can_be_asked_for(world: _World) -> None:
    world.add_channel("cs-1")
    world.add_channel("cs-2", channel_id="C2")
    client = _FakeClient([_thread(_TS)])
    _pass(world, client, only="cs-2")
    assert [call["channel_id"] for call in client.calls] == ["C2"]


def test_fetching_without_remembering_writes_no_transcript(world: _World) -> None:
    world.add_channel()
    _pass(world, _FakeClient([_thread(_TS)]), remember=False)
    assert not world.remembered and world.cache["cs-1"]


def test_an_empty_channel_writes_no_transcript(world: _World) -> None:
    world.add_channel()
    result = _pass(world, _FakeClient([]))
    assert result.remembered == 0 and not world.remembered


@pytest.mark.parametrize(
    ("row", "version", "expected"),
    [
        (None, None, False),
        (None, _NOW, True),
        (
            {
                "status": "failed",
                "turns": 0,
                "uploaded_at": _NOW,
                "source_version": _NOW,
            },
            _NOW,
            True,
        ),
        (
            {
                "status": "ready",
                "turns": 3,
                "uploaded_at": _NOW,
                "source_version": _NOW,
            },
            _NOW,
            False,
        ),
        (
            {
                "status": "ready",
                "turns": 3,
                "uploaded_at": _NOW - timedelta(hours=1),
                "source_version": _NOW - timedelta(hours=1),
            },
            _NOW,
            False,
        ),
        (
            {
                "status": "ready",
                "turns": 3,
                "uploaded_at": _NOW - timedelta(days=1),
                "source_version": _NOW - timedelta(days=1),
            },
            _NOW,
            True,
        ),
        (
            {
                "status": "ready",
                "turns": 3,
                "uploaded_at": _NOW - timedelta(days=1),
                "source_version": None,
            },
            _NOW,
            True,
        ),
    ],
)
def test_when_a_transcript_is_due(
    row: dict[str, Any] | None, version: datetime | None, expected: bool
) -> None:
    assert mod.should_remember(row, version=version, now=_NOW) is expected


def test_the_scheduler_does_nothing_while_its_flag_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[bool] = []
    monkeypatch.setattr(mod, "is_memory_source_enabled", lambda _key: False)
    monkeypatch.setattr(mod, "sync_slack_channels", lambda **_kw: ran.append(True))
    asyncio.run(mod.SlackSyncScheduler()._run_once())
    assert ran == []


def test_the_scheduler_starts_a_graph_build_when_something_was_remembered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[bool] = []
    monkeypatch.setattr(mod, "is_memory_source_enabled", lambda _key: True)
    monkeypatch.setattr(
        mod,
        "sync_slack_channels",
        lambda **_kw: mod.SyncResult(fetched=1, remembered=1),
    )
    asyncio.run(
        mod.SlackSyncScheduler(on_remembered=lambda: built.append(True))._run_once()
    )
    assert built == [True]


def test_a_channels_readers_are_the_app_users_among_its_members(
    world: _World,
) -> None:
    world.add_channel()
    world.app_users = [
        {"id": "ada", "email": "ada@nvidia.com"},
        {"id": "grace", "email": "grace@nvidia.com"},
        {"id": "nobody", "email": "nobody@nvidia.com"},
    ]
    client = _FakeClient([_thread(_TS)])
    client.emails = {"ada@nvidia.com": "U1", "grace@nvidia.com": "U2"}
    client.members = {"U1", "UBOT"}

    _pass(world, client)

    assert world.readers == {"cs-1": {"ada"}}
    assert world.links["nobody"]["slack_user_id"] is None


def test_a_member_who_left_stops_being_a_reader_at_the_next_pass(
    world: _World,
) -> None:
    world.add_channel()
    world.app_users = [{"id": "ada", "email": "ada@nvidia.com"}]
    client = _FakeClient([_thread(_TS)])
    client.emails = {"ada@nvidia.com": "U1"}
    client.members = {"U1"}
    _pass(world, client)
    client.members = set()

    _pass(world, client, now=_NOW + timedelta(minutes=30))

    assert world.readers == {"cs-1": set()}


def test_an_email_is_looked_up_once_a_day_or_when_it_changes(world: _World) -> None:
    world.add_channel()
    world.app_users = [{"id": "ada", "email": "ada@nvidia.com"}]
    client = _FakeClient([_thread(_TS)])
    client.emails = {"ada@nvidia.com": "U1", "ada@example.com": "U9"}

    _pass(world, client)
    _pass(world, client, now=_NOW + timedelta(hours=1))
    assert client.lookups == ["ada@nvidia.com"]

    world.app_users = [{"id": "ada", "email": "ada@example.com"}]
    _pass(world, client, now=_NOW + timedelta(hours=2))
    _pass(world, client, now=_NOW + mod.LINK_RECHECK + timedelta(hours=3))
    assert client.lookups == ["ada@nvidia.com", "ada@example.com", "ada@example.com"]


def test_a_token_without_the_email_scope_fails_the_channel_and_names_it(
    world: _World,
) -> None:
    channel = world.add_channel()
    world.app_users = [{"id": "ada", "email": "ada@nvidia.com"}]
    client = _FakeClient([_thread(_TS)])
    client.lookup_error = SlackAuthError("missing_scope", "users:read.email")

    result = _pass(world, client)

    assert result.failed == 1
    assert channel["status"] == "failed"
    assert "users:read.email" in channel["error"]
    assert world.readers == {"cs-1": set()} and world.remembered == []


def _readers_before(world: _World, client: _FakeClient) -> None:
    """A first pass that makes ada a reader of cs-1."""
    world.app_users = [{"id": "ada", "email": "ada@nvidia.com"}]
    client.emails = {"ada@nvidia.com": "U1"}
    client.members = {"U1"}
    _pass(world, client)
    assert world.readers == {"cs-1": {"ada"}}


def test_a_failed_lookup_leaves_users_as_last_linked_and_syncs_on(
    world: _World,
) -> None:
    world.add_channel()
    client = _FakeClient([_thread(_TS)])
    _readers_before(world, client)
    world.app_users.append({"id": "bob", "email": "bob@nvidia.com"})
    client.lookup_error = SlackApiError(
        "lookup failed", {"ok": False, "error": "invalid_arguments"}
    )
    later = _NOW + mod.LINK_RECHECK + timedelta(minutes=1)
    result = _pass(world, client, now=later)
    assert (result.failed, result.fetched) == (0, 1)
    assert world.readers == {"cs-1": {"ada"}} and "bob" not in world.links


def test_a_rate_limited_lookup_stops_the_pass(world: _World) -> None:
    world.add_channel()
    world.app_users = [{"id": "ada", "email": "ada@nvidia.com"}]
    client = _FakeClient([_thread(_TS)])
    client.lookup_error = SlackApiError(
        "rate limited", {"ok": False, "error": "ratelimited"}
    )
    assert _pass(world, client).failed == 1 and client.calls == []


def test_a_channel_the_bot_was_removed_from_has_no_readers(world: _World) -> None:
    world.add_channel()
    client = _FakeClient([_thread(_TS)])
    _readers_before(world, client)
    client.error = SlackAccessError("C1", "not_in_channel")
    assert _pass(world, client, now=_NOW + timedelta(minutes=30)).needs_invite == 1
    assert world.readers == {"cs-1": set()}


def test_a_revoked_token_leaves_a_channel_no_readers(world: _World) -> None:
    world.add_channel()
    client = _FakeClient([_thread(_TS)])
    _readers_before(world, client)
    client.error = SlackAuthError("token_revoked")
    assert _pass(world, client, now=_NOW + timedelta(minutes=30)).failed == 1
    assert world.readers == {"cs-1": set()}


def test_a_lost_token_leaves_a_channel_no_readers(world: _World) -> None:
    world.add_channel()
    client = _FakeClient([_thread(_TS)])
    _readers_before(world, client)
    world.tokens["nvidia"] = None
    assert _pass(world, client, now=_NOW + timedelta(minutes=30)).failed == 1
    assert world.readers == {"cs-1": set()}


def test_a_channel_turned_off_past_the_grace_has_no_readers(world: _World) -> None:
    channel = world.add_channel()
    client = _FakeClient([_thread(_TS)])
    _readers_before(world, client)
    channel["unreadable_since"] = _NOW - mod.UNREADABLE_GRACE
    client.error = SlackAccessError("C1", "not_in_channel")
    _pass(world, client, now=_NOW + timedelta(minutes=30))
    assert channel["enabled"] is False and world.readers == {"cs-1": set()}


def test_a_deleted_thread_is_dropped_from_the_transcript_when_due(
    world: _World,
) -> None:
    world.add_channel()
    _pass(world, _FakeClient([_thread(_TS), _thread(_TS_B)]))
    due = _NOW + mod.REMEMBER_EVERY + timedelta(minutes=1)
    assert _pass(world, _FakeClient([_thread(_TS)]), now=due).remembered == 1
    assert len(world.remembered) == 2


def test_a_channel_whose_threads_were_all_deleted_is_forgotten(world: _World) -> None:
    world.add_channel()
    _pass(world, _FakeClient([_thread(_TS)]))
    _pass(world, _FakeClient([]), now=_NOW + timedelta(hours=1))
    assert world.forgotten == ["up-1"] and world.uploads == []


def test_a_due_channel_with_no_turns_left_is_forgotten(world: _World) -> None:
    world.add_channel()
    _pass(world, _FakeClient([_thread(_TS)]))
    empty = SlackThread("C1", _TS_B, _TS_B, ())
    due = _NOW + mod.REMEMBER_EVERY + timedelta(minutes=1)
    assert _pass(world, _FakeClient([empty]), now=due).remembered == 0
    assert world.forgotten == ["up-1"]


def test_a_channel_another_pass_is_syncing_is_skipped(world: _World) -> None:
    channel = world.add_channel()
    world.lock_free = False
    client = _FakeClient([_thread(_TS)])
    assert _pass(world, client) == mod.SyncResult()
    assert client.calls == [] and channel["status"] == "idle"


def test_a_channel_removed_while_it_was_written_is_forgotten(world: _World) -> None:
    world.add_channel()
    world.during_remember = lambda: world.channels.pop("cs-1")
    result = _pass(world, _FakeClient([_thread(_TS)]))
    assert result.remembered == 0 and world.forgotten == ["up-1"]


def test_a_removed_channels_transcript_a_build_held_goes_on_a_later_pass(
    world: _World,
) -> None:
    world.add_channel()
    world.during_remember = lambda: world.channels.pop("cs-1")
    world.forget_error = mod.uploads_service.UploadInProgressError(
        "sales", "slack:T1:C1"
    )
    _pass(world, _FakeClient([_thread(_TS)]))
    assert world.forgotten == [] and [u["id"] for u in world.uploads] == ["up-1"]
    world.forget_error = None
    _pass(world, _FakeClient([]), now=_NOW + timedelta(hours=1))
    assert world.forgotten == ["up-1"] and world.uploads == []


def test_only_transcripts_without_their_channel_are_swept(world: _World) -> None:
    world.add_channel("cs-1")
    world.add_channel("cs-2", channel_id="C2", enabled=False)

    def row(upload_id: str, conversation: str, origin: str = "slack") -> dict:
        return {
            "id": upload_id,
            "origin": origin,
            "conversation_id": conversation,
            "database_name": "sales",
        }

    world.uploads = [
        row("u1", "slack:T1:C1"),
        row("u2", "slack:T1:C2"),
        row("u3", "slack:T1:C3"),
        row("u4", "slack:T1:C3", origin="upload"),
    ]
    assert mod.forget_removed_channels() == 1
    assert world.forgotten == ["u3"]


def test_a_transcript_rewritten_after_the_sweep_listed_it_stays(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    listed = {
        "id": "u1",
        "origin": "slack",
        "conversation_id": "slack:T1:C1",
        "database_name": "sales",
        "uploaded_at": _NOW,
    }
    world.uploads = [{**listed, "uploaded_at": _NOW + timedelta(minutes=1)}]
    monkeypatch.setattr(mod.uploads_dal, "list_uploads", lambda: [listed])
    assert mod.forget_removed_channels() == 0
    assert world.forgotten == [] and len(world.uploads) == 1


def test_one_failed_delete_leaves_the_sweep_to_go_on(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def row(upload_id: str, channel: str) -> dict[str, Any]:
        return {
            "id": upload_id,
            "origin": "slack",
            "conversation_id": f"slack:T1:{channel}",
            "database_name": "sales",
        }

    world.uploads = [row("u1", "C8"), row("u2", "C9")]
    real = mod.uploads_service.delete_conversation_upload

    def flaky(upload_id: str, **kw: Any) -> Any:
        if upload_id == "u1":
            raise RuntimeError("storage down")
        return real(upload_id, **kw)

    monkeypatch.setattr(mod.uploads_service, "delete_conversation_upload", flaky)
    assert mod.forget_removed_channels() == 1
    assert world.forgotten == ["u2"]


def test_a_channel_turned_on_again_after_listing_is_not_turned_off(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.add_channel()
    expired = {**world.channels["cs-1"], "unreadable_since": _NOW - timedelta(days=30)}
    monkeypatch.setattr(mod.slack_dal, "list_channels", lambda: [expired])
    client = _FakeClient([_thread(_TS)])
    client.error = SlackAccessError("C1", "not_in_channel")
    assert _pass(world, client).needs_invite == 1
    channel = world.channels["cs-1"]
    assert channel["enabled"] is True and channel["unreadable_since"] == _NOW


def test_a_failed_remember_keeps_the_readers_just_listed(world: _World) -> None:
    world.add_channel()
    client = _FakeClient([_thread(_TS)])
    _readers_before(world, client)
    world.remember_error = RuntimeError("embedding service down")
    due = _NOW + mod.REMEMBER_EVERY + timedelta(minutes=1)
    client.threads_ = [_thread(_TS, latest=_TS_B)]
    result = _pass(world, client, now=due)
    assert result.failed == 1 and world.readers == {"cs-1": {"ada"}}
    assert "embedding service down" in world.channels["cs-1"]["error"]


def test_a_recent_since_does_not_skip_what_a_pass_would_read() -> None:
    watermark = _NOW - timedelta(days=20)
    channel = {"oldest_ts": f"{watermark.timestamp():.6f}"}
    start = mod.window_start(channel, now=_NOW, since=_NOW - timedelta(days=2))
    assert start == pytest.approx(watermark.timestamp())


def test_a_first_sync_can_read_less_than_the_backfill() -> None:
    since = _NOW - timedelta(days=3)
    assert mod.window_start({}, now=_NOW, since=since) == since.timestamp()


def test_any_failed_sync_leaves_a_channel_no_readers(world: _World) -> None:
    world.add_channel()
    client = _FakeClient([_thread(_TS)])
    _readers_before(world, client)
    client.error = TimeoutError("slack timed out")
    assert _pass(world, client, now=_NOW + timedelta(minutes=30)).failed == 1
    assert world.readers == {"cs-1": set()}


def test_a_missing_email_scope_is_asked_about_once_a_pass(world: _World) -> None:
    world.add_channel("cs-1")
    world.add_channel("cs-2", channel_id="C2")
    world.app_users = [{"id": "ada", "email": "ada@nvidia.com"}]
    client = _FakeClient([_thread(_TS)])
    client.lookup_error = SlackAuthError("missing_scope: users:read.email")
    result = _pass(world, client)
    assert result.failed == 2 and client.lookups == ["ada@nvidia.com"]
    assert world.readers == {"cs-1": set(), "cs-2": set()}


def test_turning_the_feature_off_stops_a_running_pass(world: _World) -> None:
    world.add_channel("cs-1")
    world.add_channel("cs-2", channel_id="C2")
    checks = iter([True, False])
    world.flag_on = lambda: next(checks)
    client = _FakeClient([_thread(_TS)])
    assert _pass(world, client).fetched == 1
    assert [call["channel_id"] for call in client.calls] == ["C1"]


@pytest.mark.parametrize("change", ["off", "removed"])
def test_a_channel_turned_off_or_removed_after_listing_is_not_read(
    world: _World, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    world.add_channel()
    listed = list(world.channels.values())
    monkeypatch.setattr(mod.slack_dal, "list_channels", lambda: listed)
    world.channels = (
        {"cs-1": {**listed[0], "enabled": False}} if change == "off" else {}
    )
    client = _FakeClient([_thread(_TS)])
    result = _pass(world, client)
    assert result == mod.SyncResult() and client.calls == []


def test_losing_access_while_listing_members_leaves_no_readers(world: _World) -> None:
    channel = world.add_channel()
    client = _FakeClient([_thread(_TS)])
    _readers_before(world, client)

    def gone(_channel_id: str) -> set[str]:
        raise SlackAccessError("C1", "not_in_channel")

    client.channel_members = gone  # type: ignore[method-assign]
    assert _pass(world, client, now=_NOW + timedelta(minutes=30)).needs_invite == 1
    assert world.readers == {"cs-1": set()}
    assert channel["status"] == "needs_invite"


def test_without_a_time_given_the_cutoff_is_taken_once_the_lock_is_held(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    channel = world.add_channel()
    held: list[float] = []

    @contextmanager
    def lock(_sid: str, *, wait: bool = False) -> Iterator[bool]:
        held.append(datetime.now(timezone.utc).timestamp())
        yield True

    monkeypatch.setattr(mod.slack_dal, "sync_lock", lock)
    client = _FakeClient([])
    mod.sync_channel(channel, client)  # type: ignore[arg-type]
    assert client.calls[0]["latest"] >= held[0]
