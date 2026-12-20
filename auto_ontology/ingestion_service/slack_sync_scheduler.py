# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keeps the memory of chosen Slack channels in step with the channels.

Each pass takes every enabled channel of every connection and does two things
with it, in this order:

1. **Fetch.** Reads the threads Slack has for a trailing window and keeps the
   ones that are new or changed in ``slack_thread``, already redacted. The
   window runs from the channel's watermark or :data:`LOOKBACK` ago, whichever
   is earlier, because ``conversations.history`` lists a thread by its root and
   never returns an old one that only got a new reply. A thread whose
   ``latest_reply`` is unchanged is not fetched again, and one the window holds
   in the cache but Slack no longer lists was deleted and is forgotten.
2. **Remember.** Writes the whole channel as one transcript, replacing the copy
   it had, as an app chat is. A transcript is rebuilt into a graph by minutes of
   model calls, so a channel that changed is written at most once per
   :data:`REMEMBER_EVERY`; the first write is at once.

A channel's watermark moves only with the threads it covers
(:func:`~auto_ontology.dal.slack.store_threads`), so a pass that dies part way
is finished by the next from the same point. Nothing is kept here between
passes.

Slack that cannot be read is not an error. ``needs_invite`` says the bot is not
in the channel, which is the state between choosing a channel and inviting it,
and is retried every pass. A channel that stays unreadable for
:data:`UNREADABLE_GRACE` stops syncing, with what it already holds kept.

The graph is built by :class:`ConversationGraphScheduler` from the rows this
leaves ``ingested``, as an upload's is.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from auto_ontology.conversations.slack_api import (
    SlackAccessError,
    SlackApiClient,
    SlackAuthError,
    SlackThread,
)
from auto_ontology.conversations.slack_token import read_token
from auto_ontology.conversations.sources.slack import redact
from auto_ontology.conversations.sources.slack_api import (
    STORED_SOURCE,
    SlackApiSource,
)
from auto_ontology.dal import conversation_uploads as uploads_dal
from auto_ontology.dal import slack as slack_dal
from auto_ontology.dal.schema import ConversationOrigin, ConversationUploadStatus
from auto_ontology.infra.feature_flags import (
    SLACK_CONVERSATION_ENABLED_KEY,
    is_flag_enabled,
)
from auto_ontology.ingestion_service.scheduler import IntervalScheduler
from auto_ontology.server.conversation_uploads import service as uploads_service

logger = logging.getLogger(__name__)

#: How far back each pass rescans, to catch a reply to an older thread. A
#: reply to something older than this is not seen until a backfill.
LOOKBACK = timedelta(days=7)

#: How far back a channel's first sync reads. A channel is chosen for what it
#: is saying now more often than for its whole history, and a graph over years
#: of messages is hours of model calls, so the default is a month. A backfill
#: reads further, from a date.
DEFAULT_BACKFILL = timedelta(days=30)

#: How often a pass runs.
SYNC_INTERVAL = timedelta(minutes=30)

#: The least time between two writes of one channel's transcript.
REMEMBER_EVERY = timedelta(hours=6)

#: How long a channel may stay unreadable before it stops syncing.
UNREADABLE_GRACE = timedelta(days=7)

_SLACK = ConversationOrigin.SLACK.value

_HOLDING = frozenset(
    {
        ConversationUploadStatus.INGESTED.value,
        ConversationUploadStatus.BUILDING.value,
        ConversationUploadStatus.READY.value,
    }
)


def backfill_window() -> timedelta:
    """How far back a first sync reads: ``SLACK_SYNC_BACKFILL_DAYS``, else 30."""
    raw = os.environ.get("SLACK_SYNC_BACKFILL_DAYS", "").strip()
    try:
        days = int(raw)
    except ValueError:
        return DEFAULT_BACKFILL
    return timedelta(days=days) if days > 0 else DEFAULT_BACKFILL


@dataclass(frozen=True)
class SyncResult:
    """What one pass did, in channels."""

    fetched: int = 0
    remembered: int = 0
    needs_invite: int = 0
    failed: int = 0


def _cached(thread: SlackThread) -> dict[str, Any]:
    """A thread as it is kept: redacted, so no dump holds a pasted secret."""
    return {
        "thread_ts": thread.thread_ts,
        "latest_reply_ts": thread.latest_reply_ts,
        "messages": [
            {
                "ts": message.ts,
                "author": redact(message.author),
                "text": redact(message.text),
                "is_reply": message.is_reply,
            }
            for message in thread.messages
        ],
    }


def _epoch(value: str | None) -> float | None:
    try:
        return float(value) if value else None
    except ValueError:
        return None


def window_start(
    channel: Mapping[str, Any],
    *,
    now: datetime,
    since: datetime | None = None,
) -> float:
    """Where a pass starts reading, as epoch seconds.

    The earlier of the watermark and :data:`LOOKBACK` ago; a first sync reads
    the backfill window instead; *since* (a backfill) wins over both.
    """
    if since is not None:
        return since.timestamp()
    watermark = _epoch(channel.get("oldest_ts"))
    trailing = (now - LOOKBACK).timestamp()
    if watermark is None:
        return (now - backfill_window()).timestamp()
    return min(watermark, trailing)


def fetch_channel(
    channel: Mapping[str, Any],
    client: SlackApiClient,
    *,
    now: datetime,
    since: datetime | None = None,
) -> int:
    """Bring a channel's cached threads level with Slack. Returns how many changed.

    Raises what the client raises (:class:`SlackAccessError`,
    :class:`SlackAuthError`, an API error); nothing is written then.
    """
    channel_id = str(channel["channel_id"])
    sync_id = str(channel["id"])
    oldest = window_start(channel, now=now, since=since)
    started = now.timestamp()
    known = slack_dal.known_latest_replies(sync_id)
    seen: set[str] = set()
    fetched = [
        _cached(thread)
        for thread in client.threads(
            channel_id,
            oldest=oldest,
            latest=started,
            known_latest_reply=known,
            seen=seen,
        )
    ]
    # In the cache, inside the window and gone from Slack: deleted there.
    gone = [ts for ts in known if (_epoch(ts) or 0.0) >= oldest and ts not in seen]
    slack_dal.delete_threads(sync_id, gone)
    slack_dal.store_threads(sync_id, fetched, oldest_ts=f"{started:.6f}", now=now)
    return len(fetched) + len(gone)


def _row_for(channel: Mapping[str, Any], conversation: str) -> dict[str, Any] | None:
    for row in uploads_dal.list_uploads():
        if (
            row["origin"] == _SLACK
            and row["conversation_id"] == conversation
            and row["database_name"] == channel["database_name"]
        ):
            return row
    return None


def _holds_the_turns(row: Mapping[str, Any]) -> bool:
    """Whether *row* has the channel's turns, so it is only behind on newer ones."""
    if row["status"] == ConversationUploadStatus.FAILED.value:
        return bool(row["turns"])
    return row["status"] in _HOLDING


def should_remember(
    row: Mapping[str, Any] | None,
    *,
    version: datetime | None,
    now: datetime,
    every: timedelta = REMEMBER_EVERY,
) -> bool:
    """Whether the channel's transcript is written now.

    *version* is when the cache last changed. A channel never written is
    written at once; one behind its cache waits out *every* since its last
    write; one whose last write left no turns is retried each pass.
    """
    if version is None:
        return False
    if row is None or not _holds_the_turns(row):
        return True
    held = row.get("source_version")
    if held is not None and held >= version:
        return False
    return row["uploaded_at"] <= now - every


def remember_channel(
    channel: Mapping[str, Any],
    *,
    now: datetime,
    version: datetime | None,
    every: timedelta = REMEMBER_EVERY,
) -> bool:
    """Write the channel as a transcript if it is due. Returns whether it was."""
    owner = channel.get("created_by")
    if not owner:
        # A transcript is recalled for its owner alone, and a channel with none
        # would be recalled for no one.
        raise RuntimeError("the channel has no owner to remember it for")
    source = SlackApiSource(str(channel["id"]))
    conversation = source.conversation_id
    if not should_remember(
        _row_for(channel, conversation), version=version, now=now, every=every
    ):
        return False
    turns = source.get_turns(conversation)
    if not turns:
        return False
    try:
        uploads_service.remember_conversation(
            turns,
            scope=str(channel["database_name"]),
            transcript=conversation,
            label=f"Slack #{channel['channel_name']}",
            origin=_SLACK,
            owner=str(owner),
            source_version=version,
            source=STORED_SOURCE,
        )
    except (
        uploads_service.UploadSupersededError,
        uploads_service.UploadInProgressError,
    ):
        # A newer write, or a build holding the transcript: a wait. The cache
        # is ahead of the row, so the next pass finds it behind and tries again.
        return False
    return True


def sync_channel(
    channel: Mapping[str, Any],
    client: SlackApiClient,
    *,
    now: datetime,
    since: datetime | None = None,
    remember: bool = True,
) -> tuple[str, bool]:
    """Fetch and remember one channel; ``(status, remembered)``.

    Records the outcome on the channel's row. The status is ``ok`` or
    ``needs_invite``; anything else is raised for the caller to record.
    """
    sync_id = str(channel["id"])
    slack_dal.record_sync(sync_id, status="syncing", now=now)
    try:
        fetch_channel(channel, client, now=now, since=since)
    except SlackAccessError:
        since_when = channel.get("unreadable_since") or now
        slack_dal.record_sync(
            sync_id,
            status="needs_invite",
            now=now,
            error="The bot is not in this channel. Run /invite in it.",
            unreadable_since=since_when,
        )
        return "needs_invite", False
    slack_dal.record_sync(sync_id, status="ok", now=now, unreadable_since=None)
    remembered = False
    if remember:
        version = slack_dal.latest_fetch(sync_id)
        remembered = remember_channel(channel, now=now, version=version)
    return "ok", remembered


def sync_slack_channels(
    *,
    now: datetime | None = None,
    client_for: Callable[[str], SlackApiClient] = SlackApiClient,
    only: str | None = None,
    since: datetime | None = None,
    remember: bool = True,
) -> SyncResult:
    """One pass over every enabled channel, or just *only* (a channel's row id).

    A channel is read with its own connection's token, so one connection with
    no token, or a revoked one, fails its own channels and leaves the rest.
    """
    now = now or datetime.now(timezone.utc)
    connections = {row["id"]: row for row in slack_dal.list_connections()}
    clients: dict[str, SlackApiClient | None] = {}
    fetched = remembered = needs_invite = failed = 0

    for channel in slack_dal.list_channels():
        if only is not None and channel["id"] != only:
            continue
        if not channel["enabled"]:
            continue
        connection = connections.get(channel["connection_id"])
        if connection is None:
            continue
        sync_id = str(channel["id"])

        unreadable = channel.get("unreadable_since")
        if unreadable is not None and unreadable <= now - UNREADABLE_GRACE:
            # Not forgotten: what it holds stays, and re-enabling it tries again.
            slack_dal.set_channel_enabled(sync_id, False)
            slack_dal.record_sync(
                sync_id,
                status="needs_invite",
                now=now,
                error=(
                    "The bot could not read this channel for "
                    f"{UNREADABLE_GRACE.days} days, so syncing was turned off. "
                    "Invite the bot, then enable the channel again."
                ),
            )
            needs_invite += 1
            continue

        name = str(connection["name"])
        if name not in clients:
            token = read_token(name)
            clients[name] = client_for(token) if token else None
        client = clients[name]
        if client is None:
            slack_dal.record_sync(
                sync_id,
                status="failed",
                now=now,
                error=f"No bot token is stored for connection {name!r}.",
            )
            failed += 1
            continue

        try:
            status, wrote = sync_channel(
                channel, client, now=now, since=since, remember=remember
            )
        except SlackAuthError as exc:
            slack_dal.record_sync(sync_id, status="failed", now=now, error=str(exc))
            failed += 1
            continue
        except Exception as exc:
            logger.warning(
                "slack-sync: could not sync %s in %s",
                channel["channel_name"],
                name,
                exc_info=True,
            )
            slack_dal.record_sync(
                sync_id,
                status="failed",
                now=now,
                error=f"{type(exc).__name__}: {exc}"[:500],
            )
            failed += 1
            continue
        if status == "needs_invite":
            needs_invite += 1
        else:
            fetched += 1
        remembered += wrote

    return SyncResult(fetched, remembered, needs_invite, failed)


class SlackSyncScheduler(IntervalScheduler):
    """Runs :func:`sync_slack_channels`; idle while its flag is off."""

    name = "slack-sync"

    def __init__(
        self,
        interval: timedelta = SYNC_INTERVAL,
        *,
        on_remembered: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(interval)
        self._on_remembered = on_remembered
        self._background: set[asyncio.Task[bool]] = set()

    async def enabled(self) -> bool:
        """Whether the feature is on."""
        return await asyncio.to_thread(is_flag_enabled, SLACK_CONVERSATION_ENABLED_KEY)

    async def sync_now(
        self, *, channel: str | None = None, since: datetime | None = None
    ) -> bool:
        """Sync one channel, or all, now, from *since* if given.

        For a person asking: the scheduler's own timer is not moved. Returns
        ``False`` without reading anything while the feature is off.
        """
        if not await self.enabled():
            return False
        self._report(
            await asyncio.to_thread(sync_slack_channels, only=channel, since=since)
        )
        return True

    def run_in_background(
        self, *, channel: str | None = None, since: datetime | None = None
    ) -> None:
        """Start :meth:`sync_now` without waiting for it.

        A reference is kept until it ends, or the loop may drop the task before
        it finishes. A failure is logged, not raised: nobody is waiting on it.
        """
        task = asyncio.create_task(self.sync_now(channel=channel, since=since))
        self._background.add(task)

        def done(finished: asyncio.Task[bool]) -> None:
            self._background.discard(finished)
            if not finished.cancelled() and finished.exception() is not None:
                logger.error(
                    "%s: a requested sync failed",
                    self.name,
                    exc_info=finished.exception(),
                )

        task.add_done_callback(done)

    def _report(self, result: SyncResult) -> None:
        if result.remembered and self._on_remembered is not None:
            self._on_remembered()
        if result.fetched or result.remembered or result.needs_invite or result.failed:
            logger.info(
                "%s: %d channel(s) read, %d remembered, %d need an invite, %d failed",
                self.name,
                result.fetched,
                result.remembered,
                result.needs_invite,
                result.failed,
            )

    async def _run_once(self) -> None:
        if not await asyncio.to_thread(is_flag_enabled, SLACK_CONVERSATION_ENABLED_KEY):
            return
        self._report(await asyncio.to_thread(sync_slack_channels))
