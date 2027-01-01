# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keeps the memory of chosen Slack channels in step with the channels.

Each pass takes every enabled channel of every connection and does three things
with it, in this order:

1. **Fetch.** Reads the threads Slack has for a trailing window and keeps the
   ones that are new or changed in ``slack_thread``, already redacted. The
   window runs from the channel's watermark or :data:`LOOKBACK` ago, whichever
   is earlier, because ``conversations.history`` lists a thread by its root and
   never returns an old one that only got a new reply. A thread whose
   ``latest_reply`` is unchanged is not fetched again, and one the window holds
   in the cache but Slack no longer lists was deleted and is forgotten.
2. **Readers.** Lists the channel's members and makes the app users among them
   its readers, the only users chat recalls it for. An app user is a Slack
   member by email (``users.lookupByEmail``), looked up once per
   :data:`LINK_RECHECK` and kept in ``slack_user_link``.
3. **Remember.** Writes the whole channel as one transcript, replacing the copy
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
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from slack_sdk.errors import SlackApiError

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
    conversation_id,
)
from auto_ontology.dal import conversation_uploads as uploads_dal
from auto_ontology.dal import slack as slack_dal
from auto_ontology.dal.schema import ConversationOrigin, ConversationUploadStatus
from auto_ontology.infra.feature_flags import (
    SLACK_CONVERSATION_ENABLED_KEY,
    is_memory_source_enabled,
)
from auto_ontology.ingestion_service.scheduler import IntervalScheduler
from auto_ontology.server.conversation_uploads import service as uploads_service

logger = logging.getLogger(__name__)

#: How far back each pass rescans, to catch a reply to an older thread. A
#: reply to something older than this is not seen until a backfill.
LOOKBACK = timedelta(days=7)

#: How far back a channel's first sync reads. A channel is chosen for what it
#: is saying now more often than for its whole history, and a graph over years
#: of messages is hours of model calls, so it is a month. A backfill reads
#: further, from the date given to ``POST /api/slack/sync?since=``.
DEFAULT_BACKFILL = timedelta(days=30)

#: How often a pass runs.
SYNC_INTERVAL = timedelta(minutes=30)

#: The least time between two writes of one channel's transcript.
REMEMBER_EVERY = timedelta(hours=6)

#: How long a channel may stay unreadable before it stops syncing.
UNREADABLE_GRACE = timedelta(days=7)

#: How long which Slack user an app user is stays trusted before it is looked
#: up again. A changed email is looked up at once.
LINK_RECHECK = timedelta(days=1)

_SLACK = ConversationOrigin.SLACK.value

_HOLDING = frozenset(
    {
        ConversationUploadStatus.INGESTED.value,
        ConversationUploadStatus.BUILDING.value,
        ConversationUploadStatus.READY.value,
    }
)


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
    from *since*, or the backfill window without it. On a channel synced
    before, *since* moves the start earlier, never later: the watermark moves
    to now after, so a later start would leave the gap before it unread for
    good.
    """
    watermark = _epoch(channel.get("oldest_ts"))
    if watermark is None:
        if since is not None:
            return since.timestamp()
        return (now - DEFAULT_BACKFILL).timestamp()
    start = min(watermark, (now - LOOKBACK).timestamp())
    return start if since is None else min(start, since.timestamp())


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
            # A backfill reads every thread again: a reply edited in place
            # leaves its thread's latest_reply as it was.
            known_latest_reply={} if since is not None else known,
            seen=seen,
        )
    ]
    # In the cache, inside the window and gone from Slack: deleted there.
    gone = [
        ts
        for ts in known
        if ts not in seen
        and (posted := _epoch(ts)) is not None
        and oldest <= posted <= started
    ]
    slack_dal.delete_threads(sync_id, gone, now=now)
    slack_dal.store_threads(sync_id, fetched, oldest_ts=f"{started:.6f}", now=now)
    return len(fetched) + len(gone)


def link_users(
    connection_id: str, client: SlackApiClient, *, now: datetime
) -> dict[str, set[str]]:
    """The app users each Slack user in a workspace is, by Slack user id.

    Only verified app users are matched: an email an admin typed in is not
    proof of whose it is. Raises :class:`SlackAuthError` when the token lacks
    ``users:read.email``, and a rate limit, which every later lookup would hit
    too. Any other error leaves that user as last linked, checked again on the
    next pass.
    """
    known = slack_dal.user_links(connection_id)
    app_users: dict[str, set[str]] = {}
    for user in slack_dal.verified_users():
        link = known.get(user["id"])
        if (
            link is None
            or link["email"] != user["email"]
            or link["checked_at"] <= now - LINK_RECHECK
        ):
            try:
                slack_user = client.user_id_for_email(user["email"])
            except SlackApiError as exc:
                code = exc.response.get("error") if exc.response else None
                if code == "ratelimited":
                    raise
                logger.warning(
                    "Slack could not look up app user %s (%s); left as last linked",
                    user["id"],
                    code or type(exc).__name__,
                )
                slack_user = (
                    link["slack_user_id"]
                    if link is not None and link["email"] == user["email"]
                    else None
                )
                if slack_user:
                    app_users.setdefault(str(slack_user), set()).add(user["id"])
                continue
            slack_dal.set_user_link(
                connection_id,
                user["id"],
                email=user["email"],
                slack_user_id=slack_user,
                checked_at=now,
            )
        else:
            slack_user = link["slack_user_id"]
        if slack_user:
            app_users.setdefault(str(slack_user), set()).add(user["id"])
    return app_users


def refresh_readers(
    channel: Mapping[str, Any],
    client: SlackApiClient,
    app_users: Mapping[str, set[str]],
) -> set[str]:
    """Make the app users among a channel's members its readers. Returns them."""
    members = client.channel_members(str(channel["channel_id"]))
    readers = {user for member in members for user in app_users.get(member, ())}
    slack_dal.set_channel_readers(str(channel["id"]), sorted(readers))
    return readers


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


def _forget_transcript(
    row: Mapping[str, Any], *, attempt: Mapping[str, Any] | None = None
) -> bool:
    """Delete a transcript, or leave it to the next pass while a build holds it.

    With *attempt*, only while the row is still that write.
    """
    try:
        deleted = uploads_service.delete_conversation_upload(
            str(row["id"]), attempt=attempt
        )
    except (
        uploads_service.UploadSupersededError,
        uploads_service.UploadInProgressError,
    ):
        return False
    return attempt is None or deleted is not None


def remember_channel(
    channel: Mapping[str, Any],
    *,
    now: datetime,
    version: datetime | None,
    every: timedelta = REMEMBER_EVERY,
) -> bool:
    """Write the channel as a transcript if it is due. Returns whether it was.

    A channel whose cache no longer holds a turn has its transcript deleted
    rather than left recalling threads Slack deleted.
    """
    owner = channel.get("created_by")
    if not owner:
        # Every transcript names who put it in memory.
        raise RuntimeError("the channel has no owner to remember it for")
    source = SlackApiSource(str(channel["id"]))
    conversation = source.conversation_id
    row = _row_for(channel, conversation)
    if version is None:
        if row is not None:
            _forget_transcript(row)
        return False
    if not should_remember(row, version=version, now=now, every=every):
        return False
    turns = source.get_turns(conversation)
    if not turns:
        if row is not None:
            _forget_transcript(row)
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
    if slack_dal.get_channel(str(channel["id"])) is None:
        # Removed while this wrote: its delete may have swept before the write.
        # One a build holds is left to forget_removed_channels on a later pass.
        written = _row_for(channel, conversation)
        if written is not None:
            _forget_transcript(written)
        return False
    return True


def sync_channel(
    channel: Mapping[str, Any],
    client: SlackApiClient,
    *,
    now: datetime | None = None,
    since: datetime | None = None,
    remember: bool = True,
    app_users: Mapping[str, set[str]] | None = None,
) -> tuple[str, bool]:
    """Fetch one channel, refresh its readers, remember it; ``(status, remembered)``.

    *app_users* is :func:`link_users` for the channel's workspace; without it
    the readers are left as they were. Records the outcome on the channel's
    row. The status is ``ok``, ``needs_invite``, ``failed`` when the channel
    was read but could not be remembered, ``skipped`` for a channel turned off
    or removed since it was listed, or ``busy`` when another pass is syncing
    the channel; a backfill (*since*) waits for that pass instead. Anything
    else is raised for the caller to record, before the readers are listed
    afresh, so the caller clears them. A channel the bot cannot read has no
    readers: its members cannot be listed.

    Without *now* the time is taken once the lock is held: a cutoff taken
    before would miss threads the pass that held it stored after, and the
    fetch would take them for deleted.
    """
    sync_id = str(channel["id"])
    with slack_dal.sync_lock(sync_id, wait=since is not None) as free:
        if not free:
            return "busy", False
        # Turned off or removed since the pass listed it, or while it waited.
        current = slack_dal.get_channel(sync_id)
        if current is None or not current["enabled"]:
            return "skipped", False
        channel = current
        now = now or datetime.now(timezone.utc)
        slack_dal.record_sync(sync_id, status="syncing", now=now)
        try:
            fetch_channel(channel, client, now=now, since=since)
            if app_users is not None:
                refresh_readers(channel, client, app_users)
        except SlackAccessError:
            return _unreadable(channel, now=now), False
        slack_dal.record_sync(sync_id, status="ok", now=now, unreadable_since=None)
        remembered = False
        if remember:
            try:
                version = slack_dal.latest_fetch(sync_id)
                remembered = remember_channel(channel, now=now, version=version)
            except Exception as exc:
                # Its members were just listed, so who recalls it stays right.
                logger.warning(
                    "slack-sync: could not remember %s",
                    channel["channel_name"],
                    exc_info=True,
                )
                slack_dal.record_sync(
                    sync_id,
                    status="failed",
                    now=now,
                    error=f"{type(exc).__name__}: {exc}"[:500],
                )
                return "failed", False
        return "ok", remembered


def _unreadable(channel: Mapping[str, Any], *, now: datetime) -> str:
    """Record a channel the bot could not read; ``needs_invite``.

    Nobody recalls it, since its members cannot be listed. Unreadable for
    :data:`UNREADABLE_GRACE` it is turned off, judged on this failed read:
    time nothing tried to read it, with the feature or the service off, is no
    reason to give up on it without trying.
    """
    sync_id = str(channel["id"])
    since = channel.get("unreadable_since") or now
    cutoff = now - UNREADABLE_GRACE
    if since <= cutoff and slack_dal.turn_off_unreadable(sync_id, before=cutoff):
        # Not forgotten: what it holds stays, and re-enabling it tries again.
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
        return "needs_invite"
    slack_dal.set_channel_readers(sync_id, [])
    slack_dal.record_sync(
        sync_id,
        status="needs_invite",
        now=now,
        error="The bot is not in this channel. Run /invite in it.",
        unreadable_since=since,
    )
    return "needs_invite"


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
    The feature is checked before each channel, so turning it off stops a pass
    at the next one. Transcripts of channels removed since are deleted after.
    """
    pinned = now
    now = now or datetime.now(timezone.utc)
    connections = {row["id"]: row for row in slack_dal.list_connections()}
    clients: dict[str, SlackApiClient | None] = {}
    app_users: dict[str, dict[str, set[str]] | SlackAuthError] = {}
    fetched = remembered = needs_invite = failed = 0

    for channel in slack_dal.list_channels():
        if only is not None and channel["id"] != only:
            continue
        if not is_memory_source_enabled(SLACK_CONVERSATION_ENABLED_KEY):
            # Turned off during the pass: the channels left are not read.
            break
        if not channel["enabled"]:
            continue
        connection = connections.get(channel["connection_id"])
        if connection is None:
            continue
        sync_id = str(channel["id"])

        name = str(connection["name"])
        if name not in clients:
            token = read_token(name)
            clients[name] = client_for(token) if token else None
        client = clients[name]
        if client is None:
            slack_dal.set_channel_readers(sync_id, [])
            slack_dal.record_sync(
                sync_id,
                status="failed",
                now=now,
                error=f"No bot token is stored for connection {name!r}.",
            )
            failed += 1
            continue

        try:
            if name not in app_users:
                try:
                    app_users[name] = link_users(str(connection["id"]), client, now=now)
                except SlackAuthError as exc:
                    # A missing scope fails every lookup: asked once a pass.
                    app_users[name] = exc
            links = app_users[name]
            if isinstance(links, SlackAuthError):
                raise links
            status, wrote = sync_channel(
                channel,
                client,
                now=pinned,
                since=since,
                remember=remember,
                app_users=links,
            )
        except SlackAuthError as exc:
            # A revoked token or a missing scope: membership cannot be checked.
            slack_dal.set_channel_readers(sync_id, [])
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
            # Its members were not listed afresh, so nobody recalls it until a
            # sync lists them again.
            slack_dal.set_channel_readers(sync_id, [])
            slack_dal.record_sync(
                sync_id,
                status="failed",
                now=now,
                error=f"{type(exc).__name__}: {exc}"[:500],
            )
            failed += 1
            continue
        if status in ("busy", "skipped"):
            continue
        if status == "needs_invite":
            needs_invite += 1
        elif status == "failed":
            failed += 1
        else:
            fetched += 1
        remembered += wrote

    try:
        forget_removed_channels()
    except Exception:
        logger.warning(
            "slack-sync: could not delete removed channels' memory", exc_info=True
        )
    return SyncResult(fetched, remembered, needs_invite, failed)


def forget_removed_channels() -> int:
    """Delete the transcripts of channels that are gone. Returns how many went.

    Removing a channel deletes its memory, but a sync that wrote after, while a
    build held the row, cannot delete it then, and nothing lists the channel
    since. Transcripts are listed before channels: one is written only for a
    channel that exists, so one listed without its channel was removed. Each
    is deleted only while it is the write listed: one rewritten since, for the
    channel chosen again, is that channel's.
    """
    rows = [row for row in uploads_dal.list_uploads() if row.get("origin") == _SLACK]
    if not rows:
        return 0
    channels = slack_dal.list_channels()
    teams = {row["id"]: row["team_id"] for row in slack_dal.list_connections()}
    kept = {
        (channel["database_name"], conversation_id(teams[key], channel["channel_id"]))
        for channel in channels
        if (key := channel["connection_id"]) in teams
    }
    return sum(
        _forget_removed(row)
        for row in rows
        if (row["database_name"], row["conversation_id"]) not in kept
    )


def _forget_removed(row: Mapping[str, Any]) -> bool:
    """:func:`_forget_transcript` for the sweep: one failure leaves the rest."""
    try:
        return _forget_transcript(row, attempt=row)
    except Exception:
        logger.warning(
            "slack-sync: could not delete the memory of removed channel %s",
            row["conversation_id"],
            exc_info=True,
        )
        return False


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
        return await asyncio.to_thread(
            is_memory_source_enabled, SLACK_CONVERSATION_ENABLED_KEY
        )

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
        if not await self.enabled():
            return
        self._report(await asyncio.to_thread(sync_slack_channels))
