# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A read-only client for the Slack Web API, shaped for conversation memory.

The export reader (:mod:`auto_ontology.conversations.sources.slack`) takes a
channel somebody already exported. This reads the same channel live with a bot
token, and returns threads the way that reader's parse does: a root message and
its replies, each with an author's name and a UTC timestamp.

What it will not do is as deliberate as what it does:

* **Read only.** Every call is a ``*.history``, ``*.replies``, ``*.list``,
  ``users.info`` or ``auth.test``. There is no post, join or react call here.
* **Only channels the bot is in.** Slack answers a bot that is not a member
  with ``not_in_channel``, or ``channel_not_found`` for a private channel it
  cannot see, which is indistinguishable from a deleted one. Both raise
  :class:`SlackAccessError`: not an outage, the state between registering a
  channel and inviting the bot.
* **No retries of its own.** Slack's 429 and ``Retry-After`` are handled by the
  SDK's rate-limit handler, capped. Any other API error is raised, not retried:
  a reader that loops on an error it cannot fix never finishes a channel.

Times are UTC. A session is a calendar day, so a server's local zone would move
a message across the boundary on one deployment and not on another.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
from slack_sdk.http_retry.builtin_handlers import RateLimitErrorRetryHandler

__all__ = [
    "SlackAccessError",
    "SlackApiClient",
    "SlackAuthError",
    "SlackChannel",
    "SlackMessage",
    "SlackThread",
    "SlackWorkspace",
    "render_text",
    "stamp",
]

logger = logging.getLogger(__name__)

#: Posts that are Slack announcing something, not somebody saying it.
SKIP_SUBTYPES = frozenset(
    {
        "channel_join",
        "channel_leave",
        "channel_topic",
        "channel_purpose",
        "channel_name",
        "channel_archive",
        "channel_unarchive",
        "bot_add",
        "bot_remove",
        "pinned_item",
        "unpinned_item",
    }
)

#: What a deleted root becomes while its replies stay: "This message was deleted."
_TOMBSTONE = "tombstone"

#: Rate-limit retries per call before the error is raised.
MAX_RATE_LIMIT_RETRIES = 5

#: Messages per page. Slack allows more to an internal app; 200 keeps each
#: response small enough that a retried page is cheap.
PAGE_SIZE = 200

#: ``auth.test`` and ``conversations.list`` errors that mean the token itself
#: is the problem, as opposed to one channel.
_AUTH_ERRORS = frozenset(
    {
        "invalid_auth",
        "not_authed",
        "account_inactive",
        "token_revoked",
        "token_expired",
        "missing_scope",
        "no_permission",
    }
)

#: Slack's two answers to a channel the bot cannot read.
_ACCESS_ERRORS = frozenset({"not_in_channel", "channel_not_found"})

#: The name Slack's Workflow app posts under, which says nothing about who the
#: post is on behalf of. The export reader recovers the person from the body.
_UNKNOWN_AUTHOR = "Unknown User"

_USER = re.compile(r"<@([UW][A-Z0-9]+)(?:\|[^>]*)?>")
_CHANNEL = re.compile(r"<#[CG][A-Z0-9]+\|([^>]*)>")
_CHANNEL_BARE = re.compile(r"<#([CG][A-Z0-9]+)>")
_LINK = re.compile(r"<(https?://[^|>]+)\|([^>]+)>")
_BARE_LINK = re.compile(r"<((?:https?|mailto):[^>]+)>")
_SUBTEAM = re.compile(r"<!subteam\^[A-Z0-9]+(?:\|([^>]*))?>")
_SPECIAL = re.compile(r"<!(here|channel|everyone)(?:\|[^>]*)?>")
_ENTITIES = (("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&"))


class SlackAccessError(RuntimeError):
    """The bot cannot read a channel because it is not in it, or cannot see it.

    ``code`` is Slack's own ``not_in_channel`` or ``channel_not_found``. A
    private channel the bot was removed from reads as the second, so a caller
    must not take it for proof that the channel was deleted.
    """

    def __init__(self, channel_id: str, code: str) -> None:
        self.channel_id = channel_id
        self.code = code
        super().__init__(
            f"Slack cannot read channel {channel_id} ({code}): invite the bot "
            "to it, or check that the channel still exists"
        )


class SlackAuthError(RuntimeError):
    """The token is invalid, revoked, or lacks a scope the connector needs."""

    def __init__(self, code: str, needed: str | None = None) -> None:
        self.code = code
        self.needed = needed
        detail = f" (needs {needed})" if needed else ""
        super().__init__(f"Slack rejected the token: {code}{detail}")


@dataclass(frozen=True)
class SlackWorkspace:
    """What ``auth.test`` says the token belongs to."""

    team_id: str
    team_name: str
    bot_user_id: str
    #: ``https://<workspace>.slack.com/``, the host of a thread's permalink.
    url: str


@dataclass(frozen=True)
class SlackChannel:
    """A channel the bot is a member of."""

    id: str
    name: str
    is_private: bool


@dataclass(frozen=True)
class SlackMessage:
    """One message of a thread, ready to be shown to a model.

    ``text`` has Slack's markup turned into plain text. It is not redacted
    here: redaction belongs to the parse that every Slack source shares.
    """

    ts: str
    author: str
    text: str
    is_reply: bool

    @property
    def stamp(self) -> str:
        return stamp(self.ts)


@dataclass(frozen=True)
class SlackThread:
    """A root message and its replies, in the order Slack returned them."""

    channel_id: str
    thread_ts: str
    #: ``latest_reply`` of the root, or its own ``ts`` when nobody replied,
    #: then ``+`` and the reply count, ``~`` and the root's ``edited.ts`` once
    #: the root was edited, and ``~deleted`` once the root was deleted.
    #: Compared to the stored value to decide whether the replies are fetched
    #: again. An edited reply does not change it: ``conversations.history``
    #: shows nothing of one, so that is not seen until a backfill.
    latest_reply_ts: str
    messages: tuple[SlackMessage, ...]


def stamp(ts: str | float) -> str:
    """A Slack ``ts`` as ``YYYY-MM-DD HH:MM:SS`` in UTC.

    The format the export reader parses, so a live message and an exported one
    are indistinguishable from there on.
    """
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def render_text(text: str, names: Callable[[str], str]) -> str:
    """Slack's message markup as plain text.

    Mentions become ``@name``, channel links ``#name``, a labelled link its
    label, a bare link its address, and a user group its handle. Group and
    broadcast mentions are dropped when they carry no name: they are an alert
    to people, not something the thread says.
    """
    text = _USER.sub(lambda m: "@" + names(m.group(1)), text)
    text = _CHANNEL.sub(lambda m: "#" + m.group(1), text)
    text = _CHANNEL_BARE.sub(lambda m: "#" + m.group(1), text)
    text = _LINK.sub(lambda m: f"{m.group(2)} ({m.group(1)})", text)
    text = _BARE_LINK.sub(lambda m: m.group(1), text)
    # Slack writes the handle with its own "@" as the label.
    text = _SUBTEAM.sub(lambda m: m.group(1) or "", text)
    text = _SPECIAL.sub("", text)
    for entity, char in _ENTITIES:
        text = text.replace(entity, char)
    return text.strip()


def _error_code(exc: SlackApiError) -> str:
    return str(exc.response.get("error") or "unknown")


def _version(root: Mapping[str, Any], latest_reply: str) -> str:
    """:attr:`SlackThread.latest_reply_ts` for *root*.

    ``latest_reply`` alone misses an edited root, a deleted reply that was
    not the newest, and a deleted root whose replies stay (a ``tombstone``),
    so each of those is in the version too.
    """
    version = latest_reply
    replies = int(root.get("reply_count") or 0)
    if replies:
        version += f"+{replies}"
    edited = (root.get("edited") or {}).get("ts")
    if edited:
        version += f"~{edited}"
    if root.get("subtype") == _TOMBSTONE:
        version += "~deleted"
    return version


class SlackApiClient:
    """Reads one workspace with a bot token.

    *client* is for tests, which hand in a fake; production builds a
    ``WebClient`` with the SDK's rate-limit retry handler.
    """

    def __init__(self, token: str, *, client: WebClient | None = None) -> None:
        if client is None:
            client = WebClient(token=token)
            client.retry_handlers.append(
                RateLimitErrorRetryHandler(max_retry_count=MAX_RATE_LIMIT_RETRIES)
            )
        self._client = client
        self._names: dict[str, str] = {}

    # -- the token ---------------------------------------------------------

    def auth_test(self) -> SlackWorkspace:
        """Check the token and name the workspace it belongs to."""
        try:
            response = self._client.auth_test()
        except SlackApiError as exc:
            code = _error_code(exc)
            raise SlackAuthError(code) from exc
        return SlackWorkspace(
            team_id=str(response["team_id"]),
            team_name=str(response.get("team") or ""),
            bot_user_id=str(response.get("user_id") or ""),
            url=str(response.get("url") or ""),
        )

    # -- channels ----------------------------------------------------------

    def list_channels(self) -> list[SlackChannel]:
        """The public and private channels the bot is a member of.

        ``users.conversations``, not ``conversations.list``: the latter pages
        through every channel in the workspace to find the few the bot is in,
        which in a large workspace is hundreds of rate-limited calls.
        """
        channels = [
            SlackChannel(
                id=str(item["id"]),
                name=str(item.get("name") or item["id"]),
                is_private=bool(item.get("is_private")),
            )
            for item in self._paginate(
                self._client.users_conversations,
                "channels",
                types="public_channel,private_channel",
                exclude_archived=True,
            )
        ]
        return sorted(channels, key=lambda channel: channel.name)

    def channel_members(self, channel_id: str) -> set[str]:
        """The Slack user ids of everyone in *channel_id*, the bot included."""
        return {
            str(member)
            for member in self._paginate(
                self._client.conversations_members,
                "members",
                channel_id=channel_id,
                channel=channel_id,
            )
        }

    def user_id_for_email(self, email: str) -> str | None:
        """The Slack user whose email is *email*, or ``None`` when there is none.

        Needs ``users:read.email``. A deactivated account or a bot is no one: a
        person who left the workspace is not a member of anything any more.
        """
        try:
            response = self._client.users_lookupByEmail(email=email)
        except SlackApiError as exc:
            code = _error_code(exc)
            if code == "users_not_found":
                return None
            if code in _AUTH_ERRORS:
                raise SlackAuthError(code, exc.response.get("needed")) from exc
            raise
        user = response.get("user") or {}
        if user.get("deleted") or user.get("is_bot") or not user.get("id"):
            return None
        return str(user["id"])

    # -- threads -----------------------------------------------------------

    def threads(
        self,
        channel_id: str,
        *,
        oldest: float,
        latest: float | None = None,
        known_latest_reply: dict[str, str] | None = None,
        seen: set[str] | None = None,
    ) -> Iterator[SlackThread]:
        """Threads of a channel whose root was posted in ``[oldest, latest]``.

        *oldest* and *latest* are epoch seconds. ``conversations.history`` lists
        roots by their own timestamp, so a reply to an older thread is not found
        by a later window: the caller rescans a trailing window, and passes
        *known_latest_reply* -- thread ``ts`` to the ``latest_reply`` already
        stored -- so a thread that has not changed is not fetched again.
        *seen* collects the roots that still have something to keep; a cached
        thread missing from it was deleted.
        """
        known = known_latest_reply or {}
        params: dict[str, Any] = {"channel": channel_id, "oldest": f"{oldest:.6f}"}
        if latest is not None:
            params["latest"] = f"{latest:.6f}"
        for root in self._paginate(
            self._client.conversations_history,
            "messages",
            channel_id=channel_id,
            inclusive=True,
            **params,
        ):
            if root.get("subtype") in SKIP_SUBTYPES:
                continue
            ts = str(root["ts"])
            if root.get("thread_ts") not in (None, ts):
                # A reply also sent to the channel: its thread already has it.
                continue
            latest_reply = _version(root, str(root.get("latest_reply") or ts))
            if ts in known and known[ts] == latest_reply:
                if seen is not None:
                    seen.add(ts)
                continue
            raw = (
                self._replies(channel_id, ts)
                if int(root.get("reply_count") or 0) > 0
                else [root]
            )
            thread = self._build(channel_id, ts, latest_reply, raw)
            # One left with nothing to say is not seen, so its cached copy goes.
            if thread.messages:
                if seen is not None:
                    seen.add(ts)
                yield thread

    def thread(self, channel_id: str, thread_ts: str) -> SlackThread | None:
        """One thread, whole, or ``None`` when Slack no longer has it."""
        try:
            raw = self._replies(channel_id, thread_ts)
        except SlackApiError as exc:
            if _error_code(exc) == "thread_not_found":
                return None
            raise
        if not raw:
            return None
        latest = _version(raw[0], str(raw[0].get("latest_reply") or raw[-1]["ts"]))
        thread = self._build(channel_id, thread_ts, latest, raw)
        return thread if thread.messages else None

    def permalink(self, workspace: SlackWorkspace, channel_id: str, ts: str) -> str:
        """A link to a thread: ``<workspace>/archives/<channel>/p<ts, no dot>``."""
        return (
            f"{workspace.url.rstrip('/')}/archives/{channel_id}/p{ts.replace('.', '')}"
        )

    # -- internals ---------------------------------------------------------

    def _replies(self, channel_id: str, thread_ts: str) -> list[dict[str, Any]]:
        return list(
            self._paginate(
                self._client.conversations_replies,
                "messages",
                channel_id=channel_id,
                channel=channel_id,
                ts=thread_ts,
            )
        )

    def _paginate(
        self,
        method: Callable[..., Any],
        key: str,
        *,
        channel_id: str | None = None,
        **params: Any,
    ) -> Iterator[dict[str, Any]]:
        """Every item under *key*, following Slack's cursor.

        Any API error other than the two access answers and the auth ones is
        raised as it is: a loop that retries what it cannot fix never ends.
        """
        cursor: str | None = None
        while True:
            try:
                response = method(cursor=cursor, limit=PAGE_SIZE, **params)
            except SlackApiError as exc:
                code = _error_code(exc)
                if code in _ACCESS_ERRORS and channel_id is not None:
                    raise SlackAccessError(channel_id, code) from exc
                if code in _AUTH_ERRORS:
                    raise SlackAuthError(code, exc.response.get("needed")) from exc
                raise
            yield from response.get(key) or []
            cursor = (response.get("response_metadata") or {}).get("next_cursor")
            if not cursor:
                return

    def _build(
        self,
        channel_id: str,
        ts: str,
        latest_reply: str,
        raw: list[dict[str, Any]],
    ) -> SlackThread:
        messages = tuple(
            SlackMessage(
                ts=str(message["ts"]),
                author=self._author(message),
                text=render_text(message.get("text") or "", self._name),
                is_reply=str(message["ts"]) != ts,
            )
            for message in raw
            if message.get("subtype") not in SKIP_SUBTYPES
            and message.get("subtype") != _TOMBSTONE
        )
        return SlackThread(channel_id, ts, latest_reply, messages)

    def _author(self, message: dict[str, Any]) -> str:
        user = message.get("user")
        if user:
            return self._name(str(user))
        profile = message.get("bot_profile") or {}
        name = str(message.get("username") or profile.get("name") or "").strip()
        # The Workflow app posts on a person's behalf and says so in the body.
        if not name or name.lower() == "workflow":
            return _UNKNOWN_AUTHOR
        return name

    def _name(self, user_id: str) -> str:
        """A user's name, asked of Slack once."""
        if user_id not in self._names:
            try:
                user = self._client.users_info(user=user_id)["user"]
                profile = user.get("profile") or {}
                self._names[user_id] = (
                    str(
                        user.get("real_name")
                        or profile.get("display_name")
                        or user.get("name")
                        or ""
                    ).strip()
                    or user_id
                )
            except SlackApiError as exc:
                # A departed or hidden user is not a reason to fail the thread.
                logger.info("slack: no name for %s (%s)", user_id, _error_code(exc))
                self._names[user_id] = user_id
        return self._names[user_id]
