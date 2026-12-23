# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Slack channel read live, as the turns of one conversation.

The export reader (:mod:`~auto_ontology.conversations.sources.slack`) parses
text somebody else flattened. This reads threads a sync fetched from the Slack
API and kept in ``slack_thread``, so there is nothing to parse back out: each
message already has its author, its time and its text.

What the two share is everything after that. Redaction, the workflow app's
authors and its reminders, one turn per thread, a session per UTC day: all of it
is :func:`~auto_ontology.conversations.sources.slack.resolve_author`,
:func:`~auto_ontology.conversations.sources.slack.sessions_from_threads` and
:func:`~auto_ontology.conversations.model.turns_from_sessions`, so a channel
read here and the same channel exported come out as the same turns.

A conversation is a channel: ``slack:<team id>:<channel id>``, keyed on ids so a
renamed channel stays the same conversation.
"""

from __future__ import annotations

from typing import Any

from auto_ontology.conversations.model import Turn, turns_from_sessions
from auto_ontology.conversations.slack_api import stamp
from auto_ontology.conversations.sources.base import ConversationSource
from auto_ontology.conversations.sources.slack import (
    Message,
    resolve_author,
    sessions_from_threads,
)
from auto_ontology.dal import slack as slack_dal

__all__ = ["SLACK_PREFIX", "STORED_SOURCE", "SlackApiSource", "conversation_id"]

SLACK_PREFIX = "slack:"

#: The format stored on each turn. It is what the export reader's turns carry
#: too: both are Slack threads, and ``conversation_upload.origin`` says which
#: way they arrived. Not :attr:`SlackApiSource.source`, which is the registry
#: key, as the app chat source's is while its turns are stored as ``chat``.
STORED_SOURCE = "slack"


def conversation_id(team_id: str, channel_id: str) -> str:
    """The id of a channel's conversation."""
    return f"{SLACK_PREFIX}{team_id}:{channel_id}"


def _messages(cached: list[dict[str, Any]]) -> list[Message]:
    return [
        Message(
            is_reply=bool(message.get("is_reply")),
            stamp=stamp(message["ts"]),
            author=str(message.get("author") or "Unknown User"),
            body=str(message.get("text") or ""),
        )
        for message in cached
    ]


class SlackApiSource(ConversationSource):
    """The cached threads of one chosen channel.

    Built from a ``slack_channel_sync`` row's id, the way the app chat source is
    built from a database and an owner: what is read is decided by the caller,
    and nothing here calls Slack.
    """

    def __init__(self, channel_sync_id: str) -> None:
        # Construction reads nothing, as every source's: the row is read when
        # the first question is asked of it.
        self._channel_sync_id = channel_sync_id
        self._loaded: tuple[dict[str, Any], dict[str, Any]] | None = None

    @property
    def source(self) -> str:
        return "slack_live"

    def _rows(self) -> tuple[dict[str, Any], dict[str, Any]]:
        if self._loaded is None:
            channel = slack_dal.get_channel(self._channel_sync_id)
            if channel is None:
                raise ValueError(
                    f"no Slack channel is chosen for sync: {self._channel_sync_id}"
                )
            connection = slack_dal.get_connection(channel["connection_id"])
            if connection is None:
                raise ValueError(f"channel {self._channel_sync_id} has no connection")
            self._loaded = (channel, connection)
        return self._loaded

    @property
    def conversation_id(self) -> str:
        channel, connection = self._rows()
        return conversation_id(connection["team_id"], channel["channel_id"])

    def get_conversations(self) -> list[str]:
        return [self.conversation_id]

    def get_turns(self, conversation_id: str) -> list[Turn]:
        sessions, _ = self._sessions(conversation_id)
        return turns_from_sessions(sessions)

    def thread_metadata(self, conversation_id: str) -> list[dict[str, Any]]:
        """One row per turn: who posted, how many replied, and the permalink."""
        _, metadata = self._sessions(conversation_id)
        return metadata

    def _sessions(
        self, conversation_id: str
    ) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
        if conversation_id != self.conversation_id:
            raise ValueError(
                f"conversation id {conversation_id!r} is not this channel's: "
                f"expected {self.conversation_id!r}"
            )
        channel, connection = self._rows()
        host = str(connection["workspace_url"]).rstrip("/")
        threads = []
        for row in slack_dal.channel_threads(channel["id"]):
            parsed = resolve_author(_messages(list(row["messages"])))
            if not parsed:
                continue
            ts = str(row["thread_ts"])
            threads.append(
                (
                    parsed,
                    {
                        "source": {
                            "ts": ts,
                            "thread_link": (
                                f"{host}/archives/{channel['channel_id']}"
                                f"/p{ts.replace('.', '')}"
                                if host
                                else ""
                            ),
                        }
                    },
                )
            )
        return sessions_from_threads(threads)
