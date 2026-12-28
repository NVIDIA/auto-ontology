# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connecting a Slack workspace and choosing the channels learned from.

A connection is a bot token and the workspace it belongs to; the token lives in
Vault (:mod:`auto_ontology.conversations.slack_token`), or on the connection's
row where Vault is not configured. A chosen channel is learned into the shared
Slack memory: the ingestion service's sync reads the channel and writes its
threads as one conversation, recalled only for the channel's members.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

from auto_ontology.connectors import vault
from auto_ontology.conversations import slack_token
from auto_ontology.conversations.slack_api import (
    SlackApiClient,
    SlackAuthError,
    SlackWorkspace,
)
from auto_ontology.conversations.sources.slack_api import conversation_id
from auto_ontology.conversations.store import SLACK_MEMORY
from auto_ontology.dal import conversation_uploads as uploads_dal
from auto_ontology.dal import slack as slack_dal
from auto_ontology.dal.schema import ConversationOrigin
from auto_ontology.server.conversation_uploads import service as uploads_service

logger = logging.getLogger(__name__)

SlackConnectionExistsError = slack_dal.SlackConnectionExistsError
SlackAuthError = SlackAuthError

_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


class InvalidSlackRequestError(ValueError):
    """The request is not one that can be carried out (maps to 422)."""


class SlackNotFoundError(LookupError):
    """The connection or channel does not exist (maps to 404)."""


class SlackChannelUnavailableError(RuntimeError):
    """The bot is not in the channel, or it does not exist (maps to 422)."""


def client_for(connection: Mapping[str, Any]) -> SlackApiClient:
    """A client for *connection*, from its stored token."""
    token = slack_token.read_token(str(connection["name"]))
    if not token:
        raise SlackAuthError("token_not_found")
    return SlackApiClient(token)


_TEAM_ID = re.compile(r"^T[A-Z0-9]{6,}$")


def _host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def configured_workspace(raw: str) -> str:
    """The workspace an admin entered, as a team id or a ``*.slack.com`` host.

    Takes ``T0123ABCD``, ``your-workspace``, ``your-workspace.slack.com`` or
    its ``https://`` address.
    """
    value = raw.strip()
    if _TEAM_ID.match(value):
        return value
    value = value.lower()
    try:
        host = _host(value if "://" in value else f"https://{value}")
    except ValueError:
        host = ""
    if host and "." not in host:
        host = f"{host}.slack.com"
    if not host.endswith(".slack.com") or host == ".slack.com":
        raise InvalidSlackRequestError(
            "Enter the workspace as its address (your-workspace.slack.com) or "
            "its team id (T…)"
        )
    return host


def matches(workspace: SlackWorkspace, configured: str) -> bool:
    """Whether the token's workspace is the one configured."""
    return configured in (workspace.team_id, _host(workspace.url))


def connection_name(workspace: SlackWorkspace) -> str:
    """The name a workspace is kept under: the first label of its address.

    ``your-workspace`` for ``your-workspace.slack.com``. It only keys the
    token's Vault secret; the team id stands in where the address gives none.
    """
    host = _host(workspace.url)
    label = host.split(".", 1)[0] if host.endswith(".slack.com") else ""
    name = re.sub(r"[^a-z0-9_-]+", "-", label).strip("-_")[:40]
    return name if _NAME.match(name) else workspace.team_id.lower()


def create_connection(
    *, workspace: str, token: str, created_by: str | None
) -> dict[str, Any]:
    """Connect the configured *workspace* with *token*, after Slack confirms it.

    The token must belong to that workspace: Slack names the workspace a token
    is for, and a token for another one is refused rather than read. The token
    goes to Vault; without Vault it is kept on the connection's row, and the
    connection returned says so with ``token_in_database``.
    """
    configured = configured_workspace(workspace)
    token = token.strip()
    if not token.startswith("xoxb-"):
        raise InvalidSlackRequestError(
            "Use the bot token of the Slack app (it starts with 'xoxb-')"
        )
    found = SlackApiClient(token).auth_test()
    if not matches(found, configured):
        raise InvalidSlackRequestError(
            f"This token belongs to {found.team_name or found.team_id} "
            f"({_host(found.url) or found.team_id}), not {configured}"
        )
    name = connection_name(found)
    if slack_dal.database_exists(slack_token.vault_path(name)):
        # One made before the name was reserved: its credentials share the
        # token's Vault key, and storing the token would overwrite them.
        raise InvalidSlackRequestError(
            f"A database is already named {slack_token.vault_path(name)!r}: "
            "rename or remove it before connecting this workspace"
        )
    with slack_dal.connection_lock(name):
        connection = slack_dal.add_connection(
            name=name,
            team_id=found.team_id,
            team_name=found.team_name,
            bot_user_id=found.bot_user_id,
            workspace_url=found.url,
            created_by=created_by,
        )
        try:
            in_vault = slack_token.store_token(name, token)
        except Exception:
            # Vault may hold the token even though keeping it failed after.
            # Until it is gone the connection stays, so disconnecting retries.
            slack_token.delete_token(name)
            slack_dal.delete_connection(str(connection["id"]))
            raise
    return {**connection, "token_in_database": not in_vault}


def _connection(connection_id: str) -> dict[str, Any]:
    connection = slack_dal.get_connection(connection_id)
    if connection is None:
        raise SlackNotFoundError("Slack connection not found")
    return connection


def _channel(channel_sync_id: str) -> dict[str, Any]:
    channel = slack_dal.get_channel(channel_sync_id)
    if channel is None:
        raise SlackNotFoundError("Slack channel not found")
    return channel


def get_connection(connection_id: str) -> dict[str, Any]:
    return _connection(connection_id)


def get_channel(channel_sync_id: str) -> dict[str, Any]:
    return _channel(channel_sync_id)


def list_connections() -> list[dict[str, Any]]:
    """Connections with how many channels each syncs."""
    counts: dict[str, int] = {}
    for channel in slack_dal.list_channels():
        key = str(channel["connection_id"])
        counts[key] = counts.get(key, 0) + 1
    return [
        {**connection, "channels": counts.get(str(connection["id"]), 0)}
        for connection in slack_dal.list_connections()
    ]


def test_connection(connection_id: str) -> dict[str, Any]:
    """Check the stored token still works; returns what Slack says it is."""
    connection = _connection(connection_id)
    workspace = client_for(connection).auth_test()
    return {
        "team_id": workspace.team_id,
        "team_name": workspace.team_name,
        "bot_user_id": workspace.bot_user_id,
    }


def available_channels(connection_id: str) -> list[dict[str, Any]]:
    """Channels the bot is in, each with its sync row when chosen."""
    connection = _connection(connection_id)
    chosen = {str(c["channel_id"]): c for c in slack_dal.list_channels(connection_id)}
    result = [
        {
            "channel_id": channel.id,
            "channel_name": channel.name,
            "is_private": channel.is_private,
            "sync": chosen.get(channel.id),
        }
        for channel in client_for(connection).list_channels()
    ]
    return result


def choose_channel(
    *,
    connection_id: str,
    channel_id: str,
    created_by: str,
) -> dict[str, Any]:
    """Learn from *channel_id*, into the shared Slack memory.

    The channel must be one the bot is in: choosing another would only fail on
    the first sync. What it teaches is recalled for the channel's members.
    Refused while a database connection is called ``slack``, which predates
    the name being reserved: the memory would be filed under it.
    """
    connection = _connection(connection_id)
    if slack_dal.database_is_catalog(SLACK_MEMORY) or vault.has_secret(SLACK_MEMORY):
        raise InvalidSlackRequestError(
            f"A database connection is called '{SLACK_MEMORY}', the name Slack "
            "memory is kept under: rename it, then choose the channel again"
        )
    found = next(
        (c for c in client_for(connection).list_channels() if c.id == channel_id),
        None,
    )
    if found is None:
        raise SlackChannelUnavailableError(
            "The bot is not in that channel: invite it with /invite, then choose "
            "the channel again"
        )
    row = slack_dal.add_channel(
        connection_id=connection_id,
        channel_id=found.id,
        channel_name=found.name,
        is_private=found.is_private,
        database_id=slack_dal.ensure_database(SLACK_MEMORY),
        created_by=created_by,
    )
    return _channel(str(row["id"]))


def set_channel_enabled(channel_sync_id: str, enabled: bool) -> dict[str, Any]:
    row = slack_dal.set_channel_enabled(channel_sync_id, enabled)
    if row is None:
        raise SlackNotFoundError("Slack channel not found")
    return row


def _forget(channel: Mapping[str, Any], team_id: str) -> None:
    """Remove the memory a channel wrote: its turns, graph and vectors.

    Only what a sync wrote: an upload can carry any conversation id, so one
    that happens to share the channel's is not the channel's to delete.
    """
    wanted = conversation_id(team_id, str(channel["channel_id"]))
    for upload in uploads_dal.list_uploads():
        if (
            upload.get("origin") == ConversationOrigin.SLACK.value
            and upload["database_name"] == channel["database_name"]
            and upload["conversation_id"] == wanted
        ):
            uploads_service.delete_conversation_upload(str(upload["id"]))


def _forget_late_writes(channels: list[dict[str, Any]], team_id: str) -> None:
    """Sweep channels already removed; what is left is recalled by nobody.

    Their readers went with their rows, so a transcript this cannot delete yet
    (a build holds it) is not recalled, and is not worth failing the delete.
    """
    for channel in channels:
        try:
            _forget(channel, team_id)
        except Exception:
            logger.warning(
                "Could not delete what Slack channel %s wrote while it was removed",
                channel["channel_name"],
                exc_info=True,
            )


def delete_channel(channel_sync_id: str) -> None:
    """Stop learning from a channel and forget what it taught.

    The memory goes first: a failed delete leaves the channel chosen, so
    deleting again retries, rather than orphaning memory nothing lists. It is
    swept again after the row goes, for a sync that wrote in between; one
    writing later finds the row gone and deletes what it wrote.
    """
    channel = _channel(channel_sync_id)
    connection = _connection(str(channel["connection_id"]))
    _forget(channel, str(connection["team_id"]))
    slack_dal.delete_channel(channel_sync_id)
    _forget_late_writes([channel], str(connection["team_id"]))


def delete_connection(connection_id: str) -> None:
    """Remove a connection, its channels' memory, and its token.

    The token goes before the row, so a failure leaves the connection listed
    and disconnecting it again retries, rather than a token nothing names.
    """
    connection = _connection(connection_id)
    channels = slack_dal.list_channels(connection_id)
    for channel in channels:
        _forget(channel, str(connection["team_id"]))
    with slack_dal.connection_lock(str(connection["name"])):
        # Another disconnect may have finished while this waited, and a new
        # connection taken the name: its token is not this one's to delete.
        if slack_dal.get_connection(connection_id) is not None:
            slack_token.delete_token(str(connection["name"]))
            slack_dal.delete_connection(connection_id)
    _forget_late_writes(channels, str(connection["team_id"]))
