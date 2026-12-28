# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP routes for connecting Slack and choosing the channels learned from.

Plain ``def`` handlers: the Slack calls and the store writes block, and FastAPI
runs a plain handler on a worker thread.
"""

from __future__ import annotations

from datetime import date
from typing import Any
from urllib.error import URLError

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field
from slack_sdk.errors import SlackApiError

from auto_ontology.conversations.slack_api import SlackAccessError, SlackAuthError
from auto_ontology.dal import slack as slack_dal
from auto_ontology.dal.owners import EditSubject
from auto_ontology.infra.feature_flags import (
    SLACK_CONVERSATION_ENABLED_KEY,
    is_memory_source_enabled,
)
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.server.ingestion.proxy import trigger_slack_sync
from auto_ontology.server.owners import enforce_edit
from auto_ontology.server.responses import (
    SlackAvailableChannelListResponse,
    SlackChannelSyncListResponse,
    SlackChannelSyncResponse,
    SlackConnectionCreatedResponse,
    SlackConnectionListResponse,
    SlackConnectionTestResponse,
)
from auto_ontology.server.slack import service

router = APIRouter()

#: What a workspace's channels teach chat is shared infrastructure, so these are
#: an admin's: no owner group can grant them on one row.
_MANAGE = EditSubject(permission="slackConnection:manage", owner_id=None)
_READ = EditSubject(permission="slackConnection:read", owner_id=None)

_NOT_FOUND = {404: {"description": "No such connection or channel"}}


class CreateSlackConnection(BaseModel):
    workspace: str = Field(
        description="The workspace to connect: its address "
        "(your-workspace.slack.com) or team id (T...)."
    )
    token: str = Field(
        description="The bot token (xoxb-...) of the Slack app installed there."
    )


class ChooseSlackChannel(BaseModel):
    connection_id: str
    channel_id: str


class UpdateSlackChannel(BaseModel):
    enabled: bool


def _user(request: Request) -> str:
    user = resolve_internal_user(request, required=True)
    assert user is not None
    return user


def _public(channel: dict[str, Any]) -> dict[str, Any]:
    """A channel row without the sync's watermark and bookkeeping."""
    hidden = {"oldest_ts", "unreadable_since", "database_id"}
    return {k: v for k, v in channel.items() if k not in hidden}


def _list_chosen() -> list[dict[str, Any]]:
    return slack_dal.list_channels()


#: What slack_sdk's urllib transport raises when Slack cannot be reached.
_UNREACHABLE = (URLError, TimeoutError, ConnectionError)
#: Slack failing to answer, after the client's retries (a rate limit or another
#: API error), or not being reached: Slack's side, so ``502``.
_SLACK_DOWN = (SlackApiError, *_UNREACHABLE)


def _slack_errors(exc: Exception) -> HTTPException:
    if isinstance(exc, SlackAuthError):
        return HTTPException(status_code=502, detail=str(exc))
    if isinstance(exc, SlackApiError):
        code = exc.response.get("error") if exc.response else None
        return HTTPException(
            status_code=502, detail=f"Slack answered with an error: {code or 'unknown'}"
        )
    if isinstance(exc, _UNREACHABLE):
        return HTTPException(status_code=502, detail="Slack could not be reached")
    if isinstance(exc, service.SlackNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    return HTTPException(status_code=422, detail=str(exc))


@router.post(
    "/slack/connections",
    status_code=201,
    response_model=SlackConnectionCreatedResponse,
    responses={
        401: {"description": "No user named"},
        409: {"description": "The workspace is already connected"},
        422: {
            "description": "The workspace is malformed, the token is not a bot "
            "token, or the token belongs to another workspace"
        },
        502: {"description": "Slack rejected the token, failed or was unreachable"},
    },
)
def create_slack_connection(
    request: Request, body: CreateSlackConnection
) -> dict[str, Any]:
    """Connect a configured Slack workspace with its bot token.

    The token is checked with Slack, which says which workspace it is for; it
    must be the one configured. It is set only here, never from the
    environment, and never returned. It is kept
    in Vault; without Vault it is kept unencrypted on the connection, which
    ``token_in_database`` reports so the caller can warn.
    """
    enforce_edit(request, _MANAGE)
    user = _user(request)
    try:
        connection = service.create_connection(
            workspace=body.workspace, token=body.token, created_by=user
        )
    except service.SlackConnectionExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (service.InvalidSlackRequestError, SlackAuthError, *_SLACK_DOWN) as exc:
        raise _slack_errors(exc) from exc
    return {"data": {"connection": {**connection, "channels": 0}}}


@router.get("/slack/connections", response_model=SlackConnectionListResponse)
def list_slack_connections(request: Request) -> dict[str, Any]:
    """List connected Slack workspaces."""
    enforce_edit(request, _READ)
    connections = service.list_connections()
    return {"data": connections, "count": len(connections)}


@router.post(
    "/slack/connections/{connection_id}/test",
    response_model=SlackConnectionTestResponse,
    responses={
        **_NOT_FOUND,
        502: {
            "description": "Slack rejected the stored token, failed or was unreachable"
        },
    },
)
def test_slack_connection(request: Request, connection_id: str) -> dict[str, Any]:
    """Check that the stored token still works."""
    enforce_edit(request, _MANAGE)
    try:
        return {"data": service.test_connection(connection_id)}
    except (service.SlackNotFoundError, SlackAuthError, *_SLACK_DOWN) as exc:
        raise _slack_errors(exc) from exc


@router.delete(
    "/slack/connections/{connection_id}",
    status_code=200,
    responses={
        **_NOT_FOUND,
        409: {"description": "A channel's memory is being ingested, built or deleted"},
        502: {"description": "A channel's vectors could not be cleared; kept"},
    },
)
def delete_slack_connection(request: Request, connection_id: str) -> dict[str, Any]:
    """Disconnect a workspace: forget what its channels taught, and its token."""
    enforce_edit(request, _MANAGE)
    _forget_guard(lambda: service.delete_connection(connection_id))
    return {"data": {"deleted": True}}


def _forget_guard(action: Any) -> None:
    from auto_ontology.server.conversation_uploads import service as uploads

    try:
        action()
    except service.SlackNotFoundError as exc:
        raise _slack_errors(exc) from exc
    except uploads.UploadInProgressError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except uploads.VectorCleanupError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get(
    "/slack/connections/{connection_id}/channels",
    response_model=SlackAvailableChannelListResponse,
    responses={
        **_NOT_FOUND,
        502: {
            "description": "Slack rejected the stored token, failed or was unreachable"
        },
    },
)
def list_available_slack_channels(
    request: Request, connection_id: str
) -> dict[str, Any]:
    """List the channels the bot is in, marking those chosen for sync.

    A bot reads only where it was invited, so a channel missing here needs
    ``/invite`` in Slack first.
    """
    enforce_edit(request, _READ)
    try:
        channels = service.available_channels(connection_id)
    except (service.SlackNotFoundError, SlackAuthError, *_SLACK_DOWN) as exc:
        raise _slack_errors(exc) from exc
    for channel in channels:
        if channel["sync"] is not None:
            channel["sync"] = _public(channel["sync"])
    return {"data": channels, "count": len(channels)}


@router.get("/slack/channels", response_model=SlackChannelSyncListResponse)
def list_slack_channels(request: Request) -> dict[str, Any]:
    """List the channels chosen for sync, with how each last ran."""
    enforce_edit(request, _READ)
    channels = [_public(c) for c in _list_chosen()]
    return {"data": channels, "count": len(channels)}


@router.post(
    "/slack/channels",
    status_code=201,
    response_model=SlackChannelSyncResponse,
    responses={
        **_NOT_FOUND,
        401: {"description": "No user named"},
        422: {
            "description": "The bot is not in the channel, or a database "
            "connection is called slack"
        },
        502: {
            "description": "Slack rejected the stored token, failed or was unreachable"
        },
    },
)
def choose_slack_channel(request: Request, body: ChooseSlackChannel) -> dict[str, Any]:
    """Learn from a channel, into the shared Slack memory.

    Chat recalls what it teaches for the channel's members alone: the app
    users whose verified email is a member's in Slack. Choosing a channel
    again keeps what it has synced.
    """
    enforce_edit(request, _MANAGE)
    user = _user(request)
    try:
        channel = service.choose_channel(
            connection_id=body.connection_id,
            channel_id=body.channel_id,
            created_by=user,
        )
    except (
        service.SlackNotFoundError,
        service.InvalidSlackRequestError,
        service.SlackChannelUnavailableError,
        SlackAuthError,
        SlackAccessError,
        *_SLACK_DOWN,
    ) as exc:
        raise _slack_errors(exc) from exc
    return {"data": _public(channel)}


@router.patch(
    "/slack/channels/{channel_sync_id}",
    response_model=SlackChannelSyncResponse,
    responses=_NOT_FOUND,
)
def update_slack_channel(
    request: Request, channel_sync_id: str, body: UpdateSlackChannel
) -> dict[str, Any]:
    """Turn a channel's sync on or off. What it has taught is kept."""
    enforce_edit(request, _MANAGE)
    try:
        return {
            "data": _public(service.set_channel_enabled(channel_sync_id, body.enabled))
        }
    except service.SlackNotFoundError as exc:
        raise _slack_errors(exc) from exc


@router.delete(
    "/slack/channels/{channel_sync_id}",
    status_code=200,
    responses={
        **_NOT_FOUND,
        409: {
            "description": "The channel's memory is being ingested, built or deleted"
        },
        502: {"description": "Its vectors could not be cleared; the channel is kept"},
    },
)
def delete_slack_channel(request: Request, channel_sync_id: str) -> dict[str, Any]:
    """Stop learning from a channel and forget what it taught."""
    enforce_edit(request, _MANAGE)
    _forget_guard(lambda: service.delete_channel(channel_sync_id))
    return {"data": {"deleted": True}}


@router.post(
    "/slack/sync",
    status_code=202,
    responses={
        409: {"description": "Learning from Slack channels is turned off"},
        502: {"description": "The ingestion service could not be reached"},
    },
)
def sync_slack(
    request: Request,
    channel: str | None = Query(
        default=None, description="Only this channel sync's id; default every one."
    ),
    since: date | None = Query(
        default=None,
        description="Read history from this UTC date (YYYY-MM-DD). A first sync "
        "reads from it instead of the default 30 days; a channel synced before "
        "reads from it only when it is earlier than where a pass would start.",
    ),
) -> dict[str, Any]:
    """Ask the ingestion service to sync now, instead of at its next pass."""
    enforce_edit(request, _MANAGE)
    if not is_memory_source_enabled(SLACK_CONVERSATION_ENABLED_KEY):
        raise HTTPException(
            status_code=409,
            detail="Learning from Slack channels, or Conversation Memory, is turned off",
        )
    if not trigger_slack_sync(
        channel=channel, since=since.isoformat() if since else None
    ):
        raise HTTPException(
            status_code=502, detail="The ingestion service could not be reached"
        )
    return {"data": {"started": True}}
