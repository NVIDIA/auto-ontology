# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP routes for uploading conversation transcripts.

Plain ``def`` handlers throughout: parsing, the store writes and the embedding
calls are all blocking, and FastAPI runs a plain handler on a worker thread
instead of the event loop.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse

from auto_ontology.dal import conversation_uploads as uploads_dal
from auto_ontology.dal.owners import EditSubject
from auto_ontology.dal.schema import ConversationOrigin
from auto_ontology.server.conversation_uploads import service
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.server.models import ConversationUploadConflict
from auto_ontology.server.owners import enforce_edit
from auto_ontology.server.pagination import LIMIT_QUERY, SKIP_QUERY
from auto_ontology.server.responses import (
    ConversationUploadPageResponse,
    ConversationUploadResponse,
    DeletedConversationUploadResponse,
)

router = APIRouter()

#: Uploading and deleting write memory every chat on the scope reads from, so
#: they are an admin's: no owner group can grant them on one row.
_MANAGE = EditSubject(permission="conversationUpload:manage", owner_id=None)
_READ = EditSubject(permission="conversationUpload:read", owner_id=None)

_CONFLICT_CODES: dict[type[Exception], str] = {
    service.ConversationExistsError: "exists",
    service.UploadInProgressError: "in_progress",
    service.UploadLostError: "lost",
    service.ConversationOwnedError: "owned",
    service.AmbiguousScopeError: "ambiguous",
}


#: The schedulers' bookkeeping, which the DAL rows carry and clients have no
#: use for.
_INTERNAL = frozenset({"build_heartbeat_at", "build_claimed_at", "source_version"})


_PRIVATE_ORIGINS = frozenset(
    {ConversationOrigin.APP.value, ConversationOrigin.SLACK.value}
)


def _visible(upload: Mapping[str, Any], request: Request) -> bool:
    """Whether the caller may see and manage *upload*.

    An uploaded file is any upload manager's. An app chat's memory is private
    to the user who had the chat: managing uploads is not a say over someone
    else's chats, and deleting the chat is what removes its memory. A Slack
    channel's is nobody's here: it is read by the channel's members, which
    who chose it need not be one of, and removing the channel deletes it.
    """
    if upload.get("origin") == ConversationOrigin.SLACK.value:
        return False
    if upload.get("origin") not in _PRIVATE_ORIGINS:
        return True
    user = resolve_internal_user(request, required=False)
    return user is not None and upload.get("uploaded_by") == user


def _found(upload_id: str, request: Request) -> Mapping[str, Any]:
    """*upload_id*'s upload if the caller may see it; 404 otherwise, as if absent."""
    upload = uploads_dal.get_upload(upload_id)
    if upload is None or not _visible(upload, request):
        raise HTTPException(status_code=404, detail="Upload not found")
    return upload


def _public(upload: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in upload.items() if key not in _INTERNAL}


def _conflict_code(exc: Exception) -> str:
    return next(code for kind, code in _CONFLICT_CODES.items() if isinstance(exc, kind))


@router.post(
    "/conversation-uploads",
    status_code=201,
    response_model=ConversationUploadResponse,
    responses={
        401: {
            "description": (
                "No user named: the upload becomes its uploader's memory, so "
                "it must come through the app, which names the signed-in user"
            )
        },
        409: {
            "model": ConversationUploadConflict,
            "description": (
                "The conversation exists and replace was not set, it is another "
                "user's, it is still being ingested, built or deleted, it was "
                "replaced, deleted or reset while this upload ingested, or the "
                "file is in several scopes and none was named; ``code`` says which"
            ),
        },
        413: {"description": "The file is larger than the upload limit"},
        422: {"description": "The file is not a readable transcript"},
        502: {
            "description": (
                "Ingesting failed. The upload is normally not kept; one that "
                "could not be cleared stays listed as ``failed``, to delete"
            )
        },
    },
)
def upload_conversation(
    request: Request,
    file: UploadFile = File(...),
    database_name: str | None = Form(
        default=None,
        description=(
            "Scope to write the turns under: an existing database to attach to, "
            "or a new name. Defaults to the file's name."
        ),
    ),
    conversation_id: str | None = Form(
        default=None,
        description=(
            "The transcript's id in its scope. Defaults to the file's name, "
            "suffixed past any other user's transcript of that name."
        ),
    ),
    replace: bool = Query(
        default=False,
        description="Replace the conversation if the scope already has it.",
    ),
) -> dict[str, Any] | JSONResponse:
    """Upload one transcript JSON file and ingest its turns.

    Accepts ``{"chat": [[message, ...], ...]}`` (sessions) or a flat
    ``{"messages": [...]}`` / ``[...]`` list, where each message has ``role``
    and ``content``. Returns once every turn is written and embedded, with the
    upload in status ``ingested``; turn search answers from it from then on.
    Its graph is then built in the background, through ``building`` to
    ``ready``, or ``failed`` with the error.

    The uploader owns the transcript: chat recalls it for them alone, and only
    they may replace it.
    """
    enforce_edit(request, _MANAGE)
    raw = file.file.read(service.MAX_UPLOAD_BYTES + 1)
    if len(raw) > service.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"The file is larger than {service.MAX_UPLOAD_BYTES} bytes.",
        )
    try:
        upload = service.upload_conversation(
            raw=raw,
            file_name=file.filename or "conversation.json",
            database_name=database_name,
            conversation_id=conversation_id,
            replace=replace,
            uploaded_by=resolve_internal_user(request, required=True),
        )
    except service.InvalidUploadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (
        service.AmbiguousScopeError,
        service.ConversationExistsError,
        service.ConversationOwnedError,
        service.UploadInProgressError,
        service.UploadLostError,
    ) as exc:
        return JSONResponse(
            status_code=409,
            content=ConversationUploadConflict(
                detail=str(exc), code=_conflict_code(exc)
            ).model_dump(),
        )
    except service.IngestFailedError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"data": _public(upload)}


def _csv(value: str | None) -> list[str]:
    """Split a comma-separated query value, dropping blanks."""
    return [item.strip() for item in (value or "").split(",") if item.strip()]


@router.get("/conversation-uploads", response_model=ConversationUploadPageResponse)
def list_conversation_uploads(
    request: Request,
    query: str | None = Query(
        default=None,
        description="Case-insensitive substring filter on the file name.",
    ),
    file_types: str | None = Query(
        default=None,
        description=(
            "Comma-separated file types, as the extension in upper case (``CSV``), "
            f"or ``{uploads_dal.NO_FILE_TYPE}`` for a name without one: only "
            "files of any of them."
        ),
    ),
    states: str | None = Query(
        default=None,
        description=(
            "Comma-separated states, of "
            f"{', '.join(f'``{state}``' for state in uploads_dal.UPLOAD_STATES)}: "
            "only files in any of them."
        ),
    ),
    sort_by: uploads_dal.UploadSort = Query(
        default="uploaded_at",
        description=(
            "What to order the files by. ``name`` leaves the extension out, "
            "``status`` follows the order a file moves through its states, and "
            "``uploaded_by`` orders by the uploader's account name. Ties fall "
            "back to the newest upload."
        ),
    ),
    descending: bool = Query(default=True, description="Reverse the order."),
    skip: int = SKIP_QUERY,
    limit: int | None = LIMIT_QUERY,
) -> dict[str, Any]:
    """List uploaded files, newest first by default, with their status.

    *query*, *file_types* and *states* filter the files, *sort_by* orders them,
    and *skip*/*limit* select one page of that order; ``total`` counts every
    match. Omitting *limit* returns every matching file.

    ``file_types`` and ``states`` in the response are the values present among
    every uploaded file, whatever the filters, and ``processing`` counts the
    files still ingesting, building or deleting. App chats' and Slack
    channels' memory is not listed: it is kept in step with the chats and
    channels, not uploaded.
    """
    enforce_edit(request, _READ)
    wanted_states = _csv(states)
    unknown = sorted(set(wanted_states) - set(uploads_dal.UPLOAD_STATES))
    if unknown:
        raise HTTPException(
            status_code=422, detail=f"Unknown states: {', '.join(unknown)}"
        )
    filters = {
        "search": query,
        "file_types": [
            t if t == uploads_dal.NO_FILE_TYPE else t.upper() for t in _csv(file_types)
        ],
        "states": wanted_states,
    }
    rows = uploads_dal.page_uploads(
        **filters, sort_by=sort_by, descending=descending, skip=skip, limit=limit
    )
    # The count is a second read, so it is worth skipping for the request that
    # asked for everything: a whole unpaged list already is its own total.
    total = (
        uploads_dal.count_uploads(**filters) if skip or limit is not None else len(rows)
    )
    return {
        "data": [_public(upload) for upload in rows],
        "count": len(rows),
        "total": total,
        **uploads_dal.upload_summary(),
    }


@router.get(
    "/conversation-uploads/{upload_id}",
    response_model=ConversationUploadResponse,
    responses={404: {"description": "No such upload"}},
)
def get_conversation_upload(request: Request, upload_id: str) -> dict[str, Any]:
    """Read one uploaded conversation and its status.

    Another user's app chat memory is not found.
    """
    enforce_edit(request, _READ)
    return {"data": _public(_found(upload_id, request))}


@router.post(
    "/conversation-uploads/{upload_id}/rebuild",
    status_code=202,
    response_model=ConversationUploadResponse,
    responses={
        404: {"description": "No such upload"},
        409: {
            "description": (
                "The conversation is still being processed, or has no ingested "
                "turns to build from"
            )
        },
    },
)
def rebuild_conversation_graph(request: Request, upload_id: str) -> dict[str, Any]:
    """Build an uploaded conversation's graph again, in the background.

    For a build that failed, or a graph to refresh. Returns the upload back in
    status ``ingested``, waiting for its build; one already waiting is
    returned as it is. A graph already built keeps answering until the new
    one replaces it. An upload whose ingest failed has no turns to build from
    and must be uploaded again. Another user's app chat memory is not found.
    """
    enforce_edit(request, _MANAGE)
    _found(upload_id, request)
    try:
        upload = service.rebuild_conversation_graph(upload_id)
    except (service.UploadInProgressError, service.NotBuildableError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if upload is None:
        raise HTTPException(status_code=404, detail="Upload not found")
    return {"data": _public(upload)}


@router.delete(
    "/conversation-uploads/{upload_id}",
    response_model=DeletedConversationUploadResponse,
    responses={
        404: {"description": "No such upload"},
        409: {
            "description": "The conversation is still being ingested, built or deleted"
        },
        502: {"description": "Its vectors could not be cleared; the upload is kept"},
    },
)
def delete_conversation_upload(request: Request, upload_id: str) -> dict[str, Any]:
    """Delete an uploaded conversation with its turns, graph and vectors.

    When it was the last thing in a scope created for it, the scope's database
    is deleted too, and ``scope_removed`` says so. A failed delete keeps the
    upload, so deleting it again retries. Another user's app chat memory is
    not found: it goes when its chat is deleted.
    """
    enforce_edit(request, _MANAGE)
    _found(upload_id, request)
    try:
        deleted = service.delete_conversation_upload(upload_id)
    except service.UploadInProgressError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except service.VectorCleanupError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if deleted is None:
        raise HTTPException(status_code=404, detail="Upload not found")
    return {"data": asdict(deleted)}
