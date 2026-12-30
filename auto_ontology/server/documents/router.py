# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP routes for uploaded files: chat transcripts and documents.

Plain ``def`` handlers throughout: checking a file, the store writes, the
embedding calls and the call to the ingestion service are all blocking, and
FastAPI runs a plain handler on a worker thread instead of the event loop.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import JSONResponse

from auto_ontology.dal import conversation_uploads as uploads_dal
from auto_ontology.dal import documents as documents_dal
from auto_ontology.dal import uploaded_files as files_dal
from auto_ontology.dal.documents import DocumentInProgressError
from auto_ontology.dal.owners import EditSubject
from auto_ontology.dal.schema import ConversationOrigin, DocumentStatus
from auto_ontology.dal.uploaded_files import CONVERSATION, DOCUMENT
from auto_ontology.documents.errors import DocumentError
from auto_ontology.infra.feature_flags import (
    DOCUMENT_CHAT_ENABLED_KEY,
    is_flag_enabled,
)
from auto_ontology.server.conversation_uploads import service as conversations
from auto_ontology.server.documents import service
from auto_ontology.server.documents.body_limit import BoundedUploadRoute
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.server.ingestion.proxy import (
    DocumentRefusedError,
    IngestionUnavailableError,
)
from auto_ontology.server.models import UploadConflict
from auto_ontology.server.owners import enforce_edit
from auto_ontology.server.pagination import LIMIT_QUERY, SKIP_QUERY
from auto_ontology.server.responses import (
    DeletedFileResponse,
    DocumentChunkPageResponse,
    DocumentPassageResponse,
    DocumentSearchResponse,
    UploadedFilePageResponse,
    UploadedFileResponse,
)

router = APIRouter(route_class=BoundedUploadRoute)

#: Uploading and deleting write memory other chats read from, so
#: they are an admin's: no owner group can grant them on one row.
_MANAGE = EditSubject(permission="conversationUpload:manage", owner_id=None)
_READ = EditSubject(permission="conversationUpload:read", owner_id=None)

_CONFLICT_CODES: dict[type[Exception], str] = {
    conversations.ConversationExistsError: "exists",
    conversations.UploadInProgressError: "in_progress",
    conversations.UploadLostError: "lost",
    conversations.ConversationOwnedError: "owned",
    conversations.AmbiguousScopeError: "ambiguous",
}

_NOT_FOUND = "Upload not found"
_NOT_FOUND_RESPONSE: dict[int | str, dict[str, Any]] = {
    404: {"description": "No such upload"}
}

#: The most passages one search may ask for.
_MAX_HITS = 50


def _visible(upload: Mapping[str, Any], request: Request) -> bool:
    """Whether the caller may see and manage the transcript *upload*.

    An uploaded file is any upload manager's. An app chat's memory is private
    to the user who had the chat: managing uploads is not a say over someone
    else's chats, and deleting the chat is what removes its memory. A transcript
    that came any other way is nobody's here, until this says otherwise.
    """
    origin = upload.get("origin")
    if origin == ConversationOrigin.UPLOAD.value:
        return True
    if origin != ConversationOrigin.APP.value:
        return False
    user = resolve_internal_user(request, required=False)
    return user is not None and upload.get("uploaded_by") == user


def _found(file_id: str, request: Request) -> tuple[str, Mapping[str, Any]]:
    """The kind and row of *file_id*; 404 if the caller may not see it, as if absent."""
    document = documents_dal.get_document(file_id)
    if document is not None:
        return DOCUMENT, document
    upload = uploads_dal.get_upload(file_id)
    if upload is None or not _visible(upload, request):
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return CONVERSATION, upload


def _public(kind: str, row: Mapping[str, Any]) -> dict[str, Any]:
    if kind == DOCUMENT:
        return service.public_document(row)
    return service.public_conversation(row)


def _conflict(detail: str, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=409,
        content=UploadConflict(detail=detail, code=code).model_dump(),
    )


@router.post(
    "/documents",
    status_code=202,
    response_model=UploadedFileResponse,
    responses={
        200: {
            "model": UploadedFileResponse,
            "description": (
                "The document was already made from this very file, and "
                "replace was not set: nothing was queued"
            ),
        },
        201: {
            "model": UploadedFileResponse,
            "description": "A chat transcript, ingested",
        },
        202: {"description": "A document, queued for processing"},
        401: {
            "description": (
                "No user named: a transcript becomes its uploader's memory, so "
                "an upload must come through the app, which names the "
                "signed-in user"
            )
        },
        409: {
            "model": UploadConflict,
            "description": (
                "The file exists and replace was not set, it is still being "
                "processed or deleted, or, for a transcript, it is another "
                "user's, it was replaced, deleted or reset while this upload "
                "ingested, or its uploader has several copies of it; "
                "``code`` says which"
            ),
        },
        413: {"description": "The file is larger than the limit for its kind"},
        422: {
            "description": (
                "The file is of a type that is not read, is broken, or has too "
                "many pages, or conversation_id was given for a document"
            )
        },
        502: {
            "description": (
                "Ingesting a transcript failed. It is normally not kept; one "
                "that could not be cleared stays listed as ``failed``, to delete"
            )
        },
        503: {"description": "The ingestion service could not take the document"},
    },
)
def upload_document(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    conversation_id: str | None = Form(
        default=None,
        description=(
            "For a transcript only: its id. Defaults to the file's "
            "name, suffixed past any other user's transcript of that name."
        ),
    ),
    replace: bool = Query(
        default=False,
        description=(
            "Replace the file if it is already uploaded. The same file is then "
            "read again, by the parsers as they are set up now."
        ),
    ),
) -> dict[str, Any] | JSONResponse:
    """Upload one file: a docx, pptx, html, pdf, txt, md or json.

    A json, txt or md file that holds JSON laid out as a chat transcript is a
    conversation. That is
    ``{"chat": [[message, ...], ...]}`` (sessions) or a flat
    ``{"messages": [...]}`` / ``[...]`` list, where each message has ``role``
    and ``content``. The request returns once every turn is written and
    embedded, in status ``ingested``; its graph is then built in the
    background. The uploader owns it: chat recalls it for them alone, and only
    they may replace it.

    Any other file is a document, shared with everyone. It is queued, and read in the background, through ``parsing`` and
    ``embedding`` to ``ready``, or ``failed`` with the error. The file itself
    is deleted then. A replacement is listed beside the version it replaces,
    which stays searchable until the replacement is ready.
    """
    enforce_edit(request, _MANAGE)
    uploaded_by = resolve_internal_user(request, required=True)
    try:
        with service.received(file.file) as path:
            upload = service.upload_file(
                path,
                file_name=file.filename or "upload",
                conversation_id=conversation_id,
                replace=replace,
                uploaded_by=uploaded_by,
            )
    except service.FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except (DocumentError, conversations.InvalidUploadError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except tuple(_CONFLICT_CODES) as exc:
        code = next(c for kind, c in _CONFLICT_CODES.items() if isinstance(exc, kind))
        return _conflict(str(exc), code)
    except DocumentRefusedError as exc:
        if exc.code is not None:
            return _conflict(str(exc), exc.code)
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except conversations.IngestFailedError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except IngestionUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    response.status_code = upload.status_code
    return {"data": upload.file}


def _csv(value: str | None) -> list[str]:
    """Split a comma-separated query value, dropping blanks."""
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def _known(label: str, value: str | None, known: tuple[str, ...]) -> list[str]:
    """The values in *value*; 422 when one of them is not in *known*."""
    wanted = _csv(value)
    unknown = sorted(set(wanted) - set(known))
    if unknown:
        raise HTTPException(
            status_code=422, detail=f"Unknown {label}: {', '.join(unknown)}"
        )
    return wanted


@router.get("/documents", response_model=UploadedFilePageResponse)
def list_documents(
    request: Request,
    query: str | None = Query(
        default=None,
        description="Case-insensitive substring filter on the file name.",
    ),
    kinds: str | None = Query(
        default=None,
        description=(
            "Comma-separated kinds, of "
            f"{', '.join(f'``{kind}``' for kind in files_dal.FILE_KINDS)}: only "
            "files of any of them."
        ),
    ),
    file_types: str | None = Query(
        default=None,
        description=(
            "Comma-separated file types, in upper case (``PDF``), or "
            f"``{files_dal.NO_FILE_TYPE}`` for a transcript whose name has no "
            "extension: only files of any of them."
        ),
    ),
    states: str | None = Query(
        default=None,
        description=(
            "Comma-separated states, of "
            f"{', '.join(f'``{state}``' for state in files_dal.FILE_STATES)}: "
            "only files in any of them."
        ),
    ),
    sort_by: files_dal.FileSort = Query(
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
    """List uploaded files of both kinds, newest first by default, with their status.

    *query*, *kinds*, *file_types* and *states* filter the files, *sort_by*
    orders them, and *skip*/*limit* select one page of that order; ``total``
    counts every match. Omitting *limit* returns every matching file.

    ``file_types`` and ``states`` in the response are the values present among
    every uploaded file, whatever the filters, and ``processing`` counts the
    files still being processed or deleted. ``unavailable_types`` are the types
    an upload is refused for because this deployment is not set up to read
    them. App chats' memory is not listed: it is kept in step with the chats,
    not uploaded.
    """
    enforce_edit(request, _READ)
    filters = {
        "search": query,
        "kinds": _known("kinds", kinds, files_dal.FILE_KINDS),
        "file_types": [
            t if t == files_dal.NO_FILE_TYPE else t.upper() for t in _csv(file_types)
        ],
        "states": _known("states", states, files_dal.FILE_STATES),
    }
    rows = files_dal.page_files(
        **filters, sort_by=sort_by, descending=descending, skip=skip, limit=limit
    )
    # The count is a second read, so it is worth skipping for the request that
    # asked for everything: a whole unpaged list already is its own total.
    total = files_dal.count_files(**filters) if skip or limit is not None else len(rows)
    return {
        "data": [_public(row["kind"], row) for row in rows],
        "count": len(rows),
        "total": total,
        **files_dal.files_summary(),
        "unavailable_types": service.unavailable_types(),
    }


# Before the routes on an id, which would take ``search`` for one.
@router.get("/documents/search", response_model=DocumentSearchResponse)
def search_documents(
    request: Request,
    query: str = Query(min_length=1, description="What to look for."),
    k: int = Query(
        default=10, ge=1, le=_MAX_HITS, description="How many passages to return."
    ),
) -> dict[str, Any]:
    """Find the passages of the uploaded documents closest to *query*.

    For checking what an upload made searchable. Transcripts are not searched.
    """
    enforce_edit(request, _READ)
    # Imported here: it brings in the embedding and vector stack.
    from auto_ontology.documents.search import search_documents as search

    return {"data": [asdict(hit) for hit in search(query, k)]}


@router.get("/documents/passage", response_model=DocumentPassageResponse)
def get_cited_passage(
    request: Request,
    document_key: str = Query(min_length=1, max_length=200),
    ordinal: int = Query(ge=0, le=2**31 - 1),
    content_hash: str = Query(min_length=1, max_length=200),
) -> dict[str, Any]:
    """Open the passage of a document that a chat answer cites.

    The three parameters are those of one of the answer's `document_citations`.
    For anyone who uses chat, while **Documents in Chat** is on. Text that has
    changed since is never returned in place of the text cited.
    """
    resolve_internal_user(request, required=True)
    if not is_flag_enabled(DOCUMENT_CHAT_ENABLED_KEY):
        return {"data": {"status": "unavailable"}}
    # Importing the reader is what registers it.
    from auto_ontology.documents.evidence import DOCUMENT as DOCUMENT_REFERENCE
    from auto_ontology.retrieval.evidence import Reference, resolve

    excerpt = resolve(
        Reference(DOCUMENT_REFERENCE, document_key, str(ordinal), content_hash),
        scope=None,
        owner=None,
    )
    if excerpt is None:
        return {"data": {"status": "unavailable"}}
    if excerpt.truncated:
        return {"data": {"status": "changed", "label": excerpt.label}}
    return {"data": {"status": "current", "label": excerpt.label, "text": excerpt.text}}


@router.get(
    "/documents/{file_id}",
    response_model=UploadedFileResponse,
    responses=_NOT_FOUND_RESPONSE,
)
def get_document(request: Request, file_id: str) -> dict[str, Any]:
    """Read one uploaded file, of either kind, and its status.

    Another user's app chat memory is not found.
    """
    enforce_edit(request, _READ)
    kind, row = _found(file_id, request)
    if row["status"] == DocumentStatus.DELETING.value:
        # A delete whose process died recorded no error, and nothing will end it.
        row = {**row, "error": files_dal.shown_error(kind, file_id)}
    return {"data": _public(kind, row)}


@router.get(
    "/documents/{file_id}/chunks",
    response_model=DocumentChunkPageResponse,
    responses={
        **_NOT_FOUND_RESPONSE,
        422: {"description": "The file is a transcript, which has no chunks"},
    },
)
def list_document_chunks(
    request: Request,
    file_id: str,
    skip: int = SKIP_QUERY,
    limit: int | None = LIMIT_QUERY,
) -> dict[str, Any]:
    """List the passages a document was split into, in reading order.

    Shows what was read from the file. Empty until the document is parsed.
    """
    enforce_edit(request, _READ)
    kind, _ = _found(file_id, request)
    if kind != DOCUMENT:
        raise HTTPException(
            status_code=422, detail="Only a document has chunks; this is a transcript."
        )
    # Read whole and cut here: a document has a couple of thousand at most.
    chunks = documents_dal.get_chunks(file_id)
    page = chunks[skip:] if limit is None else chunks[skip : skip + limit]
    return {
        "data": [
            {key: chunk[key] for key in ("id", "ordinal", "kind", "content", "locator")}
            for chunk in page
        ],
        "count": len(page),
        "total": len(chunks),
    }


@router.post(
    "/documents/{file_id}/rebuild",
    status_code=202,
    response_model=UploadedFileResponse,
    responses={
        **_NOT_FOUND_RESPONSE,
        409: {
            "description": (
                "The conversation is still being processed, or has no ingested "
                "turns to build from"
            )
        },
        422: {"description": "The file is a document, which has no graph"},
    },
)
def rebuild_conversation_graph(request: Request, file_id: str) -> dict[str, Any]:
    """Build an uploaded transcript's graph again, in the background.

    For a build that failed, or a graph to refresh. Returns the upload back in
    status ``ingested``, waiting for its build; one already waiting is
    returned as it is. A graph already built keeps answering until the new
    one replaces it. An upload whose ingest failed has no turns to build from
    and must be uploaded again. Another user's app chat memory is not found.
    """
    enforce_edit(request, _MANAGE)
    kind, _ = _found(file_id, request)
    if kind == DOCUMENT:
        raise HTTPException(
            status_code=422,
            detail="A document has no graph to rebuild. Upload the file again instead.",
        )
    try:
        upload = conversations.rebuild_conversation_graph(file_id)
    except (
        conversations.UploadInProgressError,
        conversations.NotBuildableError,
    ) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if upload is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return {"data": service.public_conversation(upload)}


@router.delete(
    "/documents/{file_id}",
    response_model=DeletedFileResponse,
    responses={
        **_NOT_FOUND_RESPONSE,
        409: {
            "description": (
                "A transcript that is still being ingested, built or deleted, or "
                "a document that is being deleted already"
            )
        },
        502: {"description": "Its vectors could not be cleared; the file is kept"},
    },
)
def delete_document(request: Request, file_id: str) -> dict[str, Any]:
    """Delete an uploaded file, of either kind, with all that was made from it.

    A document can be deleted while it is processed. Deleting its current
    version also deletes an update waiting to replace it; deleting the update
    leaves the current version.

    A failed delete keeps the upload, so deleting it again retries. Another
    user's app chat memory is not found: it goes when its chat is deleted.
    """
    enforce_edit(request, _MANAGE)
    kind, _ = _found(file_id, request)
    delete = (
        service.delete_document
        if kind == DOCUMENT
        else conversations.delete_conversation_upload
    )
    try:
        deleted = delete(file_id)
    except (conversations.UploadInProgressError, DocumentInProgressError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except conversations.VectorCleanupError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if deleted is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return {"data": {"id": file_id, "kind": kind}}
