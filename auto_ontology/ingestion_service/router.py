# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP API routes for the ingestion service."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from fastapi import APIRouter, Body, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from auto_ontology.dal.documents import DocumentExistsError, DocumentInProgressError
from auto_ontology.ingestion_service.document_files import (
    FileTooLargeError,
    ScopeBusyError,
    receive_document,
    remove_stray_files,
)
from auto_ontology.ingestion_service.history import (
    get_last_failure_if_most_recent,
    get_last_successful_run,
)
from auto_ontology.ingestion_service.ingest import (
    trigger_delete_ingest,
    trigger_ingest,
    trigger_reset_semantic,
)
from auto_ontology.server.health.checks import check_schema, check_store
from auto_ontology.server.ingestion.proxy import DOCUMENT_HEADER, DocumentUpload
from auto_ontology.server.models import UploadConflict
from auto_ontology.server.responses import (
    HealthResponse,
    QueuedDocumentResponse,
    SemanticRunningResponse,
    StatusResponse,
)

router = APIRouter()


@router.get(
    "/health",
    include_in_schema=False,
    responses={
        200: {"model": HealthResponse, "description": "All dependencies reachable"},
        503: {"model": HealthResponse, "description": "Postgres or schema unusable"},
    },
)
async def health() -> JSONResponse:
    """Readiness probe: can this service actually ingest right now?

    Same path and same meaning as the API server's ``/api/health``, on purpose.
    The two used to disagree — bare ``/health`` was liveness here and readiness
    there — so the same-looking path meant opposite things and a probe config
    copied between the two charts would have been silently wrong.

    Reports the same two checks the API server does, from the same helpers,
    because both services depend on the same database and the same migrated
    schema and should not be able to disagree about them.
    """
    postgres = check_store()
    migrations = check_schema()
    ready = postgres["status"] == "ok" and migrations["status"] == "ok"
    body: dict[str, Any] = {
        "status": "ok" if ready else "degraded",
        "postgres": postgres,
        "migrations": migrations,
    }
    return JSONResponse(status_code=200 if ready else 503, content=body)


@router.get("/health/live", include_in_schema=False, response_model=StatusResponse)
async def liveness() -> dict[str, str]:
    """Liveness only: no dependency is checked, and this must never fail.

    Restarting the process cannot fix an unreachable database, so making this
    depend on one converts a database blip into a rolling restart. Mirrors the
    API server's ``/api/health/live`` exactly.
    """
    return {"status": "ok"}


@router.post("/ingest", status_code=202, response_model=StatusResponse)
async def ingest_connection(connection: dict[str, Any] = Body(...)) -> dict[str, str]:
    """Trigger a non-blocking ingest for a single connection."""
    trigger_ingest(connection)
    return {"status": "accepted"}


@router.post("/ingest/delete", status_code=202, response_model=StatusResponse)
async def ingest_delete(database_name: str) -> dict[str, str]:
    """Trigger a non-blocking reset of a database's ingested data.

    ``database_name`` is required: this endpoint always targets one database.
    """
    trigger_delete_ingest(database_name)
    return {"status": "accepted"}


@router.post("/semantic/reset", status_code=202, response_model=StatusResponse)
async def semantic_reset(
    request: Request, database_name: str | None = None
) -> dict[str, str]:
    """Trigger a non-blocking reset of a database's semantic layer.

    Deletes the semantic nodes and embeddings, then asks for a compilation pass
    so the layer is rebuilt without waiting for the scheduler's next run.
    Omitting ``database_name`` resets every database.

    The three steps are strictly ordered — stop the running pass, wait for it to
    stop, delete, then rebuild — and run as a background task, so this returns
    immediately while the wait can take minutes. They used to overlap, which
    lost data in both directions: a pass reads its work list once at the start,
    so one beginning before the delete finished saw every table still carrying a
    Term and compiled nothing, while a pass still running during the delete kept
    writing Terms it had already swept past.
    """
    trigger_reset_semantic(request.app.state.semantic_scheduler, database_name)
    return {"status": "accepted"}


@router.post("/semantic/compile", status_code=202, response_model=StatusResponse)
async def semantic_compile(request: Request) -> dict[str, str]:
    """Trigger a non-blocking semantic compilation pass.

    Ensures the scheduler is running first (``start()`` is idempotent), so this
    also takes effect when compilation is enabled while the service is already
    up — no restart needed. Runs on the scheduler's own task; when it finishes,
    the next automatic run is rescheduled for 24h later.
    """
    scheduler = request.app.state.semantic_scheduler
    # start() performs an immediate startup run on its own. Only ask for an
    # extra run when the scheduler was already running; otherwise the startup
    # run and the trigger would compile twice.
    if not scheduler.start():
        scheduler.trigger()
    return {"status": "accepted"}


@router.get("/semantic/status", response_model=SemanticRunningResponse)
async def semantic_status(request: Request) -> dict[str, bool | str | None]:
    """Report whether a compilation pass is executing right now, when the last
    one finished successfully, and when it last failed (if that's more recent
    than the last success).

    Backed by the ``semantic_compilation_history`` table (see ``history.py``),
    which this service owns — the Auto Ontology API server relays this response rather
    than reading that table itself.
    """
    scheduler = request.app.state.semantic_scheduler
    return {
        "running": scheduler.running,
        "last_success_at": get_last_successful_run(),
        "last_failure_at": get_last_failure_if_most_recent(),
    }


@router.post(
    "/conversations/graph/build", status_code=202, response_model=StatusResponse
)
async def conversation_graph_build(request: Request) -> dict[str, str]:
    """Build the graphs of uploaded conversations that are waiting for one.

    The waiting builds are read from the store, so this only says "look now":
    a pass already running picks new ones up before it ends.
    """
    scheduler = request.app.state.conversation_graph_scheduler
    if not scheduler.start():
        scheduler.trigger()
    return {"status": "accepted"}


@router.post(
    "/documents",
    status_code=202,
    response_model=QueuedDocumentResponse,
    responses={
        200: {
            "model": QueuedDocumentResponse,
            "description": "The current version was made from this file already",
        },
        409: {
            "model": UploadConflict,
            "description": "The document exists, or a version is being processed",
        },
        413: {"description": "The file is larger than the upload limit"},
        503: {"description": "The scope is being reset; nothing was queued"},
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/octet-stream": {
                    "schema": {"type": "string", "format": "binary"}
                }
            },
        }
    },
)
async def receive_upload(
    request: Request,
    response: Response,
    description: str = Header(
        alias=DOCUMENT_HEADER,
        description="A ``DocumentUpload`` as ASCII JSON: what the file is.",
    ),
) -> Any:
    """Take a file from the API server, which has checked it, and queue it.

    The body is the file. It is written to disk as it arrives and its document
    created once it is whole, so an upload cut short leaves nothing behind.
    """
    try:
        upload = DocumentUpload.model_validate_json(description)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422, detail=f"{DOCUMENT_HEADER} is not a valid description"
        ) from exc
    try:
        document, created = await receive_document(request.stream(), upload)
    except FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ScopeBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (DocumentExistsError, DocumentInProgressError) as exc:
        exists = isinstance(exc, DocumentExistsError)
        conflict = UploadConflict(
            detail=str(exc), code="exists" if exists else "in_progress"
        )
        return JSONResponse(status_code=409, content=conflict.model_dump())
    if created:
        # Both: the one the file is not for finds nothing and goes back to sleep.
        for scheduler in request.app.state.document_schedulers:
            if not scheduler.start():
                scheduler.trigger()
    else:
        response.status_code = 200
    return {"data": document, "created": created}


@router.post("/documents/files/cleanup", status_code=202, response_model=StatusResponse)
def document_files_cleanup() -> dict[str, str]:
    """Delete the uploaded files that no document needs any more.

    For a document deleted while it was being processed: its file is on this
    service's disk, where the API server cannot reach it.
    """
    remove_stray_files()
    return {"status": "accepted"}


@router.post("/slack/sync", status_code=202, response_model=StatusResponse)
async def slack_sync(
    request: Request, channel: str | None = None, since: date | None = None
) -> dict[str, str]:
    """Read the chosen Slack channels now, instead of at the next pass.

    *channel* is one channel's id in ``slack_channel_sync``; omitted, every
    enabled channel is read. *since* (``YYYY-MM-DD``) reads from that day, to
    backfill history the trailing window does not reach; on a channel synced
    before it only reaches further back, never skips what a pass would read,
    and on a first sync it may also read less than the default. Runs in the
    background and answers at once: a channel's first read can take minutes.
    Refused, ``409``, while ``slack_conversation_enabled`` is off.
    """
    scheduler = request.app.state.slack_sync_scheduler
    start = (
        datetime(since.year, since.month, since.day, tzinfo=timezone.utc)
        if since is not None
        else None
    )
    if not await scheduler.enabled():
        raise HTTPException(status_code=409, detail="Slack sync is turned off")
    scheduler.run_in_background(channel=channel, since=start)
    return {"status": "accepted"}


@router.post("/semantic/stop", status_code=202, response_model=StatusResponse)
async def semantic_stop(request: Request) -> dict[str, str]:
    """Ask the in-flight semantic compilation pass to stop.

    The database being compiled finishes first — that work runs in a thread that
    cannot be interrupted — so the pass ends at the next database boundary. The
    scheduler stays alive and its next automatic run happens on schedule.
    """
    request.app.state.semantic_scheduler.abort()
    return {"status": "accepted"}
