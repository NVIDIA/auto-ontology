# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP API routes for the ingestion service."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import JSONResponse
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
from auto_ontology.server.responses import (
    HealthResponse,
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


@router.post(
    "/ingest/delete-disconnected", status_code=202, response_model=StatusResponse
)
async def ingest_delete_disconnected(database_name: str) -> dict[str, str]:
    """Queue cleanup after a connection is removed.

    Skip cleanup if the database has a saved connection again when the
    worker acquires its scope lock. An explicit reset uses /ingest/delete.
    """
    trigger_delete_ingest(database_name, only_if_disconnected=True)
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
