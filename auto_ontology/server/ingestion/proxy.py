# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP client for the ingestion service API.

Lightweight on purpose: it only depends on ``httpx`` so the server can trigger
ingest over HTTP without importing ``auto_ontology.ingestion_service.ingest``
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import httpx

from auto_ontology.ingestion_service.auth import (
    INGESTION_AUTH_TOKEN_ENV,
    build_ingestion_auth_headers,
)

logger = logging.getLogger(__name__)

DEFAULT_INGESTION_SERVICE_URL = "http://localhost:3002"

# The service endpoints return 202 immediately, so a short timeout is enough.
_REQUEST_TIMEOUT = 10.0


def _base_url() -> str:
    """Base URL of the ingestion service, configurable for local vs Docker."""
    url = os.environ.get("INGESTION_SERVICE_URL", DEFAULT_INGESTION_SERVICE_URL)
    return url.rstrip("/")


def _log_http_status_error(
    action: str,
    url: str,
    exc: httpx.HTTPStatusError,
    *,
    warn_only: bool = False,
) -> None:
    """Log HTTP failures from the ingestion service with actionable auth context."""
    status_code = exc.response.status_code
    if status_code == 401:
        log = logger.warning if warn_only else logger.error
        log(
            "Ingestion service authentication failed while %s via %s (HTTP 401); "
            "ensure %s matches on both the API server and ingestion service",
            action,
            url,
            INGESTION_AUTH_TOKEN_ENV,
        )
    elif status_code == 503:
        log = logger.warning if warn_only else logger.error
        log(
            "Ingestion service rejected request while %s via %s (HTTP 503); "
            "verify %s is configured and the service is ready",
            action,
            url,
            INGESTION_AUTH_TOKEN_ENV,
        )
    elif warn_only:
        logger.warning("Failed to %s via %s: %s", action, url, exc)
    else:
        logger.exception("Failed to %s via %s", action, url)


def trigger_ingest(connection: dict[str, Any]) -> None:
    """Ask the ingestion service to ingest a connection (best-effort)."""
    url = f"{_base_url()}/ingest"
    try:
        httpx.post(
            url,
            json=connection,
            headers=build_ingestion_auth_headers(),
            timeout=_REQUEST_TIMEOUT,
        ).raise_for_status()
    except httpx.HTTPStatusError as exc:
        _log_http_status_error("triggering ingest", url, exc)
    except Exception:
        logger.exception("Failed to trigger ingest via %s", url)


def trigger_semantic_compile() -> None:
    """Ask the ingestion service to run semantic compilation (best-effort).

    The service starts its semantic scheduler if it isn't running yet, so this
    also takes effect when compilation is enabled while the service is up.
    """
    url = f"{_base_url()}/semantic/compile"
    try:
        httpx.post(
            url,
            headers=build_ingestion_auth_headers(),
            timeout=_REQUEST_TIMEOUT,
        ).raise_for_status()
    except httpx.HTTPStatusError as exc:
        _log_http_status_error("triggering semantic compile", url, exc)
    except Exception:
        logger.exception("Failed to trigger semantic compile via %s", url)


def trigger_conversation_graph_build() -> None:
    """Ask the ingestion service to build the graphs waiting for it (best-effort).

    Sent from a thread of its own, so a slow service does not hold up the
    upload response. The waiting builds are rows in the store, so a missed
    trigger only delays them: the service also looks for them on a timer.
    """
    try:
        threading.Thread(
            target=_post_conversation_graph_build,
            name="graph-build-trigger",
            daemon=True,
        ).start()
    except RuntimeError as exc:
        logger.warning(
            "Could not start the conversation graph build trigger (%s); "
            "the ingestion service's timer will pick it up",
            exc,
        )


def _post_conversation_graph_build() -> None:
    url = f"{_base_url()}/conversations/graph/build"
    try:
        httpx.post(
            url,
            headers=build_ingestion_auth_headers(),
            timeout=_REQUEST_TIMEOUT,
        ).raise_for_status()
    except httpx.HTTPStatusError as exc:
        _log_http_status_error(
            "triggering a conversation graph build", url, exc, warn_only=True
        )
    except Exception as exc:
        logger.warning(
            "Could not trigger a conversation graph build via %s (%s); "
            "the ingestion service's timer will pick it up",
            url,
            exc,
        )


def is_semantic_compilation_running() -> bool:
    """Ask the ingestion service whether a compilation pass is executing right now.

    This is the *only* part of semantic compilation status that genuinely
    requires the live ingestion process — "running" is in-memory state on its
    scheduler. ``last_success_at``/``last_failure_at`` are plain Postgres reads
    (see ``auto_ontology/ingestion_service/history.py``) that the API server does
    directly instead of relaying through here, precisely so a temporarily
    unreachable ingestion service doesn't also wipe out history that has
    nothing to do with it.

    Best-effort: if the ingestion service can't be reached, this reports
    ``False`` rather than raising, so a transient outage makes the settings
    page look idle instead of stuck. Failures are logged as a one-line warning
    rather than ``logger.exception`` — this is called on every settings-page
    load, so a full traceback each time would flood the logs whenever the
    ingestion service is simply not running (e.g. local dev).
    """
    url = f"{_base_url()}/semantic/status"
    try:
        response = httpx.get(
            url,
            headers=build_ingestion_auth_headers(),
            timeout=_REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        return bool(response.json().get("running", False))
    except httpx.HTTPStatusError as exc:
        _log_http_status_error(
            "querying semantic compilation status", url, exc, warn_only=True
        )
        return False
    except Exception as exc:
        logger.warning(
            "Failed to query semantic compilation status via %s: %s", url, exc
        )
        return False


def trigger_semantic_reset(database_name: str | None = None) -> None:
    """Ask the ingestion service to delete the semantic layer (best-effort).

    Omitting ``database_name`` resets every database. The service deletes the
    semantic nodes and embeddings without recompiling; the next scheduled run
    rebuilds them.
    """
    url = f"{_base_url()}/semantic/reset"
    params = {} if database_name is None else {"database_name": database_name}
    try:
        httpx.post(
            url,
            params=params,
            headers=build_ingestion_auth_headers(),
            timeout=_REQUEST_TIMEOUT,
        ).raise_for_status()
    except httpx.HTTPStatusError as exc:
        _log_http_status_error("triggering semantic reset", url, exc)
    except Exception:
        logger.exception("Failed to trigger semantic reset via %s", url)


def trigger_reset(database_name: str) -> None:
    """Ask the ingestion service to reset a database's data (best-effort)."""
    url = f"{_base_url()}/ingest/delete"
    try:
        httpx.post(
            url,
            params={"database_name": database_name},
            headers=build_ingestion_auth_headers(),
            timeout=_REQUEST_TIMEOUT,
        ).raise_for_status()
    except httpx.HTTPStatusError as exc:
        _log_http_status_error("triggering reset", url, exc)
    except Exception:
        logger.exception("Failed to trigger reset via %s", url)
