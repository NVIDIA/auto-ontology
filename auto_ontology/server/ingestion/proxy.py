# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP client for the ingestion service API.

Lightweight on purpose: little more than ``httpx``, so the server can trigger
ingest over HTTP without importing ``auto_ontology.ingestion_service.ingest``
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from auto_ontology.documents.model import FileType
from auto_ontology.infra.gateway_auth import gateway_headers

logger = logging.getLogger(__name__)

DEFAULT_INGESTION_SERVICE_URL = "http://localhost:3002"

# The service endpoints return 202 immediately, so a short timeout is enough.
_REQUEST_TIMEOUT = 10.0

# Handing over a file is not immediate: its bytes are sent, and its row may wait
# for another upload of the same document or for a reset, which the service bounds
# below this (``document_files.RESET_WAIT``). Per read or write, not in total.
_UPLOAD_TIMEOUT = httpx.Timeout(60.0, connect=10.0)

#: The header a file is described in. The body is then the file alone, so the
#: service can hash it and write it to disk as it arrives; a multipart form
#: would be written to disk whole before the route ran.
DOCUMENT_HEADER = "x-auto-ontology-document"

#: The longest file name taken. Bounds the header; file systems stop here too.
MAX_FILE_NAME_CHARS = 255


class DocumentUpload(BaseModel):
    """What the ingestion service is told about a file sent to it."""

    database_name: str = Field(min_length=1)
    name: str = Field(min_length=1, max_length=MAX_FILE_NAME_CHARS)
    file_name: str = Field(min_length=1, max_length=MAX_FILE_NAME_CHARS)
    file_type: FileType
    uploaded_by: str | None = None
    replace: bool = False


@dataclass(frozen=True)
class QueuedDocument:
    """The document's row; *created* is false when the file was already current."""

    document: dict[str, Any]
    created: bool


class IngestionUnavailableError(Exception):
    """The ingestion service could not be reached, or did not say it took the file."""


class DocumentRefusedError(Exception):
    """The ingestion service answered that it will not take the file."""

    def __init__(self, status_code: int, detail: str, code: str | None) -> None:
        self.status_code = status_code
        self.code = code
        super().__init__(detail)


def _base_url() -> str:
    """Base URL of the ingestion service, configurable for local vs Docker."""
    url = os.environ.get("INGESTION_SERVICE_URL", DEFAULT_INGESTION_SERVICE_URL)
    return url.rstrip("/")


def trigger_ingest(connection: dict[str, Any]) -> None:
    """Ask the ingestion service to ingest a connection (best-effort)."""
    url = f"{_base_url()}/ingest"
    try:
        httpx.post(
            url,
            json={"database": str(connection.get("database") or "")},
            headers=gateway_headers(),
            timeout=_REQUEST_TIMEOUT,
        ).raise_for_status()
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
            url, headers=gateway_headers(), timeout=_REQUEST_TIMEOUT
        ).raise_for_status()
    except Exception:
        logger.exception("Failed to trigger semantic compile via %s", url)


def trigger_conversation_graph_build() -> None:
    """Ask the ingestion service to build the graphs waiting for it (best-effort).

    The waiting builds are rows in the store, so a missed trigger only delays
    them: the service also looks for them on a timer.
    """
    _nudge("/conversations/graph/build")


def trigger_document_file_cleanup() -> None:
    """Ask the ingestion service to drop files no document needs (best-effort).

    For a document deleted while it was still being processed. The service also
    looks for them on a timer.
    """
    _nudge("/documents/files/cleanup")


def _nudge(path: str) -> None:
    """Post to *path* from a thread of its own, for work the service's timer also does.

    A slow service then does not hold up the response that led to it.
    """
    try:
        threading.Thread(
            target=_post_nudge, args=(path,), name="ingestion-nudge", daemon=True
        ).start()
    except RuntimeError as exc:
        logger.warning(
            "Could not start a thread to call %s (%s); "
            "the ingestion service's timer will pick it up",
            path,
            exc,
        )


def _post_nudge(path: str) -> None:
    url = f"{_base_url()}{path}"
    try:
        httpx.post(
            url, headers=gateway_headers(), timeout=_REQUEST_TIMEOUT
        ).raise_for_status()
    except Exception as exc:
        logger.warning(
            "Could not call %s (%s); the ingestion service's timer will pick it up",
            url,
            exc,
        )


def send_document(path: Path, upload: DocumentUpload) -> QueuedDocument:
    """Stream the file at *path* to the ingestion service, which queues it.

    Not best-effort like the triggers: the file is held nowhere else, so an
    upload that did not arrive has to be told to the uploader.
    """
    url = f"{_base_url()}/documents"
    headers = {
        **gateway_headers(),
        "content-type": "application/octet-stream",
        # ASCII, whatever the file is called: json escapes the rest.
        DOCUMENT_HEADER: json.dumps(upload.model_dump(mode="json")),
    }
    try:
        with path.open("rb") as body:
            response = httpx.post(
                url, content=body, headers=headers, timeout=_UPLOAD_TIMEOUT
            )
        answer = response.json()
        if response.status_code in (409, 413):
            raise DocumentRefusedError(
                response.status_code, answer["detail"], answer.get("code")
            )
        response.raise_for_status()
        return QueuedDocument(answer["data"], answer["created"])
    except (httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError) as exc:
        # The file was sent and the answer never came, so it may be queued.
        logger.exception("No answer about a document sent to %s", url)
        raise IngestionUnavailableError(
            "The ingestion service did not confirm the file. It may still be "
            "queued: look for it in the list before uploading it again."
        ) from exc
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logger.exception("Failed to send a document to %s", url)
        raise IngestionUnavailableError(
            "The ingestion service could not take the file. Try again in a moment."
        ) from exc


def trigger_slack_sync(channel: str | None = None, since: str | None = None) -> bool:
    """Ask the ingestion service to read Slack channels now.

    *channel* is a ``slack_channel_sync`` id; omitted, every enabled channel.
    *since* is ``YYYY-MM-DD``. Returns whether the service accepted it: ``False``
    when it cannot be reached or says the feature is off, which the caller
    reports, since a person is waiting for this one.
    """
    url = f"{_base_url()}/slack/sync"
    params = {
        key: value
        for key, value in (("channel", channel), ("since", since))
        if value is not None
    }
    try:
        httpx.post(
            url, params=params, headers=gateway_headers(), timeout=_REQUEST_TIMEOUT
        ).raise_for_status()
    except Exception as exc:
        logger.warning("Could not trigger a Slack sync via %s (%s)", url, exc)
        return False
    return True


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
        response = httpx.get(url, headers=gateway_headers(), timeout=_REQUEST_TIMEOUT)
        response.raise_for_status()
        return bool(response.json().get("running", False))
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
            headers=gateway_headers(),
            timeout=_REQUEST_TIMEOUT,
        ).raise_for_status()
    except Exception:
        logger.exception("Failed to trigger semantic reset via %s", url)


def trigger_reset(database_name: str) -> None:
    """Ask the ingestion service to reset a database's data (best-effort)."""
    url = f"{_base_url()}/ingest/delete"
    try:
        httpx.post(
            url,
            params={"database_name": database_name},
            headers=gateway_headers(),
            timeout=_REQUEST_TIMEOUT,
        ).raise_for_status()
    except Exception:
        logger.exception("Failed to trigger reset via %s", url)
