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
import time
from typing import Any, NamedTuple

import httpx

from auto_ontology.infra.gateway_auth import gateway_headers

logger = logging.getLogger(__name__)

DEFAULT_INGESTION_SERVICE_URL = "http://localhost:3002"

# The service endpoints return 202 immediately, so a short timeout is enough.
_REQUEST_TIMEOUT = 10.0


def _base_url() -> str:
    """Base URL of the ingestion service, configurable for local vs Docker."""
    url = os.environ.get("INGESTION_SERVICE_URL", DEFAULT_INGESTION_SERVICE_URL)
    return url.rstrip("/")


def trigger_ingest(connection: dict[str, Any]) -> None:
    """Ask the ingestion service to ingest a connection (best-effort)."""
    url = f"{_base_url()}/ingest"
    try:
        httpx.post(
            url, json=connection, headers=gateway_headers(), timeout=_REQUEST_TIMEOUT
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
            url, headers=gateway_headers(), timeout=_REQUEST_TIMEOUT
        ).raise_for_status()
    except Exception as exc:
        logger.warning(
            "Could not trigger a conversation graph build via %s (%s); "
            "the ingestion service's timer will pick it up",
            url,
            exc,
        )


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


class _PendingDisconnectCleanup(NamedTuple):
    token: object
    attempt: int
    next_retry_at: float


# Backoff schedule for retrying failed guarded disconnect cleanups. Each retry
# still targets /ingest/delete-disconnected (only_if_disconnected=True), so a
# database reconnected in the meantime is skipped safely.
_DISCONNECT_RETRY_DELAYS_S: tuple[float, ...] = (15.0, 30.0, 60.0, 120.0, 240.0)
_disconnect_retry_lock = threading.Lock()
_pending_disconnect_cleanups: dict[str, _PendingDisconnectCleanup] = {}
# Maps database_name -> (entry.token, per-attempt reservation token).
_in_flight_disconnect_cleanups: dict[str, tuple[object, object]] = {}
_disconnect_retry_timer: threading.Timer | None = None
_disconnect_retry_deadline: float | None = None
_disconnect_retry_timer_token: object | None = None


def _is_entry_in_flight_locked(
    database_name: str, entry: _PendingDisconnectCleanup
) -> bool:
    inflight = _in_flight_disconnect_cleanups.get(database_name)
    return inflight is not None and inflight[0] is entry.token


def _release_in_flight_locked(database_name: str, reservation: object) -> None:
    inflight = _in_flight_disconnect_cleanups.get(database_name)
    if inflight is not None and inflight[1] is reservation:
        _in_flight_disconnect_cleanups.pop(database_name, None)


def _post_delete_disconnected(database_name: str) -> bool:
    """Send one guarded disconnect-cleanup request; never fall back to /ingest/delete."""
    # An old worker must reject this request, not ignore a new query parameter
    # and perform an unconditional reset during a rolling upgrade.
    url = f"{_base_url()}/ingest/delete-disconnected"
    try:
        httpx.post(
            url,
            params={"database_name": database_name},
            headers=gateway_headers(),
            timeout=_REQUEST_TIMEOUT,
        ).raise_for_status()
        return True
    except Exception:
        logger.exception("Failed to trigger reset via %s", url)
        return False


def _arm_disconnect_retry_timer_locked() -> None:
    """Schedule the shared daemon timer for the soonest pending retry deadline."""
    global _disconnect_retry_deadline
    global _disconnect_retry_timer
    global _disconnect_retry_timer_token
    waiting = [
        entry
        for database_name, entry in _pending_disconnect_cleanups.items()
        if not _is_entry_in_flight_locked(database_name, entry)
    ]
    if not waiting or not _DISCONNECT_RETRY_DELAYS_S:
        if _disconnect_retry_timer is not None:
            _disconnect_retry_timer.cancel()
            _disconnect_retry_timer = None
            _disconnect_retry_deadline = None
            _disconnect_retry_timer_token = None
        return
    soonest = min(entry.next_retry_at for entry in waiting)
    if (
        _disconnect_retry_timer is not None
        and _disconnect_retry_deadline is not None
        and _disconnect_retry_deadline <= soonest
    ):
        return
    if _disconnect_retry_timer is not None:
        _disconnect_retry_timer.cancel()
    delay = max(0.0, soonest - time.monotonic())
    timer_token = object()
    timer = threading.Timer(
        delay, _retry_pending_disconnect_cleanups, args=(timer_token,)
    )
    timer.name = "disconnect-cleanup-retry"
    timer.daemon = True
    _disconnect_retry_timer = timer
    _disconnect_retry_deadline = soonest
    _disconnect_retry_timer_token = timer_token
    timer.start()


def _schedule_disconnect_cleanup_retry(database_name: str) -> None:
    """Queue *database_name* for bounded background cleanup retries."""
    if not _DISCONNECT_RETRY_DELAYS_S:
        return
    with _disconnect_retry_lock:
        _pending_disconnect_cleanups[database_name] = _PendingDisconnectCleanup(
            token=object(),
            attempt=0,
            next_retry_at=time.monotonic() + _DISCONNECT_RETRY_DELAYS_S[0],
        )
        _arm_disconnect_retry_timer_locked()


def _retry_pending_disconnect_cleanups(timer_token: object | None = None) -> None:
    """Attempt due disconnect cleanups once and reschedule failures with backoff."""
    global _disconnect_retry_deadline
    global _disconnect_retry_timer
    global _disconnect_retry_timer_token
    now = time.monotonic()
    batch: list[tuple[str, _PendingDisconnectCleanup, object]] = []
    with _disconnect_retry_lock:
        if timer_token is None or timer_token is _disconnect_retry_timer_token:
            _disconnect_retry_timer = None
            _disconnect_retry_deadline = None
            _disconnect_retry_timer_token = None
        for database_name, entry in _pending_disconnect_cleanups.items():
            if entry.next_retry_at > now or _is_entry_in_flight_locked(
                database_name, entry
            ):
                continue
            reservation = object()
            _in_flight_disconnect_cleanups[database_name] = (entry.token, reservation)
            batch.append((database_name, entry, reservation))

    try:
        for database_name, entry, reservation in batch:
            try:
                accepted = _post_delete_disconnected(database_name)
            except BaseException:
                with _disconnect_retry_lock:
                    _release_in_flight_locked(database_name, reservation)
                raise
            if accepted:
                with _disconnect_retry_lock:
                    _release_in_flight_locked(database_name, reservation)
                    current = _pending_disconnect_cleanups.get(database_name)
                    if current is not None and current.token is entry.token:
                        _pending_disconnect_cleanups.pop(database_name, None)
                continue
            next_attempt = entry.attempt + 1
            with _disconnect_retry_lock:
                _release_in_flight_locked(database_name, reservation)
                if _pending_disconnect_cleanups.get(database_name) != entry:
                    continue
                if next_attempt < len(_DISCONNECT_RETRY_DELAYS_S):
                    _pending_disconnect_cleanups[database_name] = (
                        _PendingDisconnectCleanup(
                            token=entry.token,
                            attempt=next_attempt,
                            next_retry_at=(
                                time.monotonic()
                                + _DISCONNECT_RETRY_DELAYS_S[next_attempt]
                            ),
                        )
                    )
                else:
                    _pending_disconnect_cleanups.pop(database_name, None)
                    logger.warning(
                        "Giving up automatic disconnect cleanup retries for %s after %d attempts",
                        database_name,
                        next_attempt,
                    )
    finally:
        with _disconnect_retry_lock:
            for database_name, _entry, reservation in batch:
                _release_in_flight_locked(database_name, reservation)
            _arm_disconnect_retry_timer_locked()


def cancel_disconnect_cleanup_retries() -> None:
    """Cancel any armed retry timer and clear pending disconnect cleanups."""
    global _disconnect_retry_deadline
    global _disconnect_retry_timer
    global _disconnect_retry_timer_token
    with _disconnect_retry_lock:
        if _disconnect_retry_timer is not None:
            _disconnect_retry_timer.cancel()
            _disconnect_retry_timer = None
        _disconnect_retry_deadline = None
        _disconnect_retry_timer_token = None
        _in_flight_disconnect_cleanups.clear()
        _pending_disconnect_cleanups.clear()


def trigger_reset(database_name: str) -> bool:
    """Queue cleanup after disconnect, without resetting a replacement.

    Returns ``True`` when the ingestion service accepted the guarded cleanup
    immediately, or ``False`` after scheduling background retries.
    """
    with _disconnect_retry_lock:
        prior = _pending_disconnect_cleanups.get(database_name)
    if _post_delete_disconnected(database_name):
        with _disconnect_retry_lock:
            current = _pending_disconnect_cleanups.get(database_name)
            if (
                prior is not None
                and current is not None
                and current.token is prior.token
            ):
                _pending_disconnect_cleanups.pop(database_name, None)
                _arm_disconnect_retry_timer_locked()
        return True
    _schedule_disconnect_cleanup_retry(database_name)
    return False
