# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recurring scheduler for data ingestion.

Runs :func:`run_ingest` for every configured connection once at startup, then
again every ``INGEST_INTERVAL_HOURS`` hours (default 24) measured from the end
of the previous run. Connections are reloaded on every pass so newly added
ones are picked up without a restart. Each pass creates, uses, and closes its
owned connectors on one worker thread. Cancellation drains that worker,
including cleanup, before propagating; synchronous connector I/O never holds
the event loop.

A pass also replays the tagging rules, but only when semantic compilation is
switched off — with it on, the semantic pass is the better moment and does it
instead. See ``auto_ontology.ingestion_service.rules``.

*on_finished* is called after every pass, failed or not -- the service uses it
to bring the memory of app chats up to date with each ingest.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from datetime import timedelta

from auto_ontology.connectors.registry import (
    get_connectors,
    invalidate_connectors_cache,
)
from auto_ontology.infra.feature_flags import is_flag_enabled
from auto_ontology.ingestion_service.ingest import run_ingest
from auto_ontology.ingestion_service.rules import replay_rules_in_thread
from auto_ontology.ingestion_service.scheduler import IntervalScheduler

logger = logging.getLogger(__name__)

# Cadence measured from the end of the previous run rather than a fixed
# wall-clock time. Overridable via INGEST_INTERVAL_HOURS (see .env.example).
DEFAULT_INGEST_INTERVAL = timedelta(hours=24)
INGEST_INTERVAL_ENV = "INGEST_INTERVAL_HOURS"
# Floor for the configured cadence: a typo like 0.001 must not turn the service
# into a loop that re-ingests every few seconds.
MIN_INGEST_INTERVAL = timedelta(minutes=1)


def resolve_ingest_interval() -> timedelta:
    """The ingest cadence from ``INGEST_INTERVAL_HOURS``, or 24h.

    Unset or blank means the default. Invalid values, including intervals
    shorter than :data:`MIN_INGEST_INTERVAL` or too large for ``timedelta``, are
    logged and ignored rather than stopping the unattended scheduler.
    """
    raw = os.environ.get(INGEST_INTERVAL_ENV, "").strip()
    if not raw:
        return DEFAULT_INGEST_INTERVAL
    try:
        hours = float(raw)
        if not math.isfinite(hours):
            raise ValueError("hours must be finite")
        interval = timedelta(hours=hours)
        if interval < MIN_INGEST_INTERVAL:
            raise ValueError("interval is below the minimum")
    except (ValueError, OverflowError):
        logger.warning(
            "ingest: ignoring %s=%r (expected at least %g hours and a "
            "representable value); using the %gh default",
            INGEST_INTERVAL_ENV,
            raw,
            MIN_INGEST_INTERVAL.total_seconds() / 3600,
            DEFAULT_INGEST_INTERVAL.total_seconds() / 3600,
        )
        return DEFAULT_INGEST_INTERVAL
    return interval


class DataScheduler(IntervalScheduler):
    """Drives data ingestion on startup, on a timer, and on demand.

    The timer defaults to :func:`resolve_ingest_interval`, so the cadence is
    read from the environment when the scheduler is built, not when this
    module is imported.
    """

    name = "ingest"

    def __init__(
        self,
        interval: timedelta | None = None,
        *,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(
            interval if interval is not None else resolve_ingest_interval()
        )
        self._on_finished = on_finished

    async def _run_once(self) -> None:
        try:
            await self._ingest()
        except Exception:
            self._notify_finished()
            raise
        self._notify_finished()

    def _notify_finished(self) -> None:
        # A failing callback must not replace the pass's own outcome.
        if self._on_finished is None:
            return
        try:
            self._on_finished()
        except Exception:
            logger.exception("%s: on_finished callback failed", self.name)

    def _ingest_connections(
        self, cancelled: threading.Event
    ) -> tuple[int, int, float] | None:
        # Each pass owns fresh connectors. Refreshing the shared cache here
        # would close connections still borrowed by semantic/query workers.
        connectors = get_connectors(fresh=True)
        if not connectors:
            logger.info(
                "ingest: no connections configured. "
                "Add a connection in Settings → Connections or set "
                "CONNECTION_STRINGS in your .env."
            )
            return

        logger.info("ingest: starting (%s connection(s))", len(connectors))
        started = time.monotonic()
        succeeded = failed = 0
        try:
            for connector in connectors:
                if cancelled.is_set():
                    break
                database_name = getattr(connector, "database_name", "?")
                try:
                    run_ingest(connector)
                    succeeded += 1
                except Exception:
                    failed += 1
                    logger.exception("ingest: failed for connection %s", database_name)
        finally:
            for connector in connectors:
                try:
                    connector.close()
                except Exception:
                    logger.exception("ingest: failed to close its connector")
        return succeeded, failed, started

    async def _ingest(self) -> None:
        cancelled = threading.Event()
        work = asyncio.create_task(
            asyncio.to_thread(self._ingest_connections, cancelled)
        )
        cancellation: asyncio.CancelledError | None = None
        while not work.done():
            try:
                await asyncio.shield(work)
            except asyncio.CancelledError as exc:
                # to_thread cannot stop its worker. Shield every drain wait,
                # including cleanup, even if the caller cancels again.
                cancellation = exc
                cancelled.set()
            except Exception:
                if cancellation is None:
                    raise
        if cancellation is not None:
            # Retrieve a worker failure without replacing the caller's cancel.
            work.exception()
            raise cancellation
        result = work.result()
        # Connections added since the last pass must reach the other readers of
        # the shared cache (e.g. the semantic scheduler). Forget it without
        # closing: those readers may still be borrowing its connectors.
        invalidate_connectors_cache(close=False)

        if result is None:
            return
        succeeded, failed, started = result

        # Rules are replayed at the end of the *semantic* pass when compilation
        # is on, because a rule labels both layers and the end of that pass is
        # the only point at which both are current. With compilation off there
        # is no such pass and no semantic layer to be stale, and this becomes
        # the only thing left that can put a standing rule's tags on a column
        # ingested tonight -- without it such a deployment labels the catalog
        # once, when each rule is created, and never again.
        if not is_flag_enabled("semantic_compilation_enabled"):
            await replay_rules_in_thread(self.name)

        # A per-connection failure is caught above so the remaining connections
        # still run, which means reaching this point says nothing on its own.
        # Report the tally rather than a bare "finished": the old line was
        # indistinguishable whether all connections ingested or all of them threw.
        elapsed = time.monotonic() - started
        if failed:
            logger.warning(
                "ingest: finished with errors — %d of %d connection(s) succeeded, "
                "%d failed in %.1fs",
                succeeded,
                succeeded + failed,
                failed,
                elapsed,
            )
        else:
            logger.info(
                "ingest: finished successfully — %d connection(s) ingested in %.1fs",
                succeeded,
                elapsed,
            )
