# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recurring scheduler for data ingestion.

Runs :func:`run_ingest` for every configured connection once at startup, then
again every ``INGEST_INTERVAL_HOURS`` whole hours (default 24) measured from the
end of the previous run. Connections are
reloaded on every pass so newly added ones are picked up without a restart.

A pass also replays the tagging rules, but only when semantic compilation is
switched off — with it on, the semantic pass is the better moment and does it
instead. See ``auto_ontology.ingestion_service.rules``.

*on_finished* is called after every pass, failed or not -- the service uses it
to bring the memory of app chats up to date with each ingest.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable
from datetime import timedelta

from auto_ontology.connectors.registry import (
    close_ephemeral_connectors,
    get_connectors_with_meta,
    invalidate_connectors_cache,
    validated_kind,
)
from auto_ontology.infra.feature_flags import is_flag_enabled
from auto_ontology.ingestion_service.ingest import IngestOutcome, run_ingest
from auto_ontology.ingestion_service.rules import replay_rules_in_thread
from auto_ontology.ingestion_service.scheduler import IntervalScheduler

logger = logging.getLogger(__name__)

# Cadence measured from the end of the previous run rather than a fixed
# wall-clock time. The default is 24h; INGEST_INTERVAL_HOURS can override
# it so a deployment that needs more or less frequent refreshes does not
# have to change code.
DEFAULT_INGEST_INTERVAL_HOURS = 24
# One year; keeps the next-run datetime well inside its representable range.
MAX_INGEST_INTERVAL_HOURS = 24 * 366


def _ingest_interval() -> timedelta:
    """Read INGEST_INTERVAL_HOURS from the environment, defaulting to 24h.

    Only whole hours are supported (``1`` to ``MAX_INGEST_INTERVAL_HOURS``). A
    missing or empty value keeps the default. Anything else -- fractions,
    exponent notation, zero, negatives, text, or an out-of-range value -- is
    logged and falls back to the default rather than crashing the scheduler,
    because the service should start even with a typo in .env.
    """
    raw = os.environ.get("INGEST_INTERVAL_HOURS", "").strip()
    if not raw:
        return timedelta(hours=DEFAULT_INGEST_INTERVAL_HOURS)
    if raw.isdecimal() and 1 <= (hours := int(raw)) <= MAX_INGEST_INTERVAL_HOURS:
        return timedelta(hours=hours)
    logger.warning(
        "INGEST_INTERVAL_HOURS=%r is not a whole number of hours between 1 and "
        "%d; using default %dh",
        raw,
        MAX_INGEST_INTERVAL_HOURS,
        DEFAULT_INGEST_INTERVAL_HOURS,
    )
    return timedelta(hours=DEFAULT_INGEST_INTERVAL_HOURS)


# Kept for backwards compatibility with any caller that imports the
# constant directly.
INGEST_INTERVAL = timedelta(hours=DEFAULT_INGEST_INTERVAL_HOURS)


class DataScheduler(IntervalScheduler):
    """Drives data ingestion on startup, on a recurring timer, and on demand.

    The interval is read from INGEST_INTERVAL_HOURS at construction time,
    defaulting to 24h when unset or invalid (whole hours only).
    """

    name = "ingest"

    def __init__(
        self,
        interval: timedelta | None = None,
        *,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(interval if interval is not None else _ingest_interval())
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

    async def _ingest(self) -> None:
        # Reload connectors each pass so newly added connections are picked up
        # without a restart. get_connectors caches, so invalidate first; the
        # returned connectors carry each connection's schema allowlist and are
        # owned by the cache (run_ingest must not close them). A
        # partial load is uncached, so lease the set for the pass: a
        # concurrent load must not close a pooled connector mid-ingest.
        invalidate_connectors_cache()
        connectors, meta = get_connectors_with_meta(lease=True)
        try:
            await self._ingest_connectors(connectors, meta)
        finally:
            close_ephemeral_connectors(connectors)

    async def _ingest_connectors(
        self, connectors: list, meta: list[tuple[str, str]] | None = None
    ) -> None:
        if not connectors:
            logger.info(
                "ingest: no connections configured. "
                "Add a connection in Settings → Connections or set "
                "CONNECTION_STRINGS in your .env."
            )
            return

        logger.info("ingest: starting (%s connection(s))", len(connectors))
        started = time.monotonic()
        succeeded = failed = skipped = 0
        for index, connector in enumerate(connectors):
            database_name = getattr(connector, "database_name", "?")
            # Kind from the metadata bound to this set, so an env
            # connector revalidates admissibility inside run_ingest.
            # Name-checked and fail closed, like the chat path:
            # misaligned, missing or unrecognised metadata skips the
            # connector rather than running it with an unknown kind,
            # which is how an env connector would skip revalidation.
            kind = validated_kind(meta, index, str(database_name))
            if kind is None:
                failed += 1
                logger.error(
                    "ingest: skipping connection %s: connector metadata "
                    "mismatch; refusing to guess its kind",
                    database_name,
                )
                continue
            try:
                outcome = await asyncio.to_thread(run_ingest, connector, kind=kind)
                # A stand-down is not an ingest: env dormancy is
                # expected (skipped), unknown kind is a failure, and
                # a post-catalog stop wrote only half the graph.
                if outcome is IngestOutcome.COMPLETED:
                    succeeded += 1
                elif outcome is IngestOutcome.SKIPPED_ENV_INADMISSIBLE:
                    skipped += 1
                elif outcome in (
                    IngestOutcome.SKIPPED_UNKNOWN_KIND,
                    IngestOutcome.STOPPED_AFTER_CATALOG,
                ):
                    # Unknown kind is a provenance failure; a
                    # post-catalog stop wrote only half the graph.
                    # Neither may ride under a success banner.
                    failed += 1
                else:
                    failed += 1
                    logger.error(
                        "ingest: unrecognised outcome %r for connection %s",
                        outcome,
                        database_name,
                    )
            except Exception:
                failed += 1
                logger.exception("ingest: failed for connection %s", database_name)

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
                "%d skipped, %d failed in %.1fs",
                succeeded,
                len(connectors),
                skipped,
                failed,
                elapsed,
            )
        else:
            logger.info(
                "ingest: finished successfully — %d connection(s) ingested, "
                "%d skipped in %.1fs",
                succeeded,
                skipped,
                elapsed,
            )
