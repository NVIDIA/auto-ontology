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
    get_connectors_and_rejected_count,
    invalidate_connectors_cache,
)
from auto_ontology.infra.feature_flags import is_flag_enabled
from auto_ontology.ingestion_service.ingest import run_ingest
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
        # owned by the cache (run_ingest must not close them).
        invalidate_connectors_cache()
        # Connections rejected at load time (misconfigured, so skipped by
        # get_connectors) were not refreshed by this pass. Count them as
        # failed from the start, or the tally below reports success over
        # a partial set and an all-rejected pass reads as no connections
        # configured. The cache was just invalidated and the pair is
        # read together, so this count is this pass's, not a stale one.
        connectors, rejected = get_connectors_and_rejected_count()
        if not connectors and not rejected:
            logger.info(
                "ingest: no connections configured. "
                "Add a connection in Settings → Connections or set "
                "CONNECTION_STRINGS in your .env."
            )
            return

        total = len(connectors) + rejected
        logger.info("ingest: starting (%s connection(s))", total)
        started = time.monotonic()
        succeeded = 0
        failed = rejected
        for connector in connectors:
            database_name = getattr(connector, "database_name", "?")
            try:
                await asyncio.to_thread(run_ingest, connector)
                succeeded += 1
            except Exception:
                failed += 1
                logger.exception("ingest: failed for connection %s", database_name)

        # Only a pass that resolved a connection to ingest replays the
        # rules. An all-rejected pass ingested nothing; replaying then
        # would relabel the existing catalog (and could remove labels
        # it cannot reapply) on the authority of a failed pass.
        #
        # Rules are replayed at the end of the *semantic* pass when compilation
        # is on, because a rule labels both layers and the end of that pass is
        # the only point at which both are current. With compilation off there
        # is no such pass and no semantic layer to be stale, and this becomes
        # the only thing left that can put a standing rule's tags on a column
        # ingested tonight -- without it such a deployment labels the catalog
        # once, when each rule is created, and never again.
        if connectors and not is_flag_enabled("semantic_compilation_enabled"):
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
                total,
                failed,
                elapsed,
            )
        else:
            logger.info(
                "ingest: finished successfully — %d connection(s) ingested in %.1fs",
                succeeded,
                elapsed,
            )
