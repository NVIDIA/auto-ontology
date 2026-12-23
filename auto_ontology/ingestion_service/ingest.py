# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import contextmanager
from enum import StrEnum
from typing import Any, Iterator

from auto_ontology.utils import get_embed_params
from auto_ontology.utils.catalog_embed_sync import sync_catalog_embeddings
from auto_ontology.connectors.base import SQLDatabase

from auto_ontology.catalog import ingest_catalog
from auto_ontology.connectors.registry import (
    CONNECTOR_KINDS,
    close_ephemeral_connectors,
    get_connectors_with_meta,
    invalidate_connectors_cache,
    validated_kind,
)
from auto_ontology.dal.reset import (
    ResetCommitUnknownError,
    ResetMode,
    ResetVectorsPendingError,
    delete_all_data,
    delete_semantic_layer,
)
from auto_ontology.dal.scope_lock import hold_connection_writer, share_scope
from auto_ontology.ingestion_service.connections import env_owns_database
from auto_ontology.infra.feature_flags import (
    PII_DETECTION_ENABLED_KEY,
    is_flag_enabled,
)
from auto_ontology.ingestion_service.rules import replay_rules
from auto_ontology.ingestion_service.pii import run_pii_propagation
from auto_ontology.pii_detection.service import detect_and_tag_pii

logger = logging.getLogger("ingestion_service.ingest")


class IngestOutcome(StrEnum):
    """How a run ended, so callers never count a stand-down as an ingest."""

    COMPLETED = "completed"
    SKIPPED_ENV_INADMISSIBLE = "skipped_env_inadmissible"
    SKIPPED_UNKNOWN_KIND = "skipped_unknown_kind"
    STOPPED_AFTER_CATALOG = "stopped_after_catalog"


@contextmanager
def _shared_connection(connector: SQLDatabase) -> Iterator[None]:
    """Hold one connection open for the whole extraction, where supported.

    Introspection issues a statement per table, and on Databricks opening a connection
    is both the slowest step (~0.9s) and the flakiest — measured hanging for minutes,
    and sometimes never completing. Paying that once per run instead of once per
    statement removes the dominant cost and the dominant failure mode.

    Connectors without the hook are used unchanged.
    """
    reuse = getattr(connector, "reuse_connection", None)
    if reuse is None:
        yield
        return
    with reuse():
        yield


def _row_count(frame: Any) -> int:
    """Row count for a possibly-``None`` DataFrame.

    Kept defensive on purpose: this only feeds a log line, and a completion log
    that raises would turn a successful ingest into a failed one.
    """
    try:
        return 0 if frame is None else len(frame)
    except TypeError:
        return 0


def _run_pii_detection(columns_df: Any, database_name: str) -> None:
    """Enrich persisted columns without making catalog ingestion depend on it."""

    try:
        detect_and_tag_pii(columns_df)
    except Exception:
        logger.exception(
            "PII detection failed for database %s; catalog ingestion will "
            "continue. Unprocessed columns will be retried on the next ingest",
            database_name,
        )
    run_pii_propagation(database_name)


def run_ingest(connector: SQLDatabase, *, kind: str) -> IngestOutcome:
    """Extract, embed, and persist a connector's tabular catalog.

    The connector's lifecycle is owned by the caller — ``run_ingest`` does not
    close it, since scheduled runs reuse cached connectors from
    :func:`auto_ontology.connectors.registry.get_connectors`.

    Two straight-line steps: the catalog write
    (:func:`auto_ontology.catalog.ingest_catalog`) and the embedding sync
    (:func:`auto_ontology.utils.catalog_embed_sync.sync_catalog_embeddings`),
    which embeds only the tables and columns whose text changed.

    Embedding is the long pole — minutes of remote round trips against tens of
    seconds for everything else — so the sync writes chunks to pgvector as they
    arrive, and a failure three minutes in has already persisted most of the
    changes, with the untouched rows still in place.

    The whole run shares the scope lock, so a reset drains an active
    ingest instead of wiping between its catalog and vector halves;
    the share is held through embedding, so a reset waits for the
    run rather than the other way round. Catalog writes fan out to
    a thread pool that does not inherit the shared-scope context,
    so they must not take ``wait_for_reset`` themselves: a waiting
    reset would queue behind this share while the pool queued
    behind the reset.

    *kind* is required and comes from the registry metadata bound to
    the connector's set. Unknown provenance fails closed, as on the
    chat path: guessing "stored" is exactly how an env connector
    would skip revalidation, so an unrecognised kind skips the run.

    An env-kind connector holds the connection-writer lock (the
    same lock, in the same order, that create/update/delete take;
    it includes the shared scope) for the whole run and revalidates
    env admissibility inside it before writing. That makes the
    recheck atomic against a same-name create: either the create
    finished first and env stands down, or it waits for the run,
    half-created empty row and all. The cost is that a same-name
    create, edit or delete waits through embedding. A UI connection
    created under a different name after the recheck is not
    excluded by the per-name lock; the run rechecks after the
    catalog phase and stops before tagging/embedding if one
    appeared, and the next pass stands down.
    """
    if connector is None:
        raise ValueError("Connector is not set")

    database_name = connector.database_name
    if not isinstance(kind, str) or kind not in CONNECTOR_KINDS:
        logger.error(
            "Data ingestion skipped for database %s: unknown connector "
            "kind %r; refusing to guess its provenance",
            database_name,
            kind,
        )
        return IngestOutcome.SKIPPED_UNKNOWN_KIND
    if kind == "env":
        with hold_connection_writer(database_name):
            if not _env_still_admissible(database_name):
                return IngestOutcome.SKIPPED_ENV_INADMISSIBLE
            return _run_ingest_locked(connector, database_name, kind=kind)
    with share_scope(database_name):
        return _run_ingest_locked(connector, database_name, kind=kind)


def _env_still_admissible(database_name: str) -> bool:
    """Whether an env connector may still write, checked in-lock.

    A proven UI/unreadable/corrupt record means env is dormant and
    this run skips. A whole-store read failure keeps the registry's
    named degraded exception (env serves that call when nothing is
    known), so it logs and proceeds rather than reversing it here.
    The catch is broad on purpose, mirroring the registry load:
    per-record failures come back as records and block above, they
    do not raise, so what raises here is the whole-store read or
    Vault login, whose exception types span the catalog driver and
    the Vault client. Type only is logged, never the message.
    """
    try:
        eligible = _env_is_eligible()
    except Exception as exc:  # noqa: BLE001 - degraded mode, logged below
        logger.warning(
            "Env admissibility recheck failed for database %s (%s); "
            "continuing under the store-outage env fallback",
            database_name,
            type(exc).__name__,
        )
        return True
    if not eligible:
        logger.info(
            "Data ingestion skipped for database %s: env fallback is "
            "no longer admissible beside a UI connection",
            database_name,
        )
    return eligible


def _run_ingest_locked(
    connector: SQLDatabase, database_name: str, *, kind: str
) -> IngestOutcome:
    """Body of :func:`run_ingest`, scope/writer lock already held."""
    embed_params = get_embed_params()

    started = time.monotonic()
    logger.info("Data ingestion started for database %s", database_name)

    with _shared_connection(connector):
        tables_df, columns_df = ingest_catalog(connector)

    # The writer lock excludes a same-name create for the whole env
    # run, but not a different-name one, and not a writer bypassing
    # the service (an older replica mid-rollout). Recheck before the
    # tagging/embedding writes so a UI connection that appeared
    # during the catalog phase stops the rest of the run.
    if kind == "env" and not _env_still_admissible(database_name):
        logger.info(
            "Data ingestion for database %s stopped after the catalog "
            "phase: env fallback is no longer admissible",
            database_name,
        )
        return IngestOutcome.STOPPED_AFTER_CATALOG

    if is_flag_enabled(PII_DETECTION_ENABLED_KEY):
        _run_pii_detection(columns_df, database_name)
    else:
        logger.info(
            "PII detection skipped for database %s (disabled in settings)",
            database_name,
        )

    # Incremental: only rows whose text changed since the last run are embedded,
    # built from the stored catalog so curated descriptions are what get embedded.
    rows_written = sync_catalog_embeddings(database_name, embed_params)
    if rows_written:
        logger.info("Tabular ingest result: %d rows written to pgvector", rows_written)
    else:
        logger.info(
            "No embedding rows produced for database %s — nothing written to "
            "pgvector (expected when the catalog is unchanged)",
            database_name,
        )

    # Only reached when every step above succeeded: each one raises rather than
    # returning a failure, and nothing here catches. So this line means the run
    # is genuinely complete, not merely over.
    logger.info(
        "Data ingestion finished successfully for database %s — "
        "%d table(s), %d column(s), %d embedding row(s) in %.1fs",
        database_name,
        _row_count(tables_df),
        _row_count(columns_df),
        rows_written,
        time.monotonic() - started,
    )
    return IngestOutcome.COMPLETED


def trigger_ingest(connection: dict[str, Any]) -> None:
    """Run ingest for a newly created connection without blocking the caller."""
    database_name = str(connection.get("database") or "")

    def _run() -> None:
        try:
            # The connection was just created, so reload the connector cache to
            # pick it up, then ingest via the same connectors the scheduler uses
            # (schema filter included).
            invalidate_connectors_cache()
            key = database_name.strip().casefold()
            # Lease the set for the extraction: a partial load is
            # uncached and a concurrent rebuild must not close the
            # pooled connector under this ingest.
            connectors, meta = get_connectors_with_meta(lease=True)
            try:
                found = next(
                    (
                        (index, c)
                        for index, c in enumerate(connectors)
                        if str(getattr(c, "database_name", "")).strip().casefold()
                        == key
                    ),
                    None,
                )
                if found is None:
                    logger.error(
                        "Ingest skipped: no loaded connector for database %s",
                        database_name,
                    )
                    return
                index, connector = found
                # Name-checked, fail closed like the scheduler and
                # chat: misaligned metadata must not label this
                # connector env or stored on a guess.
                kind = validated_kind(meta, index, database_name)
                if kind is None:
                    logger.error(
                        "Ingest skipped for database %s: connector "
                        "metadata mismatch; refusing to guess its kind",
                        database_name,
                    )
                    return
                run_ingest(connector, kind=kind)
            finally:
                close_ephemeral_connectors(connectors)
            # Unconditional, unlike the ingest pass's own replay: neither
            # scheduler covers this path. It is a bare thread, and creating a
            # connection asks for an ingest without asking for a compilation
            # (see ``server/connections/service.py``), so nothing would label
            # the database that was just ingested until a scheduler tick hours
            # later. Runs even when compilation is on, which at worst repeats
            # work the next semantic pass would have done -- the replay is a
            # diff and writes nothing where the labels are already right.
            replay_rules("ingest")
        except Exception:
            logger.exception(
                "Background ingest failed for database %s",
                database_name,
            )

    threading.Thread(
        target=_run,
        daemon=True,
        name=f"ingest-{database_name}",
    ).start()


# Bounded retry for delete-cleanup: a transient successor-check
# failure (Vault blip) must not lose the cleanup forever, but a
# permanently failing store must not spin a thread forever either.
# After the bound, operator reset is the recovery (an empty catalog
# row alone is not detach evidence). No durable tombstone, so a restart
# between delete and cleanup can still orphan the old graph.
_DELETE_INGEST_ATTEMPTS = 3
_DELETE_INGEST_BACKOFF_S = 1.0


def _env_is_eligible() -> bool:
    """Whether env connections may ingest now (no UI record blocks)."""
    from auto_ontology.dal.connections import (
        env_fallback_admissible,
        read_connection_records,
    )

    return env_fallback_admissible(read_connection_records())


def _run_delete_ingest(
    database_name: str | None,
    mode: ResetMode,
    *,
    attempts: int = _DELETE_INGEST_ATTEMPTS,
    sleep: Any = time.sleep,
    preexisting_identities: list[str] | None = None,
) -> Any:
    """Run one reset, retrying transient failures with backoff.

    A proven-successor stand-down is a terminal result, not a
    failure, and is never retried. A vectors-pending partial is
    terminal too: the relational wipe already committed, and
    re-running the whole reset could delete data written since.
    A commit-unknown partial is terminal for the same reason: the
    wipe may already have landed. Only pre-commit failures retry.
    Raises after the bound so the trigger thread logs the loss.
    Operator reset runs once (see below).
    """
    # Operator reset is never auto-retried: the operator verified
    # the target at submit, and a retry after the scope lock
    # releases could wipe a same-name replacement created during
    # the backoff. Pre-commit failure wiped nothing; the operator
    # re-verifies and resubmits. Delete-cleanup retries are safe
    # because the successor guard re-evaluates on every attempt.
    if mode is ResetMode.OPERATOR_RESET:
        attempts = 1
    delay = _DELETE_INGEST_BACKOFF_S
    for attempt in range(1, attempts + 1):
        try:

            def _env_successor() -> bool:
                # Eligibility first: with a delete-time snapshot and
                # env dormant (a UI sibling lives), env cannot own
                # the graph, so a broken unrelated env connector
                # must not block cleanup. Evaluated by
                # delete_all_data under the scope lock. Trade: the
                # probe opens env connectors in-lock, unbounded;
                # cleanup is rare and writers wait, rather than the
                # decision reading a stale instant.
                if preexisting_identities is not None and not _env_is_eligible():
                    return False
                return env_owns_database(database_name)  # type: ignore[arg-type]

            result = delete_all_data(
                database_name,
                mode=mode,
                preexisting_identities=preexisting_identities,
                env_successor_check=(
                    _env_successor
                    if mode is ResetMode.DELETE_CLEANUP and database_name is not None
                    else None
                ),
            )
            if result.status == "skipped_successor":
                logger.info(
                    "Delete-ingest for database %s stands down: a "
                    "successor owns this name now",
                    database_name,
                )
            return result
        except ResetVectorsPendingError as partial:
            logger.error(
                "Delete-ingest for database %s committed its rows; "
                "vector cleanup pending, not retrying the wipe",
                database_name,
            )
            return partial.result
        except ResetCommitUnknownError as partial:
            logger.error(
                "Delete-ingest for database %s attempted its commit "
                "and the outcome is unknown; not retrying the wipe, "
                "operator reset recovers after re-verifying",
                database_name,
            )
            return partial.result
        except Exception:
            if attempt >= attempts:
                raise
            logger.exception(
                "Delete-ingest attempt %d/%d failed for database %s; retrying",
                attempt,
                attempts,
                database_name,
            )
            sleep(delay)
            delay *= 2


def trigger_delete_ingest(
    database_name: str | None = None,
    mode: ResetMode = ResetMode.DELETE_CLEANUP,
    preexisting_identities: list[str] | None = None,
) -> None:
    """Delete a database's ingested graph and embeddings without blocking."""

    def _run() -> None:
        try:
            _run_delete_ingest(
                database_name,
                ResetMode(mode),
                preexisting_identities=preexisting_identities,
            )
        except Exception:
            logger.exception(
                "Background delete-ingest failed for database %s",
                database_name,
            )

    threading.Thread(
        target=_run,
        daemon=True,
        name=f"delete-ingest-{database_name}",
    ).start()


# How long to wait for an in-flight compilation pass to stop before resetting
# anyway. A pass is cut short at a database boundary and the database in flight
# cannot be interrupted, so this has to exceed the slowest single-database
# compile; resetting underneath one would reintroduce the race this ordering
# exists to remove.
_ABORT_DRAIN_TIMEOUT_S = 1800
_ABORT_POLL_S = 0.5

# create_task keeps only a weak reference, so a bare task can be garbage
# collected mid-flight. Holding it here until it finishes is the documented
# workaround.
_background_tasks: set[asyncio.Task[None]] = set()

# One reset at a time. Each call runs as its own task, and the pause is a single
# boolean, so two overlapping resets would have the first to finish resume the
# scheduler while the second is still deleting — reopening the window the pause
# exists to close. Serialising also stops them deleting and rebuilding on top of
# each other: the second reset cancels the first's rebuild and starts its own,
# which is what asking for a reset twice should mean.
_reset_lock = asyncio.Lock()


async def _wait_until_idle(scheduler: Any) -> bool:
    """Block until *scheduler* is not mid-pass. False if it never stopped."""
    deadline = time.monotonic() + _ABORT_DRAIN_TIMEOUT_S
    while scheduler.running:
        if time.monotonic() > deadline:
            return False
        await asyncio.sleep(_ABORT_POLL_S)
    return True


async def reset_semantic_layer_and_recompile(
    scheduler: Any, database_name: str | None = None
) -> None:
    """Delete a semantic layer and rebuild it — strictly in that order.

    The ordering *is* the feature. These three steps used to overlap: the
    deletion ran on its own thread while a compilation pass ran on the
    scheduler's task, and both races lost data.

    A pass asks which tables still lack a Term *once*, at its start. Begin a
    pass while the delete is still in flight and it snapshots the pre-delete
    answer — every table still has a Term, so it compiles nothing, and the
    delete lands milliseconds later. Observed on a live store: the first
    database of a reset pass computed its work list 11ms before the delete and
    reported "0 table(s) processed", leaving that database wiped and not
    rebuilt. Symmetrically, an *old* pass still running during the delete keeps
    writing Terms that the delete has already swept past.

    So: stop the running pass, wait for it to actually stop, delete, and only
    then start the rebuild. Callers run this as a background task, which keeps
    the endpoint's non-blocking contract — the wait can be minutes, since the
    database in flight cannot be interrupted.

    Passing ``None`` resets the semantic layer of every database.
    """
    label = database_name or "<all>"
    async with _reset_lock:
        await _reset_semantic_layer_and_recompile(scheduler, database_name, label)


async def _reset_semantic_layer_and_recompile(
    scheduler: Any, database_name: str | None, label: str
) -> None:
    """Body of :func:`reset_semantic_layer_and_recompile`, one caller at a time."""
    # Paused for the whole stop-and-delete window, not just aborted. abort()
    # ends the current pass but leaves the loop ticking, and a pass started by a
    # timer tick or /semantic/compile between the drain and the end of the
    # delete would read the pre-delete catalog, find every table already
    # carrying a Term, compile nothing, and leave the layer deleted but not
    # rebuilt — the exact failure this ordering exists to prevent.
    scheduler.pause()
    try:
        scheduler.abort()
        if not await _wait_until_idle(scheduler):
            logger.warning(
                "reset-semantic %s: a compilation pass was still running after "
                "%ds; resetting anyway",
                label,
                _ABORT_DRAIN_TIMEOUT_S,
            )
        await asyncio.to_thread(delete_semantic_layer, database_name)
    except Exception:
        # Deliberately no rebuild on failure: a pass started now would compile
        # against a half-deleted layer and the result would be neither the old
        # one nor a clean one.
        logger.exception("Background reset-semantic failed for database %s", label)
        return
    finally:
        # Always, including the failure path — a paused scheduler that is never
        # resumed silently stops compiling for good.
        scheduler.resume()

    if not scheduler.start():
        scheduler.trigger()


def trigger_reset_semantic(scheduler: Any, database_name: str | None = None) -> None:
    """Schedule :func:`reset_semantic_layer_and_recompile` without blocking.

    Must be called from the event loop thread — ``scheduler.start()`` and
    ``trigger()`` touch asyncio primitives owned by that loop.
    """
    task = asyncio.create_task(
        reset_semantic_layer_and_recompile(scheduler, database_name)
    )
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
