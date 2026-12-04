# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import ExitStack, contextmanager
from typing import Any, Iterator

import pandas as pd

from auto_ontology.utils import get_embed_params
from auto_ontology.utils.embedding import batch_embed_chunks
from auto_ontology.utils.embedding_rows import (
    CatalogEmbeddingRowsOp,
    COLUMN_SAMPLE_MARKER,
)
from auto_ontology.connectors.base import SQLDatabase

from auto_ontology.catalog import ingest_catalog
from auto_ontology.catalog.store.db import delete_schema
from auto_ontology.catalog.store.schemas import get_schemas_ids_and_names
from auto_ontology.dal.pii import (
    pii_tagged_column_ids,
    pii_columns_for_database,
    unprocessed_columns_for_published_file,
)
from auto_ontology.dal.session import write_transaction
from auto_ontology.vdb import get_data_vdb
from auto_ontology.vdb.records import to_vdb_records
from auto_ontology.connectors.registry import open_notified_connector
from auto_ontology.dal.connections import (
    begin_file_ingest,
    can_ingest_unrevisioned,
    current_file_revision,
    finish_file_ingest,
    reopen_file_ingest,
    pending_connection_resets,
)
from auto_ontology.infra.connection_work import (
    ConnectionWorkBusy,
    try_connection_work_lock,
)
from auto_ontology.dal.reset import (
    delete_semantic_layer,
    reset_connection_data,
)
from auto_ontology.infra.feature_flags import (
    PII_DETECTION_ENABLED_KEY,
    is_flag_enabled,
)
from auto_ontology.ingestion_service.rules import replay_rules
from auto_ontology.server.rules.service import apply_file_pii_rules
from auto_ontology.ingestion_service.pii import run_pii_propagation
from auto_ontology.pii_detection.service import detect_and_tag_pii

logger = logging.getLogger("ingestion_service.ingest")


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


def _apply_pii_policy(
    columns_df: Any, database_name: str, *, required: bool = False, detect: bool = True
) -> None:
    """Classify columns and apply standing rules before publishing a saved file."""
    try:
        if detect:
            result = detect_and_tag_pii(columns_df)
            if required and result.processed != result.scanned:
                raise RuntimeError(
                    f"PII detection is incomplete for file {database_name!r}."
                )
        if required:
            apply_file_pii_rules(database_name)
    except Exception:
        if required:
            raise
        logger.exception(
            "PII detection failed for database %s; catalog ingestion will "
            "continue. Unprocessed columns will be retried on the next ingest",
            database_name,
        )
        return
    finally:
        if required:
            propagated = run_pii_propagation(
                database_name, required_database=database_name
            )
        else:
            propagated = run_pii_propagation(database_name)
    if required and not propagated:
        raise RuntimeError(
            f"PII detection or propagation is incomplete for file {database_name!r}."
        )


def _refresh_published_file_policy(name: str, revision: str) -> bool:
    """Return true if privacy catch-up must replace the acknowledged tabular index."""
    detect = is_flag_enabled(PII_DETECTION_ENABLED_KEY)
    columns = unprocessed_columns_for_published_file(name, revision) if detect else []
    ids = set(pii_columns_for_database(name))
    ids.update(row["id"] for row in columns)
    if ids:
        try:
            vdb = get_data_vdb(database_name=name)
            stale = vdb.ids_with_content_containing(sorted(ids), COLUMN_SAMPLE_MARKER)
        except Exception:
            reopen_file_ingest(name, revision)
            raise
        if stale:
            return reopen_file_ingest(name, revision)
    if detect:
        _apply_pii_policy(pd.DataFrame.from_records(columns), name)
    return False


def run_ingest(connector: SQLDatabase, *, scheduled: bool = False) -> bool:
    """Index pending revisions; scheduled passes also retry newly enabled PII detection."""
    revision = getattr(connector, "file_revision", None)
    name = connector.database_name
    with try_connection_work_lock(name) as acquired:
        if not acquired:
            return False
        if not isinstance(revision, str):
            if not can_ingest_unrevisioned(
                name, getattr(connector, "catalog_connection_name", None)
            ):
                return False
            _run_ingest(connector)
            return True
        shared = getattr(connector, "shared_file", None)
        pending = begin_file_ingest(
            name, revision, shared_digest=shared.revision_digest() if shared else None
        )
        if pending is None:
            if not (
                scheduled
                and current_file_revision(name) == revision
                and _refresh_published_file_policy(name, revision)
            ):
                logger.info(
                    "Skipping published or superseded file ingestion for %s", name
                )
                return False
            pending = revision
        _run_ingest(connector)
        if shared:
            shared.check_unchanged()
        finish_file_ingest(name, pending)
        return True


def _run_ingest(connector: SQLDatabase) -> None:
    """Extract, embed, and persist a connector's tabular catalog.

    The connector's lifecycle is owned by the caller — ``run_ingest`` does not
    close it, since scheduled runs reuse cached connectors from
    :func:`auto_ontology.connectors.registry.get_connectors`.

    Three straight-line steps: the catalog write
    (:func:`auto_ontology.catalog.ingest_catalog`), the embedding rows
    (:class:`~auto_ontology.utils.embedding_rows.CatalogEmbeddingRowsOp`), and
    the embed step (:func:`auto_ontology.utils.embedding.batch_embed_chunks`).

    Embedding is the long pole — minutes of remote round trips against tens of
    seconds for everything else — so its chunks are written to pgvector as they
    arrive rather than buffered into one DataFrame. That keeps peak memory to a
    chunk, overlaps the write with the next chunk's embed, and means a failure
    three minutes in has already persisted most of the catalog.
    """
    if connector is None:
        raise ValueError("Connector is not set")

    database_name = connector.database_name
    managed = isinstance(getattr(connector, "file_revision", None), str)
    if managed:
        # Pending files are withheld from queries. Remove the retired index
        # before extraction or an external embedding call, including on retry.
        get_data_vdb().delete_by_database(database_name)
    embed_params = get_embed_params()

    started = time.monotonic()
    logger.info("Data ingestion started for database %s", database_name)

    with _shared_connection(connector):
        tables_df, columns_df = ingest_catalog(connector)

    detect = is_flag_enabled(PII_DETECTION_ENABLED_KEY)
    if managed or detect:
        _apply_pii_policy(columns_df, database_name, required=managed, detect=detect)
    if not detect:
        logger.info(
            "PII detection skipped for database %s (disabled in settings)",
            database_name,
        )
    if managed and "sample_values" in columns_df:
        # The extracted frame predates the rule pass and catalog cleanup.
        ids = columns_df["id"].astype(str)
        columns_df.loc[
            ids.isin(pii_tagged_column_ids(ids.tolist())), "sample_values"
        ] = None

    embed_rows = CatalogEmbeddingRowsOp(database_name=database_name)(
        (tables_df, columns_df)
    )

    data_vdb = None
    rows_written = 0
    for chunk in batch_embed_chunks(embed_rows, embed_params, label=database_name):
        records = to_vdb_records(chunk)
        if not records:
            # Every row in the chunk came back without an embedding. Already
            # logged as a warning by the embed step; nothing to write.
            continue
        if data_vdb is None:
            # Reset lazily, on the first chunk that actually has something to
            # write. Resetting up front would delete the live catalog and then
            # spend minutes embedding, so a failed embed — a bad key, a dead
            # endpoint — would leave retrieval with nothing instead of with the
            # previous run's rows.
            data_vdb = get_data_vdb(database_name=database_name, reset=not managed)
        rows_written += data_vdb.run(records)

    # Managed file settings are acknowledged by the caller. The embedder may
    # skip a failed chunk or the VDB may drop an unusable record, so a normal
    # return from either stage alone cannot establish that the index is complete.
    if managed:
        if rows_written != len(embed_rows):
            raise RuntimeError(
                f"File ingestion for {database_name} wrote {rows_written}/{len(embed_rows)} expected embedding rows"
            )
        if tables_df.empty and columns_df.empty:
            # A successfully read empty file (or empty filter result) replaces the
            # previous catalog, too. Preserve the connection row and its revision.
            with write_transaction():
                for schema in get_schemas_ids_and_names(database_name=database_name):
                    delete_schema(schema["schema_id"])
    if rows_written:
        logger.info("Tabular ingest result: %d rows written to pgvector", rows_written)
    else:
        # Previously silent, which read exactly like a successful embed. An empty
        # result is normal for a catalog that has not changed, but it is also what
        # a broken embed step produces, so it is worth a line either way.
        logger.info(
            "No embedding rows produced for database %s — nothing written to "
            "pgvector (expected when the catalog is unchanged)",
            database_name,
        )

    # Managed file runs also require all expected embeddings to have been written.
    logger.info(
        "Data ingestion finished successfully for database %s — "
        "%d table(s), %d column(s), %d embedding row(s) in %.1fs",
        database_name,
        _row_count(tables_df),
        _row_count(columns_df),
        rows_written,
        time.monotonic() - started,
    )


def trigger_ingest(
    connection: dict[str, Any], *, file_revision: str | None = None
) -> None:
    """Run ingest for a newly created connection without blocking the caller."""
    database_name = str(connection.get("database") or "")

    def _run() -> None:
        try:
            with open_notified_connector(database_name, file_revision) as connector:
                if connector is None:
                    logger.info(
                        "Ingest skipped: no admitted connector for %s", database_name
                    )
                    return
                if not run_ingest(connector):
                    return
            # The file-specific privacy pass handles column rules. General
            # labels and other object types follow the normal catalog replay.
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


def retry_detached_resets() -> None:
    """Retry interrupted Settings removals, even if no source connections remain."""
    try:
        pending = pending_connection_resets()
    except Exception:
        logger.exception("Could not list pending connection resets")
        return
    for name in pending:
        try:
            with try_connection_work_lock(name) as acquired:
                if acquired:
                    reset_connection_data(name, only_if_detached=True)
        except Exception:
            logger.exception("Could not finish pending connection reset for %s", name)


# Bound work admitted by the HTTP endpoint before starting a thread or opening
# a database session. The scheduler separately retries durable Settings removals.
_reset_slots = threading.BoundedSemaphore(4)


def trigger_delete_ingest(
    database_name: str, *, only_if_detached: bool = False
) -> None:
    """Reserve reset capacity without waiting on an in-flight file operation."""
    if not database_name or not database_name.strip():
        raise ValueError("A database name is required for a connection reset.")
    if not _reset_slots.acquire(blocking=False):
        raise ConnectionWorkBusy("Connection cleanup is busy. Please retry.")

    with ExitStack() as admission:
        admission.callback(_reset_slots.release)
        if not admission.enter_context(try_connection_work_lock(database_name)):
            raise ConnectionWorkBusy(
                f"Connection {database_name!r} is busy. Please retry cleanup."
            )
        reservation = admission.pop_all()

    def _run() -> None:
        with reservation:
            try:
                reset_connection_data(database_name, only_if_detached=only_if_detached)
            except Exception:
                logger.exception(
                    "Background delete-ingest failed for database %s", database_name
                )

    try:
        threading.Thread(target=_run, name="delete-ingest", daemon=True).start()
    except BaseException:
        reservation.close()
        raise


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
