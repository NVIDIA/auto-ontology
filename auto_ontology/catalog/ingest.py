# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The catalog write path's single entry point.

Extraction and the write, plus the DataFrame concat below — deliberately a
plain function rather than an operator class, so nothing here has to implement
a library ABC.
"""

from __future__ import annotations

import json
import logging
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import pandas as pd

from auto_ontology.catalog.extract import extract_tabular_db_data
from auto_ontology.catalog.refresh_report import (
    changed_semantic_tables,
    diff_snapshots,
    drifted_bindings,
    key_dependencies,
    reconcile_descriptions,
    same_catalog_snapshot,
)
from auto_ontology.catalog.write import populate_tabular_data
from auto_ontology.dal.catalog_refreshes import (
    catalog_snapshot,
    clear_key_checkpoint,
    description_rows,
    key_checkpoint,
    lock_refresh,
    record_refresh,
    save_key_checkpoint,
    write_descriptions,
)
from auto_ontology.dal.catalog_review_lock import (
    KEY_REVIEW_EXEMPTIONS,
    lock_catalog_publication,
)
from auto_ontology.dal.column_attribute_reviews import (
    backfill_column_reviews,
    mark_column_reviews_reading_keys,
    mark_incompatible_column_reviews,
)
from auto_ontology.dal.model_interchange import fetch_semantic_inventory
from auto_ontology.dal.semantic_reconciliation import (
    enqueue_semantic_refreshes,
    retire_generated_sql,
    retire_inferred_edges,
)
from auto_ontology.dal.session import write_transaction
from auto_ontology.dal.sql_attribute_baselines import backfill_reviews
from auto_ontology.dal.sql_attribute_reviews import (
    mark_incompatible_reviews,
    mark_reviews_reading_keys,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from auto_ontology.catalog.model.schema import Schema
    from auto_ontology.connectors.base import SQLDatabase

logger = logging.getLogger(__name__)


def ingest_catalog(connector: "SQLDatabase") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract *connector*'s catalog, write it to the store, return what landed.

    The returned ``(tables_df, columns_df)`` pair is concatenated across every
    ingested :class:`~auto_ontology.catalog.model.schema.Schema` and carries the ids
    assigned to each Table/Column node, so downstream embedding can build its
    text without a round trip back to the store. Per-row ``table_schema`` keeps
    schemas distinguishable.

    Returns a pair of empty DataFrames when there is nothing to ingest, so
    callers can stay straight-line.
    """
    empty = (pd.DataFrame(), pd.DataFrame())
    if connector is None:
        return empty

    database_name = connector.database_name
    with lock_refresh(database_name) if database_name else nullcontext() as lock:
        # The lock covers extraction too: a snapshot read before the lock can
        # arrive late and overwrite a newer refresh that already finished.
        data = extract_tabular_db_data(connector)
        if not data:
            return empty
        if data.get("database_name") != database_name:
            raise RuntimeError("Source name changed during catalog extraction")
        if database_name:
            with lock_catalog_publication(lock, database_name):
                schemas = _refresh_source(database_name, data, connector.dialect)
        else:
            schemas = populate_tabular_data(
                data, num_workers=4, dialect=connector.dialect
            )
            if schemas:
                _flag_incompatible_reviews(database_name)
    if not schemas:
        return empty

    tables = [s.tables_df for s in schemas.values() if s.tables_df is not None]
    columns = [s.columns_df for s in schemas.values() if s.columns_df is not None]
    tables_df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    columns_df = pd.concat(columns, ignore_index=True) if columns else pd.DataFrame()
    return tables_df, columns_df


def _refresh_source(database_name: str, data: dict, dialect: str) -> dict[str, Schema]:
    """Refresh one source while its write lock is held."""
    started_at = datetime.now(timezone.utc)
    before = catalog_snapshot(database_name)
    inventory = (
        fetch_semantic_inventory(database_name, catalog_columns=before["columns"])
        if before["tables"]
        else {}
    )
    recovered: dict[str, list[str]] = {}
    retired = _empty_retirements()
    recovered_tables: set[str] = set()
    report_inventory = inventory
    if (pending := key_checkpoint(database_name)) is not None:
        # Retry against the catalog that actually landed, before a new
        # write can mask the change (for example by restoring an old key).
        recovered, retired, recovered_tables = _complete_key_check(
            database_name, pending, before
        )
        report_inventory = pending["baseline"].get("semantic_inventory", inventory)
    deferred = _record_review_baselines(database_name)
    # Even the first publication needs recovery: catalog writes can commit
    # before the work for newly discovered tables has been queued.
    checkpoint = save_key_checkpoint(
        database_name, {**before, "semantic_inventory": inventory}
    )
    schemas = populate_tabular_data(data, num_workers=4, dialect=dialect)
    confirmed_empty = data.get("confirmed_empty", False)
    if not schemas and not confirmed_empty:
        # An incomplete empty writer result has made no changes.
        if checkpoint is not None:
            clear_key_checkpoint(database_name)
        return {}

    incompatible = _flag_incompatible_reviews(database_name)
    flagged = _backfill_sql_reviews(database_name, flag_invalid=True, retry=deferred)[
        "flagged"
    ]
    _merge_incompatible(incompatible, {"sql_attributes": flagged})
    _merge_incompatible(incompatible, recovered)
    descriptions = _follow_source_descriptions(database_name, data, before)
    _report_refresh(
        database_name,
        started_at,
        before,
        incompatible,
        descriptions,
        retired,
        report_inventory,
        recovered_tables,
        checkpoint=checkpoint,
        confirmed_empty=confirmed_empty,
    )
    return schemas


def _record_review_baselines(database_name: str | None) -> list[str]:
    """Give definitions certified before reviews were tracked a baseline.

    Runs against the catalog as it stands before this refresh, so the scan
    after it compares with what the certification was served against. A
    failure leaves them untracked, as before, and must not stop the refresh.
    Returns the SQL attributes deferred to the pass after the refresh.
    """
    if not database_name:
        return []
    try:
        columns = backfill_column_reviews(database_name)
    except Exception:  # noqa: BLE001 — a missing baseline only keeps today's gap
        logger.exception(
            "Could not record review baselines for column attributes of %s",
            database_name,
        )
    else:
        if columns:
            logger.info(
                "Recorded review baselines for %d column attribute(s) of %s",
                columns,
                database_name,
            )
    return _backfill_sql_reviews(database_name, flag_invalid=False)["deferred"]


def _backfill_sql_reviews(
    database_name: str, *, flag_invalid: bool, retry: list[str] | None = None
) -> dict[str, list[str]]:
    """Record baselines for untracked certified SQL of *database_name*.

    Before the refresh, SQL that does not validate is left for the pass after
    it, since the refresh may add what it lacks; that pass gets those ids as
    *retry* and flags what still does not validate against the refreshed
    catalog. Returns :func:`backfill_reviews`'s outcome, empty on failure.
    """
    try:
        sql = backfill_reviews(database_name, flag_invalid=flag_invalid, retry=retry)
    except Exception:  # noqa: BLE001 — a missing baseline only keeps today's gap
        logger.exception(
            "Could not record review baselines for SQL attributes of %s",
            database_name,
        )
        return {"recorded": [], "flagged": [], "deferred": [], "skipped": []}
    if sql["recorded"]:
        logger.info(
            "Recorded review baselines for %d SQL attribute(s) of %s",
            len(sql["recorded"]),
            database_name,
        )
    if sql["flagged"]:
        logger.warning(
            "Certified SQL attributes of %s no longer validate against it: %s",
            database_name,
            ", ".join(sorted(sql["flagged"])),
        )
    # Logged after the refresh only, as the pass before it skips the same ones.
    if flag_invalid and sql["skipped"]:
        logger.warning(
            "Certified SQL attributes of %s left untracked, as their SQL "
            "validates against more than one source or changed meanwhile; "
            "schema drift will not be detected until they are certified again: %s",
            database_name,
            ", ".join(sorted(sql["skipped"])),
        )
    return sql


def _flag_incompatible_reviews(database_name: str | None) -> dict[str, list[str]]:
    """Flag reviewed definitions the refreshed catalog no longer binds.

    The catalog is already written, so a failure here must not fail the
    ingest. Until the next refresh retries the scan, the affected definitions
    keep serving as current, hence the error-level log. Returns the ids newly
    flagged, by kind.
    """
    flagged: dict[str, list[str]] = {"sql_attributes": [], "column_attributes": []}
    if not database_name:
        logger.error(
            "Ingest returned no database name; reviewed definitions not checked"
        )
        return flagged
    for kind, label, mark in (
        ("sql_attributes", "SQL attributes", mark_incompatible_reviews),
        ("column_attributes", "column attributes", mark_incompatible_column_reviews),
    ):
        try:
            conflicts = mark(database_name)
        except Exception:  # noqa: BLE001 — the catalog write already committed
            logger.exception(
                "Could not check reviewed %s of %s against its catalog",
                label,
                database_name,
            )
            continue
        flagged[kind] = sorted(conflicts)
        if conflicts:
            logger.warning(
                "Source %s changed bindings of reviewed %s: %s",
                database_name,
                label,
                ", ".join(sorted(conflicts)),
            )
    return flagged


def _source_descriptions(
    frames: list[pd.DataFrame | None], names: tuple[str, ...]
) -> dict[tuple[str, ...], object]:
    """Each object's description in the extracted *frames*, by casefolded *names*."""
    found: dict[tuple[str, ...], object] = {}
    for frame in frames:
        if frame is None or frame.empty or "description" not in frame:
            continue
        rows = frame[[*names, "description"]].dropna(subset=list(names))
        for *key, text in rows.itertuples(index=False, name=None):
            found[tuple(str(value).casefold() for value in key)] = (
                None if pd.isna(text) else text
            )
    return found


def _follow_source_descriptions(
    database_name: str, data: dict, before: dict[str, list[dict[str, Any]]]
) -> dict[str, list[dict]]:
    """Move descriptions the source changed, unless someone edited them.

    The write path keeps a stored description over the source's, so without
    this a description the source rewrites is never picked up. Returns the
    changes by kind, empty on failure, which is logged: the descriptions only
    wait for the next refresh.
    """
    changes: dict[str, list[dict]] = {"tables": [], "columns": []}
    try:
        table_frames = [data.get("tables"), data.get("views")]
        column_frames = [data.get("columns")]
        if not any(
            frame is not None
            and "description" in frame
            and frame["description"].notna().any()
            for frame in (*table_frames, *column_frames)
        ) and not any(
            row.get("has_source_description")
            for kind in ("tables", "columns")
            for row in before[kind]
        ):
            # With no incoming descriptions or stored source baselines there
            # is nothing to add, follow, or report as removed.
            return changes
        stored = description_rows(database_name)
        tables, changes["tables"] = reconcile_descriptions(
            stored["tables"],
            _source_descriptions(table_frames, ("table_schema", "table_name")),
        )
        columns, changes["columns"] = reconcile_descriptions(
            stored["columns"],
            _source_descriptions(
                column_frames, ("table_schema", "table_name", "column_name")
            ),
        )
        applied = write_descriptions(tables, columns)
        for kind, entries in changes.items():
            for entry in entries:
                entry["applied"] = entry["id"] in applied[kind]
    except Exception:  # noqa: BLE001 — the catalog write already committed
        logger.exception(
            "Could not compare source descriptions of %s with the catalog",
            database_name,
        )
        return {"tables": [], "columns": []}
    return changes


def _empty_retirements() -> dict[str, list]:
    return {"sql_attributes": [], "inferred_relationships": []}


def _reconcile_generated(
    database_name: str, before: dict[str, list[dict]], after: dict[str, list[dict]]
) -> tuple[dict[str, list], set[str]]:
    table_ids, column_ids = drifted_bindings(before, after)
    candidates = [
        row
        for row in before.get("generated_sql", ())
        if table_ids.intersection(row["table_ids"] or ())
        or column_ids.intersection(row["column_ids"] or ())
    ]
    sql_ids = set(retire_generated_sql(candidates))
    regenerate = {
        table_id
        for row in candidates
        if row["id"] in sql_ids
        for table_id in row["owner_tables"]
    }
    inferred = {
        (edge["column_id"], edge["attribute_id"]): edge["source_table_id"]
        for edge in before.get("inferred_edges", ())
        if edge["source_table_id"] in table_ids
        or edge["target_table_id"] in table_ids
        or edge["column_id"] in column_ids
        or edge["target_column_id"] in column_ids
    }
    retired_edges = retire_inferred_edges(set(inferred))
    regenerate.update(
        inferred[edge["column_id"], edge["attribute_id"]] for edge in retired_edges
    )
    jobs = changed_semantic_tables(before, after, regenerate=regenerate)
    if sql_ids:
        # The same transaction retires definitions and persists vector cleanup,
        # even if the only affected table was dropped or another refresh lands.
        jobs[0]["stale_vector_ids"] = sorted(sql_ids)
    enqueue_semantic_refreshes(database_name, jobs)
    return (
        {
            "sql_attributes": sorted(sql_ids),
            "inferred_relationships": sorted(
                retired_edges,
                key=lambda edge: (edge["column_id"], edge["attribute_id"]),
            ),
        },
        {job["table_id"] for job in jobs},
    )


def _complete_key_check(
    database_name: str,
    checkpoint: dict[str, Any],
    after: dict[str, list[dict]],
) -> tuple[dict[str, list[str]], dict[str, list], set[str]]:
    """Flag both review kinds and consume the checkpoint atomically."""
    baseline = checkpoint["baseline"]
    if same_catalog_snapshot(baseline, after):
        clear_key_checkpoint(database_name)
        return {}, _empty_retirements(), set()

    table_ids, column_ids = key_dependencies(baseline, after)
    # Legacy checkpoints have no publication lock or post-publication
    # exemptions; use their original cutoff when recovering them.
    exemptions = baseline.get(KEY_REVIEW_EXEMPTIONS)
    cutoff = checkpoint["started_at"] if exemptions is None else None
    exemptions = exemptions or {}
    conflicts: dict[str, list[str]] = {}
    with write_transaction():
        if table_ids or column_ids:
            conflicts["sql_attributes"] = mark_reviews_reading_keys(
                database_name,
                table_ids,
                column_ids,
                excluded_review_ids=exemptions.get("sql_attributes", ()),
                reviewed_before=cutoff,
            )
            conflicts["column_attributes"] = mark_column_reviews_reading_keys(
                table_ids,
                column_ids,
                excluded_review_ids=exemptions.get("column_attributes", ()),
                reviewed_before=cutoff,
            )
        retired, tables = _reconcile_generated(database_name, baseline, after)
        clear_key_checkpoint(database_name)
    for kind, ids in conflicts.items():
        if ids:
            logger.warning(
                "Source %s changed keys read by reviewed %s: %s",
                database_name,
                kind,
                ", ".join(sorted(ids)),
            )
    return conflicts, retired, tables


def _merge_incompatible(
    incompatible: dict[str, list[str]], flagged: dict[str, list[str]]
) -> None:
    for kind, ids in flagged.items():
        incompatible[kind] = sorted(set(incompatible[kind]) | set(ids))


def _report_refresh(
    database_name: str,
    started_at: datetime,
    before: dict[str, list[dict]],
    incompatible: dict[str, list[str]],
    descriptions: dict[str, list[dict]],
    retired: dict[str, list],
    inventory: dict[str, Any],
    recovered_tables: set[str],
    *,
    checkpoint: dict[str, Any] | None,
    confirmed_empty: bool = False,
) -> None:
    """Flag definitions on changed keys and save what this refresh changed.

    A failed key check leaves its checkpoint intact for the next refresh.
    """
    try:
        after = catalog_snapshot(database_name)
    except Exception:  # noqa: BLE001 — the catalog write already committed
        logger.exception(
            "Could not snapshot the refreshed catalog of %s", database_name
        )
        return
    live_tables = {row["id"] for row in after["tables"]}
    added_tables = live_tables - {row["id"] for row in before["tables"]}

    def publish(
        checked: dict[str, list[str]],
        newly_retired: dict[str, list],
        changed: set[str],
        *,
        key_check_pending: bool = False,
    ) -> dict:
        conflicts = {kind: ids.copy() for kind, ids in incompatible.items()}
        _merge_incompatible(conflicts, checked)
        removed = {kind: rows + newly_retired[kind] for kind, rows in retired.items()}
        report = diff_snapshots(before, after)
        if confirmed_empty and not live_tables:
            report["catalog_empty"] = True
        if key_check_pending:
            report["key_check_pending"] = True
        report["incompatible"] = conflicts
        report["descriptions"] = descriptions
        if any(removed.values()):
            report["retired_generated"] = removed
            report["summary"]["retired_generated"] = {
                kind: len(rows) for kind, rows in removed.items()
            }
        report["summary"]["incompatible"] = {
            kind: len(ids) for kind, ids in conflicts.items()
        }
        report["summary"]["descriptions"] = {
            "applied": sum(c["applied"] for k in descriptions.values() for c in k),
            "kept": sum(not c["applied"] for k in descriptions.values() for c in k),
        }
        table_ids = recovered_tables | changed | added_tables
        if table_ids:
            record_refresh(
                database_name,
                started_at,
                report,
                semantic_baseline={
                    "inventory": inventory,
                    "table_ids": sorted(table_ids),
                    "live_table_ids": sorted(table_ids & live_tables),
                    "all_live_table_ids": sorted(live_tables),
                    "retired_sql": removed["sql_attributes"],
                    "retired_edge_columns": sorted(
                        {
                            edge["column_id"]
                            for edge in removed["inferred_relationships"]
                        }
                    ),
                    "incompatible": conflicts,
                },
            )
        else:
            record_refresh(database_name, started_at, report)
        return report

    try:
        if checkpoint is None:
            report = publish({}, _empty_retirements(), set())
        else:
            try:
                # The queue and the receipt must agree on what can be rebuilt.
                with write_transaction():
                    report = publish(
                        *_complete_key_check(database_name, checkpoint, after)
                    )
            except Exception:
                logger.exception(
                    "Could not finish catalog reconciliation for %s; will retry",
                    database_name,
                )
                changed = {
                    job["table_id"]
                    for job in changed_semantic_tables(checkpoint["baseline"], after)
                }
                report = publish(
                    {}, _empty_retirements(), changed, key_check_pending=True
                )
    except Exception:  # noqa: BLE001 — the catalog write already committed
        logger.exception("Could not record the refresh report of %s", database_name)
        return
    logger.info(
        "Refresh of %s: %s",
        database_name,
        json.dumps(report["summary"], sort_keys=True),
    )
