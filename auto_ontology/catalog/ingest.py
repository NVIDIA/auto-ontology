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
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from typing import TYPE_CHECKING, Any

import pandas as pd

from auto_ontology.catalog.extract import (
    IncompleteCatalogExtractionError,
    RelationNames,
    extract_tabular_db_data,
)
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
    advance_key_checkpoint,
    catalog_snapshot,
    clear_key_checkpoint,
    description_rows,
    ensure_lock_held,
    key_checkpoint,
    lock_refresh,
    record_refresh,
    save_key_checkpoint,
    write_descriptions,
)
from auto_ontology.dal.catalog_review_lock import (
    KEY_REVIEW_BASELINE,
    KEY_REVIEW_EXEMPTIONS,
    KEY_REVIEW_SPANS,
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
    import psycopg

    from auto_ontology.catalog.model.schema import Schema
    from auto_ontology.connectors.base import SQLDatabase

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CatalogIngestResult:
    tables: pd.DataFrame
    columns: pd.DataFrame
    unreadable_tables: RelationNames = frozenset()
    # The unreadable tables the catalog already held: their metadata may now
    # be stale. The rest were never ingested, so nothing stored is at risk.
    stored_unreadable_tables: RelationNames = frozenset()


def ingest_catalog(
    connector: "SQLDatabase | None",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refresh the catalog and return the tables and columns that were written.

    Raise :class:`IncompleteCatalogExtractionError` after the write when no
    relation in scope could be read.
    """
    result = refresh_catalog(connector)
    raise_if_nothing_readable(result, getattr(connector, "database_name", None))
    return result.tables, result.columns


def raise_if_nothing_readable(
    result: CatalogIngestResult, database_name: str | None
) -> None:
    """Fail a refresh in which every relation in scope was unreadable.

    That is usually a lost session or a revoked grant rather than per-table
    failures, so it must not pass as a successful refresh.
    """
    if not result.unreadable_tables or len(result.tables):
        return
    raise IncompleteCatalogExtractionError(
        f"None of the {len(result.unreadable_tables)} relation(s) in scope "
        f"of database {database_name} could be read: "
        + ", ".join(
            f"{schema}.{table}" for schema, table in sorted(result.unreadable_tables)
        )
    )


def refresh_catalog(connector: "SQLDatabase | None") -> CatalogIngestResult:
    """Refresh the catalog, returning written rows and listed but unreadable tables."""
    empty = CatalogIngestResult(pd.DataFrame(), pd.DataFrame())
    if connector is None:
        return empty

    database_name = connector.database_name
    with lock_refresh(database_name) if database_name else nullcontext() as lock:
        # The lock covers extraction too: a snapshot read before the lock can
        # arrive late and overwrite a newer refresh that already finished.
        data = extract_tabular_db_data(connector)
        if not data:
            return empty
        unreadable = data.get("unreadable_tables", frozenset())
        if database_name:
            with lock_catalog_publication(lock, database_name):
                schemas, stored_unreadable = _refresh_source(
                    database_name, data, connector.dialect, lock
                )
                ensure_lock_held(lock, database_name)
        else:
            schemas = populate_tabular_data(
                data, num_workers=4, dialect=connector.dialect
            )
            if schemas:
                _flag_incompatible_reviews(database_name)
            stored_unreadable = unreadable
    if not schemas:
        return CatalogIngestResult(
            empty.tables, empty.columns, unreadable, stored_unreadable
        )

    tables = [s.tables_df for s in schemas.values() if s.tables_df is not None]
    columns = [s.columns_df for s in schemas.values() if s.columns_df is not None]
    tables_df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    columns_df = pd.concat(columns, ignore_index=True) if columns else pd.DataFrame()
    return CatalogIngestResult(tables_df, columns_df, unreadable, stored_unreadable)


def _refresh_source(
    database_name: str, data: dict, dialect: str, lock: psycopg.Connection
) -> tuple[dict[str, Schema], RelationNames]:
    """Refresh one source while its write lock, held by *lock*, is held.

    Return the written schemas and the unreadable relations the catalog
    already held before this refresh.
    """
    started_at = datetime.now(timezone.utc)
    before = catalog_snapshot(database_name)
    inventory = (
        fetch_semantic_inventory(database_name, catalog_columns=before["columns"])
        if before["tables"]
        else {}
    )
    recovered = _Reconciliation()
    report_inventory = inventory
    carried: dict[str, Any] | None = None
    if (pending := key_checkpoint(database_name)) is not None:
        report_inventory = pending["baseline"].get("semantic_inventory", inventory)
        try:
            # Retry against the catalog that actually landed, before a new
            # write can mask the change (for example by restoring an old key).
            recovered = _complete_key_check(database_name, pending, before)
        except Exception:  # noqa: BLE001 — a persistent failure must not stop refreshes
            # Close the previous key span before any new catalog write. Its
            # exemptions remain valid for that span, not the next publication.
            logger.exception(
                "Could not finish the interrupted key check of %s; "
                "retrying it after this refresh",
                database_name,
            )
            carried = advance_key_checkpoint(
                pending, before, _key_review_span(pending["baseline"], before)
            )
    deferred = _record_review_baselines(database_name)
    # Even the first publication needs recovery: catalog writes can commit
    # before the work for newly discovered tables has been queued.
    checkpoint = carried or save_key_checkpoint(
        database_name, {**before, "semantic_inventory": inventory}
    )
    schemas = populate_tabular_data(data, num_workers=4, dialect=dialect)
    # Without the lock, another refresh may be reconciling the same catalog.
    # The checkpoint stays for the next refresh to recover from.
    ensure_lock_held(lock, database_name)
    confirmed_empty = data.get("confirmed_empty", False)
    unreadable = data.get("unreadable_tables", frozenset())
    cataloged = {(row["schema"], row["table"]) for row in before["tables"]}
    stored_unreadable = unreadable & cataloged
    if not schemas and not confirmed_empty and not unreadable:
        # An incomplete empty writer result has made no changes, but the
        # recovery above may have committed some that still need a report.
        if checkpoint is not carried:
            clear_key_checkpoint(database_name)
        if recovered.committed():
            _report_refresh(
                database_name,
                started_at,
                before,
                recovered,
                inventory=report_inventory,
                descriptions={"tables": [], "columns": []},
                checkpoint=None,
            )
        return {}, frozenset()

    bindings = _Reconciliation(incompatible=_flag_incompatible_reviews(database_name))
    flagged = _backfill_sql_reviews(database_name, flag_invalid=True, retry=deferred)[
        "flagged"
    ]
    found = recovered.merged(bindings).merged(
        _Reconciliation(incompatible={"sql_attributes": flagged})
    )
    _report_refresh(
        database_name,
        started_at,
        before,
        found,
        inventory=report_inventory,
        descriptions=_follow_source_descriptions(database_name, data, before),
        checkpoint=checkpoint,
        confirmed_empty=confirmed_empty,
        unreadable_tables=unreadable,
        stored_unreadable_tables=stored_unreadable,
    )
    return schemas, stored_unreadable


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
        unreadable = data.get("unreadable_tables", frozenset())

        def readable_rows(kind: str) -> list[dict]:
            return [
                row
                for row in stored[kind]
                if (row["name"]["schema"], row["name"]["table"]) not in unreadable
            ]

        tables, changes["tables"] = reconcile_descriptions(
            readable_rows("tables"),
            _source_descriptions(table_frames, ("table_schema", "table_name")),
        )
        columns, changes["columns"] = reconcile_descriptions(
            readable_rows("columns"),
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


@dataclass
class _Reconciliation:
    """What reconciling a refresh did to the ontology, beyond the catalog diff.

    ``incompatible`` holds review ids flagged by kind, ``retired`` the generated
    definitions removed by kind, ``table_ids`` the tables queued for rebuilding.
    """

    incompatible: dict[str, list[str]] = field(
        default_factory=lambda: {"sql_attributes": [], "column_attributes": []}
    )
    retired: dict[str, list] = field(
        default_factory=lambda: {"sql_attributes": [], "inferred_relationships": []}
    )
    table_ids: set[str] = field(default_factory=set)

    def committed(self) -> bool:
        return (
            bool(self.table_ids)
            or any(self.incompatible.values())
            or any(self.retired.values())
        )

    def merged(self, other: _Reconciliation) -> _Reconciliation:
        return _Reconciliation(
            incompatible={
                kind: sorted(
                    set(self.incompatible.get(kind, ()))
                    | set(other.incompatible.get(kind, ()))
                )
                for kind in sorted(self.incompatible.keys() | other.incompatible.keys())
            },
            retired={
                kind: rows + other.retired[kind] for kind, rows in self.retired.items()
            },
            table_ids=self.table_ids | other.table_ids,
        )


def _reconcile_generated(
    database_name: str, before: dict[str, list[dict]], after: dict[str, list[dict]]
) -> _Reconciliation:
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
        if not jobs:
            # Rolls back the retirement rather than orphan its vectors.
            raise RuntimeError(
                f"Retired generated SQL of {database_name} has no table job "
                "to carry its vector cleanup"
            )
        # The same transaction retires definitions and persists vector cleanup,
        # even if the only affected table was dropped or another refresh lands.
        jobs[0]["stale_vector_ids"] = sorted(sql_ids)
    enqueue_semantic_refreshes(database_name, jobs)
    return _Reconciliation(
        retired={
            "sql_attributes": sorted(sql_ids),
            "inferred_relationships": sorted(
                retired_edges,
                key=lambda edge: (edge["column_id"], edge["attribute_id"]),
            ),
        },
        table_ids={job["table_id"] for job in jobs},
    )


def _key_review_span(
    baseline: dict[str, Any], after: dict[str, list[dict]]
) -> dict[str, Any]:
    table_ids, column_ids = key_dependencies(
        baseline.get(KEY_REVIEW_BASELINE, baseline), after
    )
    return {
        "table_ids": table_ids,
        "column_ids": column_ids,
        # The oldest checkpoints only recorded a timestamp cutoff.
        "legacy_cutoff": KEY_REVIEW_EXEMPTIONS not in baseline,
    }


def _exempt_in_span(exemptions: dict[str, int | bool], span: int) -> list[str]:
    # Older checkpoints stored true for a certification in the initial span.
    return [
        attr_id
        for attr_id, reviewed_span in exemptions.items()
        if (0 if reviewed_span is True else reviewed_span) >= span
    ]


def _complete_key_check(
    database_name: str,
    checkpoint: dict[str, Any],
    after: dict[str, list[dict]],
) -> _Reconciliation:
    """Flag both review kinds and consume the checkpoint atomically."""
    baseline = checkpoint["baseline"]
    spans = baseline.get(KEY_REVIEW_SPANS, ())
    unchanged = same_catalog_snapshot(baseline, after)
    if unchanged and not spans:
        clear_key_checkpoint(database_name)
        return _Reconciliation()

    exemptions = baseline.get(KEY_REVIEW_EXEMPTIONS, {})
    conflicts = _Reconciliation().incompatible
    with write_transaction():
        for index, span in enumerate((*spans, _key_review_span(baseline, after))):
            table_ids, column_ids = span["table_ids"], span["column_ids"]
            if not table_ids and not column_ids:
                continue
            cutoff = checkpoint["started_at"] if span["legacy_cutoff"] else None
            conflicts["sql_attributes"] += mark_reviews_reading_keys(
                database_name,
                table_ids,
                column_ids,
                excluded_review_ids=_exempt_in_span(
                    exemptions.get("sql_attributes", {}), index
                ),
                reviewed_before=cutoff,
            )
            conflicts["column_attributes"] += mark_column_reviews_reading_keys(
                table_ids,
                column_ids,
                excluded_review_ids=_exempt_in_span(
                    exemptions.get("column_attributes", {}), index
                ),
                reviewed_before=cutoff,
            )
        generated = (
            _Reconciliation()
            if unchanged
            else _reconcile_generated(database_name, baseline, after)
        )
        clear_key_checkpoint(database_name)
    for kind, ids in conflicts.items():
        if ids:
            logger.warning(
                "Source %s changed keys read by reviewed %s: %s",
                database_name,
                kind,
                ", ".join(sorted(ids)),
            )
    return _Reconciliation(
        incompatible=conflicts,
        retired=generated.retired,
        table_ids=generated.table_ids,
    )


def _report_refresh(
    database_name: str,
    started_at: datetime,
    before: dict[str, list[dict]],
    found: _Reconciliation,
    *,
    inventory: dict[str, Any],
    descriptions: dict[str, list[dict]],
    checkpoint: dict[str, Any] | None,
    confirmed_empty: bool = False,
    unreadable_tables: RelationNames = frozenset(),
    stored_unreadable_tables: RelationNames = frozenset(),
) -> None:
    """Flag definitions on changed keys and save what this refresh changed.

    Without *checkpoint*, only *found* is reported. A failed key check leaves
    its checkpoint intact for the next refresh.
    """
    try:
        after = catalog_snapshot(database_name)
    except Exception:  # noqa: BLE001 — the catalog write already committed
        logger.exception(
            "Could not snapshot the refreshed catalog of %s", database_name
        )
        return
    publish = partial(
        _record_report,
        database_name,
        started_at,
        before,
        after,
        inventory=inventory,
        descriptions=descriptions,
        confirmed_empty=confirmed_empty,
        unreadable_tables=unreadable_tables,
        stored_unreadable_tables=stored_unreadable_tables,
    )
    try:
        if checkpoint is None:
            report = publish(found)
        else:
            try:
                # The queue and the receipt must agree on what can be rebuilt.
                with write_transaction():
                    checked = _complete_key_check(database_name, checkpoint, after)
                    report = publish(found.merged(checked))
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
                    found.merged(_Reconciliation(table_ids=changed)),
                    key_check_pending=True,
                )
    except Exception:  # noqa: BLE001 — the catalog write already committed
        logger.exception("Could not record the refresh report of %s", database_name)
        return
    logger.info(
        "Refresh of %s: %s",
        database_name,
        json.dumps(report["summary"], sort_keys=True),
    )


def _record_report(
    database_name: str,
    started_at: datetime,
    before: dict[str, list[dict]],
    after: dict[str, list[dict]],
    found: _Reconciliation,
    *,
    inventory: dict[str, Any],
    descriptions: dict[str, list[dict]],
    confirmed_empty: bool,
    unreadable_tables: RelationNames = frozenset(),
    stored_unreadable_tables: RelationNames = frozenset(),
    key_check_pending: bool = False,
) -> dict:
    """Save the report of one refresh, with a rebuild baseline if tables changed."""
    live_tables = {row["id"] for row in after["tables"]}
    added_tables = live_tables - {row["id"] for row in before["tables"]}
    # record_refresh extends the baseline's lists in place.
    conflicts = {kind: ids.copy() for kind, ids in found.incompatible.items()}
    removed = found.retired
    report = diff_snapshots(before, after)
    if confirmed_empty and not live_tables:
        report["catalog_empty"] = True
    if unreadable_tables:
        report["unreadable_tables"] = [
            {"schema": schema, "table": table}
            for schema, table in sorted(unreadable_tables)
        ]
        stored = len(stored_unreadable_tables)
        report["summary"]["unreadable_tables"] = {
            "stored": stored,
            "uncataloged": len(unreadable_tables) - stored,
        }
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
    table_ids = found.table_ids | added_tables
    if not table_ids:
        record_refresh(database_name, started_at, report)
        return report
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
                {edge["column_id"] for edge in removed["inferred_relationships"]}
            ),
            "incompatible": conflicts,
        },
    )
    return report
