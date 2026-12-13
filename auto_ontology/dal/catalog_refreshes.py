# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Snapshots of a source's catalog, and the refresh reports built from them.

A refresh is reported by comparing the catalog read before the write with the
one read after it, rather than by instrumenting the write: schemas are added,
diffed and deleted on separate paths, some on worker threads, and PK/FK passes
run after them. Two reads of one source are cheap next to the extraction.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import psycopg
from sqlalchemy import Table, func, null, select

from auto_ontology.dal import schema as s
from auto_ontology.dal.catalog_review_lock import (
    KEY_REVIEW_BASELINE,
    KEY_REVIEW_EXEMPTIONS,
    KEY_REVIEW_SPANS,
)
from auto_ontology.dal.semantic_reconciliation import (
    snapshot_generated_sql,
    snapshot_inferred_edges,
)
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.infra.refresh_fence import (
    REFRESH_LOCK_NAMESPACE,
    WRITE_BARRIER_NAMESPACE,
    RefreshFence,
    RefreshLockLost,
    refresh_fence,
)

_database = s.catalog_database
_schema = s.catalog_schema
_table = s.catalog_table
_column = s.catalog_column
_fk = s.column__foreign_key
_refresh = s.catalog_refresh
_checkpoint = s.catalog_refresh_checkpoint
# The lock session idles through extraction and compilation. Probe it often
# enough to outlive NAT, load balancer and firewall idle timeouts.
_LOCK_KEEPALIVES = {
    "keepalives": 1,
    "keepalives_idle": 30,
    "keepalives_interval": 10,
    "keepalives_count": 3,
}


class CatalogRefreshBusy(RuntimeError):
    """Another operation already holds the source's refresh lock."""


@contextmanager
def lock_refresh(database_name: str) -> Iterator[psycopg.Connection]:
    """Serialize a source's catalog extraction, publication, and reconciliation.

    Session advisory locks need a direct connection or a session-mode pooler;
    a transaction-mode pooler cannot hold one.
    """
    # Use a dedicated session: schema writer threads need the DAL pool, and
    # the lock must outlive each of their separately committed transactions.
    with psycopg.connect(
        get_postgres_connection_string(),
        autocommit=True,
        connect_timeout=3,
        **_LOCK_KEEPALIVES,
    ) as connection:
        if connection.info.server_version >= 140000:
            # Ending an idle session would silently release its lock.
            connection.execute("SET idle_session_timeout = 0")
        acquired = connection.execute(
            "SELECT pg_try_advisory_lock(%s, hashtext(%s))",
            (REFRESH_LOCK_NAMESPACE, database_name),
        ).fetchone()
        if not acquired or not acquired[0]:
            raise CatalogRefreshBusy(
                f"Catalog refresh already running for {database_name}"
            )
        # Transactions already admitted by a dead coordinator may still commit.
        # Drain them before the replacement coordinator reads or writes anything.
        barrier = (WRITE_BARRIER_NAMESPACE, database_name)
        connection.execute("SELECT pg_advisory_lock(%s, hashtext(%s))", barrier)
        connection.execute("SELECT pg_advisory_unlock(%s, hashtext(%s))", barrier)
        [identity] = connection.execute(
            "SELECT backend_start FROM pg_stat_activity WHERE pid = pg_backend_pid()"
        ).fetchall()
        with refresh_fence(
            RefreshFence(database_name, connection.info.backend_pid, identity[0])
        ):
            yield connection


def ensure_lock_held(connection: psycopg.Connection, database_name: str) -> None:
    """Surface a lost session even if a phase did not attempt any writes."""
    try:
        connection.execute("SELECT 1")
    except psycopg.Error as exc:
        raise RefreshLockLost(
            f"Lost the catalog refresh lock for {database_name}"
        ) from exc


def key_checkpoint(database_name: str) -> dict[str, Any] | None:
    """Read the unfinished key check for *database_name*, if one exists."""
    rows = store().query_read(
        select(_checkpoint).where(_checkpoint.c.database_name == database_name)
    )
    return rows[0] if rows else None


def save_key_checkpoint(database_name: str, snapshot: dict[str, Any]) -> dict[str, Any]:
    """Save keys and generated SQL bindings before the first catalog mutation."""
    baseline = {
        **snapshot,
        KEY_REVIEW_EXEMPTIONS: {},
        "generated_sql": snapshot_generated_sql(database_name)
        if snapshot["tables"]
        else [],
        "inferred_edges": snapshot_inferred_edges(database_name)
        if snapshot["tables"]
        else [],
    }
    [header] = store().query_write(
        _checkpoint.insert()
        .values(database_name=database_name, baseline=baseline)
        .returning(_checkpoint.c.started_at)
    )
    # The durable JSON is only read back after an interrupted refresh.
    return {"database_name": database_name, "baseline": baseline, **header}


def advance_key_checkpoint(
    checkpoint: dict[str, Any],
    before: dict[str, list[dict[str, Any]]],
    closed_span: dict[str, Any],
) -> dict[str, Any]:
    """Close an unchecked publication before starting the next one.

    The original snapshot still drives semantic reconciliation. Only the
    starting key facts move forward; keep the closed span's changes for retry.
    """
    baseline = checkpoint["baseline"]
    key_baseline = {
        "tables": [
            {field: row[field] for field in ("id", "schema", "table", "pk")}
            for row in before["tables"]
        ],
        "foreign_keys": before["foreign_keys"],
    }
    [row] = store().query_write(
        _checkpoint.update()
        .where(
            _checkpoint.c.database_name == checkpoint["database_name"],
            _checkpoint.c.started_at == checkpoint["started_at"],
        )
        .values(
            baseline={
                **baseline,
                KEY_REVIEW_BASELINE: key_baseline,
                KEY_REVIEW_SPANS: [*baseline.get(KEY_REVIEW_SPANS, ()), closed_span],
                KEY_REVIEW_EXEMPTIONS: baseline.get(KEY_REVIEW_EXEMPTIONS, {}),
            }
        )
        .returning(_checkpoint)
    )
    return row


def clear_key_checkpoint(database_name: str) -> None:
    """Clear a completed check in the same transaction as its review updates."""
    store().query_write(
        _checkpoint.delete().where(_checkpoint.c.database_name == database_name)
    )


def catalog_snapshot(database_name: str) -> dict[str, list[dict[str, Any]]]:
    """The source-owned facts of *database_name*'s catalog, as plain rows.

    ``tables`` and ``columns`` carry names, ids and what a refresh writes;
    ``foreign_keys`` names both ends and carries their column ids. A source not
    in the catalog yet has empty lists.
    """
    tables = store().query_read(
        select(
            _schema.c.name.label("schema"),
            _table.c.name.label("table"),
            _table.c.id,
            _table.c.table_type,
            _table.c.pk,
            _table.c.description,
            _table.c.source_description.is_not(None).label("has_source_description"),
            select(func.array_agg(s.table__term.c.term_id))
            .where(s.table__term.c.table_id == _table.c.id)
            .correlate(_table)
            .scalar_subquery()
            .label("term_ids"),
        )
        .select_from(
            _table.join(_schema, _schema.c.id == _table.c.schema_id).join(
                _database, _database.c.id == _schema.c.database_id
            )
        )
        .where(_database.c.name == database_name)
    )
    columns = store().query_read(
        select(
            _schema.c.name.label("schema"),
            _table.c.name.label("table"),
            _column.c.name.label("column"),
            _column.c.id,
            _column.c.table_id,
            _column.c.data_type,
            _column.c.is_nullable,
            _column.c.description,
            _column.c.source_description.is_not(None).label("has_source_description"),
            _column.c.ordinal_position,
        )
        .select_from(
            _column.join(_table, _table.c.id == _column.c.table_id)
            .join(_schema, _schema.c.id == _table.c.schema_id)
            .join(_database, _database.c.id == _schema.c.database_id)
        )
        .where(_database.c.name == database_name)
    )
    source = _column.alias("source_column")
    target = _column.alias("target_column")
    source_table = _table.alias("source_table")
    target_table = _table.alias("target_table")
    source_schema = _schema.alias("source_schema")
    target_schema = _schema.alias("target_schema")
    foreign_keys = store().query_read(
        select(
            source_schema.c.name.label("source_schema"),
            source_table.c.name.label("source_table"),
            source.c.name.label("source_column"),
            target_schema.c.name.label("target_schema"),
            target_table.c.name.label("target_table"),
            target.c.name.label("target_column"),
            _fk.c.source_column_id,
            _fk.c.target_column_id,
        )
        .select_from(
            _fk.join(source, source.c.id == _fk.c.source_column_id)
            .join(source_table, source_table.c.id == source.c.table_id)
            .join(source_schema, source_schema.c.id == source_table.c.schema_id)
            .join(_database, _database.c.id == source_schema.c.database_id)
            .join(target, target.c.id == _fk.c.target_column_id)
            .join(target_table, target_table.c.id == target.c.table_id)
            .join(target_schema, target_schema.c.id == target_table.c.schema_id)
        )
        .where(_database.c.name == database_name)
    )
    return {"tables": tables, "columns": columns, "foreign_keys": foreign_keys}


def _description_fields(table: Table) -> list[Any]:
    return [
        table.c.id,
        table.c.description,
        table.c.description_certified,
        table.c.source_description,
    ]


def description_rows(database_name: str) -> dict[str, list[dict[str, Any]]]:
    """*database_name*'s table and column descriptions, with their baselines.

    Each row carries ``name`` (the names to report) and ``key`` (the same names
    casefolded, as source frames are matched case-insensitively), in the shape
    :func:`auto_ontology.catalog.refresh_report.reconcile_descriptions` takes.
    """
    tables = store().query_read(
        select(
            _schema.c.name.label("schema"),
            _table.c.name.label("table"),
            *_description_fields(_table),
        )
        .select_from(
            _table.join(_schema, _schema.c.id == _table.c.schema_id).join(
                _database, _database.c.id == _schema.c.database_id
            )
        )
        .where(_database.c.name == database_name)
    )
    columns = store().query_read(
        select(
            _schema.c.name.label("schema"),
            _table.c.name.label("table"),
            _column.c.name.label("column"),
            *_description_fields(_column),
        )
        .select_from(
            _column.join(_table, _table.c.id == _column.c.table_id)
            .join(_schema, _schema.c.id == _table.c.schema_id)
            .join(_database, _database.c.id == _schema.c.database_id)
        )
        .where(_database.c.name == database_name)
    )

    def shaped(row: Any, names: tuple[str, ...]) -> dict[str, Any]:
        row = dict(row)
        name = {part: row.pop(part) for part in names}
        return {
            **row,
            "name": name,
            "key": tuple(value.casefold() for value in name.values()),
        }

    return {
        "tables": [shaped(row, ("schema", "table")) for row in tables],
        "columns": [shaped(row, ("schema", "table", "column")) for row in columns],
    }


def write_descriptions(
    table_updates: list[dict[str, Any]], column_updates: list[dict[str, Any]]
) -> dict[str, set[str]]:
    """Advance source baselines and return the ids whose displayed text changed.

    If someone edited or certified a description since it was read, advance
    only the source baseline. If the baseline changed too, leave the newer
    baseline alone. NULL comparisons must match the raw values read earlier.
    """
    applied: dict[str, set[str]] = {"tables": set(), "columns": set()}
    with write_transaction():
        for kind, table, updates in (
            ("tables", _table, table_updates),
            ("columns", _column, column_updates),
        ):
            for update in updates:
                baseline = (
                    table.update()
                    .where(
                        table.c.id == update["id"],
                        table.c.source_description.is_not_distinct_from(
                            update["previous_source_description"]
                        ),
                    )
                    .values(source_description=update["source_description"])
                )
                if "description" in update:
                    rows = store().query_write(
                        baseline.where(
                            table.c.description.is_not_distinct_from(
                                update["previous_description"]
                            ),
                            table.c.description_certified.is_(False),
                        )
                        .values(description=update["description"])
                        .returning(table.c.id)
                    )
                    if rows:
                        applied[kind].add(update["id"])
                        continue
                store().query_write(baseline)
    return applied


def record_refresh(
    database_name: str,
    started_at: datetime,
    report: dict[str, Any],
    *,
    semantic_baseline: dict[str, Any] | None = None,
) -> int:
    """Save *report* for a refresh of *database_name*; returns its id."""
    with write_transaction():
        pending = pending_semantic_report(database_name) if semantic_baseline else None
        if pending:
            previous = pending["semantic_baseline"]
            # Report from the last completed rebuild, not from a partial retry
            # or an intermediate catalog snapshot superseded before compilation.
            for key in ("table_ids", "retired_edge_columns", "retired_sql"):
                semantic_baseline[key] = sorted(
                    set(previous[key]) | set(semantic_baseline[key])
                )
            semantic_baseline["inventory"] = previous["inventory"]
            semantic_baseline["live_table_ids"] = sorted(
                set(semantic_baseline["table_ids"])
                & set(semantic_baseline.pop("all_live_table_ids"))
            )
            for kind, ids in previous["incompatible"].items():
                semantic_baseline["incompatible"].setdefault(kind, []).extend(ids)
        if semantic_baseline:
            semantic_baseline.pop("all_live_table_ids", None)
            report["semantic_reconciliation"] = {
                "status": "pending",
                "table_ids": semantic_baseline["table_ids"],
            }
        rows = store().query_write(
            _refresh.insert()
            .values(
                database_name=database_name,
                started_at=started_at,
                report=report,
                semantic_baseline=semantic_baseline
                if semantic_baseline is not None
                else null(),
            )
            .returning(_refresh.c.id)
        )
        refresh_id = rows[0]["id"]
        if pending:
            write_semantic_report(
                pending,
                {"status": "superseded", "superseded_by": refresh_id},
                final=True,
            )
    return refresh_id


def pending_semantic_report(database_name: str) -> dict[str, Any] | None:
    """Find the refresh report that still owns the pre-rebuild inventory."""
    rows = store().query_read(
        select(_refresh)
        .where(
            _refresh.c.database_name == database_name,
            _refresh.c.semantic_baseline.is_not(None),
        )
        .order_by(_refresh.c.id.desc())
        .limit(1)
    )
    return rows[0] if rows else None


def write_semantic_report(
    refresh: dict[str, Any], result: dict[str, Any], *, final: bool = False
) -> None:
    """Publish a rebuild receipt or preserve the baseline for another attempt."""
    store().query_write(
        _refresh.update()
        .where(_refresh.c.id == refresh["id"])
        .values(
            report={**refresh["report"], "semantic_reconciliation": result},
            **({"semantic_baseline": null()} if final else {}),
        )
    )


def unresolved_refresh_reviews(
    incompatible: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Keep report conflicts that still need attention at rebuild readback."""
    result = {}
    for kind, review in (
        ("column_attributes", s.column_attribute_review),
        ("sql_attributes", s.sql_attribute_review),
    ):
        ids = incompatible.get(kind)
        if ids:
            result[kind] = [
                row["attribute_id"]
                for row in store().query_read(
                    select(review.c.attribute_id).where(
                        review.c.attribute_id.in_(ids), review.c.incompatible
                    )
                )
            ]
    return result


def list_refreshes(database_name: str, limit: int) -> list[dict[str, Any]]:
    """The latest *limit* refresh reports of *database_name*, newest first."""
    rows = store().query_read(
        select(
            _refresh.c.id,
            _refresh.c.database_name,
            _refresh.c.started_at,
            _refresh.c.finished_at,
            _refresh.c.report,
        )
        .where(_refresh.c.database_name == database_name)
        .order_by(_refresh.c.id.desc())
        .limit(limit)
    )
    return [dict(row) for row in rows]


def catalog_publication_state(database_name: str) -> tuple[int | None, bool]:
    """Latest refresh ID and whether an unfinished publication can supersede it."""
    latest = (
        select(_refresh.c.id)
        .where(_refresh.c.database_name == database_name)
        .order_by(_refresh.c.id.desc())
        .limit(1)
        .scalar_subquery()
    )
    pending = select(1).where(_checkpoint.c.database_name == database_name).exists()
    [row] = store().query_read(
        select(latest.label("refresh_id"), pending.label("pending"))
    )
    return row["refresh_id"], row["pending"]


def confirmed_empty_catalog(database_name: str) -> bool:
    """Whether the latest refresh confirmed emptiness and no tables have landed since."""
    latest_empty = (
        select(_refresh.c.report["catalog_empty"].as_boolean())
        .where(_refresh.c.database_name == database_name)
        .order_by(_refresh.c.id.desc())
        .limit(1)
        .scalar_subquery()
    )
    has_tables = (
        select(_table.c.id)
        .select_from(
            _table.join(_schema, _table.c.schema_id == _schema.c.id).join(
                _database, _schema.c.database_id == _database.c.id
            )
        )
        .where(_database.c.name == database_name)
        .exists()
    )
    [row] = store().query_read(
        select((latest_empty.is_(True) & ~has_tables).label("confirmed"))
    )
    return row["confirmed"]


def unreadable_catalog_relations(database_name: str) -> frozenset[tuple[str, str]]:
    """Relations listed as unreadable by the most recent catalog publication."""
    rows = store().query_read(
        select(_refresh.c.report["unreadable_tables"].label("unreadable_tables"))
        .where(_refresh.c.database_name == database_name)
        .order_by(_refresh.c.id.desc())
        .limit(1)
    )
    if not rows:
        return frozenset()
    return frozenset(
        (relation["schema"], relation["table"])
        for relation in (rows[0]["unreadable_tables"] or ())
    )
