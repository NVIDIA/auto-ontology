# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The catalog write path's single entry point.

Extraction and the write, plus the DataFrame concat below — deliberately a
plain function rather than an operator class, so nothing here has to implement
a library ABC.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

from auto_ontology.catalog.extract import extract_tabular_db_data
from auto_ontology.catalog.write import populate_tabular_data
from auto_ontology.dal.column_attribute_reviews import (
    backfill_column_reviews,
    mark_incompatible_column_reviews,
)
from auto_ontology.dal.sql_attribute_baselines import backfill_reviews
from auto_ontology.dal.sql_attribute_reviews import mark_incompatible_reviews

if TYPE_CHECKING:  # pragma: no cover - typing only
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

    data = extract_tabular_db_data(connector)
    if not data:
        return empty

    database_name = data.get("database_name")
    deferred = _record_review_baselines(database_name)
    schemas = populate_tabular_data(data, num_workers=4, dialect=connector.dialect)
    if not schemas:
        return empty

    engine_type = getattr(connector, "connector_type", None)
    if isinstance(engine_type, str):
        from auto_ontology.dal.schema import catalog_database
        from auto_ontology.dal.session import store

        store().query_write(
            catalog_database.update()
            .where(catalog_database.c.name == database_name)
            .values(connector_type=engine_type, dialect=connector.dialect)
        )
    _flag_incompatible_reviews(database_name)
    if database_name:
        _backfill_sql_reviews(database_name, flag_invalid=True, retry=deferred)

    tables = [s.tables_df for s in schemas.values() if s.tables_df is not None]
    columns = [s.columns_df for s in schemas.values() if s.columns_df is not None]
    tables_df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    columns_df = pd.concat(columns, ignore_index=True) if columns else pd.DataFrame()
    return tables_df, columns_df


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
    return _backfill_sql_reviews(database_name, flag_invalid=False)


def _backfill_sql_reviews(
    database_name: str, *, flag_invalid: bool, retry: list[str] | None = None
) -> list[str]:
    """Record baselines for untracked certified SQL of *database_name*.

    Before the refresh, SQL that does not validate is left for the pass after
    it, since the refresh may add what it lacks; that pass gets those ids as
    *retry* and flags what still does not validate against the refreshed
    catalog. Returns the ids deferred.
    """
    try:
        sql = backfill_reviews(database_name, flag_invalid=flag_invalid, retry=retry)
    except Exception:  # noqa: BLE001 — a missing baseline only keeps today's gap
        logger.exception(
            "Could not record review baselines for SQL attributes of %s",
            database_name,
        )
        return []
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
    return sql["deferred"]


def _flag_incompatible_reviews(database_name: str | None) -> None:
    """Flag reviewed definitions the refreshed catalog no longer binds.

    The catalog is already written, so a failure here must not fail the
    ingest. Until the next refresh retries the scan, the affected definitions
    keep serving as current, hence the error-level log.
    """
    if not database_name:
        logger.error(
            "Ingest returned no database name; reviewed definitions not checked"
        )
        return
    for kind, mark in (
        ("SQL attributes", mark_incompatible_reviews),
        ("column attributes", mark_incompatible_column_reviews),
    ):
        try:
            conflicts = mark(database_name)
        except Exception:  # noqa: BLE001 — the catalog write already committed
            logger.exception(
                "Could not check reviewed %s of %s against its catalog",
                kind,
                database_name,
            )
            continue
        if conflicts:
            logger.warning(
                "Source %s changed bindings of reviewed %s: %s",
                database_name,
                kind,
                ", ".join(sorted(conflicts)),
            )
