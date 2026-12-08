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

    schemas = populate_tabular_data(data, num_workers=4, dialect=connector.dialect)
    if not schemas:
        return empty

    _flag_incompatible_reviews(data.get("database_name"))

    tables = [s.tables_df for s in schemas.values() if s.tables_df is not None]
    columns = [s.columns_df for s in schemas.values() if s.columns_df is not None]
    tables_df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    columns_df = pd.concat(columns, ignore_index=True) if columns else pd.DataFrame()
    return tables_df, columns_df


def _flag_incompatible_reviews(database_name: str | None) -> None:
    """Flag reviewed SQL the refreshed catalog no longer binds.

    The catalog is already written, so a failure here must not fail the
    ingest. Until the next refresh retries the scan, the affected definitions
    keep serving as current, hence the error-level log.
    """
    if not database_name:
        logger.error("Ingest returned no database name; reviewed SQL not checked")
        return
    try:
        conflicts = mark_incompatible_reviews(database_name)
    except Exception:  # noqa: BLE001 — the catalog write already committed
        logger.exception(
            "Could not check reviewed SQL attributes of %s against its catalog",
            database_name,
        )
        return
    if conflicts:
        logger.warning(
            "Source %s changed bindings of reviewed SQL attributes: %s",
            database_name,
            ", ".join(sorted(conflicts)),
        )
