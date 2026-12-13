# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pull schema entities out of a SQLDatabase connector.

``extract_tabular_db_data`` takes a **connector** directly: it reads nothing
else, and taking a wrapper object would leave a library dependency in code that
is otherwise storage- and library-agnostic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from auto_ontology.catalog import table_filter
from auto_ontology.catalog.normalize import normalize_columns, normalize_tables

if TYPE_CHECKING:  # pragma: no cover - typing only
    from auto_ontology.connectors.base import SQLDatabase


class IncompleteCatalogExtractionError(RuntimeError):
    """Raised when the inventory is not safe to reconcile."""


type RelationNames = frozenset[tuple[str, str]]


def is_missing_name(value: object) -> bool:
    """Whether a listed identifier is NULL or blank."""
    return bool(pd.isna(value)) or not str(value).strip()


def _validate_relation_names(
    tables: "pd.DataFrame | None", unreadable: RelationNames
) -> None:
    """Reject relations a listing reported without a schema or table name.

    Reconciliation matches stored relations by name, so an unnamed relation
    makes every stored table it should have matched look dropped. Run before
    the table filter, which would otherwise discard an unnamed row and let the
    rest of the listing pass as complete.
    """
    listed: list[tuple[object, object]] = []
    if tables is not None and not tables.empty:
        if not {"table_schema", "table_name"} <= set(tables.columns):
            raise IncompleteCatalogExtractionError(
                "Catalog extraction listed relations without schema and table names."
            )
        listed = list(zip(tables["table_schema"], tables["table_name"]))
    if any(
        is_missing_name(schema) or is_missing_name(name)
        for schema, name in [*listed, *unreadable]
    ):
        raise IncompleteCatalogExtractionError(
            "Catalog extraction listed a relation without a schema or table name."
        )


def _relation_keys(frame: "pd.DataFrame | None") -> set[tuple[str, str]]:
    if frame is None or frame.empty:
        return set()
    keys: set[tuple[str, str]] = set()
    for _, row in frame.iterrows():
        raw_schema = row.get("table_schema")
        raw_table = row.get("table_name")
        schema = "" if pd.isna(raw_schema) else str(raw_schema)
        table = "" if pd.isna(raw_table) else str(raw_table)
        if table:
            keys.add((schema, table))
    return keys


def _validate_relation_column_coverage(
    tables: "pd.DataFrame | None", columns: "pd.DataFrame | None"
) -> None:
    """Reject a filtered table listing without complete column coverage.

    A connector must not silently omit an in-scope relation from both frames
    after a read failure. This backstop only sees the inventory it receives,
    so a relation omitted from both frames would look like a confirmed drop.
    """
    listed = _relation_keys(tables)
    if not listed:
        return
    described = _relation_keys(columns)
    missing = sorted(listed - described)
    if not missing:
        return
    preview = ", ".join(
        f"{schema + '.' if schema else ''}{table}" for schema, table in missing[:10]
    )
    suffix = "" if len(missing) <= 10 else f" (+{len(missing) - 10} more)"
    raise IncompleteCatalogExtractionError(
        f"Catalog extraction listed {len(listed)} relation(s), but "
        f"{len(missing)} had no described columns: {preview}{suffix}"
    )


def create_dataframe(
    connector: "SQLDatabase",
) -> tuple[
    pd.DataFrame | None,
    pd.DataFrame | None,
    pd.DataFrame | None,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    RelationNames,
]:
    """Extract raw schema DataFrames from any SQLDatabase connector.

    The connector's optional ``table_filter`` (set from the connection's
    allow/deny regexes, see :mod:`auto_ontology.catalog.table_filter`) is applied
    here, before column-coverage validation — this is the single point every
    connector's relations pass through, so the filter behaves identically for
    all of them.
    """
    tables = connector.get_tables()
    columns = connector.get_columns()
    views = connector.get_views()
    queries = connector.get_queries()
    pks = connector.get_pks()
    fks = connector.get_fks()
    listed_unreadable = connector.get_unreadable_relations()
    _validate_relation_names(tables, listed_unreadable)
    scope = getattr(connector, "table_filter", None) or table_filter.TableFilter()
    tables, columns, views = table_filter.apply(tables, columns, views, scope)
    _validate_relation_column_coverage(tables, columns)
    unreadable = frozenset(
        (schema, name) for schema, name in listed_unreadable if scope.keep(name)
    )
    return tables, columns, views, queries, pks, fks, unreadable


def data_for_populate_tabular(connector: "SQLDatabase") -> dict[str, Any]:
    """Build the ``data`` dict ``populate_tabular_data()`` expects."""
    tables, columns, views, queries, pks, fks, unreadable = create_dataframe(connector)
    # Check before normalization, which supplies an empty frame even when
    # there was no response. Every relation frame must confirm an empty scope.
    confirmed_empty = not unreadable and all(
        isinstance(frame, pd.DataFrame) and frame.empty
        for frame in (tables, columns, views)
    )
    tables = normalize_tables(tables)
    columns = normalize_columns(columns)
    data = {
        "database_name": connector.database_name,
        "tables": tables,
        "columns": columns,
        "views": views,
        "pks": pks,
        "fks": fks,
        "queries": queries,
        "confirmed_empty": confirmed_empty,
        "unreadable_tables": unreadable,
    }
    return data


def extract_tabular_db_data(connector: "SQLDatabase | None" = None) -> dict[str, Any]:
    """Step 1 — pull schema entities from the relational DB into a data dict.

    Returns the catalog frames, their source name, and whether the extract
    verified an empty scope, or ``{}`` when *connector* is ``None``.
    """
    if connector is None:
        return {}
    return data_for_populate_tabular(connector)
