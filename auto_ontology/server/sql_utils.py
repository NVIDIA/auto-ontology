# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared SQL validation helpers used by both CustomAnalysis and SqlAttribute DALs."""

from __future__ import annotations

from typing import Any

from auto_ontology.catalog.parsers.unresolved_columns import find_unresolved_columns
from auto_ontology.catalog.sql_parse import parse_query_single

from auto_ontology.connectors import get_connectors
from auto_ontology.connectors.registry import ConnectorSnapshot
from auto_ontology.dal.datasources import fetch_schema_ids_for_database
from auto_ontology.retrieval.data_access.graph_schemas import (
    fetch_all_schema_ids,
    get_schemas_by_ids,
)

# sqlglot's default dialect is the generic ANSI parser, so try it before
# falling back to postgres.
_DEFAULT_DIALECTS = ["", "postgres"]


class SqlParseError(Exception):
    """SQL could not be parsed or resolved against the catalog."""


def get_dialects(
    database_name: str | None = None, *, snapshot: ConnectorSnapshot | None = None
) -> list[str]:
    """Return SQL dialects from active connectors.

    When *database_name* is given, only the connector whose
    ``database_name`` matches is considered. Falls back to the generic
    parser when no connector supplies a usable dialect, which is the case
    for a database whose connection has not been configured yet.

    Connector dialects are passed through as-is: every connector is
    required to report a sqlglot-compatible name (see
    ``CONNECTOR_REGISTRY``), which the parser tries in turn.
    """
    connectors = snapshot.loaded if snapshot is not None else get_connectors()
    if database_name is not None:
        connectors = [
            c for c in connectors if getattr(c, "database_name", None) == database_name
        ]
    dialects = [c.dialect for c in connectors]
    if not dialects:
        return list(_DEFAULT_DIALECTS)
    return dialects


def get_schemas(database_name: str | None = None) -> dict:
    """Return catalog snapshot for ``parse_query_single``.

    When *database_name* is given, the catalog is built from only that
    database's schema IDs. This avoids schema-name collisions (e.g. many
    SQLite DBs all using ``main``) that would otherwise merge/overwrite
    each other in the assembled ``all_schemas`` map.
    """
    if database_name is None:
        schemas_ids = fetch_all_schema_ids()
        return get_schemas_by_ids(schemas_ids)

    scoped_ids = fetch_schema_ids_for_database(database_name)
    # An empty ID list means all schemas to the loader. A named empty scope has none.
    return get_schemas_by_ids(scoped_ids) if scoped_ids else {}


def validate_sql(sql: str, dialects: list[str], schemas: dict) -> Any:
    """Parse ``sql`` against the catalog. Returns query_obj or raises.

    Raises :class:`SqlParseError` when the SQL can't be parsed
    (sqlglot syntax / dialect error), doesn't resolve to any
    table known to the catalog, or names a column the catalog shows its
    table does not have. The SQL is never executed.
    """
    try:
        query_obj = parse_query_single(sql=sql, dialects=dialects, schemas=schemas)
    except Exception as exc:
        raise SqlParseError(f"SQL parse error: {exc}") from exc

    if query_obj is None:
        raise SqlParseError(
            "SQL doesn't reference any table known to the catalog. Write a full "
            "query, such as SELECT SUM(amount) FROM sales.orders; a bare "
            "expression names no table. If the table is new, ingest its schema "
            "first.",
        )
    unresolved = find_unresolved_columns(sql, query_obj.dialect_used, schemas)
    if unresolved:
        raise SqlParseError(
            "SQL references columns the catalog does not have: "
            f"{', '.join(unresolved)}. Use the column names of the tables it "
            "reads; if the source schema changed, re-ingest it first.",
        )
    return query_obj
