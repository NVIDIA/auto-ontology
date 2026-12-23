# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared SQL validation helpers used by both CustomAnalysis and SqlAttribute DALs."""

from __future__ import annotations

from typing import Any

from sqlglot import exp
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers

from auto_ontology.catalog.parsers.unresolved_columns import find_unresolved_columns
from auto_ontology.catalog.sql_parse import parse_query_single

from auto_ontology.connectors import get_connectors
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


def get_dialects(database_name: str | None = None) -> list[str]:
    """Return SQL dialects from active connectors.

    When *database_name* is given, only the connector whose
    ``database_name`` matches is considered. Falls back to the generic
    parser when no connector supplies a usable dialect, which is the case
    for a database whose connection has not been configured yet.

    Connector dialects are passed through as-is: every connector is
    required to report a sqlglot-compatible name (see
    ``CONNECTOR_REGISTRY``), which the parser tries in turn.
    """
    connectors = get_connectors()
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
    # The DAL treats an empty ID list as a request for every schema.
    if not scoped_ids:
        return {}
    return get_schemas_by_ids(scoped_ids)


def validate_sql(sql: str, dialects: list[str], schemas: dict) -> Any:
    """Parse ``sql`` against the catalog. Returns query_obj or raises.

    Raises :class:`SqlParseError` when the SQL can't be parsed
    (sqlglot syntax / dialect error), doesn't resolve to any
    table known to the catalog, or names a column the catalog shows its
    table does not have, or explicitly names a catalog that cannot be
    verified against its source. The SQL is never executed.
    """

    def check_catalog(table: exp.Table, schema_name: str) -> None:
        message = f"Cannot verify the source of {exp.table_name(table)}"
        # The binding key is split on dots as schema.table. Extra parts or
        # dots inside either identifier would bind a different table.
        if len(table.parts) != 3 or "." in table.db or "." in table.name:
            raise SqlParseError(message)

        # A snapshot assembled across connections can merge like-named schemas.
        # Never let the last schema owner stand in for an ambiguous source.
        schema = schemas.get(schema_name)
        tables = getattr(schema, "tables_df", None)
        if (
            tables is None
            or "database_name" not in tables
            or not schema.table_exists(table.name)
        ):
            raise SqlParseError(message)
        owner = schema.get_database_name()
        if set(tables["database_name"]) != {owner}:
            raise SqlParseError(message)
        matches = [c for c in get_connectors() if c.database_name == owner]
        if len(matches) != 1:
            raise SqlParseError(message)
        connector = matches[0]

        # BigQuery datasets can each have their own project. The connection
        # name is a routing key, so ask the connector for the dataset owner.
        dialect = connector.dialect
        # Dataset IDs that differ only by case can belong to different projects.
        if dialect == "bigquery" and set(tables["table_schema"]) != {table.db}:
            raise SqlParseError(message)
        # A placeholder avoids a live shard lookup for BigQuery wildcard tables.
        reference = exp.to_table(connector.qualify(table.db, "_"), dialect=dialect)
        # These connectors bind a physical database but emit schema.table.
        if not reference.catalog and dialect in (
            "snowflake",
            "fabric",
            "tsql",
            "postgres",
        ):
            reference.set("catalog", exp.to_identifier(owner, quoted=True))
        if not reference.catalog:
            raise SqlParseError(message)
        expected = normalize_identifiers(reference, dialect=dialect).catalog
        actual = normalize_identifiers(table.copy(), dialect=dialect).catalog
        if actual != expected:
            raise SqlParseError(
                f"{message}. The selected source uses catalog {expected!r}."
            )

    try:
        query_obj = parse_query_single(
            sql=sql, dialects=dialects, schemas=schemas, check_catalog=check_catalog
        )
    except SqlParseError:
        raise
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
