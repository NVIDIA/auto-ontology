# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connector-routing helpers for the text-to-SQL agents.

Given a list of injected ``SQLDatabase`` connectors and the
``relevant_tables`` carried on ``path_state``, these helpers pick the
connector that owns the tables the SQL was generated against. Used for
prompt-dialect resolution, SQL execution, and (in future) federated-query
detection.
"""

from __future__ import annotations

from typing import Iterable, Iterator

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.connectors.bigquery import wildcard_for


def resolve_target_database_name(
    target_db: str,
    connectors: list[SQLDatabase],
) -> str:
    """Return the configured database name matching *target_db*.

    Matching is exact first and then case-insensitive. Unknown identifiers are
    rejected before they can be used as vector-metadata filters.
    """
    requested = target_db.strip()
    database_names = [
        str(database_name)
        for connector in connectors
        if (database_name := getattr(connector, "database_name", None))
    ]

    if requested in database_names:
        return requested

    casefold_matches = [
        database_name
        for database_name in database_names
        if database_name.casefold() == requested.casefold()
    ]
    if len(casefold_matches) == 1:
        return casefold_matches[0]

    available = ", ".join(sorted(database_names)) or "(none)"
    raise ValueError(
        f"target_db {target_db!r} does not match a configured database name. "
        f"Available databases: {available}."
    )


def resolve_connector_from_tables(
    tables: Iterable[dict],
    connectors: list[SQLDatabase],
) -> SQLDatabase | None:
    """Return the connector that owns every relevant table.

    A single connector is unambiguous even when legacy table metadata lacks a
    ``database_name``. With multiple connectors, missing, unknown, or mixed
    database names are rejected instead of silently executing on the first
    configured database.
    """
    if not connectors:
        return None

    db_to_connector: dict[str, SQLDatabase] = {
        str(getattr(c, "database_name", "")): c
        for c in connectors
        if getattr(c, "database_name", None)
    }

    table_database_names: set[str] = set()
    for table in tables or []:
        if not isinstance(table, dict):
            continue
        database_name = str(table.get("database_name") or "").strip()
        if database_name:
            table_database_names.add(database_name)

    if len(table_database_names) > 1:
        # Picking one arbitrarily would run the statement against the wrong
        # database. `test_rejects_cross_database_tables` has asserted this
        # message since #179; the check itself was never written, so the test
        # failed on main as well.
        raise ValueError(
            "Relevant tables span multiple databases "
            f"({', '.join(sorted(table_database_names))}); "
            "a single statement cannot be routed across them."
        )

    if table_database_names:
        database_name = next(iter(table_database_names))
        connector = db_to_connector.get(database_name)
        if connector is None:
            raise ValueError(
                f"No configured connector matches database {database_name!r}."
            )
        return connector

    if len(connectors) == 1:
        return connectors[0]

    raise ValueError(
        "Relevant tables do not identify a database and multiple connectors "
        "are configured; set target_db before executing SQL."
    )


def resolve_connector_for_sql(
    tables: Iterable[dict],
    connectors: list[SQLDatabase],
    sql: str | None,
) -> SQLDatabase | None:
    """The connector *sql* runs on, or None when it cannot be told.

    Like :func:`resolve_connector_from_tables`, but never raises: when *tables*
    span databases, the one holding every table *sql* reads decides. A name
    two of them hold (every SQLite file's schema is ``main``) is not guessed
    at; :func:`databases_for_sql` lists them so the caller can ask.
    """
    tables = [t for t in tables or [] if isinstance(t, dict)]
    try:
        return resolve_connector_from_tables(tables, connectors)
    except ValueError:
        if not sql:
            return None
    candidates = databases_for_sql(tables, connectors, sql)
    if len(candidates) != 1:
        return None
    return _connector_named(candidates[0], connectors)


def _connector_named(
    database_name: str, connectors: list[SQLDatabase]
) -> SQLDatabase | None:
    """The connector for *database_name*, matched exactly, then ignoring case."""
    try:
        resolved = resolve_target_database_name(database_name, connectors)
    except ValueError:
        return None
    for connector in connectors:
        if getattr(connector, "database_name", None) == resolved:
            return connector
    return None


def databases_for_sql(
    tables: Iterable[dict], connectors: list[SQLDatabase], sql: str
) -> list[str]:
    """The databases among *tables* holding every table *sql* reads."""
    referenced = _referenced_tables(sql, connectors)
    if not referenced:
        return []
    candidates: list[str] | None = None
    for schema, name in referenced:
        names = {name, wildcard_for(name)}
        holders = {
            str(table.get("database_name") or "")
            for table in tables
            if isinstance(table, dict)
            and str(table.get("name") or "").lower() in names
            and (
                schema is None or str(table.get("schema_name") or "").lower() == schema
            )
        }
        holders.discard("")
        candidates = sorted(
            holders if candidates is None else holders.intersection(candidates)
        )
    return candidates or []


# A CTE can read the ones before it, and itself with RECURSIVE. Some databases let
# it read itself without RECURSIVE, or later ones, always or only with RECURSIVE.
# None is a database not known yet, so it can be any of them.
_READS_ITSELF = frozenset({None, "fabric", "oracle", "snowflake", "sqlite", "tsql"})
_READS_LATER = frozenset({None, "clickhouse", "hive", "sqlite", "teradata"})
_READS_LATER_IF_RECURSIVE = frozenset({"bigquery", "postgres"})
# Quotes do not keep the case of a name in these, though SQLGlot assumes they do.
_IGNORES_CASE = frozenset({None, "dremio", "teradata"})


def is_real_table(table: exp.Table, dialect: str | None = None) -> bool:
    """Whether *table* is a table of the database, not a CTE's name or an alias.

    Databases differ in when a name means a CTE. *dialect* says which one to go by;
    without it, only what is a table in all of them counts.

    SQL never qualifies a CTE's name, except for DuckDB's ``recurring.t``: inside
    the recursive CTE ``t``, all its rows so far. A name in a hint, like
    ``/*+ BROADCAST(o) */``, is an alias, and SQLGlot also makes a Table of the
    name of a function declared in WITH.
    """
    if not table.name or table.find_ancestor(exp.Hint, exp.UserDefinedFunction):
        return False
    ctes = _known_ctes(table, dialect)
    if table.args.get("db") or table.args.get("catalog"):
        if dialect not in (None, "duckdb") or table.db.lower() != "recurring":
            return True
        ctes = (cte for cte in ctes if _contains(cte, table))
    name = _folded(table.this, dialect)
    return not any(
        _folded(cte.args["alias"].this, dialect) == name
        for cte in ctes
        if not cte.args.get("scalar")  # a value, which ClickHouse can name in WITH
    )


def _folded(name: exp.Expression, dialect: str | None) -> str:
    """*name* as *dialect* compares it: in some, quotes keep its case."""
    if dialect in _IGNORES_CASE:
        return name.name.lower()
    return normalize_identifiers(name.copy(), dialect=dialect).name


def _known_ctes(table: exp.Table, dialect: str | None) -> Iterator[exp.CTE]:
    """The CTEs that can be read where *table* stands.

    Those of a WITH are known in its query, and to the CTEs after them.
    """
    node: exp.Expression = table
    while node.parent is not None:
        inner, node = node, node.parent
        if not isinstance(node, exp.With):
            clause = node.args.get("with_") or node.args.get("with")
            if clause is not None and clause is not inner:
                yield from clause.expressions
            continue
        if not isinstance(inner, exp.CTE):
            continue  # a function, which Trino can declare in WITH
        recursive = bool(node.args.get("recursive"))
        yield from node.expressions[: inner.index]
        if dialect in _READS_LATER or (
            recursive and dialect in _READS_LATER_IF_RECURSIVE
        ):
            yield from node.expressions[inner.index + 1 :]
        if (recursive or dialect in _READS_ITSELF) and _recurses(inner, table, dialect):
            yield inner


def _recurses(cte: exp.CTE, table: exp.Table, dialect: str | None) -> bool:
    """Whether *table* stands where *cte* can read itself.

    That is any branch of a UNION but the first, which starts the recursion. In
    DuckDB, it is only the last one, and none in a UNION BY NAME.
    """
    body = cte.this.unnest()
    if dialect == "duckdb":
        return (
            isinstance(body, exp.Union)
            and not body.args.get("by_name")
            and _contains(body.expression, table)
        )
    while isinstance(body, exp.SetOperation):
        body = body.this
    return not _contains(body, table)


def _contains(part: exp.Expression, table: exp.Table) -> bool:
    return any(t is table for t in part.find_all(exp.Table))


def _referenced_tables(
    sql: str, connectors: list[SQLDatabase]
) -> list[tuple[str | None, str]] | None:
    """The ``(schema, table)`` pairs *sql* reads, lowercased; None if unparsable.

    Tried in each connector's dialect too: the default one rejects BigQuery's
    backquoted ``project.dataset.table`` and names starting with a digit.
    """
    dialects = [None] + list(
        dict.fromkeys(d for c in connectors if (d := getattr(c, "dialect", None)))
    )
    for dialect in dialects:
        try:
            statement = sqlglot.parse_one(sql, read=dialect)
        except (sqlglot.errors.SqlglotError, ValueError):
            continue
        return [
            ((table.db or "").lower() or None, table.name.lower())
            for table in statement.find_all(exp.Table)
            if is_real_table(table)
        ]
    return None


__all__ = [
    "databases_for_sql",
    "is_real_table",
    "resolve_connector_for_sql",
    "resolve_connector_from_tables",
    "resolve_target_database_name",
    "wildcard_for",
]
