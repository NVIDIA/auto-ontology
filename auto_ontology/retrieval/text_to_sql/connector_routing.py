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

from typing import Iterable

import sqlglot
from sqlglot import exp

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.connectors.bigquery import wildcard_for
from auto_ontology.connectors.registry import ConnectorSnapshot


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
    *,
    allow_single_fallback: bool = True,
) -> SQLDatabase | None:
    """Return the connector that owns every relevant table.

    A single connector is unambiguous even when legacy table metadata lacks a
    ``database_name`` — unless *allow_single_fallback* is ``False`` because
    other configured connectors failed to load. With multiple connectors,
    missing, unknown, or mixed database names are rejected instead of silently
    executing on the first configured database.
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

    if len(connectors) == 1 and allow_single_fallback:
        return connectors[0]

    raise ValueError(
        "Relevant tables do not identify a database and multiple connectors "
        "are configured; set target_db before executing SQL."
    )


def resolve_connector_for_sql(
    tables: Iterable[dict],
    connectors: list[SQLDatabase],
    sql: str | None,
    *,
    allow_single_fallback: bool = True,
    unavailable_connectors: Iterable[str] = (),
) -> SQLDatabase | None:
    """The connector *sql* runs on, or None when it cannot be told.

    Like :func:`resolve_connector_from_tables`, but never raises: when *tables*
    span databases, the one holding every table *sql* reads decides. A name
    two of them hold (every SQLite file's schema is ``main``) is not guessed
    at; :func:`databases_for_sql` lists them so the caller can ask.
    """
    tables = [t for t in tables or [] if isinstance(t, dict)]
    try:
        return resolve_connector_from_tables(
            tables, connectors, allow_single_fallback=allow_single_fallback
        )
    except ValueError:
        if not sql:
            return None
    candidates = databases_for_sql(tables, connectors, sql)
    if len(candidates) != 1:
        return None
    return _connector_named(
        candidates[0],
        connectors,
        unavailable_connectors=unavailable_connectors,
    )


def _connector_named(
    database_name: str,
    connectors: list[SQLDatabase],
    *,
    unavailable_connectors: Iterable[str] = (),
) -> SQLDatabase | None:
    """The connector for *database_name*, matched exactly, then ignoring case.

    Never substitutes a case-folded loaded connector when *database_name*
    matches a pending/unavailable connector in the snapshot.
    """
    return ConnectorSnapshot(tuple(connectors), tuple(unavailable_connectors)).resolve(
        database_name
    )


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
        derived = {cte.alias_or_name.lower() for cte in statement.find_all(exp.CTE)}
        return [
            ((table.db or "").lower() or None, table.name.lower())
            for table in statement.find_all(exp.Table)
            if table.name and table.name.lower() not in derived
        ]
    return None


__all__ = [
    "databases_for_sql",
    "resolve_connector_for_sql",
    "resolve_connector_from_tables",
    "resolve_target_database_name",
    "wildcard_for",
]
