# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hologres sessions use the PostgreSQL wire protocol and autocommit only."""

from __future__ import annotations

import csv
import re
import time
import weakref
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import parse_qs, unquote, urlencode, urlsplit

import pandas as pd
import psycopg
import sqlglot
from sqlglot import exp
from psycopg_pool import ConnectionPool, PoolTimeout

from auto_ontology.connectors.connection_string_factory import hologres_sslmode
from auto_ontology.connectors.hologres_history import read_history
from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.base import SQLDatabase, StatementTimeout


def _version(value: str) -> tuple[int, int]:
    match = re.match(r"^Hologres\s+v?(\d+)\.(\d+)\b", value or "", re.I)
    if not match:
        raise ValueError("Unrecognized Hologres version from hg_version()")
    major, minor = map(int, match.groups())
    if major < 4:
        raise ValueError(
            f"Hologres {major}.{minor} detected, version 4.0 or later required"
        )
    return major, minor


def _settings(url: str) -> dict:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid Hologres host or port") from None
    database = unquote(parsed.path[1:])
    if (
        parsed.scheme != "hologres"
        or not parsed.hostname
        or not parsed.username
        or not parsed.password
        or not database
        or parsed.fragment
        or port == 0
    ):
        raise ValueError("Expected hologres://USER:PASSWORD@HOST:PORT/DATABASE")
    options = parse_qs(parsed.query, keep_blank_values=True)
    if options.keys() - {"sslmode"}:
        raise ValueError("Unsupported Hologres connection option")
    modes = options.get("sslmode", [])
    if len(modes) > 1:
        raise ValueError("Specify Hologres sslmode only once")
    return dict(
        host=parsed.hostname,
        port=port or 80,
        user=unquote(parsed.username),
        password=unquote(parsed.password),
        dbname=database,
        connect_timeout=10,
        application_name="auto-ontology-hologres",
        autocommit=True,
        prepare_threshold=None,
        sslmode=hologres_sslmode(modes[0] if modes else None),
    )


def _configure(conn: psycopg.Connection) -> None:
    conn.execute("SET default_transaction_read_only = on")


def _select(sql: str) -> exp.Query:
    try:
        statements = sqlglot.parse(sql, read="postgres")
    except sqlglot.errors.SqlglotError:
        statements = []
    if len(statements) == 1 and isinstance(tree := statements[0], exp.Query):
        if not tree.find(exp.DML, exp.DDL, exp.Into, exp.Lock) and not any(
            func.name.lower() in {"set_config", "nextval", "setval"}
            for func in tree.find_all(exp.Anonymous)
        ):
            return tree
    raise ValueError("Hologres requires one read-only SELECT")


def _frame(cursor: psycopg.Cursor) -> pd.DataFrame:
    # Build by position so duplicate labels survive. Never coerce nullable bigints
    # through float64, which loses precision before a cast back to integers.
    rows = cursor.fetchall()
    columns = [col.name for col in cursor.description]
    result = pd.DataFrame(rows, columns=columns)
    for i, col in enumerate(cursor.description):
        if (
            col.type_code == psycopg.postgres.types["int8"].oid
            and result.dtypes.iloc[i] == "float64"
        ):
            result.isetitem(i, pd.Series([row[i] for row in rows], dtype=object))
    return result


class HologresSession:
    """Validate the engine before making a connection available to ingestion."""

    supports_read_only = True
    supports_statement_timeout = True

    def __init__(self, connection_string: str) -> None:
        self._pool = ConnectionPool(
            kwargs=_settings(connection_string),
            min_size=1,
            configure=_configure,
            max_size=4,
            max_idle=300,
            max_lifetime=1800,
            timeout=12,
            check=ConnectionPool.check_connection,
            open=True,
        )
        self._finalizer = weakref.finalize(self, self._pool.close)
        try:
            with self._pool.connection() as conn:
                version, self._database_name = conn.execute(
                    "SELECT hg_version(), current_database()"
                ).fetchone()
                self.version = _version(version)
        except Exception as exc:
            self.close()
            if isinstance(exc, psycopg.errors.UndefinedFunction):
                raise ValueError("Hologres hg_version() is unavailable") from None
            if isinstance(exc, psycopg.errors.InsufficientPrivilege):
                raise PermissionError("Permission denied for hg_version()") from None
            if isinstance(exc, (psycopg.Error, PoolTimeout)):
                raise ConnectionError(
                    "Cannot connect to Hologres or read hg_version()"
                ) from None
            raise

    @property
    def database_name(self) -> str:
        return self._database_name

    def execute(
        self,
        sql: str,
        parameters: list | None = None,
        *,
        timeout_s: float | None = None,
        read_only: bool = True,
    ) -> pd.DataFrame:
        # All sessions are read-only, including calls outside agent execution.
        _select(sql)
        return self._query(sql, parameters, timeout_s)

    def _query(
        self,
        sql: str,
        parameters: Sequence[Any] | None = None,
        timeout_s: float | None = None,
    ) -> pd.DataFrame:
        with self._pool.connection() as conn:
            if timeout_s is None:
                return _frame(conn.execute(sql, parameters))
            started = time.monotonic()
            previous = conn.execute("SHOW statement_timeout").fetchone()[0]
            try:
                conn.execute(
                    "SELECT set_config('statement_timeout', %s, false)",
                    (f"{max(1, int(timeout_s * 1000))}ms",),
                )
                return _frame(conn.execute(sql, parameters))
            except psycopg.errors.QueryCanceled:
                raise StatementTimeout.since(timeout_s, started) from None
            finally:
                try:
                    conn.execute(
                        "SELECT set_config('statement_timeout', %s, false)", (previous,)
                    )
                except psycopg.Error:
                    # No session with a caller's timeout can go back to the pool.
                    conn.close()

    def close(self) -> None:
        self._finalizer()


def _partition_names(value: str) -> list[str]:
    value = value.strip()
    if value.startswith("{") and value.endswith("}"):
        value = value[1:-1]
    return next(csv.reader([value], skipinitialspace=True, strict=True))


def _flag(options: dict[str, list[str]], name: str, default: bool) -> bool:
    values = options.pop(name, None)
    if values is None:
        return default
    if len(values) != 1 or values[0].lower() not in {"false", "true"}:
        raise ValueError(f"{name} must be true or false")
    return values[0].lower() == "true"


_SCHEMA_SCOPE = """
    left(n.nspname, 3) <> 'pg_'
    AND n.nspname NOT IN ('information_schema', 'hologres', 'hologres_streaming_mv',
                          'hologres_internal', 'hologres_sys', 'hologres_sample')
    AND has_schema_privilege(n.oid, 'USAGE')
"""


class HologresDatabase(HologresSession, SQLDatabase):
    """Batch catalog reads share one permission and namespace predicate."""

    connector_type = "hologres"

    def __init__(
        self, connection_string: str, schemas: list[str] | None = None
    ) -> None:
        parsed = urlsplit(connection_string)
        options = parse_qs(parsed.query, keep_blank_values=True)
        self.include_query_history = _flag(options, "include_query_history", True)
        self.include_foreign_tables = _flag(options, "include_foreign_tables", False)
        requested = options.pop("schema", None)
        if schemas is not None and requested is not None:
            raise ValueError("Conflicting Hologres schema filters")
        self._schemas = schemas if schemas is not None else requested
        if self._schemas is not None and (
            not self._schemas or not all(s.strip() for s in self._schemas)
        ):
            raise ValueError("Empty Hologres schema filter")
        super().__init__(parsed._replace(query=urlencode(options, doseq=True)).geturl())

    @property
    def dialect(self) -> str:
        return "postgres"

    def ping(self) -> None:
        self._query("SELECT 1")

    def _scoped(self, query: str) -> pd.DataFrame:
        if self._schemas is None:
            return self._query(query.format(scope=_SCHEMA_SCOPE))
        scope = _SCHEMA_SCOPE + " AND n.nspname::text = ANY(%s::text[])"
        return self._query(query.format(scope=scope), (self._schemas,))

    def get_schemas(self) -> list[str]:
        frame = self._scoped(
            "SELECT n.nspname FROM pg_catalog.pg_namespace n WHERE {scope} ORDER BY 1"
        )
        return frame["nspname"].tolist()

    @classmethod
    def ingest_scope_terms(
        cls, connection: Mapping[str, Any], schemas: list[str]
    ) -> list[str]:
        include = str(connection.get("include_foreign_tables", False)).lower() == "true"
        return ["include_foreign_tables=true"] if include else []

    def excluded_relations(self) -> set[tuple[str, str]]:
        if self.include_foreign_tables:
            return set()
        excluded = self._relations(
            "SELECT table_schema,table_name FROM visible", foreign_only=True
        )
        return set(excluded.itertuples(index=False, name=None))

    def _relations(self, query: str, *, foreign_only: bool = False) -> pd.DataFrame:
        kinds = "'r','p','m','v'"
        if foreign_only:
            kinds = "'f'"
        elif self.include_foreign_tables:
            kinds += ",'f'"
        return self._scoped(
            f"""
          WITH visible AS (
            SELECT c.oid AS relid, c.relkind, n.nspname AS table_schema, c.relname AS table_name
            FROM pg_catalog.pg_class c
            JOIN pg_catalog.pg_namespace n ON n.oid=c.relnamespace
            WHERE {{scope}} AND NOT c.relispartition
              AND c.relkind IN ({kinds})
              AND has_table_privilege(c.oid, 'SELECT')
          )
        """
            + query
        )

    def get_tables(self) -> pd.DataFrame:
        return self._relations(f"""
            SELECT table_schema, table_name, CASE
              WHEN dt.dynamic_table_name IS NOT NULL THEN '{TableTypes.DYNAMIC_TABLE}'
              WHEN relkind='v' THEN '{TableTypes.VIEW}'
              WHEN relkind='m' THEN '{TableTypes.MATERIALIZED_VIEW}'
              ELSE '{TableTypes.BASE_TABLE}' END AS table_type,
              obj_description(relid, 'pg_class') AS description
            FROM visible LEFT JOIN (
                SELECT DISTINCT dynamic_table_namespace, dynamic_table_name
                FROM hologres.hg_dynamic_table_properties
            ) dt ON dt.dynamic_table_namespace=table_schema AND dt.dynamic_table_name=table_name
            ORDER BY 1, 2
        """)

    def get_columns(self) -> pd.DataFrame:
        return self._relations("""
            SELECT table_schema, table_name, a.attname AS column_name, a.attnum AS ordinal_position,
                   format_type(a.atttypid, a.atttypmod) AS data_type,
                   NOT a.attnotnull AS is_nullable,
                   col_description(relid, a.attnum) AS description
            FROM visible JOIN pg_catalog.pg_attribute a ON a.attrelid=relid
            WHERE a.attnum>0 AND NOT a.attisdropped ORDER BY 1, 2, a.attnum
        """)

    def get_views(self) -> pd.DataFrame:
        return self._relations("""
            SELECT table_schema, table_name, pg_get_viewdef(relid) AS view_definition
            FROM visible WHERE relkind IN ('v','m') ORDER BY 1, 2
        """)

    def get_pks(self) -> pd.DataFrame:
        return self._relations("""
            SELECT table_schema, table_name, a.attname AS column_name,
                   row_number() OVER (PARTITION BY relid ORDER BY array_position(i.indkey,a.attnum)) AS ordinal_position
            FROM visible JOIN pg_catalog.pg_index i ON i.indrelid=relid
            JOIN pg_catalog.pg_attribute a ON a.attrelid=relid AND a.attnum=ANY(i.indkey)
            WHERE i.indisprimary ORDER BY 1, 2, 4
        """)

    def get_fks(self) -> pd.DataFrame:
        # Hologres doesn't enforce relational foreign keys. Never infer one from names.
        return pd.DataFrame(
            columns=[
                "table_schema",
                "table_name",
                "column_name",
                "referenced_schema",
                "referenced_table",
                "referenced_column",
            ]
        )

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        return read_history(self, hours)

    def get_partition_columns(self) -> pd.DataFrame:
        # int2vector subscripts in the Hologres catalog start at zero.
        frame = self._relations("""
            SELECT v.table_schema, v.table_name, v.relkind,
                   a.attname AS physical, p.property_key, p.property_value
            FROM visible v LEFT JOIN pg_catalog.pg_partitioned_table part ON part.partrelid=v.relid
            LEFT JOIN pg_catalog.pg_attribute a ON a.attrelid=v.relid
                AND a.attnum=part.partattrs[0] AND part.partstrat='l'
            LEFT JOIN hologres.hg_table_properties p ON p.table_namespace=v.table_schema
                AND p.table_name=v.table_name
                AND p.property_key IN ('is_logical_partitioned_table','logical_partition_columns')
            ORDER BY 1, 2
        """)
        rows = []
        for key, group in frame.groupby(["table_schema", "table_name"], sort=False):
            first = group.iloc[0]
            props = dict(zip(group.property_key, group.property_value))
            if (props.get("is_logical_partitioned_table") or "").lower() in {
                "true",
                "t",
            }:
                names = _partition_names(props.get("logical_partition_columns") or "")
                if not names:
                    raise ValueError(
                        f"Missing Hologres logical partition columns for {key}"
                    )
            elif first.relkind == "p":
                if not first.physical:
                    raise ValueError(
                        f"Missing Hologres physical partition column for {key}"
                    )
                names = [first.physical]
            else:
                names = []
            rows.append((*key, names))
        return pd.DataFrame(
            rows, columns=["table_schema", "table_name", "partition_columns"]
        )
