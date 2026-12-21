# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hologres sessions use the PostgreSQL wire protocol and autocommit only."""

from __future__ import annotations

import re
import time
import weakref
from urllib.parse import parse_qsl, unquote, urlsplit

import pandas as pd
import psycopg
import sqlglot
from sqlglot import exp
from psycopg_pool import ConnectionPool, PoolTimeout

from auto_ontology.connectors.base import StatementTimeout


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
    options = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if options.keys() - {"sslmode"}:
        raise ValueError("Unsupported Hologres connection option")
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
        **options,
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
        self, sql: str, parameters=None, timeout_s: float | None = None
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
