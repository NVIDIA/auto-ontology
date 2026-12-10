# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL Server connector backed by pymssql."""

from __future__ import annotations

import logging
import math
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator, Optional
from urllib.parse import unquote, urlparse

import pandas as pd
import pymssql

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.base import SQLDatabase, StatementTimeout

logger = logging.getLogger(__name__)

# pymssql sets DB-Library query/login timeouts through process-global state.
# Keep every connection setup and operation using this module serialized so one
# statement cannot change another statement's timeout. Reset DB-Library to its
# uncapped value before releasing the lock. Every operation uses a finite
# budget so a stalled connection cannot indefinitely queue other callers.
_MSSQL_OPERATION_LOCK = threading.RLock()
_DEFAULT_OPERATION_TIMEOUT_S = 30
_MAX_LOGIN_TIMEOUT_S = 15
_ODBC_TIMEOUT_STATES = frozenset({"HYT00", "HYT01"})


def _odbc_value(value: str) -> str:
    """Brace-quote an ODBC value so delimiters cannot change its meaning."""
    return "{" + value.replace("}", "}}") + "}"


def _import_pyodbc() -> Any:
    """Load the optional ODBC binding only when an ODBC URL is used."""
    try:
        import pyodbc
    except ImportError as exc:
        raise ImportError(
            "The SQL Server ODBC connector needs pyodbc and Microsoft's ODBC "
            "Driver 18 for SQL Server: install the 'mssql-odbc' extra and the "
            "msodbcsql18 system package"
        ) from exc
    return pyodbc


def _sqlstate(error: BaseException) -> str | None:
    args = getattr(error, "args", ())
    return args[0] if args and isinstance(args[0], str) else None


def _odbc_connection_string(settings: dict[str, Any]) -> str:
    """Build a TLS-enforcing SQL-authenticated ODBC connection string."""
    server = f"tcp:{settings['server']},{settings['port']}"
    parts = [
        "Driver={ODBC Driver 18 for SQL Server}",
        f"Server={_odbc_value(server)}",
        f"Database={_odbc_value(str(settings['database']))}",
        f"UID={_odbc_value(str(settings['user']))}",
        f"PWD={_odbc_value(str(settings['password']))}",
        "Encrypt=yes",
        "TrustServerCertificate=no",
        "ApplicationIntent=ReadOnly",
    ]
    return ";".join(parts) + ";"


def _parse_connection_string(connection_string: str) -> dict[str, Any]:
    """Read the SQL authentication and destination fields from a SQL Server URL."""
    parsed = urlparse(connection_string)
    scheme, _, driver = parsed.scheme.lower().partition("+")
    if scheme not in {"mssql", "sqlserver"} or driver not in {
        "",
        "pymssql",
        "pyodbc",
    }:
        raise ValueError("Invalid SQL Server connection string scheme")
    if not parsed.hostname:
        raise ValueError("SQL Server connection string is missing a host")

    database = unquote(parsed.path.lstrip("/"))
    if not database:
        raise ValueError("SQL Server connection string is missing a database")
    try:
        port = parsed.port or 1433
    except ValueError as exc:
        raise ValueError("SQL Server connection string has an invalid port") from exc

    return {
        "server": unquote(parsed.hostname),
        "port": port,
        "user": unquote(parsed.username or ""),
        "password": unquote(parsed.password or ""),
        "database": database,
    }


class MSSQLDatabase(SQLDatabase):
    """Concrete :class:`SQLDatabase` backed by FreeTDS or optional ODBC.

    Connection URLs use the form::

        mssql://USER:PASSWORD@HOST:1433/DBNAME
        mssql+pyodbc://USER:PASSWORD@HOST:1433/DBNAME

    URL components must percent-encode reserved characters in credentials and
    database names. Connections request read-only intent and are opened per
    operation, so a connector instance holds no server session between calls.
    """

    supports_statement_timeout = True

    def __init__(self, connection_string: str) -> None:
        self._connect_kwargs = _parse_connection_string(connection_string)
        self._use_odbc = urlparse(connection_string).scheme.endswith("+pyodbc")
        self._database_name = str(self._connect_kwargs["database"])
        self._bound_catalog = self._database_name
        # Fail early on unreachable hosts and make sure the named database is
        # actually selected, without including credentials in the exception.
        self.ping()

    @property
    def dialect(self) -> str:
        """Return sqlglot's SQL Server dialect name."""
        return "tsql"

    @property
    def database_name(self) -> str:
        return self._database_name

    @property
    def bound_catalog(self) -> str:
        return self._bound_catalog

    @contextmanager
    def _connection(
        self, timeout_s: float | None = None
    ) -> Iterator[pymssql.Connection]:
        """Own one globally serialized DB-Library timeout scope."""
        budget_s = _DEFAULT_OPERATION_TIMEOUT_S if timeout_s is None else timeout_s
        started = time.monotonic()
        if not _MSSQL_OPERATION_LOCK.acquire(timeout=max(0, budget_s)):
            raise StatementTimeout(
                budget_s,
                f"SQL Server was busy for the {budget_s:g}s operation timeout.",
                elapsed_s=time.monotonic() - started,
            )

        def remaining_driver_seconds() -> int:
            elapsed_s = time.monotonic() - started
            if elapsed_s >= budget_s:
                raise StatementTimeout(
                    budget_s,
                    "SQL Server operation timed out before the statement started.",
                    elapsed_s=elapsed_s,
                )
            return math.ceil(budget_s - elapsed_s)

        connection = None
        try:
            connect_timeout = remaining_driver_seconds()
            connection = pymssql.connect(
                **self._connect_kwargs,
                autocommit=True,
                read_only=True,
                login_timeout=min(_MAX_LOGIN_TIMEOUT_S, connect_timeout),
                timeout=connect_timeout,
                encryption="require",
            )
            try:
                connection._conn.query_timeout = remaining_driver_seconds()
                yield connection
            finally:
                try:
                    connection._conn.query_timeout = 0
                except Exception:
                    logger.warning(
                        "Failed to reset the process-wide SQL Server query timeout",
                        exc_info=True,
                    )
                connection.close()
        except pymssql.Error as exc:
            if _is_driver_timeout(exc):
                if connection is None:
                    raise StatementTimeout(
                        budget_s,
                        "Timed out opening the SQL Server connection.",
                        elapsed_s=time.monotonic() - started,
                    ) from exc
                raise StatementTimeout.since(budget_s, started) from exc
            raise
        finally:
            _MSSQL_OPERATION_LOCK.release()

    def execute(
        self,
        sql: str,
        parameters: Optional[list] = None,
        *,
        timeout_s: float | None = None,
    ) -> pd.DataFrame:
        """Run *sql* and return its result as a DataFrame.

        Use `%s` placeholders with `pymssql` and `?` with `pyodbc`.
        """
        if self._use_odbc:
            return self._execute_odbc(sql, parameters, timeout_s=timeout_s)

        with self._connection(timeout_s) as connection:
            cursor = connection.cursor(as_dict=False)
            try:
                cursor.execute(
                    sql, tuple(parameters) if parameters is not None else None
                )
                if cursor.description is None:
                    return pd.DataFrame()
                return pd.DataFrame(
                    cursor.fetchall(), columns=[d[0] for d in cursor.description]
                )
            finally:
                cursor.close()

    def _execute_odbc(
        self,
        sql: str,
        parameters: Optional[list],
        *,
        timeout_s: float | None,
    ) -> pd.DataFrame:
        """Run one statement with a per-connection ODBC timeout."""
        pyodbc = _import_pyodbc()
        budget_s = _DEFAULT_OPERATION_TIMEOUT_S if timeout_s is None else timeout_s
        started = time.monotonic()
        if budget_s <= 0:
            raise StatementTimeout.since(budget_s, started)

        def remaining_seconds() -> int:
            remaining_s = budget_s - (time.monotonic() - started)
            if remaining_s <= 0:
                raise StatementTimeout.since(budget_s, started)
            return math.ceil(remaining_s)

        connection = None
        try:
            try:
                connection = pyodbc.connect(
                    _odbc_connection_string(self._connect_kwargs),
                    autocommit=True,
                    timeout=min(_MAX_LOGIN_TIMEOUT_S, remaining_seconds()),
                )
            except pyodbc.Error as exc:
                if _sqlstate(exc) in _ODBC_TIMEOUT_STATES:
                    raise StatementTimeout(
                        budget_s,
                        "Timed out opening the SQL Server connection.",
                        elapsed_s=time.monotonic() - started,
                    ) from exc
                raise

            try:
                # pyodbc applies this setting to each new statement handle.
                connection.timeout = remaining_seconds()
                cursor = connection.cursor()
                try:
                    if parameters:
                        cursor.execute(sql, tuple(parameters))
                    else:
                        cursor.execute(sql)
                    if cursor.description is None:
                        return pd.DataFrame()
                    columns = [str(column[0]) for column in cursor.description]
                    rows = [tuple(row) for row in cursor.fetchall()]
                    return pd.DataFrame(rows, columns=columns)
                finally:
                    cursor.close()
            except pyodbc.Error as exc:
                if _sqlstate(exc) in _ODBC_TIMEOUT_STATES:
                    raise StatementTimeout.since(budget_s, started) from exc
                raise
        finally:
            if connection is not None:
                connection.close()

    def get_tables(self) -> pd.DataFrame:
        """Return visible base tables and views."""
        view_type = TableTypes.VIEW
        base_table_type = TableTypes.BASE_TABLE
        return self.execute(
            f"""
            SELECT
                TABLE_SCHEMA AS table_schema,
                TABLE_NAME AS table_name,
                CASE TABLE_TYPE
                    WHEN 'VIEW' THEN '{view_type}'
                    ELSE '{base_table_type}'
                END AS table_type
            FROM INFORMATION_SCHEMA.TABLES
            WHERE TABLE_TYPE IN ('BASE TABLE', 'VIEW')
            ORDER BY TABLE_SCHEMA, TABLE_NAME
            """
        )

    def get_columns(self) -> pd.DataFrame:
        """Return visible columns with boolean nullability and ordinal order."""
        return self.execute(
            """
            SELECT
                TABLE_SCHEMA AS table_schema,
                TABLE_NAME AS table_name,
                COLUMN_NAME AS column_name,
                DATA_TYPE AS data_type,
                CAST(CASE WHEN IS_NULLABLE = 'YES' THEN 1 ELSE 0 END AS BIT)
                    AS is_nullable,
                ORDINAL_POSITION AS ordinal_position
            FROM INFORMATION_SCHEMA.COLUMNS
            ORDER BY TABLE_SCHEMA, TABLE_NAME, ORDINAL_POSITION
            """
        )

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """SQL Server query history requires elevated permissions; omit it."""
        return pd.DataFrame(columns=["end_time", "query_text"])

    def get_views(self) -> pd.DataFrame:
        """Return view definitions that the current login can see."""
        return self.execute(
            """
            SELECT
                TABLE_SCHEMA AS table_schema,
                TABLE_NAME AS table_name,
                VIEW_DEFINITION AS view_definition
            FROM INFORMATION_SCHEMA.VIEWS
            ORDER BY TABLE_SCHEMA, TABLE_NAME
            """
        )

    def get_pks(self) -> pd.DataFrame:
        """Return primary-key columns in key order."""
        return self.execute(
            """
            SELECT
                kcu.TABLE_SCHEMA AS table_schema,
                kcu.TABLE_NAME AS table_name,
                kcu.COLUMN_NAME AS column_name,
                kcu.ORDINAL_POSITION AS ordinal_position
            FROM INFORMATION_SCHEMA.TABLE_CONSTRAINTS AS tc
            JOIN INFORMATION_SCHEMA.KEY_COLUMN_USAGE AS kcu
              ON tc.CONSTRAINT_CATALOG = kcu.CONSTRAINT_CATALOG
             AND tc.CONSTRAINT_SCHEMA = kcu.CONSTRAINT_SCHEMA
             AND tc.CONSTRAINT_NAME = kcu.CONSTRAINT_NAME
             AND tc.TABLE_SCHEMA = kcu.TABLE_SCHEMA
             AND tc.TABLE_NAME = kcu.TABLE_NAME
            WHERE tc.CONSTRAINT_TYPE = 'PRIMARY KEY'
            ORDER BY kcu.TABLE_SCHEMA, kcu.TABLE_NAME, kcu.ORDINAL_POSITION
            """
        )

    def get_fks(self) -> pd.DataFrame:
        """Return foreign-key columns, including references to unique indexes."""
        return self.execute(
            """
            SELECT
                source_schema.name AS table_schema,
                source_table.name AS table_name,
                source_column.name AS column_name,
                target_schema.name AS referenced_schema,
                target_table.name AS referenced_table,
                target_column.name AS referenced_column
            FROM sys.foreign_key_columns AS fk
            JOIN sys.tables AS source_table
              ON fk.parent_object_id = source_table.object_id
            JOIN sys.schemas AS source_schema
              ON source_table.schema_id = source_schema.schema_id
            JOIN sys.columns AS source_column
              ON fk.parent_object_id = source_column.object_id
             AND fk.parent_column_id = source_column.column_id
            JOIN sys.tables AS target_table
              ON fk.referenced_object_id = target_table.object_id
            JOIN sys.schemas AS target_schema
              ON target_table.schema_id = target_schema.schema_id
            JOIN sys.columns AS target_column
              ON fk.referenced_object_id = target_column.object_id
             AND fk.referenced_column_id = target_column.column_id
            ORDER BY source_schema.name, source_table.name,
                     fk.constraint_object_id, fk.constraint_column_id
            """
        )

    def ping(self) -> None:
        """Verify the connection and selected database."""
        if self._use_odbc:
            result = self._execute_odbc("SELECT DB_NAME()", None, timeout_s=None)
            if (
                result.empty
                or str(result.iloc[0, 0]).casefold() != self._database_name.casefold()
            ):
                raise RuntimeError("SQL Server did not select the requested database")
            self._bound_catalog = str(result.iloc[0, 0])
            return

        with self._connection() as connection:
            cursor = connection.cursor()
            try:
                cursor.execute("SELECT DB_NAME()")
                row = cursor.fetchone()
                if not row or str(row[0]).casefold() != self._database_name.casefold():
                    raise RuntimeError(
                        "SQL Server did not select the requested database"
                    )
                self._bound_catalog = str(row[0])
            finally:
                cursor.close()

    def close(self) -> None:
        """No-op because each operation owns and closes its connection."""


def _is_driver_timeout(exc: pymssql.Error) -> bool:
    """Recognize FreeTDS timeout errors without masking other failures."""
    message = str(exc).casefold()
    return "timeout" in message or "timed out" in message
