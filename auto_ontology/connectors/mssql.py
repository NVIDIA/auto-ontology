# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL Server connector backed by pyodbc and Microsoft ODBC Driver 18."""

from __future__ import annotations

import math
import struct
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import unquote, urlparse

import pandas as pd

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors._odbc import DEFAULT_DRIVER, odbc_value, sqlstate
from auto_ontology.connectors.base import SQLDatabase, StatementTimeout

_PING_TIMEOUT_S = 30
_MAX_LOGIN_TIMEOUT_S = 15
_ODBC_TIMEOUT_STATES = frozenset({"HYT00", "HYT01"})

# SQL Server ODBC SQL type codes that pyodbc does not decode natively.
# pyodbc 5.5+ decodes sql_variant (-150) natively through its underlying type.
_SQL_SS_UDT = -151  # geography, geometry, hierarchyid
_SQL_SS_TIMESTAMPOFFSET = -155


def _decode_datetimeoffset(raw: bytes) -> datetime | str:
    """Decode Microsoft ODBC Driver's 20-byte ``SQL_SS_TIMESTAMPOFFSET_STRUCT``."""
    if len(raw) != 20:
        return f"0x{raw.hex()}"
    year, month, day, hour, minute, second, fraction, tz_hour, tz_minute = (
        struct.unpack("<h5HI2h", raw)
    )
    return datetime(
        year,
        month,
        day,
        hour,
        minute,
        second,
        fraction // 1000,
        tzinfo=timezone(timedelta(hours=tz_hour, minutes=tz_minute)),
    )


def _decode_opaque_odbc_bytes(raw: bytes) -> str:
    """Render opaque SQL Server binary types (UDT) as hex."""
    return f"0x{raw.hex()}"


def _register_output_converters(connection: Any) -> None:
    """Register converters for SQL Server types pyodbc cannot read natively."""
    connection.add_output_converter(_SQL_SS_TIMESTAMPOFFSET, _decode_datetimeoffset)
    connection.add_output_converter(_SQL_SS_UDT, _decode_opaque_odbc_bytes)


def _import_pyodbc() -> Any:
    """Load the optional ODBC binding when a SQL Server connection is used."""
    try:
        import pyodbc
    except ImportError as exc:
        raise ImportError(
            "The SQL Server ODBC connector needs pyodbc and Microsoft's ODBC "
            "Driver 18 for SQL Server: install the 'mssql-odbc' extra and the "
            "msodbcsql18 system package"
        ) from exc
    return pyodbc


def _odbc_connection_string(settings: dict[str, Any]) -> str:
    """Build a TLS-enforcing SQL-authenticated ODBC connection string."""
    server = f"tcp:{settings['server']},{settings['port']}"
    parts = [
        f"Driver={odbc_value(DEFAULT_DRIVER)}",
        f"Server={odbc_value(server)}",
        f"Database={odbc_value(str(settings['database']))}",
        f"UID={odbc_value(str(settings['user']))}",
        f"PWD={odbc_value(str(settings['password']))}",
        "Encrypt=yes",
        "TrustServerCertificate=no",
        "ApplicationIntent=ReadOnly",
    ]
    return ";".join(parts) + ";"


def _parse_connection_string(connection_string: str) -> dict[str, Any]:
    """Read the SQL authentication and destination fields from a SQL Server URL."""
    parsed = urlparse(connection_string)
    if parsed.scheme not in {
        "mssql",
        "sqlserver",
        "mssql+pyodbc",
        "sqlserver+pyodbc",
        "mssql+pymssql",
        "sqlserver+pymssql",
    }:
        raise ValueError("Invalid SQL Server connection string scheme")
    if not parsed.hostname:
        raise ValueError("SQL Server connection string is missing a host")

    database = unquote(parsed.path.lstrip("/"))
    if not database:
        raise ValueError("SQL Server connection string is missing a database")
    try:
        parsed_port = parsed.port
    except ValueError as exc:
        raise ValueError("SQL Server connection string has an invalid port") from exc
    if parsed_port is None:
        port = 1433
    elif parsed_port == 0:
        raise ValueError("SQL Server connection string has an invalid port")
    else:
        port = parsed_port

    return {
        "server": unquote(parsed.hostname),
        "port": port,
        "user": unquote(parsed.username or ""),
        "password": unquote(parsed.password or ""),
        "database": database,
    }


class MSSQLDatabase(SQLDatabase):
    """Concrete :class:`SQLDatabase` backed by Microsoft ODBC Driver 18.

    Connection URLs use the form::

        mssql://USER:PASSWORD@HOST:1433/DBNAME
        mssql+pyodbc://USER:PASSWORD@HOST:1433/DBNAME

    URL components must percent-encode reserved characters in credentials and
    database names. Connections request read-only intent and are opened per
    operation, so a connector instance holds no server session between calls.
    """

    supports_statement_timeout = True
    requires_bound_catalog = True

    def __init__(self, connection_string: str) -> None:
        self._connect_kwargs = _parse_connection_string(connection_string)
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

    def execute(
        self,
        sql: str,
        parameters: Optional[list] = None,
        *,
        timeout_s: float | None = None,
    ) -> pd.DataFrame:
        """Run a statement with an optional timeout and ``?`` parameters.

        When *timeout_s* is ``None`` (catalog introspection during ingestion),
        login stays capped at ``_MAX_LOGIN_TIMEOUT_S`` while the statement runs
        without a per-query timeout so large or slow catalogs do not fail.
        """
        pyodbc = _import_pyodbc()
        started = time.monotonic()
        if timeout_s is not None and timeout_s <= 0:
            raise StatementTimeout.since(timeout_s, started)

        def remaining_seconds() -> int:
            assert timeout_s is not None
            remaining_s = timeout_s - (time.monotonic() - started)
            if remaining_s <= 0:
                raise StatementTimeout.since(timeout_s, started)
            return math.ceil(remaining_s)

        login_timeout = (
            _MAX_LOGIN_TIMEOUT_S
            if timeout_s is None
            else min(_MAX_LOGIN_TIMEOUT_S, remaining_seconds())
        )

        connection = None
        try:
            try:
                connection = pyodbc.connect(
                    _odbc_connection_string(self._connect_kwargs),
                    autocommit=True,
                    timeout=login_timeout,
                )
                _register_output_converters(connection)
            except pyodbc.Error as exc:
                if sqlstate(exc) in _ODBC_TIMEOUT_STATES:
                    raise StatementTimeout(
                        _MAX_LOGIN_TIMEOUT_S if timeout_s is None else timeout_s,
                        "Timed out opening the SQL Server connection.",
                        elapsed_s=time.monotonic() - started,
                    ) from exc
                raise

            try:
                # pyodbc applies this setting to each new statement handle; 0 disables it.
                connection.timeout = 0 if timeout_s is None else remaining_seconds()
                cursor = connection.cursor()
                try:
                    if parameters:
                        cursor.execute(sql, tuple(parameters))
                    else:
                        cursor.execute(sql)
                    if cursor.description is None:
                        return pd.DataFrame()
                    columns = [str(column[0]) for column in cursor.description]
                    # Iterate instead of fetchall() to avoid materializing a
                    # second driver-side list before building the DataFrame.
                    rows = [tuple(row) for row in cursor]
                    return pd.DataFrame(rows, columns=columns)
                finally:
                    cursor.close()
            except pyodbc.Error as exc:
                if sqlstate(exc) in _ODBC_TIMEOUT_STATES:
                    raise StatementTimeout.since(
                        0.0 if timeout_s is None else timeout_s, started
                    ) from exc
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
        """Read full view definitions from the catalog, subject to login visibility."""
        return self.execute(
            """
            SELECT
                s.name AS table_schema,
                v.name AS table_name,
                m.definition AS view_definition
            FROM sys.views AS v
            JOIN sys.schemas AS s ON s.schema_id = v.schema_id
            LEFT JOIN sys.sql_modules AS m ON m.object_id = v.object_id
            WHERE s.name NOT IN ('INFORMATION_SCHEMA', 'sys')
              AND v.is_ms_shipped = 0
            ORDER BY s.name, v.name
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
        result = self.execute("SELECT DB_NAME()", timeout_s=_PING_TIMEOUT_S)
        if (
            result.empty
            or str(result.iloc[0, 0]).casefold() != self._database_name.casefold()
        ):
            raise RuntimeError("SQL Server did not select the requested database")
        self._bound_catalog = str(result.iloc[0, 0])

    def close(self) -> None:
        """No-op because each operation owns and closes its connection."""
