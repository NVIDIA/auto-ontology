# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL Server connector backed by pyodbc and Microsoft ODBC Driver 18."""

from __future__ import annotations

import logging
import math
import struct
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import unquote, urlparse

import pandas as pd

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors._odbc import DEFAULT_DRIVER, odbc_value, sqlstate
from auto_ontology.connectors.base import SQLDatabase, StatementTimeout

logger = logging.getLogger(__name__)

_PING_TIMEOUT_S = 30
_MAX_LOGIN_TIMEOUT_S = 15
_ODBC_TIMEOUT_STATES = frozenset({"HYT00", "HYT01"})
_MAX_SQL_IN_PARAMS = 1000

_TABLE_COLUMNS = ["table_schema", "table_name", "table_type"]
_COLUMN_COLUMNS = [
    "table_schema",
    "table_name",
    "column_name",
    "data_type",
    "is_nullable",
    "ordinal_position",
]
_VIEW_COLUMNS = ["table_schema", "table_name", "view_definition"]
_PK_COLUMNS = ["table_schema", "table_name", "column_name", "ordinal_position"]
_FK_COLUMNS = [
    "table_schema",
    "table_name",
    "column_name",
    "referenced_schema",
    "referenced_table",
    "referenced_column",
    "constraint_name",
]


def resolve_schema_allowlist(
    requested: Iterable[str], available: Iterable[str]
) -> frozenset[str]:
    """Map allowlist entries onto visible database schema names, original case kept.

    SQL Server databases may use case-sensitive or case-insensitive collations.
    An exact match selects that schema alone; only an entry with no exact match
    falls back to case-folded matches so hand-typed casing still works.
    """
    available_list = list(available)
    exact = set(available_list)
    resolved: set[str] = set()
    for name in requested:
        if name in exact:
            resolved.add(name)
            continue
        folded = name.casefold()
        matches = {schema for schema in available_list if schema.casefold() == folded}
        if not matches:
            logger.warning(
                "SQL Server schema allowlist entry %r matches no schema", name
            )
        resolved |= matches
    return frozenset(resolved)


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
    try:
        parsed = urlparse(connection_string)
    except ValueError:
        # urlparse error text can quote userinfo, including the password.
        raise ValueError(
            "Invalid SQL Server connection string; percent-encode reserved "
            "characters in credentials and database names"
        ) from None
    if parsed.scheme not in {
        "mssql",
        "sqlserver",
        "mssql+pyodbc",
        "sqlserver+pyodbc",
        "mssql+pymssql",
        "sqlserver+pymssql",
    }:
        raise ValueError("Invalid SQL Server connection string scheme")
    if (
        parsed.netloc.count("@") > 1
        or parsed.params
        or parsed.query
        or parsed.fragment
        or "@" in parsed.path
        or "/" in parsed.path.lstrip("/")
    ):
        raise ValueError(
            "SQL Server connection string has unencoded reserved characters; "
            "percent-encode '@', '/', ';', '?', and '#' in credentials and "
            "database names"
        )
    if not parsed.hostname:
        raise ValueError("SQL Server connection string is missing a host")
    server = unquote(parsed.hostname)
    if any(
        char in "/?#@\\" or char.isspace() or ord(char) < 32 or ord(char) == 127
        for char in server
    ):
        raise ValueError(
            "SQL Server connection string has an invalid host; percent-encode "
            "reserved characters in credentials"
        )

    database = unquote(parsed.path.lstrip("/"))
    if not database:
        raise ValueError("SQL Server connection string is missing a database")
    try:
        parsed_port = parsed.port
    except ValueError:
        # parsed.port's error text quotes the raw port, which can be part of a
        # password when credentials contain unencoded delimiters.
        raise ValueError("SQL Server connection string has an invalid port") from None
    if parsed_port is None:
        port = 1433
    elif parsed_port == 0:
        raise ValueError("SQL Server connection string has an invalid port")
    else:
        port = parsed_port

    return {
        "server": server,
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
    database names. Connections request read-only intent. Only catalog
    extraction shares a session across statements, scoped to its calling thread.
    """

    supports_statement_timeout = True
    requires_bound_catalog = True
    catalog_case_sensitive = True
    identifier_case_sensitive = True

    def __init__(
        self,
        connection_string: str,
        schemas: list[str] | None = None,
    ) -> None:
        self._connect_kwargs = _parse_connection_string(connection_string)
        self._database_name = str(self._connect_kwargs["database"])
        self._bound_catalog = self._database_name
        self._schema_allowlist: tuple[str, ...] = tuple(
            dict.fromkeys(s.strip() for s in (schemas or []) if s and s.strip())
        )
        if self._schema_allowlist:
            logger.info(
                "SQL Server ingestion restricted to schemas: %s",
                list(self._schema_allowlist),
            )
        self._session = threading.local()
        self._schema_lock = threading.Lock()
        self._resolved_schemas: frozenset[str] | None = None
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
    def reuse_connection(self) -> Iterator[None]:
        """Share one lazy ODBC session during this thread's catalog extraction."""
        if hasattr(self._session, "connection"):
            yield
            return
        self._session.connection = None
        try:
            yield
        finally:
            connection = self._session.connection
            del self._session.connection
            if connection is not None:
                connection.close()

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

        reuse = hasattr(self._session, "connection")
        connection = getattr(self._session, "connection", None)
        if reuse:
            # Return the session only on success. After a disconnect or timeout
            # the next call reconnects without replaying the failed statement.
            self._session.connection = None
        try:
            try:
                if connection is None:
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
                        result = pd.DataFrame()
                    else:
                        columns = [str(column[0]) for column in cursor.description]
                        # Float inference rounds nullable BIGINTs above 2**53.
                        # Keep raw values and positional (possibly duplicate) names.
                        result = pd.DataFrame(
                            [tuple(row) for row in cursor],
                            columns=columns,
                            dtype=object,
                        )
                finally:
                    cursor.close()
                if reuse:
                    self._session.connection = connection
                    connection = None
                return result
            except pyodbc.Error as exc:
                if sqlstate(exc) in _ODBC_TIMEOUT_STATES:
                    raise StatementTimeout.since(
                        0.0 if timeout_s is None else timeout_s, started
                    ) from exc
                raise
        finally:
            if connection is not None:
                connection.close()

    def _list_user_schemas(self) -> list[str]:
        """Return visible non-system schema names from ``sys.schemas``."""
        frame = self.execute(
            """
            SELECT name
            FROM sys.schemas
            WHERE name NOT IN ('INFORMATION_SCHEMA', 'sys', 'guest')
              AND schema_id NOT BETWEEN 16384 AND 16399
            ORDER BY name
            """
        )
        if frame.empty:
            return []
        return [str(name) for name in frame.iloc[:, 0].tolist()]

    def get_schemas(self) -> list[str]:
        """List visible schemas for the picker before applying an allowlist."""
        return self._list_user_schemas()

    def _allowed_schemas(self) -> list[str] | None:
        """Resolved allowlist schema names, or ``None`` when unrestricted."""
        if not self._schema_allowlist:
            return None
        with self._schema_lock:
            if self._resolved_schemas is None:
                self._resolved_schemas = resolve_schema_allowlist(
                    self._schema_allowlist, self._list_user_schemas()
                )
            return sorted(self._resolved_schemas)

    @staticmethod
    def _filter_schema_frame(
        frame: pd.DataFrame,
        columns: list[str],
        allowed: list[str],
        *,
        schema_columns: tuple[str, ...] = ("table_schema",),
    ) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame(columns=columns)
        allowed_set = frozenset(allowed)
        mask = pd.Series(True, index=frame.index)
        for col in schema_columns:
            mask &= frame[col].astype(str).isin(allowed_set)
        filtered = frame.loc[mask].reset_index(drop=True)
        if filtered.empty:
            return pd.DataFrame(columns=columns)
        return filtered[columns]

    def get_tables(self) -> pd.DataFrame:
        """Return visible base tables and views."""
        view_type = TableTypes.VIEW
        base_table_type = TableTypes.BASE_TABLE
        allowed = self._allowed_schemas()
        if allowed is not None and not allowed:
            return pd.DataFrame(columns=_TABLE_COLUMNS)
        schema_clause = ""
        params: list[Any] | None = None
        if allowed is not None and len(allowed) <= _MAX_SQL_IN_PARAMS:
            placeholders = ", ".join("?" for _ in allowed)
            schema_clause = f" AND TABLE_SCHEMA IN ({placeholders})"
            params = list(allowed)
        frame = self.execute(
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
              AND TABLE_SCHEMA NOT IN ('INFORMATION_SCHEMA', 'sys'){schema_clause}
            ORDER BY TABLE_SCHEMA, TABLE_NAME
            """,
            params,
        )
        if allowed is not None:
            return self._filter_schema_frame(frame, _TABLE_COLUMNS, allowed)
        return frame

    def get_columns(self) -> pd.DataFrame:
        """Return visible columns with boolean nullability and ordinal order."""
        allowed = self._allowed_schemas()
        if allowed is not None and not allowed:
            return pd.DataFrame(columns=_COLUMN_COLUMNS)
        schema_clause = ""
        params: list[Any] | None = None
        if allowed is not None and len(allowed) <= _MAX_SQL_IN_PARAMS:
            placeholders = ", ".join("?" for _ in allowed)
            schema_clause = f" AND TABLE_SCHEMA IN ({placeholders})"
            params = list(allowed)
        frame = self.execute(
            f"""
            SELECT
                TABLE_SCHEMA AS table_schema,
                TABLE_NAME AS table_name,
                COLUMN_NAME AS column_name,
                DATA_TYPE AS data_type,
                CAST(CASE WHEN IS_NULLABLE = 'YES' THEN 1 ELSE 0 END AS BIT)
                    AS is_nullable,
                ORDINAL_POSITION AS ordinal_position
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA NOT IN ('INFORMATION_SCHEMA', 'sys'){schema_clause}
            ORDER BY TABLE_SCHEMA, TABLE_NAME, ORDINAL_POSITION
            """,
            params,
        )
        if allowed is not None:
            return self._filter_schema_frame(frame, _COLUMN_COLUMNS, allowed)
        return frame

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """SQL Server query history requires elevated permissions; omit it."""
        return pd.DataFrame(columns=["end_time", "query_text"])

    def get_views(self) -> pd.DataFrame:
        """Read full view definitions from the catalog, subject to login visibility."""
        allowed = self._allowed_schemas()
        if allowed is not None and not allowed:
            return pd.DataFrame(columns=_VIEW_COLUMNS)
        schema_clause = ""
        params: list[Any] | None = None
        if allowed is not None and len(allowed) <= _MAX_SQL_IN_PARAMS:
            placeholders = ", ".join("?" for _ in allowed)
            schema_clause = f" AND s.name IN ({placeholders})"
            params = list(allowed)
        frame = self.execute(
            f"""
            SELECT
                s.name AS table_schema,
                v.name AS table_name,
                m.definition AS view_definition
            FROM sys.views AS v
            JOIN sys.schemas AS s ON s.schema_id = v.schema_id
            LEFT JOIN sys.sql_modules AS m ON m.object_id = v.object_id
            WHERE s.name NOT IN ('INFORMATION_SCHEMA', 'sys')
              AND v.is_ms_shipped = 0{schema_clause}
            ORDER BY s.name, v.name
            """,
            params,
        )
        if allowed is not None:
            return self._filter_schema_frame(frame, _VIEW_COLUMNS, allowed)
        return frame

    def get_pks(self) -> pd.DataFrame:
        """Return primary-key columns in key order."""
        allowed = self._allowed_schemas()
        if allowed is not None and not allowed:
            return pd.DataFrame(columns=_PK_COLUMNS)
        schema_clause = ""
        params: list[Any] | None = None
        if allowed is not None and len(allowed) <= _MAX_SQL_IN_PARAMS:
            placeholders = ", ".join("?" for _ in allowed)
            schema_clause = f" AND kcu.TABLE_SCHEMA IN ({placeholders})"
            params = list(allowed)
        frame = self.execute(
            f"""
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
              AND kcu.TABLE_SCHEMA NOT IN ('INFORMATION_SCHEMA', 'sys'){schema_clause}
            ORDER BY kcu.TABLE_SCHEMA, kcu.TABLE_NAME, kcu.ORDINAL_POSITION
            """,
            params,
        )
        if allowed is not None:
            return self._filter_schema_frame(frame, _PK_COLUMNS, allowed)
        return frame

    def get_fks(self) -> pd.DataFrame:
        """Return foreign-key columns, including references to unique indexes."""
        allowed = self._allowed_schemas()
        if allowed is not None and not allowed:
            return pd.DataFrame(columns=_FK_COLUMNS)
        schema_clause = ""
        params: list[Any] | None = None
        if allowed is not None and len(allowed) <= _MAX_SQL_IN_PARAMS:
            placeholders = ", ".join("?" for _ in allowed)
            schema_clause = (
                f" AND source_schema.name IN ({placeholders})"
                f" AND target_schema.name IN ({placeholders})"
            )
            params = list(allowed) + list(allowed)
        frame = self.execute(
            f"""
            SELECT
                source_schema.name AS table_schema,
                source_table.name AS table_name,
                source_column.name AS column_name,
                target_schema.name AS referenced_schema,
                target_table.name AS referenced_table,
                target_column.name AS referenced_column,
                OBJECT_NAME(fk.constraint_object_id) AS constraint_name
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
            WHERE source_schema.name NOT IN ('INFORMATION_SCHEMA', 'sys')
              AND target_schema.name NOT IN ('INFORMATION_SCHEMA', 'sys'){schema_clause}
            ORDER BY source_schema.name, source_table.name,
                     fk.constraint_object_id, fk.constraint_column_id
            """,
            params,
        )
        if allowed is not None:
            return self._filter_schema_frame(
                frame,
                _FK_COLUMNS,
                allowed,
                schema_columns=("table_schema", "referenced_schema"),
            )
        return frame

    def ping(self) -> None:
        """Verify the connection and selected database."""
        # Database identifiers follow the server collation. ComparisonStyle bit
        # 0 indicates case-insensitive comparison. Keep exact matching if unknown.
        result = self.execute(
            "SELECT DB_NAME(), CONVERT(int, SERVERPROPERTY('ComparisonStyle')) & 1, "
            "CASE WHEN N'a' = N'A' THEN 1 ELSE 0 END",
            timeout_s=_PING_TIMEOUT_S,
        )
        if (
            result.empty
            or str(result.iloc[0, 0]).casefold() != self._database_name.casefold()
        ):
            raise RuntimeError("SQL Server did not select the requested database")
        self._bound_catalog = str(result.iloc[0, 0])
        self.catalog_case_sensitive = result.iloc[0, 1] != 1
        # Table and schema identifiers use the database collation, which can
        # differ from the server collation used for database names.
        self.identifier_case_sensitive = result.iloc[0, 2] != 1

    def close(self) -> None:
        """Sessions are closed by the owning operation or extraction context."""
