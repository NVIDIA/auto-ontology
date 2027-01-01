# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQLite connector implementing the :class:`~auto_ontology.connectors.base.SQLDatabase` ABC."""

from __future__ import annotations

import logging
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

import pandas as pd
import sqlglot
from sqlglot import exp

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.base import SQLDatabase, StatementTimeout

logger = logging.getLogger(__name__)

# VM instructions between deadline checks while a capped statement runs: often
# enough to stop within milliseconds, rare enough to cost nothing measurable.
_PROGRESS_INTERVAL = 10_000

# SQLite matches identifiers case-insensitively for ASCII letters only, so "Ä"
# and "ä" stay distinct tables; ``str.casefold`` would merge them.
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


#: SQLite storage classes, as the catalog type of a column declared without one.
_STORAGE_CLASS_TYPES = {
    "integer": "INTEGER",
    "real": "REAL",
    "text": "TEXT",
    "blob": "BLOB",
}
#: Non-null values sampled to infer the type of a column declared without one.
_TYPE_SAMPLE_ROWS = 1000


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _fold_identifier(name: str) -> str:
    return name.translate(_ASCII_LOWER)


def _sqlite_path_from_connection_string(connection_string: str) -> Path:
    """Resolve a ``sqlite:///`` URI or bare filesystem path to a ``.sqlite`` file."""
    if connection_string.startswith("sqlite:"):
        parsed = urlparse(connection_string)
        path = unquote(parsed.path)
        if not path:
            raise ValueError(f"Invalid SQLite connection string: {connection_string!r}")
        return Path(path)
    return Path(connection_string)


def _is_busy_timeout_pragma(sql: str) -> bool:
    """Do not mask a caller's read or overwrite their change to busy_timeout."""
    if "busy_timeout" not in sql.lower():
        return False
    try:
        statements = [
            stmt
            for stmt in sqlglot.parse(sql, dialect="sqlite")
            if stmt is not None and not isinstance(stmt, exp.Semicolon)
        ]
    except sqlglot.errors.SqlglotError:
        return False  # Leave SQL errors to SQLite.
    if len(statements) != 1 or not isinstance(statements[0], exp.Pragma):
        return False
    target = statements[0].this
    if isinstance(target, exp.EQ):
        target = target.left
    return target.name.lower() == "busy_timeout"


class SQLiteStatementCompletedLate(StatementTimeout):
    """SQLite finished the statement before the client detected the timeout."""

    def __init__(self, timeout_s: float, result: pd.DataFrame) -> None:
        super().__init__(
            timeout_s,
            f"SQLite statement completed after the {timeout_s:g}s deadline. "
            "Its effects may persist. Check before retrying.",
        )
        self.result = result


class SQLiteDatabase(SQLDatabase):
    """Concrete :class:`SQLDatabase` backed by the stdlib ``sqlite3`` module.

    Parameters
    ----------
    connection_string:
        A SQLite URI or filesystem path, e.g.::

            sqlite:////absolute/path/to/db.sqlite
            /absolute/path/to/db.sqlite
    """

    supports_statement_timeout = True
    supports_read_only = True

    def __init__(self, connection_string: str) -> None:
        db_path = _sqlite_path_from_connection_string(connection_string)
        if not db_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {db_path}")
        self._db_path = db_path
        self._connection_string = connection_string
        self._database_name = db_path.stem
        # sqlite3 connections are bound to the thread that created them, but the
        # semantic-compilation pipeline profiles tables across a ThreadPoolExecutor.
        # Give each thread its own connection (mirroring the Postgres pool) so a
        # connection is never shared across threads.
        self._local = threading.local()
        self._all_conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        # Open eagerly on the constructing thread to surface connection errors early.
        self._conn
        logger.debug(
            "SQLite connected (database=%r, path=%s).", self._database_name, db_path
        )

    @property
    def _conn(self) -> sqlite3.Connection:
        """Return this thread's SQLite connection, creating it on first use."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(str(self._db_path))
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
            with self._conns_lock:
                self._all_conns.append(conn)
        return conn

    @property
    def dialect(self) -> str:
        """Return this engine's sqlglot dialect name.

        Must be a member of ``sqlglot.dialects.DIALECTS`` — callers pass it
        straight to sqlglot without translation. See ``CONNECTOR_REGISTRY``.
        """
        return "sqlite"

    @property
    def database_name(self) -> str:
        return self._database_name

    def execute(
        self,
        sql: str,
        parameters: Optional[list] = None,
        *,
        timeout_s: float | None = None,
        read_only: bool = False,
    ) -> pd.DataFrame:
        """Run *sql* with an optional deadline.

        *read_only* enables ``PRAGMA query_only`` for this call and restores
        the previous setting afterwards.

        The progress handler checks the clock during VM execution. SQLite does
        not call it while waiting for a lock, so also cap the busy timeout on
        this thread's connection for the duration of the statement. A timeout
        detected after execution raises :class:`SQLiteStatementCompletedLate`
        with the completed result. It does not roll back changes.
        """
        if read_only:
            conn = self._conn
            previous = conn.execute("PRAGMA query_only").fetchone()[0]
            conn.execute("PRAGMA query_only = ON")
            try:
                return self.execute(sql, parameters, timeout_s=timeout_s)
            finally:
                try:
                    conn.execute(f"PRAGMA query_only = {int(previous)}")
                except sqlite3.Error:
                    logger.warning("Could not restore PRAGMA query_only")
        if timeout_s is None:
            return self._execute(sql, parameters)

        conn = self._conn
        deadline = time.monotonic() + timeout_s
        busy_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        remaining_ms = max(0, math.ceil((deadline - time.monotonic()) * 1000))
        cap_busy = remaining_ms < busy_ms and not _is_busy_timeout_pragma(sql)
        try:
            if cap_busy:
                conn.execute(f"PRAGMA busy_timeout = {remaining_ms}")
            conn.set_progress_handler(
                lambda: int(time.monotonic() >= deadline), _PROGRESS_INTERVAL
            )
            result = self._execute(sql, parameters)
            # A short query can finish after a lock wait without a progress callback.
            if time.monotonic() >= deadline:
                raise SQLiteStatementCompletedLate(timeout_s, result)
            return result
        except sqlite3.OperationalError as exc:
            if (
                exc.sqlite_errorcode in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_INTERRUPT)
                and time.monotonic() >= deadline
            ):
                raise StatementTimeout(timeout_s) from exc
            raise
        finally:
            conn.set_progress_handler(None, 0)
            if cap_busy:
                conn.execute(f"PRAGMA busy_timeout = {busy_ms}")

    def _execute(self, sql: str, parameters: Optional[list]) -> pd.DataFrame:
        cur = self._conn.execute(sql, parameters or [])
        if cur.description is None:
            return pd.DataFrame()
        rows = cur.fetchall()
        return pd.DataFrame(
            [tuple(row) for row in rows], columns=[col[0] for col in cur.description]
        )

    def get_tables(self) -> pd.DataFrame:
        view_type = TableTypes.VIEW
        base_table_type = TableTypes.BASE_TABLE
        return self.execute(
            f"""
            SELECT
                'main' AS table_schema,
                name   AS table_name,
                CASE type
                    WHEN 'view' THEN '{view_type}'
                    ELSE '{base_table_type}'
                END AS table_type
            FROM sqlite_master
            WHERE type IN ('table', 'view')
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        )

    def get_columns(self) -> pd.DataFrame:
        tables = self.get_tables()
        rows: list[dict[str, object]] = []
        for table_name in tables["table_name"]:
            info = self._conn.execute(f'PRAGMA table_xinfo("{table_name}")').fetchall()
            if not info:
                info = self._conn.execute(
                    f'PRAGMA table_info("{table_name}")'
                ).fetchall()
                for cid, name, data_type, notnull, _default, _pk in info:
                    rows.append(
                        {
                            "table_schema": "main",
                            "table_name": table_name,
                            "column_name": name,
                            "data_type": data_type
                            or self._stored_type(table_name, name),
                            "is_nullable": not notnull,
                            "ordinal_position": cid + 1,
                        }
                    )
                continue

            position = 1
            for _cid, name, data_type, notnull, _default, _pk, hidden in info:
                if hidden == 1:
                    continue
                rows.append(
                    {
                        "table_schema": "main",
                        "table_name": table_name,
                        "column_name": name,
                        "data_type": data_type or self._stored_type(table_name, name),
                        "is_nullable": not notnull,
                        "ordinal_position": position,
                    }
                )
                position += 1
        return pd.DataFrame(rows)

    def _stored_type(self, table_name: str, column_name: str) -> str:
        """The storage class most of an undeclared column's values have.

        SQLite gives a column declared without a type no type affinity, so each
        value keeps the type it was written with, and ``'1'`` never equals
        ``1``. Calling such a column TEXT tells a query writer to quote its
        integer keys, which then match no rows. A sample of the stored values
        gives the type comparisons against the column need. An empty column, or
        one that can't be read, stays TEXT.
        """
        column = _quote(column_name)
        try:
            row = self._conn.execute(
                f"SELECT typeof({column}) FROM "
                f"(SELECT {column} FROM {_quote(table_name)} "
                f"WHERE {column} IS NOT NULL LIMIT {_TYPE_SAMPLE_ROWS}) "
                f"GROUP BY typeof({column}) ORDER BY COUNT(*) DESC LIMIT 1"
            ).fetchone()
        except sqlite3.Error:
            return "TEXT"
        return _STORAGE_CLASS_TYPES.get(row[0], "TEXT") if row else "TEXT"

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        return pd.DataFrame(columns=["end_time", "query_text"])

    def get_views(self) -> pd.DataFrame:
        return self.execute(
            """
            SELECT
                'main' AS table_schema,
                name   AS table_name,
                sql    AS view_definition
            FROM sqlite_master
            WHERE type = 'view'
            ORDER BY name
            """
        )

    def get_pks(self) -> pd.DataFrame:
        tables = self.get_tables()
        rows: list[dict[str, object]] = []
        for table_name in tables["table_name"]:
            info = self._conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            for cid, name, _type, _notnull, _default, pk in info:
                if pk > 0:
                    rows.append(
                        {
                            "table_schema": "main",
                            "table_name": table_name,
                            "column_name": name,
                            "ordinal_position": pk,
                        }
                    )
        return pd.DataFrame(rows)

    def get_fks(self) -> pd.DataFrame:
        """Foreign keys, naming each column as the catalog stores it.

        ``PRAGMA foreign_key_list`` reports the constraint as it was written:
        ``REFERENCES parent`` (no column list, meaning the parent's primary key)
        leaves the referenced column empty, and names keep whatever case the
        DDL used, which SQLite matches case-insensitively. Both are resolved
        against the declared tables here, so ``add_fks`` can find every column
        instead of silently dropping the key.
        """
        tables = self.get_tables()
        declared = {_fold_identifier(name): name for name in tables["table_name"]}
        table_info: dict[str, list] = {}

        def columns_of(table_name: str) -> list:
            if table_name not in table_info:
                info = self._conn.execute(
                    f'PRAGMA table_xinfo("{table_name}")'
                ).fetchall()
                if not info:
                    table_info[table_name] = self._conn.execute(
                        f'PRAGMA table_info("{table_name}")'
                    ).fetchall()
                else:
                    table_info[table_name] = [c for c in info if c[6] != 1]
            return table_info[table_name]

        def declared_column(table_name: str, column_name: str) -> str:
            for column in columns_of(table_name):
                if _fold_identifier(column[1]) == _fold_identifier(column_name):
                    return column[1]
            return column_name

        rows: list[dict[str, object]] = []
        for table_name in tables["table_name"]:
            fks = self._conn.execute(
                f'PRAGMA foreign_key_list("{table_name}")'
            ).fetchall()
            for key_id, seq, ref_table, from_col, ref_col, *_rest in fks:
                parent = declared.get(_fold_identifier(ref_table))
                if parent is not None:
                    if ref_col is None:
                        key = sorted(
                            (c for c in columns_of(parent) if c[5] > 0),
                            key=lambda c: c[5],
                        )
                        ref_col = key[seq][1] if seq < len(key) else None
                    else:
                        ref_col = declared_column(parent, ref_col)
                rows.append(
                    {
                        "table_schema": "main",
                        "table_name": table_name,
                        "column_name": declared_column(table_name, from_col),
                        "referenced_schema": "main",
                        "referenced_table": parent or ref_table,
                        "referenced_column": ref_col,
                        # SQLite names no constraint; the pragma numbers them
                        # per table, and a composite key's rows share the number.
                        "constraint_name": f"fk_{key_id}",
                    }
                )
        return pd.DataFrame(rows)

    def close(self) -> None:
        with self._conns_lock:
            for conn in self._all_conns:
                try:
                    conn.close()
                except Exception:
                    logger.exception("Failed to close SQLite connection")
            self._all_conns.clear()
        self._local = threading.local()
