# SPDX-FileCopyrightText: Copyright (c) 2024-25, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DuckDB connector for in-process SQL execution.

Wraps ``duckdb.connect()`` with helpers to register pandas DataFrames or
scan CSV/Parquet/JSON files directly from the filesystem.  No server or Docker
service is required — DuckDB runs fully in-process.

This is the reference implementation of
:class:`~auto_ontology.connectors.base.SQLDatabase`.

Example
-------
::

    from duckdb_connector import DuckDB  # run from tabular-dev-tools/

    conn = DuckDB("./spider2.duckdb")
    rows = conn.execute("SELECT * FROM Airlines.flights LIMIT 5")
    # rows -> [{"flight_id": 1, ...}]
"""

from __future__ import annotations

import itertools
import logging
import threading
from datetime import datetime
from pathlib import Path
import duckdb
import pandas as pd
from typing import Optional
from weakref import WeakKeyDictionary

from auto_ontology.connectors.base import SQLDatabase, StatementTimeout
from auto_ontology.connectors.file_database import managed_file_source

logger = logging.getLogger(__name__)

_EPHEMERAL_COUNTER = itertools.count()


# DuckDB reuses a native database instance for every connection to the same
# path. After a file is replaced, wait for borrowers of the old inode to close.
_file_lock = threading.RLock()
_open_files: WeakKeyDictionary[
    duckdb.DuckDBPyConnection, tuple[Path, tuple[int, int]]
] = WeakKeyDictionary()


class DuckDBFileReplaced(ValueError):
    """A connection to the prior database file is still open, or the source moved during open."""


def _file_identity(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino


def _open_database(
    database: str, read_only: bool, config: dict
) -> duckdb.DuckDBPyConnection:
    if not database or database.startswith(":memory:"):
        return duckdb.connect(database=database, read_only=read_only, config=config)
    path = Path(database).resolve()
    with _file_lock:
        before = _file_identity(path)
        if any(
            name == path and identity != before
            for name, identity in _open_files.values()
        ):
            raise DuckDBFileReplaced(
                "The previous DuckDB file is still in use. Retry after active queries finish."
            )
        # Preserve driver-specific names (including remote databases) and new
        # writable paths. Pin an existing local file to its resolved path.
        conn = duckdb.connect(
            database=str(path) if before is not None else database,
            read_only=read_only,
            config=config,
        )
        try:
            after = _file_identity(path)
            if before is not None and before != after:
                raise DuckDBFileReplaced(
                    "The DuckDB file changed while opening it. Retry with the current file."
                )
            if after is not None:
                _open_files[conn] = (path, after)
        except Exception:
            conn.close()
            raise
        return conn


def _execute(
    conn: duckdb.DuckDBPyConnection, sql: str, parameters: Optional[list]
) -> pd.DataFrame:
    if parameters:
        rel = conn.execute(sql, parameters)
    else:
        rel = conn.execute(sql)
    return rel.df()


class DuckDBDatabase(SQLDatabase):
    """In-process DuckDB connection with convenience helpers.

    Parameters
    ----------
    database:
        Path to a persistent DuckDB database file, or ``None`` / ``":memory:"``
        for an ephemeral in-memory database (default: in-memory).
    read_only:
        Open the database in read-only mode (default: True).  Multiple
        processes can hold a read-only connection simultaneously; set to
        ``False`` only when you need to write to the file.
    """

    supports_statement_timeout = True

    def __init__(
        self,
        connection_string: str,
        *,
        read_only: bool = True,
        staging_path: Path | None = None,
    ) -> None:
        db_path = connection_string
        config = {}
        if db_path.startswith("duckdb+file:///"):
            path, self.shared_file = managed_file_source(
                connection_string, staging_path=staging_path
            )
            db_path = str(path)
            read_only = True
            config = {"enable_external_access": "false"}
        elif db_path.startswith("duckdb://"):
            db_path = db_path[len("duckdb://") :]
        self.conn = _open_database(db_path, read_only, config)
        self._connection_string: str = (
            f":memory:{next(_EPHEMERAL_COUNTER)}"
            if db_path in ("", ":memory:")
            else str(Path(db_path).resolve())
        )
        try:
            self._database_name: str = self.execute("SELECT current_database()").iloc[
                0, 0
            ]
        except Exception:
            self.close()
            raise
        logger.debug(
            "DuckDB connected (database=%r, read_only=%s).",
            self._database_name,
            read_only,
        )

    @property
    def dialect(self) -> str:
        """Return this engine's sqlglot dialect name.

        Must be a member of ``sqlglot.dialects.DIALECTS`` — callers pass it
        straight to sqlglot without translation. See ``CONNECTOR_REGISTRY``.
        """
        return "duckdb"

    @property
    def database_name(self) -> str:
        return self._database_name

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(
        self,
        sql: str,
        parameters: Optional[list] = None,
        *,
        timeout_s: float | None = None,
    ) -> pd.DataFrame:
        """Execute a SQL statement and return a pandas DataFrame.

        Parameters
        ----------
        sql:
            SQL query to execute.
        parameters:
            Optional positional parameters.
        timeout_s:
            Interrupt the statement after this many seconds and raise
            :class:`StatementTimeout`. DuckDB has no server-side cap, so a
            timer thread calls ``interrupt()``.
        """
        if self.shared_file is not None:
            self.shared_file.check_unchanged()
        logger.debug("DuckDB executing (→ DataFrame): %s", sql[:200])
        if timeout_s is None:
            return _execute(self.conn, sql, parameters)

        # ``interrupt()`` stops whatever is running on the connection it is
        # called on, and profiling runs tables in parallel. A cursor of its own
        # (same database, separate client context) means the timer can only
        # ever stop this statement.
        cursor = self.conn.cursor()
        fired = threading.Event()

        def _interrupt() -> None:
            fired.set()
            cursor.interrupt()

        timer = threading.Timer(timeout_s, _interrupt)
        timer.daemon = True
        timer.start()
        try:
            return _execute(cursor, sql, parameters)
        except duckdb.InterruptException as exc:
            if fired.is_set():
                raise StatementTimeout(timeout_s) from exc
            raise
        finally:
            timer.cancel()
            timer.join()
            cursor.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def get_tables(self) -> pd.DataFrame:
        """Return all tables from information_schema as a DataFrame."""
        return self.execute(
            """
            SELECT
                table_schema,
                table_name
            FROM information_schema.tables
            ORDER BY table_schema, table_name
        """
        )

    def get_columns(self) -> pd.DataFrame:
        """Return all columns from information_schema as a DataFrame."""
        return self.execute(
            """
            SELECT
                table_schema,
                table_name,
                column_name,
                data_type,
                is_nullable = 'YES' AS is_nullable,
                ordinal_position
            FROM information_schema.columns
            ORDER BY table_schema, table_name, ordinal_position
        """
        )

    def get_queries(self) -> pd.DataFrame:
        """DuckDB has no built-in query history — loads sample queries from a CSV."""
        csv_path = (
            Path(__file__).parent
            / "benchmarks"
            / self._database_name
            / "sample_queries.csv"
        )
        if not csv_path.exists():
            logger.warning(
                "No sample queries CSV found at %s; returning empty DataFrame.",
                csv_path,
            )
            return pd.DataFrame(columns=["query_text", "end_time"])
        df = pd.read_csv(csv_path)
        df["end_time"] = datetime.today()
        return df

    def get_views(self) -> pd.DataFrame:
        """Return all views from information_schema."""
        return self.execute(
            """
            SELECT
                table_schema,
                table_name,
                view_definition
            FROM information_schema.views
            ORDER BY table_catalog, table_schema, table_name
        """
        )

    def get_pks(self) -> pd.DataFrame:
        return pd.DataFrame()

    def get_fks(self) -> pd.DataFrame:
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # Context manager / cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the DuckDB connection."""
        with _file_lock:
            self.conn.close()
            _open_files.pop(self.conn, None)
