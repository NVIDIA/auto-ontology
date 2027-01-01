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

from auto_ontology.connectors.base import SQLDatabase, StatementTimeout

logger = logging.getLogger(__name__)

_EPHEMERAL_COUNTER = itertools.count()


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
    supports_read_only = True

    def __init__(self, connection_string: str, *, read_only: bool = True) -> None:
        db_path = connection_string
        if db_path.startswith("duckdb://"):
            db_path = db_path[len("duckdb://") :]
        self.conn = duckdb.connect(database=db_path, read_only=read_only)
        self._external_access_lock = threading.Lock()
        self._external_access_disabled = False
        if read_only:
            self._disable_external_access(self.conn)
        self._connection_string: str = (
            f":memory:{next(_EPHEMERAL_COUNTER)}"
            if db_path in ("", ":memory:")
            else str(Path(db_path).resolve())
        )
        self._database_name: str = self.execute("SELECT current_database()").iloc[0, 0]
        logger.debug(
            "DuckDB connected (database=%r, read_only=%s).",
            self._database_name,
            read_only,
        )

    def _disable_external_access(self, conn: duckdb.DuckDBPyConnection) -> None:
        """Irreversibly disable host filesystem, network, extension, and Python scans.

        Applied *after* opening the database file so file-backed databases keep
        serving their own tables, views, and ``information_schema`` metadata
        while external file readers (``read_text``, ``read_csv``, ``glob``,
        replacement scans, ``COPY``, ``ATTACH`` of other files, etc.) are
        blocked by DuckDB itself.
        """
        if self._external_access_disabled:
            return
        with self._external_access_lock:
            if not self._external_access_disabled:
                conn.execute("SET enable_external_access = false")
                self._external_access_disabled = True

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
        read_only: bool = False,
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
        read_only:
            Enforce engine-level read-only isolation for agent SQL: disable
            DuckDB external access (blocking local/remote file readers,
            replacement scans, extension loading, and Python object scans) and
            run the statement inside a ``READ ONLY`` transaction on an isolated
            cursor.
        """
        logger.debug("DuckDB executing (→ DataFrame): %s", sql[:200])
        if timeout_s is None and not read_only:
            return _execute(self.conn, sql, parameters)

        # ``interrupt()`` stops whatever is running on the connection it is
        # called on, and profiling runs tables in parallel. A cursor of its own
        # (same database, separate client context) means the timer and any
        # read-only transaction can only ever affect this statement.
        cursor = self.conn.cursor()
        fired = threading.Event()
        timer: threading.Timer | None = None
        in_read_only_tx = False

        def _interrupt() -> None:
            fired.set()
            cursor.interrupt()

        try:
            if read_only:
                self._disable_external_access(cursor)
                cursor.execute("BEGIN TRANSACTION READ ONLY")
                in_read_only_tx = True
            if timeout_s is not None:
                timer = threading.Timer(timeout_s, _interrupt)
                timer.daemon = True
                timer.start()
            return _execute(cursor, sql, parameters)
        except duckdb.InterruptException as exc:
            if timeout_s is not None and fired.is_set():
                raise StatementTimeout(timeout_s) from exc
            raise
        finally:
            if timer is not None:
                timer.cancel()
                timer.join()
            if in_read_only_tx:
                try:
                    cursor.execute("ROLLBACK")
                except duckdb.Error:
                    pass
            cursor.close()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def get_tables(self) -> pd.DataFrame:
        """Return all tables from information_schema as a DataFrame.

        ``description`` is the table's ``COMMENT ON TABLE`` text, or NULL.
        Views carry their ``COMMENT ON VIEW`` text the same way.
        """
        return self.execute(
            """
            SELECT
                t.table_schema,
                t.table_name,
                NULLIF(COALESCE(dt.comment, dv.comment), '') AS description
            FROM information_schema.tables t
            LEFT JOIN duckdb_tables() dt
              ON dt.database_name = t.table_catalog
             AND dt.schema_name = t.table_schema
             AND dt.table_name = t.table_name
            LEFT JOIN duckdb_views() dv
              ON dv.database_name = t.table_catalog
             AND dv.schema_name = t.table_schema
             AND dv.view_name = t.table_name
            ORDER BY t.table_schema, t.table_name
        """
        )

    def get_columns(self) -> pd.DataFrame:
        """Return all columns from information_schema as a DataFrame.

        ``description`` is the column's ``COMMENT ON COLUMN`` text, or NULL.
        Semantic compilation asks a model to describe only the columns whose
        description is blank, so a documented source skips that step.
        """
        return self.execute(
            """
            SELECT
                c.table_schema,
                c.table_name,
                c.column_name,
                c.data_type,
                c.is_nullable = 'YES' AS is_nullable,
                c.ordinal_position,
                NULLIF(dc.comment, '') AS description
            FROM information_schema.columns c
            LEFT JOIN duckdb_columns() dc
              ON dc.database_name = c.table_catalog
             AND dc.schema_name = c.table_schema
             AND dc.table_name = c.table_name
             AND dc.column_name = c.column_name
            ORDER BY c.table_schema, c.table_name, c.ordinal_position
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
        self.conn.close()
