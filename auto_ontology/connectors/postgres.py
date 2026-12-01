# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PostgreSQL connector implementing the :class:`~auto_ontology.connectors.base.SQLDatabase` ABC."""

from __future__ import annotations

import time
import weakref
from typing import Optional
from urllib.parse import unquote, urlparse

import pandas as pd
import psycopg
from psycopg.rows import tuple_row
from psycopg_pool import ConnectionPool

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.base import SQLDatabase, StatementTimeout


def _parse_schemas_from_url(
    connection_string: str,
) -> tuple[list[str] | None, str]:
    """Extract and strip ``schemas=...`` query param(s) from a connection URL.

    Returns ``(schemas, clean_url)`` where *clean_url* has ``schemas`` removed
    so ``psycopg``/``libpq`` does not reject it as an unknown option. Returns
    ``None`` when no non-empty schema names were specified. Unrelated query
    parameters keep their original raw URI encoding.
    """
    parsed = urlparse(connection_string)
    if not parsed.query:
        return None, connection_string
    raw_values: list[str] = []
    kept_parts: list[str] = []
    saw_param = False
    for part in parsed.query.split("&"):
        if not part:
            continue
        key, sep, value = part.partition("=")
        if unquote(key) == "schemas":
            saw_param = True
            if sep:
                raw_values.append(unquote(value))
        else:
            kept_parts.append(part)
    if not saw_param:
        return None, connection_string
    schemas = [s.strip() for raw in raw_values for s in raw.split(",") if s.strip()]
    # Rebuild around the raw query/fragment rather than urlunparse(): Python's
    # urlunparse drops the "//" authority on postgres(ql):// URIs with an empty
    # host (e.g. postgresql:///pagila -> postgresql:/pagila).
    base, _, rest = connection_string.partition("?")
    _, hash_sep, fragment = rest.partition("#")
    new_query = "&".join(kept_parts)
    clean_url = base
    if new_query:
        clean_url += f"?{new_query}"
    if hash_sep:
        clean_url += f"#{fragment}"
    return (schemas or None), clean_url


def _fetch_frame(
    conn: psycopg.Connection, sql: str, parameters: Optional[list]
) -> pd.DataFrame:
    with conn.cursor(row_factory=tuple_row) as cur:
        cur.execute(sql, parameters)
        if cur.description is None:
            return pd.DataFrame()
        rows = cur.fetchall()
        columns = [column[0] for column in cur.description]
    return pd.DataFrame(rows, columns=columns)


class PostgresDatabase(SQLDatabase):
    """Concrete :class:`SQLDatabase` backed by ``psycopg`` (v3).

    Parameters
    ----------
    connection_string:
        A ``libpq``-style connection URI.

        Expected format::

            postgresql://USER:PASSWORD@HOST:5432/DBNAME[?schemas=s1,s2]

    schemas:
        Optional ingestion allowlist. When non-empty, overrides any
        ``?schemas=...`` query parameter on *connection_string*.
    """

    supports_statement_timeout = True
    supports_read_only = True

    def __init__(
        self,
        connection_string: str,
        schemas: list[str] | None = None,
    ) -> None:
        # Parse optional ?schemas=s1,s2 from the URL so env-var
        # CONNECTION_STRINGS can scope a multi-schema database without needing
        # a catalog connection dict. Explicit *schemas* wins.
        url_schemas, clean_url = _parse_schemas_from_url(connection_string)
        explicit = [s.strip() for s in (schemas or []) if s and s.strip()]
        self._schemas: list[str] | None = explicit or url_schemas
        self._connection_string = clean_url
        # Pool transparently replaces connections killed by server timeouts or
        # network middleboxes. `check_connection` runs a quick liveness probe
        # before handing a connection out; `max_idle`/`max_lifetime` cap how
        # long a connection can live, so stale ones are recycled before any
        # plausible firewall idle timeout fires.
        self._pool: ConnectionPool = ConnectionPool(
            clean_url,
            kwargs={"autocommit": True},
            min_size=1,
            max_size=4,
            max_idle=300.0,
            max_lifetime=1800.0,
            check=ConnectionPool.check_connection,
            open=True,
        )
        # Close the pool at GC or interpreter exit (whichever comes first) so its
        # worker/scheduler threads stop gracefully. Without this, psycopg_pool's
        # own finalizer warns ("couldn't stop thread ... within 5.0 seconds") and
        # stalls shutdown ~5s per thread when a caller forgets to close(). Binding
        # ``self._pool.close`` (not ``self``) keeps the connector GC-eligible.
        self._finalizer = weakref.finalize(self, self._pool.close)
        self._database_name: str = self.execute("SELECT current_database()").iloc[0, 0]

    @property
    def dialect(self) -> str:
        """Return this engine's sqlglot dialect name.

        Must be a member of ``sqlglot.dialects.DIALECTS`` — callers pass it
        straight to sqlglot without translation. See ``CONNECTOR_REGISTRY``.
        """
        return "postgres"

    @property
    def database_name(self) -> str:
        return self._database_name

    def _schema_clause(self, column: str) -> tuple[str, list | None]:
        """Return ``(SQL fragment, params)`` to filter by the schema allowlist.

        Uses ``= ANY(%s)`` so psycopg binds the list as a Postgres array.
        """
        schemas = getattr(self, "_schemas", None)
        if not schemas:
            return "", None
        return f"AND {column} = ANY(%s)", [schemas]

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
        """Run *sql*; with *timeout_s*, the server cancels it after that long.

        The cap is ``SET LOCAL statement_timeout`` inside a transaction, so it
        ends with the statement and never leaks onto the pooled connection.
        *read_only* makes that transaction ``READ ONLY`` the same way, so the
        server refuses writes from DML in a CTE, ``SELECT INTO``, ``FOR
        UPDATE``, ``nextval`` or a function that writes. It is set before
        *sql* runs, so *sql* cannot turn it back off.

        Raises:
            StatementTimeout: the server cancelled the statement at the cap.
        """
        settings: list[tuple[str, str]] = []
        if read_only:
            settings.append(("transaction_read_only", "on"))
        if timeout_s is not None:
            settings.append(("statement_timeout", f"{max(1, int(timeout_s * 1000))}ms"))
        with self._pool.connection() as conn:
            if not settings:
                return _fetch_frame(conn, sql, parameters)
            started = time.monotonic()
            try:
                with conn.transaction():
                    conn.execute(
                        "SELECT "
                        + ", ".join(
                            f"set_config('{name}', %s, true)" for name, _ in settings
                        ),
                        tuple(value for _, value in settings),
                    )
                    return _fetch_frame(conn, sql, parameters)
            except psycopg.errors.QueryCanceled as exc:
                # QueryCanceled also covers pg_cancel_backend(); only the
                # timeout we set is ours to relabel.
                if timeout_s is None or "statement timeout" not in str(exc):
                    raise
                raise StatementTimeout.since(timeout_s, started) from exc

    # ------------------------------------------------------------------
    # Schema introspection
    # ------------------------------------------------------------------

    def get_schemas(self) -> list[str]:
        """List accessible user schemas (excluding ``pg_*`` and ``information_schema``).

        Used by the connection UI to let the user pick which schemas to ingest,
        and by the connection test as a live connectivity probe.
        """
        frame = self.execute("""
            SELECT nspname AS schema_name
            FROM pg_namespace
            WHERE nspname NOT IN ('pg_catalog', 'information_schema')
              AND left(nspname, 3) <> 'pg_'
              AND has_schema_privilege(oid, 'USAGE')
            ORDER BY nspname
        """)
        if frame.empty:
            return []
        return [str(name) for name in frame["schema_name"].tolist()]

    def get_tables(self) -> pd.DataFrame:
        """Every relation a user can query, one row each.

        Driven from ``pg_class`` rather than ``information_schema.tables``,
        because that view omits materialized views entirely — so a matview could
        never reach the catalog no matter what ``relkind`` was allowed through,
        and :data:`TableTypes.MATERIALIZED_VIEW` was unreachable.

        ``relkind`` cases, all of which are queryable and belong in the catalog:
          r  ordinary table          p  partitioned table (the parent)
          v  view                    m  materialized view
          f  foreign table

        ``relispartition = false`` drops partition *children*: they are an
        implementation detail of their parent, and listing both would show the
        same rows twice under names no one writes queries against. The parent
        ``p`` must be kept for exactly that reason — excluding both, as this did
        before, made partitioned tables invisible.
        """
        view_type = TableTypes.VIEW
        materialized_view_type = TableTypes.MATERIALIZED_VIEW
        base_table_type = TableTypes.BASE_TABLE
        schema_cond, schema_params = self._schema_clause("n.nspname")
        return self.execute(
            f"""
            SELECT
                n.nspname   AS table_schema,
                c.relname   AS table_name,
                CASE c.relkind
                    WHEN 'v' THEN '{view_type}'
                    WHEN 'm' THEN '{materialized_view_type}'
                    ELSE '{base_table_type}'
                END AS table_type
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname NOT IN ('pg_catalog', 'information_schema')
              AND left(n.nspname, 3) <> 'pg_'
              AND c.relispartition = false
              AND c.relkind IN ('r', 'p', 'v', 'm', 'f')
              -- Restores what information_schema filtered for free: a relation
              -- the ingesting role cannot read must not be catalogued, or
              -- text-to-SQL will offer it and every query dies with
              -- "permission denied".
              AND has_table_privilege(c.oid, 'SELECT')
              {schema_cond}
            ORDER BY n.nspname, c.relname
        """,
            schema_params,
        )

    def get_columns(self) -> pd.DataFrame:
        """Columns for every relation :meth:`get_tables` returns.

        Also driven from ``pg_catalog``, and for the same reason: matview
        columns are absent from ``information_schema.columns``, so a matview
        that reached the catalog would arrive with no columns at all.

        ``format_type(atttypid, NULL)`` gives the unqualified type name without
        precision (``character varying``, not ``character varying(255)``). It is
        **not** identical to ``information_schema.columns.data_type``, which
        flattens a domain to its base type and reports ``ARRAY`` /
        ``USER-DEFINED`` where this reports ``text[]`` / ``mpaa_rating``. The
        more specific name is deliberate — it is what the text-to-SQL agent
        needs to write a valid predicate against an enum or an array column.

        ``ordinal_position`` is a row number, not ``attnum``. ``attnum`` keeps
        the slots of dropped columns, so a table that has ever had a
        ``DROP COLUMN`` would number its columns 1, 3, 4 and disagree with both
        ``information_schema`` and the model-interchange export.

        ``has_table_privilege`` restores the filtering ``information_schema``
        applied for free: without it, a role with rights on one schema still
        catalogues, embeds and offers every table it cannot read, and every
        generated query against them dies with ``permission denied``.
        """
        schema_cond, schema_params = self._schema_clause("n.nspname")
        return self.execute(
            f"""
            SELECT
                n.nspname                        AS table_schema,
                c.relname                        AS table_name,
                a.attname                        AS column_name,
                format_type(a.atttypid, NULL)    AS data_type,
                NOT a.attnotnull                 AS is_nullable,
                row_number() OVER (
                    PARTITION BY c.oid ORDER BY a.attnum
                )                                AS ordinal_position
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname NOT IN ('pg_catalog', 'information_schema')
              AND left(n.nspname, 3) <> 'pg_'
              AND c.relispartition = false
              AND c.relkind IN ('r', 'p', 'v', 'm', 'f')
              AND has_table_privilege(c.oid, 'SELECT')
              AND a.attnum > 0
              AND NOT a.attisdropped
              {schema_cond}
            ORDER BY n.nspname, c.relname, a.attnum
        """,
            schema_params,
        )

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """Return recent queries from ``pg_stat_activity``.

        Uses ``state_change`` as ``end_time`` and filters to the last ``hours``
        hours. Excludes the current backend and rows with no recorded query.
        """
        try:
            # Todo: Add filter of exclude information schema and pg_catalog tables
            return self.execute(
                """
                SELECT
                    state_change AS end_time,
                    query        AS query_text
                FROM pg_stat_activity
                WHERE pid != pg_backend_pid()
                  AND query IS NOT NULL
                  AND query <> ''
                  AND state_change >= now() - make_interval(hours => %s)
                ORDER BY state_change DESC
                """,
                [hours],
            )
        except psycopg.Error:
            return pd.DataFrame(columns=["end_time", "query_text"])

    def get_views(self) -> pd.DataFrame:
        schema_cond, schema_params = self._schema_clause("v.table_schema")
        return self.execute(
            f"""
            SELECT
                v.table_schema     AS table_schema,
                v.table_name       AS table_name,
                v.view_definition  AS view_definition
            FROM information_schema.views v
            WHERE v.table_schema NOT IN ('pg_catalog', 'information_schema')
              {schema_cond}
            ORDER BY v.table_schema, v.table_name
        """,
            schema_params,
        )

    def get_pks(self) -> pd.DataFrame:
        schema_cond, schema_params = self._schema_clause("tc.table_schema")
        return self.execute(
            f"""
            SELECT
                kcu.table_schema         AS table_schema,
                kcu.table_name           AS table_name,
                kcu.column_name          AS column_name,
                kcu.ordinal_position     AS ordinal_position
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
             AND tc.table_schema    = kcu.table_schema
            WHERE tc.constraint_type = 'PRIMARY KEY'
              AND tc.table_schema NOT IN ('pg_catalog', 'information_schema')
              {schema_cond}
            ORDER BY kcu.table_schema, kcu.table_name, kcu.ordinal_position
        """,
            schema_params,
        )

    def get_fks(self) -> pd.DataFrame:
        """One row per (column, referenced column) pair of every declared foreign key.

        Read from ``pg_constraint`` rather than ``information_schema``, which got
        three things wrong:

        * ``constraint_column_usage`` has no owning table, so matching it by
          constraint *name* paired columns across constraints that share a name
          on different tables (names are only unique per table), and attached
          a cross-schema reference to the wrong table.
        * It has no column position either, so a composite key came back as
          the cross product of its columns instead of position-matched pairs.
        * ``information_schema.table_constraints`` hides constraints from a
          role that only holds ``SELECT``, so a read-only user saw no foreign
          keys at all.

        ``conkey`` and ``confkey`` list the referencing and referenced columns
        in declared order; ``unnest`` over both zips them by position. Foreign
        keys whose tables are not catalogued are dropped later, in ``add_fks``.
        """
        schema_cond, schema_params = self._schema_clause("src_ns.nspname")
        return self.execute(
            f"""
            SELECT
                src_ns.nspname   AS table_schema,
                src.relname      AS table_name,
                src_col.attname  AS column_name,
                ref_ns.nspname   AS referenced_schema,
                ref.relname      AS referenced_table,
                ref_col.attname  AS referenced_column
            FROM pg_constraint con
            CROSS JOIN LATERAL unnest(con.conkey, con.confkey)
                AS key(src_attnum, ref_attnum)
            JOIN pg_class src         ON src.oid = con.conrelid
            JOIN pg_namespace src_ns  ON src_ns.oid = src.relnamespace
            JOIN pg_attribute src_col ON src_col.attrelid = con.conrelid
                                     AND src_col.attnum = key.src_attnum
            JOIN pg_class ref         ON ref.oid = con.confrelid
            JOIN pg_namespace ref_ns  ON ref_ns.oid = ref.relnamespace
            JOIN pg_attribute ref_col ON ref_col.attrelid = con.confrelid
                                     AND ref_col.attnum = key.ref_attnum
            WHERE con.contype = 'f'
              AND src_ns.nspname NOT IN ('pg_catalog', 'information_schema')
              {schema_cond}
            ORDER BY table_schema, table_name, column_name,
                     referenced_schema, referenced_table, referenced_column
        """,
            schema_params,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def ping(self) -> None:
        """Verify connectivity and that the catalog is readable."""
        with psycopg.connect(self._connection_string) as conn:
            conn.execute("SELECT schema_name FROM information_schema.schemata")

    def close(self) -> None:
        finalizer = getattr(self, "_finalizer", None)
        if finalizer is not None:
            finalizer.detach()
        if self._pool and not self._pool.closed:
            self._pool.close()
