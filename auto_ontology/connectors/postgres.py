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
from psycopg.postgres import types as postgres_types
from psycopg.rows import tuple_row
from psycopg_pool import ConnectionPool

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.base import SQLDatabase, StatementTimeout

# Key positions are produced with ``generate_series`` over the server's own
# key-width limit and an array subscript, because ``CROSS JOIN LATERAL
# unnest(...)`` does not parse on Redshift, which reaches this connector through
# the same wire protocol and catalog tables. ``max_index_keys`` is INDEX_MAX_KEYS
# as compiled (32 unless rebuilt), so no key is cut short. A subscript past the
# end of ``conkey`` is NULL, so the join drops it. ``array_upper(conkey, 1)``
# would be a tighter bound, but Redshift rejects a function in FROM that refers
# to another relation of the same query level. The constraints are filtered by
# type before the series is joined, so only primary (or foreign) keys are
# multiplied by it, not every constraint in the database.
_KEY_POSITIONS = "current_setting('max_index_keys')::int"


_INTEGER_TYPES = {postgres_types.get(name).oid for name in ("int2", "int4", "int8")}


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
        integer_positions = [
            position
            for position, column in enumerate(cur.description)
            if column[1] in _INTEGER_TYPES
        ]
    frame = pd.DataFrame(rows, columns=columns)
    dtypes = frame.dtypes
    # pandas turns an integer column that holds a NULL into float64, which
    # rounds ids above 2**53 and shows the NULL as NaN.
    for position in integer_positions:
        if dtypes.iloc[position] == "float64":
            values = [row[position] for row in rows]
            frame.isetitem(position, pd.Series(values, dtype=object))
    return frame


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
            settings.append(
                ("statement_timeout", self._statement_timeout_value(timeout_s))
            )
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
                if timeout_s is None or not self._is_statement_timeout(
                    exc, timeout_s, time.monotonic() - started
                ):
                    raise
                raise StatementTimeout.since(timeout_s, started) from exc

    def _statement_timeout_value(self, timeout_s: float) -> str:
        """The ``statement_timeout`` setting for a cap of *timeout_s* seconds."""
        return f"{max(1, int(timeout_s * 1000))}ms"

    def _is_statement_timeout(
        self,
        exc: psycopg.errors.QueryCanceled,
        timeout_s: float,
        elapsed_s: float,
    ) -> bool:
        """Whether *exc* is the server enforcing our ``statement_timeout`` of
        *timeout_s*, for a statement cancelled after *elapsed_s* seconds.

        Postgres names the timeout in the message, so the elapsed time is not
        needed here; an engine whose cancel messages all read alike can use it.
        """
        return "statement timeout" in str(exc)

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

        ``description`` is the relation's ``COMMENT ON``, or NULL. It seeds the
        catalog description of a relation catalogued for the first time; a
        re-ingest never overwrites a stored description (see ``catalog/diff.py``).

        Views and materialized views an extension owns (``pg_depend`` type ``e``)
        are left out: the views ``pg_stat_statements`` creates in ``public`` are
        server telemetry, and ingesting them spends LLM calls on them and offers their columns as
        foreign-key targets. :meth:`get_columns` and :meth:`get_views` apply the
        same rule so the three stay consistent.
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
                END AS table_type,
                pg_catalog.obj_description(c.oid, 'pg_class') AS description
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
              -- An extension's own views (pg_stat_statements) live in an
              -- ordinary schema; they are server telemetry, not business data.
              -- Extension *tables* stay: PostGIS's spatial_ref_sys is a real
              -- join target.
              AND NOT (
                  c.relkind IN ('v', 'm')
                  AND EXISTS (
                      SELECT 1 FROM pg_depend d
                      WHERE d.classid = 'pg_class'::regclass
                        AND d.objid = c.oid
                        AND d.deptype = 'e'
                  )
              )
              {schema_cond}
            ORDER BY n.nspname, c.relname
        """,
            schema_params,
        )

    def get_columns(self, timeout_s: float | None = None) -> pd.DataFrame:
        """Columns for every relation :meth:`get_tables` returns.

        With *timeout_s*, the server cancels the lookup after that long, as
        :meth:`execute` does; without it, it runs as long as it takes, which a
        large catalog scan during ingestion needs.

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

        ``description`` is the column's ``COMMENT ON``, or NULL, with the same
        first-ingest-only rule as :meth:`get_tables`. ``col_description`` takes
        the real ``attnum``, not ``ordinal_position``.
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
                )                                AS ordinal_position,
                pg_catalog.col_description(c.oid, a.attnum) AS description
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname NOT IN ('pg_catalog', 'information_schema')
              AND left(n.nspname, 3) <> 'pg_'
              AND c.relispartition = false
              AND c.relkind IN ('r', 'p', 'v', 'm', 'f')
              AND has_table_privilege(c.oid, 'SELECT')
              -- An extension's own views (pg_stat_statements) live in an
              -- ordinary schema; they are server telemetry, not business data.
              -- Extension *tables* stay: PostGIS's spatial_ref_sys is a real
              -- join target.
              AND NOT (
                  c.relkind IN ('v', 'm')
                  AND EXISTS (
                      SELECT 1 FROM pg_depend d
                      WHERE d.classid = 'pg_class'::regclass
                        AND d.objid = c.oid
                        AND d.deptype = 'e'
                  )
              )
              AND a.attnum > 0
              AND NOT a.attisdropped
              {schema_cond}
            ORDER BY n.nspname, c.relname, a.attnum
        """,
            schema_params,
            timeout_s=timeout_s,
        )

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """Return recent queries from ``pg_stat_activity``.

        Uses ``state_change`` as ``end_time`` and filters to this database and
        the last ``hours`` hours. Excludes the current backend and rows with no
        recorded query.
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
                  AND datname = current_database()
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
            JOIN pg_namespace n ON n.nspname = v.table_schema
            JOIN pg_class c ON c.relnamespace = n.oid AND c.relname = v.table_name
            WHERE v.table_schema NOT IN ('pg_catalog', 'information_schema')
              -- Skip views an extension owns (see get_tables).
              AND NOT EXISTS (
                  SELECT 1 FROM pg_depend d
                  WHERE d.classid = 'pg_class'::regclass
                    AND d.objid = c.oid
                    AND d.deptype = 'e'
              )
              {schema_cond}
            ORDER BY v.table_schema, v.table_name
        """,
            schema_params,
        )

    def get_pks(self) -> pd.DataFrame:
        """One row per column of every primary key, in key order.

        Read from ``pg_constraint`` for the reason :meth:`get_fks` is:
        ``information_schema.table_constraints`` hides constraints from a role
        that only holds ``SELECT``. A read-only catalog user saw no primary keys
        at all, and since a refresh resets every table's key before writing the
        ones it read, each refresh cleared them without an error.

        ``conkey`` lists the key's columns in declared order, so the array
        subscript is the column's position within the key. The subscript comes
        from ``generate_series`` rather than ``unnest ... WITH ORDINALITY``
        because ``CROSS JOIN LATERAL`` is a syntax error on Redshift, which this
        connector also serves; see :data:`_KEY_POSITIONS`.
        """
        schema_cond, schema_params = self._schema_clause("ns.nspname")
        return self.execute(
            f"""
            SELECT
                ns.nspname          AS table_schema,
                rel.relname         AS table_name,
                col.attname         AS column_name,
                key.i               AS ordinal_position
            FROM (
                SELECT conrelid, conkey
                FROM pg_constraint
                WHERE contype = 'p'
            ) con
            CROSS JOIN generate_series(1, {_KEY_POSITIONS}) AS key(i)
            JOIN pg_class rel     ON rel.oid = con.conrelid
            JOIN pg_namespace ns  ON ns.oid = rel.relnamespace
            JOIN pg_attribute col ON col.attrelid = con.conrelid
                                 AND col.attnum = con.conkey[key.i]
            WHERE ns.nspname NOT IN ('pg_catalog', 'information_schema')
              {schema_cond}
            ORDER BY table_schema, table_name, ordinal_position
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
        in declared order; indexing both with the same subscript zips them by
        position (``generate_series`` instead of ``LATERAL unnest`` for
        Redshift, as in :meth:`get_pks`). Foreign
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
                ref_col.attname  AS referenced_column,
                con.conname      AS constraint_name
            FROM (
                SELECT conname, conrelid, confrelid, conkey, confkey
                FROM pg_constraint
                WHERE contype = 'f'
            ) con
            CROSS JOIN generate_series(1, {_KEY_POSITIONS}) AS key(i)
            JOIN pg_class src         ON src.oid = con.conrelid
            JOIN pg_namespace src_ns  ON src_ns.oid = src.relnamespace
            JOIN pg_attribute src_col ON src_col.attrelid = con.conrelid
                                     AND src_col.attnum = con.conkey[key.i]
            JOIN pg_class ref         ON ref.oid = con.confrelid
            JOIN pg_namespace ref_ns  ON ref_ns.oid = ref.relnamespace
            JOIN pg_attribute ref_col ON ref_col.attrelid = con.confrelid
                                     AND ref_col.attnum = con.confkey[key.i]
            WHERE src_ns.nspname NOT IN ('pg_catalog', 'information_schema')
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
