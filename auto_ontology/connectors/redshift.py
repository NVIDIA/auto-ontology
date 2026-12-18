# SPDX-FileCopyrightText: Copyright (c) 2026 Mingdong Tan
# SPDX-License-Identifier: Apache-2.0

"""Amazon Redshift connector: :class:`PostgresDatabase` with Redshift's differences.

Redshift speaks the Postgres wire protocol and keeps most of ``pg_catalog``, so
everything that works on both stays inherited, including the key queries. What
this class changes is what Redshift does differently:

* **Dialect.** ``dialect`` is ``"redshift"``, so the agent is prompted for
  Redshift SQL and sqlglot rewrites for it. Through the Postgres connector the
  agent wrote ``FILTER (WHERE ...)``, ``STRING_AGG``, ``DISTINCT ON`` and
  ``make_interval``, all of which Redshift rejects.
* **Encoding.** Redshift reports its client encoding as ``UNICODE``, a name
  psycopg cannot decode, so every connection fails until the pool times out.
  ``client_encoding=UTF8`` is requested on the connection.
* **Catalog columns.** ``pg_class`` has no ``relispartition`` (Redshift has no
  partition children), and window functions are rejected on catalog tables, so
  ordinals are numbered in pandas.
* **Late-binding views** (``CREATE VIEW ... WITH NO SCHEMA BINDING``) have no
  rows in ``pg_attribute``; their columns are read from ``svv_columns``.
* **Statement timeout.** The setting takes milliseconds as a plain integer
  (``'30000ms'`` is rejected), and a fired timeout reports "Query cancelled on
  user's request".
* **Query history** is in ``sys_query_history``; ``pg_stat_activity`` has no
  ``state_change`` there.
"""

from __future__ import annotations

import logging
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd
import psycopg

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.postgres import PostgresDatabase

logger = logging.getLogger(__name__)

# Rows of query history read per ingest, newest first. sys_query_history keeps
# about a week; on a busy cluster that is far more than join hints need, and
# reading it all would stall ingest.
QUERY_HISTORY_LIMIT = 10_000

_SCHEMES = ("redshift", "redshift+psycopg")


def to_libpq_url(connection_string: str) -> str:
    """``redshift://…`` as the ``postgresql://…`` URL libpq accepts, with UTF8.

    An explicit ``client_encoding`` is kept; anything else in the query string
    is passed through unchanged.
    """
    parts = urlsplit(connection_string)
    scheme = parts.scheme.lower()
    if scheme not in _SCHEMES:
        raise ValueError(
            f"Not a Redshift connection string (scheme {parts.scheme!r}); "
            "expected redshift://USER:PASSWORD@HOST:5439/DBNAME"
        )
    query = parse_qsl(parts.query, keep_blank_values=True)
    if not any(name == "client_encoding" for name, _ in query):
        query.append(("client_encoding", "UTF8"))
    return urlunsplit(parts._replace(scheme="postgresql", query=urlencode(query)))


class RedshiftDatabase(PostgresDatabase):
    """Concrete :class:`SQLDatabase` for Amazon Redshift (provisioned or Serverless).

    Parameters
    ----------
    connection_string:
        ``redshift://USER:PASSWORD@HOST:5439/DBNAME``. Query parameters are
        passed to libpq as they are, for example ``sslmode=require``.
    """

    def __init__(self, connection_string: str) -> None:
        super().__init__(to_libpq_url(connection_string))

    @property
    def dialect(self) -> str:
        """Return this engine's sqlglot dialect name. See ``CONNECTOR_REGISTRY``."""
        return "redshift"

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def _statement_timeout_value(self, timeout_s: float) -> str:
        # Redshift accepts only an integer number of milliseconds: a unit
        # suffix fails with 'parameter "statement_timeout" requires an integer
        # value', so every capped statement would fail before it ran.
        return str(max(1, int(timeout_s * 1000)))

    def _is_statement_timeout(self, exc: psycopg.errors.QueryCanceled) -> bool:
        # Redshift words a fired statement_timeout as a user cancel. execute()
        # only asks when it set a timeout itself.
        return (
            super()._is_statement_timeout(exc) or "query cancelled" in str(exc).lower()
        )

    # ------------------------------------------------------------------
    # Schema introspection
    # ------------------------------------------------------------------

    _relation_filter = """
              AND c.relkind IN ('r', 'v', 'm')
              AND has_table_privilege(c.oid, 'SELECT')"""

    def get_tables(self) -> pd.DataFrame:
        """Every relation the user can query, one row each.

        As :meth:`PostgresDatabase.get_tables`, without ``relispartition``,
        which Redshift's ``pg_class`` does not have.
        """
        return self.execute(f"""
            SELECT
                n.nspname   AS table_schema,
                c.relname   AS table_name,
                CASE c.relkind
                    WHEN 'v' THEN '{TableTypes.VIEW}'
                    WHEN 'm' THEN '{TableTypes.MATERIALIZED_VIEW}'
                    ELSE '{TableTypes.BASE_TABLE}'
                END AS table_type
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname NOT IN ('pg_catalog', 'information_schema')
              AND n.nspname NOT LIKE 'pg\\_%'{self._relation_filter}
            ORDER BY n.nspname, c.relname
        """)

    def get_columns(self, timeout_s: float | None = None) -> pd.DataFrame:
        """Columns for every relation :meth:`get_tables` returns.

        Read from ``pg_attribute`` as :meth:`PostgresDatabase.get_columns`
        does, with two Redshift differences:

        * ``row_number() OVER (...)`` is rejected on catalog tables, so
          ``ordinal_position`` is numbered here instead. It counts live columns
          in ``attnum`` order, so dropped columns leave no gaps, as before.
        * A late-binding view has no rows in ``pg_attribute``. Its columns come
          from ``svv_columns``, which resolves them by reading the view's
          definition; only views with no columns are looked up there, because
          ``svv_columns`` is slow on a large cluster. A view it cannot resolve
          either (its source is gone, or the user cannot read it) keeps no
          columns.
        """
        frame = self.execute(
            f"""
            SELECT
                n.nspname                        AS table_schema,
                c.relname                        AS table_name,
                a.attname                        AS column_name,
                format_type(a.atttypid, NULL)    AS data_type,
                NOT a.attnotnull                 AS is_nullable
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname NOT IN ('pg_catalog', 'information_schema')
              AND n.nspname NOT LIKE 'pg\\_%'{self._relation_filter}
              AND a.attnum > 0
              AND NOT a.attisdropped
            ORDER BY n.nspname, c.relname, a.attnum
        """,
            timeout_s=timeout_s,
        )
        frame["ordinal_position"] = (
            frame.groupby(["table_schema", "table_name"], sort=False).cumcount() + 1
        )
        late_bound = self._late_binding_view_columns(timeout_s)
        if late_bound.empty:
            return frame
        return pd.concat([frame, late_bound], ignore_index=True)

    def _late_binding_view_columns(self, timeout_s: float | None) -> pd.DataFrame:
        """Columns of readable views that have none in ``pg_attribute``."""
        columns = [
            "table_schema",
            "table_name",
            "column_name",
            "data_type",
            "is_nullable",
            "ordinal_position",
        ]
        views = self.execute(
            """
            SELECT n.nspname AS table_schema, c.relname AS table_name
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE c.relkind = 'v'
              AND n.nspname NOT IN ('pg_catalog', 'information_schema')
              AND n.nspname NOT LIKE 'pg\\_%'
              AND has_table_privilege(c.oid, 'SELECT')
              AND NOT EXISTS (
                  SELECT 1 FROM pg_attribute a
                  WHERE a.attrelid = c.oid AND a.attnum > 0
              )
        """,
            timeout_s=timeout_s,
        )
        if views.empty:
            return pd.DataFrame(columns=columns)
        names = [f"{s}.{t}" for s, t in zip(views["table_schema"], views["table_name"])]
        found = self.execute(
            """
            SELECT
                table_schema,
                table_name,
                column_name,
                data_type,
                is_nullable,
                ordinal_position
            FROM svv_columns
            WHERE table_schema = ANY(%s)
              AND table_schema || '.' || table_name = ANY(%s)
            ORDER BY table_schema, table_name, ordinal_position
            """,
            [sorted(set(views["table_schema"])), names],
            timeout_s=timeout_s,
        )
        missing = (
            len(views)
            - found[["table_schema", "table_name"]].drop_duplicates().shape[0]
        )
        if missing:
            logger.debug(
                "%d late-binding view(s) have no columns in svv_columns either; "
                "they are catalogued without columns",
                missing,
            )
        if found.empty:
            return pd.DataFrame(columns=columns)
        # svv_columns reports nullability as 'YES'/'NO', or NULL for a
        # late-binding view, where it cannot know; unknown is treated as
        # nullable, the safe reading for predicates.
        found["is_nullable"] = found["is_nullable"].map(
            lambda value: str(value).upper() != "NO"
        )
        found["ordinal_position"] = (
            found.groupby(["table_schema", "table_name"], sort=False).cumcount() + 1
        )
        return found[columns]

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """Recent successful ``SELECT`` statements from ``sys_query_history``.

        ``query_text`` there is cut at 4,000 characters, which is enough for the
        join hints extracted from it. At most :data:`QUERY_HISTORY_LIMIT` rows,
        newest first. Catalog lookups are left out.
        """
        try:
            return self.execute(
                f"""
                SELECT
                    end_time   AS end_time,
                    query_text AS query_text
                FROM sys_query_history
                WHERE query_type = 'SELECT'
                  AND status = 'success'
                  AND end_time >= dateadd(hour, -%s, getdate())
                  AND query_text NOT ILIKE '%%pg_catalog%%'
                  AND query_text NOT ILIKE '%%information_schema%%'
                  AND query_text NOT ILIKE '%%svv_%%'
                ORDER BY end_time DESC
                LIMIT {QUERY_HISTORY_LIMIT}
                """,
                [int(hours)],
            )
        except psycopg.Error:
            return pd.DataFrame(columns=["end_time", "query_text"])
