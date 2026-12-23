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
* **Descriptions** (``COMMENT ON``) are joined from ``pg_description`` rather
  than read with ``col_description`` per row, which is several times slower on
  a large cluster.
"""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import parse_qsl, urlsplit, urlunsplit

import pandas as pd
import psycopg

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.postgres import PostgresDatabase

logger = logging.getLogger(__name__)

_COLUMN_FIELDS = [
    "table_schema",
    "table_name",
    "column_name",
    "data_type",
    "is_nullable",
    "ordinal_position",
    "description",
]

# Rows of query history read per ingest, newest first. sys_query_history keeps
# about a week; on a busy cluster that is far more than join hints need, and
# reading it all would stall ingest.
QUERY_HISTORY_LIMIT = 10_000

_SCHEMES = ("redshift", "redshift+psycopg")

# How Redshift words a fired statement_timeout: "Query cancelled on user's
# request" on the clusters tested, "Query (150) canceled on user's request" in
# the AWS documentation. Both spellings, with or without the query id.
_CANCEL_MESSAGE = re.compile(r"\bquery\s+(?:\(\d+\)\s+)?cancell?ed\b", re.IGNORECASE)


# TLS modes the connection form offers. libpq's own default, ``prefer``, falls
# back to plaintext and never checks the certificate, so a Redshift URL that
# names no ``sslmode`` gets ``require`` instead (Redshift accepts TLS on every
# endpoint). ``verify-full`` is not the default because a cluster reached
# through a private IP or VPC endpoint presents a certificate for its public
# name, and the connection would fail before anything else could be checked.
SSL_MODES = ("require", "verify-full")
DEFAULT_SSL_MODE = "require"


def to_libpq_url(connection_string: str) -> str:
    """``redshift://…`` as the ``postgresql://…`` URL libpq accepts.

    Adds ``client_encoding=UTF8`` and ``sslmode=require`` unless the URL sets
    them; anything else in the query string (``sslrootcert``, ``sslmode``,
    ...) is passed through unchanged.
    """
    parts = urlsplit(connection_string)
    scheme = parts.scheme.lower()
    if scheme not in _SCHEMES:
        raise ValueError(
            f"Not a Redshift connection string (scheme {parts.scheme!r}); "
            "expected redshift://USER:PASSWORD@HOST:5439/DBNAME"
        )
    # The caller's query string is kept byte for byte and only appended to:
    # re-encoding it would turn a percent-encoded space into '+', which libpq
    # does not decode as a space (a certificate path would stop resolving).
    # Names are only read here, to see what is already set.
    names = {name for name, _ in parse_qsl(parts.query, keep_blank_values=True)}
    added = []
    if "client_encoding" not in names:
        added.append("client_encoding=UTF8")
    if "sslmode" not in names:
        added.append(f"sslmode={DEFAULT_SSL_MODE}")
    query = "&".join(part for part in (parts.query, *added) if part)
    return urlunsplit(parts._replace(scheme="postgresql", query=query))


class RedshiftDatabase(PostgresDatabase):
    """Concrete :class:`SQLDatabase` for Amazon Redshift (provisioned or Serverless).

    Parameters
    ----------
    connection_string:
        ``redshift://USER:PASSWORD@HOST:5439/DBNAME``. Query parameters are
        passed to libpq as they are, for example
        ``sslmode=verify-full&sslrootcert=system``; without ``sslmode`` the
        connection uses ``require``.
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
        return super()._is_statement_timeout(exc) or bool(
            _CANCEL_MESSAGE.search(str(exc))
        )

    # ------------------------------------------------------------------
    # Schema introspection
    # ------------------------------------------------------------------

    _relation_filter = """
              AND c.relkind IN ('r', 'v', 'm')
              AND has_table_privilege(c.oid, 'SELECT')"""

    # Views with no rows in pg_attribute: late-binding views (``WITH NO SCHEMA
    # BINDING``). Kept free of leader-node-only functions such as
    # has_table_privilege, because it is also joined to svv_columns, which runs
    # on the compute nodes; Redshift rejects a statement that mixes the two.
    _late_binding_views = """
            SELECT n.nspname AS table_schema, c.relname AS table_name
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE c.relkind = 'v'
              AND n.nspname NOT IN ('pg_catalog', 'information_schema')
              AND n.nspname NOT LIKE 'pg\\_%'
              AND NOT EXISTS (
                  SELECT 1 FROM pg_attribute a
                  WHERE a.attrelid = c.oid AND a.attnum > 0
              )"""

    def get_tables(self) -> pd.DataFrame:
        """Every relation the user can query and describe, one row each.

        As :meth:`PostgresDatabase.get_tables`, without ``relispartition``,
        which Redshift's ``pg_class`` does not have. A late-binding view that
        ``svv_columns`` cannot resolve either (its source is gone, or the user
        cannot read it) is left out, because it has no columns to catalogue
        and :func:`auto_ontology.catalog.extract.create_dataframe` refuses a
        listed relation without columns.

        ``description`` is the relation's ``COMMENT ON``, or NULL, as in
        :meth:`PostgresDatabase.get_tables`.

        Starts an extraction (``create_dataframe`` calls it first): the
        late-binding view lookup made here is handed once to
        :meth:`get_columns` and once to :meth:`get_views`, so ``svv_columns``
        is read once per extraction and never reused by a later call.
        """
        tables = self.execute(f"""
            SELECT
                n.nspname   AS table_schema,
                c.relname   AS table_name,
                CASE c.relkind
                    WHEN 'v' THEN '{TableTypes.VIEW}'
                    WHEN 'm' THEN '{TableTypes.MATERIALIZED_VIEW}'
                    ELSE '{TableTypes.BASE_TABLE}'
                END AS table_type,
                d.description AS description
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            LEFT JOIN pg_description d
                   ON d.objoid = c.oid
                  AND d.classoid = 'pg_class'::regclass
                  AND d.objsubid = 0
            WHERE n.nspname NOT IN ('pg_catalog', 'information_schema')
              AND n.nspname NOT LIKE 'pg\\_%'{self._relation_filter}
            ORDER BY n.nspname, c.relname
        """)
        found, unresolved = self._read_late_binding_views()
        self._late_bound_columns = found
        self._late_bound_unresolved = unresolved
        if tables.empty or not unresolved:
            return tables
        keys = list(zip(tables["table_schema"], tables["table_name"]))
        keep = [key not in unresolved for key in keys]
        dropped = len(keys) - sum(keep)
        if dropped:
            logger.info(
                "%d late-binding view(s) left out: svv_columns cannot resolve "
                "their columns (source dropped or not readable)",
                dropped,
            )
        return tables[keep].reset_index(drop=True)

    def get_columns(self, timeout_s: float | None = None) -> pd.DataFrame:
        """Columns for every relation :meth:`get_tables` returns.

        Read from ``pg_attribute`` as :meth:`PostgresDatabase.get_columns`
        does, with two Redshift differences:

        * ``row_number() OVER (...)`` is rejected on catalog tables, so
          ``ordinal_position`` is numbered here instead. It counts live columns
          in ``attnum`` order, so dropped columns leave no gaps, as before.
        * A late-binding view has no rows in ``pg_attribute``. Its columns come
          from ``svv_columns``, which resolves them by reading the view's
          definition.

        ``description`` is the column's ``COMMENT ON``, or NULL. It is joined
        from ``pg_description``: ``col_description`` per row took 16.7 s
        against 2.4 s for the join on a cluster with about 196,000 columns.
        """
        frame = self.execute(
            f"""
            SELECT
                n.nspname                        AS table_schema,
                c.relname                        AS table_name,
                a.attname                        AS column_name,
                format_type(a.atttypid, NULL)    AS data_type,
                NOT a.attnotnull                 AS is_nullable,
                d.description                    AS description
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            LEFT JOIN pg_description d
                   ON d.objoid = c.oid
                  AND d.classoid = 'pg_class'::regclass
                  AND d.objsubid = a.attnum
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
        frame = frame.reindex(columns=_COLUMN_FIELDS)
        late_bound = self._take("_late_bound_columns")
        if late_bound is None:
            late_bound, _ = self._read_late_binding_views(timeout_s)
        if late_bound.empty:
            return frame
        return pd.concat([frame, late_bound], ignore_index=True)

    def _take(self, name: str) -> Any:
        """The part of the lookup :meth:`get_tables` left under *name*, once.

        Cleared as it is taken, so a later call on a long-lived connector (a
        per-table refresh, say) reads ``svv_columns`` again instead of reusing
        an answer from an earlier extraction.
        """
        value = getattr(self, name, None)
        setattr(self, name, None)
        return value

    def _readable_late_binding_views(
        self, timeout_s: float | None = None
    ) -> set[tuple[str, str]]:
        """Late-binding views the user can ``SELECT`` from, as (schema, name).

        A catalog-only statement, so ``has_table_privilege`` runs on the leader
        node with nothing else.
        """
        views = self.execute(
            self._late_binding_views
            + "\n              AND has_table_privilege(c.oid, 'SELECT')",
            timeout_s=timeout_s,
        )
        if views.empty:
            return set()
        return set(zip(views["table_schema"], views["table_name"]))

    def _read_late_binding_views(
        self, timeout_s: float | None = None
    ) -> tuple[pd.DataFrame, set[tuple[str, str]]]:
        """Columns of readable views that have none in ``pg_attribute``, and the
        readable ones ``svv_columns`` resolves no columns for.

        Two statements, because ``has_table_privilege`` (leader node only) and
        ``svv_columns`` (compute nodes) cannot share one: the readable views
        come from the catalog first, then ``svv_columns`` is joined to the
        late-binding views on schema and name as separate values, with no
        parameter, and its rows are kept only for the readable ones.
        ``svv_columns`` is slow on a large cluster (about 35 s for some 700
        views on ~11k tables), which is why :meth:`get_tables` hands its answer
        on instead of each method reading it.
        """
        readable = self._readable_late_binding_views(timeout_s)
        found = pd.DataFrame(columns=_COLUMN_FIELDS)
        if readable:
            found = self.execute(
                f"""
                SELECT
                    s.table_schema,
                    s.table_name,
                    s.column_name,
                    s.data_type,
                    s.is_nullable,
                    s.ordinal_position,
                    s.remarks AS description
                FROM svv_columns s
                JOIN ({self._late_binding_views}
                ) v
                  ON v.table_schema = s.table_schema
                 AND v.table_name = s.table_name
                ORDER BY s.table_schema, s.table_name, s.ordinal_position
                """,
                timeout_s=timeout_s,
            )
        if found.empty:
            found = pd.DataFrame(columns=_COLUMN_FIELDS)
        else:
            keep = [
                key in readable
                for key in zip(found["table_schema"], found["table_name"])
            ]
            found = found[keep].reset_index(drop=True)
            # svv_columns reports nullability as 'YES'/'NO', or NULL for a
            # late-binding view, where it cannot know; unknown is treated as
            # nullable, the safe reading for predicates.
            found["is_nullable"] = found["is_nullable"].map(
                lambda value: str(value).upper() != "NO"
            )
            found["ordinal_position"] = (
                found.groupby(["table_schema", "table_name"], sort=False).cumcount() + 1
            )
            found = found.reindex(columns=_COLUMN_FIELDS)
        described = set(zip(found["table_schema"], found["table_name"]))
        return found, {key for key in readable if key not in described}

    def get_views(self) -> pd.DataFrame:
        """View definitions, as :meth:`PostgresDatabase.get_views`.

        ``information_schema.views`` lists every view, so the late-binding views
        :meth:`get_tables` leaves out (no columns anywhere) are left out here
        too: :func:`auto_ontology.catalog.extract.create_dataframe` refuses a
        listed relation without columns.
        """
        views = super().get_views()
        unresolved = self._take("_late_bound_unresolved")
        if unresolved is None:
            _, unresolved = self._read_late_binding_views()
        if views.empty or not unresolved:
            return views
        keep = [
            key not in unresolved
            for key in zip(views["table_schema"], views["table_name"])
        ]
        return views[keep].reset_index(drop=True)

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """Recent successful ``SELECT`` statements from ``sys_query_history``.

        Only statements run in the connected database: the rows carry no
        database of their own once read, and a join run elsewhere would be
        parsed against this database's schemas. ``query_text`` there is cut at
        4,000 characters, which is enough for the join hints extracted from it.
        At most :data:`QUERY_HISTORY_LIMIT` rows, newest first. Catalog lookups
        are left out.

        A user who may not read the view (``InsufficientPrivilege``), or a
        cluster without it (``UndefinedTable``), gets no query hints and a
        warning; any other error (authentication, a dropped connection, a
        statement timeout) is raised, so it is not mistaken for an empty
        history.
        """
        try:
            return self.execute(
                f"""
                SELECT
                    end_time   AS end_time,
                    query_text AS query_text
                FROM sys_query_history
                WHERE database_name = %s
                  AND query_type = 'SELECT'
                  AND status = 'success'
                  AND end_time >= dateadd(hour, -%s, getdate())
                  AND query_text NOT ILIKE '%%pg_catalog%%'
                  AND query_text NOT ILIKE '%%information_schema%%'
                  AND query_text NOT ILIKE '%%svv_%%'
                ORDER BY end_time DESC
                LIMIT {QUERY_HISTORY_LIMIT}
                """,
                [self.database_name, int(hours)],
            )
        except (
            psycopg.errors.InsufficientPrivilege,
            psycopg.errors.UndefinedTable,
        ) as exc:
            logger.warning(
                "Redshift query history not read, so no join hints from it: %s",
                type(exc).__name__,
            )
            return pd.DataFrame(columns=["end_time", "query_text"])
