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
* **Schemas.** External (Spectrum) schemas are not offered by
  :meth:`get_schemas`, since nothing in them is catalogued. A schema allowlist
  (``?schemas=`` or the picker) scopes every introspection query, as for
  Postgres.
* **Statement timeout.** The setting takes milliseconds as a plain integer
  (``'30000ms'`` is rejected). A fired timeout reports "Query cancelled on
  user's request", the same words as a cancel by an administrator or a WLM
  rule, so it only counts as the timeout once the cap has run out.
* **Query history** is in ``sys_query_history``; ``pg_stat_activity`` has no
  ``state_change`` there. Its ``query_text`` has newlines escaped as ``\\n``,
  and its ``end_time`` is UTC.
* **Descriptions** (``COMMENT ON``) are joined from ``pg_description`` rather
  than read with ``col_description`` per row, which is several times slower on
  a large cluster.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlsplit, urlunsplit

import pandas as pd
import psycopg
from psycopg.conninfo import conninfo_to_dict

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.base import _OWN_CAP_FRACTION
from auto_ontology.connectors.postgres import (
    PostgresDatabase,
    _parse_schemas_from_url,
)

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

# How Redshift words a cancelled query: "Query cancelled on user's request" on
# the clusters tested, "Query (150) canceled on user's request" in the AWS
# documentation. Both spellings, with or without the query id. A fired
# statement_timeout, an administrator's CANCEL and a WLM abort all read the
# same, so the message alone does not say which; see _is_statement_timeout.
_CANCEL_MESSAGE = re.compile(r"\bquery\s+(?:\(\d+\)\s+)?cancell?ed\b", re.IGNORECASE)

# sys_query_history stores query_text with control characters escaped: a
# newline as the two characters "\n", a carriage return as "\r" and a
# backslash as "\\" (checked on a cluster; tabs are kept as they are).
_HISTORY_ESCAPE = re.compile(r"\\([\\nr])")
_HISTORY_UNESCAPED = {"\\": "\\", "n": "\n", "r": "\r"}


def _unescape_history_text(text: str) -> str:
    """``query_text`` from ``sys_query_history`` as the SQL that was run."""
    return _HISTORY_ESCAPE.sub(lambda m: _HISTORY_UNESCAPED[m.group(1)], text)


# TLS modes the connection form offers. libpq's own default, ``prefer``, falls
# back to plaintext and never checks the certificate, so a Redshift URL that
# names no ``sslmode`` gets ``require`` instead (Redshift accepts TLS on every
# endpoint). ``verify-full`` is not the default because a cluster reached
# through a private IP or VPC endpoint presents a certificate for its public
# name, and the connection would fail before anything else could be checked.
SSL_MODES = ("require", "verify-full")
DEFAULT_SSL_MODE = "require"
# Any sslmode libpq accepts that still encrypts. ``disable``, ``allow`` and
# ``prefer`` can send the password in plaintext, so a URL that asks for one of
# them (pasted, or in CONNECTION_STRINGS) is refused rather than passed on.
_ENCRYPTED_SSL_MODES = frozenset({"require", "verify-ca", "verify-full"})


def to_libpq_url(connection_string: str) -> str:
    """``redshift://…`` as the ``postgresql://…`` URL libpq accepts.

    Adds ``client_encoding=UTF8`` and ``sslmode=require`` unless the URL sets
    them; anything else in the query string (``sslrootcert``, ``sslmode``,
    ...) is passed through unchanged. The URL is refused unless the
    ``sslmode`` libpq will use encrypts, and is the one the URL asked for.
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
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    names = {name for name, _ in pairs}
    added = []
    if "client_encoding" not in names:
        added.append("client_encoding=UTF8")
    if "sslmode" not in names:
        added.append(f"sslmode={DEFAULT_SSL_MODE}")
    query = "&".join(part for part in (parts.query, *added) if part)
    url = urlunsplit(parts._replace(scheme="postgresql", query=query))
    _check_effective_ssl_mode(url, pairs)
    return url


def _check_effective_ssl_mode(url: str, pairs: list[tuple[str, str]]) -> None:
    """Refuse *url* unless the ``sslmode`` libpq resolves from it is safe.

    The raw ``sslmode`` parameter is not enough: libpq also maps the
    deprecated ``requiressl`` and ``ssl`` onto ``sslmode``, and the later one
    wins. ``sslmode=require&requiressl=0`` connects with ``prefer``, and
    ``sslmode=verify-full&ssl=true`` with ``require``, which no longer checks
    the certificate. So the value libpq itself parses out is checked: it must
    encrypt, and it must be the last ``sslmode`` the URL names.
    """
    # libpq rejects the ingestion-only ``schemas`` parameter; the Postgres
    # connector strips it before connecting, so it is stripped here too.
    _, libpq_url = _parse_schemas_from_url(url)
    effective = (conninfo_to_dict(libpq_url).get("sslmode") or "").strip().lower()
    if effective not in _ENCRYPTED_SSL_MODES:
        raise ValueError(
            f"Redshift sslmode must be one of {sorted(_ENCRYPTED_SSL_MODES)} "
            f"(the URL resolves to {effective!r}): the others can send the "
            "password unencrypted"
        )
    asked = [value.strip().lower() for name, value in pairs if name == "sslmode"]
    if asked and asked[-1] != effective:
        raise ValueError(
            f"Redshift URL asks for sslmode={asked[-1]!r}, but another "
            f"parameter (requiressl or ssl) turns it into {effective!r}; "
            "remove it"
        )


class RedshiftDatabase(PostgresDatabase):
    """Concrete :class:`SQLDatabase` for Amazon Redshift (provisioned or Serverless).

    Parameters
    ----------
    connection_string:
        ``redshift://USER:PASSWORD@HOST:5439/DBNAME``. Query parameters are
        passed to libpq as they are, for example
        ``sslmode=verify-full&sslrootcert=system``; without ``sslmode`` the
        connection uses ``require``. ``schemas=s1,s2`` is an ingestion
        allowlist, as for :class:`PostgresDatabase`.
    schemas:
        Optional ingestion allowlist. When non-empty, overrides any
        ``?schemas=...`` query parameter on *connection_string*.
    """

    def __init__(
        self, connection_string: str, schemas: list[str] | None = None
    ) -> None:
        super().__init__(to_libpq_url(connection_string), schemas=schemas)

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

    def _is_statement_timeout(
        self,
        exc: psycopg.errors.QueryCanceled,
        timeout_s: float,
        elapsed_s: float,
    ) -> bool:
        # Redshift words a fired statement_timeout as a user cancel, and an
        # administrator's CANCEL or a WLM abort the same way (checked on a
        # cluster: identical text, SQLSTATE 57014, no detail). Only a cancel
        # that came once the cap had run out is read as the timeout; an earlier
        # one is raised as it is, so the agent is not told its query was slow.
        # The margin is the one StatementTimeout uses to tell an engine's own
        # lower cap from ours. execute() only asks when it set a timeout.
        if super()._is_statement_timeout(exc, timeout_s, elapsed_s):
            return True
        return bool(_CANCEL_MESSAGE.search(str(exc))) and (
            elapsed_s >= timeout_s * _OWN_CAP_FRACTION
        )

    # ------------------------------------------------------------------
    # Schema introspection
    # ------------------------------------------------------------------

    _relation_filter = """
              AND c.relkind IN ('r', 'v', 'm')
              AND has_table_privilege(c.oid, 'SELECT')"""

    # User schemas, as PostgresDatabase.get_schemas reads them. ``left`` rather
    # than ``NOT LIKE 'pg\\_%'``: a statement that carries the schema allowlist
    # as a parameter cannot hold a bare '%', and Redshift reads the backslash
    # as a string escape, which left '_' a wildcard there.
    _user_schema = """n.nspname NOT IN ('pg_catalog', 'information_schema')
              AND left(n.nspname, 3) <> 'pg_'"""

    def _late_binding_views(self) -> tuple[str, list | None]:
        """Views with no rows in ``pg_attribute`` (late-binding views,
        ``WITH NO SCHEMA BINDING``) in the schema allowlist, and its params.

        Kept free of leader-node-only functions such as
        ``has_table_privilege``, because it is also joined to ``svv_columns``,
        which runs on the compute nodes; Redshift rejects a statement that
        mixes the two.
        """
        schema_cond, schema_params = self._schema_clause("n.nspname")
        sql = f"""
            SELECT n.nspname AS table_schema, c.relname AS table_name
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE {self._user_schema}
              AND c.relkind = 'v'
              AND NOT EXISTS (
                  SELECT 1 FROM pg_attribute a
                  WHERE a.attrelid = c.oid AND a.attnum > 0
              )
              {schema_cond}"""
        return sql, schema_params

    def get_schemas(self) -> list[str]:
        """User schemas the user can use, for the schema picker.

        As :meth:`PostgresDatabase.get_schemas`, without external (Spectrum)
        schemas: their tables are not in ``pg_class``, so nothing in them is
        catalogued, and picking one would ingest nothing.
        """
        frame = self.execute(f"""
            SELECT n.nspname AS schema_name
            FROM pg_namespace n
            WHERE {self._user_schema}
              AND has_schema_privilege(n.oid, 'USAGE')
              AND NOT EXISTS (
                  SELECT 1 FROM pg_external_schema e WHERE e.esoid = n.oid
              )
            ORDER BY n.nspname
        """)
        if frame.empty:
            return []
        return [str(name) for name in frame["schema_name"].tolist()]

    def get_relations(
        self, timeout_s: float | None = None
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Tables, columns and views of one extraction, with one lookup.

        :func:`auto_ontology.catalog.extract.create_dataframe` calls this
        instead of :meth:`get_tables`, :meth:`get_columns` and
        :meth:`get_views` when a connector has it. The late-binding views are
        looked up once and passed to the three reads, so ``svv_columns`` (slow
        on a large cluster: about 35 s for some 700 views on ~11k tables) is
        read once per extraction, and nothing is kept on the connector between
        calls: overlapping extractions on a shared connector, or one that fails
        halfway, cannot hand a lookup to another call.
        """
        tables = self._read_tables()
        late_bound, unresolved = self._read_late_binding_views(timeout_s)
        columns = self._read_columns(timeout_s)
        views = super().get_views()
        return (
            self._without_unresolved(tables, unresolved, log=True),
            self._with_late_bound(columns, late_bound),
            self._without_unresolved(views, unresolved),
        )

    def get_tables(self) -> pd.DataFrame:
        """Every relation the user can query and describe, one row each.

        As :meth:`PostgresDatabase.get_tables`, without ``relispartition``,
        which Redshift's ``pg_class`` does not have. A late-binding view that
        ``svv_columns`` cannot resolve either (its source is gone, or the user
        cannot read it) is left out, because it has no columns to catalogue
        and :func:`auto_ontology.catalog.extract.create_dataframe` refuses a
        listed relation without columns.

        ``description`` is the relation's ``COMMENT ON``, or NULL, as in
        :meth:`PostgresDatabase.get_tables`. Called on its own, this looks the
        late-binding views up itself; an extraction reads them once, through
        :meth:`get_relations`.
        """
        tables = self._read_tables()
        _, unresolved = self._read_late_binding_views()
        return self._without_unresolved(tables, unresolved, log=True)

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
        columns = self._read_columns(timeout_s)
        late_bound, _ = self._read_late_binding_views(timeout_s)
        return self._with_late_bound(columns, late_bound)

    def get_views(self) -> pd.DataFrame:
        """View definitions, as :meth:`PostgresDatabase.get_views`.

        ``information_schema.views`` lists every view, so the late-binding views
        :meth:`get_tables` leaves out (no columns anywhere) are left out here
        too: :func:`auto_ontology.catalog.extract.create_dataframe` refuses a
        listed relation without columns.
        """
        views = super().get_views()
        _, unresolved = self._read_late_binding_views()
        return self._without_unresolved(views, unresolved)

    def _read_tables(self) -> pd.DataFrame:
        schema_cond, schema_params = self._schema_clause("n.nspname")
        return self.execute(
            f"""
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
            WHERE {self._user_schema}{self._relation_filter}
              {schema_cond}
            ORDER BY n.nspname, c.relname
        """,
            schema_params,
        )

    def _read_columns(self, timeout_s: float | None = None) -> pd.DataFrame:
        schema_cond, schema_params = self._schema_clause("n.nspname")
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
            WHERE {self._user_schema}{self._relation_filter}
              AND a.attnum > 0
              AND NOT a.attisdropped
              {schema_cond}
            ORDER BY n.nspname, c.relname, a.attnum
        """,
            schema_params,
            timeout_s=timeout_s,
        )
        frame["ordinal_position"] = (
            frame.groupby(["table_schema", "table_name"], sort=False).cumcount() + 1
        )
        return frame.reindex(columns=_COLUMN_FIELDS)

    @staticmethod
    def _with_late_bound(
        columns: pd.DataFrame, late_bound: pd.DataFrame
    ) -> pd.DataFrame:
        if late_bound.empty:
            return columns
        return pd.concat([columns, late_bound], ignore_index=True)

    @staticmethod
    def _without_unresolved(
        frame: pd.DataFrame, unresolved: set[tuple[str, str]], *, log: bool = False
    ) -> pd.DataFrame:
        """*frame* without the late-binding views that have no columns anywhere."""
        if frame.empty or not unresolved:
            return frame
        keep = [
            key not in unresolved
            for key in zip(frame["table_schema"], frame["table_name"])
        ]
        dropped = len(keep) - sum(keep)
        if log and dropped:
            logger.info(
                "%d late-binding view(s) left out: svv_columns cannot resolve "
                "their columns (source dropped or not readable)",
                dropped,
            )
        return frame[keep].reset_index(drop=True)

    def _readable_late_binding_views(
        self, timeout_s: float | None = None
    ) -> set[tuple[str, str]]:
        """Late-binding views the user can ``SELECT`` from, as (schema, name).

        A catalog-only statement, so ``has_table_privilege`` runs on the leader
        node with nothing else.
        """
        sql, params = self._late_binding_views()
        views = self.execute(
            sql + "\n              AND has_table_privilege(c.oid, 'SELECT')",
            params,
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
        late-binding views on schema and name as separate values, and its rows
        are kept only for the readable ones. Both are scoped by the schema
        allowlist.
        """
        readable = self._readable_late_binding_views(timeout_s)
        found = pd.DataFrame(columns=_COLUMN_FIELDS)
        if readable:
            views_sql, views_params = self._late_binding_views()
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
                JOIN ({views_sql}
                ) v
                  ON v.table_schema = s.table_schema
                 AND v.table_name = s.table_name
                ORDER BY s.table_schema, s.table_name, s.ordinal_position
                """,
                views_params,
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

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """Recent successful ``SELECT`` statements from ``sys_query_history``.

        Only statements run in the connected database: the rows carry no
        database of their own once read, and a join run elsewhere would be
        parsed against this database's schemas. ``query_text`` there is cut at
        4,000 characters, which is enough for the join hints extracted from it,
        and has its newlines escaped, which are restored here so the statement
        parses. ``end_time`` is UTC whatever the session's time zone.
        At most :data:`QUERY_HISTORY_LIMIT` rows, newest first. Catalog lookups
        are left out.

        A user who may not read the view (``InsufficientPrivilege``), or a
        cluster without it (``UndefinedTable``), gets no query hints and a
        warning; any other error (authentication, a dropped connection, a
        statement timeout) is raised, so it is not mistaken for an empty
        history.
        """
        since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(
            hours=int(hours)
        )
        try:
            frame = self.execute(
                f"""
                SELECT
                    end_time   AS end_time,
                    query_text AS query_text
                FROM sys_query_history
                WHERE database_name = %s
                  AND query_type = 'SELECT'
                  AND status = 'success'
                  -- end_time is UTC, but the server's current time is in
                  -- the session's time zone, so the cutoff is computed here.
                  AND end_time >= %s
                  -- A substring test rather than a LIKE pattern, where '_'
                  -- is a wildcard: 'svv_' would also drop a query on svvx.
                  AND STRPOS(lower(query_text), 'pg_catalog') = 0
                  AND STRPOS(lower(query_text), 'information_schema') = 0
                  AND STRPOS(lower(query_text), 'svv_') = 0
                ORDER BY end_time DESC
                LIMIT {QUERY_HISTORY_LIMIT}
                """,
                [self.database_name, since],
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
        frame["query_text"] = frame["query_text"].map(_unescape_history_text)
        return frame
