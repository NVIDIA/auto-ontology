# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HeavyDB connector implementing the :class:`~auto_ontology.connectors.base.SQLDatabase` ABC.

HeavyDB (formerly OmniSciDB / MapD) is a GPU-accelerated, columnar analytics
database. It speaks a Calcite-based SQL dialect over a Thrift wire protocol.
Connectivity is provided by the ``pyheavydb`` DBAPI driver (imported as
``heavydb``).

Unlike PostgreSQL or Snowflake, HeavyDB does not expose a portable
``information_schema`` for column metadata (the system tables live in a
separate ``information_schema`` database whose layout varies by server
version). Instead, schema introspection here uses the Thrift client's
metadata RPCs (``get_tables_meta`` / ``get_table_details``) — the same calls
the official client and Heavy Immerse rely on — which are stable across
server versions and scoped to the connected database.

HeavyDB has no schemas, primary keys, or foreign keys, so ``table_schema`` is
reported as the database name and ``get_pks`` / ``get_fks`` return empty
frames with the expected columns.

Example
-------
::

    CONNECTION_STRINGS=heavydb://admin:HyperInteractive@localhost:6274/heavyai?protocol=binary
"""

from __future__ import annotations

import logging
import re
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Optional
from urllib.parse import parse_qs, unquote, urlparse

import heavydb
import pandas as pd
import sqlglot
from heavydb.common.ttypes import TDatumType
from sqlglot import exp
from sqlglot.errors import SqlglotError

from auto_ontology.connectors.base import SQLDatabase, StatementTimeout

if TYPE_CHECKING:
    from heavydb.connection import Connection

logger = logging.getLogger(__name__)

# HeavyDB auto-creates an implicit physical ``rowid`` column per table that is
# not part of the user-facing schema; exclude it from column introspection.
_IMPLICIT_COLUMNS = frozenset({"rowid"})

# ``heavydb.connect`` performs the login RPC inline and exposes no timeout. A
# misconfigured endpoint (classically a binary Thrift handshake against an
# HTTP-only port) leaves the driver blocked on a socket read that never
# returns. Bound it so connection attempts fail fast with a clear message
# instead of hanging the request and surfacing as an opaque 500.
_CONNECT_TIMEOUT_SECONDS = 15


def _connect_with_timeout(
    connect_kwargs: dict[str, Any], timeout: float
) -> "Connection":
    """Call ``heavydb.connect`` but give up after *timeout* seconds.

    Runs the (potentially blocking) connect on a daemon thread so a hung
    handshake never blocks the caller; the orphaned thread cannot keep the
    process alive.
    """
    result: dict[str, Any] = {}

    def _run() -> None:
        try:
            result["conn"] = heavydb.connect(**connect_kwargs)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread
            result["error"] = exc

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        host = connect_kwargs.get("host")
        port = connect_kwargs.get("port")
        protocol = connect_kwargs.get("protocol")
        raise TimeoutError(
            f"Timed out after {timeout:g}s connecting to HeavyDB at "
            f"{host}:{port} using protocol {protocol!r}. Verify the host and "
            "port and that the protocol matches the server "
            "(binary vs http/https)."
        )
    if "error" in result:
        raise result["error"]
    return result["conn"]


def _fetch_frame(
    conn: "Connection", sql: str, parameters: Optional[list]
) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(sql, parameters)
        if cur.description is None:
            return pd.DataFrame()
        columns = [desc[0] for desc in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=columns)


_COLUMN_SCHEMA = [
    "table_schema",
    "table_name",
    "column_name",
    "data_type",
    "is_nullable",
    "ordinal_position",
]

# HeavyDB has a flat namespace: it accepts only bare table names, never
# ``schema.table`` or ``database.schema.table``. The text-to-SQL agent treats
# HeavyDB as PostgreSQL (see ``dialect``) and therefore qualifies tables with a
# schema. Two flavours show up:
#   * ``public.flights`` — a literal ``public`` schema, rejected with
#     "Object 'PUBLIC' not found".
#   * ``flights.flights`` / ``flights.flights.flights`` — because this connector
#     reports ``table_schema`` (and the implied catalog) as the *database name*,
#     the agent qualifies with the database name, rejected with
#     "Object '<table>' not found".
# Strip both so the query resolves to the default namespace.


def _build_schema_qualifier_re(database_name: str) -> "re.Pattern[str]":
    """Compile the fallback qualifier-strip regex for *database_name*."""
    names = "|".join(re.escape(n) for n in ("public", database_name) if n)
    return re.compile(
        rf"""(?<![\w."'.])("?)(?:{names})\1\s*\.\s*(?=["\w])""",
        re.IGNORECASE,
    )


def _strip_schema_qualifiers_regex(sql: str, pattern: "re.Pattern[str]") -> str:
    """Fallback regex strip for statements sqlglot cannot parse as SQL.

    Runs *pattern* to a fixpoint so multi-part qualifier chains (e.g.
    ``flights.flights.flights``) are fully stripped, not just their first
    segment.
    """
    previous = ""
    while previous != sql:
        previous = sql
        sql = pattern.sub("", sql)
    return sql


def _is_word_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def _find_qualifier_dot(sql: str, pos: int) -> int | None:
    """Index of the ``.`` separator at or after *pos*, skipping spaces/comments."""
    n = len(sql)
    while pos < n:
        if sql[pos].isspace():
            pos += 1
        elif sql.startswith("/*", pos):
            depth = 1
            pos += 2
            while pos < n and depth > 0:
                if sql.startswith("/*", pos):
                    depth += 1
                    pos += 2
                elif sql.startswith("*/", pos):
                    depth -= 1
                    pos += 2
                else:
                    pos += 1
            if depth != 0:
                return None
        elif sql.startswith("--", pos):
            newline = sql.find("\n", pos)
            if newline == -1:
                return None
            pos = newline + 1
        else:
            return pos if sql[pos] == "." else None
    return None


def _qualifier_cut_spans(
    sql: str, ident: exp.Identifier
) -> tuple[tuple[int, int], ...] | None:
    """Return span(s) covering *ident*, its ``.``, and adjacent spaces.

    When a comment sits between *ident* and ``.``, return two separate spans so
    the comment is preserved in the output SQL.
    """
    start = ident.meta.get("start")
    end = ident.meta.get("end")
    if (
        type(start) is not int
        or type(end) is not int
        or start < 0
        or end < start
        or end >= len(sql)
    ):
        return None
    dot = _find_qualifier_dot(sql, end + 1)
    if dot is None:
        return None
    stop = dot + 1
    while stop < len(sql) and sql[stop].isspace():
        stop += 1
    qualifier_stop = end + 1
    while qualifier_stop < dot and sql[qualifier_stop].isspace():
        qualifier_stop += 1
    if qualifier_stop == dot:
        return ((start, stop),)
    return ((start, qualifier_stop), (dot, stop))


def _flatten_dot(node: exp.Expression) -> list[exp.Expression]:
    """Flatten a nested ``exp.Dot`` chain left-to-right without unnesting parens."""
    parts: list[exp.Expression] = []
    stack: list[exp.Expression] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, exp.Dot):
            if cur.expression is not None:
                stack.append(cur.expression)
            if cur.this is not None:
                stack.append(cur.this)
        else:
            parts.append(cur)
    return parts


def _qualifier_parts(node: exp.Table | exp.Column) -> list[exp.Expression]:
    """Return leading qualifier expressions before the preserved target name(s).

    For ``Table`` nodes, flatten any ``Dot`` chain in ``catalog``/``db``/``this``
    and keep the final table identifier (or table-valued function) intact.
    For ``Column`` nodes (including 5+-part chains wrapped in outer ``Dot``
    nodes), keep the final ``table.column`` (or ``table.*``) pair intact.
    """
    if isinstance(node, exp.Table):
        if node.this is None:
            return []
        parts: list[exp.Expression] = []
        for arg in ("catalog", "db", "this"):
            part = node.args.get(arg)
            if isinstance(part, exp.Dot):
                parts.extend(_flatten_dot(part))
            elif isinstance(part, exp.Expression):
                parts.append(part)
        return parts[:-1]

    parts = [
        part
        for arg in ("catalog", "db", "table", "this")
        if isinstance((part := node.args.get(arg)), exp.Expression)
    ]
    cur: exp.Expression = node
    while isinstance(cur.parent, exp.Dot) and cur.parent.this is cur:
        rhs = cur.parent.expression
        if isinstance(rhs, exp.Identifier):
            parts.append(rhs)
            cur = cur.parent
        elif isinstance(rhs, exp.Star):
            parts.append(rhs)
            break
        else:
            break
    return parts[:-2]


def _strip_schema_qualifiers(
    sql: str, database_name: str, fallback: "re.Pattern[str]"
) -> str:
    """Remove unsupported ``public.`` / ``<database>.`` qualifiers from *sql*.

    sqlglot only *locates* leading schema/catalog qualifiers on ``Table`` and
    ``Column`` references (including nested ``Dot`` chains); those spans are
    cut out of the original text, which is never regenerated. String literals,
    comments, ``:name`` parameters, final table identifiers, and table
    qualifiers on columns (``flights.id``) are left as written. Statements
    sqlglot cannot parse, or only parses as an opaque ``Command`` (e.g.
    ``SHOW ...``), fall back to the regex stripper.
    """
    names = {"public"}
    if database_name:
        names.add(database_name.lower())

    try:
        statements = sqlglot.parse(sql, read="postgres")
    except (SqlglotError, ValueError):
        return _strip_schema_qualifiers_regex(sql, fallback)

    parsed = [stmt for stmt in statements if stmt is not None]
    if not parsed:
        return sql
    if any(isinstance(stmt, exp.Command) for stmt in parsed):
        return _strip_schema_qualifiers_regex(sql, fallback)

    cuts: set[tuple[int, int]] = set()
    for statement in parsed:
        for node in statement.find_all(exp.Table, exp.Column):
            for ident in _qualifier_parts(node):
                if not isinstance(ident, exp.Identifier):
                    break
                if ident.name.lower() not in names:
                    break
                spans = _qualifier_cut_spans(sql, ident)
                if not spans:
                    break
                cuts.update(spans)

    if not cuts:
        return sql

    merged: list[tuple[int, int]] = []
    for start, stop in sorted(cuts):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))

    for start, stop in reversed(merged):
        glue = ""
        if 0 < start and stop < len(sql):
            if _is_word_char(sql[start - 1]) and _is_word_char(sql[stop]):
                glue = " "
        sql = sql[:start] + glue + sql[stop:]
    return sql


def _type_name(type_info: Any) -> str:
    """Render a ``TTypeInfo`` as a SQL type name (e.g. ``BIGINT``, ``STR[]``)."""
    base = TDatumType._VALUES_TO_NAMES.get(type_info.type, "UNKNOWN")
    return f"{base}[]" if getattr(type_info, "is_array", False) else base


def _parse_connection_string(connection_string: str) -> dict[str, Any]:
    """Parse a HeavyDB URL into ``heavydb.connect`` keyword arguments.

    Expected format::

        heavydb://user:password@host:6274/dbname?protocol=binary

    Optional query params: ``protocol`` (``binary``/``http``/``https``,
    default ``binary``), ``bin_cert_validate``, and ``bin_ca_certs``
    (binary-encrypted connections only).
    """
    parsed = urlparse(connection_string)
    if parsed.scheme.split("+", 1)[0].lower() != "heavydb":
        raise ValueError(f"Not a HeavyDB URL: {connection_string}")

    host = parsed.hostname
    if not host:
        raise ValueError(
            "HeavyDB connection string requires a host, e.g. "
            "heavydb://user:pass@host:6274/heavyai?protocol=binary"
        )

    user = unquote(parsed.username or "")
    if not user:
        raise ValueError("HeavyDB connection string requires a user")

    if parsed.password is None:
        raise ValueError("HeavyDB connection string requires a password")
    password = unquote(parsed.password)

    dbname = unquote(parsed.path.lstrip("/"))
    if not dbname:
        raise ValueError(
            "HeavyDB connection string requires a database name in the path, "
            "e.g. heavydb://user:pass@host:6274/heavyai"
        )

    query = parse_qs(parsed.query)
    connect_kwargs: dict[str, Any] = {
        "user": user,
        "password": password,
        "host": host,
        "port": parsed.port or 6274,
        "dbname": dbname,
        "protocol": query.get("protocol", ["binary"])[0],
    }

    bin_ca_certs = query.get("bin_ca_certs", [None])[0]
    if bin_ca_certs:
        connect_kwargs["bin_ca_certs"] = bin_ca_certs

    bin_cert_validate = query.get("bin_cert_validate", [None])[0]
    if bin_cert_validate is not None:
        connect_kwargs["bin_cert_validate"] = bin_cert_validate.lower() in (
            "1",
            "true",
            "yes",
        )

    return connect_kwargs


class HeavyDBDatabase(SQLDatabase):
    """Concrete :class:`SQLDatabase` backed by ``pyheavydb`` (imported as ``heavydb``).

    Parameters
    ----------
    connection_string:
        ``heavydb://user:password@host:6274/dbname?protocol=binary``
    """

    supports_statement_timeout = True

    def __init__(self, connection_string: str) -> None:
        self._connect_kwargs = _parse_connection_string(connection_string)
        self._database_name: str = self._connect_kwargs["dbname"]
        # HeavyDB is flat-namespaced; strip schema/catalog qualifiers the
        # text-to-SQL agent emits (``public.`` and ``<database_name>.``).
        self._schema_qualifier_re = _build_schema_qualifier_re(self._database_name)

    @property
    def dialect(self) -> str:
        """Return this engine's sqlglot dialect name.

        Must be a member of ``sqlglot.dialects.DIALECTS`` — callers pass it
        straight to sqlglot without translation. See ``CONNECTOR_REGISTRY``.

        sqlglot has no dedicated HeavyDB dialect. HeavyDB's SQL is a
        Calcite-based, largely PostgreSQL-compatible dialect, so ``postgres``
        is the closest fit for the text-to-SQL agent's SQL generation, and
        substituting it here keeps the substitution in one place.
        """
        return "postgres"

    @property
    def database_name(self) -> str:
        return self._database_name

    @contextmanager
    def _connect(self) -> Iterator["Connection"]:
        """Open a short-lived connection, closing it when the block exits.

        Per-operation connections (rather than a long-lived pool) keep the
        connector resilient to server-side session timeouts.
        """
        conn = _connect_with_timeout(self._connect_kwargs, _CONNECT_TIMEOUT_SECONDS)
        try:
            yield conn
        finally:
            conn.close()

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
        """Execute a SQL statement and return the result as a DataFrame.

        Note: HeavyDB uses *named* parameter style (``:name``), so
        ``parameters`` should be a mapping when supplied.

        HeavyDB has no per-statement timeout, so with *timeout_s* the statement
        runs on a worker thread and the caller stops waiting after that long,
        raising :class:`StatementTimeout`. The running query is then interrupted
        from a second session -- best effort, since the server only honours it
        when started with ``enable-runtime-query-interrupt``.
        """
        sql = _strip_schema_qualifiers(
            sql, self._database_name, self._schema_qualifier_re
        )
        if timeout_s is None:
            with self._connect() as conn:
                return _fetch_frame(conn, sql, parameters)

        result: dict[str, Any] = {}

        def _run() -> None:
            try:
                with self._connect() as conn:
                    result["session"] = conn._session
                    result["frame"] = _fetch_frame(conn, sql, parameters)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the caller thread
                result["error"] = exc

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        thread.join(timeout_s)

        if thread.is_alive():
            self._interrupt(result.get("session"))
            raise StatementTimeout(timeout_s)
        if "error" in result:
            raise result["error"]
        return result["frame"]

    def _interrupt(self, query_session: str | None) -> None:
        """Ask the server to stop the query running on *query_session*."""
        if query_session is None:
            return
        try:
            with self._connect() as conn:
                conn._client.interrupt(query_session, conn._session)
        except Exception:
            logger.warning(
                "Failed to interrupt a timed-out HeavyDB query", exc_info=True
            )

    # ------------------------------------------------------------------
    # Schema introspection (via Thrift metadata RPCs)
    # ------------------------------------------------------------------

    def get_tables(self) -> pd.DataFrame:
        rows = []
        with self._connect() as conn:
            for meta in conn._client.get_tables_meta(conn._session):
                rows.append(
                    {
                        "table_schema": self._database_name,
                        "table_name": meta.table_name,
                        "table_type": "VIEW" if meta.is_view else "TABLE",
                    }
                )
        return pd.DataFrame(rows, columns=["table_schema", "table_name", "table_type"])

    def get_columns(self) -> pd.DataFrame:
        rows = []
        with self._connect() as conn:
            for meta in conn._client.get_tables_meta(conn._session):
                position = 0
                for name, type_info in zip(meta.col_names, meta.col_types):
                    if name in _IMPLICIT_COLUMNS:
                        continue
                    position += 1
                    rows.append(
                        {
                            "table_schema": self._database_name,
                            "table_name": meta.table_name,
                            "column_name": name,
                            "data_type": _type_name(type_info),
                            "is_nullable": bool(type_info.nullable),
                            "ordinal_position": position,
                        }
                    )
        return pd.DataFrame(rows, columns=_COLUMN_SCHEMA)

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """HeavyDB exposes no portable query history.

        Query history is only available via the optional, disabled-by-default
        ``request_logs`` log-based system table, so this returns an empty frame
        with the expected columns.
        """
        logger.debug("HeavyDB has no portable query history; returning empty frame.")
        return pd.DataFrame(columns=["end_time", "query_text"])

    def get_views(self) -> pd.DataFrame:
        rows = []
        with self._connect() as conn:
            for meta in conn._client.get_tables_meta(conn._session):
                if not meta.is_view:
                    continue
                details = conn._client.get_table_details(conn._session, meta.table_name)
                rows.append(
                    {
                        "table_schema": self._database_name,
                        "table_name": meta.table_name,
                        "view_definition": details.view_sql or "",
                    }
                )
        return pd.DataFrame(
            rows, columns=["table_schema", "table_name", "view_definition"]
        )

    def get_pks(self) -> pd.DataFrame:
        # HeavyDB does not support primary key constraints.
        return pd.DataFrame(
            columns=["table_schema", "table_name", "column_name", "ordinal_position"]
        )

    def get_fks(self) -> pd.DataFrame:
        # HeavyDB does not support foreign key constraints.
        return pd.DataFrame(
            columns=[
                "table_schema",
                "table_name",
                "column_name",
                "referenced_schema",
                "referenced_table",
                "referenced_column",
            ]
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def ping(self) -> None:
        """Verify connectivity, credentials, and that the catalog is readable.

        Uses the Thrift ``get_tables_meta`` metadata RPC rather than a SQL probe
        like ``SELECT 1``: HeavyDB's Calcite dialect rejects FROM-less selects,
        whereas the metadata RPC validates the session and catalog access
        without depending on any table existing.
        """
        with self._connect() as conn:
            conn._client.get_tables_meta(conn._session)

    def close(self) -> None:
        """No persistent connection to close (connections are per-operation)."""
