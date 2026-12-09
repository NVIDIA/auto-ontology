# SPDX-FileCopyrightText: Copyright (c) 2026, Apple Federal Credit Union.
# SPDX-License-Identifier: Apache-2.0

"""Microsoft Fabric connector implementing Auto Ontology's SQLDatabase ABC.

Covers both SQL surfaces Fabric exposes over TDS: a **Warehouse** and the
read-only **SQL analytics endpoint** of a Lakehouse. Both are reached at the
workspace's ``<workspace>.datawarehouse.fabric.microsoft.com`` endpoint on
port 1433, one database per warehouse or lakehouse, through pyodbc and
Microsoft's "ODBC Driver 18 for SQL Server".

The driver and its Python bindings are optional: ``uv sync --extra fabric``
installs ``pyodbc`` and ``azure-identity``, and the ``msodbcsql18`` system
package provides the driver itself. Both are imported lazily, so a deployment
that never configures a Fabric connection needs neither.

Properties of the engine that shape this connector:

* **Entra ID only.** Fabric accepts no SQL logins. By default (``auth=token``)
  the connector fetches a service-principal token through azure-identity and
  hands it to the driver as a pre-connect attribute; ``tenant_id`` is required.
  Explicit ``auth=service_principal`` lets the ODBC driver sign in itself
  (``Authentication=ActiveDirectoryServicePrincipal``).
* **Query history is opt-in.** ``include_query_history=true`` enables Query
  Insights ingestion, which can expose other users' SQL and literal values.
* **Constraints are metadata only.** A Warehouse accepts primary and foreign
  keys solely as ``NOT ENFORCED``; they are still recorded in
  ``sys.key_constraints`` and ``sys.foreign_keys``, so they are read from
  there. A Lakehouse SQL endpoint usually declares none, in which case
  those reads come back empty.
* **T-SQL.** The pipeline emits ``LIMIT n`` in its profiling and probe
  queries, which T-SQL rejects; such statements are rewritten to ``TOP n``
  through sqlglot before they are sent.
* **Read-only by design.** :meth:`FabricDatabase.execute` refuses anything but
  a single ``SELECT`` / ``WITH`` query before it reaches the endpoint. The
  grant on the endpoint remains the real boundary; this keeps a generated
  statement from ever testing it.

Example
-------
::

    CONNECTION_STRINGS=fabric://<client_id>:<secret>@<workspace>.datawarehouse.fabric.microsoft.com/<database>?tenant_id=<tenant>
"""

from __future__ import annotations

import logging
import math
import re
import struct
import threading
import time
from typing import Any, Iterable, Optional
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd
import sqlglot
from sqlglot import exp
from sqlglot.dialects import DIALECTS
from sqlglot.errors import SqlglotError
from sqlglot.tokens import TokenType

from auto_ontology.catalog.constants import TableTypes
from auto_ontology.connectors.base import SQLDatabase, StatementTimeout

logger = logging.getLogger(__name__)

DEFAULT_PORT = 1433
DEFAULT_DRIVER = "ODBC Driver 18 for SQL Server"
DEFAULT_LOGIN_TIMEOUT_S = 30

AUTH_SERVICE_PRINCIPAL = "service_principal"
AUTH_TOKEN = "token"
_AUTH_MODES = frozenset({AUTH_SERVICE_PRINCIPAL, AUTH_TOKEN})

# Entra scope for Azure SQL-family endpoints, Fabric's included.
TOKEN_SCOPE = "https://database.windows.net/.default"
# msodbcsql's SQL_COPT_SS_ACCESS_TOKEN pre-connect attribute.
SQL_COPT_SS_ACCESS_TOKEN = 1256


def _resolve_dialect(known: Iterable[str]) -> str:
    """Fabric's own sqlglot dialect (sqlglot 30.17+), else T-SQL, its closest kin."""
    return "fabric" if "fabric" in {name.lower() for name in known} else "tsql"


# Resolved once, off the class, because the dialect contract test reads
# ``dialect`` without an instance.
_DIALECT = _resolve_dialect(DIALECTS)

# The driver reports a query that outlived SQL_ATTR_QUERY_TIMEOUT as HYT00.
_TIMEOUT_SQLSTATES = frozenset({"HYT00"})
# The connection died under the statement; reopen and run it once more, which
# is safe only because execute() runs nothing but read-only queries.
_CONNECTION_LOST_SQLSTATES = frozenset({"08S01", "08003"})

# Schemas every Fabric database carries that hold no user data: the catalog
# views, Query Insights, and the fixed database-role schemas. Compared exactly,
# since Fabric's default collation is case-sensitive.
_SYSTEM_SCHEMAS = (
    "INFORMATION_SCHEMA",
    "sys",
    "queryinsights",
    "guest",
    "db_owner",
    "db_accessadmin",
    "db_securityadmin",
    "db_ddladmin",
    "db_backupoperator",
    "db_datareader",
    "db_datawriter",
    "db_denydatareader",
    "db_denydatawriter",
)

_TABLE_SCHEMA = ["table_schema", "table_name", "table_type"]
_COLUMN_SCHEMA = [
    "table_schema",
    "table_name",
    "column_name",
    "data_type",
    "is_nullable",
    "ordinal_position",
]
_VIEW_SCHEMA = ["table_schema", "table_name", "view_definition"]
_PK_SCHEMA = ["table_schema", "table_name", "column_name", "ordinal_position"]
_FK_SCHEMA = [
    "table_schema",
    "table_name",
    "column_name",
    "referenced_schema",
    "referenced_table",
    "referenced_column",
]
_QUERY_SCHEMA = ["end_time", "query_text"]

# Nodes that make a statement more than a read, wherever they sit in the tree.
# ``Into`` is T-SQL's ``SELECT ... INTO new_table``, which parses as a SELECT.
_WRITE_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Command,
    exp.Into,
    exp.Execute,
)


class ReadOnlyViolation(ValueError):
    """A statement was refused because it is not a single read-only query."""


def _first(query: dict[str, list[str]], key: str) -> str | None:
    value = query.get(key, [None])[0]
    return unquote(value).strip() if value else None


def _parse_connection_string(connection_string: str) -> dict[str, Any]:
    """Parse a Fabric URL into the settings this connector needs.

    Expected format::

        fabric://CLIENT_ID:SECRET@HOST[:1433]/DATABASE[?tenant_id=...&auth=...]

    ``auth`` is ``token`` (the default; needs ``tenant_id``) or
    ``service_principal`` (the ODBC driver signs in). Query history is disabled
    unless ``include_query_history=true`` is supplied.
    ``driver`` and ``login_timeout`` override the ODBC driver name and the
    seconds allowed to establish a connection.
    """
    parsed = urlparse(connection_string)
    if parsed.scheme.split("+", 1)[0].lower() != "fabric":
        raise ValueError("Not a Fabric connection string (expected fabric://...)")
    if not parsed.hostname:
        raise ValueError("Fabric connection string is missing the SQL endpoint host")

    client_id = unquote(parsed.username or "")
    secret = unquote(parsed.password or "")
    if not client_id or not secret:
        raise ValueError(
            "Fabric connection string requires a service principal, e.g. "
            "fabric://<client_id>:<secret>@<workspace>.datawarehouse.fabric"
            ".microsoft.com/<database>"
        )

    database = unquote(parsed.path.lstrip("/"))
    if not database:
        raise ValueError(
            "Fabric connection string requires the warehouse or lakehouse name "
            "as its path"
        )

    query = parse_qs(parsed.query)
    auth = (_first(query, "auth") or AUTH_TOKEN).lower()
    if auth not in _AUTH_MODES:
        raise ValueError(
            f"Unsupported Fabric auth {auth!r} (use service_principal or token)"
        )
    tenant_id = _first(query, "tenant_id")
    if auth == AUTH_TOKEN and not tenant_id:
        raise ValueError("Fabric auth=token requires tenant_id")

    login_timeout = _first(query, "login_timeout")
    return {
        "host": parsed.hostname,
        "port": parsed.port or DEFAULT_PORT,
        "database": database,
        "client_id": client_id,
        "secret": secret,
        "tenant_id": tenant_id,
        "auth": auth,
        "include_query_history": (_first(query, "include_query_history") or "").lower()
        in ("1", "true", "yes"),
        "driver": _first(query, "driver") or DEFAULT_DRIVER,
        "login_timeout": int(login_timeout) if login_timeout else None,
    }


def _odbc_value(value: str) -> str:
    """Brace-quote an ODBC attribute value so ``;`` or ``}`` cannot end it early."""
    return "{" + value.replace("}", "}}") + "}"


def _odbc_connection_string(settings: dict[str, Any]) -> str:
    """Build the driver connection string; credentials only on the driver path."""
    parts = [
        f"Driver={_odbc_value(settings['driver'])}",
        f"Server=tcp:{settings['host']},{settings['port']}",
        f"Database={_odbc_value(settings['database'])}",
        "Encrypt=yes",
        "TrustServerCertificate=no",
    ]
    if settings["auth"] == AUTH_SERVICE_PRINCIPAL:
        parts += [
            "Authentication=ActiveDirectoryServicePrincipal",
            f"UID={_odbc_value(settings['client_id'])}",
            f"PWD={_odbc_value(settings['secret'])}",
        ]
    return ";".join(parts) + ";"


def _token_struct(token: str) -> bytes:
    """Pack an access token the way msodbcsql expects it: length-prefixed UTF-16-LE."""
    raw = token.encode("utf-16-le")
    return struct.pack(f"<I{len(raw)}s", len(raw), raw)


def _import_pyodbc() -> Any:
    try:
        import pyodbc
    except ImportError as exc:
        raise ImportError(
            "The Fabric connector needs pyodbc and Microsoft's ODBC Driver 18 for "
            "SQL Server: install the 'fabric' extra (uv sync --extra fabric) and "
            "the msodbcsql18 system package"
        ) from exc
    return pyodbc


def _sqlstate(error: BaseException) -> str | None:
    """pyodbc puts the SQLSTATE first in ``args``."""
    args = getattr(error, "args", ())
    return args[0] if args and isinstance(args[0], str) else None


# ODBC's mapping of SQL Server's "Invalid object name" (error 208). It is the
# one signal that distinguishes "this Fabric item genuinely has none of the
# catalog view this read depends on" -- an endpoint that does not expose
# the PK/FK catalog views, or Query Insights disabled on this capacity -- from
# every other way a metadata read can fail. Those other
# ways (a dropped connection, a login timeout, a permissions denial) say
# nothing about whether the feature exists, so they must not be read as "this
# item doesn't support it" and swallowed into a false-empty frame.
_UNSUPPORTED_FEATURE_SQLSTATE = "42S02"


def _is_unsupported_feature(error: BaseException) -> bool:
    """Whether *error* says the catalog view/table a metadata read needs is absent."""
    return _sqlstate(error) == _UNSUPPORTED_FEATURE_SQLSTATE


# The principal reached the database but may not read one object: SQL Server
# Msg 229 (object permission denied) or 230 (column permission denied). The
# driver reports both under the generic 42000, so the native error number in
# the message is what identifies them; 42501 is the standard SQLSTATE for the
# same denial. A login failure (28000) or a dropped connection (08S01) is none
# of these.
_ACCESS_DENIED_SQLSTATE = "42501"
_ACCESS_DENIED_NATIVE = re.compile(r"\((?:229|230)\)")


def _is_access_denied(error: BaseException) -> bool:
    """Whether *error* is a permission denial on an object, not on the login."""
    sqlstate = _sqlstate(error)
    if sqlstate == _ACCESS_DENIED_SQLSTATE:
        return True
    return sqlstate == "42000" and bool(_ACCESS_DENIED_NATIVE.search(str(error)))


def _has_limit_keyword(sql: str, dialect: str) -> bool:
    """Whether *sql* spells a row cap as ``LIMIT``, which T-SQL lacks.

    sqlglot parses ``LIMIT n`` and T-SQL's native ``TOP n`` into the same
    ``exp.Limit`` node, so only the tokens tell them apart.
    """
    tokens = sqlglot.Dialect.get_or_raise(dialect).tokenize(sql)
    return any(token.token_type == TokenType.LIMIT for token in tokens)


# A positional ``?`` is swapped for a numbered T-SQL variable before a rewrite,
# so its binding can be followed through rendering: sqlglot may reorder
# arguments (``STRPOS(a, b)`` renders as ``CHARINDEX(b, a)``).
_MARKER_PREFIX = "@__ao_param_"
_MARKER_NAME = re.compile(re.escape(_MARKER_PREFIX[1:]) + r"(\d+)")


def _mark_placeholders(sql: str, dialect: str) -> str:
    """*sql* with its n-th ``?`` (in source order) replaced by marker n."""
    tokens = sqlglot.Dialect.get_or_raise(dialect).tokenize(sql)
    spans = [(t.start, t.end) for t in tokens if t.token_type == TokenType.PLACEHOLDER]
    for index in range(len(spans) - 1, -1, -1):
        start, end = spans[index]
        sql = f"{sql[:start]}{_MARKER_PREFIX}{index}{sql[end + 1 :]}"
    return sql


def _unmark_placeholders(sql: str, dialect: str) -> tuple[str, list[int]]:
    """*sql* with each marker turned back into ``?``, and their source indices.

    Markers are found by token, so marker-shaped text inside a string literal
    is left as it is.
    """
    tokens = sqlglot.Dialect.get_or_raise(dialect).tokenize(sql)
    found: list[tuple[int, int, int]] = []
    for at, nxt in zip(tokens, tokens[1:]):
        match = _MARKER_NAME.fullmatch(nxt.text)
        if (
            at.token_type == TokenType.PARAMETER
            and nxt.start == at.end + 1
            and match is not None
        ):
            found.append((at.start, nxt.end, int(match.group(1))))
    for start, end, _ in reversed(found):
        sql = f"{sql[:start]}?{sql[end + 1 :]}"
    return sql, [index for _, _, index in found]


# Comment attached to every LIMIT in the source before parsing. sqlglot parses
# ``LIMIT n`` and native ``TOP n`` into the same node, and only a cap that came
# from LIMIT may be moved; this tag is how the two are told apart.
_LIMIT_TAG = "__ao_limit"


def _tag_limits(sql: str, dialect: str) -> str:
    """*sql* with a :data:`_LIMIT_TAG` comment right after each LIMIT keyword."""
    tokens = sqlglot.Dialect.get_or_raise(dialect).tokenize(sql)
    ends = [t.end for t in tokens if t.token_type == TokenType.LIMIT]
    for end in reversed(ends):
        sql = f"{sql[: end + 1]} /*{_LIMIT_TAG}*/{sql[end + 1 :]}"
    return sql


def _from_limit(limit: exp.Expression | None) -> bool:
    return limit is not None and _LIMIT_TAG in (limit.comments or [])


def _untag_limits(tree: exp.Expression) -> None:
    for limit in tree.find_all(exp.Limit):
        if limit.comments:
            limit.comments = [c for c in limit.comments if c != _LIMIT_TAG] or None


def _leftmost_select(node: exp.Expression) -> exp.Select | None:
    """The SELECT whose list names a set operation's output columns."""
    while not isinstance(node, exp.Select):
        if isinstance(node, exp.SetOperation):
            node = node.this
        elif isinstance(node, (exp.Subquery, exp.Paren)):
            node = node.this
        else:
            return None
    return node


def _set_output_names(node: exp.SetOperation) -> list[exp.Identifier] | None:
    """Unique names for a set operation's output columns, as a derived table needs.

    Named columns keep their names, so the outer ORDER BY and the caller's
    column names still match; an unnamed column gets ``_col<n>`` and a repeated
    name gets ``<name>_<n>``. ``None`` means a lone ``*`` over one table, whose
    names are the table's own and already unique.

    Raises:
        ReadOnlyViolation: the output names cannot be known, so the wrapped
            query could fail on the server for unnamed or duplicate columns.
    """
    first = _leftmost_select(node)
    refusal = ReadOnlyViolation(
        "Fabric connector cannot apply a LIMIT to this UNION/INTERSECT/EXCEPT "
        "without knowing its output column names; list the columns in the "
        "first SELECT, or write SELECT TOP (n) * FROM (<set operation>) AS s"
    )
    if first is None:
        raise refusal
    stars = [
        e
        for e in first.expressions
        if isinstance(e, exp.Star)
        or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star))
    ]
    if stars:
        if len(first.expressions) == 1 and not first.args.get("joins"):
            return None
        raise refusal
    # Every name the query spells out is reserved first, so a generated name
    # can never take one that appears later in the list (``a, a, a_2`` must
    # not hand ``a_2`` to the second ``a``). Names compare case-insensitively,
    # as on the default Fabric collation.
    own = [_projection_name(e) for e in first.expressions]
    reserved = {name.lower() for name in own if name}
    taken: set[str] = set()
    names: list[exp.Identifier] = []
    for position, name in enumerate(own, start=1):
        if not name or name.lower() in taken:
            base = f"{name}_{position}" if name else f"_col{position}"
            name, attempt = base, 1
            while name.lower() in reserved or name.lower() in taken:
                attempt += 1
                name = f"{base}_{attempt}"
        taken.add(name.lower())
        names.append(exp.to_identifier(name, quoted=True))
    return names


def _projection_name(expression: exp.Expression) -> str:
    """The name T-SQL gives a SELECT-list item: its alias, a bare column's own
    name, or ``""`` for any other expression."""
    if isinstance(expression, exp.Alias):
        return expression.alias
    if isinstance(expression, exp.Column):
        return expression.name
    return ""


def _sort_reference(
    key: exp.Expression, first: exp.Select, names: list[exp.Identifier]
) -> exp.Expression:
    """What an outer query over the wrapped set operation sorts by for *key*.

    *key* is one ORDER BY item of the set operation, which T-SQL binds to the
    first SELECT's columns: by position, by output name, by a (qualified)
    column reference, or by repeating a selected expression. It is resolved to
    the output column it binds to and returned as that column's derived-table
    name, so renaming or dropping a table qualifier can never move the sort to
    another column.

    Raises:
        ReadOnlyViolation: *key* does not bind to exactly one output column.
    """
    if isinstance(key, exp.Literal) and key.is_int:
        return key.copy()
    projections = first.expressions
    if isinstance(key, exp.Column):
        # An exact match wins over one that differs only in case, so the sort
        # binds the same column on case-sensitive and -insensitive endpoints.
        for fold in (str, str.lower):
            name, table = fold(key.name), fold(key.table)
            db, catalog = fold(key.db), fold(key.catalog)
            for i, projection in enumerate(projections):
                if isinstance(projection, exp.Alias):
                    bound = not table and fold(projection.alias) == name
                else:
                    bound = (
                        isinstance(projection, exp.Column)
                        and fold(projection.name) == name
                        and (not table or fold(projection.table) == table)
                        and (not db or fold(projection.db) == db)
                        and (not catalog or fold(projection.catalog) == catalog)
                    )
                if bound:
                    return exp.column(names[i].copy())
    else:
        for i, projection in enumerate(projections):
            selected = (
                projection.this if isinstance(projection, exp.Alias) else projection
            )
            if selected == key:
                return exp.column(names[i].copy())
    raise ReadOnlyViolation(
        "Fabric connector cannot apply a LIMIT to this UNION/INTERSECT/EXCEPT: "
        f"ORDER BY {key.sql(dialect=_DIALECT)} does not name a column of the "
        "first SELECT; order by a selected column, its alias or its position"
    )


def _cap_set_operations(tree: exp.Expression) -> exp.Expression:
    """Make a trailing LIMIT cap the whole set operation, not its last arm.

    The T-SQL parser hangs ``... UNION ALL SELECT a FROM u LIMIT 5`` (and any
    ORDER BY before it) on the last arm, which would render as a TOP on that arm
    alone. T-SQL has no per-arm cap without parentheses, so such a cap always
    meant the whole result: wrap the set operation in an outer query that
    orders and caps it. A native ``TOP`` on the last arm is that arm's own and
    stays put. Nested set operations are handled innermost first, so each
    keeps its own cap.
    """
    # find_all is breadth-first, so reversed it visits children before parents.
    wrapped = 0
    for node in reversed(list(tree.find_all(exp.SetOperation))):
        arm = node.expression
        owner = node if _from_limit(node.args.get("limit")) else arm
        if not isinstance(owner, (exp.Select, exp.SetOperation)) or not _from_limit(
            owner.args.get("limit")
        ):
            continue
        names = _set_output_names(node)
        limit = owner.args["limit"].pop()
        # The parser puts ORDER BY on the last arm but OFFSET on the set
        # operation; both belong to the whole result, as the LIMIT does.
        offset = node.args.get("offset") or owner.args.get("offset")
        if offset is not None:
            offset.pop()
        order = owner.args.get("order")
        if order is not None:
            order.pop()
            # The outer query sees only the derived table's columns.
            if names is None:
                # A lone ``*``: the output columns are the table's own.
                for column in order.find_all(exp.Column):
                    column.set("table", None)
            else:
                first = _leftmost_select(node)
                for ordered in order.expressions:
                    ordered.set("this", _sort_reference(ordered.this, first, names))
        wrapped += 1
        alias = exp.TableAlias(this=exp.to_identifier(f"_ao_set{wrapped}"))
        if names is not None:
            alias.set("columns", names)
        outer = exp.select("*").from_(exp.Subquery(this=node.copy(), alias=alias))
        if order is not None:
            outer.set("order", order)
        outer.set("limit", limit)
        if offset is not None:
            outer.set("offset", offset)
        if node is tree:
            tree = outer
        else:
            node.replace(outer)
    return tree


def prepare_read_only(sql: str, dialect: str = _DIALECT) -> str:
    """The text to send for *sql*; see :func:`prepare_statement`."""
    return prepare_statement(sql, None, dialect)[0]


def prepare_statement(
    sql: str, parameters: Optional[list], dialect: str = _DIALECT
) -> tuple[str, Optional[list]]:
    """Return the text and parameters to send for *sql*, refusing anything but one read query.

    A statement sqlglot cannot parse is refused rather than sent unchecked:
    without a tree there is no telling a read from a write.

    A query carrying ``LIMIT`` -- which T-SQL lacks, but which the profiling and
    probe queries emit -- is re-rendered so it becomes ``TOP``. Rendering can
    reorder ``?`` placeholders, so *parameters* are returned reordered to match
    the text actually sent. Everything else, native ``TOP (?)`` included, is
    sent exactly as written with *parameters* unchanged.

    Raises:
        ReadOnlyViolation: *sql* is empty, unparseable, more than one
            statement, or anything other than a side-effect-free query.
    """
    try:
        trees = [tree for tree in sqlglot.parse(sql, read=dialect) if tree is not None]
    except SqlglotError as exc:
        raise ReadOnlyViolation(
            f"Fabric connector refused a statement it could not parse: {exc}"
        ) from exc
    if len(trees) != 1:
        raise ReadOnlyViolation(
            f"Fabric connector runs exactly one statement per call; got {len(trees)}"
        )
    tree = trees[0]
    if not isinstance(tree, exp.Query) or tree.find(*_WRITE_NODES) is not None:
        raise ReadOnlyViolation(
            "Fabric connector is read-only: only SELECT and WITH queries are "
            f"allowed, not {tree.key.upper()}"
        )
    if not _has_limit_keyword(sql, dialect):
        return sql, parameters
    # Rendering for a dialect without LIMIT (T-SQL/Fabric) moves every LIMIT in
    # the tree -- subqueries and CTEs included -- to a leading ``TOP``, which
    # reorders the ``?`` placeholders only if a limit's own value holds one.
    # ``execute()`` binds the caller's parameter list positionally against the
    # SQL actually sent, so a parameterized limit anywhere in the tree would
    # silently bind values to the wrong placeholders. A native ``TOP (?)`` in
    # the same statement is indistinguishable from a LIMIT once parsed, so it
    # is refused too rather than guessed at.
    for limit in tree.find_all(exp.Limit):
        if limit.find(exp.Placeholder) is not None:
            raise ReadOnlyViolation(
                "Fabric connector cannot rewrite a parameterized LIMIT to TOP "
                "without reordering positional '?' parameters; use a literal "
                "LIMIT (e.g. 'LIMIT 100'), or write the query with TOP (?) "
                "and no LIMIT"
            )
    has_placeholders = tree.find(exp.Placeholder) is not None
    text = _mark_placeholders(sql, dialect) if has_placeholders else sql
    rewritten = _cap_set_operations(
        sqlglot.parse_one(_tag_limits(text, dialect), read=dialect)
    )
    unused_offsets: set[int] = set()
    for query in rewritten.find_all(exp.Query):
        limit = query.args.get("limit")
        offset = query.args.get("offset")
        if (
            _from_limit(limit)
            and isinstance(limit.expression, exp.Literal)
            and not limit.expression.is_string
            and limit.expression.this == "0"
            and offset is not None
        ):
            # FETCH 0 is invalid in T-SQL. TOP 0 preserves the projection and
            # returns no rows, so an offset (and its bindings) is unnecessary.
            if has_placeholders:
                _, removed = _unmark_placeholders(offset.sql(dialect=dialect), dialect)
                unused_offsets.update(removed)
            query.set("offset", None)
    _untag_limits(rewritten)
    rendered = rewritten.sql(dialect=dialect)
    if not has_placeholders:
        return rendered, parameters
    statement, order = _unmark_placeholders(rendered, dialect)
    if parameters is None:
        return statement, None
    if sorted(set(order) | unused_offsets) != list(range(len(parameters))):
        raise ReadOnlyViolation(
            f"Fabric connector got {len(parameters)} parameters for a query with "
            f"{len(set(order))} '?' placeholders"
        )
    return statement, [parameters[index] for index in order]


def _literal_list(values: tuple[str, ...]) -> str:
    return ", ".join("'" + value.replace("'", "''") + "'" for value in values)


_NOT_SYSTEM = f"NOT IN ({_literal_list(_SYSTEM_SCHEMAS)})"


def _resolve_schema_allowlist(
    requested: Iterable[str], available: Iterable[str]
) -> frozenset[str]:
    """Map allowlist entries onto the database's schema names, original case kept.

    Fabric's default collation is case-sensitive, so ``Sales`` and ``sales``
    can be distinct schemas. An entry that names a schema exactly selects that
    schema alone; only an entry with no exact match falls back to the schemas
    equal to it case-insensitively, so a hand-typed ``SALES`` still finds
    ``Sales``.
    """
    available = list(available)
    exact = set(available)
    resolved: set[str] = set()
    for name in requested:
        if name in exact:
            resolved.add(name)
            continue
        folded = name.casefold()
        matches = {schema for schema in available if schema.casefold() == folded}
        if not matches:
            logger.warning("Fabric schema allowlist entry %r matches no schema", name)
        resolved |= matches
    return frozenset(resolved)


class FabricDatabase(SQLDatabase):
    """Concrete :class:`SQLDatabase` for a Fabric Warehouse or Lakehouse SQL endpoint.

    Parameters
    ----------
    connection_string:
        ``fabric://client_id:secret@<workspace>.datawarehouse.fabric.microsoft.com/<database>?tenant_id=<tenant>``
    schemas:
        Optional ingestion allowlist. Empty or ``None`` means every schema
        except the system ones. See :func:`_resolve_schema_allowlist` for how
        names are matched.
    """

    supports_statement_timeout = True

    def __init__(
        self,
        connection_string: str,
        schemas: list[str] | None = None,
    ) -> None:
        self._settings = _parse_connection_string(connection_string)
        self._database_name = str(self._settings["database"])
        self._schema_allowlist: tuple[str, ...] = tuple(
            dict.fromkeys(s.strip() for s in (schemas or []) if s and s.strip())
        )
        if self._schema_allowlist:
            logger.info(
                "Fabric ingestion restricted to schemas: %s",
                list(self._schema_allowlist),
            )
        self._lock = threading.RLock()
        self._connection: Any = None
        self._credential: Any = None
        self._resolved_schemas: frozenset[str] | None = None
        self._denied_reads: set[str] = set()

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def _access_token(self) -> bytes:
        """Fetch an Entra token for the endpoint; azure-identity caches and renews it."""
        if self._credential is None:
            try:
                from azure.identity import ClientSecretCredential
            except ImportError as exc:
                raise ImportError(
                    "Fabric auth=token needs azure-identity: install the 'fabric' "
                    "extra (uv sync --extra fabric)"
                ) from exc
            self._credential = ClientSecretCredential(
                tenant_id=str(self._settings["tenant_id"]),
                client_id=str(self._settings["client_id"]),
                client_secret=str(self._settings["secret"]),
            )
        return _token_struct(self._credential.get_token(TOKEN_SCOPE).token)

    def _open(self) -> Any:
        pyodbc = _import_pyodbc()
        kwargs: dict[str, Any] = {
            "autocommit": True,
            "timeout": self._settings["login_timeout"] or DEFAULT_LOGIN_TIMEOUT_S,
        }
        if self._settings["auth"] == AUTH_TOKEN:
            kwargs["attrs_before"] = {SQL_COPT_SS_ACCESS_TOKEN: self._access_token()}
        connection = pyodbc.connect(_odbc_connection_string(self._settings), **kwargs)
        logger.info(
            "Opened Fabric connection to %s/%s (auth=%s)",
            self._settings["host"],
            self._database_name,
            self._settings["auth"],
        )
        return connection

    def _reset_connection(self) -> None:
        self._resolved_schemas = None
        if self._connection is not None:
            try:
                self._connection.close()
            except Exception:
                logger.debug("Failed to close Fabric connection", exc_info=True)
            self._connection = None

    def _run(
        self, sql: str, parameters: Optional[list], timeout_s: float | None
    ) -> pd.DataFrame:
        """Run *sql* on the shared connection, capped at *timeout_s* if given.

        pyodbc applies ``Connection.timeout`` as SQL_ATTR_QUERY_TIMEOUT to each
        cursor it creates, so setting it just before the cursor and clearing it
        after scopes the cap to this one statement.
        """
        connection = self._connection
        connection.timeout = 0 if timeout_s is None else max(1, math.ceil(timeout_s))
        try:
            cursor = connection.cursor()
        finally:
            connection.timeout = 0
        try:
            if parameters:
                cursor.execute(sql, parameters)
            else:
                cursor.execute(sql)
            if cursor.description is None:
                return pd.DataFrame()
            columns = [str(description[0]) for description in cursor.description]
            rows = [tuple(row) for row in cursor.fetchall()]
            return pd.DataFrame(rows, columns=columns)
        finally:
            try:
                cursor.close()
            except Exception:
                logger.debug("Failed to close Fabric cursor", exc_info=True)

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------

    @property
    def dialect(self) -> str:
        """Return this engine's sqlglot dialect name.

        Must be a member of ``sqlglot.dialects.DIALECTS`` — callers pass it
        straight to sqlglot without translation. See ``CONNECTOR_REGISTRY``.
        """
        return _DIALECT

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
        """Run one read-only query and return the result as a DataFrame.

        Parameters use pyodbc's ``?`` placeholders. With *timeout_s*, the driver
        cancels the statement once it has run that long. A connection that
        dropped underneath the statement is reopened and the query retried once.

        Raises:
            ReadOnlyViolation: *sql* is not a single ``SELECT`` / ``WITH`` query;
                nothing was sent.
            StatementTimeout: the statement outlived *timeout_s*.
        """
        started = time.monotonic()
        statement, parameters = prepare_statement(sql, parameters, self.dialect)
        pyodbc = _import_pyodbc()
        with self._lock:
            try:
                return self._run_capped(
                    pyodbc, statement, parameters, timeout_s, started
                )
            except pyodbc.Error as exc:
                if _sqlstate(exc) not in _CONNECTION_LOST_SQLSTATES:
                    raise
                logger.warning(
                    "Fabric connection to %s dropped (%s); reconnecting once",
                    self._database_name,
                    _sqlstate(exc),
                )
                self._reset_connection()
            try:
                return self._run_capped(
                    pyodbc, statement, parameters, timeout_s, started
                )
            except pyodbc.Error as exc:
                if _sqlstate(exc) in _CONNECTION_LOST_SQLSTATES:
                    self._reset_connection()
                raise

    def _run_capped(
        self,
        pyodbc: Any,
        sql: str,
        parameters: Optional[list],
        timeout_s: float | None,
        started: float,
    ) -> pd.DataFrame:
        """:meth:`_run`, with the driver's query timeout raised as StatementTimeout.

        The connection is opened first and outside that mapping: a login that
        times out reports the same HYT00, and it is not the statement's cap.
        """
        deadline = None if timeout_s is None else started + timeout_s
        if deadline is not None and time.monotonic() >= deadline:
            raise StatementTimeout.since(timeout_s, started)
        if self._connection is None:
            self._connection = self._open()
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise StatementTimeout.since(timeout_s, started)
        try:
            return self._run(sql, parameters, remaining)
        except pyodbc.Error as exc:
            if timeout_s is not None and _sqlstate(exc) in _TIMEOUT_SQLSTATES:
                raise StatementTimeout.since(timeout_s, started) from exc
            raise

    # ------------------------------------------------------------------
    # Schema introspection
    # ------------------------------------------------------------------

    def _keep_schemas(self, frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Shape *frame* to *columns* and drop rows outside the schema allowlist.

        Rows keep the schema names exactly as Fabric returns them. The
        allowlist is resolved against the database's real schema names first,
        so a read that happens to contain only ``sales`` cannot pick it up for
        an allowlist that named a distinct ``Sales``.
        """
        if frame.empty:
            return pd.DataFrame(columns=columns)
        if self._schema_allowlist:
            with self._lock:
                if self._resolved_schemas is None:
                    self._resolved_schemas = _resolve_schema_allowlist(
                        self._schema_allowlist, self.get_schemas()
                    )
                allowed = self._resolved_schemas
            keep = frame["table_schema"].astype(str).isin(allowed)
            frame = frame.loc[keep].reset_index(drop=True)
        return frame[columns]

    def _optional_read(
        self,
        what: str,
        sql: str,
        columns: list[str],
        *,
        level: int = logging.DEBUG,
        skip_if_denied: bool = False,
    ) -> pd.DataFrame:
        """Run a metadata read that some Fabric items do not support.

        A Lakehouse SQL endpoint, for one, may lack a catalog view a Warehouse
        serves -- reported as SQLSTATE 42S02, "Invalid object name". That is
        not an ingestion failure -- the item simply has none of *what* -- so it
        yields an empty, correctly shaped frame.

        With *skip_if_denied*, a permission denial on the object being read
        (Msg 229/230) is treated the same way and logged once per connector:
        the principal simply cannot see *what*, and one unreadable optional
        object must not fail the whole database. Only reads whose empty result
        is harmless may opt in -- an empty PK/FK frame erases stored keys.

        Anything else -- the login failed or timed out, the connection dropped
        and the reconnect-and-retry in :meth:`execute` still failed -- is not
        this connector's to swallow. It is re-raised with its message and
        SQLSTATE intact, the same as every other read, so
        :mod:`auto_ontology.connectors.db_errors` can classify it upstream
        instead of ingestion silently reporting an empty catalog.
        """
        pyodbc = _import_pyodbc()
        try:
            frame = self.execute(sql)
        except pyodbc.Error as exc:
            if skip_if_denied and _is_access_denied(exc):
                first = what not in self._denied_reads
                self._denied_reads.add(what)
                logger.log(
                    logging.WARNING if first else logging.DEBUG,
                    "Fabric database %s: no permission to read %s (%s); skipping it",
                    self._database_name,
                    what,
                    _sqlstate(exc),
                )
                return pd.DataFrame(columns=columns)
            if not _is_unsupported_feature(exc):
                raise
            logger.log(
                level,
                "Fabric database %s does not expose %s; returning none",
                self._database_name,
                what,
            )
            return pd.DataFrame(columns=columns)
        if "table_schema" not in columns:
            return frame if not frame.empty else pd.DataFrame(columns=columns)
        return self._keep_schemas(frame, columns)

    def get_schemas(self) -> list[str]:
        """List the database's user schemas.

        Used by the connection UI to offer a schema selection, and by the
        connection test -- it runs a real query, so it proves the endpoint,
        the credentials and the database all work.
        """
        frame = self.execute(
            f"SELECT name FROM sys.schemas WHERE name {_NOT_SYSTEM} ORDER BY name"
        )
        if frame.empty:
            return []
        return [str(name) for name in frame.iloc[:, 0].tolist()]

    def get_tables(self) -> pd.DataFrame:
        frame = self.execute(f"""
            SELECT
                TABLE_SCHEMA AS table_schema,
                TABLE_NAME AS table_name,
                CASE TABLE_TYPE
                    WHEN 'VIEW' THEN '{TableTypes.VIEW}'
                    ELSE '{TableTypes.BASE_TABLE}'
                END AS table_type
            FROM INFORMATION_SCHEMA.TABLES
            WHERE TABLE_SCHEMA {_NOT_SYSTEM}
            ORDER BY TABLE_SCHEMA, TABLE_NAME
        """)
        return self._keep_schemas(frame, _TABLE_SCHEMA)

    def get_columns(self) -> pd.DataFrame:
        frame = self.execute(f"""
            SELECT
                TABLE_SCHEMA AS table_schema,
                TABLE_NAME AS table_name,
                COLUMN_NAME AS column_name,
                DATA_TYPE AS data_type,
                CAST(CASE WHEN IS_NULLABLE = 'YES' THEN 1 ELSE 0 END AS BIT)
                    AS is_nullable,
                ORDINAL_POSITION AS ordinal_position
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA {_NOT_SYSTEM}
            ORDER BY TABLE_SCHEMA, TABLE_NAME, ORDINAL_POSITION
        """)
        frame = self._keep_schemas(frame, _COLUMN_SCHEMA)
        if not frame.empty:
            frame["is_nullable"] = frame["is_nullable"].map(
                lambda value: None if value is None else bool(value)
            )
        return frame

    def get_views(self) -> pd.DataFrame:
        """Return view definitions from ``sys.sql_modules``.

        Not ``INFORMATION_SCHEMA.VIEWS``, which truncates a definition at 4000
        characters.
        """
        frame = self.execute(f"""
            SELECT
                s.name AS table_schema,
                v.name AS table_name,
                m.definition AS view_definition
            FROM sys.views AS v
            JOIN sys.schemas AS s ON s.schema_id = v.schema_id
            LEFT JOIN sys.sql_modules AS m ON m.object_id = v.object_id
            WHERE s.name {_NOT_SYSTEM}
            ORDER BY s.name, v.name
        """)
        return self._keep_schemas(frame, _VIEW_SCHEMA)

    def get_pks(self) -> pd.DataFrame:
        """Return ``NOT ENFORCED`` primary keys; empty where the item has none."""
        return self._optional_read(
            "primary keys",
            f"""
            SELECT
                s.name AS table_schema,
                t.name AS table_name,
                c.name AS column_name,
                ic.key_ordinal AS ordinal_position
            FROM sys.key_constraints AS kc
            JOIN sys.tables AS t ON t.object_id = kc.parent_object_id
            JOIN sys.schemas AS s ON s.schema_id = t.schema_id
            JOIN sys.index_columns AS ic
              ON ic.object_id = kc.parent_object_id
             AND ic.index_id = kc.unique_index_id
            JOIN sys.columns AS c
              ON c.object_id = ic.object_id
             AND c.column_id = ic.column_id
            WHERE kc.type = 'PK'
              AND s.name {_NOT_SYSTEM}
            ORDER BY s.name, t.name, ic.key_ordinal
            """,
            _PK_SCHEMA,
        )

    def get_fks(self) -> pd.DataFrame:
        """Return ``NOT ENFORCED`` foreign keys; empty where the item has none."""
        return self._optional_read(
            "foreign keys",
            f"""
            SELECT
                ps.name AS table_schema,
                pt.name AS table_name,
                pc.name AS column_name,
                rs.name AS referenced_schema,
                rt.name AS referenced_table,
                rc.name AS referenced_column
            FROM sys.foreign_keys AS fk
            JOIN sys.foreign_key_columns AS fkc
              ON fkc.constraint_object_id = fk.object_id
            JOIN sys.tables AS pt ON pt.object_id = fkc.parent_object_id
            JOIN sys.schemas AS ps ON ps.schema_id = pt.schema_id
            JOIN sys.columns AS pc
              ON pc.object_id = fkc.parent_object_id
             AND pc.column_id = fkc.parent_column_id
            JOIN sys.tables AS rt ON rt.object_id = fkc.referenced_object_id
            JOIN sys.schemas AS rs ON rs.schema_id = rt.schema_id
            JOIN sys.columns AS rc
              ON rc.object_id = fkc.referenced_object_id
             AND rc.column_id = fkc.referenced_column_id
            WHERE ps.name {_NOT_SYSTEM}
            ORDER BY ps.name, pt.name, fk.name, fkc.constraint_column_id
            """,
            _FK_SCHEMA,
        )

    def get_queries(self, hours: int = 24) -> pd.DataFrame:
        """Return recent successful statements only when query history is enabled.

        Opt in with ``include_query_history=true``. Statements may contain
        other users' SQL and sensitive literals that ingestion stores and embeds.

        ``queryinsights.exec_requests_history`` is populated asynchronously, is
        missing on items or capacities without Query Insights, and needs
        Contributor or higher to read, which a Viewer principal lacks; in each
        case the result is simply empty.
        """
        if not self._settings["include_query_history"]:
            return pd.DataFrame(columns=_QUERY_SCHEMA)
        return self._optional_read(
            "queryinsights.exec_requests_history",
            f"""
            SELECT
                end_time,
                command AS query_text
            FROM queryinsights.exec_requests_history
            WHERE end_time >= DATEADD(hour, -{int(hours)}, SYSUTCDATETIME())
              AND status = 'Succeeded'
              AND command IS NOT NULL
            ORDER BY end_time DESC
            """,
            _QUERY_SCHEMA,
            level=logging.INFO,
            skip_if_denied=True,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def ping(self) -> None:
        """Verify the endpoint, the credentials, and that the database is readable."""
        self.execute("SELECT 1 AS ok")

    def close(self) -> None:
        with self._lock:
            self._reset_connection()
            credential, self._credential = self._credential, None
            if credential is not None:
                try:
                    credential.close()
                except Exception:
                    logger.debug("Failed to close Fabric credential", exc_info=True)
