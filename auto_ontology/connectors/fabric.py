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
  (``Authentication=ActiveDirectoryServicePrincipal``). ``auth=default`` takes
  no credentials in the URL: azure-identity's ``DefaultAzureCredential``
  supplies the token from the environment (``AZURE_*`` variables, workload or
  managed identity, or a developer's ``az login``), so the connection runs
  with that identity's own Fabric permissions.
* **Query history is opt-in.** ``include_query_history=true`` enables Query
  Insights ingestion, which can expose other users' SQL and literal values.
* **Constraints are metadata only.** A Warehouse accepts primary and foreign
  keys solely as ``NOT ENFORCED``; they are still recorded in
  ``sys.key_constraints`` and ``sys.foreign_keys``, so they are read from
  there. A Lakehouse SQL endpoint usually declares none, in which case
  those reads come back empty.
* **T-SQL.** Callers use native ``TOP`` or ``OFFSET/FETCH`` row limits.
  Queries containing ``LIMIT`` are refused before opening a connection.
* **Read-only by design.** :meth:`FabricDatabase.execute` refuses anything but
  a single ``SELECT`` / ``WITH`` query before it reaches the endpoint. The
  grant on the endpoint remains the real boundary; this keeps a generated
  statement from ever testing it.

Example
-------
::

    CONNECTION_STRINGS=fabric://<client_id>:<secret>@<workspace>.datawarehouse.fabric.microsoft.com/<database>?tenant_id=<tenant>
    CONNECTION_STRINGS=fabric://<workspace>.datawarehouse.fabric.microsoft.com/<database>?auth=default
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import re
import secrets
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
AUTH_DEFAULT = "default"
_AUTH_MODES = frozenset({AUTH_SERVICE_PRINCIPAL, AUTH_TOKEN, AUTH_DEFAULT})

# Pool keys read the tid and oid claims of an access token (see
# _token_principal); a payload longer than this is not parsed.
_MAX_TOKEN_PAYLOAD_CHARS = 16_384
_GUID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")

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
    "constraint_name",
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
        fabric://HOST[:1433]/DATABASE?auth=default

    ``auth`` is ``token`` (the default; needs ``tenant_id``),
    ``service_principal`` (the ODBC driver signs in) or ``default`` (the
    ambient azure-identity credential; no client id, secret or ``tenant_id``
    in the URL, since a managed identity cannot honour a tenant; the
    environment chooses it). Query history is disabled
    unless ``include_query_history=true`` is supplied.
    ``driver`` and ``login_timeout`` override the ODBC driver name and the
    seconds allowed to establish a connection.
    """
    parsed = urlparse(connection_string)
    if parsed.scheme.split("+", 1)[0].lower() != "fabric":
        raise ValueError("Not a Fabric connection string (expected fabric://...)")
    if not parsed.hostname:
        raise ValueError("Fabric connection string is missing the SQL endpoint host")

    query = parse_qs(parsed.query)
    auth = (_first(query, "auth") or AUTH_TOKEN).lower()
    if auth not in _AUTH_MODES:
        # The value is not echoed: a secret pasted into the wrong field would
        # otherwise reach the logs.
        raise ValueError(
            "Unsupported Fabric auth (use service_principal, token or default)"
        )

    client_id = unquote(parsed.username or "")
    secret = unquote(parsed.password or "")
    if auth == AUTH_DEFAULT:
        if client_id or secret:
            raise ValueError(
                "Fabric auth=default takes no client id or secret: the identity "
                "comes from the environment (use auth=token for a service principal)"
            )
    elif not client_id or not secret:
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

    tenant_id = _first(query, "tenant_id")
    if auth == AUTH_TOKEN and not tenant_id:
        raise ValueError("Fabric auth=token requires tenant_id")
    if auth == AUTH_DEFAULT and tenant_id:
        raise ValueError(
            "Fabric auth=default takes no tenant_id: set the tenant in the "
            "environment (AZURE_TENANT_ID, or az login --tenant)"
        )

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


def _odbc_connection_string(
    settings: dict[str, Any], principal: str | None = None
) -> str:
    """Build the driver connection string; credentials only on the driver path.

    *principal* names the account the access token was issued to (see
    :func:`_token_principal`); it goes into the pool key of token modes.
    """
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
    else:
        parts.append(f"APP={_odbc_value(_pool_identity(settings, principal))}")
    return ";".join(parts) + ";"


def _pool_identity(settings: dict[str, Any], principal: str | None = None) -> str:
    """Name the token's identity in the connection string, so pools keep it apart.

    unixODBC keys its connection pool on the connection string alone, not on
    the ``SQL_COPT_SS_ACCESS_TOKEN`` pre-connect attribute, and ``odbcinst.ini``
    can turn pooling on whatever pyodbc asks. Without this, every token mode
    builds the same string for one endpoint, and a pooled session opened as
    one identity could serve a connection meant for another. The value is
    ``auto-ontology/<mode>/<hash>``: the mode shows, while the client ID,
    tenant and the token's principal are hashed.
    """
    identity = "\0".join(
        (
            settings["auth"],
            settings["client_id"],
            settings["tenant_id"] or "",
            principal or "",
        )
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return f"auto-ontology/{settings['auth']}/{digest}"


def _token_principal(token: str) -> str:
    """The tenant and object ID an Entra access token was issued to.

    The claims are read, not verified: the endpoint verifies the token, and
    this value only keys the connection pool. A token that is not a
    three-part JWT with GUID ``tid`` and ``oid`` claims gets a random value,
    so its session is never handed to another connection.
    """
    unattributed = f"unattributed:{secrets.token_hex(16)}"
    segments = token.split(".")
    if len(segments) != 3 or len(segments[1]) > _MAX_TOKEN_PAYLOAD_CHARS:
        return unattributed
    payload = segments[1]
    try:
        raw = base64.b64decode(
            payload + "=" * (-len(payload) % 4), altchars=b"-_", validate=True
        )
        claims = json.loads(raw)
    except (ValueError, RecursionError):
        return unattributed
    if not isinstance(claims, dict):
        return unattributed
    tenant, subject = claims.get("tid"), claims.get("oid")
    if not (
        isinstance(tenant, str)
        and isinstance(subject, str)
        and _GUID.fullmatch(tenant)
        and _GUID.fullmatch(subject)
    ):
        return unattributed
    return f"{tenant.lower()}/{subject.lower()}"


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
    # Second layer under _pool_identity: stop pyodbc from asking the driver
    # manager to pool (unixODBC 2.3.12+ honours that request). The flag cannot
    # turn off pooling that odbcinst.ini enables, and pyodbc reads it only
    # when it opens its first connection; every connection here comes through
    # this function first.
    pyodbc.pooling = False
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


def _has_limit_keyword(sql: str, dialect: str, tree: exp.Expression) -> bool:
    """Whether *sql* spells a row cap as ``LIMIT``, which T-SQL lacks.

    sqlglot parses ``LIMIT n`` and T-SQL's native ``TOP n`` into the same
    ``exp.Limit`` node, so only the tokens tell them apart.
    """
    tokens = sqlglot.Dialect.get_or_raise(dialect).tokenize(sql)
    identifiers = {
        (identifier.meta.get("start"), identifier.meta.get("end"))
        for identifier in tree.find_all(exp.Identifier)
    }
    return any(
        token.token_type == TokenType.LIMIT
        and (token.start, token.end) not in identifiers
        for token in tokens
    )


# T-SQL lets statements follow each other with no ``;``, and sqlglot folds that
# into one SELECT (``SELECT 1 DELETE FROM t``), so check the tokens too.
_WRITE_KEYWORD_TOKENS = frozenset(
    getattr(TokenType, name)
    for name in ("DELETE", "INSERT", "UPDATE", "DROP", "ALTER", "CREATE", "MERGE")
    + ("TRUNCATE", "GRANT", "EXECUTE")
    if hasattr(TokenType, name)
)


def prepare_read_only(sql: str, dialect: str = _DIALECT) -> str:
    """Validate one read-only T-SQL query and preserve its text and binding order.

    Callers must use TOP or OFFSET/FETCH. Internal profiling and join probes
    generate dialect-specific limits, so this connector does not translate LIMIT.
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
    tokens = sqlglot.tokenize(sql, read=dialect)
    for previous, token, following in zip([None, *tokens], tokens, [*tokens[1:], None]):
        if token.token_type not in _WRITE_KEYWORD_TOKENS:
            continue
        # An alias or qualified name, a function call, or ``OPTION (MERGE UNION)``.
        if (
            previous is not None
            and previous.token_type in (TokenType.ALIAS, TokenType.DOT)
        ) or (
            following is not None
            and following.token_type
            in (TokenType.L_PAREN, TokenType.UNION, TokenType.JOIN)
        ):
            continue
        raise ReadOnlyViolation(
            f"Fabric connector is read-only: found {token.text.upper()} keyword"
        )
    if _has_limit_keyword(sql, dialect, tree):
        raise ReadOnlyViolation(
            "Fabric does not support LIMIT; use SELECT TOP (n) or "
            "ORDER BY ... OFFSET ... ROWS FETCH NEXT ... ROWS ONLY"
        )
    return sql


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
        ``fabric://client_id:secret@<workspace>.datawarehouse.fabric.microsoft.com/<database>?tenant_id=<tenant>``,
        or ``fabric://<workspace>.datawarehouse.fabric.microsoft.com/<database>?auth=default``
        for the ambient identity. See :func:`_parse_connection_string` for the
        authentication modes.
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

    def _access_token(self) -> str:
        """Fetch an Entra token for the endpoint with the reusable credential."""
        if self._credential is None:
            self._credential = self._new_credential()
        return str(self._credential.get_token(TOKEN_SCOPE).token)

    def _new_credential(self) -> Any:
        try:
            from azure import identity
        except ImportError as exc:
            raise ImportError(
                f"Fabric auth={self._settings['auth']} needs azure-identity: install "
                "the 'fabric' extra (uv sync --extra fabric)"
            ) from exc
        if self._settings["auth"] == AUTH_DEFAULT:
            # A server must never open a browser to sign in.
            return identity.DefaultAzureCredential(
                exclude_interactive_browser_credential=True
            )
        return identity.ClientSecretCredential(
            tenant_id=str(self._settings["tenant_id"]),
            client_id=str(self._settings["client_id"]),
            client_secret=str(self._settings["secret"]),
        )

    def _open(self) -> Any:
        pyodbc = _import_pyodbc()
        kwargs: dict[str, Any] = {
            "autocommit": True,
            "timeout": self._settings["login_timeout"] or DEFAULT_LOGIN_TIMEOUT_S,
        }
        principal = None
        if self._settings["auth"] in (AUTH_TOKEN, AUTH_DEFAULT):
            token = self._access_token()
            principal = _token_principal(token)
            kwargs["attrs_before"] = {SQL_COPT_SS_ACCESS_TOKEN: _token_struct(token)}
        connection = pyodbc.connect(
            _odbc_connection_string(self._settings, principal), **kwargs
        )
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
        uses the remaining budget from the start of this call. A dropped
        connection is reopened once, and the retry shares that budget.
        Lock waits use the same budget. Authentication and connection setup
        have separate timeouts and can extend the call; their elapsed time is
        deducted before submitting a statement. ODBC rounds query caps up to
        whole seconds.

        Raises:
            ReadOnlyViolation: *sql* is not a single ``SELECT`` / ``WITH`` query;
                nothing was sent.
            StatementTimeout: the statement outlived *timeout_s*.
        """
        started = time.monotonic()
        statement = prepare_read_only(sql, self.dialect)
        pyodbc = _import_pyodbc()
        wait = (
            -1
            if timeout_s is None
            else max(0, timeout_s - (time.monotonic() - started))
        )
        if not self._lock.acquire(timeout=wait):
            raise StatementTimeout.since(timeout_s, started)
        try:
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
        finally:
            self._lock.release()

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
                rc.name AS referenced_column,
                fk.name AS constraint_name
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
