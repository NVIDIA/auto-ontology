# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and cache SQLDatabase connectors from CONNECTION_STRINGS."""

from __future__ import annotations

import logging
import os
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from time import monotonic
from typing import Any, Mapping
from urllib.parse import unquote, unquote_plus, urlparse

from auto_ontology.catalog.table_filter import TableFilter, from_connection
from auto_ontology.connectors.base import SQLDatabase

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.athena import AthenaDatabase
from auto_ontology.connectors.bigquery import BigQueryDatabase
from auto_ontology.connectors.clickhouse import ClickHouseDatabase
from auto_ontology.connectors.databricks import DatabricksDatabase
from auto_ontology.connectors.duckdb import DuckDBDatabase
from auto_ontology.connectors.fabric import FabricDatabase
from auto_ontology.connectors.heavydb import HeavyDBDatabase
from auto_ontology.connectors.hologres import HologresDatabase
from auto_ontology.connectors.kyuubi import KyuubiDatabase
from auto_ontology.connectors.mysql import MySQLDatabase
from auto_ontology.connectors.odbc import ODBCDatabase
from auto_ontology.connectors.oracle import OracleDatabase
from auto_ontology.connectors.postgres import PostgresDatabase
from auto_ontology.connectors.presto import PrestoDatabase
from auto_ontology.connectors.redshift import RedshiftDatabase
from auto_ontology.connectors.snowflake import SnowflakeDatabase
from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.connectors.trino import TrinoDatabase

logger = logging.getLogger(__name__)

# Every connector here MUST expose a ``dialect`` that sqlglot recognises
# (one of ``sqlglot.dialects.DIALECTS``). Callers pass ``connector.dialect``
# straight into ``sqlglot.parse_one(read=...)`` / ``Expression.sql(dialect=...)``
# with no translation layer in between, and sqlglot raises on an unknown
# dialect *name* before it ever looks at the SQL — so a bad name is a hard
# error, not a silent fall back to the generic parser.
#
# An engine sqlglot has no dialect for must map itself onto the closest one it
# does have; see ``HeavyDBDatabase.dialect``, which reports ``"postgres"``.
# ``test_registry_dialects.py`` enforces this.
#
# Note the keys below are connection-string schemes, NOT dialects: ``postgresql``,
# ``heavydb`` and ``kyuubi`` are valid keys but none is a sqlglot dialect name.
CONNECTOR_REGISTRY: dict[str, type[SQLDatabase]] = {
    "hologres": HologresDatabase,
    "postgres": PostgresDatabase,
    "postgresql": PostgresDatabase,
    "redshift": RedshiftDatabase,
    "mysql": MySQLDatabase,
    "oracle": OracleDatabase,
    "databricks": DatabricksDatabase,
    "duckdb": DuckDBDatabase,
    "fabric": FabricDatabase,
    "snowflake": SnowflakeDatabase,
    "clickhouse": ClickHouseDatabase,
    "heavydb": HeavyDBDatabase,
    "kyuubi": KyuubiDatabase,
    "sqlite": SQLiteDatabase,
    "trino": TrinoDatabase,
    "presto": PrestoDatabase,
    "bigquery": BigQueryDatabase,
    "athena": AthenaDatabase,
    "odbc": ODBCDatabase,
}

_ConnectorSpec = tuple[str, list[str] | None, TableFilter]
_HOLOGRES_RETRY_SECONDS = 30
_cache_lock = threading.Lock()


@dataclass
class _ConnectorCache:
    # Preserve configured order when a failed source rejoins. Only failed
    # sources retain their connection strings, which can contain credentials.
    slots: list[SQLDatabase | None]
    pending: dict[int, _ConnectorSpec] = field(repr=False)
    retry_at: float = 0.0

    def available(self) -> list[SQLDatabase]:
        return [connector for connector in self.slots if connector is not None]

    def connect_pending(self) -> None:
        seen = {connector.database_name for connector in self.available()}
        for index, (cs, schemas, table_filter) in list(self.pending.items()):
            try:
                connector = create_connector(
                    cs, schemas=schemas, table_filter=table_filter
                )
            except (ValueError, ConnectionError, PermissionError):
                if cs.partition(":")[0].lower() != "hologres":
                    raise
                logger.warning("Skipping unavailable Hologres connection")
                continue
            database_name = connector.database_name
            if database_name in seen:
                logger.warning(
                    "Duplicate connector database_name %r — NeMo routes SQL by "
                    "database_name, so only one connector per name can be used. "
                    "Set metadata_database on the connection string to disambiguate.",
                    database_name,
                )
            seen.add(database_name)
            self.slots[index] = connector
            del self.pending[index]
        if self.pending:
            self.retry_at = monotonic() + _HOLOGRES_RETRY_SECONDS


_connectors: _ConnectorCache | None = None


_CONNECTION_SPLIT_RE = re.compile(r"[\r\n]+|,\s*(?=[a-zA-Z][a-zA-Z0-9+.-]*://)|,\s*$")


def parse_connection_strings(raw: str) -> list[str]:
    """Return connection URLs separated by commas, newlines, or both.

    Splits on commas only when followed by another URL scheme (or at the end of
    an entry), so query parameters like ``?schemas=public,analytics`` stay intact.
    """
    return [
        connection_string.strip().rstrip(",")
        for connection_string in _CONNECTION_SPLIT_RE.split(raw)
        if connection_string.strip().rstrip(",")
    ]


def configured_connection_strings() -> list[str]:
    """Return the ``CONNECTION_STRINGS`` entries from the environment, unredacted."""
    return parse_connection_strings(os.environ.get("CONNECTION_STRINGS", ""))


_SECRET_QUERY_NAME = re.compile(
    r"password|passphrase|secret|token|private_key|credentials", re.IGNORECASE
)


# ``urlparse`` drops literal tabs and line breaks from a URL, and any control
# character or space in front of it, before it parses the rest.
_DROPPED_BY_URLPARSE = str.maketrans("", "", "\t\r\n")
_STRIPPED_BY_URLPARSE = "".join(map(chr, range(0x21)))


# Far more layers of percent-encoding than a real value has.
_MAX_DECODE_PASSES = 5


def _may_hold_userinfo(value: str) -> bool:
    """Tell whether a query value may be a URL with a user name and password.

    An ``endpoint_url`` can be one. The value is decoded until it stops
    changing, so encoding it twice (``%2540``) does not hide the ``@``. One still
    changing after ``_MAX_DECODE_PASSES`` is assumed to hide something: each pass
    may strip only two characters, so going on could take quadratic time. A
    missing ``//`` does not clear a value: ``user:password@host`` is as secret
    without it.
    """
    for _ in range(_MAX_DECODE_PASSES):
        decoded = unquote(value)
        if decoded == value:
            value = unicodedata.normalize("NFKC", value)
            return "@" in value and ":" in value
        value = decoded
    return True


def _redact_query(query: str) -> str:
    """Mask the secret values of a query string, matching each name as decoded.

    Connectors read names with ``parse_qs``, which percent-decodes them, so
    ``%63redentials=KEY`` is the ``credentials`` parameter and must be masked
    like it. The name is kept as written; only its value is replaced. A value
    that may itself be a URL with credentials is masked whole, whatever its name.
    """
    pairs = []
    for pair in query.split("&"):
        name, separator, value = pair.partition("=")
        decoded = unquote_plus(name)
        if separator and value:
            if decoded == "truststore_data":
                pair = f"{name}=<keystore>"
            elif _SECRET_QUERY_NAME.search(decoded) or _may_hold_userinfo(value):
                pair = f"{name}=***"
        pairs.append(pair)
    return "&".join(pairs)


# Connectors whose URL is a file path. A ``:`` in one is usually part of the path
# (``sqlite::memory:``, ``sqlite:C:/data/x.db``), not the start of a password.
_FILE_PATH_SCHEMES = frozenset(
    name
    for name, connector_class in CONNECTOR_REGISTRY.items()
    if connector_class in (DuckDBDatabase, SQLiteDatabase)
)

_URL_SCHEME = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://")

# ``[userinfo@]host[:port]``, with several comma-separated hosts allowed.
_HOST = r"(?:\[[^\]]*\]|[^:@\[\],]*)(?::[0-9]+)?"
_AUTHORITY = re.compile(rf"(?:.*@)?{_HOST}(?:,{_HOST})*")


def _rejected_with_userinfo(url: str) -> bool:
    """Tell whether ``urlparse`` rejects *url* and it may hold user info.

    It rejects look-alikes such as a full-width ``：``, which NFKC turns into the
    real character. With one of those the user name cannot be told apart either.
    """
    try:
        urlparse(url)
    except ValueError:
        plain = unicodedata.normalize("NFKC", url)
        return "@" in plain or any(plain.count(c) > url.count(c) for c in ":/")
    return False


def redact_connection_string(connection_string: str) -> str:
    """Mask every credential in a connection string before logging or showing it.

    Connection strings carry a PAT (or, with per-user auth, a caller's exchanged
    Databricks token), so the raw value must never reach the logs or the UI.

    An uploaded Kyuubi truststore is also collapsed: it is base64 keystore bytes
    and runs to hundreds of kilobytes, which would otherwise be emitted verbatim
    on every connector failure. Secrets that travel in the query string rather
    than the password slot — a BigQuery service-account key, a Snowflake private
    key and its passphrase, a Kyuubi truststore password, an Athena session
    token — are masked by name.

    A password holding an unencoded ``/``, ``?``, ``#`` or ``@`` (``/`` is common
    in AWS secret keys) makes it impossible to tell where it ends. So unless the
    host part is well formed and no ``@`` follows it, everything after the first
    ``:`` is masked, host included, or the whole URL after its scheme when the
    host part has no ``:``. That also cuts short a valid URL with an ``@`` in its
    path or query, which is accepted.

    The result is built from the URL as ``urlparse`` reads it, so a stray tab or
    line break cannot make this function and a connector see different URLs.
    """
    connection_string = connection_string.translate(_DROPPED_BY_URLPARSE).lstrip(
        _STRIPPED_BY_URLPARSE
    )
    base, question, query = connection_string.partition("?")
    redacted = base + question + _redact_query(query)
    name = connection_string.partition(":")[0].split("+")[0].lower()
    is_file_path = name in _FILE_PATH_SCHEMES
    match = _URL_SCHEME.match(connection_string)
    if is_file_path and not match:
        return redacted  # ``sqlite:path`` has no host part to hold a password.
    start = match.end() if match else 0
    scheme, rest = redacted[:start], redacted[start:]
    # Read from the original: masking a query value may have removed an ``@``.
    raw = connection_string[start:]
    authority = re.split(r"[/?#]", raw, maxsplit=1)[0]
    if _rejected_with_userinfo(connection_string):
        return f"{scheme}***"
    at_sign_follows = "@" in unicodedata.normalize("NFKC", raw[len(authority) :])
    well_formed = _AUTHORITY.fullmatch(authority) and not at_sign_follows
    if well_formed or is_file_path:
        userinfo = authority.rpartition("@")[0]
        username, _, password = userinfo.partition(":")
        if not password:
            return redacted
        return f"{scheme}{username}:***{rest[len(userinfo) :]}"
    username, colon, _ = authority.partition(":")
    if colon:
        return f"{scheme}{username}:***"
    # With no user name to keep, all of it may be a secret: ``abc/def@host``.
    return f"{scheme}***" if at_sign_follows else redacted


def schema_filter(connection: Mapping[str, Any]) -> list[str] | None:
    """Clean optional ``schemas`` ingestion allowlist off a connection dict.

    Returns a list of non-empty schema names, or ``None`` when absent (meaning
    "all schemas"). Only honoured by connectors that support schema filtering.
    """
    raw = connection.get("schemas")
    if not isinstance(raw, list):
        return None
    schemas = [str(s).strip() for s in raw if str(s).strip()]
    return schemas or None


def _table_filter(connection: dict) -> TableFilter:
    """Build the regex table allow/deny filter off a connection dict.

    A malformed pattern is logged and dropped here rather than raised: this runs
    while loading every configured connection, and one bad pattern must not stop
    the others from loading. The API validates patterns on save (422), so an
    invalid one should never reach this point.
    """
    try:
        return from_connection(connection)
    except ValueError:
        logger.exception(
            "Ignoring invalid table filter on connection %r",
            connection.get("database"),
        )
        return TableFilter()


def invalidate_connectors_cache() -> None:
    """Drop cached connectors and outstanding retries after a settings change."""
    global _connectors
    with _cache_lock:
        cache, _connectors = _connectors, None
    if cache is not None:
        for connector in cache.available():
            try:
                connector.close()
            except Exception:
                logger.exception("Failed to close connector during cache invalidation")


def create_connector(
    connection_string: str,
    schemas: list[str] | None = None,
    table_filter: "TableFilter | None" = None,
) -> SQLDatabase:
    """Parse *connection_string*, select a connector class, and return an instance.

    *schemas* is an optional ingestion allowlist. It is only honoured by
    connectors that support schema filtering (currently Databricks, Snowflake,
    Kyuubi, Trino, PrestoDB, BigQuery, Athena, PostgreSQL, Hologres, Redshift,
    Fabric, Oracle, and ODBC). Other connectors ignore it.

    *table_filter* is the connection's regex allow/deny pair. Unlike *schemas*
    it applies to every connector, because it is enforced centrally in
    :func:`auto_ontology.catalog.extract.create_dataframe` rather than pushed
    down into each driver's introspection query.
    """
    try:
        try:
            parsed = urlparse(connection_string)
        except ValueError:
            # The original message can quote the user info, password included.
            raise ValueError(
                "Invalid connection string: not a valid URL. Percent-encode any "
                "special characters in the user name and password."
            ) from None
        scheme = parsed.scheme

        if not scheme:
            raise ValueError("Invalid connection string: No protocol scheme found.")

        connector_type = scheme.split("+", 1)[0].lower()
        connector_class = CONNECTOR_REGISTRY.get(connector_type)

        if connector_class is None:
            raise ValueError(f"Unsupported database type: {connector_type!r}")

        if schemas is not None and connector_class is HologresDatabase:
            connector = connector_class(connection_string, schemas=schemas)
        elif schemas and connector_class in (
            DatabricksDatabase,
            SnowflakeDatabase,
            KyuubiDatabase,
            TrinoDatabase,
            PrestoDatabase,
            BigQueryDatabase,
            AthenaDatabase,
            PostgresDatabase,
            RedshiftDatabase,
            FabricDatabase,
            OracleDatabase,
            ODBCDatabase,
        ):
            connector = connector_class(connection_string, schemas=schemas)
        else:
            connector = connector_class(connection_string)

        # Carried on the instance rather than passed to __init__: every
        # connector must honour it, and none of them should have to accept a
        # new constructor argument to do so.
        if table_filter is not None and table_filter.active:
            connector.table_filter = table_filter
        return connector

    except Exception:
        logger.exception(
            "Failed to initialize connector for connection string: %s",
            redact_connection_string(connection_string),
        )
        raise


def get_connectors_for_subject_token(
    subject_token: str | None,
) -> list[SQLDatabase]:
    """Build connectors, authenticating federated connections as the caller.

    Connections with "Authenticate as signed-in user" enabled get their stored
    PAT replaced by a token exchanged from *subject_token* (the caller's SSO
    JWT), so SQL runs under that user's Unity Catalog grants. Every other
    connection is untouched and reuses the shared cache.

    Fail-closed: a federated connection with no usable subject token raises
    rather than falling back to the stored PAT — otherwise the query would
    silently run with the PAT's broader privileges.

    Raises:
        DatabricksOAuthError: no subject token, or the exchange was rejected.
    """
    from auto_ontology.connectors.databricks_oauth import (
        DatabricksOAuthError,
        exchange_subject_token,
        uses_sso_federation,
    )
    from auto_ontology.dal.connections import list_connections

    try:
        connections = list_connections()
    except Exception:
        logger.exception("Failed to load connections for per-user Databricks auth")
        raise

    federated = [conn for conn in connections if uses_sso_federation(conn)]
    if not federated:
        return get_connectors()

    if not subject_token:
        raise DatabricksOAuthError(
            "This connection authenticates as the signed-in user, but the "
            "request carried no SSO token"
        )

    loaded: list[SQLDatabase] = []
    federated_names: set[str] = set()
    for conn in federated:
        access_token = exchange_subject_token(
            str(conn.get("host") or ""), subject_token
        )
        connection_string = build_connection_string(
            {**conn, "access_token_override": access_token}
        )
        connector = create_connector(
            connection_string,
            schemas=schema_filter(conn),
            table_filter=_table_filter(conn),
        )
        federated_names.add(connector.database_name)
        loaded.append(connector)

    # Non-federated connections keep their own credentials; reuse the shared
    # cache rather than rebuilding them per request.
    loaded.extend(
        connector
        for connector in get_connectors()
        if connector.database_name not in federated_names
    )
    return loaded


def saved_connection_objects(saved: list[Any]) -> list[dict[str, Any]]:
    """Return *saved* unchanged, or raise ``TypeError`` if a record is no object.

    Such a record means the store is damaged, so nothing from it is used, as
    before connections were built one at a time. Loading the rest would not be
    safe: ``databricks_oauth.any_connection_uses_sso_federation`` can fail on the
    same record and answer "no", and a connection meant to run as the signed-in
    user would then run on its stored token.

    The error names only the kind of value: its contents may be a credential.
    """
    for connection in saved:
        if not isinstance(connection, dict):
            raise TypeError(
                f"a saved connection is stored as {type(connection).__name__}, "
                "not as an object"
            )
    return saved


def _configured_specs() -> list[_ConnectorSpec]:
    from auto_ontology.dal.connections import list_connections

    # Each spec is (connection_string, schema_allowlist, table_filter). The
    # schema filter is honoured only during ingestion introspection
    # by the connectors listed in create_connector. The table filter
    # applies to every connector during ingestion. Neither limits retrieval.
    specs: list[_ConnectorSpec] = []
    try:
        saved = saved_connection_objects(list_connections())
    except Exception:
        logger.exception("Failed to load connection strings from the catalog")
        saved = []
    # One at a time: a saved connection that cannot be built (a required
    # field missing, say) is skipped, not allowed to take the others with it.
    for conn in saved:
        try:
            specs.append(
                (
                    build_connection_string(conn),
                    schema_filter(conn),
                    _table_filter(conn),
                )
            )
        except Exception:
            logger.exception(
                "Skipping saved connection %r: its connection string cannot be built",
                conn.get("database"),
            )
    if not specs:
        # CONNECTION_STRINGS carries no connection dict, so an env-configured
        # connection cannot express a table filter.
        raw = os.environ.get("CONNECTION_STRINGS", "")
        specs = [
            (connection_string, None, TableFilter())
            for connection_string in parse_connection_strings(raw)
        ]
    if not specs:
        logger.warning(
            "No connections configured. Add CONNECTION_STRINGS to your .env "
            "or create a connection in Settings → Connections."
        )
        return []
    return specs


def connector_retry_due() -> bool:
    """A warm worker may still have a nonempty but incomplete snapshot."""
    cache = _connectors
    return bool(cache and cache.pending and monotonic() >= cache.retry_at)


def get_connectors() -> list[SQLDatabase]:
    """Return cached connectors for all configured connections.

    Text-to-SQL resolves the execution connector from
    ``relevant_tables[*].database_name`` (see
    ``auto_ontology.retrieval.text_to_sql.connector_routing``).
    Each connector's ``database_name`` must therefore be unique across the
    returned list — use ``metadata_database`` on Snowflake URLs (or distinct
    physical databases) when wiring multiple connections.
    """
    global _connectors
    cache = _connectors
    if cache is not None and not connector_retry_due():
        return cache.available()

    # A single caller probes unavailable sources. Concurrent callers continue
    # to use the healthy connectors while the probe is in progress.
    if not _cache_lock.acquire(blocking=cache is None):
        assert cache is not None  # Cold callers wait for the initial load.
        return cache.available()
    try:
        if _connectors is None:
            specs = _configured_specs()
            if not specs:
                return []
            cache = _ConnectorCache([None] * len(specs), dict(enumerate(specs)))
            cache.connect_pending()
            _connectors = cache
        elif connector_retry_due():
            _connectors.connect_pending()
        return _connectors.available()
    finally:
        _cache_lock.release()
