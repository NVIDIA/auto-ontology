# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and cache SQLDatabase connectors from CONNECTION_STRINGS."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import unicodedata
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, NamedTuple
from urllib.parse import parse_qs, unquote, unquote_plus, urlparse

from auto_ontology.catalog.table_filter import TableFilter, from_connection
from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.dal.scope_lock import share_scope

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.athena import AthenaDatabase
from auto_ontology.connectors.bigquery import BigQueryDatabase
from auto_ontology.connectors.clickhouse import ClickHouseDatabase
from auto_ontology.connectors.databricks import DatabricksDatabase
from auto_ontology.connectors.duckdb import DuckDBDatabase
from auto_ontology.connectors.fabric import FabricDatabase
from auto_ontology.connectors.heavydb import HeavyDBDatabase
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


class _Source(NamedTuple):
    """Retry by saved name, or by URL for environment-only sources."""

    database: str
    env_url: str | None = None


_connectors: list[SQLDatabase] | None = None

# Never cache a failed source's resolved Vault credentials or filter settings.
_pending: list[_Source] = []
_retry_after: float = 0.0
_RETRY_INTERVAL_S = 30.0
_connectors_lock = threading.Lock()
_connectors_condition = threading.Condition(_connectors_lock)
_cache_generation = 0
_retrying_generation: int | None = None
_loading_token: object | None = None


def _env_source_database_name(connection_string: str) -> str:
    """Best-effort catalog name from an env URL so outages scope to that database."""
    try:
        parsed = urlparse(connection_string)
    except ValueError:
        return ""
    scheme = parsed.scheme.split("+", 1)[0].lower()
    if not scheme:
        return ""
    query = {k.lower(): v for k, v in parse_qs(parsed.query).items() if v}
    for key in ("metadata_database", "database", "catalog"):
        value = unquote(query[key][0]).strip() if key in query else ""
        if value:
            return value
    raw_path = unquote(parsed.path or "").strip()
    if scheme in {"sqlite", "duckdb"}:
        trimmed = raw_path.lstrip("/")
        return Path(trimmed).stem if trimmed and trimmed != ":memory:" else ""
    if scheme == "bigquery":
        path = unquote(parsed.path.strip("/")).strip()
        return path or unquote(parsed.netloc or "").strip()
    segment = raw_path.lstrip("/").split("/", 1)[0].strip()
    return segment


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
    """Drop cached connectors so the next :func:`get_connectors` reloads."""
    global _connectors, _pending, _retry_after, _cache_generation
    global _retrying_generation, _loading_token
    with _connectors_condition:
        connectors = _connectors or []
        _connectors = None
        _pending = []
        _retry_after = 0.0
        _cache_generation += 1
        _retrying_generation = None
        _loading_token = None
        _connectors_condition.notify_all()
    for connector in connectors:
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
    Kyuubi, Trino, PrestoDB, BigQuery, Athena, PostgreSQL, Redshift, Fabric, Oracle,
    and ODBC); for others it is ignored so their behaviour is unchanged.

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

        if schemas and connector_class in (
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


def get_connector_snapshot_for_subject_token(
    subject_token: str | None,
) -> "ConnectorSnapshot":
    """Like :func:`get_connectors_for_subject_token`, keeping unavailable names."""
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
        return get_connector_snapshot()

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

    shared = get_connector_snapshot()
    loaded.extend(
        connector
        for connector in shared.loaded
        if connector.database_name not in federated_names
    )
    federated_folded = {name.strip().casefold() for name in federated_names}
    pending = tuple(
        name
        for name in shared.pending
        if not name or name.strip().casefold() not in federated_folded
    )
    return ConnectorSnapshot(tuple(loaded), pending)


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
    return list(get_connector_snapshot_for_subject_token(subject_token).loaded)


def _load_connector(
    source: _Source,
    loaded: list[SQLDatabase],
    *,
    connection: dict[str, Any] | None = None,
    existing_names: set[str] | None = None,
) -> bool:
    """Build one connector from *source* and append it to *loaded*.

    ``False`` when the connection cannot be loaded: it is logged and skipped so
    the remaining connections still load.
    """
    try:
        if connection is not None:
            cs = build_connection_string(connection)
            schemas = schema_filter(connection)
            table_filter = _table_filter(connection)
        elif source.env_url is not None:
            cs, schemas, table_filter = source.env_url, None, TableFilter()
        else:
            return False
    except Exception:
        logger.exception(
            "Skipping saved connection %r: its connection string cannot be built",
            source.database,
        )
        return False
    try:
        connector = create_connector(cs, schemas=schemas, table_filter=table_filter)
    except Exception:
        # create_connector already logged the failure with the connection
        # string redacted.
        logger.error(
            "Skipping connection %s: its connector could not be created",
            redact_connection_string(cs),
        )
        return False
    database_name = connector.database_name
    if (existing_names and database_name in existing_names) or any(
        other.database_name == database_name for other in loaded
    ):
        logger.warning(
            "Duplicate connector database_name %r — NeMo routes SQL by "
            "database_name, so only one connector per name can be used. "
            "Set metadata_database on the connection string to disambiguate.",
            database_name,
        )
    loaded.append(connector)
    return True


def _publish_retry(
    source: _Source,
    connector: SQLDatabase,
    connection: dict[str, Any] | None,
    generation: int,
) -> bool:
    """Revalidate after login and publish while API mutations are excluded."""
    from auto_ontology.dal.connections import list_connections

    # Never take the process cache lock during a database or Vault read.
    guard = share_scope(source.database) if connection is not None else nullcontext()
    with guard:
        if connection is not None and list_connections(
            database_name=source.database
        ) != [connection]:
            return False
        with _connectors_condition:
            if generation != _cache_generation or _connectors is None:
                return False
            if source not in _pending:
                return False
            _pending.remove(source)
            _connectors.append(connector)
            return True


def _retry_connectors(
    sources: list[_Source],
    generation: int,
    existing_names: set[str],
) -> None:
    """Retry unavailable sources off the request path and publish the results."""
    global _connectors, _pending, _retry_after, _retrying_generation
    pending: list[_Source] = []
    # Resolve the current catalog once per batch, outside the cache lock.
    # A failed read must not replay old credentials or trigger env fallback.
    current: dict[str, dict[str, Any]] | None = None
    if any(source.env_url is None for source in sources):
        from auto_ontology.dal.connections import list_connections

        try:
            current = {str(c.get("database") or ""): c for c in list_connections()}
        except Exception:
            logger.exception("Failed to refresh unavailable connections")

    for source in sources.copy():
        connection = None
        if source.env_url is None:
            if current is None:
                pending.append(source)
                continue
            connection = current.get(source.database)
            if connection is None:
                # list_connections also omits unresolved Vault-only records.
                # Drop a deleted source only when the secret is gone too.
                from auto_ontology.connectors.vault import has_secret

                try:
                    if has_secret(source.database):
                        pending.append(source)
                except Exception:
                    logger.exception("Could not verify removal of %r", source.database)
                    pending.append(source)
                continue
        loaded: list[SQLDatabase] = []
        if not _load_connector(
            source, loaded, connection=connection, existing_names=existing_names
        ):
            pending.append(source)
            continue
        [connector] = loaded
        try:
            published = _publish_retry(source, connector, connection, generation)
        except Exception:
            logger.exception("Failed to verify retried connection %r", source.database)
            published = False
        if published:
            existing_names.add(connector.database_name)
            continue
        pending.append(source)
        try:
            connector.close()
        except Exception:
            logger.exception("Failed to close an unpublished connector")

    with _connectors_condition:
        if generation == _cache_generation and _connectors is not None:
            if not _connectors and not pending:
                # The last failed record was deleted. Allow a fresh cold load.
                _connectors = None
            _pending = pending
            _retry_after = time.monotonic() + _RETRY_INTERVAL_S
        if _retrying_generation == generation:
            _retrying_generation = None


class ConnectorSnapshot(NamedTuple):
    """Loaded connectors and pending names captured under the same cache lock."""

    loaded: tuple[SQLDatabase, ...]
    pending: tuple[str, ...] = ()

    def unavailable(self, database: str) -> bool:
        key = database.strip().casefold()
        return bool(key) and any(
            name and name.casefold() == key for name in self.pending
        )

    def resolve(self, database: str) -> SQLDatabase | None:
        """Never substitute a folded match for an unavailable saved source."""
        exact = database.strip()
        if not exact:
            return None
        for connector in self.loaded:
            name = str(getattr(connector, "database_name", "") or "").strip()
            if name == exact:
                return connector
        if self.unavailable(exact):
            return None
        key = exact.casefold()
        matches = [
            c
            for c in self.loaded
            if str(getattr(c, "database_name", "") or "").strip().casefold() == key
        ]
        return matches[0] if len(matches) == 1 else None

    def resolve_for_compile(self, database: str) -> SQLDatabase | None:
        """Keep catalog-only compilation, but never downgrade a failed connection."""
        connector = self.resolve(database)
        if connector is None and self.unavailable(database):
            raise RuntimeError(
                f"Connector unavailable for semantic compile: {database!r}. Retry after reconnecting."
            )
        return connector


def _snapshot_locked() -> ConnectorSnapshot:
    return ConnectorSnapshot(
        tuple(_connectors or ()), tuple(source.database.strip() for source in _pending)
    )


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


def get_connectors() -> list[SQLDatabase]:
    """Return a copy of the currently loaded connectors."""
    return list(get_connector_snapshot().loaded)


def get_connector_snapshot() -> ConnectorSnapshot:
    """Return cached connectors for all configured connections.

    Text-to-SQL resolves the execution connector from
    ``relevant_tables[*].database_name`` (see
    ``auto_ontology.retrieval.text_to_sql.connector_routing``).
    Each connector's ``database_name`` must therefore be unique across the
    returned list — use ``metadata_database`` on Snowflake URLs (or distinct
    physical databases) when wiring multiple connections.

    A connection that cannot be loaded is skipped rather than failing the rest:
    a saved connection can name a type this runtime cannot serve (an older image
    without its driver, a missing trust setting), and the catalog is shared
    across runtimes. Skipped connections are retried every
    ``_RETRY_INTERVAL_S`` seconds and join the cache once they load.
    """
    global _connectors, _pending, _retry_after, _retrying_generation
    global _loading_token
    from auto_ontology.dal.connections import list_connections

    while True:
        with _connectors_condition:
            while _connectors is None and _loading_token is not None:
                _connectors_condition.wait()

            if _connectors is None:
                generation = _cache_generation
                token = object()
                _loading_token = token
            else:
                if (
                    _pending
                    and time.monotonic() >= _retry_after
                    and _retrying_generation != _cache_generation
                ):
                    _retrying_generation = _cache_generation
                    existing_names = {c.database_name for c in _connectors}
                    try:
                        threading.Thread(
                            target=_retry_connectors,
                            args=(list(_pending), _cache_generation, existing_names),
                            name="connector-retry",
                            daemon=True,
                        ).start()
                    except Exception:
                        logger.exception("Failed to start connector retry thread")
                        _retrying_generation = None
                        _retry_after = time.monotonic() + _RETRY_INTERVAL_S
                return _snapshot_locked()

        # Each source yields (connection string, schema allowlist, and table filter).
        # Build connector instances after releasing the cache lock so invalidation
        # and concurrent readers can proceed while a driver waits for a connection.
        loaded: list[SQLDatabase] = []
        stale_connectors: list[SQLDatabase] = []
        stale_load = False
        published = False
        try:
            sources: list[tuple[_Source, dict[str, Any] | None]] = []
            try:
                sources = [
                    (_Source(str(conn.get("database") or "")), conn)
                    for conn in saved_connection_objects(list_connections())
                ]
            except Exception:
                logger.exception("Failed to load connection strings from the catalog")
            # The environment is a fallback for an empty or unreadable catalog only.
            # When the catalog has connections and every one fails to load, mixing in
            # the environment would answer for connections nobody configured here.
            if not sources:
                # CONNECTION_STRINGS carries no connection dict, so an env-configured
                # connection cannot express a table filter.
                sources = [
                    (_Source(_env_source_database_name(cs), cs), None)
                    for cs in configured_connection_strings()
                ]

            pending = [
                source
                for source, conn in sources
                if not _load_connector(source, loaded, connection=conn)
            ]
            if not sources:
                logger.warning(
                    "No connections configured. Add CONNECTION_STRINGS to your .env "
                    "or create a connection in Settings → Connections."
                )

            with _connectors_condition:
                if generation != _cache_generation or _loading_token is not token:
                    stale_connectors = loaded
                    stale_load = True
                elif sources:
                    _retry_after = time.monotonic() + _RETRY_INTERVAL_S
                    _pending = pending
                    _connectors = loaded
                    published = True
                snapshot = _snapshot_locked()
        except Exception:
            logger.exception("Failed to load configured connectors")
            with _connectors_condition:
                if not published:
                    stale_connectors = loaded
                snapshot = _snapshot_locked()
        finally:
            with _connectors_condition:
                if _loading_token is token:
                    _loading_token = None
                    _connectors_condition.notify_all()

        for connector in stale_connectors:
            try:
                connector.close()
            except Exception:
                logger.exception(
                    "Failed to close a stale connector after cache invalidation"
                )

        if stale_load:
            continue
        return snapshot
