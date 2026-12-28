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
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any, Mapping, NamedTuple
from urllib.parse import unquote_plus, urlparse

from auto_ontology.catalog.table_filter import TableFilter, from_connection
from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.dal.scope_lock import hold_scope, share_scope

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.bigquery import BigQueryDatabase
from auto_ontology.connectors.clickhouse import ClickHouseDatabase
from auto_ontology.connectors.databricks import DatabricksDatabase
from auto_ontology.connectors.duckdb import DuckDBDatabase
from auto_ontology.connectors.fabric import FabricDatabase
from auto_ontology.connectors.heavydb import HeavyDBDatabase
from auto_ontology.connectors.kyuubi import KyuubiDatabase
from auto_ontology.connectors.mysql import MySQLDatabase
from auto_ontology.connectors.mssql import MSSQLDatabase
from auto_ontology.connectors.odbc import ODBCDatabase
from auto_ontology.connectors.oracle import OracleDatabase
from auto_ontology.connectors.postgres import PostgresDatabase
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
    "mysql": MySQLDatabase,
    "mssql": MSSQLDatabase,
    "sqlserver": MSSQLDatabase,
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
    "bigquery": BigQueryDatabase,
    "odbc": ODBCDatabase,
}

ScopeToken = tuple[str | None, tuple[str, ...], str, str, str]


class StaleScopeError(RuntimeError):
    """A catalog write or embedding sync was superseded by a newer connection config."""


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


def _redact_query(query: str) -> str:
    """Mask the secret values of a query string, matching each name as decoded.

    Connectors read names with ``parse_qs``, which percent-decodes them, so
    ``%63redentials=KEY`` is the ``credentials`` parameter and must be masked
    like it. The name is kept as written; only its value is replaced.
    """
    pairs = []
    for pair in query.split("&"):
        name, separator, value = pair.partition("=")
        decoded = unquote_plus(name)
        if separator and value:
            if decoded == "truststore_data":
                pair = f"{name}=<keystore>"
            elif _SECRET_QUERY_NAME.search(decoded):
                pair = f"{name}=***"
        pairs.append(pair)
    return "&".join(pairs)


def redact_connection_string(connection_string: str) -> str:
    """Mask every credential in a connection string before logging or showing it.

    Connection strings carry a PAT (or, with per-user auth, a caller's exchanged
    Databricks token), so the raw value must never reach the logs or the UI.

    An uploaded Kyuubi truststore is also collapsed: it is base64 keystore bytes
    and runs to hundreds of kilobytes, which would otherwise be emitted verbatim
    on every connector failure. Secrets that travel in the query string rather
    than the password slot — a BigQuery service-account key, a Snowflake private
    key and its passphrase, a Kyuubi truststore password — are masked by name.
    """
    base, question, query = connection_string.partition("?")
    connection_string = base + question + _redact_query(query)
    try:
        parsed = urlparse(connection_string)
    except ValueError:
        return "<unparseable connection string>"
    if not parsed.password:
        return connection_string
    userinfo, hostinfo = parsed.netloc.rsplit("@", 1)
    username = userinfo.split(":", 1)[0]
    return parsed._replace(netloc=f"{username}:***@{hostinfo}").geturl()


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


def connection_scope_token(connection: Mapping[str, Any]) -> ScopeToken:
    """Return the saved scope revision, filter, and principal tuple for *connection*.

    Used to fence catalog writes and embedding syncs so an older refresh
    (including one running under an earlier login or broader/narrower filter)
    cannot overwrite or erase a catalog published under a newer or deleted
    connection config.
    """
    version = connection.get("scope_version")
    schemas = tuple(sorted(schema_filter(connection) or ()))
    allow = str(connection.get("table_allow_regex") or "")
    deny = str(connection.get("table_deny_regex") or "")
    user = str(connection.get("user") or "").strip()
    return (None if version is None else str(version), schemas, allow, deny, user)


def saved_connection_scope_token(database_name: str) -> ScopeToken | None:
    """Return the current saved scope token for *database_name*, or ``None``."""
    from auto_ontology.dal.connections import list_connections

    target = database_name.strip()
    if not target:
        return None
    connections = list_connections()
    for conn in connections:
        if str(conn.get("database") or "").strip() == target:
            return connection_scope_token(conn)
    folded = target.casefold()
    for conn in connections:
        if str(conn.get("database") or "").strip().casefold() == folded:
            return connection_scope_token(conn)
    return None


def is_scope_authorized(
    database_name: str, authorized_token: ScopeToken | None
) -> bool:
    """Whether *authorized_token* still matches the saved connection for *database_name*.

    Connectors built from the registry always carry a non-``None`` token, so any
    filter edit, principal/login change, scope revision bump, or connection
    deletion fails closed. Direct/standalone callers without a token are
    permitted only when no saved connection manages *database_name*.
    """
    if not database_name or not database_name.strip():
        return False
    current_token = saved_connection_scope_token(database_name)
    if authorized_token is None:
        return current_token is None
    return current_token == authorized_token


is_empty_scope_authorized = is_scope_authorized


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
    Kyuubi, Trino, BigQuery, PostgreSQL, Fabric, Oracle, ODBC, and SQL Server); for others it is
    ignored so their behaviour is unchanged.

    *table_filter* is the connection's regex allow/deny pair. Unlike *schemas*
    it applies to every connector, because it is enforced centrally in
    :func:`auto_ontology.catalog.extract.create_dataframe` rather than pushed
    down into each driver's introspection query.
    """
    try:
        parsed = urlparse(connection_string)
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
            BigQueryDatabase,
            PostgresDatabase,
            FabricDatabase,
            OracleDatabase,
            MSSQLDatabase,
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
        logger.exception("Skipping a connection: cannot build its connection string")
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
    if connection is not None:
        connector.authorized_scope_token = connection_scope_token(connection)
        if isinstance(connector, MSSQLDatabase):
            connector.saved_database = source.database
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


@contextmanager
def guard_catalog_publication(
    connector: SQLDatabase, *, replace_empty: bool = False
) -> Iterator[None]:
    """Recheck a saved SQL Server extraction after reads, before publishing."""
    if not isinstance(connector, MSSQLDatabase) or connector.saved_database is None:
        yield
        return

    from auto_ontology.dal.connections import list_connections

    name = connector.saved_database
    # Take the exclusive lock up front for a confirmed empty write. The
    # writer must never try to upgrade a shared lock on a different session.
    lock = hold_scope if replace_empty else share_scope
    with lock(name):
        current = list_connections(database_name=name)
        if len(current) != 1 or not connector.matches_settings(
            build_connection_string(current[0]),
            schema_filter(current[0]),
            from_connection(current[0]),
        ):
            raise StaleScopeError(f"Skipped stale SQL Server catalog write for {name}")
        yield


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
            current = {
                str(c.get("database") or "").strip(): c for c in list_connections()
            }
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
        # Env-only URLs have no authoritative database name until connected.
        return bool(key) and any(name.casefold() == key for name in self.pending)

    def resolve(self, database: str) -> SQLDatabase | None:
        """Never substitute a folded match for an unavailable saved source."""
        exact = database.strip()
        for connector in self.loaded:
            if connector.database_name.strip() == exact:
                return connector
        if self.unavailable(exact):
            return None
        key = exact.casefold()
        matches = [c for c in self.loaded if c.database_name.strip().casefold() == key]
        return matches[0] if len(matches) == 1 else None


def _snapshot_locked() -> ConnectorSnapshot:
    return ConnectorSnapshot(
        tuple(_connectors or ()), tuple(source.database for source in _pending)
    )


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
                    (_Source(str(conn.get("database") or "").strip()), conn)
                    for conn in list_connections()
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
                    (_Source("", cs), None) for cs in configured_connection_strings()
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
