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
import traceback
from collections.abc import Callable
from typing import Any, Mapping
from urllib.parse import unquote, unquote_plus, urlparse

from auto_ontology.catalog.table_filter import TableFilter, from_connection
from auto_ontology.connectors.base import SQLDatabase

from auto_ontology.connectors.connection_string_factory import build_connection_string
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

_connectors: list[SQLDatabase] | None = None

# One configured connection, ready to build: (connection_string,
# schema_allowlist, table_filter, stored_connection,
# requires_sso_federation). The string is None only for a stored
# connection whose string could not be built. Building is deterministic
# on the stored dict, so those are not retried; they heal when the
# connection is edited, which invalidates this cache. The federation
# flag travels with the spec so a connector healed or swapped in later
# still carries the requirement of the connection that built it, instead
# of the chat path re-deriving it from a separate catalog read that can
# disagree with the snapshot that executes.
_Spec = tuple[str | None, list[str] | None, TableFilter, Mapping[str, Any] | None, bool]

# Connections rejected with ValueError at load time. They are remembered,
# not forgotten: a rejection can be recoverable (an Oracle ssl_ca file
# temporarily unreadable raises ValueError, then the file comes back), so
# get_connectors retries just these, at most once per interval, instead
# of caching a partial list as if it were complete. The interval bounds
# the cost and the log noise of a permanently misconfigured connection,
# which would otherwise be rebuilt on every call.
_rejected_specs: list[_Spec] = []
# The cache was built from CONNECTION_STRINGS because the catalog read
# failed, so it is provisional: the env entries serve during the outage,
# but the background retry also probes the catalog, and once it reads
# again the replacement is built first and swapped in only on success.
# Without this, a partial env fallback (or an all-rejected one) would
# pin the process to the env set until an invalidation or restart,
# where the old raising load re-read the catalog on the next call.
_catalog_unread = False
# Catalog connections known to be rejected while a provisional env
# fallback is retained because no catalog connection loaded. These
# are accounting only, not retry specs: the catalog is rebuilt from
# a fresh read on every probe, while _rejected_specs holds the env
# entries the retry rebuilds. Keeping the count separate stops
# list-only consumers treating the fallback as the only configured
# database, without double-counting either source.
_catalog_rejected_count = 0
# Superseded fallback connectors. Callers may still hold them, so a
# recovery swap retires rather than closes them; they close on the
# next invalidation, like the current cache. Recovery does not revoke
# credentials, so keeping a retired pool open until then is safe, and
# recoveries are rare enough that one retired set per recovery is
# bounded in practice.
_retired_connectors: list[SQLDatabase] = []
_rejected_retry_after: float = 0.0
_REJECTED_RETRY_INTERVAL_S = 60.0
_connectors_lock = threading.RLock()
# Bumped whenever the cache is replaced or invalidated, so a rejected
# retry that built connectors outside the lock can tell whether its
# results still belong to the current cache before merging them.
_cache_generation = 0
_retry_in_progress = False
_retry_token = 0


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
    # Total by invariant: this runs inside except blocks, so it must
    # never raise. A string the URL parser rejects (an unclosed IPv6
    # bracket, say) cannot be split into secret and non-secret parts,
    # so only its scheme is shown.
    try:
        base, question, query = connection_string.partition("?")
        redacted = base + question + _redact_query(query)
        parsed = urlparse(redacted)
        if not parsed.password:
            return redacted
        userinfo, hostinfo = parsed.netloc.rsplit("@", 1)
        username = userinfo.split(":", 1)[0]
        return parsed._replace(netloc=f"{username}:***@{hostinfo}").geturl()
    except Exception:
        scheme = connection_string.partition("://")[0]
        if scheme and all(c.isalnum() or c in "+-." for c in scheme):
            return f"{scheme}://<unparseable>"
        return "<unparseable connection string>"


def _scrub(text: str, connection_string: str) -> str:
    """Remove a connection string's secrets from *text* before logging.

    Connector and driver errors can echo the raw string, password and
    private key included, so a traceback is not safe to log as-is.
    The whole string and each secret value in it, raw and decoded,
    are masked. Total like redaction: it runs in except blocks.
    """
    try:
        secrets = {connection_string}
        parsed = urlparse(connection_string)
        if parsed.password:
            secrets.add(parsed.password)
        for pair in parsed.query.split("&"):
            name, separator, value = pair.partition("=")
            if (
                separator
                and value
                and (
                    unquote_plus(name) == "truststore_data"
                    or _SECRET_QUERY_NAME.search(unquote_plus(name))
                )
            ):
                secrets.add(value)
        text = text.replace(connection_string, "***")
        for secret in sorted(secrets, key=len, reverse=True):
            # A very short secret would mask half the traceback by
            # substring; the whole-string mask above still covers an
            # echoed connection string, which is the leak that matters.
            if len(secret) >= 4:
                text = (
                    text.replace(secret, "***")
                    .replace(unquote(secret), "***")
                    .replace(unquote_plus(secret), "***")
                )
        return text
    except Exception:
        return "<error details withheld: could not scrub credentials>"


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
    global _connectors, _rejected_specs, _rejected_retry_after, _cache_generation
    global _retry_in_progress, _retry_token, _catalog_unread, _retired_connectors
    global _catalog_rejected_count
    with _connectors_lock:
        _cache_generation += 1
        # A retry still building for the old cache must not block
        # retries for the new one; the generation check drops its
        # results when it finishes, and the token stops it clearing a
        # newer retry's in-progress flag.
        _retry_in_progress = False
        _retry_token += 1
        for connector in (_connectors or []) + _retired_connectors:
            try:
                connector.close()
            except Exception:
                logger.exception("Failed to close connector during cache invalidation")
        _connectors = None
        _retired_connectors = []
        _rejected_specs = []
        _catalog_unread = False
        _catalog_rejected_count = 0
        _rejected_retry_after = 0.0


def create_connector(
    connection_string: str,
    schemas: list[str] | None = None,
    table_filter: "TableFilter | None" = None,
) -> SQLDatabase:
    """Parse *connection_string*, select a connector class, and return an instance.

    *schemas* is an optional ingestion allowlist. It is only honoured by
    connectors that support schema filtering (currently Databricks, Snowflake,
    Kyuubi, Trino, BigQuery, PostgreSQL, Fabric, Oracle, and ODBC); for others it is ignored so
    their behaviour is unchanged.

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

    except Exception as exc:
        # Not logger.exception: the traceback carries str(exc), and a
        # connector or driver error can echo the raw connection
        # string, credentials included. Scrub it first; the frames
        # and the scrubbed message keep the failure diagnosable.
        logger.error(
            "Failed to initialize connector for connection string: %s\n%s",
            redact_connection_string(connection_string),
            _scrub("".join(traceback.format_exception(exc)), connection_string),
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


def _load_spec(spec: _Spec) -> SQLDatabase:
    """Build one connector from *spec*.

    Only called for specs with a connection string: a stored
    connection whose string could not be built is rejected without a
    construction attempt and is not retried.
    """
    connection_string, schemas, table_filter, _, requires_sso_federation = spec
    if connection_string is None:
        raise ValueError("Connection spec has no connection string")
    connector = create_connector(
        connection_string, schemas=schemas, table_filter=table_filter
    )
    connector.requires_sso_federation = requires_sso_federation
    return connector


def _describe_spec(spec: _Spec) -> str:
    """Name a spec for a log line without leaking its credentials."""
    connection_string, _, _, connection, _ = spec
    if connection_string is not None:
        return redact_connection_string(connection_string)
    return f"database {(connection or {}).get('database')!r}"


def _describe_error(spec: _Spec, exc: Exception) -> str:
    """Type plus scrubbed message: the reason, without credentials."""
    connection_string = spec[0]
    if connection_string is None:
        return type(exc).__name__
    return f"{type(exc).__name__}: {_scrub(str(exc), connection_string)}"


def _append_loaded(
    loaded: list[SQLDatabase],
    seen_database_names: set[str],
    connector: SQLDatabase,
    database_name: str,
) -> None:
    if database_name in seen_database_names:
        logger.warning(
            "Duplicate connector database_name %r — NeMo routes SQL by "
            "database_name, so only one connector per name can be used. "
            "Set metadata_database on the connection string to disambiguate.",
            database_name,
        )
    seen_database_names.add(database_name)
    loaded.append(connector)


def _close_quietly(connector: SQLDatabase) -> None:
    try:
        connector.close()
    except Exception:
        logger.exception("Failed to close connector after a load failure")


def _start_retry(job: Any) -> None:
    """Run a rejected-connection retry off the caller's path.

    The first caller after the retry interval used to build the retry
    itself, so a chat request naming a healthy database waited on a
    healed-but-slow connection's pool creation and ping. The caller is
    served from cache instead and the heal is visible to the next
    call. A module-level seam so tests can capture the job.
    """
    threading.Thread(target=job, daemon=True, name="connector-rejected-retry").start()


class _StaleBuild(Exception):
    """The cache moved on while a replacement was building.

    Raised inside the builder so entries not yet started are never
    built from captured settings after an invalidation; whatever the
    attempt already built is closed by the builder, unpublished.
    """


def _retry_rejected(
    snapshot: list[_Spec], generation: int, token: int, catalog_unread: bool = False
) -> None:
    """Retry rejected connections in the background, building outside the lock.

    When the cache is a provisional env fallback (*catalog_unread*), the
    catalog is probed first. If it reads again, the catalog-first
    replacement is built here, outside the lock, while the fallback
    keeps serving; it is swapped in only if the build succeeds and
    the fallback is still the current cache. A transient build
    failure keeps the fallback and probes again next interval, so a
    readable catalog with one unreachable connector cannot take down
    the healthy env set. The superseded fallback is retired, not
    closed, because callers may still hold it. If the catalog is
    still unreadable, the rejected env entries are retried as usual
    and the cache stays provisional, so healing every env entry does
    not end catalog recovery. The same env retry runs when the
    catalog reads but its replacement cannot be used yet and the
    fallback is retained, and the catalog rejections from that
    attempt keep counting as unloaded until a swap succeeds.

    The scheduling caller has marked the retry in progress, set the
    next retry time, and already been served from cache. Successes
    join the cache, so the good connectors are not rebuilt; a healed
    connector is appended after the ones that loaded first, not in
    configuration order, and is visible to the next caller.

    This is best-effort: a failure here (still misconfigured, or a
    transient error such as an unreachable host once the CA file is
    back) is logged and the connection stays rejected for the next
    interval. Only the first, uncached load propagates transient
    errors, and it stays on its caller's path.
    """
    global _connectors, _rejected_specs, _rejected_retry_after, _retry_in_progress
    global _cache_generation, _retry_token, _catalog_unread, _retired_connectors
    global _catalog_rejected_count
    if catalog_unread:
        from auto_ontology.dal.connections import list_connections

        if generation != _cache_generation or token != _retry_token:
            # Invalidated before the probe even started; the next
            # caller does the fresh load.
            with _connectors_lock:
                if token == _retry_token:
                    _retry_in_progress = False
            return
        try:
            connections = list_connections()
        except Exception:
            # No exception text: this runs every interval during an
            # outage, and the first load already logged the failure.
            logger.warning(
                "Catalog still unreadable; serving the CONNECTION_STRINGS "
                "fallback until the next probe"
            )
        else:
            if not connections:
                # Readable and empty: the env fallback already is the
                # load an empty catalog selects, so there is no
                # replacement to build. Rebuilding it here attempted
                # each rejected env entry a second time in this probe
                # (once as the "replacement", once in the retry below)
                # and counted those env rejections again as catalog
                # rejections. End the provisional state and fall
                # through to the single env retry.
                with _connectors_lock:
                    if (
                        generation == _cache_generation
                        and _catalog_unread
                        and _connectors is not None
                    ):
                        _catalog_unread = False
                        _catalog_rejected_count = 0
                        logger.info(
                            "Catalog readable and empty; keeping the "
                            "CONNECTION_STRINGS fallback as the load"
                        )
            else:
                # Build the replacement before touching the fallback. A
                # transient failure here (one catalog connector raising
                # OSError) must not discard the healthy env set and leave
                # the next caller facing a raising empty cache.
                try:
                    replacement = _build_load(
                        connections,
                        should_continue=lambda: (
                            generation == _cache_generation and token == _retry_token
                        ),
                    )
                except _StaleBuild:
                    # Settings changed mid-build; entries not yet started
                    # were never built from the captured settings, and
                    # the builder closed the unpublished attempt. The
                    # invalidation already reset the retry state.
                    with _connectors_lock:
                        if token == _retry_token:
                            _retry_in_progress = False
                    return
                except Exception as exc:
                    # Type only: the construction failure was already
                    # logged scrubbed by create_connector.
                    logger.warning(
                        "Catalog readable but its connectors failed to load "
                        "(%s); keeping the CONNECTION_STRINGS fallback "
                        "until the next probe",
                        type(exc).__name__,
                    )
                    # Fall through to the env retry below: retaining the
                    # fallback must not starve its rejected env entries
                    # while the catalog stays unusable. The merge there
                    # clears the in-progress flag and sets the next
                    # probe time. The failed build published nothing,
                    # so every catalog connection it read is unloaded
                    # and counts as rejected until a swap succeeds.
                    with _connectors_lock:
                        if generation == _cache_generation and _catalog_unread:
                            _catalog_rejected_count = len(connections)
                else:
                    retained = False
                    to_close: list[SQLDatabase] = []
                    with _connectors_lock:
                        if (
                            generation == _cache_generation
                            and _connectors
                            and _catalog_unread
                            and replacement is not None
                            and not replacement[0]
                            and replacement[1]
                        ):
                            # Readable but unusable: every stored connection
                            # was rejected, so the replacement would withdraw
                            # a serving fallback for an empty set. Keep the
                            # fallback provisional and probe again next
                            # interval; a Settings edit invalidates anyway,
                            # and a recoverable rejection heals into a swap.
                            # An empty fallback has nothing to protect, so it
                            # still swaps and retries the catalog specs.
                            retained = True
                            _catalog_rejected_count = len(replacement[1])
                            logger.info(
                                "Catalog readable but no stored connection "
                                "loaded; keeping the CONNECTION_STRINGS "
                                "fallback until the next probe"
                            )
                        elif (
                            generation == _cache_generation
                            and _connectors is not None
                            and _catalog_unread
                        ):
                            # Swap, do not merge: which source wins is the
                            # normal load's existing catalog-first rule, not a
                            # merge invented here. The fallback is retired
                            # rather than closed, because callers may still
                            # hold it; it closes on the next invalidation.
                            _retired_connectors.extend(_connectors)
                            if replacement is None:
                                _connectors = None
                                _rejected_specs = []
                                _rejected_retry_after = 0.0
                            else:
                                _connectors, _rejected_specs = replacement
                                _rejected_retry_after = (
                                    time.monotonic() + _REJECTED_RETRY_INTERVAL_S
                                    if _rejected_specs
                                    else 0.0
                                )
                            _catalog_unread = False
                            _catalog_rejected_count = 0
                            if token == _retry_token:
                                _retry_in_progress = False
                            _cache_generation += 1
                            _retry_token += 1
                            logger.info(
                                "Catalog readable again; replaced the "
                                "CONNECTION_STRINGS fallback cache"
                            )
                        elif replacement is not None:
                            # Invalidated or reloaded while building: this
                            # replacement was never published, so nobody
                            # holds it and it can close now.
                            if token == _retry_token:
                                _retry_in_progress = False
                            to_close = replacement[0]
                        elif token == _retry_token:
                            _retry_in_progress = False
                    for connector in to_close:
                        _close_quietly(connector)
                    if not retained:
                        return
                    # Retained: fall through to the env retry below,
                    # which clears the in-progress flag at its merge.
    healed: list[tuple[SQLDatabase, str]] = []
    still_rejected: list[_Spec] = []
    try:
        for position, spec in enumerate(snapshot):
            if generation != _cache_generation or token != _retry_token:
                # Settings changed while this retry was building: the
                # specs still queued carry the former endpoint and
                # credential, so do not connect with them at all. The
                # merge below drops whatever already healed. A spec
                # already building when the edit lands still finishes
                # that one attempt; connectors offer no cancellation.
                still_rejected.extend(snapshot[position:])
                break
            if spec[0] is None:
                # A stored connection whose string could not be built.
                # Rebuilding from the same dict cannot heal it; editing
                # the connection invalidates the cache instead.
                still_rejected.append(spec)
                continue
            connector: SQLDatabase | None = None
            try:
                connector = _load_spec(spec)
                database_name = connector.database_name
            except Exception as exc:
                if connector is not None:
                    _close_quietly(connector)
                # The scrubbed reason, not the raw message: messages
                # can echo the connection string, credentials included.
                logger.warning(
                    "Skipping connection that failed to load: %s (%s)",
                    _describe_spec(spec),
                    _describe_error(spec, exc),
                )
                still_rejected.append(spec)
            else:
                healed.append((connector, database_name))
    except Exception:
        # A background job has no caller to raise to; log it here or
        # it surfaces only through threading.excepthook.
        logger.exception("Rejected-connection retry failed")
        for connector, _ in healed:
            _close_quietly(connector)
        with _connectors_lock:
            if token == _retry_token:
                _retry_in_progress = False
                if generation == _cache_generation and (
                    _rejected_specs or _catalog_unread
                ):
                    _rejected_retry_after = (
                        time.monotonic() + _REJECTED_RETRY_INTERVAL_S
                    )
        return

    to_close: list[SQLDatabase] = []
    with _connectors_lock:
        if token == _retry_token:
            _retry_in_progress = False
        if generation != _cache_generation or _connectors is None:
            # Invalidated or reloaded while building: these results
            # belong to the old cache, so drop them rather than merge
            # connectors for connections that may no longer exist. The
            # next caller does the fresh load; a background job must
            # not do a first load for nobody.
            to_close = [connector for connector, _ in healed]
        else:
            seen_database_names = {connector.database_name for connector in _connectors}
            for connector, database_name in healed:
                _append_loaded(
                    _connectors, seen_database_names, connector, database_name
                )
            snapshot_ids = {id(spec) for spec in snapshot}
            _rejected_specs = still_rejected + [
                spec for spec in _rejected_specs if id(spec) not in snapshot_ids
            ]
            # The interval runs from batch completion, not from when
            # the batch was scheduled: a spec attempted late in a
            # slow batch must still wait a full interval before its
            # next attempt. Scheduling also sets a deadline, which is
            # what keeps the throttle if the thread fails to start.
            _rejected_retry_after = (
                time.monotonic() + _REJECTED_RETRY_INTERVAL_S
                if _rejected_specs or _catalog_unread
                else 0.0
            )
    # Closing can tear down a pool and its sessions; do it after
    # releasing the lock so readers of the replacement cache do not
    # wait on an obsolete retry's cleanup.
    for connector in to_close:
        _close_quietly(connector)


def _build_load(
    connections: list[dict[str, Any]],
    should_continue: Callable[[], bool] | None = None,
) -> tuple[list[SQLDatabase], list[_Spec]] | None:
    """Build connectors for *connections* without publishing them.

    Catalog-first, env fallback when the catalog holds nothing, the
    same selection the first load makes. Returns ``None`` when
    nothing is configured at all. Misconfigured connections are
    rejected and returned for retry; a transient construction error
    closes whatever this attempt built and raises, so a caller
    holding a healthy cache can keep serving it. *should_continue*,
    when given, is checked before each entry is built: a background
    replacement must not start new entries from captured settings
    after an invalidation, so a false answer closes the attempt and
    raises :class:`_StaleBuild`. The entry already building when the
    edit lands still finishes that one attempt; connectors offer no
    cancellation.
    """
    # Each spec is (connection_string, schema_allowlist, table_filter,
    # stored_connection, requires_sso_federation). The schema filter is
    # honoured only during ingestion introspection (Databricks, Snowflake, Kyuubi, Trino,
    # BigQuery, Fabric, and Oracle); it is inert for retrieval, which
    # executes SQL rather than introspecting. The table filter is
    # likewise ingestion-only, but applies to every connector.
    from auto_ontology.connectors.databricks_oauth import uses_sso_federation

    specs: list[_Spec] = []
    rejected: list[_Spec] = []
    for conn in connections:
        try:
            # Building a spec is pure and local, so any failure here is
            # this connection's configuration, not a transient error.
            spec: _Spec = (
                build_connection_string(conn),
                schema_filter(conn),
                _table_filter(conn),
                None,
                uses_sso_federation(conn),
            )
        except Exception as exc:
            # Isolate this stored connection like a construction
            # failure below. Falling through to CONNECTION_STRINGS
            # here would silently swap the configured catalog for
            # whatever the environment holds.
            # No string, so this spec is never built or tagged; the
            # flag is irrelevant here.
            spec = (None, None, TableFilter(), conn, False)
            logger.warning(
                "Skipping misconfigured connection: %s (%s)",
                _describe_spec(spec),
                _describe_error(spec, exc),
            )
            rejected.append(spec)
            continue
        specs.append(spec)
    if not specs and not rejected:
        # CONNECTION_STRINGS carries no connection dict, so an env-configured
        # connection cannot express a table filter.
        specs = [
            (connection_string, None, TableFilter(), None, False)
            for connection_string in configured_connection_strings()
        ]
    if not specs and not rejected:
        logger.warning(
            "No connections configured. Add CONNECTION_STRINGS to your .env "
            "or create a connection in Settings → Connections."
        )
        return None

    loaded: list[SQLDatabase] = []
    seen_database_names: set[str] = set()
    try:
        for spec in specs:
            if should_continue is not None and not should_continue():
                raise _StaleBuild
            connector = None
            try:
                connector = _load_spec(spec)
                database_name = connector.database_name
            except ValueError as exc:
                if connector is not None:
                    _close_quietly(connector)
                logger.warning(
                    "Skipping misconfigured connection: %s (%s)",
                    _describe_spec(spec),
                    _describe_error(spec, exc),
                )
                rejected.append(spec)
                continue
            except BaseException:
                if connector is not None:
                    _close_quietly(connector)
                raise
            _append_loaded(loaded, seen_database_names, connector, database_name)
    except BaseException:
        # Transient failure: publish nothing, and do not leak the
        # connectors this attempt already built.
        for connector in loaded:
            _close_quietly(connector)
        raise
    return loaded, rejected


def _initial_load() -> tuple[list[SQLDatabase], int]:
    """Load every configured connection; the caller holds the lock."""
    global _connectors, _rejected_specs, _rejected_retry_after, _cache_generation
    global _catalog_unread, _catalog_rejected_count
    from auto_ontology.dal.connections import list_connections

    catalog_unread = False
    try:
        connections = list_connections()
    except Exception:
        # A catalog read failure falls back to CONNECTION_STRINGS, but
        # the result is provisional, not a normal cache: healthy env
        # entries serve during the outage, and the background retry
        # probes the catalog until it reads again, then builds the
        # replacement and swaps it in. Caching it as final would pin
        # the process to the env set, where the old raising load
        # re-read the catalog on the next call. A catalog that reads
        # empty because Vault swallowed its error still looks like an
        # empty catalog here; telling unreadable from empty is #1210.
        logger.exception("Failed to load connection strings from the catalog")
        connections = []
        catalog_unread = True
    built = _build_load(connections)
    if built is None:
        # Nothing is cached, provisional or otherwise, so the next
        # call re-reads the catalog either way.
        _catalog_unread = False
        _catalog_rejected_count = 0
        return [], 0
    _connectors, _rejected_specs = built
    _catalog_unread = catalog_unread
    _catalog_rejected_count = 0
    _rejected_retry_after = (
        time.monotonic() + _REJECTED_RETRY_INTERVAL_S
        if _rejected_specs or catalog_unread
        else 0.0
    )
    _cache_generation += 1
    return list(_connectors), len(_rejected_specs) + _catalog_rejected_count


def get_connectors_and_rejected_count() -> tuple[list[SQLDatabase], int]:
    """Cached connectors plus how many configured connections were rejected.

    The pair is read together, for callers that report on a pass over
    the loaded connectors and must count the rejected ones as failed
    rather than report success over a partial set.
    """
    global _rejected_retry_after, _retry_in_progress, _retry_token
    with _connectors_lock:
        if _connectors is None:
            # The first load builds under the lock, so concurrent
            # callers wait for one load instead of each building every
            # connector. Construction is parsing plus, for some
            # connectors, pool or file setup; the rejected retry below
            # is the recurring path and builds outside the lock.
            return _initial_load()
        if (
            (not _rejected_specs and not _catalog_unread)
            or _retry_in_progress
            or time.monotonic() < _rejected_retry_after
        ):
            return list(_connectors), len(_rejected_specs) + _catalog_rejected_count
        _retry_in_progress = True
        _retry_token += 1
        token = _retry_token
        _rejected_retry_after = time.monotonic() + _REJECTED_RETRY_INTERVAL_S
        snapshot = list(_rejected_specs)
        catalog_unread = _catalog_unread
        generation = _cache_generation
        pair = (list(_connectors), len(_rejected_specs) + _catalog_rejected_count)
    try:
        _start_retry(
            lambda: _retry_rejected(snapshot, generation, token, catalog_unread)
        )
    except Exception:
        # The cache can serve this caller either way; clear the flag
        # so a later call can schedule the retry again instead of it
        # being wedged in progress for the life of the process.
        logger.exception("Could not start the rejected-connection retry")
        with _connectors_lock:
            if token == _retry_token:
                _retry_in_progress = False
    return pair


def get_connectors() -> list[SQLDatabase]:
    """Return cached connectors for all configured connections.

    Text-to-SQL resolves the execution connector from
    ``relevant_tables[*].database_name`` (see
    ``auto_ontology.retrieval.text_to_sql.connector_routing``).
    Each connector's ``database_name`` must therefore be unique across the
    returned list — use ``metadata_database`` on Snowflake URLs (or distinct
    physical databases) when wiring multiple connections.

    A connection that is misconfigured (construction raises
    ``ValueError``: an unrecognised option, an unsupported scheme, a CA
    file that cannot be loaded) is skipped with a warning instead of
    blocking every other connection, as ``resolve_database_names``
    already does for the semantic scheduler. It is not silently
    accepted either: the bad value still fails, the connection stays
    out, and :func:`get_connectors_and_rejected_count` reports it. A
    rejected construction is retried in the background, at most once
    per ``_REJECTED_RETRY_INTERVAL_S``, because some rejections heal
    on their own (the CA file comes back) and a cached partial list
    must not become a permanent omission; the caller that schedules
    the retry is served from cache and the heal is visible to the
    next call. A stored connection whose string
    cannot be built is not retried: building is deterministic on the
    stored dict, and editing the connection invalidates this cache
    (and respawns the chat workers). On the first load, a construction
    error that is not ``ValueError`` is treated as transient: it
    propagates and nothing is cached, so the next call retries the
    whole load. On a rejected retry, errors are logged in the
    background job, so a call that could already be answered never
    starts failing or waiting on a slow connection. A load that fell
    back to ``CONNECTION_STRINGS`` because the catalog read failed is
    provisional the same way: it serves during the outage, the
    background job probes the catalog each interval, and once the
    catalog reads again the replacement is built and swapped in,
    whether the env entries all loaded, some were rejected, or all
    were. A replacement that fails to build leaves the fallback
    serving until the next probe.
    """
    connectors, _ = get_connectors_and_rejected_count()
    return connectors
