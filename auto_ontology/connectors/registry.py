# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and cache SQLDatabase connectors from CONNECTION_STRINGS."""

from __future__ import annotations

import logging
import os
import re
import threading
from collections.abc import Mapping
from typing import Any
from urllib.parse import unquote_plus, urlparse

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
# Database names whose cached connector is a Databricks connector, built
# with the stored PAT. The per-user path reuses a cached Databricks
# connector only when its own read still shows that connection as
# non-federated: a row the store omitted (or a flag enabled since the
# cache was built) must not let SQL routing pick the PAT connector.
_connectors_databricks_names: set[str] = set()
# (database_name, kind) per cached connector, aligned with _connectors.
# kind is "databricks", "env" (CONNECTION_STRINGS, no stored flag) or "other".
# Consumers fail closed on anything outside this set: unknown provenance
# must never be guessed stored, or an env connector skips revalidation.
CONNECTOR_KINDS = frozenset({"databricks", "env", "other"})


def validated_kind(
    meta: list[tuple[str, str]] | None, index: int, database_name: str
) -> str | None:
    """The kind bound to connector *index*, or ``None`` to fail closed.

    One copy of the provenance check every consumer needs: metadata
    present, index in range, name aligned with the connector it
    describes (trimmed, case-folded), kind recognised. Anything else
    is unknown provenance, and guessing "stored" is how an env
    connector would skip revalidation.
    """
    if not meta or index < 0 or index >= len(meta):
        return None
    try:
        name, kind = meta[index]
    except (TypeError, ValueError):
        return None
    if str(name).strip().casefold() != str(database_name).strip().casefold():
        return None
    if not isinstance(kind, str) or kind not in CONNECTOR_KINDS:
        return None
    return kind


_connectors_meta: list[tuple[str, str]] = []
# Connectors nobody owns through the cache: a partial load (a record
# could not be read, so the list is rebuilt next call rather than
# cached) and per-turn exchanged Databricks connectors. Tracked by id
# so they can be closed exactly once: the previous partial set on
# rebuild or invalidation, exchanged ones by the chat worker after
# the turn. Cached connectors are never in here.
_ephemeral_connectors: dict[int, SQLDatabase] = {}
# Leases on ephemeral connectors, by id. A long holder (ingestion pass,
# one-off ingest, chat turn) leases its set; a rebuild or invalidation
# retires the previous set but closes it only when the last lease is
# released, so a concurrent load cannot close a pooled connector under
# its borrower. Unleased sets keep the old behaviour: retired means
# closed at once, so short callers cannot leak a set per partial load.
_ephemeral_leases: dict[int, int] = {}
_ephemeral_retired: set[int] = set()
# One lock guards every lease/cache mutation above. The ingestion
# process really does call these from multiple threads (scheduler
# pass, trigger threads, chat turns); unsynchronised read-modify-write
# on the counters could lose an increment and close a connector
# another borrower holds. close() calls happen outside the lock.
_lease_lock = threading.RLock()
# Cold loads serialize here: two concurrent loads (chat + scheduler)
# must not publish rival sets, and a partial load finishing after a
# complete one must not overwrite the installed cache's metadata.
_load_lock = threading.RLock()


def _name_key(name: Any) -> str:
    """Canonical comparison key: trimmed and case-folded."""
    return str(name or "").strip().casefold()


def _readable_connections(connections: list[Any]) -> list[Mapping[str, Any]]:
    """Return the connection objects, logging any corrupt stored element.

    ``list_connections`` appends decoded JSON / Vault results unchecked, so
    valid JSON of the wrong shape (``["x"]``, ``"sso"``) arrives as a
    non-mapping element beside readable siblings. Such an element is
    skipped here, with an error log, so it cannot crash the per-user auth
    path or drop every readable connection to the env fallback; readable
    connections still decide the outcome, matching the chat gate in
    ``any_connection_uses_sso_federation``.
    """
    readable = [conn for conn in connections if isinstance(conn, Mapping)]
    if len(readable) != len(connections):
        logger.error(
            "Skipping %d corrupt stored connection(s) that are not JSON "
            "objects; readable connections still decide per-user auth.",
            len(connections) - len(readable),
        )
    return readable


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
    parsed = urlparse(connection_string)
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


def _close_connector(connector: SQLDatabase) -> None:
    try:
        connector.close()
    except Exception:
        logger.exception("Failed to close connector")


def _track_ephemeral(
    connectors: list[SQLDatabase], *, lease: bool = False, retired: bool = False
) -> None:
    with _lease_lock:
        for connector in connectors:
            _ephemeral_connectors[id(connector)] = connector
            if lease:
                _ephemeral_leases[id(connector)] = (
                    _ephemeral_leases.get(id(connector), 0) + 1
                )
            if retired:
                _ephemeral_retired.add(id(connector))


def _cached_ids_locked() -> set[int]:
    return {id(connector) for connector in (_connectors or [])}


def close_ephemeral_connectors(connectors: list[SQLDatabase]) -> None:
    """Release *connectors*, closing retired ones at their last lease.

    Partial-load and exchanged connectors have no cache owner; whoever
    borrowed them for one turn or pass releases them here. A connector
    still current (not retired) stays open for the next borrower; a
    retired one closes exactly once, when its last lease goes. A
    connector still in the cache is never closed by an ephemeral
    release, leased or not: releasing a set you never leased (or
    releasing twice) must not poison the cache for later turns.
    """
    to_close: list[SQLDatabase] = []
    with _lease_lock:
        cached_ids = _cached_ids_locked()
        for connector in connectors:
            connector_id = id(connector)
            if _ephemeral_connectors.get(connector_id) is not connector:
                continue
            leases = _ephemeral_leases.get(connector_id, 0)
            if leases > 0:
                leases -= 1
                if leases:
                    _ephemeral_leases[connector_id] = leases
                else:
                    _ephemeral_leases.pop(connector_id, None)
            elif connector_id not in cached_ids:
                # No lease to release: an explicit close of an
                # unleased ephemeral set.
                _ephemeral_retired.add(connector_id)
            if (
                connector_id in _ephemeral_retired
                and not leases
                and connector_id not in cached_ids
            ):
                _ephemeral_retired.discard(connector_id)
                if _ephemeral_connectors.pop(connector_id, None) is connector:
                    to_close.append(connector)
    for connector in to_close:
        _close_connector(connector)


def _retire_ephemeral_except_locked(keep: list[SQLDatabase]) -> list[SQLDatabase]:
    """Retire tracked ephemeral connectors not in *keep* (lock held).

    Returns the connectors to close, for the caller to close outside
    the lock. A set a borrower still leases closes on release, not
    here, so a concurrent load cannot close a pooled connector
    mid-ingest. Connectors still in the cache are left alone.
    """
    keep_ids = {id(connector) for connector in keep}
    cached_ids = _cached_ids_locked()
    to_close: list[SQLDatabase] = []
    for connector_id, connector in list(_ephemeral_connectors.items()):
        if connector_id in keep_ids or connector_id in cached_ids:
            continue
        _ephemeral_retired.add(connector_id)
        if not _ephemeral_leases.get(connector_id):
            _ephemeral_retired.discard(connector_id)
            if _ephemeral_connectors.pop(connector_id, None) is connector:
                to_close.append(connector)
    return to_close


def _close_ephemeral_except(keep: list[SQLDatabase]) -> None:
    """Retire tracked ephemeral connectors not in *keep*.

    A rebuild replaces the previous partial set; retiring it here is
    what stops a corrupt record leaking a connector set per call.
    """
    with _lease_lock:
        to_close = _retire_ephemeral_except_locked(keep)
    for connector in to_close:
        _close_connector(connector)


def invalidate_connectors_cache() -> None:
    """Drop cached connectors so the next :func:`get_connectors` reloads."""
    global _connectors, _connectors_databricks_names, _connectors_meta
    to_close: list[SQLDatabase] = []
    seen: set[int] = set()
    with _load_lock, _lease_lock:
        cached = list(_connectors or [])
        _connectors = None
        _connectors_databricks_names = set()
        _connectors_meta = []
        for connector in cached:
            connector_id = id(connector)
            if _ephemeral_leases.get(connector_id):
                # A borrower still holds this set; retiring below
                # closes it on release instead of mid-use.
                _ephemeral_connectors[connector_id] = connector
                continue
            _ephemeral_connectors.pop(connector_id, None)
            _ephemeral_retired.discard(connector_id)
            if connector_id not in seen:
                seen.add(connector_id)
                to_close.append(connector)
        for connector in _retire_ephemeral_except_locked([]):
            if id(connector) not in seen:
                seen.add(id(connector))
                to_close.append(connector)
    for connector in to_close:
        _close_connector(connector)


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

    except Exception:
        logger.exception(
            "Failed to initialize connector for connection string: %s",
            redact_connection_string(connection_string),
        )
        raise


def _spec_is_databricks(connection: Mapping[str, Any]) -> bool:
    """Whether *connection* builds a Databricks connector for the cache."""
    from auto_ontology.connectors.databricks_oauth import is_databricks_connection

    return is_databricks_connection(connection)


def get_chat_connectors(
    subject_token: str | None, target_db: str | None = None
) -> list[SQLDatabase]:
    """Connectors for one chat turn, revalidated against a fresh read.

    The router admission decision is not trusted at execution: a cached
    Databricks connector carries the stored PAT, so it is included only
    when this read still shows that name as a non-federated Databricks
    connection. A federated, flagged, or missing name drops that connector
    (never the whole turn, unless it is the target or dropping would leave
    at most one connector with no target, which could silently reroute).
    A true flag on a non-Databricks connection likewise drops its stored
    credentials; it never receives the caller's token. Env connectors have
    no stored flag and are kept only when env fallback is admissible
    (no UI/unreadable/corrupt/unbuildable record; empty catalog rows
    do not block), the same shared predicate ingestion uses.
    With a target, the token is exchanged only with that workspace.

    Records are decided per name: a connector runs only when its own
    same-name record was read this turn and confirmed non-federated (or it
    is an env connector and no same-name row exists). One record's failed
    Vault lookup drops exactly that connector, so a turn aimed at a
    healthy target still runs; an untargeted turn, or one aimed at the
    unreadable record, fails rather than rerouting. If the store cannot
    be read at all, the turn fails unless every cached connector is a
    non-Databricks UI connector, which can never hold a federated
    identity (a legacy flag on such a connector is refused on the
    normal path; the outage return never sends it a token). A bad flag
    anywhere still blocks chat, as Settings tells the administrator.
    """
    from auto_ontology.connectors.databricks_oauth import (
        DatabricksOAuthError,
        exchange_subject_token,
        is_databricks_connection,
        uses_sso_federation,
    )
    from auto_ontology.dal.connections import (
        ConnectionRecordState,
        env_fallback_admissible,
        read_connection_records,
    )

    try:
        connection_records = read_connection_records()
    except Exception:
        logger.exception("Failed to load connections for per-user Databricks auth")
        with _lease_lock:
            cached_snapshot = list(_connectors or [])
            meta_snapshot = list(_connectors_meta)
            if (
                subject_token
                or _connectors is None
                or len(meta_snapshot) != len(cached_snapshot)
                or any(
                    kind != "other"
                    or _name_key(name) != _name_key(connector.database_name)
                    for (name, kind), connector in zip(
                        meta_snapshot, cached_snapshot, strict=True
                    )
                )
            ):
                raise
            # Lease the set being handed out, like every other
            # borrower path: the worker releases unconditionally,
            # and an unleased return let that release close
            # connectors the cache still held.
            _track_ephemeral(cached_snapshot, lease=True)
            return cached_snapshot

    target = _name_key(target_db) if target_db else None
    undecidable = {
        _name_key(record.name)
        for record in connection_records
        if record.state
        in (ConnectionRecordState.UNREADABLE, ConnectionRecordState.CORRUPT)
    }
    lookup_failed = {
        _name_key(record.name)
        for record in connection_records
        if record.state is ConnectionRecordState.UNREADABLE
    }
    if lookup_failed and (not target or target in lookup_failed):
        raise ConnectionError(
            "A connection record could not be read from Vault; "
            "refusing to guess which credentials may run"
        )
    if target and target in undecidable:
        raise ConnectionError(
            "The target connection record could not be read; "
            "refusing to fall back to its stored access token"
        )
    readable = _readable_connections(
        [
            record.connection
            for record in connection_records
            if record.connection is not None
        ]
    )
    flags = []
    for conn in readable:
        try:
            flags.append(uses_sso_federation(conn))
        except ValueError as exc:
            raise ValueError(
                f"Connection {_name_key(conn.get('database'))!r}: {exc}"
            ) from exc
    # A readable record that cannot build a connection string never
    # enters the connector list, so it cannot be "dropped" below;
    # count it as excluded here, from this same read, exactly like a
    # corrupt record. Otherwise one healthy sibling looks unambiguous
    # and legacy SQL routes to it, and a turn targeted at the broken
    # record runs on the sibling.
    unbuildable: set[str] = set()
    for conn in readable:
        try:
            build_connection_string(conn)
        except Exception as exc:
            # Type and name only: connection-string builders can echo
            # host/credential fragments in the raw message.
            logger.warning(
                "Connection %r cannot build a connection string (%s)",
                _name_key(conn.get("database")),
                type(exc).__name__,
            )
            unbuildable.add(_name_key(conn.get("database")))
    if target and target in unbuildable:
        raise DatabricksOAuthError(
            "The target connection record cannot build a connector; "
            "refusing to run this request on another connection"
        )
    records: dict[str, list[tuple[Mapping[str, Any], bool, bool]]] = {}
    for conn, flag in zip(readable, flags, strict=True):
        records.setdefault(_name_key(conn.get("database")), []).append(
            (conn, flag, is_databricks_connection(conn))
        )
    federated = [
        conn
        for conn, flag in zip(readable, flags, strict=True)
        if flag and is_databricks_connection(conn)
    ]
    if subject_token and not federated and not target:
        # With a target, a non-federated target runs on its own stored
        # credentials and the token is simply never sent anywhere, which
        # is what already happens when another record is federated.
        raise DatabricksOAuthError(
            "This request was admitted as requiring per-user auth, but "
            "no federated Databricks connection was found when it ran; "
            "refusing to fall back to the stored access token"
        )

    if federated and not subject_token and not target:
        raise DatabricksOAuthError(
            "A connection authenticates as the signed-in user, but the "
            "request carried no SSO token; refusing to fall back to "
            "the stored access token"
        )
    if target:
        target_records = records.get(target, [])
        if any(flag and not is_db for _, flag, is_db in target_records):
            raise DatabricksOAuthError(
                "sso_federation is only supported for Databricks; "
                "refusing to run this connection on its stored credentials"
            )
        if (
            any(flag and is_db for _, flag, is_db in target_records)
            and not subject_token
        ):
            raise DatabricksOAuthError(
                "This connection authenticates as the signed-in user, but the "
                "request carried no SSO token; refusing to fall back to "
                "the stored access token"
            )

    selected = (
        [c for c in federated if _name_key(c.get("database")) == target]
        if target
        else federated
    )
    loaded: list[SQLDatabase] = []
    exchanged_names = (
        {_name_key(c.get("database")) for c in selected} if subject_token else set()
    )
    # Meta bound to this exact set, captured with it: reading the
    # global afterwards could pair these connectors with a rival
    # load's metadata and misclassify their credential kind.
    cached, meta = _get_connectors_with_meta(lease=True)
    dropped: set[str] = set()
    for index, connector in enumerate(cached):
        name = _name_key(connector.database_name)
        if name in exchanged_names:
            continue
        kind = validated_kind(meta, index, connector.database_name)
        if kind is None:
            # Unknown provenance: never guess that stored credentials are
            # safe to run.
            dropped.add(name)
            logger.error("Excluding connector %r: cache metadata mismatch.", name)
            continue
        same_name = records.get(name, [])
        if name in undecidable:
            keep = False
        elif kind == "databricks":
            keep = bool(same_name) and all(
                is_db and not flag for _, flag, is_db in same_name
            )
        elif kind == "env":
            # Shared env-admissibility predicate with ingestion:
            # empty successfully-read rows (an ingested env database)
            # do not block, but any UI/unreadable/corrupt/unbuildable
            # record does -- beside one, an env connector can only be
            # a store-failure fallback, and running env credentials
            # in place of a connection's own is exactly the identity
            # switch that must not happen.
            keep = env_fallback_admissible(connection_records) and not unbuildable
        else:
            # Other connectors keep stored credentials unless a
            # same-name record demands per-user auth they cannot provide.
            keep = not any(flag for _, flag, _ in same_name)
        if keep:
            loaded.append(connector)
        else:
            dropped.add(name)
            log = logger.info if any(flag for _, flag, _ in same_name) else logger.error
            log(
                "Excluding connector %r from this chat turn: its current "
                "connection record does not confirm non-federated use.",
                name,
            )

    if target and target in dropped:
        close_ephemeral_connectors(cached)
        raise DatabricksOAuthError(
            "The target connection could not be confirmed for this "
            "request; refusing to fall back to its stored access token"
        )
    # Count the final set, including federated replacements not yet
    # exchanged, so dropping one connector beside a replacement is not
    # mistaken for a reroute to a sole remaining connector. Corrupt
    # records count as excluded even when a cold-cache rebuild kept
    # them out of the cached list before this loop could drop them:
    # one healthy survivor must not look unambiguous either way.
    corrupt_names = {
        _name_key(record.name)
        for record in connection_records
        if record.state is ConnectionRecordState.CORRUPT
    }
    final_count = len(loaded) + (len(selected) if subject_token else 0)
    if (dropped or corrupt_names or unbuildable) and not target and final_count <= 1:
        close_ephemeral_connectors(cached)
        raise DatabricksOAuthError(
            "A connection was excluded from this request and too few "
            "connectors remain to route safely; refusing to fall back "
            "to a stored access token"
        )
    if selected and subject_token:
        exchanged: list[SQLDatabase] = []
        try:
            for conn in selected:
                access_token = exchange_subject_token(
                    str(conn.get("host") or ""), subject_token
                )
                exchanged.append(
                    create_connector(
                        build_connection_string(
                            {**conn, "access_token_override": access_token}
                        ),
                        schemas=schema_filter(conn),
                        table_filter=_table_filter(conn),
                    )
                )
        except Exception:
            # A failed exchange must not leak the connectors already
            # built for this turn; nobody else owns them.
            for connector in exchanged:
                _close_connector(connector)
            close_ephemeral_connectors(cached)
            raise
        _track_ephemeral(exchanged, lease=True, retired=True)
        loaded.extend(exchanged)
    # Release the lease on cached connectors this turn dropped; the
    # ones it runs stay leased until the worker releases them.
    loaded_ids = {id(connector) for connector in loaded}
    close_ephemeral_connectors(
        [connector for connector in cached if id(connector) not in loaded_ids]
    )
    return loaded


def get_connectors_for_subject_token(
    subject_token: str | None,
) -> list[SQLDatabase]:
    """Backward-compatible wrapper around :func:`get_chat_connectors`."""
    return get_chat_connectors(subject_token, None)


def get_connectors(*, lease: bool = False) -> list[SQLDatabase]:
    connectors, _meta = _get_connectors_with_meta(lease=lease)
    return connectors


def get_connectors_with_meta(
    *, lease: bool = False
) -> tuple[list[SQLDatabase], list[tuple[str, str]]]:
    """Connectors with their (database_name, kind) metadata, aligned.

    Kind is ``"env"`` for CONNECTION_STRINGS connectors, ``"databricks"``
    or ``"other"`` for stored connections. Ingestion needs it: an
    env connector revalidates env admissibility under the
    connection-writer lock before writing, so queued env work
    stands down beside a same-name UI connection created since it
    loaded. The metadata describes exactly this set.
    """
    return _get_connectors_with_meta(lease=lease)


def _get_connectors_with_meta(
    *, lease: bool = False
) -> tuple[list[SQLDatabase], list[tuple[str, str]]]:
    """Connectors with the (name, kind) metadata describing that set.

    Cold loads serialize on ``_load_lock`` and re-check the cache
    inside it, so a second loader returns the installed set instead
    of building a rival one. A partial load returns its own meta
    without publishing it over an installed cache's.
    """
    while True:
        if _connectors is None:
            with _load_lock:
                if _connectors is None:
                    return _load_connectors(lease=lease)
        with _lease_lock:
            if _connectors is None:
                # Invalidated between the check and the lock: reload
                # rather than return a spurious empty set. An installed
                # cache is never empty (empty/partial loads do not
                # install), so this cannot spin on a legit empty.
                continue
            cached = list(_connectors)
            meta = list(_connectors_meta)
            if lease:
                _track_ephemeral(cached, lease=True)
        return cached, meta


def _load_connectors(
    *, lease: bool = False
) -> tuple[list[SQLDatabase], list[tuple[str, str]]]:
    """Return cached connectors for all configured connections.

    Text-to-SQL resolves the execution connector from
    ``relevant_tables[*].database_name`` (see
    ``auto_ontology.retrieval.text_to_sql.connector_routing``).
    Each connector's ``database_name`` must therefore be unique across the
    returned list — use ``metadata_database`` on Snowflake URLs (or distinct
    physical databases) when wiring multiple connections.
    """
    global _connectors, _connectors_databricks_names, _connectors_meta
    if _connectors is None:
        from auto_ontology.dal.connections import (
            ConnectionRecordState,
            env_fallback_admissible,
            read_connection_records,
        )

        # Each spec is (connection_string, schema_allowlist, table_filter). The
        # schema filter is honoured only during ingestion introspection
        # (Databricks, Snowflake, Kyuubi, Trino, BigQuery, PostgreSQL, Fabric, Oracle, and ODBC); it is
        # inert for retrieval, which executes SQL rather than introspecting. The table filter is
        # likewise ingestion-only, but applies to every connector.
        partial = False
        store_failed = False
        try:
            connection_records = read_connection_records()
        except Exception:
            # The whole store could not be read (Vault login, catalog
            # read): nothing is known about UI connections, not even
            # whether any exist. Spec building is outside this try so
            # a bad record cannot masquerade as a store failure.
            logger.exception("Failed to load connection strings from the catalog")
            connection_records = []
            store_failed = True
        # Shared env-admissibility predicate with chat: env only when
        # no UI/unreadable/corrupt/unbuildable record exists. Empty
        # successfully-read rows do not block (an ingested env
        # database is exactly such a row). A per-record failure proves
        # a UI connection exists, so env substitution is forbidden
        # even when it is the same name: ingestion would widen past
        # that connection's saved schema/table filters. Fail closed:
        # no readable spec means an empty/partial set, not env.
        env_admissible = env_fallback_admissible(connection_records)
        partial = any(
            record.state
            in (ConnectionRecordState.UNREADABLE, ConnectionRecordState.CORRUPT)
            for record in connection_records
        )
        specs: list[tuple[str, list[str] | None, TableFilter, str]] = []
        for conn in _readable_connections(
            [
                record.connection
                for record in connection_records
                if record.connection is not None
            ]
        ):
            try:
                specs.append(
                    (
                        build_connection_string(conn),
                        schema_filter(conn),
                        _table_filter(conn),
                        "databricks" if _spec_is_databricks(conn) else "other",
                    )
                )
            except Exception as exc:
                # One incomplete record (legacy row, hand-written
                # secret) must not take down every connector: skip
                # it, mark the load partial so the next call retries,
                # and let readable connections decide the outcome.
                # Type and name only: the raw message can echo
                # host/credential fragments.
                logger.warning(
                    "Skipping connection %r that cannot build a connection string (%s)",
                    _name_key(conn.get("database")),
                    type(exc).__name__,
                )
                partial = True
        if not specs and (env_admissible or store_failed):
            # CONNECTION_STRINGS carries no connection dict, so an env-configured
            # connection cannot express a table filter or SSO federation.
            # Whole-store failure is the named degraded exception:
            # nothing is known, not even whether UI connections exist,
            # so env ingestion continues for this call only, uncached,
            # while chat still refuses. Per-record failure above is
            # known-unknown and blocks env; that asymmetry is
            # deliberate and must not be "fixed" into either direction.
            raw = os.environ.get("CONNECTION_STRINGS", "")
            specs = [
                (connection_string, None, TableFilter(), "env")
                for connection_string in parse_connection_strings(raw)
            ]
            if specs and store_failed:
                partial = True
                logger.error(
                    "Connection store unreadable; using CONNECTION_STRINGS "
                    "env connectors for this call only"
                )
        elif not specs and not env_admissible:
            logger.error(
                "No readable UI connection and env fallback is blocked "
                "by an unreadable/corrupt/unbuildable record; "
                "returning no connectors rather than substituting "
                "env credentials"
            )
        if not specs:
            logger.warning(
                "No connections configured. Add CONNECTION_STRINGS to your .env "
                "or create a connection in Settings → Connections."
            )
            _close_ephemeral_except([])
            return [], []

        loaded: list[SQLDatabase] = []
        seen_database_names: set[str] = set()
        databricks_names: set[str] = set()
        meta: list[tuple[str, str]] = []
        try:
            for cs, schemas, table_filter, kind in specs:
                connector = create_connector(
                    cs, schemas=schemas, table_filter=table_filter
                )
                database_name = connector.database_name
                if _name_key(database_name) in seen_database_names:
                    logger.warning(
                        "Duplicate connector database_name %r — NeMo routes SQL by "
                        "database_name, so only one connector per name can be used. "
                        "Set metadata_database on the connection string to disambiguate.",
                        database_name,
                    )
                seen_database_names.add(_name_key(database_name))
                if kind == "databricks":
                    databricks_names.add(database_name)
                meta.append((database_name, kind))
                loaded.append(connector)
        except Exception:
            # Nobody owns a half-built set; close what was created.
            for connector in loaded:
                _close_connector(connector)
            raise
        if partial:
            # A connector missing only because its record could not be
            # read (failed lookup or corrupt contents) must not stick
            # in the cache after the record is repaired; the next call
            # rebuilds. Meta still describes this returned list. The
            # set is ephemeral: tracked so the next rebuild (or the
            # borrower's close_ephemeral_connectors) closes it instead
            # of leaking a set per call while a record stays broken.
            with _lease_lock:
                to_close = _retire_ephemeral_except_locked(loaded)
                _track_ephemeral(loaded, lease=lease)
                # Meta travels with this returned set only; publishing
                # it globally would describe a cache it is not part of.
            for connector in to_close:
                _close_connector(connector)
            return loaded, meta
        with _lease_lock:
            to_close = _retire_ephemeral_except_locked(loaded)
            _connectors = loaded
            _connectors_databricks_names = databricks_names
            _connectors_meta = meta
            if lease:
                _track_ephemeral(loaded, lease=True)
        for connector in to_close:
            _close_connector(connector)
        return list(loaded), meta
    with _lease_lock:
        cached = list(_connectors or [])
        meta = list(_connectors_meta)
        if lease:
            _track_ephemeral(cached, lease=True)
    return cached, meta
