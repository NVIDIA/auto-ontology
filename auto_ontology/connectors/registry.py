# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and cache SQLDatabase connectors from CONNECTION_STRINGS."""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from time import monotonic
from typing import Any, Mapping, NamedTuple
from urllib.parse import unquote, unquote_plus, urlparse

from auto_ontology.catalog.table_filter import TableFilter, from_connection
from auto_ontology.env import (
    configured_connection_strings,
    parse_connection_strings as parse_connection_strings,
)
from auto_ontology.connectors.base import SQLDatabase

from auto_ontology.connectors.file_database import (
    SharedFile,
    file_connections_dir,
    is_file_database,
    managed_file_paths,
)
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.bigquery import BigQueryDatabase
from auto_ontology.connectors.clickhouse import ClickHouseDatabase
from auto_ontology.connectors.databricks import DatabricksDatabase
from auto_ontology.connectors.duckdb import DuckDBDatabase, DuckDBFileReplaced
from auto_ontology.connectors.fabric import FabricDatabase
from auto_ontology.connectors.heavydb import HeavyDBDatabase
from auto_ontology.connectors.kyuubi import KyuubiDatabase
from auto_ontology.connectors.mysql import MySQLDatabase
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
}


class _ConnectionSpec(NamedTuple):
    url: str
    schemas: tuple[str, ...]
    table_filter: TableFilter
    file_revision: str | None
    catalog_name: str | None


@dataclass(repr=False)
class _CachedSource:
    spec: _ConnectionSpec
    connector: SQLDatabase | None = None
    retry_at: float = 0.0
    delay: float = 1.0

    def selected(self, include_managed_files: bool, target: str) -> bool:
        if not _managed_file_url(self.spec.url):
            return True
        # Operator aliases have no catalog name until the driver resolves them.
        name = self.spec.catalog_name
        return include_managed_files and (
            not target or not name or name.lower() == target
        )

    def open(self) -> SQLDatabase | None:
        if self.connector is None and monotonic() >= self.retry_at:
            url, schemas, table_filter, revision, catalog_name = self.spec
            try:
                connector = create_connector(
                    url, schemas=list(schemas) or None, table_filter=table_filter
                )
            except Exception as exc:
                if not _managed_file_url(url) and not isinstance(
                    exc, DuckDBFileReplaced
                ):
                    raise
                self.retry_at = monotonic() + self.delay
                self.delay = min(60.0, self.delay * 2)
            else:
                connector.catalog_connection_name = catalog_name
                connector.file_revision = revision
                connector._cache_owned = True
                self.connector = connector
        return self.connector


_cache_lock = RLock()
_connectors: list[_CachedSource] | None = None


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


def invalidate_connectors_cache() -> None:
    """Drop cached connectors so the next :func:`get_connectors` reloads."""
    global _connectors
    with _cache_lock:
        # Callers may still be profiling or querying with one of these handles.
        # Release only the registry's reference. A cached handle closes on last use.
        _connectors = None


def create_connector(
    connection_string: str,
    schemas: list[str] | None = None,
    table_filter: "TableFilter | None" = None,
) -> SQLDatabase:
    """Parse *connection_string*, select a connector class, and return an instance.

    *schemas* is an optional ingestion allowlist. It is only honoured by
    connectors that support schema filtering (currently Databricks, Snowflake,
    Kyuubi, Trino, BigQuery, Fabric, and Oracle); for others it is ignored so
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
            FabricDatabase,
            OracleDatabase,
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
    *,
    target_db: str | None = None,
    include_managed_files: bool = True,
) -> list[SQLDatabase]:
    """Build connectors, authenticating federated connections as the caller.

    Connections with "Authenticate as signed-in user" enabled get their stored
    PAT replaced by a token exchanged from *subject_token* (the caller's SSO
    JWT), so SQL runs under that user's Unity Catalog grants. Other database
    engines reuse the shared cache. An explicitly targeted ask returns only that
    database. When the caller supplies a bearer, validate its configured
    federation exchanges before returning any source. The HTTP entry point
    applies its deployment-wide SSO check before submitting work.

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

    target = target_db.strip().lower() if target_db else ""
    cached = get_connectors(
        include_managed_files=include_managed_files, target_db=target
    )
    databricks_names = {
        c.database_name.lower() for c in cached if isinstance(c, DatabricksDatabase)
    }
    has_managed_file = any(
        isinstance(getattr(c, "shared_file", None), SharedFile)
        or isinstance(getattr(c, "file_revision", None), str)
        for c in cached
    )
    if (
        not target
        and subject_token is None
        and not databricks_names
        and not has_managed_file
    ):
        return cached

    # Bind the Databricks authority and credentials to one settings read after
    # resolving the cache. A cache refresh can bring in newly federated sources.
    try:
        connections = list_connections()
    except Exception as exc:
        # Per-user resolution must verify settings for the caller. An already
        # admitted tokenless ask can still select an unambiguous independent
        # source from the shared cache, as a prewarmed worker could.
        if (
            subject_token is not None
            or not target
            or not cached
            or target in databricks_names
            or has_managed_file
        ):
            raise DatabricksOAuthError(
                "Could not verify connection settings for this query"
            ) from exc
        logger.warning(
            "Databricks settings unavailable; using the requested independent connector",
            exc_info=True,
        )
        return cached

    loaded: list[SQLDatabase] = []
    federated_names: set[str] = set()
    for conn in connections:
        if str(conn.get("type") or "").strip().lower() != "databricks":
            continue
        federated = uses_sso_federation(conn)
        if federated and subject_token is not None:
            # Selecting an independent target must not skip validation of the
            # caller's bearer in a deployment using Databricks federation.
            token = exchange_subject_token(str(conn.get("host") or ""), subject_token)
            conn = {**conn, "access_token_override": token}
        if target and str(conn.get("database") or "").strip().lower() != target:
            continue
        if federated and subject_token is None:
            raise DatabricksOAuthError(
                "This connection authenticates as the signed-in user, but the request carried no SSO token"
            )
        connector = create_connector(
            build_connection_string(conn),
            schemas=schema_filter(conn),
            table_filter=_table_filter(conn),
        )
        if federated:
            federated_names.add(connector.database_name)
        loaded.append(connector)

    if not connections:
        # A removed Settings connector must not survive a switch to deployment
        # configuration. Only the current operator URLs authorize stored tokens.
        for url in configured_connection_strings():
            if url.partition(":")[0].lower().split("+", 1)[0] != "databricks":
                continue
            if target and unquote(urlparse(url).path.lstrip("/")).lower() != target:
                continue
            loaded.append(create_connector(url))
    saved_files = {
        (conn.get("database"), conn.get("_file_revision"))
        for conn in connections
        if is_file_database(conn.get("type")) and not conn.get("file_ingest_pending")
    }
    # A newly saved source can supersede an operator connector between reads.
    # Settings names keep their catalog identity; operator aliases are unscoped.
    operator_reserved = {
        str(conn["database"]).casefold() for conn in connections if conn.get("database")
    }
    for connector in cached:
        if isinstance(connector, DatabricksDatabase):
            continue
        catalog_name = connector.catalog_connection_name
        if (
            catalog_name is None
            and connector.database_name.casefold() in operator_reserved
        ):
            continue
        if catalog_name in federated_names:
            continue
        revision = connector.file_revision
        if isinstance(revision, str) and (catalog_name, revision) not in saved_files:
            continue
        loaded.append(connector)
    return loaded


def _shared_source_changed(connector: SQLDatabase) -> bool:
    source = getattr(connector, "shared_file", None)
    if not isinstance(source, SharedFile):
        return False
    try:
        source.check_unchanged()
    except (OSError, ValueError):
        return True
    return False


def _published_source(
    connector: SQLDatabase,
    revisions: dict[str, tuple[str, str | None]],
    saved_names: set[str],
) -> bool:
    revision = getattr(connector, "file_revision", None)
    if not isinstance(revision, str):
        # The catalog owns this name even when loading its settings failed and
        # the connection cache contains an operator-configured fallback.
        if connector.catalog_connection_name is not None:
            return connector.catalog_connection_name not in revisions
        return connector.database_name.casefold() not in saved_names
    if revisions.get(connector.database_name) != (revision, revision):
        return False
    source = connector.shared_file
    if source is None:
        return ":" not in revision
    try:
        digest = source.revision_digest()
        return revision.endswith(f":{digest}") if digest else ":" not in revision
    except (OSError, ValueError):
        return False


def warm_chat_connectors() -> None:
    """Warm the worker's independent connectors before it has a caller's file grant."""
    with _cache_lock:
        _load_connectors(include_managed_files=False)


def get_connectors(
    *, include_managed_files: bool = True, target_db: str | None = None
) -> list[SQLDatabase]:
    """Return published connectors for the requested database, or all by default.

    Without file access, leave managed sources unopened and refuse selections
    that would require one.

    Text-to-SQL resolves the execution connector from
    ``relevant_tables[*].database_name`` (see
    ``auto_ontology.retrieval.text_to_sql.connector_routing``).
    Each connector's ``database_name`` must therefore be unique across the
    returned list — use ``metadata_database`` on Snowflake URLs (or distinct
    physical databases) when wiring multiple connections.
    """
    from auto_ontology.dal.connections import file_ingestion_revisions

    target = target_db.strip().lower() if target_db else ""
    with _cache_lock:
        connectors = _load_connectors(
            include_managed_files=include_managed_files, target=target
        )
        # Revisions are generated UUIDs. Compare the complete set of cached
        # sources, including files which could not yet be opened and the empty
        # cache on a replica where the first file has just been added.
        cached = {
            entry.spec.file_revision
            for entry in (_connectors or ())
            if entry.spec.file_revision
        }
        try:
            revisions = file_ingestion_revisions()
        except Exception:
            logger.exception("Could not verify managed file revisions for querying")
            return [
                c
                for c in connectors
                if not isinstance(getattr(c, "file_revision", None), str)
                and not isinstance(getattr(c, "shared_file", None), SharedFile)
                and (not target or c.database_name.lower() == target)
            ]
        if cached != {saved for saved, _ in revisions.values()} or any(
            _shared_source_changed(c) for c in connectors
        ):
            # Release this lookup's references before opening replacements.
            del connectors
            connectors = _load_connectors(
                refresh=True, include_managed_files=include_managed_files, target=target
            )
        saved_names = {name.casefold() for name in revisions}
        published = [
            c
            for c in connectors
            if (not target or c.database_name.lower() == target)
            and _published_source(c, revisions, saved_names)
        ]
        if not include_managed_files:
            for entry in _connectors or ():
                spec = entry.spec
                if not _managed_file_url(spec.url):
                    continue
                if spec.file_revision and revisions.get(spec.catalog_name or "") != (
                    spec.file_revision,
                    spec.file_revision,
                ):
                    continue
                # Environment aliases can name a different target. An explicit
                # independent connector can be selected without resolving them.
                if (
                    not target
                    or (spec.catalog_name or "").lower() == target
                    or (not spec.catalog_name and not published)
                ):
                    raise PermissionError(
                        "Query managed database files through the authenticated chat API."
                    )
        return published


def get_ingestion_connectors(*, refresh: bool = False) -> list[SQLDatabase]:
    """Workers must be able to open a source before its index is ready."""
    with _cache_lock:
        return _load_connectors(refresh=refresh)


def _connection_specs() -> list[_ConnectionSpec]:
    from auto_ontology.dal.connections import list_connections

    # Specs carry the connection URL, schema/table filters and optional file revision. The
    # schema filter is honoured only during ingestion introspection
    # (Databricks, Snowflake, Kyuubi, Trino, BigQuery, Fabric, and Oracle); it is inert for retrieval,
    # which executes SQL rather than introspecting. The table filter is
    # likewise ingestion-only, but applies to every connector.
    try:
        specs: list[_ConnectionSpec] = [
            _ConnectionSpec(
                build_connection_string(conn),
                tuple(schema_filter(conn) or ()),
                _table_filter(conn),
                conn.get("_file_revision")
                if is_file_database(conn.get("type"))
                else None,
                conn.get("database"),
            )
            for conn in list_connections()
        ]
    except Exception:
        logger.exception("Failed to load connection strings from the catalog")
        specs = []
    if not specs:
        # CONNECTION_STRINGS carries no connection dict, so an env-configured
        # connection cannot express a table filter.
        specs = [
            _ConnectionSpec(connection_string, (), TableFilter(), None, None)
            for connection_string in configured_connection_strings()
        ]
    return specs


def _managed_file_url(url: str) -> bool:
    return url.startswith(("sqlite+file:///", "duckdb+file:///"))


def _operator_file_match(
    database_name: str, urls: Iterable[str]
) -> tuple[str, str] | None:
    """Resolve one configured managed URL by exact name or a unique folded match."""
    requested = database_name.strip()
    matches: set[tuple[str, str]] = set()
    for url in urls:
        if not _managed_file_url(url):
            continue
        try:
            _, path = managed_file_paths(url, file_connections_dir())
        except (ValueError, OSError):
            continue
        if path.stem.casefold() == requested.casefold():
            matches.add((path.stem, url))
    exact = {item for item in matches if item[0] == requested}
    selected = exact or matches
    return next(iter(selected)) if len(selected) == 1 else None


def environment_file_revision(database_name: str) -> str | None:
    """Bind an operator notification to its configured URL without opening the database."""
    selected = _operator_file_match(database_name, configured_connection_strings())
    if selected is None:
        return None
    from auto_ontology.dal.connections import list_connections

    return None if list_connections() else _environment_revision(selected[1])


def _environment_revision(url: str) -> str:
    return "env:" + hashlib.sha256(url.encode()).hexdigest()


@contextmanager
def open_notified_connector(
    database_name: str, file_revision: str | None
) -> Iterator[SQLDatabase | None]:
    """Open only sources admitted for this notification. The scheduler owns its own cache."""
    name = database_name.strip()
    specs = _connection_specs()
    operator = None
    if file_revision and file_revision.startswith("env:"):
        operator = _operator_file_match(
            name, (s.url for s in specs if s.catalog_name is None)
        )
        if not operator or _environment_revision(operator[1]) != file_revision:
            yield None
            return
    for url, schemas, table_filter, saved, catalog_name in specs:
        if _managed_file_url(url):
            if catalog_name is None:
                if not operator or url != operator[1]:
                    continue
            elif (
                not file_revision
                or saved != file_revision
                or catalog_name.lower() != name.lower()
            ):
                continue
        elif file_revision is not None:
            continue
        try:
            connector = create_connector(
                url, schemas=list(schemas) or None, table_filter=table_filter
            )
        except Exception:
            # The factory logged the failure. Another configured source can still match.
            continue
        with connector:
            if operator:
                if connector.database_name != operator[0]:
                    continue
            elif connector.database_name.strip().lower() != name.lower():
                continue
            connector.file_revision = saved
            connector.catalog_connection_name = catalog_name
            yield connector
            return
    yield None


def _reusable_source(entry: _CachedSource) -> bool:
    connector = entry.connector
    if (
        isinstance(connector, (SQLiteDatabase, DuckDBDatabase))
        and connector.shared_file is None
    ):
        # Legacy file URLs have no revision. Reopen on a scheduler refresh so
        # a previously used thread cannot keep ingesting a replaced file.
        return False
    return connector is None or not _shared_source_changed(connector)


def _load_connectors(
    *, refresh: bool = False, include_managed_files: bool = True, target: str = ""
) -> list[SQLDatabase]:
    global _connectors
    if _connectors is None or refresh:
        previous = {
            entry.spec: entry
            for entry in (_connectors or ())
            if not entry.selected(include_managed_files, target)
            or _reusable_source(entry)
        }
        # If a refreshed configuration fails to open, retry it on the next
        # read instead of serving the previous credentials or source list.
        _connectors = None
        entries = [
            previous.pop(spec, None) or _CachedSource(spec)
            for spec in _connection_specs()
        ]
        if not entries:
            _connectors = None
            logger.warning(
                "No connections configured. Add CONNECTION_STRINGS to your .env "
                "or create a connection in Settings → Connections."
            )
            return []
        del previous
    else:
        entries = _connectors

    loaded = [
        connector
        for entry in entries
        if entry.selected(include_managed_files, target)
        and (connector := entry.open()) is not None
    ]
    if _connectors is None:
        _connectors = entries
        seen_names: set[str] = set()
        for connector in loaded:
            name = connector.database_name
            if name in seen_names:
                logger.warning(
                    "Duplicate connector database_name %r — NeMo routes SQL by "
                    "database_name, so only one connector per name can be used. "
                    "Set metadata_database on the connection string to disambiguate.",
                    name,
                )
            seen_names.add(name)
    return loaded
