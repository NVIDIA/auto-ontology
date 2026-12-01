# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and cache SQLDatabase connectors from CONNECTION_STRINGS."""

from __future__ import annotations

import logging
import os
import re
from urllib.parse import unquote, urlparse

from auto_ontology.catalog.table_filter import TableFilter, from_connection
from auto_ontology.connectors.base import SQLDatabase

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.bigquery import BigQueryDatabase
from auto_ontology.connectors.clickhouse import ClickHouseDatabase
from auto_ontology.connectors.databricks import DatabricksDatabase
from auto_ontology.connectors.duckdb import DuckDBDatabase
from auto_ontology.connectors.heavydb import HeavyDBDatabase
from auto_ontology.connectors.kyuubi import KyuubiDatabase
from auto_ontology.connectors.mongodb import MongoDBDatabase
from auto_ontology.connectors.mysql import MySQLDatabase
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
# ``heavydb``, ``kyuubi`` and ``mongodb`` are valid keys but none is a sqlglot
# dialect name. ``mongodb+srv://`` resolves to ``mongodb`` like any ``+driver``
# suffix.
CONNECTOR_REGISTRY: dict[str, type[SQLDatabase]] = {
    "postgres": PostgresDatabase,
    "postgresql": PostgresDatabase,
    "mysql": MySQLDatabase,
    "databricks": DatabricksDatabase,
    "duckdb": DuckDBDatabase,
    "snowflake": SnowflakeDatabase,
    "clickhouse": ClickHouseDatabase,
    "heavydb": HeavyDBDatabase,
    "kyuubi": KyuubiDatabase,
    "mongodb": MongoDBDatabase,
    "sqlite": SQLiteDatabase,
    "trino": TrinoDatabase,
    "bigquery": BigQueryDatabase,
}

_connectors: list[SQLDatabase] | None = None

# A newline always ends a connection string; a comma only where another
# connection string starts after it: a registered scheme, an optional
# ``+driver``, and a colon not followed by a digit. MongoDB URLs carry commas of
# their own -- in a replica set's host list (``mongodb://a:27017,b:27017/db``,
# where a host may itself be called ``mongodb``) and in option values such as
# ``readPreferenceTags=dc:ny,rack:1`` -- and splitting on every comma cut them
# into pieces that each failed to parse. The ``//`` stays optional, because
# ``sqlite:relative/path.sqlite`` is a valid SQLite connection string.
_CONNECTION_STRING_SEPARATOR = re.compile(
    r"[\r\n]+|,(?=\s*(?i:"
    + "|".join(
        re.escape(scheme) for scheme in sorted(CONNECTOR_REGISTRY, key=len)[::-1]
    )
    + r")(?:\+[A-Za-z0-9.\-]+)?:(?!\d))"
)


def parse_connection_strings(raw: str) -> list[str]:
    """Return connection URLs separated by commas, newlines, or both."""
    return [
        connection_string.strip().strip(",").strip()
        for connection_string in _CONNECTION_STRING_SEPARATOR.split(raw)
        if connection_string.strip().strip(",").strip()
    ]


def _redact(connection_string: str) -> str:
    """Mask the password/token in a connection string before logging it.

    Connection strings carry a PAT (or, with per-user auth, a caller's exchanged
    Databricks token), so the raw value must never reach the logs.

    An uploaded Kyuubi truststore is also collapsed: it is base64 keystore bytes
    and runs to hundreds of kilobytes, which would otherwise be emitted verbatim
    on every connector failure. A BigQuery service-account key travels in the
    query string rather than the password slot, so it is masked separately.
    A MongoDB ``tls_ca_data`` bundle is collapsed for the same reason as the
    truststore, and the MongoDB options that carry secrets are masked.
    """
    connection_string = re.sub(
        r"(truststore_data=)[^&]+", r"\1<keystore>", connection_string
    )
    connection_string = re.sub(r"(credentials=)[^&]+", r"\1***", connection_string)
    connection_string = re.sub(
        r"(tls_ca_data=)[^&;]+", r"\1<certificates>", connection_string
    )
    connection_string = _mask_secret_options(connection_string)
    parsed = urlparse(connection_string)
    if not parsed.password:
        return connection_string
    userinfo, hostinfo = parsed.netloc.rsplit("@", 1)
    username = userinfo.split(":", 1)[0]
    return parsed._replace(netloc=f"{username}:***@{hostinfo}").geturl()


# MongoDB URL options whose values are secrets: the passphrase of a client
# certificate's private key (and its legacy name), and the AWS session token
# MONGODB-AWS authentication can carry.
_SECRET_OPTIONS = frozenset(
    {"tlscertificatekeyfilepassword", "sslpemkeypassword", "authmechanismproperties"}
)


def _mask_secret_options(connection_string: str) -> str:
    """Mask the values of :data:`_SECRET_OPTIONS`, whatever the key's case or encoding."""
    head, separator, query = connection_string.partition("?")
    if not separator:
        return connection_string
    parts = re.split(r"([&;])", query)
    for index, part in enumerate(parts):
        key, equals, _ = part.partition("=")
        if equals and unquote(key).strip().lower() in _SECRET_OPTIONS:
            parts[index] = f"{key}=***"
    return head + separator + "".join(parts)


def _schema_filter(connection: dict) -> list[str] | None:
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
    if _connectors is not None:
        for connector in _connectors:
            try:
                connector.close()
            except Exception:
                logger.exception("Failed to close connector during cache invalidation")
    _connectors = None


def create_connector(
    connection_string: str,
    schemas: list[str] | None = None,
    table_filter: "TableFilter | None" = None,
) -> SQLDatabase:
    """Parse *connection_string*, select a connector class, and return an instance.

    *schemas* is an optional ingestion allowlist. It is only honoured by
    connectors that support schema filtering (currently Databricks, Snowflake,
    Kyuubi, Trino, and BigQuery); for others it is ignored so their behaviour is
    unchanged.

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
            raise ValueError(
                f"Unsupported database type: {connector_type!r}. "
                f"Connection string: {connection_string}"
            )

        if schemas and connector_class in (
            DatabricksDatabase,
            SnowflakeDatabase,
            KyuubiDatabase,
            TrinoDatabase,
            BigQueryDatabase,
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
            _redact(connection_string),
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
            schemas=_schema_filter(conn),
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
    if _connectors is None:
        from auto_ontology.dal.connections import list_connections

        # Each spec is (connection_string, schema_allowlist, table_filter). The
        # schema filter is honoured only during ingestion introspection
        # (Databricks, Snowflake, Kyuubi, Trino, and BigQuery); it is inert for retrieval,
        # which executes SQL rather than introspecting. The table filter is
        # likewise ingestion-only, but applies to every connector.
        try:
            specs: list[tuple[str, list[str] | None, TableFilter]] = [
                (
                    build_connection_string(conn),
                    _schema_filter(conn),
                    _table_filter(conn),
                )
                for conn in list_connections()
            ]
        except Exception:
            logger.exception("Failed to load connection strings from the catalog")
            specs = []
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

        loaded: list[SQLDatabase] = []
        seen_database_names: set[str] = set()
        for cs, schemas, table_filter in specs:
            connector = create_connector(cs, schemas=schemas, table_filter=table_filter)
            database_name = connector.database_name
            if database_name in seen_database_names:
                logger.warning(
                    "Duplicate connector database_name %r — NeMo routes SQL by "
                    "database_name, so only one connector per name can be used. "
                    "Set metadata_database on the connection string to disambiguate.",
                    database_name,
                )
            seen_database_names.add(database_name)
            loaded.append(connector)
        _connectors = loaded
    return list(_connectors)
