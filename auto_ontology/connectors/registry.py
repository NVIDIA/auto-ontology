# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and cache SQLDatabase connectors from CONNECTION_STRINGS."""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Mapping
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
            if decoded.lower() == "truststore_data":
                pair = f"{name}=<keystore>"
            elif _SECRET_QUERY_NAME.search(decoded):
                pair = f"{name}=***"
        pairs.append(pair)
    return "&".join(pairs)


def _redact_query_and_fragment(text: str) -> str:
    """Mask secret query parameter values in *text*, preserving any fragment."""
    base, question, query_and_fragment = text.partition("?")
    if not question:
        return text
    query, hash_sep, fragment = query_and_fragment.partition("#")
    return base + question + _redact_query(query) + hash_sep + fragment


def _first_authority_delimiter(text: str) -> int:
    """Return the index of the first ``/``, ``?``, or ``#`` in *text*, or ``len(text)``."""
    return min(
        (i for ch in "/?#" if (i := text.find(ch)) != -1),
        default=len(text),
    )


def _split_authority_prefix(connection_string: str) -> tuple[str, str] | None:
    """Split a URL with an authority into ``(prefix, rest)``, or ``None``.

    Recognizes both explicit schemes (``scheme://...``) and scheme-relative
    URLs (``//...``), tolerating leading whitespace the same way ``urlparse``
    does. Returns ``None`` when no authority prefix is present or when the
    authority is empty (e.g. ``sqlite:///...`` or ``///...``).
    """
    start = len(connection_string) - len(connection_string.lstrip())
    if connection_string.startswith("//", start):
        prefix = connection_string[: start + 2]
        rest = connection_string[start + 2 :]
    else:
        scheme_sep = connection_string.find("://", start)
        if scheme_sep == -1 or any(
            ch in connection_string[start:scheme_sep] for ch in "/?#"
        ):
            return None
        prefix = connection_string[: scheme_sep + 3]
        rest = connection_string[scheme_sep + 3 :]

    if rest.startswith("/"):
        return None
    return prefix, rest


def _is_ipv6_hostport(text: str) -> bool:
    """Return True if *text* is a bracketed IPv6 literal with an optional port."""
    if not text.startswith("["):
        return False
    close = text.find("]")
    if close == -1:
        return False
    tail = text[close + 1 :]
    return tail == "" or (tail.startswith(":") and tail[1:].isdigit())


def _authority_looks_passwordless(authority: str) -> bool:
    """Return True if *authority* has ``:`` only in a port or IPv6 literal."""
    if _is_ipv6_hostport(authority):
        return True
    user_part, sep, host_part = authority.partition("@")
    if not sep or ":" in user_part or "@" in host_part:
        return False
    if _is_ipv6_hostport(host_part):
        return True
    _, colon, port = host_part.rpartition(":")
    return bool(colon) and port.isdigit()


def _has_query_continuation(after: str) -> bool:
    """Return True if *after* contains ``&key=value`` before any ``?`` or ``#``."""
    end = min(
        (i for ch in "?#" if (i := after.find(ch)) != -1),
        default=len(after),
    )
    return any("=" in segment for segment in after[:end].split("&")[1:])


def _find_userinfo_separator(rest: str) -> int:
    """Return the index of the ``@`` separating userinfo from host, or ``-1``.

    Scans ``@`` positions from right to left so passwords containing unencoded
    ``/``, ``?``, ``#``, or ``@`` stay inside the userinfo span, while an ``@``
    inside a trailing ``?query`` value (such as an email address, even when
    followed by ``/``) is skipped. An ``@`` within the strict authority (before
    the first ``/``, ``?``, or ``#``) is always accepted even if the host is
    malformed (e.g. contains ``&``), and a malformed host after an unencoded
    password delimiter falls back conservatively rather than disabling masking.
    """
    first_delim = _first_authority_delimiter(rest)
    authority = rest[:first_delim]
    first_colon = authority.find(":")
    if first_colon == -1:
        return -1

    passwordless_authority = _authority_looks_passwordless(authority)
    end = len(rest)
    fallback_at = -1
    while True:
        at = rest.rfind("@", first_colon + 1, end)
        if at == -1:
            return fallback_at

        if at < first_delim:
            return at

        after = rest[at + 1 :]
        query_continues = _has_query_continuation(after)
        q = rest.rfind("?", 0, at)
        if q != -1 and query_continues:
            end = at
            continue

        host_end = _first_authority_delimiter(after)
        hostport = after[:host_end]
        if (q != -1 or "#" in rest[:at]) and any(ch in hostport for ch in "&= \t\r\n"):
            if query_continues or ("/" not in after and "?" not in after):
                if fallback_at == -1 and not query_continues:
                    fallback_at = at
                end = at
                continue

        if q != -1 and "=" in rest[q + 1 : at]:
            if passwordless_authority or (
                "/" not in after and "?" not in after and "@" in rest[first_colon:q]
            ):
                end = at
                continue

        return at


def redact_connection_string(connection_string: str) -> str:
    """Mask every credential in a connection string before logging or showing it.

    Connection strings carry a PAT (or, with per-user auth, a caller's exchanged
    Databricks token), so the raw value must never reach the logs or the UI.

    Userinfo is masked by position (between ``://`` or scheme-relative ``//``
    and the ``@`` preceding the host) rather than via ``urlparse(...).password``
    so passwords containing unencoded URL delimiters (``/``, ``?``, ``#``, ``@``)
    or characters rejected by ``urlparse`` are still redacted without raising.

    An uploaded Kyuubi truststore is also collapsed: it is base64 keystore bytes
    and runs to hundreds of kilobytes, which would otherwise be emitted verbatim
    on every connector failure. Secrets that travel in the query string rather
    than the password slot — a BigQuery service-account key, a Snowflake private
    key and its passphrase, a Kyuubi truststore password — are masked by name.
    """
    split = _split_authority_prefix(connection_string)
    if split is None:
        return _redact_query_and_fragment(connection_string)

    prefix, rest = split
    at = _find_userinfo_separator(rest)
    if at == -1:
        return prefix + _redact_query_and_fragment(rest)

    userinfo = rest[:at]
    host_and_tail = rest[at + 1 :]
    username, colon, password = userinfo.partition(":")
    if not (colon and password):
        return prefix + _redact_query_and_fragment(rest)
    return f"{prefix}{username}:***@{_redact_query_and_fragment(host_and_tail)}"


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
    Kyuubi, Trino, BigQuery, PostgreSQL, Fabric, Oracle, and ODBC); for others it is ignored so
    their behaviour is unchanged.

    *table_filter* is the connection's regex allow/deny pair. Unlike *schemas*
    it applies to every connector, because it is enforced centrally in
    :func:`auto_ontology.catalog.extract.create_dataframe` rather than pushed
    down into each driver's introspection query.
    """
    try:
        try:
            parsed = urlparse(connection_string)
        except ValueError:
            # ``urlparse`` quotes the unredacted netloc (e.g. on NFKC-invalid
            # characters or malformed IPv6 brackets). Replace it before logging
            # or re-raising so callers that log the exception never emit raw
            # credentials.
            redacted = redact_connection_string(connection_string)
            raise ValueError(f"Invalid connection string: {redacted}") from None
        scheme = parsed.scheme

        if not scheme:
            raise ValueError("Invalid connection string: No protocol scheme found.")

        connector_type = scheme.split("+", 1)[0].lower()
        connector_class = CONNECTOR_REGISTRY.get(connector_type)

        if connector_class is None:
            raise ValueError(f"Unsupported database type: {connector_type!r}")

        try:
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
        except ValueError as exc:
            if str(exc).startswith("Port could not be cast to integer value as "):
                # When a password contains an unencoded ``/``, ``?``, or ``#``,
                # ``urlparse`` treats the prefix before that character as a
                # port and quotes it in this error.
                redacted = redact_connection_string(connection_string)
                raise ValueError(f"Invalid connection string: {redacted}") from None
            raise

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
        # (Databricks, Snowflake, Kyuubi, Trino, BigQuery, PostgreSQL, Fabric, Oracle, and ODBC); it is
        # inert for retrieval, which executes SQL rather than introspecting. The table filter is
        # likewise ingestion-only, but applies to every connector.
        try:
            specs: list[tuple[str, list[str] | None, TableFilter]] = [
                (
                    build_connection_string(conn),
                    schema_filter(conn),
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
