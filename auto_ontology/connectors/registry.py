# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and cache SQLDatabase connectors from CONNECTION_STRINGS."""

from __future__ import annotations

import ipaddress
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
_URL_STRIP_TABLE = str.maketrans("", "", "\t\r\n")


def _normalize_for_redaction(connection_string: str) -> str:
    """Mirror ``urllib.parse.urlsplit`` whitespace and control-char stripping.

    ``urlparse`` removes embedded ``\\t``, ``\\r``, and ``\\n`` anywhere in the
    URL and strips leading WHATWG C0 control/space bytes before identifying the
    scheme, authority, or query. Matching that preprocessing prevents
    control-obfuscated inputs such as ``/\\t/user:pw@host`` or
    ``?private_\\tkey=PEM`` from bypassing redaction.
    """
    cleaned = connection_string.translate(_URL_STRIP_TABLE)
    idx = 0
    while idx < len(cleaned) and (ord(cleaned[idx]) <= 0x20 or cleaned[idx].isspace()):
        idx += 1
    return cleaned[idx:]


def _query_param_mask(name: str) -> str | None:
    """Return the replacement token if *name* (after percent-decoding) is secret.

    Connectors read names with ``parse_qs``, which percent-decodes them, so
    ``%63redentials=KEY`` is the ``credentials`` parameter and must be masked
    like it.
    """
    decoded = unquote_plus(name)
    if decoded.lower() == "truststore_data":
        return "<keystore>"
    if _SECRET_QUERY_NAME.search(decoded):
        return "***"
    return None


def _redact_single_pair(pair: str, *, trailing_fragment: bool) -> tuple[str, bool]:
    """Redact one ``&``-delimited segment iteratively, handling nested ``?``.

    Returns ``(redacted_pair, drop_fragment)``. When *trailing_fragment* is True
    and the segment ends in a secret parameter (even with an empty pre-``#``
    value such as ``passphrase=#suffix``), *drop_fragment* is True so an
    unencoded ``#`` suffix in the secret cannot leak.
    """
    out: list[str] = []
    cur = pair
    while True:
        name, separator, value = cur.partition("=")
        if not separator:
            out.append(cur)
            return "".join(out), False
        mask = (
            _query_param_mask(name[name.rfind("?") + 1 :]) if "?" in name else None
        ) or _query_param_mask(name)
        if mask is not None:
            if trailing_fragment:
                out.append(f"{name}={mask}")
                return "".join(out), True
            if value:
                out.append(f"{name}={mask}")
            else:
                out.append(cur)
            return "".join(out), False
        if "?" in value:
            val_prefix, question, rest = value.partition("?")
            out.append(name)
            out.append(separator)
            out.append(val_prefix)
            out.append(question)
            cur = rest
            continue
        out.append(cur)
        return "".join(out), False


def _redact_query_pairs(query: str, *, has_fragment: bool) -> tuple[str, bool]:
    """Mask secret ``name=value`` pairs in *query* and report whether to drop ``#``."""
    pairs = query.split("&")
    last_index = len(pairs) - 1
    drop_fragment = False
    redacted_pairs: list[str] = []
    for idx, pair in enumerate(pairs):
        redacted_pair, pair_drops_fragment = _redact_single_pair(
            pair, trailing_fragment=(idx == last_index and has_fragment)
        )
        redacted_pairs.append(redacted_pair)
        if pair_drops_fragment:
            drop_fragment = True
    return "&".join(redacted_pairs), drop_fragment


def _redact_fragment(fragment: str) -> str:
    """Mask any secret ``name=value`` pairs inside a URL fragment iteratively."""
    out: list[str] = []
    cur = fragment
    while True:
        part, hash_sep, rest = cur.partition("#")
        redacted_part, drop_rest = _redact_query_pairs(
            part, has_fragment=bool(hash_sep)
        )
        out.append(redacted_part)
        if not hash_sep or drop_rest:
            return "".join(out)
        out.append(hash_sep)
        cur = rest


def _redact_query_and_fragment(text: str, *, assume_in_query: bool = False) -> str:
    """Mask secret query parameter values in *text*.

    If a ``#`` fragment immediately follows a secret query parameter (such as an
    unencoded ``#`` inside a Snowflake passphrase), the fragment is absorbed
    into the mask rather than echoed. When *assume_in_query* is True, *text* may
    already lie inside a query string whose ``?`` was absorbed into userinfo, so
    ``&secret=...`` pairs before any subsequent ``?`` are also masked.
    """
    if assume_in_query:
        query, hash_sep, fragment = text.partition("#")
        redacted_query, drop_fragment = _redact_query_pairs(
            query, has_fragment=bool(hash_sep)
        )
        if not hash_sep or drop_fragment:
            return redacted_query
        return redacted_query + hash_sep + _redact_fragment(fragment)

    q_pos = text.find("?")
    hash_pos = text.find("#")
    if hash_pos != -1 and (q_pos == -1 or hash_pos < q_pos):
        return text[:hash_pos] + "#" + _redact_fragment(text[hash_pos + 1 :])
    if q_pos == -1:
        return text

    base = text[:q_pos]
    query_and_fragment = text[q_pos + 1 :]
    query, hash_sep, fragment = query_and_fragment.partition("#")
    redacted_query, drop_fragment = _redact_query_pairs(
        query, has_fragment=bool(hash_sep)
    )
    if not hash_sep or drop_fragment:
        return base + "?" + redacted_query
    return base + "?" + redacted_query + hash_sep + _redact_fragment(fragment)


def _first_authority_delimiter(text: str) -> int:
    """Return the index of the first ``/``, ``?``, or ``#`` in *text*, or ``len(text)``."""
    return min(
        (i for ch in "/?#" if (i := text.find(ch)) != -1),
        default=len(text),
    )


def _split_authority_prefix(normalized: str) -> tuple[str, str] | None:
    """Split a normalized URL with an authority into ``(prefix, rest)``, or ``None``.

    Recognizes both explicit schemes (``scheme://...``) and scheme-relative
    URLs (``//...``). Returns ``None`` when no authority prefix is present or
    when the authority is empty (e.g. ``sqlite:///...`` or ``///...``).
    """
    if normalized.startswith("//"):
        prefix = "//"
        rest = normalized[2:]
    else:
        scheme_sep = normalized.find("://")
        if scheme_sep == -1 or any(ch in normalized[:scheme_sep] for ch in "/?#"):
            return None
        prefix = normalized[: scheme_sep + 3]
        rest = normalized[scheme_sep + 3 :]

    if rest.startswith("/"):
        return None
    return prefix, rest


def _is_ipv6_hostport(text: str) -> bool:
    """Return True if *text* is a valid bracketed IPv6 literal with an optional port."""
    if not text.startswith("["):
        return False
    close = text.find("]")
    if close == -1:
        return False
    host = text[1:close]
    addr, pct, zone = host.partition("%")
    if pct and (not zone or any(ch in zone for ch in ":@/?#")):
        return False
    try:
        ipaddress.IPv6Address(addr)
    except ValueError:
        return False
    tail = text[close + 1 :]
    return tail == "" or (
        tail.startswith(":") and tail[1:].isascii() and tail[1:].isdigit()
    )


def _scan_secret_param_end(
    rest: str, start: int, query_end: int, at: int, *, absorb_end: int | None
) -> int | None:
    """Return the end index of a secret parameter covering *at*, or ``None``."""
    cur = start
    while cur <= query_end:
        next_amp = rest.find("&", cur, query_end)
        seg_end = next_amp if next_amp != -1 else query_end
        is_last = next_amp == -1
        effective_end = absorb_end if (is_last and absorb_end is not None) else seg_end

        if cur <= at < effective_end:
            segment = rest[cur:seg_end]
            full_name, full_sep, _ = segment.partition("=")
            if (
                full_sep
                and _query_param_mask(full_name) is not None
                and at >= cur + len(full_name) + 1
            ):
                return effective_end
            sub_cur = cur
            for sub in segment.split("?"):
                name, sep, _ = sub.partition("=")
                if sep and _query_param_mask(name) is not None:
                    val_start = sub_cur + len(name) + 1
                    if at >= val_start:
                        return effective_end
                sub_cur += len(sub) + 1
            return None

        if is_last:
            break
        cur = seg_end + 1
    return None


def _scan_fragment_secret_end(rest: str, frag_start: int, at: int) -> int | None:
    """Scan ``#``-separated fragment segments for a secret value covering *at*."""
    end = len(rest)
    cur = frag_start
    while cur <= end:
        next_hash = rest.find("#", cur)
        seg_end = next_hash if next_hash != -1 else end
        found = _scan_secret_param_end(
            rest,
            cur,
            seg_end,
            at,
            absorb_end=end if next_hash != -1 else None,
        )
        if found is not None:
            return found
        if next_hash == -1 or at <= next_hash:
            return None
        cur = next_hash + 1
    return None


def _secret_param_end_covering(rest: str, at: int) -> int | None:
    """Return the end index of a secret query/fragment value covering *at*, or ``None``.

    When ``at`` sits inside a secret query parameter (such as a BigQuery JSON
    ``credentials`` value containing ``@`` in ``client_email`` before
    ``private_key``), treating ``at`` as the userinfo separator would expose the
    trailing portion of that secret. Returning the end of the secret parameter
    lets the caller mask the complete ambiguous span conservatively.
    """
    q0 = rest.find("?", 0, at)
    hash0 = rest.find("#", 0, at)
    if q0 == -1 and hash0 == -1:
        return None

    end = len(rest)
    if hash0 != -1 and (q0 == -1 or hash0 < q0):
        return _scan_fragment_secret_end(rest, hash0 + 1, at)

    hash_pos = rest.find("#", q0 + 1)
    query_end = hash_pos if hash_pos != -1 else end
    found = _scan_secret_param_end(
        rest, q0 + 1, query_end, at, absorb_end=end if hash_pos != -1 else None
    )
    if found is not None:
        return found
    if hash_pos != -1 and at > hash_pos:
        return _scan_fragment_secret_end(rest, hash_pos + 1, at)
    return None


def redact_connection_string(connection_string: str) -> str:
    """Mask every credential in a connection string before logging or showing it.

    Connection strings carry a PAT (or, with per-user auth, a caller's exchanged
    Databricks token), so the raw value must never reach the logs or the UI.

    Userinfo is masked by position (between ``://`` or scheme-relative ``//``
    and the rightmost ``@`` after the first authority ``:``) rather than via
    ``urlparse(...).password`` so passwords containing unencoded URL delimiters
    (``/``, ``?``, ``#``, ``@``) or characters rejected by ``urlparse`` are
    still redacted without raising. When a ``:`` in the authority makes a later
    ``@`` ambiguous with a query secret (e.g. a domain-scoped BigQuery project
    followed by inline JSON credentials), the full ambiguous credential span is
    masked conservatively while retaining query-secret masking on the remainder.

    An uploaded Kyuubi truststore is also collapsed: it is base64 keystore bytes
    and runs to hundreds of kilobytes, which would otherwise be emitted verbatim
    on every connector failure. Secrets that travel in the query string rather
    than the password slot — a BigQuery service-account key, a Snowflake private
    key and its passphrase, a Kyuubi truststore password — are masked by name.
    """
    normalized = _normalize_for_redaction(connection_string)
    split = _split_authority_prefix(normalized)
    if split is None:
        return _redact_query_and_fragment(normalized)

    prefix, rest = split
    first_delim = _first_authority_delimiter(rest)
    authority = rest[:first_delim]
    first_colon = authority.find(":")
    if first_colon == -1 or _is_ipv6_hostport(authority):
        return prefix + _redact_query_and_fragment(rest)

    at = rest.rfind("@", first_colon + 1)
    if at == -1:
        return prefix + _redact_query_and_fragment(rest)

    secret_end = _secret_param_end_covering(rest, at)
    if secret_end is not None:
        username = rest[:first_colon]
        redacted_tail = _redact_query_and_fragment(
            rest[secret_end:], assume_in_query=True
        )
        return f"{prefix}{username}:***{redacted_tail}"

    userinfo = rest[:at]
    host_and_tail = rest[at + 1 :]
    username, colon, password = userinfo.partition(":")
    if not (colon and password):
        return prefix + _redact_query_and_fragment(rest)
    swallowed_query = rest.find("?", 0, at) != -1 or rest.find("#", 0, at) != -1
    redacted_tail = _redact_query_and_fragment(
        host_and_tail, assume_in_query=swallowed_query
    )
    return f"{prefix}{username}:***@{redacted_tail}"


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
