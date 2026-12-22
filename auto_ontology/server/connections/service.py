# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connection lifecycle: test, persist credentials, and link catalog databases.

Connection mutations use the catalog scope lock to keep their reads and writes
together across deletion, cleanup, and recreation of a database name.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import uuid
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from auto_ontology.connectors.connection_string_factory import (
    DEFAULT_CLICKHOUSE_PORT,
    DEFAULT_FABRIC_PORT,
    DEFAULT_HEAVYDB_PORT,
    DEFAULT_HEAVYDB_PROTOCOL,
    DEFAULT_KYUUBI_PORT,
    DEFAULT_MSSQL_PORT,
    DEFAULT_MYSQL_PORT,
    DEFAULT_ORACLE_PORT,
    DEFAULT_POSTGRES_PORT,
    DEFAULT_TRINO_PORT,
    build_connection_string,
)
from auto_ontology.connectors.oracle import validate_oracle_schemas
from auto_ontology.catalog.table_filter import FILTER_KEYS, from_connection
from auto_ontology.connectors.registry import (
    CONNECTOR_REGISTRY,
    schema_filter,
    configured_connection_strings,
    create_connector,
    invalidate_connectors_cache,
)
from auto_ontology.connectors.vault import (
    delete_secrets,
    is_vault_configured,
    write_secret,
)
from auto_ontology.server.ingestion.proxy import trigger_ingest, trigger_reset
from auto_ontology.server.chat.worker import refresh_chat_workers
from auto_ontology.dal.connections import (
    clear_connection,
    find_catalog_name_for_connection,
    insert_connection,
    list_connections,
)
from auto_ontology.dal.scope_lock import hold_scope

logger = logging.getLogger(__name__)

_SQL_SERVER_TYPES = frozenset({"mssql", "sqlserver"})


def _private_key_is_encrypted(value: object) -> bool:
    """Recognize PEM encryption markers in pasted or URL-safe base64 keys."""
    text = str(value or "").strip()
    if "ENCRYPTED PRIVATE KEY" in text or "Proc-Type: 4,ENCRYPTED" in text:
        return True
    try:
        decoded = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)).decode(
            "utf-8", errors="ignore"
        )
    except (binascii.Error, ValueError):
        return False
    return "ENCRYPTED PRIVATE KEY" in decoded or "Proc-Type: 4,ENCRYPTED" in decoded


def is_env_source() -> bool:
    """Whether connections are managed through the ``CONNECTION_STRINGS`` env."""
    return bool(configured_connection_strings())


def _display_connection_string(connection_string: str) -> str:
    """Only the scheme and user of a connection string, e.g. ``postgresql://postgres:***``.

    Host, path and query are dropped rather than masked: the query is where
    keys, passphrases and truststores travel, and no name-based mask can be
    trusted to catch every spelling of them.
    """
    parsed = urlsplit(connection_string)
    if not parsed.scheme:
        return "***"
    if parsed.username:
        return f"{parsed.scheme}://{parsed.username}:***"
    return f"{parsed.scheme}://***"


def list_env_connections() -> list[str]:
    """The ``CONNECTION_STRINGS`` entries, reduced to their scheme and user."""
    return [_display_connection_string(cs) for cs in configured_connection_strings()]


# Credentials, stripped from every payload the UI receives. An edit form
# therefore opens with these blank, which is why the update path reads blank as
# "unchanged" rather than "clear it".
SECRET_FIELDS = frozenset(
    {
        "credentials_json",
        "password",
        "password_env",
        "private_key",
        "private_key_passphrase",
        "truststore_password",
    }
)

# Server-managed metadata persisted alongside a connection (for example the
# monotonic-unique scope revision used to fence stale empty-scope cleanups).
# Stripped from public API responses and never trusted from caller input.
INTERNAL_FIELDS = frozenset({"scope_version"})


def _database_already_connected(database_name: str) -> bool:
    """True if a UI-managed connection already exists for this database."""
    target = database_name.strip().casefold()
    return any(
        str(conn.get("database") or "").strip().casefold() == target
        for conn in list_connections()
    )


def _stored_connection(database_name: str) -> dict[str, Any] | None:
    """The stored connection for a catalog database, or ``None`` if there is none."""
    return next(
        (
            conn
            for conn in list_connections()
            if str(conn.get("database") or "").strip() == database_name
        ),
        None,
    )


# Settings an edit can change without the stored credential going anywhere new:
# the connection's identity and what it ingests (BigQuery's datasets, project and
# location choose what is read, not who receives the credential). Every other
# setting (host, port, account, TLS, truststore, and the user the credential
# belongs to) may change who or what receives it, so a stored credential is only
# reused while all of them are unchanged. Listing what is safe rather than what
# is dangerous means a connector added later fails closed instead of leaking the
# stored secret.
_NOT_DESTINATION = frozenset(
    {
        "database",
        "type",
        "schema",
        "schemas",
        "scope_version",
        "sso_federation",
        "datasets",
        "project",
        "location",
        *FILTER_KEYS,
    }
)

# What a connector does with a port (or HeavyDB's protocol) the connection leaves
# out, so a stored connection with none and a form that sends the default are the
# same.
_DEFAULT_PORTS = {
    "postgres": DEFAULT_POSTGRES_PORT,
    "postgresql": DEFAULT_POSTGRES_PORT,
    "mysql": DEFAULT_MYSQL_PORT,
    "mssql": DEFAULT_MSSQL_PORT,
    "sqlserver": DEFAULT_MSSQL_PORT,
    "oracle": DEFAULT_ORACLE_PORT,
    "heavydb": DEFAULT_HEAVYDB_PORT,
    "kyuubi": DEFAULT_KYUUBI_PORT,
    "trino": DEFAULT_TRINO_PORT,
    "clickhouse": DEFAULT_CLICKHOUSE_PORT,
    "fabric": DEFAULT_FABRIC_PORT,
}
# Likewise for settings the form always sends but an older stored row may lack.
_SETTING_DEFAULTS = {
    "token_auth": "true",
    "include_query_history": "false",
    "auth_mode": "service_account",
}
# The spellings the connectors read as a flag, for the settings that are one.
_BOOLEAN_SETTINGS = frozenset({"token_auth", "include_query_history"})
_BOOLEAN_WORDS = {
    "true": "true",
    "yes": "true",
    "1": "true",
    "false": "false",
    "no": "false",
    "0": "false",
}
# Connectors that read a pasted URL as a host: they drop the scheme, and every
# connector drops a trailing slash. ClickHouse keeps the scheme as its transport.
_SCHEME_STRIPPING_TYPES = frozenset({"databricks", "kyuubi", "trino", "fabric"})


# Connectors whose host can be a pasted endpoint (``host:port``, a URL) that the
# builder reads the port and scheme from.
_ENDPOINT_IN_HOST_TYPES = frozenset({"clickhouse", "fabric"})


def _host_has_endpoint(source: Mapping[str, Any]) -> bool:
    host = str(source.get("host") or "").strip().rstrip("/")
    return any(mark in host for mark in (":", ",", "/"))


def _setting(source: Mapping[str, Any], key: str) -> str:
    """A setting as the connector reads it: trimmed, a flag spelled one way, a
    pasted host reduced to the host, and a missing value replaced by the
    connector's default."""
    value = source.get(key)
    text = "" if value is None else str(value).strip()
    conn_type = str(source.get("type") or "").strip().lower()
    if not text:
        if key == "port":
            # A pasted endpoint carries its own port (and, for ClickHouse, its
            # scheme), so a blank port is not the connector's default there.
            if conn_type in _ENDPOINT_IN_HOST_TYPES and _host_has_endpoint(source):
                return ""
            return _DEFAULT_PORTS.get(conn_type, "")
        if key == "protocol" and conn_type == "heavydb":
            return DEFAULT_HEAVYDB_PROTOCOL
        return _SETTING_DEFAULTS.get(key, "")
    if conn_type in _SQL_SERVER_TYPES:
        if key == "host":
            return text.rstrip("/").lower()
        if key == "port" and text.isdecimal():
            return str(int(text))
    if key in _BOOLEAN_SETTINGS:
        return _BOOLEAN_WORDS.get(text.lower(), text)
    if key == "host":
        text = text.rstrip("/")
        if conn_type in _SCHEME_STRIPPING_TYPES and text.startswith(
            ("https://", "http://")
        ):
            text = text.split("://", 1)[1]
    return text


def _changed_settings(
    connection: Mapping[str, Any], stored: Mapping[str, Any]
) -> list[str]:
    """Names of the settings, other than credentials and scope, that differ.

    The union of both sides is compared, so a stored setting the request clears or
    omits is a change: the connector fills in a default for it, which can be a
    different account (a cleared ClickHouse user) or a weaker transport (a cleared
    protocol). A missing setting equals its default, surrounding whitespace is
    ignored, booleans compare by meaning and a host compares as the connector
    reads it; anything else, case included, must match exactly.
    """
    keys = {str(key) for key in (*connection, *stored)}
    keys |= {"port", "protocol", *_SETTING_DEFAULTS}
    keys -= SECRET_FIELDS | _NOT_DESTINATION
    return sorted(
        key for key in keys if _setting(connection, key) != _setting(stored, key)
    )


def _changed_destination(
    connection: Mapping[str, Any], stored: Mapping[str, Any]
) -> list[str]:
    """What differs from the stored connection that could change where a
    credential goes, by name.

    An ODBC connection names its server in free-form attributes, given as text
    or as a mapping, so its DSN, driver and attributes are compared as a whole.
    """
    if _is_odbc(connection):
        changed = []
        if _odbc_target(connection) != _odbc_target(stored):
            changed.append("DSN, driver or attributes")
        if _setting(connection, "user") != _setting(stored, "user"):
            changed.append("user")
        return changed
    return _changed_settings(connection, stored)


def _sql_server_endpoint(connection: dict[str, Any]) -> tuple[str, int, str, str, str]:
    """Validate the endpoint using the same URL and defaults as the driver."""
    url = build_connection_string(
        {**connection, "user": "user", "password": "password"}
    )
    parsed = urlsplit(url)
    if not parsed.hostname or not parsed.port:
        raise ValueError("Invalid SQL Server host or port")
    return parsed.hostname, parsed.port, parsed.path, parsed.query, parsed.fragment


def _is_sql_server(connection: dict[str, Any]) -> bool:
    return str(connection.get("type") or "").strip().lower() in _SQL_SERVER_TYPES


def _ensure_sql_server_catalog_absent(
    connection: dict[str, Any], database_name: str
) -> None:
    """Refuse creating a SQL Server connection over an existing catalog row."""
    if not _is_sql_server(connection):
        return
    existing = find_catalog_name_for_connection(database_name)
    if existing is not None:
        raise ValueError(
            f"A catalog database named {existing!r} already exists; "
            "remove or reset it before creating a SQL Server connection."
        )


def _validate_sql_server_endpoint(
    connection: dict[str, Any], stored: dict[str, Any]
) -> None:
    if not (_is_sql_server(connection) or _is_sql_server(stored)):
        return
    # Let missing or malformed destination fields surface their own ValueError
    # rather than masking them behind the endpoint-change message.
    incoming_destination = _sql_server_endpoint(connection)
    try:
        stored_destination = _sql_server_endpoint(stored)
    except ValueError as exc:
        raise ValueError(
            "The saved SQL Server endpoint is invalid. Recreate the connection."
        ) from exc
    if incoming_destination != stored_destination:
        # The catalog is keyed by database name. A different SQL Server
        # endpoint may have an unrelated database with that same name.
        raise ValueError("A SQL Server connection's host or port cannot be changed.")


def _with_stored_secrets(
    connection: dict[str, Any],
    stored: dict[str, Any],
) -> dict[str, Any]:
    """Fill blank credentials from the stored connection, while it still points
    at the same server.

    The UI never gets credentials back, so it cannot send them back either, and
    taking blank literally would silently wipe the credential of anyone who
    saved the form without retyping it. So blank means "unchanged" for edits
    that leave the connection's server settings and user alone (what it
    ingests, such as the schema allowlist and the table filters, is not one).

    Changing a server setting or the user (host, port, account, TLS, truststore,
    user, ...) is the deliberate exception: the credential has to be typed
    again. This is intended, even for fixing a typo in a hostname. Reusing a
    stored credential for a changed server would let a caller name a host it
    controls, leave the secret blank, and read it off the connection attempt,
    which the test route makes without saving anything. A request that would
    need a stored credential it did not retype is refused, naming the settings
    that changed.

    Which settings count is decided by ``_NOT_DESTINATION``: everything not on
    that list does, so a connector added later fails closed. A setting the
    request clears or leaves out is a change, unless the connector's default is
    what it was stored as (see ``_changed_settings``).
    """
    merged = dict(connection)
    changed = _changed_destination(merged, stored)
    fields = set(SECRET_FIELDS)
    kind = str(merged.get("type") or "").strip().lower()
    if kind == "snowflake":
        if str(merged.get("private_key") or "").strip():
            fields.discard("password")
            if not _private_key_is_encrypted(merged["private_key"]):
                fields.discard("private_key_passphrase")
        elif str(merged.get("password") or "").strip():
            fields -= {"private_key", "private_key_passphrase"}
    if changed:
        blank = sorted(
            field
            for field in fields
            if stored.get(field) and not str(merged.get(field) or "").strip()
        )
        if blank:
            labels = {
                "credentials_json": "service account JSON",
                "private_key": "private key",
                "private_key_passphrase": "private key passphrase",
                "truststore_password": "truststore password",
                "password_env": "password environment variable",
            }
            if kind == "databricks":
                labels["password"] = "access token"
            elif kind == "fabric":
                labels["password"] = "client secret"
            credentials = ", ".join(labels.get(field, field) for field in blank)
            if len(blank) > 1:
                raise ValueError(
                    f"The connection's {', '.join(changed)} changed. "
                    f"Re-enter these credentials: {credentials}."
                )
            raise ValueError(
                f"The connection's {', '.join(changed)} changed, so the stored "
                f"{credentials} is not reused. Enter it again."
            )
        return merged
    for field in fields:
        if not str(merged.get(field) or "").strip() and stored.get(field):
            merged[field] = stored[field]
    return merged


def _is_odbc(connection: Mapping[str, Any]) -> bool:
    return str(connection.get("type") or "").strip().lower() == "odbc"


def _odbc_target(connection: Mapping[str, Any]) -> tuple[Any, ...]:
    """What an ODBC connection connects to: its DSN, File DSN or driver, and
    the driver attributes, compared without regard to order or name case."""
    attributes = connection.get("attributes") or {}
    if isinstance(attributes, str):
        pairs = [
            line.partition("=")[::2] for line in attributes.splitlines() if line.strip()
        ]
    elif isinstance(attributes, Mapping):
        pairs = list(attributes.items())
    else:
        pairs = [("", repr(attributes))]
    return (
        *(
            str(connection.get(key) or "").strip()
            for key in ("dsn", "filedsn", "driver")
        ),
        sorted(
            (str(name).strip().casefold(), str(value).strip()) for name, value in pairs
        ),
    )


def _check_odbc_connects(connection: dict[str, Any]) -> None:
    """Connect once before an ODBC connection is saved.

    The connector settles the catalog when it connects, from what the driver
    reports, and refuses one it cannot use (several listed and none named, or
    one the driver will not switch to). Found here, that shows in the form;
    found at load time, the saved connection would fail on every use.
    """
    if _is_odbc(connection):
        create_connector(build_connection_string(connection)).close()


def _ingest_scope(connection: dict[str, Any]) -> list[str]:
    """Everything that decides *what* ingestion pulls in.

    The schema allowlist plus the table allow/deny regexes. All three change
    which relations land in the catalog, so an edit to any of them has to
    re-ingest — otherwise a newly excluded table stays in the catalog and
    retrieval keeps offering it, which is exactly what the operator used the
    pattern to prevent.

    A connector can add other fields through
    :meth:`~auto_ontology.connectors.base.SQLDatabase.ingest_scope_terms`;
    Oracle adds the connecting user when there is no allowlist.

    The allowlist is read the way the connector receives it, blank names
    dropped, so ``[" "]`` is no allowlist here either.
    """
    schemas = sorted(schema_filter(connection) or [])
    scope = schemas + [f"{key}={str(connection.get(key) or '')}" for key in FILTER_KEYS]
    # Read the type the way ``build_connection_string`` does: the create path
    # stores it as sent, so ``"Oracle"`` is a valid Oracle connection too.
    connector_class = CONNECTOR_REGISTRY.get(
        str(connection.get("type") or "").strip().lower()
    )
    if connector_class is not None:
        scope += connector_class.ingest_scope_terms(connection, schemas)
    return scope


def _ingest_trigger_payload(connection: Mapping[str, Any]) -> dict[str, str]:
    """Non-secret handoff payload for the ingestion service."""
    payload = {"database": str(connection.get("database") or "")}
    scope_version = str(connection.get("scope_version") or "").strip()
    if scope_version:
        payload["scope_version"] = scope_version
    return payload


def _refresh_connection_caches() -> None:
    """Rebuild everything holding a connector or a cached connection flag.

    Each refresh is best-effort, because callers run this *after* they have
    already persisted. Letting one raise would abandon the rest of the write:
    an update re-ingests only when the schema allowlist moved, so failing here
    would skip that ingest with the new allowlist already stored, and the retry
    would compare the new list against itself and skip it again — permanently.
    A stale cache, by contrast, costs one refresh.
    """
    # Imported here rather than at module scope: ``databricks_oauth`` reaches
    # back into the server package, so a top-level import is circular.
    from auto_ontology.connectors.databricks_oauth import (
        invalidate_sso_federation_cache,
    )

    caches = (
        ("connectors", invalidate_connectors_cache),
        ("chat workers", refresh_chat_workers),
        ("SSO federation", invalidate_sso_federation_cache),
    )
    for name, refresh in caches:
        try:
            refresh()
        except Exception:
            logger.exception("Failed to refresh the %s cache", name)


def test_connection(
    connection: dict[str, Any], *, replacing: str | None = None
) -> list[str]:
    """Validate credentials for the settings UI test action.

    Returns the connection's schemas when the connector supports enumerating
    them (including SQL Server); enumerating doubles as the
    connectivity check. Connectors without schema enumeration just ``ping()``
    and return ``[]``.

    When the form names a specific ``schema``, the test also confirms that schema
    exists — the UI then skips schema selection, so a typo would otherwise only
    surface much later as an ingest that silently finds nothing.

    ``replacing`` names the connection an edit is about to overwrite: the
    "already connected" guard would otherwise reject a connection for being
    itself, and blank credentials are filled from the stored ones so the test
    exercises exactly what the update would save. As in the update, that holds
    only while the server settings are unchanged (see ``_with_stored_secrets``):
    testing a different host needs the credential typed again, so a test cannot
    be used to send a stored credential to a server of the caller's choosing.
    """
    database_name = str(connection.get("database") or "").strip()
    if not database_name:
        raise ValueError("Database name is required")

    if replacing is None:
        if _database_already_connected(database_name):
            raise ValueError(
                f"A connection for database {database_name!r} already exists"
            )
        _ensure_sql_server_catalog_absent(connection, database_name)
    else:
        stored = _stored_connection(replacing)
        if stored is None:
            raise LookupError(f"No connection found for database {replacing!r}")
        if database_name != replacing:
            raise ValueError("A connection's database name cannot be changed")
        stored_type = str(stored.get("type") or "").strip()
        incoming_type = str(connection.get("type") or "").strip()
        if incoming_type and stored_type and incoming_type != stored_type:
            raise ValueError("A connection's type cannot be changed")
        connection = {**connection, "type": stored_type or incoming_type}
        _validate_sql_server_endpoint(connection, stored)
        connection = _with_stored_secrets(
            connection,
            stored,
        )

    requested_schema = str(connection.get("schema") or "").strip()

    # Surface a bad allow/deny pattern here, while the operator is still looking
    # at the form. Left to ingestion it would be logged and skipped, and the
    # tables they meant to exclude would be ingested anyway.
    from_connection(connection)
    _validate_required_fields(connection)

    connection_string = build_connection_string(connection)
    connector = create_connector(connection_string)
    try:
        # ``get_schemas`` runs a real query, so it validates connectivity and
        # credentials just like ``ping`` while also returning the schema list.
        get_schemas = getattr(connector, "get_schemas", None)
        if get_schemas is None:
            connector.ping()
            return []

        schemas = list(get_schemas())
        if requested_schema and not any(
            str(name).strip().casefold() == requested_schema.casefold()
            for name in schemas
        ):
            raise ValueError(
                f"Schema {requested_schema!r} was not found in {database_name!r}."
            )
        return schemas
    finally:
        connector.close()


def _validate_required_fields(connection: dict[str, Any]) -> None:
    """Reject invalid connection settings before testing or persisting."""
    conn_type = str(connection.get("type") or "").strip().lower()
    if conn_type == "fabric":
        build_connection_string(connection)
    elif conn_type == "oracle":
        validate_oracle_schemas(schema_filter(connection))
    elif conn_type == "odbc":
        # The connector checks this again at connect time; checking at save
        # keeps an unapproved driver, File DSN or DSN override out of the
        # catalog altogether.
        from auto_ontology.connectors.odbc import validate_connection_string

        validate_connection_string(build_connection_string(connection))


def create_connection(
    *,
    connection: dict[str, Any],
) -> dict[str, Any]:
    """Create a UI-managed connection stored on the catalog database row."""

    # ``schema`` is the form's shorthand for a single-schema allowlist; the caller
    # turns it into ``schemas``. Storing the raw field too would leave two sources of
    # truth for what gets ingested, so drop it. Internal fields are server-owned.
    connection = {
        key: value
        for key, value in connection.items()
        if key != "schema" and key not in INTERNAL_FIELDS
    }

    database_name = str(connection.get("database") or "").strip()
    if not database_name:
        raise ValueError("Database name is required")
    connection["database"] = database_name
    if connection.get("type") is not None:
        connection["type"] = str(connection["type"]).strip()

    # Raises InvalidTableFilterError (a ValueError) -> 422, rather than storing
    # a pattern that can never be honoured.
    from_connection(connection)
    _validate_required_fields(connection)

    with hold_scope(database_name):
        if _database_already_connected(database_name):
            raise ValueError(
                f"A connection for database {database_name!r} already exists"
            )
        _ensure_sql_server_catalog_absent(connection, database_name)
        _check_odbc_connects(connection)
        connection["scope_version"] = uuid.uuid4().hex

        # With Vault configured, store credentials in Vault and keep them off the
        # catalog row; otherwise fall back to persisting the JSON on the row.
        vault_configured = is_vault_configured()
        if vault_configured:
            write_secret(database_name, connection)
        insert_connection(
            connection=json.dumps(connection) if not vault_configured else "",
            database_name=database_name,
        )

    _refresh_connection_caches()

    trigger_ingest(_ingest_trigger_payload(connection))

    return connection


def update_connection(
    *,
    database_name: str,
    connection: dict[str, Any],
) -> dict[str, Any]:
    """Rewrite an existing connection's settings, keeping its identity.

    The catalog row is keyed by database name, and its graph was built by the
    saved connector. SQL Server connections are also bound to the saved
    endpoint, since another instance can have a database with the same name.
    Credentials can be rotated in place. Changes to the ingestion scope, such
    as a schema allowlist edit, trigger re-ingestion.
    """
    # Same shorthand the create path drops: `schema` is the single-schema form
    # of `schemas`, and storing both leaves two sources of truth.
    connection = {
        key: value
        for key, value in connection.items()
        if key != "schema" and key not in INTERNAL_FIELDS
    }

    with hold_scope(database_name):
        stored = _stored_connection(database_name)
        if stored is None:
            raise LookupError(f"No connection found for database {database_name!r}")

        incoming_database = str(connection.get("database") or "").strip()
        if incoming_database and incoming_database != database_name:
            raise ValueError("A connection's database name cannot be changed")

        stored_type = str(stored.get("type") or "").strip()
        incoming_type = str(connection.get("type") or "").strip()
        if incoming_type and stored_type and incoming_type != stored_type:
            raise ValueError("A connection's type cannot be changed")

        connection_type = stored_type or incoming_type
        connection = {**connection, "type": connection_type, "database": database_name}
        _validate_sql_server_endpoint(connection, stored)
        updated = _with_stored_secrets(
            connection,
            stored,
        )
        if (
            _is_sql_server(connection)
            and "schemas" not in connection
            and "schemas" in stored
        ):
            # Preserve the allowlist for partial API edits. The schema picker
            # sends an explicit empty list when the last selection is cleared.
            updated["schemas"] = stored["schemas"]
        _validate_required_fields(updated)
        _check_odbc_connects(updated)

        scope_changed = _ingest_scope(updated) != _ingest_scope(stored)
        principal_or_target_changed = bool(_changed_destination(updated, stored))
        if (
            scope_changed
            or principal_or_target_changed
            or not stored.get("scope_version")
        ):
            updated["scope_version"] = uuid.uuid4().hex
        else:
            updated["scope_version"] = stored["scope_version"]

        if is_vault_configured():
            write_secret(database_name, updated)
            # Blank out any credentials the row still carries from before Vault was
            # configured, so there is only ever one copy of them.
            insert_connection(connection="", database_name=database_name)
        else:
            insert_connection(
                connection=json.dumps(updated),
                database_name=database_name,
            )

    _refresh_connection_caches()

    if scope_changed:
        trigger_ingest(_ingest_trigger_payload(updated))

    return updated


def set_sso_federation(*, database_name: str, enabled: bool) -> dict[str, Any]:
    """Toggle "authenticate as signed-in user" on an existing connection.

    Deliberately narrow: it rewrites only the ``sso_federation`` flag on the
    stored connection, so callers never have to re-send credentials to change
    it. Ingestion is unaffected — it always uses the stored access token — so
    no re-ingest is triggered.
    """
    with hold_scope(database_name):
        connection = _stored_connection(database_name)
        if connection is None:
            raise ValueError(f"No connection found for database {database_name!r}")

        updated = {**connection, "sso_federation": enabled}

        if is_vault_configured():
            write_secret(database_name, updated)
        else:
            insert_connection(
                connection=json.dumps(updated),
                database_name=database_name,
            )

    # Connectors cache the credential, chat workers hold connectors, and the
    # chat endpoint caches this very flag, so all three have to be rebuilt for
    # the change to take effect on the next question rather than after a TTL.
    _refresh_connection_caches()

    return {"database_name": database_name, "sso_federation": enabled}


def delete_connection(database_name: str) -> dict[str, str] | None:
    """Delete a UI-managed connection and tear down its ingested database graph.

    ``None`` when no connection carries that name, which the route turns into a
    404.

    Removing the record is done here rather than delegated to the ingestion
    service: a connection is a catalog row carrying connection metadata, and
    clearing that is a write this process can do. Delegating it meant a delete
    silently did nothing whenever the service was unreachable — and still
    answered 200, because the call to it is best-effort.

    Deleting the ingested graph stays the service's job and stays best-effort.
    It is the slow half, and failing it leaves stale data rather than a
    connection that comes back from the dead.
    """
    with hold_scope(database_name):
        if _stored_connection(database_name) is None:
            return None

        # Vault first: `list_connections` prefers a secret over the row, so failing
        # after the row is cleared would resurrect the connection, while failing
        # after the secret is gone cannot.
        if is_vault_configured():
            delete_secrets(database_name)

        clear_connection(database_name=database_name)

    _refresh_connection_caches()

    trigger_reset(database_name)

    return {"database_name": database_name}
