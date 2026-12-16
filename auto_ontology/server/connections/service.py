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
from typing import Any
from urllib.parse import urlsplit

from auto_ontology.connectors.connection_string_factory import build_connection_string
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
    insert_connection,
    list_connections,
)
from auto_ontology.dal.conversation_uploads import find_database_name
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


def _credential_destination(
    connection: dict[str, Any],
) -> str | tuple[str | None, int | None, str, str, str]:
    """Build a comparable destination using the same routing rules as the driver URL."""
    # Substitute placeholders before construction so URL defaults (including
    # ports and engine aliases) apply without any stored credentials. User,
    # warehouse, and ingestion scope may change without rerouting authentication.
    fields = {
        key: value
        for key, value in connection.items()
        if key not in SECRET_FIELDS and key != "access_token_override"
    }
    fields.update(
        user="user",
        password="password",
        credentials_json="{}",
        warehouse="warehouse",
        schema="",
        datasets=[],
        location="",
    )
    if str(fields.get("type") or "").strip().lower() == "bigquery":
        # Legacy rows used the database name as the billing project.
        fields["project"] = str(fields.get("project") or "").strip() or fields.get(
            "database"
        )
    url = build_connection_string(fields)
    if url.startswith("mssql://"):
        parsed = urlsplit(url)
        return parsed.hostname, parsed.port, parsed.path, parsed.query, parsed.fragment
    return url


def _same_credential_destination(
    connection: dict[str, Any], stored: dict[str, Any]
) -> bool:
    try:
        return _credential_destination(connection) == _credential_destination(stored)
    except ValueError:
        # An incomplete or unsupported connection cannot authorize reuse.
        return False


def _is_sql_server(connection: dict[str, Any]) -> bool:
    return str(connection.get("type") or "").strip().lower() in _SQL_SERVER_TYPES


def _ensure_sql_server_catalog_absent(
    connection: dict[str, Any], database_name: str
) -> None:
    """Refuse creating a SQL Server connection over an existing catalog row."""
    if not _is_sql_server(connection):
        return
    existing = find_database_name(database_name)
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
    incoming_destination = _credential_destination(connection)
    try:
        stored_destination = _credential_destination(stored)
    except ValueError:
        stored_destination = None
    if incoming_destination != stored_destination:
        # The catalog is keyed by database name. A different SQL Server
        # endpoint may have an unrelated database with that same name.
        raise ValueError("A SQL Server connection's host or port cannot be changed.")


def _with_stored_secrets(
    connection: dict[str, Any],
    stored: dict[str, Any],
    *,
    bind_to_destination: bool = False,
    require_all_credentials: bool = False,
) -> dict[str, Any]:
    """Fill blank credentials from the stored connection.

    The UI never gets credentials back. With destination binding, only the
    saved connector and destination can reuse those credentials.
    """
    missing = {
        field: stored[field]
        for field in SECRET_FIELDS
        if not str(connection.get(field) or "").strip() and stored.get(field)
    }
    if (
        str(connection.get("type") or "").strip().lower() == "snowflake"
        and str(connection.get("private_key") or "").strip()
    ):
        # A supplied key selects key-pair auth, which does not use the saved
        # password. Requiring it would block a valid key-pair connection test.
        missing.pop("password", None)
    if not missing:
        return connection
    if not bind_to_destination or _same_credential_destination(connection, stored):
        return {**connection, **missing}

    if require_all_credentials:
        connection_type = str(connection.get("type") or "").strip().lower()
        if connection_type == "snowflake":
            if str(connection.get("private_key") or "").strip() or (
                stored.get("private_key")
                and not str(connection.get("password") or "").strip()
            ):
                required_fields = {"private_key"}
                if _private_key_is_encrypted(connection.get("private_key")):
                    required_fields.add("private_key_passphrase")
            else:
                required_fields = {"password"}
        elif connection_type == "bigquery":
            required_fields = {"credentials_json"}
        else:
            required_fields = {"password"}
            if connection_type == "kyuubi" and (
                str(connection.get("truststore") or "").strip()
                or str(connection.get("truststore_file") or "").strip()
            ):
                required_fields.add("truststore_password")

        if required_fields.intersection(missing):
            raise ValueError(
                "Re-enter the password or other credentials when changing the "
                "connection type or destination."
            )
    if "password" in missing:
        raise ValueError(
            "Re-enter the password when changing the connection type or destination."
        )
    return connection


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
    them (currently Databricks and Snowflake); enumerating doubles as the
    connectivity check. Connectors without schema enumeration just ``ping()``
    and return ``[]``.

    When the form names a specific ``schema``, the test also confirms that schema
    exists — the UI then skips schema selection, so a typo would otherwise only
    surface much later as an ingest that silently finds nothing.

    ``replacing`` names the connection an edit is about to overwrite: the
    "already connected" guard would otherwise reject a connection for being
    itself. Blank credentials can reuse the stored ones when the connector and
    destination match the saved connection.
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
            bind_to_destination=True,
            require_all_credentials=True,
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


def create_connection(
    *,
    connection: dict[str, Any],
) -> dict[str, Any]:
    """Create a UI-managed connection stored on the catalog database row."""

    # ``schema`` is the form's shorthand for a single-schema allowlist; the caller
    # turns it into ``schemas``. Storing the raw field too would leave two sources of
    # truth for what gets ingested, so drop it.
    connection = {key: value for key, value in connection.items() if key != "schema"}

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

    trigger_ingest(connection)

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
    connection = {key: value for key, value in connection.items() if key != "schema"}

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
            bind_to_destination=True,
            require_all_credentials=True,
        )
        if (
            _is_sql_server(connection)
            and "schemas" not in connection
            and "schemas" in stored
        ):
            # The SQL Server edit form does not expose schema selection. Treat an
            # omitted field as unchanged; API callers can clear the allowlist with
            # an explicit empty list.
            updated["schemas"] = stored["schemas"]
        _validate_required_fields(updated)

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

    if _ingest_scope(updated) != _ingest_scope(stored):
        trigger_ingest(updated)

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
