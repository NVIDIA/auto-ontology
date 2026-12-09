# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connection lifecycle: test, persist credentials, and link catalog databases."""

from __future__ import annotations

import json
import logging
from typing import Any

from auto_ontology.connectors.connection_string_factory import (
    _fabric_endpoint,
    build_connection_string,
)
from auto_ontology.catalog.table_filter import FILTER_KEYS, from_connection
from auto_ontology.connectors.registry import (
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
    lock_connection_database,
)
from auto_ontology.dal.reset import delete_all_data
from auto_ontology.dal.session import write_transaction

logger = logging.getLogger(__name__)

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
    return any(
        str(conn.get("database") or "").strip().lower() == database_name.lower()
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


def _with_stored_secrets(
    connection: dict[str, Any], stored: dict[str, Any]
) -> dict[str, Any]:
    """Fill blank credentials from the stored connection.

    The UI never gets credentials back, so it cannot send them back either.
    Taking blank literally would mean re-typing an access token just to correct
    a hostname, and would silently wipe the credential of anyone who didn't.
    """
    merged = dict(connection)
    for field in SECRET_FIELDS:
        if not str(merged.get(field) or "").strip() and stored.get(field):
            merged[field] = stored[field]
    return merged


def _validate_fabric_destination(
    connection: dict[str, Any], stored: dict[str, Any]
) -> None:
    """Keep a saved Fabric catalog and its credentials bound to its endpoint."""
    stored_type = str(stored.get("type") or "").strip().lower()
    incoming_type = str(connection.get("type") or "").strip().lower()
    if "fabric" not in (stored_type, incoming_type):
        return
    if incoming_type != stored_type:
        raise ValueError("A connection's type cannot be changed")
    previous_host, previous_port = _fabric_endpoint(stored)
    incoming_host, incoming_port = _fabric_endpoint(connection)
    if (previous_host.lower(), previous_port) != (
        incoming_host.lower(),
        incoming_port,
    ):
        raise ValueError(
            "A Fabric connection's host or port cannot be changed; "
            "remove the old connection and its catalog before adding a new destination"
        )


def _ingest_scope(connection: dict[str, Any]) -> list[str]:
    """Everything that decides *what* ingestion pulls in.

    The schema allowlist plus the table allow/deny regexes. All three change
    which relations land in the catalog, so an edit to any of them has to
    re-ingest — otherwise a newly excluded table stays in the catalog and
    retrieval keeps offering it, which is exactly what the operator used the
    pattern to prevent.
    """
    schemas = sorted(str(schema) for schema in (connection.get("schemas") or []))
    scope = schemas + [f"{key}={str(connection.get(key) or '')}" for key in FILTER_KEYS]
    if str(connection.get("type") or "").strip().lower() == "fabric":
        # Enabling history on a saved connection must start collection, too.
        history = str(connection.get("include_query_history")).strip().lower() in (
            "1",
            "true",
            "yes",
        )
        scope.append(f"include_query_history={history}")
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
    itself, and blank credentials are filled from the stored ones so the test
    exercises exactly what the update would save.
    """
    database_name = str(connection.get("database") or "").strip()
    if not database_name:
        raise ValueError("Database name is required")

    if replacing is None:
        if _database_already_connected(database_name):
            raise ValueError(
                f"A connection for database {database_name!r} already exists"
            )
    else:
        stored = _stored_connection(replacing)
        if stored is None:
            raise LookupError(f"No connection found for database {replacing!r}")
        if database_name != replacing:
            raise ValueError("A connection's database name cannot be changed")
        _validate_fabric_destination(connection, stored)
        connection = _with_stored_secrets(connection, stored)

    requested_schema = str(connection.get("schema") or "").strip()

    # Surface a bad allow/deny pattern here, while the operator is still looking
    # at the form. Left to ingestion it would be logged and skipped, and the
    # tables they meant to exclude would be ingested anyway.
    from_connection(connection)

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
    """Refuse to save a Fabric record its connection string cannot be built from.

    Saved connections are loaded as one list, and a record the factory rejects
    fails that whole load, so the registry falls back to environment settings
    and drops every other saved connection. Checking at save time turns that
    into a 422 on the form instead. Raises ValueError for a missing field.
    """
    if str(connection.get("type") or "").strip().lower() == "fabric":
        build_connection_string(connection)


def create_connection(
    *,
    connection: dict[str, Any],
) -> dict[str, Any]:
    """Create a UI-managed connection stored on the catalog database row."""

    # ``schema`` is the form's shorthand for a single-schema allowlist; the caller
    # turns it into ``schemas``. Storing the raw field too would leave two sources of
    # truth for what gets ingested, so drop it.
    connection = {key: value for key, value in connection.items() if key != "schema"}

    database_name = str(connection.get("database"))
    if not database_name:
        raise ValueError("Database name is required")

    # Raises InvalidTableFilterError (a ValueError) -> 422, rather than storing
    # a pattern that can never be honoured.
    from_connection(connection)
    _validate_required_fields(connection)

    if _database_already_connected(database_name):
        raise ValueError(f"A connection for database {database_name!r} already exists")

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

    ``database`` and ``type`` are the connection's identity — the catalog row is
    keyed by the name, and its ingested graph was built by that connector — so
    pointing the record at a different database or driver is a new connection,
    not an edit. Credentials and ingestion options can change.

    Re-ingest when the ingestion scope changes. Fabric also keeps its endpoint
    fixed: another workspace can expose a different database under the same name.
    """
    # Same shorthand the create path drops: `schema` is the single-schema form
    # of `schemas`, and storing both leaves two sources of truth.
    connection = {key: value for key, value in connection.items() if key != "schema"}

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

    updated = _with_stored_secrets(
        {
            **connection,
            "type": stored_type or incoming_type,
            "database": database_name,
        },
        stored,
    )
    _validate_required_fields(updated)
    _validate_fabric_destination(updated, stored)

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

    Fabric instead finishes cleanup synchronously while holding its catalog
    registration lock, so a delayed reset cannot remove a replacement.
    """
    stored = _stored_connection(database_name)
    if stored is None:
        return None

    if str(stored.get("type") or "").strip().lower() == "fabric":
        # Keep the registration visible to other sessions until both the row
        # and vector cleanup finish. The row lock also blocks an upsert that
        # raced the connected-name check. Never enqueue a name-only reset that
        # could later delete a successor. A failure rolls back the catalog;
        # vectors are non-transactional, so retry cleanup before reusing it.
        with write_transaction():
            if not lock_connection_database(database_name):
                return None
            if _stored_connection(database_name) != stored:
                raise ValueError("Connection changed during deletion; reload and retry")
            delete_all_data(database_name=database_name)
            if is_vault_configured():
                delete_secrets(database_name)
        _refresh_connection_caches()
        return {"database_name": database_name}

    # Vault first: `list_connections` prefers a secret over the row, so failing
    # after the row is cleared would resurrect the connection, while failing
    # after the secret is gone cannot.
    if is_vault_configured():
        delete_secrets(database_name)

    clear_connection(database_name=database_name)

    _refresh_connection_caches()

    trigger_reset(database_name)

    return {"database_name": database_name}
