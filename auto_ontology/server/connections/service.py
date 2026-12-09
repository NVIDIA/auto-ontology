# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connection lifecycle: test, persist credentials, and link catalog databases."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from functools import partial
from typing import Any
from urllib.parse import urlsplit

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.file_database import (
    SharedFile,
    is_file_database,
)
from auto_ontology.catalog.table_filter import FILTER_KEYS, from_connection
from auto_ontology.connectors.registry import (
    CONNECTOR_REGISTRY,
    schema_filter,
    configured_connection_strings,
    create_connector,
    invalidate_connectors_cache,
)
from auto_ontology.connectors.vault import (
    is_vault_configured,
    read_secret,
    write_secret,
)
from auto_ontology.server.connections.upload_files import file_save_lock
from auto_ontology.server.ingestion.proxy import trigger_ingest, trigger_reset
from auto_ontology.server.chat.worker import refresh_chat_workers
from auto_ontology.dal.reset import finish_pending_vault_delete
from auto_ontology.dal.connections import (
    clear_connection,
    connection_for_removal,
    connection_removal_state,
    insert_connection,
    list_connections,
)

logger = logging.getLogger(__name__)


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
    return any(
        str(conn.get("database") or "").strip().lower() == database_name.strip().lower()
        for conn in list_connections()
    )


def _catalog_connection(connection: dict[str, Any], vault_configured: bool) -> str:
    if not is_file_database(connection.get("type")):
        return "" if vault_configured else json.dumps(connection)
    # Managed files have no credentials. Their reference and ingestion scope
    # are committed together in the catalog, including on Vault deployments.
    fields = ("type", "database", "file_path", *FILTER_KEYS)
    return json.dumps({key: connection[key] for key in fields if key in connection})


def _save_settings(
    database_name: str,
    settings: dict[str, Any],
    *,
    previous: dict[str, Any] | None = None,
    shared: SharedFile | None = None,
) -> dict[str, Any]:
    vault = is_vault_configured()
    credentials = (
        partial(write_secret, database_name, settings)
        if vault and not is_file_database(settings.get("type"))
        else None
    )
    credentials_only = (
        previous is not None
        and not is_file_database(settings.get("type"))
        and _ingest_scope(settings) == _ingest_scope(previous)
        and all(
            settings.get(key) == previous.get(key)
            for key in (settings.keys() | previous.keys())
            - SECRET_FIELDS
            - {"user", "sso_federation"}
        )
    )
    return insert_connection(
        connection=_catalog_connection(settings, vault),
        database_name=database_name,
        write_credentials=credentials,
        create_only=previous is None,
        expected_connection=previous,
        file_digest=shared.revision_digest() if shared else None,
        credentials_only=credentials_only,
    )


def _validated_file(
    connection: dict[str, Any],
) -> tuple[dict[str, Any], SharedFile | None]:
    """Read the catalog using the same driver and identity as ingestion."""
    with create_connector(build_connection_string(connection)) as connector:
        # SQLite can open a non-database file and even run SELECT 1 on it.
        # Reading the catalog actually exercises the file format.
        connector.get_tables()
        name = connector.database_name
        kind = connector.dialect
    if not name.strip() or name != name.strip():
        raise ValueError(
            "Rename the file so its database name has no leading or trailing whitespace."
        )
    if connection.get("database") and connection["database"] != name:
        raise ValueError(f"The database file belongs to {name!r}.")
    return {**connection, "type": kind, "database": name}, connector.shared_file


def validate_file_connection(connection: dict[str, Any]) -> dict[str, Any]:
    settings, _ = _validated_file(connection)
    return settings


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
    if is_file_database(connection.get("type")):
        scope.append(f"file_path={connection.get('file_path')}")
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
    if replacing is not None:
        stored = _stored_connection(replacing)
        if stored is None:
            raise LookupError(f"No connection found for database {replacing!r}")
        stored_type = str(stored.get("type") or "").strip()
        incoming_type = str(connection.get("type") or "").strip()
        if (
            incoming_type
            and stored_type
            and incoming_type.lower() != stored_type.lower()
        ):
            raise ValueError("A connection's type cannot be changed")
        connection = _with_stored_secrets(
            {**connection, "type": stored_type or incoming_type}, stored
        )

    file_database = is_file_database(connection.get("type"))
    if file_database:
        connection = validate_file_connection(connection)
    database_name = str(connection.get("database") or "").strip()
    if not database_name:
        raise ValueError("Database name is required")
    if replacing is not None and database_name != replacing:
        raise ValueError("A connection's database name cannot be changed")
    if replacing is None and _database_already_connected(database_name):
        raise ValueError(f"A connection for database {database_name!r} already exists")

    requested_schema = str(connection.get("schema") or "").strip()

    # Surface a bad allow/deny pattern here, while the operator is still looking
    # at the form. Left to ingestion it would be logged and skipped, and the
    # tables they meant to exclude would be ingested anyway.
    from_connection(connection)

    if file_database:
        return []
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
    """Reject invalid Fabric settings before they can break the registry load."""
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

    with file_save_lock(connection):
        shared = None
        if is_file_database(connection.get("type")):
            connection, shared = _validated_file(connection)
        database_name = str(connection.get("database") or "")
        if not database_name:
            raise ValueError("Database name is required")

        # Raises InvalidTableFilterError (a ValueError) -> 422, rather than storing
        # a pattern that can never be honoured.
        from_connection(connection)
        _validate_required_fields(connection)

        if _database_already_connected(database_name):
            raise ValueError(
                f"A connection for database {database_name!r} already exists"
            )

        _save_settings(database_name, connection, shared=shared)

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
    not an edit. Everything else, credentials included, can change.

    Re-ingest when the source or its scope changes, or when an earlier
    attempt to ingest this file revision has not finished.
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
    if incoming_type and stored_type and incoming_type.lower() != stored_type.lower():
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
    with file_save_lock(updated):
        shared = None
        if is_file_database(updated["type"]):
            updated, shared = _validated_file(updated)
            from_connection(updated)

        row = _save_settings(database_name, updated, previous=stored, shared=shared)

    _refresh_connection_caches()

    if _ingest_scope(updated) != _ingest_scope(stored) or (
        is_file_database(updated["type"])
        and row["file_revision"] != row["ingested_file_revision"]
    ):
        trigger_ingest(updated)

    return updated


class FileFederationUnsupported(ValueError):
    """A managed file has no identity provider or federation setting."""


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
    if is_file_database(connection.get("type")):
        raise FileFederationUnsupported(
            "File connections do not support SSO federation."
        )

    updated = {**connection, "sso_federation": enabled}

    _save_settings(database_name, updated, previous=connection)

    # Connectors cache the credential, chat workers hold connectors, and the
    # chat endpoint caches this very flag, so all three have to be rebuilt for
    # the change to take effect on the next question rather than after a TTL.
    _refresh_connection_caches()

    return {"database_name": database_name, "sso_federation": enabled}


def delete_connection(
    database_name: str,
    *,
    authorize_file: Callable[[], None] | None = None,
    expected_version: str | None = None,
) -> dict[str, str | bool] | None:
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
    with connection_for_removal(
        database_name,
        authorize_catalog_fallback=authorize_file,
        expected_version=expected_version,
    ) as stored:
        if stored is None:
            state = connection_removal_state(database_name)
            if state in ("detached", "credential_cleanup_pending"):
                if authorize_file is not None:
                    authorize_file()
                return {
                    "database_name": database_name,
                    "credential_cleanup_pending": state == "credential_cleanup_pending",
                }
            return None
        managed = is_file_database(stored.get("type"))
        if managed and authorize_file is not None:
            authorize_file()
        delete_vault = is_vault_configured()
        if managed and delete_vault:
            # New file connections have no stored credential, but a legacy one
            # can still exist under this name. Named Vault deletion is idempotent.
            try:
                delete_vault = bool(read_secret(database_name, strict=True))
            except Exception:
                logger.warning(
                    "Could not check the prior Vault credential for %s; scheduling removal",
                    database_name,
                    exc_info=True,
                )
        clear_connection(database_name=database_name, delete_vault_secret=delete_vault)

    if delete_vault:
        try:
            finish_pending_vault_delete(database_name)
        except Exception:
            # The committed removal is hidden from connection readers. Both
            # scheduled teardown and reusing the name retry the remote deletion.
            logger.exception("Vault credential removal pending for %s", database_name)
    _refresh_connection_caches()

    trigger_reset(database_name)

    return {
        "database_name": database_name,
        # The final erase remains part of the background job even when Vault
        # acknowledged the initial attempt. The status route reads its progress.
        "credential_cleanup_pending": delete_vault,
    }
