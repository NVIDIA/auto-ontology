# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connection lifecycle: test, persist credentials, and link catalog databases."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from auto_ontology.connectors.connection_string_factory import (
    DEFAULT_CLICKHOUSE_PORT,
    DEFAULT_FABRIC_PORT,
    DEFAULT_HEAVYDB_PORT,
    DEFAULT_HEAVYDB_PROTOCOL,
    DEFAULT_KYUUBI_PORT,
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
    has_secret,
    is_vault_configured,
    read_secret_strict,
    write_secret,
)
from auto_ontology.server.ingestion.proxy import trigger_ingest, trigger_reset
from auto_ontology.server.chat.worker import refresh_chat_workers
from auto_ontology.dal.scope_lock import hold_connection_writer
from auto_ontology.dal.connections import (
    ConnectionRecordState,
    canonical_database_name,
    clear_connection,
    connection_exists,
    database_name_key,
    find_connection_records,
    insert_connection,
    select_connection_record,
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
    """True if a UI-managed connection already exists for this database.

    Only same-name records are read: an unrelated Vault failure must not
    block creating a connection, but a same-name record that cannot be
    read refuses, since overwriting it could destroy a live secret. A
    same-name row with no connection and no secret (a delete whose reset
    has not run) does not block.
    """
    return any(
        record.state is not ConnectionRecordState.EMPTY_ROW
        for record in find_connection_records(database_name)
    )


def _refuse_split_identity(record: Any, database_name: str) -> None:
    """Refuse a variant row plus a canonical-name orphan secret.

    The addressed name carries two identities; acting on the variant
    row would write/delete the wrong one. Addressing the exact
    stored spelling is the escape hatch: it acts on that identity
    only, and the orphan can then be removed by its own name.
    """
    canonical_name = canonical_database_name(database_name)
    if (
        record is not None
        and record.name != canonical_name
        and database_name != record.name
        and is_vault_configured()
        and has_secret(canonical_name)
    ):
        raise ValueError(
            f"Database name {canonical_name!r} is ambiguous: connection "
            f"{record.name!r} and a stored secret under {canonical_name!r} "
            "both carry it; remove one identity first"
        )


def _stored_connection(database_name: str) -> dict[str, Any] | None:
    """The stored connection for a catalog database, or ``None`` if there is none.

    Only this name's records are read, strictly: an unrelated Vault
    failure cannot block managing a healthy connection, and this
    record's own failure raises instead of reviving a stale catalog
    copy or hiding it. Matching is canonical (trimmed,
    case-insensitive), so a legacy padded row stays readable and
    editable under its canonical name; the returned ``database`` is
    the actual stored identity, which update/toggle commit under.
    A stored payload naming a genuinely different database must not
    be acted on under this name.
    """
    records = find_connection_records(database_name)
    record = select_connection_record(records, database_name)
    _refuse_split_identity(record, database_name)
    if record is None:
        return None
    if record.state in (
        ConnectionRecordState.UNREADABLE,
        ConnectionRecordState.CORRUPT,
    ):
        raise ConnectionError(
            f"Connection {database_name!r} could not be read from the store"
        )
    if record.connection is None:
        return None
    if database_name_key(record.connection.get("database")) != database_name_key(
        database_name
    ):
        return None
    return {**record.connection, "database": record.name}


def _catalog_payload_present(database_name: str) -> str | None:
    """Exact catalog row state: ``"present"``, ``"blank"``, ``"absent"``.

    ``None`` when the re-read itself fails: outcome unknown. Row
    absent is distinct from row blank: a secret with no catalog
    row is not enumerated, so claiming success would hide an
    invisible connection. This is
    the reconcile read for ack-loss -- an exception from a remote
    write means the outcome is unknown, never that it did not
    apply, so no compensation or success/failure report may be
    decided until authoritative state is read back. The writer
    lock held by every caller makes the readback atomic against
    same-name writers.
    """
    try:
        records = find_connection_records(database_name)
    except Exception:
        return None
    for record in records:
        if record.name == database_name:
            return "present" if record.stored_payload else "blank"
    return "absent"


def _commit_connection(database_name: str, updated: dict[str, Any]) -> bool:
    """Persist *updated*, returning whether any legacy catalog copy is gone.

    With Vault, the write order follows which copy is redundant, so no
    intermediate state leaves an obsolete-but-readable catalog copy: a
    genuine Vault miss (or the forgiving list reader on a lookup error)
    must never revive the old flag and credentials behind a committed
    change.

    A secret already exists, so the catalog copy is redundant: blank it
    first (update-only, never an upsert, so it cannot resurrect a
    deleted row). Blanking failure, or a row that is already gone,
    aborts before anything commits. A Vault write failure after that
    leaves the old secret authoritative and the catalog blank: the
    consistent old state.

    No secret yet, so the catalog copy is the sole copy (a legacy
    connection migrating to Vault): write Vault first, then blank. If
    blanking fails, roll back by deleting the just-written secret and
    raise, leaving the old copy authoritative and nothing committed;
    only if that rollback also fails is the committed change reported
    with ``legacy_copy_cleared`` false, as before.

    Every failure here is reconciled by authoritative re-read before
    deciding: an exception means outcome unknown, not "not applied".
    Blanking that committed but lost its acknowledgment must not
    trigger compensation deleting the only remaining copy, and a
    rollback delete that applied but lost its acknowledgment must
    not be reported as a committed change.
    """
    if not is_vault_configured():
        insert_connection(
            connection=json.dumps(updated),
            database_name=database_name,
        )
        return True
    if has_secret(database_name):
        if not clear_connection(database_name=database_name):
            raise ConnectionError(
                f"Connection {database_name!r} changed underneath this "
                "write; nothing was saved, retry"
            )
        try:
            write_secret(database_name, updated)
        except Exception:
            # Ack-loss reconcile by content: if the new secret
            # landed, this is a commit -- reporting failure would
            # skip cache refresh and re-ingest, and a retry would
            # see stored == updated and never re-ingest.
            try:
                landed = read_secret_strict(database_name)
            except Exception:
                raise ConnectionError(
                    f"Connection {database_name!r} save outcome is "
                    "unknown: the Vault write and its re-read both "
                    "failed; retry"
                ) from None
            if landed != updated:
                raise
        return True
    try:
        write_secret(database_name, updated)
    except Exception:
        # No secret existed before, so existence now proves this
        # write landed despite the lost acknowledgment.
        try:
            landed = has_secret(database_name)
        except Exception:
            raise ConnectionError(
                f"Connection {database_name!r} save outcome is unknown: "
                "the Vault write and its re-read both failed; retry"
            ) from None
        if not landed:
            raise
    try:
        cleared = clear_connection(database_name=database_name)
    except Exception:
        cleared = False
    if cleared:
        return True
    # Reconcile before compensating: blanking may have committed
    # and lost only its acknowledgment, in which case the secret
    # is the only remaining copy and deleting it would destroy
    # the connection.
    payload_present = _catalog_payload_present(database_name)
    if payload_present == "blank":
        return True
    if payload_present == "absent":
        raise ConnectionError(
            f"Connection {database_name!r} changed underneath this "
            "write: its catalog row is gone, so the saved secret "
            "would not be listed; retry"
        )
    if payload_present is None:
        # Cannot tell whether the catalog copy remains; the change
        # is committed in Vault and readers prefer the secret, so
        # report it with the cleanup warning and keep the secret.
        logger.warning(
            "connection %r committed in Vault; whether the legacy "
            "catalog copy was blanked is unknown, retry to clean it up",
            database_name,
        )
        return False
    # The catalog copy genuinely remains: it must not sit
    # obsolete-but-readable behind the new secret. Undo the Vault
    # write so the old copy is simply current again.
    try:
        delete_secrets(database_name)
    except Exception:
        try:
            secret_remains = has_secret(database_name)
        except Exception:
            raise ConnectionError(
                f"Connection {database_name!r} save outcome is unknown: "
                "rolling the Vault write back and re-reading both "
                "failed; retry"
            ) from None
        if secret_remains:
            logger.exception(
                "connection %r committed in Vault, blanking the legacy "
                "catalog copy failed and rolling the secret back failed "
                "too; retry to clean it up",
                database_name,
            )
            return False
        # The rollback delete applied and lost only its
        # acknowledgment: the old catalog copy is authoritative
        # again, so this is an honest failure, not a commit.
    raise ConnectionError(
        f"Connection {database_name!r} could not be saved: blanking "
        "the legacy catalog copy failed, so the change was rolled "
        "back; retry"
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


def _with_stored_secrets(
    connection: dict[str, Any], stored: dict[str, Any]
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
    if changed:
        blank = sorted(
            field
            for field in SECRET_FIELDS
            if stored.get(field) and not str(merged.get(field) or "").strip()
        )
        if blank:
            raise ValueError(
                f"The connection's {', '.join(changed)} changed, so the stored "
                f"{', '.join(blank)} is not reused: enter it again"
            )
        return merged
    for field in SECRET_FIELDS:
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


def _normalize_sso_federation(
    connection: dict[str, Any], *, stored: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Validate ``sso_federation`` on write and store it as a real bool.

    The runtime parser rejects unrecognised values, so accepting one here
    would acknowledge a write that then fails chat requests service-wide.
    Normalising accepted spellings (``"on"``, ``1``) to a bool also keeps
    Settings and older readers in agreement with the effective mode.
    Per-user auth is Databricks-only, so an enabled flag on another type
    is rejected rather than stored where it could be acted on.

    On an edit (*stored* given) the flag follows the blank-secret rule:
    the form cannot represent an unrecognised stored value (the API
    reports it as null plus ``sso_federation_invalid``), so omitting the
    field preserves the stored value instead of silently turning
    per-user auth off. An incoming ``false`` over an unrecognised stored
    value is rejected for the same reason: ``false`` is what the form
    synthesises for a value it could not seed, so it cannot be told
    apart from an unrelated edit. Turning federation off from an invalid
    state is the toggle endpoint's job, where the choice is explicit.
    Ticking it on (``true``) requires an explicit action, so that repair
    is allowed here.
    """
    # Local import, as in _refresh_connection_caches: databricks_oauth
    # reaches back into the server package.
    from auto_ontology.connectors.databricks_oauth import (
        is_databricks_connection,
        uses_sso_federation,
    )

    # The invalid marker and cleanup flag are API output, never stored
    # config; a client echoing the whole connection back must not
    # persist either.
    connection = {
        key: value
        for key, value in connection.items()
        if key not in ("sso_federation_invalid", "legacy_copy_cleared")
    }

    if stored is not None and "sso_federation" in stored:
        try:
            stored_enabled = uses_sso_federation(stored)
        except ValueError:
            stored_enabled = None
        if "sso_federation" not in connection:
            if stored_enabled is None or (
                stored_enabled and not is_databricks_connection(stored)
            ):
                # Preserve the invalid value exactly: chat stays blocked
                # (fail-closed) and Settings keeps warning, rather than
                # this edit silently choosing a credential mode.
                return {**connection, "sso_federation": stored["sso_federation"]}
            return {**connection, "sso_federation": stored_enabled}
        if stored_enabled is None:
            try:
                incoming_enabled = uses_sso_federation(connection)
            except ValueError:
                incoming_enabled = None
            if incoming_enabled is False:
                raise ValueError(
                    "sso_federation has an unrecognised stored value; "
                    "use the SSO federation toggle to turn it off "
                    "explicitly instead of a general edit"
                )

    if "sso_federation" not in connection:
        return connection
    enabled = uses_sso_federation(connection)
    if enabled and not is_databricks_connection(connection):
        raise ValueError("sso_federation is only supported for Databricks connections")
    return {**connection, "sso_federation": enabled}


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
    exercises exactly what the update would save. As in the update, that holds
    only while the server settings are unchanged (see ``_with_stored_secrets``):
    testing a different host needs the credential typed again, so a test cannot
    be used to send a stored credential to a server of the caller's choosing.
    """
    database_name = canonical_database_name(connection.get("database"))
    if not database_name:
        raise ValueError("Database name is required")
    # Test what create would store: canonical name, not the padded form.
    connection = {**connection, "database": database_name}

    if replacing is None:
        if _database_already_connected(database_name):
            raise ValueError(
                f"A connection for database {database_name!r} already exists"
            )
        connection = _normalize_sso_federation(connection)
    else:
        stored = _stored_connection(replacing)
        if stored is None:
            raise LookupError(f"No connection found for database {replacing!r}")
        if database_name_key(database_name) != database_name_key(replacing):
            raise ValueError("A connection's database name cannot be changed")
        stored_type = str(stored.get("type") or "").strip()
        incoming_type = str(connection.get("type") or "").strip()
        if incoming_type and stored_type and incoming_type != stored_type:
            raise ValueError("A connection's type cannot be changed")
        connection = _with_stored_secrets(
            {
                **connection,
                "type": stored_type or incoming_type,
                # Test the destination save would write: the stored
                # identity's spelling, not the caller's alias.
                "database": canonical_database_name(stored.get("database")),
            },
            stored,
        )
        # Test must mirror save: an omitted flag preserves the stored
        # credential mode, and a synthesised false over an invalid
        # stored value fails here rather than after a green test.
        connection = _normalize_sso_federation(connection, stored=stored)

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


def _create_connection(
    *,
    connection: dict[str, Any],
) -> dict[str, Any]:
    """Create a UI-managed connection stored on the catalog database row."""

    # ``schema`` is the form's shorthand for a single-schema allowlist; the caller
    # turns it into ``schemas``. Storing the raw field too would leave two sources of
    # truth for what gets ingested, so drop it.
    connection = {key: value for key, value in connection.items() if key != "schema"}
    connection = _normalize_sso_federation(connection)

    # Trim at the create boundary: a padded name stored as-is became
    # the catalog key and then could not be edited, because every
    # later comparison trimmed one side only.
    database_name = canonical_database_name(connection.get("database"))
    if not database_name:
        raise ValueError("Database name is required")
    connection = {**connection, "database": database_name}

    # Raises InvalidTableFilterError (a ValueError) -> 422, rather than storing
    # a pattern that can never be honoured.
    from_connection(connection)
    _validate_required_fields(connection)

    if _database_already_connected(database_name):
        raise ValueError(f"A connection for database {database_name!r} already exists")
    _check_odbc_connects(connection)

    # With Vault configured, store credentials in Vault and keep them off the
    # catalog row; otherwise fall back to persisting the JSON on the row.
    # The row goes first either way: an insert failure after the Vault
    # write would orphan an invisible secret, while a Vault failure
    # after the insert leaves a harmless connection-less row that does
    # not block a retry.
    vault_configured = is_vault_configured()
    insert_connection(
        connection=json.dumps(connection) if not vault_configured else "",
        database_name=database_name,
    )
    if vault_configured:
        write_secret(database_name, connection)

    _refresh_connection_caches()

    trigger_ingest(connection)

    return connection


def _update_connection(
    *,
    database_name: str,
    connection: dict[str, Any],
) -> dict[str, Any]:
    """Rewrite an existing connection's settings, keeping its identity.

    ``database`` and ``type`` are the connection's identity — the catalog row is
    keyed by the name, and its ingested graph was built by that connector — so
    pointing the record at a different database or driver is a new connection,
    not an edit. Everything else, credentials included, can change; a blank
    credential keeps the stored one only while the server settings are unchanged
    (see ``_with_stored_secrets``).

    Re-ingest only when the schema allowlist moved. Rotating a token or fixing a
    hostname leaves the ingested graph correct, and re-ingesting it would be a
    long, surprising side effect of saving a form.
    """
    # Same shorthand the create path drops: `schema` is the single-schema form
    # of `schemas`, and storing both leaves two sources of truth.
    connection = {key: value for key, value in connection.items() if key != "schema"}

    stored = _stored_connection(database_name)
    if stored is None:
        raise LookupError(f"No connection found for database {database_name!r}")

    incoming_database = canonical_database_name(connection.get("database"))
    if incoming_database and database_name_key(incoming_database) != database_name_key(
        database_name
    ):
        raise ValueError("A connection's database name cannot be changed")
    # Commit under the actual stored identity (a legacy padded row
    # keeps its row/secret key); the payload carries the canonical name.
    actual_name = str(stored.get("database") or database_name)
    # Payload name from the stored identity, not the caller's alias
    # spelling: database is the physical destination, and an alias
    # edit must not silently retarget it.
    canonical_name = canonical_database_name(actual_name)

    stored_type = str(stored.get("type") or "").strip()
    incoming_type = str(connection.get("type") or "").strip()
    if incoming_type and stored_type and incoming_type != stored_type:
        raise ValueError("A connection's type cannot be changed")

    updated = _normalize_sso_federation(
        _with_stored_secrets(
            {
                **connection,
                "type": stored_type or incoming_type,
                "database": canonical_name,
            },
            stored,
        ),
        stored=stored,
    )
    _validate_required_fields(updated)
    _check_odbc_connects(updated)

    # Commit first; cleanup failure must not skip cache refresh or the
    # re-ingest, or a retry would compare against itself and skip forever.
    # The cleanup result is reported, like the toggle reports it: success
    # must not claim the obsolete catalog copy is gone when it is not,
    # since a later Vault miss would revive its old flag and credentials.
    legacy_copy_cleared = _commit_connection(actual_name, updated)

    _refresh_connection_caches()

    if _ingest_scope(updated) != _ingest_scope(stored):
        trigger_ingest(updated)

    return {**updated, "legacy_copy_cleared": legacy_copy_cleared}


def _set_sso_federation(*, database_name: str, enabled: bool) -> dict[str, Any]:
    """Toggle "authenticate as signed-in user" on an existing connection.

    Deliberately narrow: it rewrites only the ``sso_federation`` flag on the
    stored connection, so callers never have to re-send credentials to change
    it. Ingestion is unaffected — it always uses the stored access token — so
    no re-ingest is triggered.
    """
    connection = _stored_connection(database_name)
    if connection is None:
        raise LookupError(f"No connection found for database {database_name!r}")

    updated = _normalize_sso_federation({**connection, "sso_federation": enabled})

    actual_name = str(connection.get("database") or database_name)
    legacy_copy_cleared = _commit_connection(actual_name, updated)

    # Connectors cache the credential, chat workers hold connectors, and the
    # chat endpoint caches this very flag, so all three have to be rebuilt for
    # the change to take effect on the next question rather than after a TTL.
    _refresh_connection_caches()

    return {
        "database_name": canonical_database_name(database_name),
        "sso_federation": enabled,
        "legacy_copy_cleared": legacy_copy_cleared,
    }


def _delete_connection(database_name: str) -> dict[str, str] | None:
    """Delete a UI-managed connection and tear down its ingested database graph.

    ``None`` when no connection carries that name, which the route
    turns into a 404. An empty catalog row alone is not a connection
    and is not evidence of a prior detach -- an ingested
    env-managed database is exactly such a row -- so a repeat
    DELETE does not re-queue graph cleanup for it. If a first
    cleanup was lost, operator reset is the recovery verb; a
    durable detach tombstone would be needed to make repeat
    DELETE safe, which is a maintainer schema decision.

    Removing the record is done here rather than delegated to the ingestion
    service: a connection is a catalog row carrying connection metadata, and
    clearing that is a write this process can do. Delegating it meant a delete
    silently did nothing whenever the service was unreachable — and still
    answered 200, because the call to it is best-effort.

    Deleting the ingested graph stays the service's job and stays best-effort.
    It is the slow half, and failing it leaves stale data rather than a
    connection that comes back from the dead.
    """
    canonical_name = canonical_database_name(database_name)
    # Exactly one identity: canonical matching is an equivalence
    # class (straße/strasse share a key), and deleting every match
    # would destroy distinct connections. Ambiguity refuses here,
    # before anything is cleared, unsecreted, or reset. The caller's
    # original spelling goes to the selector, as on every other verb:
    # trimming first would make the unpadded sibling the apparent
    # exact match for a padded request and delete the wrong identity.
    records = find_connection_records(database_name)
    record = select_connection_record(records, database_name)
    _refuse_split_identity(record, database_name)
    # No record: an orphan secret may still carry the identity. An
    # exact-spelling secret wins, mirroring the selector; otherwise
    # the canonical orphan is the identity, as before.
    orphan_name = None
    if record is None:
        if (
            database_name != canonical_name
            and is_vault_configured()
            and has_secret(database_name)
        ):
            orphan_name = database_name
        elif connection_exists(canonical_name):
            orphan_name = canonical_name
        else:
            # No connection (empty row only, or nothing): not ours to
            # delete, and no graph cleanup is queued. See docstring.
            return None

    # Catalog first, then the secret. Clearing failure deletes nothing
    # and errors honestly. A secret-delete failure is reconciled by
    # re-read below: exception does not mean not applied. The reverse order could
    # resurrect a deleted connection from its obsolete catalog copy
    # when the clear failed after the secret was gone. The actual
    # stored name is cleared, so a legacy padded identity is removed;
    # only that identity's secret is deleted, never a variant's. With
    # no record, the identity is the orphan secret resolved above.
    actual_name = record.name if record is not None else (orphan_name or canonical_name)
    # Snapshot the other live identities in this equivalence class
    # before deleting, from the same read: the queued cleanup must
    # tell a sibling that already existed (proceed) from a successor
    # created since (stand down), and the name alone cannot. The
    # canonical orphan secret the exact-spelling escape hatch leaves
    # behind counts as pre-existing too.
    preexisting = {
        r.name
        for r in records
        if r.state is not ConnectionRecordState.EMPTY_ROW and r.name != actual_name
    }
    # Canonical of the actual identity, matching how the reset guard
    # recomputes it live; canonicalizing the requested alias instead
    # would snapshot a different name than the guard looks for.
    actual_canonical = canonical_database_name(actual_name)
    if (
        actual_canonical != actual_name
        and actual_canonical not in preexisting
        and is_vault_configured()
        and has_secret(actual_canonical)
    ):
        preexisting.add(actual_canonical)
    cleared = record is not None and clear_connection(database_name=actual_name)

    if is_vault_configured():
        try:
            delete_secrets(actual_name)
        except Exception:
            # Ack-loss reconcile: if the secret is gone, the delete
            # landed and cleanup must still queue -- repeat DELETE
            # cannot resume it, because the blanked row plus absent
            # secret is indistinguishable from an env database. If
            # the secret remains, the identity is intact and the
            # failure is retryable as before. A failed re-read
            # propagates; the durable-tombstone residual for that
            # double failure is documented in the docstring.
            if has_secret(actual_name):
                raise
            logger.warning(
                "Vault delete for %r lost its acknowledgment but the "
                "secret is gone; queueing graph cleanup",
                actual_name,
            )

    _refresh_connection_caches()

    if cleared:
        trigger_reset(actual_name, preexisting_identities=sorted(preexisting))
    else:
        # Secret-only orphan: no catalog row ever carried this identity,
        # so there is no ingested graph of its own to tear down. The
        # reset is keyed by name alone, and queueing one could erase a
        # same-name successor created and ingested before it runs.
        logger.info(
            "deleted orphaned Vault secret for %r; no catalog row, "
            "so no ingestion reset queued",
            canonical_name,
        )

    return {"database_name": canonical_name}


# Writers serialize per name (see hold_connection_writer): the row and
# Vault halves of a create/update/toggle/delete, including any
# compensating rollback, must not interleave with another writer of
# the same name or with a queued reset of it.


def create_connection(*, connection: dict[str, Any]) -> dict[str, Any]:
    with hold_connection_writer(canonical_database_name(connection.get("database"))):
        return _create_connection(connection=connection)


def update_connection(
    *, database_name: str, connection: dict[str, Any]
) -> dict[str, Any]:
    with hold_connection_writer(database_name):
        return _update_connection(database_name=database_name, connection=connection)


def set_sso_federation(*, database_name: str, enabled: bool) -> dict[str, Any]:
    with hold_connection_writer(database_name):
        return _set_sso_federation(database_name=database_name, enabled=enabled)


def delete_connection(database_name: str) -> dict[str, str] | None:
    with hold_connection_writer(database_name):
        return _delete_connection(database_name)
