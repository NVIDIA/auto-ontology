# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UI-managed database connections.

Connection metadata lives on the catalog database row, so the UI connection and
the catalog database are the same record and cannot drift apart. A database is a
UI-managed connection when it has a ``connection`` value; the catalog name
doubles as the connection's identity.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any, Literal
from uuid import uuid4

from sqlalchemy import case, func, select, update
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.catalog.table_filter import FILTER_KEYS
from auto_ontology.connectors.file_database import is_file_database
from auto_ontology.connectors.vault import read_secret
from auto_ontology.dal import schema as s
from auto_ontology.dal.reset import (
    PENDING_VAULT_DELETE,
    VAULT_DELETE_CONFIRMED,
    reset_connection_data,
)
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.infra.connection_work import (
    CONNECTION_WORK_NAMESPACE,
    ConnectionWorkBusy,
)

logger = logging.getLogger(__name__)


# Only source selectors enter the confirmation version. Vault credentials and
# arbitrary extension fields must never become inputs to a public fingerprint.
_REMOVAL_SOURCE_FIELDS = (
    "type",
    "database",
    "host",
    "port",
    "user",
    "account",
    "warehouse",
    "http_path",
    "http_scheme",
    "protocol",
    "project",
    "datasets",
    "location",
    "schema",
    "schemas",
    "auth_mode",
    "sso_federation",
    "ssa_url",
    "truststore_file",
    "file_path",
    *FILTER_KEYS,
)


def _removal_version(
    database_id: str, file_revision: str | None, settings: dict[str, Any]
) -> str:
    source = {
        field: settings[field] for field in _REMOVAL_SOURCE_FIELDS if field in settings
    }
    if str(settings.get("type") or "").strip().lower() == "oracle":
        # Settings stores the uploaded CA as base64 and the expected peer DN as
        # text. The connector strips both and falls back to system trust / host
        # matching when omitted. Bind just those public TLS selectors.
        for field in ("ssl_ca_file", "ssl_server_cert_dn"):
            value = str(settings.get(field) or "").strip()
            if value:
                source[field] = value
    identity = json.dumps([database_id, file_revision, source], sort_keys=True)
    return hashlib.sha256(identity.encode()).hexdigest()


def list_connections(*, include_removal_version: bool = False) -> list[dict[str, Any]]:
    """Every catalog database's resolved connection.

    Managed file revisions resolve to their saved catalog settings. Other
    connections prefer Vault, followed by the catalog. Empty rows are skipped, which is what
    makes this "connections" rather than "databases" — an ingested catalog with
    no UI connection has nothing to return.
    """
    return _resolved_connections(
        read_secret, include_removal_version=include_removal_version
    )


def list_connections_for_cleanup() -> list[dict[str, Any]]:
    """Resolve every connection or raise if a Vault read cannot establish its reference."""
    return _resolved_connections(
        partial(read_secret, strict=True), include_fallback=True
    )


def _resolved_connections(
    secret_reader: Callable[[str], dict[str, str] | str],
    *,
    include_fallback: bool = False,
    include_removal_version: bool = False,
    lock_name: str | None = None,
    authorize_catalog_fallback: Callable[[], None] | None = None,
) -> list[dict[str, Any]]:
    connections: list[dict[str, Any]] = []
    query = select(
        s.catalog_database.c.id,
        s.catalog_database.c.name,
        s.catalog_database.c.connection,
        s.catalog_database.c.file_revision,
        s.catalog_database.c.ingested_file_revision,
        s.catalog_database.c.connection_reset_pending,
    ).order_by(s.catalog_database.c.name)
    if lock_name is not None:
        query = query.where(s.catalog_database.c.name == lock_name).with_for_update()
    for row in store().query_read(query):
        if row["connection_reset_pending"] and not include_fallback:
            continue
        candidates = []
        stored = row["connection"]
        revision = row["file_revision"]
        secret = None
        if not revision or include_fallback:
            # Protect legacy Vault references during cleanup even after a managed
            # file has been updated to catalog-only storage.
            try:
                secret = secret_reader(str(row["name"]))
            except Exception:
                if not stored or authorize_catalog_fallback is None:
                    raise
                # The unreadable credential may identify a different effective
                # source. Only a manager authorized for either kind may detach it.
                authorize_catalog_fallback()
                secret = ""
            if secret:
                candidates.append(secret)
        if stored and (include_fallback or not secret):
            settings = json.loads(stored) if isinstance(stored, str) else stored
            if revision:
                settings = {
                    **settings,
                    "_file_revision": revision,
                    "file_ingest_pending": revision != row["ingested_file_revision"],
                }
            if settings not in (PENDING_VAULT_DELETE, VAULT_DELETE_CONFIRMED):
                candidates.append(settings)
        for settings in candidates:
            if include_removal_version:
                version = _removal_version(row["id"], revision, settings)
                settings = {**settings, "_removal_version": version}
            connections.append(settings)
    return connections


class ConnectionVersionChanged(ValueError):
    """The source no longer matches the version a caller confirmed."""


@contextmanager
def connection_for_removal(
    name: str,
    *,
    authorize_catalog_fallback: Callable[[], None] | None = None,
    expected_version: str | None = None,
) -> Iterator[dict[str, Any] | None]:
    """Authorize and detach the same row even when its name is reused concurrently."""
    with write_transaction():
        rows = _resolved_connections(
            partial(read_secret, strict=True),
            lock_name=name,
            include_removal_version=expected_version is not None,
            authorize_catalog_fallback=authorize_catalog_fallback,
        )
        if expected_version is not None and (
            not rows or rows[0]["_removal_version"] != expected_version
        ):
            raise ConnectionVersionChanged(
                "This connection changed or was removed. Review the current connection before removing it."
            )
        yield rows[0] if rows else None


def _reserve_create_name(database_name: str) -> None:
    """Serialize Settings creates across case variants, including Vault-only rows."""
    normalized = database_name.strip().lower()
    reserved = store().query_read(
        select(
            func.pg_try_advisory_xact_lock(
                func.hashtext("auto-ontology:connection-create"),
                func.hashtext(normalized),
            ).label("acquired")
        )
    )
    if not reserved[0]["acquired"]:
        raise ConnectionWorkBusy(
            f"Connection {database_name!r} is being saved. Please retry."
        )
    # Match the UI's Unicode normalization independent of the catalog's locale.
    # Only matching catalog names need a credential read, and a bare catalog
    # row can still acquire its first Settings connection.
    table = s.catalog_database
    for row in store().query_read(
        select(table.c.name, table.c.connection_reset_pending)
    ):
        name = row["name"]
        if name.strip().lower() != normalized:
            continue
        if name != database_name and row["connection_reset_pending"]:
            raise ConnectionWorkBusy(
                f"Connection {name!r} is being cleaned up. Please retry."
            )
        if _resolved_connections(partial(read_secret, strict=True), lock_name=name):
            raise ConnectionWorkBusy(
                f"A connection for database {name!r} already exists."
            )


def insert_connection(
    *,
    connection: str,
    database_name: str,
    write_credentials: Callable[[], None] | None = None,
    create_only: bool = False,
    expected_connection: dict[str, Any] | None = None,
    file_digest: str | None = None,
    credentials_only: bool = False,
) -> dict[str, Any]:
    """Attach connection metadata to the catalog database, creating it if needed.

    Creating it matters: a connection is normally configured *before* anything
    is ingested, so there is usually no database row to attach to yet.
    """
    # An empty string denotes Vault-backed credentials. The catalog keeps the
    # connection identity without storing the secret JSON.
    payload = json.loads(connection) if connection and connection.strip() else None
    revision = (
        uuid4().hex if payload and is_file_database(payload.get("type")) else None
    )
    if revision and file_digest:
        revision = f"{revision}:{file_digest}"
    statement = insert(s.catalog_database).values(
        name=database_name, connection=payload, file_revision=revision
    )
    # Re-saving pending settings retries the same revision. Concurrent workers
    # can acknowledge it only while it still identifies the saved source.
    saved_revision = statement.excluded.file_revision
    if revision:
        same_source = s.catalog_database.c.connection == statement.excluded.connection
        if file_digest:
            same_source &= s.catalog_database.c.file_revision.endswith(
                f":{file_digest}"
            )
        else:
            same_source &= ~s.catalog_database.c.file_revision.contains(":")
        saved_revision = case(
            (
                s.catalog_database.c.file_revision.is_not(None) & same_source,
                s.catalog_database.c.file_revision,
            ),
            else_=statement.excluded.file_revision,
        )
    # Check the same advisory lock the worker holds before exposing new file
    # settings. An interactive file save can retry without waiting for embedding.
    with write_transaction():
        # Identity-only edits still lock and compare the active catalog row.
        # They cannot create a connection, reuse a detached name or change a file.
        if credentials_only and (
            not expected_connection
            or revision
            or create_only
            or is_file_database(expected_connection.get("type"))
        ):
            raise ValueError("Credential edits require an existing network connection.")
        if not credentials_only:
            locked = store().query_read(
                select(
                    func.pg_try_advisory_xact_lock(
                        func.hashtext(CONNECTION_WORK_NAMESPACE),
                        func.hashtext(database_name),
                    ).label("acquired")
                )
            )
            if not locked[0]["acquired"]:
                raise ConnectionWorkBusy(
                    f"Connection {database_name!r} is being ingested or cleaned up. Please retry the save."
                )
        if create_only:
            _reserve_create_name(database_name)
        if expected_connection is not None:
            live = _resolved_connections(
                partial(read_secret, strict=True), lock_name=database_name
            )
            # The acknowledgment can change while the form is being saved.
            # All other settings, including a file's unique saved revision,
            # must still match what the service authorized and validated.
            current = live[0] if live else {}
            if {k: v for k, v in current.items() if k != "file_ingest_pending"} != {
                k: v
                for k, v in expected_connection.items()
                if k != "file_ingest_pending"
            }:
                raise ConnectionWorkBusy(
                    "Connection settings changed. Reload the connection before saving."
                )
        # Complete any interrupted removal before reusing the name. The
        # previous connection's semantic and conversation data must not
        # become part of an unrelated replacement.
        if not credentials_only:
            reset_connection_data(database_name, only_if_detached=True)
        rows = store().query_write(
            statement.on_conflict_do_update(
                index_elements=[s.catalog_database.c.name],
                set_={
                    "connection": statement.excluded.connection,
                    "file_revision": saved_revision,
                    "connection_reset_pending": False,
                    "ingested_file_revision": s.catalog_database.c.ingested_file_revision
                    if revision
                    else None,
                },
            ).returning(s.catalog_database)
        )
        # Vault publication follows teardown and the catalog upsert. If either
        # fails, readers and a retry still see the previous credential state.
        if write_credentials is not None:
            write_credentials()
    return dict(rows[0])


def clear_connection(*, database_name: str, delete_vault_secret: bool = False) -> None:
    """Detach connection metadata from the catalog database.

    The counterpart to :func:`insert_connection`, and the write that actually
    makes a database stop being a connection — "connections" are exactly the
    catalog rows carrying a connection value.

    The row itself stays. ``catalog_schema`` cascades off it, so deleting it
    here would drop the ingested catalog while leaving behind the semantic rows
    and pgvector embeddings that are identified *through* it — the half-state
    :func:`auto_ontology.dal.reset.delete_all_data` orders its own deletes to avoid.
    Tearing the graph down is that function's job.
    """
    store().query_write(
        update(s.catalog_database)
        .where(
            s.catalog_database.c.name == database_name,
            ~s.catalog_database.c.connection_reset_pending,
        )
        .values(
            connection=PENDING_VAULT_DELETE if delete_vault_secret else None,
            file_revision=None,
            ingested_file_revision=None,
            connection_reset_pending=True,
        )
    )


def connection_removal_state(
    database_name: str,
) -> Literal["absent", "present", "detached", "credential_cleanup_pending"]:
    """Read a removal outcome without acting on a connection that reused the name."""
    table = s.catalog_database
    rows = store().query_read(
        select(
            table.c.connection_reset_pending,
            table.c.connection,
            table.c.file_revision,
        ).where(table.c.name == database_name)
    )
    if not rows:
        return "absent"
    row = rows[0]
    if (
        not row["connection_reset_pending"]
        or row["file_revision"]
        or row["connection"] not in (None, PENDING_VAULT_DELETE, VAULT_DELETE_CONFIRMED)
    ):
        # Even a row with no catalog credentials can name a live Vault connection.
        return "present"
    return (
        "credential_cleanup_pending"
        if row["connection"] in (PENDING_VAULT_DELETE, VAULT_DELETE_CONFIRMED)
        else "detached"
    )


def pending_connection_resets() -> list[str]:
    rows = store().query_read(
        select(s.catalog_database.c.name).where(
            s.catalog_database.c.connection_reset_pending
        )
    )
    return [row["name"] for row in rows]


def file_ingestion_revisions() -> dict[str, tuple[str, str | None]]:
    """Saved and fully indexed revisions used to admit query connectors."""
    rows = store().query_read(
        select(
            s.catalog_database.c.name,
            s.catalog_database.c.file_revision,
            s.catalog_database.c.ingested_file_revision,
        ).where(s.catalog_database.c.file_revision.is_not(None))
    )
    return {
        row["name"]: (row["file_revision"], row["ingested_file_revision"])
        for row in rows
    }


def can_ingest_unrevisioned(database_name: str, catalog_name: str | None) -> bool:
    """Under the work lock, reject a removed connection or its managed successor."""
    table = s.catalog_database
    names = {database_name, catalog_name} if catalog_name else {database_name}
    rows = store().query_read(
        select(
            table.c.name, table.c.file_revision, table.c.connection_reset_pending
        ).where(table.c.name.in_(names))
    )
    if any(row["file_revision"] or row["connection_reset_pending"] for row in rows):
        return False
    return not catalog_name or any(row["name"] == catalog_name for row in rows)


def begin_file_ingest(
    database_name: str, revision: str, *, shared_digest: str | None = None
) -> str | None:
    """Admit a pending revision or stage changed bytes at an operator-managed path."""
    table = s.catalog_database
    matches = (table.c.name == database_name) & (table.c.file_revision == revision)
    if shared_digest and not revision.endswith(f":{shared_digest}"):
        # Only the worker that opened the currently saved source may advance it.
        # The caller holds the same per-name lock as interactive saves.
        next_revision = f"{uuid4().hex}:{shared_digest}"
        rows = store().query_write(
            update(table)
            .where(matches)
            .values(file_revision=next_revision)
            .returning(table.c.id)
        )
        return next_revision if rows else None
    rows = store().query_read(
        select(table.c.id).where(
            matches, table.c.ingested_file_revision.is_distinct_from(revision)
        )
    )
    return revision if rows else None


def current_file_revision(database_name: str) -> str | None:
    rows = store().query_read(
        select(s.catalog_database.c.file_revision).where(
            s.catalog_database.c.name == database_name
        )
    )
    return rows[0]["file_revision"] if rows else None


def reopen_file_ingest(database_name: str, revision: str) -> bool:
    """Withhold this published revision until its tabular index has been rebuilt."""
    table = s.catalog_database
    return bool(
        store().query_write(
            update(table)
            .where(
                table.c.name == database_name,
                table.c.file_revision == revision,
                table.c.ingested_file_revision == revision,
            )
            .values(ingested_file_revision=None)
            .returning(table.c.id)
        )
    )


def finish_file_ingest(database_name: str, revision: str) -> None:
    """A late completion cannot acknowledge a newer save or a removed connection."""
    store().query_write(
        update(s.catalog_database)
        .where(
            s.catalog_database.c.name == database_name,
            s.catalog_database.c.file_revision == revision,
        )
        .values(ingested_file_revision=revision)
    )


def verify_connectivity() -> None:
    """Probe the store. Raises if it is unreachable.

    Backs the health endpoint, so it must fail rather than report healthy — the
    ``SELECT 1`` is deliberately the cheapest statement that still proves a
    connection can be checked out of the pool and used.
    """
    store().query_read("SELECT 1")
