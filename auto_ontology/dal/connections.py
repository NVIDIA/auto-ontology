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

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.connectors.vault import (
    has_secret,
    read_secret,
    read_secrets_partial,
    read_secrets_strict,
)
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store

logger = logging.getLogger(__name__)


def canonical_database_name(name: Any) -> str:
    """The one canonical spelling of a database name: trimmed.

    Case is preserved for display/identity; comparisons that are
    case-insensitive use :func:`database_name_key`. New names are
    stored canonical (create trims); legacy padded rows are matched
    canonically on read so they stay manageable.
    """
    return str(name or "").strip()


def database_name_key(name: Any) -> str:
    """Comparison key for a database name: trimmed and case-folded."""
    return canonical_database_name(name).casefold()


def list_connections() -> list[dict[str, Any]]:
    """Every catalog database's resolved connection.

    Vault wins when it holds a secret for the database name; otherwise the
    stored value is used. Databases with neither are skipped, which is what
    makes this "connections" rather than "databases" — an ingested catalog with
    no UI connection has nothing to return. A Vault lookup that fails reads
    as no secret, so the result can be partial without saying so.
    """
    return _list_connections(read_secret)


@dataclass(frozen=True)
class ConnectionRecord:
    """One catalog row resolved against Vault, failure kept per record.

    ``name`` always comes from Postgres, so existence can be answered even
    when contents cannot. ``lookup_failed`` means this name's Vault lookup
    failed: the legacy catalog copy, if any, is deliberately *not* used, so
    a masked failure cannot revive stale credentials. ``corrupt`` means the
    stored value decoded to something that is not a connection mapping.
    ``stored_payload`` says the catalog row itself carries a connection
    value, which proves a UI connection exists even when Vault cannot be
    read; without it, a failed lookup is genuinely unknown (a secret-only
    connection and an empty row look the same).
    """

    name: str
    connection: Mapping[str, Any] | None
    lookup_failed: bool = False
    corrupt: bool = False
    legacy_catalog_copy: bool = False
    stored_payload: bool = False

    @property
    def state(self) -> ConnectionRecordState:
        """What state this record is in, classified once here.

        Consumers switch on this instead of re-deriving predicates
        over ``connection``/``lookup_failed``/``corrupt`` -- the
        re-derivation is how ingestion and chat came to disagree
        about env fallback in opposite directions.
        """
        if self.lookup_failed:
            return ConnectionRecordState.UNREADABLE
        if self.corrupt:
            return ConnectionRecordState.CORRUPT
        if self.connection is not None:
            return ConnectionRecordState.UI
        return ConnectionRecordState.EMPTY_ROW


class ConnectionRecordState(StrEnum):
    """State of one catalog row resolved against Vault.

    ``EMPTY_ROW``: row exists, read succeeded, no payload and no
    secret -- an ingested env database or a delete awaiting cleanup.
    It is not a UI connection and blocks nothing. ``UI``: readable
    payload. ``UNREADABLE``/``CORRUPT``: a UI connection exists but
    its contents are unknown or known-bad. A readable payload that
    cannot build a connection string is ``UI`` here (unbuildable is
    derived at spec-building time); it blocks env fallback the same
    way, since the record proves a UI connection exists.
    """

    EMPTY_ROW = "empty_row"
    UI = "ui"
    UNREADABLE = "unreadable"
    CORRUPT = "corrupt"


def env_fallback_admissible(records: list[ConnectionRecord]) -> bool:
    """Whether env credentials may stand in for UI connections.

    The shared predicate for ingestion source selection and chat
    env keep/drop, so the two cannot diverge: env is admissible
    only when no UI, unreadable, corrupt, or unbuildable record
    exists -- i.e. every successfully-read record is an empty row.
    A per-record failure proves a UI connection exists, so env
    substitution is forbidden (fail closed, even for a same-name
    record). A whole-store failure proves nothing and is the named
    degraded exception handled by the caller, not here.
    """
    return all(record.state is ConnectionRecordState.EMPTY_ROW for record in records)


def _record_from_row(
    row: Any, secret: Any, lookup_failed: bool, corrupt: bool = False
) -> ConnectionRecord:
    name = str(row["name"])
    stored = row["connection"]
    stored_payload = stored is not None and stored != ""
    if lookup_failed:
        return ConnectionRecord(
            name, None, lookup_failed=True, stored_payload=stored_payload
        )
    if corrupt:
        # Vault answered with undecodable contents: known-bad record.
        # The legacy catalog copy is not used, exactly as for a failed
        # lookup, so stale credentials cannot revive behind it.
        return ConnectionRecord(name, None, corrupt=True, stored_payload=stored_payload)
    if secret is not None:
        if not isinstance(secret, Mapping) or not secret:
            # Present but not a connection object, empty included:
            # known-bad, never a reason to revive the catalog copy.
            return ConnectionRecord(
                name, None, corrupt=True, stored_payload=stored_payload
            )
        return ConnectionRecord(
            name,
            secret,
            legacy_catalog_copy=stored_payload,
            stored_payload=stored_payload,
        )
    if stored_payload:
        # Any stored JSON value is a record, falsey included: false/0/[]
        # are corrupt payloads, not an empty row. Reading them as empty
        # would launder a known-bad record into env admissibility.
        try:
            decoded = json.loads(stored) if isinstance(stored, str) else stored
        except ValueError:
            return ConnectionRecord(name, None, corrupt=True, stored_payload=True)
        if not isinstance(decoded, Mapping):
            return ConnectionRecord(name, None, corrupt=True, stored_payload=True)
        return ConnectionRecord(name, decoded, stored_payload=True)
    return ConnectionRecord(name, None)


def read_connection_records() -> list[ConnectionRecord]:
    """Every catalog row as a record, one Vault login for the whole list.

    A per-name Vault failure marks only that record ``lookup_failed``; a
    failed login or catalog read raises, since then nothing was read.
    """
    rows = _connection_rows()
    secrets, failed, corrupt = read_secrets_partial(str(row["name"]) for row in rows)
    return [
        _record_from_row(
            row,
            secrets.get(str(row["name"])),
            str(row["name"]) in failed,
            str(row["name"]) in corrupt,
        )
        for row in rows
    ]


def _matching_rows(database_name: str) -> list[Any]:
    """Catalog rows whose name matches *database_name* canonically.

    Filtered in Python with :func:`database_name_key` on both sides:
    SQL ``lower(trim(...))`` is not ``strip().casefold()`` (ß/ss,
    ligatures, final sigma, tab padding), and a missed match here is
    a successor the delete-cleanup guard cannot see. One row per
    database, so the scan is small.
    """
    key = database_name_key(database_name)
    return [row for row in _connection_rows() if database_name_key(row["name"]) == key]


def find_connection_records(database_name: str) -> list[ConnectionRecord]:
    """Records whose name matches canonically, reading only those.

    Trimmed and case-insensitive, so a legacy padded row (``" demo "``)
    is found under ``"demo"`` in any case.
    """
    rows = _matching_rows(database_name)
    secrets, failed, corrupt = read_secrets_partial(str(row["name"]) for row in rows)
    return [
        _record_from_row(
            row,
            secrets.get(str(row["name"])),
            str(row["name"]) in failed,
            str(row["name"]) in corrupt,
        )
        for row in rows
    ]


def select_connection_record(
    records: list[ConnectionRecord], database_name: str
) -> ConnectionRecord | None:
    """The one connection identity *database_name* refers to, or ``None``.

    Canonical matching (trimmed, case-folded) is an equivalence class,
    not an identity: ``straße`` and ``strasse`` share a key but are
    distinct stored connections, and the name column is unique only on
    exact text. Actions on a connection resolve exactly one identity:
    an exact-name connection wins; otherwise a single variant
    connection (legacy padded/case spelling) is the identity;
    otherwise the name is ambiguous and refuses, before any write.
    Empty rows are not connections and never count as an identity, so
    an exact empty row does not hide a variant connection.

    Protective checks (:func:`connection_exists`, create's
    already-connected guard) deliberately keep any-match semantics:
    blocking or standing down is the safe direction, acting is not.
    """
    identities = [
        record
        for record in records
        if record.state is not ConnectionRecordState.EMPTY_ROW
    ]
    if not identities:
        return None
    for record in identities:
        if record.name == database_name:
            return record
    if len(identities) == 1:
        return identities[0]
    names = ", ".join(sorted(repr(record.name) for record in identities))
    raise ValueError(
        f"Database name {database_name!r} is ambiguous: it matches "
        f"multiple stored connections ({names}); use the exact stored name"
    )


def read_connection_record(database_name: str) -> ConnectionRecord | None:
    """The record for one name, or ``None`` when no connection carries it.

    Only this name is read, so an unrelated Vault failure cannot block
    managing a healthy connection. This name's own lookup failure is
    reported on the record rather than masked by the catalog copy.
    Identity resolution is :func:`select_connection_record`.
    """
    return select_connection_record(
        find_connection_records(database_name), database_name
    )


def live_connection_identities(
    database_name: str,
    preexisting_identities: set[str] | None = None,
) -> set[str]:
    """Proven live identities in *database_name*'s equivalence class.

    Tri-state, because a failed Vault lookup on a row with no stored
    payload is unknown, not a successor and not absent: it could
    hide a secret-only connection, or be the empty row a delete
    left behind. Such a record raises ``ConnectionError`` (so
    delete-cleanup retries bounded instead of standing down
    forever), unless its exact name is in *preexisting_identities*,
    the delete-time snapshot: then it is the sibling that already
    existed, and it is ignored rather than counted. A corrupt
    record, a readable payload, or an unreadable record whose row
    carries a stored payload proves a connection exists and counts.
    The canonical name also counts when an orphan secret sits there
    with no row; that probe raises on lookup failure too, unless
    the canonical name is already in the snapshot. A same-spelling
    recreation inside the snapshot window stays indistinguishable
    by name, as before.
    """
    preexisting = preexisting_identities or set()
    identities: set[str] = set()
    for record in find_connection_records(database_name):
        if record.state is ConnectionRecordState.EMPTY_ROW:
            continue
        if (
            record.state is ConnectionRecordState.UNREADABLE
            and not record.stored_payload
        ):
            if record.name in preexisting:
                continue
            raise ConnectionError(
                f"connection record {record.name!r} could not be read "
                "from Vault; whether a successor owns this name is unknown"
            )
        identities.add(record.name)
    canonical_name = canonical_database_name(database_name)
    if (
        canonical_name
        and canonical_name not in identities
        and canonical_name not in preexisting
        and has_secret(canonical_name)
    ):
        identities.add(canonical_name)
    return identities


def connection_exists(database_name: str) -> bool:
    """Whether a connection carries this name, without decoding its contents.

    Delete is how an admin removes a corrupt record, so corrupt contents
    must not block it; only a failed Vault lookup raises (via
    :func:`has_secret`). Matching is canonical: a successor created
    under a case or padding variant of the name still counts, and its
    secret is checked under the actual row name as well as the
    canonical one.
    """
    rows = _matching_rows(database_name)
    if any(row["connection"] is not None and row["connection"] != "" for row in rows):
        return True
    names = {canonical_database_name(database_name)}
    names.update(str(row["name"]) for row in rows)
    return any(has_secret(name) for name in sorted(names) if name)


def list_connections_strict() -> list[dict[str, Any]]:
    """Like :func:`list_connections`, but a failed Vault lookup raises.

    Only a genuinely missing secret falls back to the catalog row. Callers
    deciding which credentials may run need the complete store or an error,
    never a partial list that looks complete. Secrets are read with one
    Vault login for the whole list.
    """
    rows = _connection_rows()
    secrets = read_secrets_strict(str(row["name"]) for row in rows)
    return _resolve_connections(rows, secrets.get)


def _connection_rows() -> list[Any]:
    return store().query_read(
        select(s.catalog_database.c.name, s.catalog_database.c.connection).order_by(
            s.catalog_database.c.name
        )
    )


def _list_connections(read: Callable[[str], Any]) -> list[dict[str, Any]]:
    return _resolve_connections(_connection_rows(), read)


def _resolve_connections(
    rows: list[Any], read: Callable[[str], Any]
) -> list[dict[str, Any]]:
    connections: list[dict[str, Any]] = []
    for row in rows:
        secret = read(str(row["name"]))
        if secret:
            connections.append(secret)
            continue
        stored = row["connection"]
        if stored:
            # jsonb here, a JSON *string* on the graph node. Callers get the
            # object either way, so decoding a string keeps a database written
            # before this column existed readable.
            connections.append(
                json.loads(stored) if isinstance(stored, str) else stored
            )
    return connections


def insert_connection(
    *,
    connection: str,
    database_name: str,
) -> dict[str, Any]:
    """Attach connection metadata to the catalog database, creating it if needed.

    Creating it matters: a connection is normally configured *before* anything
    is ingested, so there is usually no database row to attach to yet.
    """
    # An empty string means "no connection JSON on the row" -- the Vault path
    # writes the credentials to Vault and deliberately keeps them off the
    # catalog. `json.loads("")` raises, and because the Vault write happens
    # first, the secret was already stored when the insert 500s: no
    # catalog_database row, so the connection is invisible to list_connections
    # and cannot be ingested.
    payload = json.loads(connection) if connection and connection.strip() else None
    statement = insert(s.catalog_database).values(
        name=database_name, connection=payload
    )
    rows = store().query_write(
        statement.on_conflict_do_update(
            index_elements=[s.catalog_database.c.name],
            set_={"connection": statement.excluded.connection},
        ).returning(s.catalog_database)
    )
    return dict(rows[0])


def clear_connection(*, database_name: str) -> bool:
    """Detach connection metadata from the catalog database.

    The counterpart to :func:`insert_connection`, and the write that actually
    makes a database stop being a connection — "connections" are exactly the
    catalog rows carrying a connection value.

    The row itself stays. ``catalog_schema`` cascades off it, so deleting it
    here would drop the ingested catalog while leaving behind the semantic rows
    and pgvector embeddings that are identified *through* it — the half-state
    :func:`auto_ontology.dal.reset.delete_all_data` orders its own deletes to avoid.
    Tearing the graph down is that function's job. Update-only: it never
    creates a row, so delayed cleanup cannot resurrect a deleted name.
    Returns whether a row was there to clear.
    """
    rows = store().query_write(
        update(s.catalog_database)
        .where(s.catalog_database.c.name == database_name)
        .values(connection=None)
        .returning(s.catalog_database.c.name)
    )
    return bool(rows)


def verify_connectivity() -> None:
    """Probe the store. Raises if it is unreachable.

    Backs the health endpoint, so it must fail rather than report healthy — the
    ``SELECT 1`` is deliberately the cheapest statement that still proves a
    connection can be checked out of the pool and used.
    """
    store().query_read("SELECT 1")
