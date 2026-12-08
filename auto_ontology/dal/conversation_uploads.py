# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transcripts uploaded through the app, and what removing one takes with it.

An upload row records the arrival; the turns it wrote live in ``conversation``
and the graph built over them in ``conversation_node`` / ``conversation_edge``,
all under the same ``catalog_database`` row. That row is the memory scope: an
existing database the transcript was attached to, or one created for it.

Removing an upload removes its transcript from all of those. When it was the
last thing in a scope that nothing else needs -- no schemas, no other
transcripts, no connection, no zone -- the scope row goes too, so a
conversation-only scope does not outlive its conversations as an empty
database in every picker.

**One attempt at a time.** The upload row is the reservation: starting an
upload takes it under a row lock, and a transcript that is still ingesting
cannot be replaced or deleted. Its start time is the attempt's identity, so an
attempt that outlived :data:`INGEST_LEASE` and was taken over cannot write its
outcome onto the row that replaced it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import and_, delete, exists, func, select, update
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.connectors.vault import has_secret
from auto_ontology.dal import schema as s
from auto_ontology.dal.schema import ConversationUploadStatus
from auto_ontology.dal.session import store, write_transaction

logger = logging.getLogger(__name__)

__all__ = [
    "INGEST_LEASE",
    "DeletedUpload",
    "StartedUpload",
    "UploadConflictError",
    "delete_conversation_graph",
    "delete_upload",
    "fail_upload",
    "find_database_name",
    "finish_ingest",
    "get_upload",
    "ingest_in_progress",
    "list_uploads",
    "start_upload",
]

#: How long an ``ingesting`` row holds its transcript. Ingest runs inside the
#: upload request, so a row older than any request can live was left by a
#: process that died, and holding the transcript past that would lock it for
#: good.
INGEST_LEASE = timedelta(hours=1)

_COLUMNS = (
    s.conversation_upload.c.id,
    s.catalog_database.c.name.label("database_name"),
    s.conversation_upload.c.conversation_id,
    s.conversation_upload.c.file_name,
    s.conversation_upload.c.size_bytes,
    s.conversation_upload.c.turns,
    s.conversation_upload.c.status,
    s.conversation_upload.c.error,
    s.conversation_upload.c.uploaded_by,
    s.conversation_upload.c.uploaded_at,
    s.conversation_upload.c.graph_built_at,
)


@dataclass(frozen=True)
class DeletedUpload:
    """What a delete removed, for the caller to clear the vectors after commit."""

    database_name: str
    conversation_id: str
    scope_removed: bool


@dataclass(frozen=True)
class StartedUpload:
    """The reserved upload row, and whether the transcript was already there."""

    upload: dict[str, Any]
    replacing: bool


class UploadConflictError(Exception):
    """The transcript is taken: it exists unasked-for, or is still ingesting."""

    def __init__(
        self, database_name: str, conversation_id: str, *, in_progress: bool
    ) -> None:
        self.database_name = database_name
        self.conversation_id = conversation_id
        self.in_progress = in_progress
        super().__init__(
            f"Conversation {conversation_id!r} in {database_name!r} "
            + ("is still ingesting." if in_progress else "already exists.")
        )


def ingest_in_progress(upload: Mapping[str, Any]) -> bool:
    """Whether *upload* is an attempt still inside its lease."""
    if upload["status"] != ConversationUploadStatus.INGESTING.value:
        return False
    return bool(upload["uploaded_at"] > datetime.now(timezone.utc) - INGEST_LEASE)


def _select_uploads() -> Any:
    return select(*_COLUMNS).select_from(
        s.conversation_upload.join(
            s.catalog_database,
            s.catalog_database.c.id == s.conversation_upload.c.database_id,
        )
    )


def find_database_name(name: str) -> str | None:
    """The catalog database called *name*, ignoring case, as it is stored.

    Chat resolves a database name case-insensitively, so ``Sales_DB`` and
    ``sales_db`` would be one database there and two scopes here. Attaching to
    the stored spelling keeps them one.
    """
    rows = store().query_read(
        select(s.catalog_database.c.name)
        .where(func.lower(s.catalog_database.c.name) == name.strip().lower())
        .order_by(s.catalog_database.c.name)
        .limit(1)
    )
    return str(rows[0]["name"]) if rows else None


def start_upload(
    *,
    database_name: str,
    conversation_id: str,
    file_name: str,
    size_bytes: int,
    uploaded_by: str | None,
    replace: bool,
) -> StartedUpload:
    """Reserve the transcript as ``ingesting``, creating its scope if it is new.

    Raises :class:`UploadConflictError`, writing nothing, when the transcript
    is already in the scope and *replace* is false, or when it is still
    ingesting. "Already in the scope" is an upload row or turns alone: a
    transcript ingested outside the app has no row, and uploading over it
    unasked would replace it just the same.

    Two uploads of one transcript at once meet at the unique constraint, and
    the second waits there for the first to commit; it then finds the row and
    is refused, so exactly one of them ingests. A deliberate replace takes the
    row over, and the row then describes the file now being ingested.
    """
    values = {
        "file_name": file_name,
        "size_bytes": size_bytes,
        "turns": 0,
        "status": ConversationUploadStatus.INGESTING.value,
        "error": None,
        "uploaded_by": uploaded_by,
        "graph_built_at": None,
    }
    with write_transaction():
        store().query_write(
            insert(s.catalog_database)
            .values(name=database_name)
            .on_conflict_do_nothing(index_elements=[s.catalog_database.c.name])
        )
        database_id = store().query_read(
            select(s.catalog_database.c.id).where(
                s.catalog_database.c.name == database_name
            )
        )[0]["id"]
        inserted = store().query_write(
            insert(s.conversation_upload)
            .values(database_id=database_id, conversation_id=conversation_id, **values)
            .on_conflict_do_nothing(
                constraint="uq_conversation_upload_database_conversation"
            )
            .returning(s.conversation_upload.c.id)
        )
        if inserted:
            upload_id = str(inserted[0]["id"])
            replacing = _has_turns(database_id, conversation_id)
        else:
            existing = _lock_upload(database_id, conversation_id)
            upload_id = str(existing["id"])
            replacing = True
            if ingest_in_progress(existing):
                raise UploadConflictError(
                    database_name, conversation_id, in_progress=True
                )
            store().query_write(
                update(s.conversation_upload)
                .where(s.conversation_upload.c.id == upload_id)
                .values(**values, uploaded_at=func.now())
            )
        if replacing and not replace:
            raise UploadConflictError(database_name, conversation_id, in_progress=False)
        row = get_upload(upload_id)
    if row is None:
        raise RuntimeError(f"upload {upload_id} was written and cannot be read back")
    return StartedUpload(upload=row, replacing=replacing)


def _has_turns(database_id: str, conversation_id: str) -> bool:
    rows = store().query_read(
        select(
            exists(
                select(s.conversation.c.id).where(
                    s.conversation.c.database_id == database_id,
                    s.conversation.c.conversation_id == conversation_id,
                )
            ).label("found")
        )
    )
    return bool(rows and rows[0]["found"])


def _lock_upload(database_id: str, conversation_id: str) -> dict[str, Any]:
    return store().query_read(
        select(
            s.conversation_upload.c.id,
            s.conversation_upload.c.status,
            s.conversation_upload.c.uploaded_at,
        )
        .where(
            s.conversation_upload.c.database_id == database_id,
            s.conversation_upload.c.conversation_id == conversation_id,
        )
        .with_for_update()
    )[0]


def _set_status(upload: Mapping[str, Any], **values: Any) -> dict[str, Any] | None:
    """Write the outcome of *upload*'s attempt, unless another has taken the row.

    Returns ``None`` when it has: the row describes a later file now.
    """
    written = store().query_write(
        update(s.conversation_upload)
        .where(
            s.conversation_upload.c.id == upload["id"],
            s.conversation_upload.c.uploaded_at == upload["uploaded_at"],
        )
        .values(**values)
        .returning(s.conversation_upload.c.id)
    )
    if not written:
        logger.warning(
            "Upload %s was taken over by a later attempt; not recording %s",
            upload["id"],
            values.get("status"),
        )
        return None
    return get_upload(str(upload["id"]))


def finish_ingest(upload: Mapping[str, Any], *, turns: int) -> dict[str, Any] | None:
    """Mark the turns written: turn search answers from them from here on."""
    return _set_status(
        upload,
        status=ConversationUploadStatus.INGESTED.value,
        turns=turns,
        error=None,
    )


def fail_upload(upload: Mapping[str, Any], *, error: str) -> dict[str, Any] | None:
    """Mark the upload failed, keeping the row so it can be seen and retried."""
    return _set_status(
        upload, status=ConversationUploadStatus.FAILED.value, error=error
    )


def get_upload(upload_id: str) -> dict[str, Any] | None:
    rows = store().query_read(
        _select_uploads().where(s.conversation_upload.c.id == upload_id)
    )
    return rows[0] if rows else None


def list_uploads() -> list[dict[str, Any]]:
    """Every upload, newest first."""
    return store().query_read(
        _select_uploads().order_by(
            s.conversation_upload.c.uploaded_at.desc(), s.conversation_upload.c.id
        )
    )


def delete_conversation_graph(database_name: str, conversation_id: str) -> int:
    """Delete one transcript's graph nodes; their edges cascade. Returns the nodes.

    For a transcript whose turns are about to be rewritten: the graph cites
    turns by index, a re-ingest renumbers them, and a graph left in place would
    point retrieval at the wrong turns until it is rebuilt.
    """
    database_ids = select(s.catalog_database.c.id).where(
        s.catalog_database.c.name == database_name
    )
    rows = store().query_write(
        delete(s.conversation_node)
        .where(
            s.conversation_node.c.database_id.in_(database_ids),
            s.conversation_node.c.conversation_id == conversation_id,
        )
        .returning(s.conversation_node.c.id)
    )
    return len(rows)


def delete_upload(upload_id: str) -> DeletedUpload | None:
    """Delete an upload with its turns and graph, and its scope if now empty.

    Returns ``None`` when there is no such upload, and raises
    :class:`UploadConflictError` while it is still ingesting. Rows only: the
    vectors are in another store that cannot join this transaction, so the
    caller clears them first, while this row still records what to clear.
    """
    database = store().query_read(
        select(
            s.catalog_database.c.id,
            s.catalog_database.c.name,
            s.catalog_database.c.connection,
            s.conversation_upload.c.conversation_id,
        )
        .select_from(
            s.conversation_upload.join(
                s.catalog_database,
                s.catalog_database.c.id == s.conversation_upload.c.database_id,
            )
        )
        .where(s.conversation_upload.c.id == upload_id)
    )
    if not database:
        return None
    database_id = str(database[0]["id"])
    database_name = str(database[0]["name"])
    conversation_id = str(database[0]["conversation_id"])
    keep_scope = database[0]["connection"] is not None or _in_vault(database_name)

    with write_transaction():
        locked = store().query_read(
            select(s.conversation_upload.c.status, s.conversation_upload.c.uploaded_at)
            .where(s.conversation_upload.c.id == upload_id)
            .with_for_update()
        )
        if not locked:
            return None
        if ingest_in_progress(locked[0]):
            raise UploadConflictError(database_name, conversation_id, in_progress=True)
        for table in (s.conversation, s.conversation_node):
            store().query_write(
                delete(table).where(
                    table.c.database_id == database_id,
                    table.c.conversation_id == conversation_id,
                )
            )
        store().query_write(
            delete(s.conversation_upload).where(s.conversation_upload.c.id == upload_id)
        )
        scope_removed = not keep_scope and _delete_scope_if_empty(database_id)

    return DeletedUpload(
        database_name=database_name,
        conversation_id=conversation_id,
        scope_removed=scope_removed,
    )


def _in_vault(database_name: str) -> bool:
    """Whether Vault holds this database's connection, taking "unknown" as yes.

    A connection held in Vault leaves ``connection`` null on the row, and the
    row's name is the Vault key: deleting it would drop the connection from
    every list. Asked before the transaction, so a slow Vault holds no locks.
    """
    try:
        return has_secret(database_name)
    except Exception:
        logger.warning(
            "Could not ask Vault about %r; keeping the scope",
            database_name,
            exc_info=True,
        )
        return True


def _delete_scope_if_empty(database_id: str) -> bool:
    """Delete the scope row when nothing else hangs off it. Returns whether it did.

    The row is locked first. Inserting a child row takes a share lock on its
    parent, so an ingest adding a schema or a turn either committed before the
    lock -- and the guarded delete, a new statement, sees it -- or waits for
    this transaction and then fails on the missing parent. Without the lock it
    could commit after the delete's snapshot and be removed by the cascade.
    """

    def holds(table: Any) -> Any:
        return exists(select(table.c.id).where(table.c.database_id == database_id))

    store().query_read(
        select(s.catalog_database.c.id)
        .where(s.catalog_database.c.id == database_id)
        .with_for_update()
    )
    rows = store().query_write(
        delete(s.catalog_database)
        .where(
            and_(
                s.catalog_database.c.id == database_id,
                s.catalog_database.c.connection.is_(None),
                ~holds(s.catalog_schema),
                ~holds(s.conversation),
                ~holds(s.conversation_node),
                ~holds(s.conversation_upload),
                ~holds(s.zone_target),
            )
        )
        .returning(s.catalog_database.c.id)
    )
    return bool(rows)
