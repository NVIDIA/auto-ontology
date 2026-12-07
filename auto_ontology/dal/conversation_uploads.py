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
transcripts, no connection -- the scope row goes too, so a conversation-only
scope does not outlive its conversations as an empty database in every picker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import and_, delete, exists, func, select, update
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.connectors.vault import read_secret
from auto_ontology.dal import schema as s
from auto_ontology.dal.schema import ConversationUploadStatus
from auto_ontology.dal.session import store, write_transaction

__all__ = [
    "DeletedUpload",
    "conversation_exists",
    "delete_conversation_graph",
    "delete_upload",
    "fail_upload",
    "find_database_name",
    "finish_ingest",
    "get_upload",
    "list_uploads",
    "start_upload",
]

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


def conversation_exists(database_name: str, conversation_id: str) -> bool:
    """Whether *conversation_id* already has turns or an upload in the scope.

    Both, because a transcript ingested outside the app has turns and no upload
    row, and uploading over it unasked would replace it just the same.
    """
    in_scope = s.catalog_database.c.name == database_name
    turns = (
        select(s.conversation.c.id)
        .select_from(
            s.conversation.join(
                s.catalog_database,
                s.catalog_database.c.id == s.conversation.c.database_id,
            )
        )
        .where(in_scope, s.conversation.c.conversation_id == conversation_id)
    )
    uploads = (
        select(s.conversation_upload.c.id)
        .select_from(
            s.conversation_upload.join(
                s.catalog_database,
                s.catalog_database.c.id == s.conversation_upload.c.database_id,
            )
        )
        .where(in_scope, s.conversation_upload.c.conversation_id == conversation_id)
    )
    rows = store().query_read(
        select(exists(turns).label("turns"), exists(uploads).label("uploads"))
    )
    return bool(rows and (rows[0]["turns"] or rows[0]["uploads"]))


def start_upload(
    *,
    database_name: str,
    conversation_id: str,
    file_name: str,
    size_bytes: int,
    uploaded_by: str | None,
) -> dict[str, Any]:
    """Record an upload as ``ingesting``, creating its scope if it is new.

    A second upload of the same transcript takes over the existing row rather
    than failing on the unique constraint: whether replacing is allowed is the
    caller's decision, made before this, and the row then describes the file
    now being ingested rather than the one it replaces.
    """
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
        values = {
            "file_name": file_name,
            "size_bytes": size_bytes,
            "turns": 0,
            "status": ConversationUploadStatus.INGESTING.value,
            "error": None,
            "uploaded_by": uploaded_by,
            "graph_built_at": None,
        }
        upload_id = store().query_write(
            insert(s.conversation_upload)
            .values(database_id=database_id, conversation_id=conversation_id, **values)
            .on_conflict_do_update(
                constraint="uq_conversation_upload_database_conversation",
                set_={**values, "uploaded_at": func.now()},
            )
            .returning(s.conversation_upload.c.id)
        )[0]["id"]
        row = get_upload(str(upload_id))
    if row is None:
        raise RuntimeError(f"upload {upload_id} was written and cannot be read back")
    return row


def _set_status(upload_id: str, **values: Any) -> dict[str, Any] | None:
    store().query_write(
        update(s.conversation_upload)
        .where(s.conversation_upload.c.id == upload_id)
        .values(**values)
    )
    return get_upload(upload_id)


def finish_ingest(upload_id: str, *, turns: int) -> dict[str, Any] | None:
    """Mark the turns written: turn search answers from them from here on."""
    return _set_status(
        upload_id,
        status=ConversationUploadStatus.INGESTED.value,
        turns=turns,
        error=None,
    )


def fail_upload(upload_id: str, *, error: str) -> dict[str, Any] | None:
    """Mark the upload failed, keeping the row so it can be seen and retried."""
    return _set_status(
        upload_id, status=ConversationUploadStatus.FAILED.value, error=error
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

    Returns ``None`` when there is no such upload. Rows only: the vectors are in
    another store that cannot join this transaction, so the caller clears them
    once this has committed.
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
    # A connection held in Vault leaves ``connection`` null on the row, and the
    # row's name is the Vault key: deleting it would drop the connection from
    # every list. Asked before the transaction, so a slow Vault holds no locks.
    keep_scope = database[0]["connection"] is not None or bool(
        read_secret(database_name)
    )

    with write_transaction():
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


def _delete_scope_if_empty(database_id: str) -> bool:
    """Delete the scope row when nothing else hangs off it. Returns whether it did.

    One guarded statement rather than a check and a delete, so an ingest that
    adds a schema between the two cannot have its database removed under it.
    """

    def holds(table: Any) -> Any:
        return exists(select(table.c.id).where(table.c.database_id == database_id))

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
            )
        )
        .returning(s.catalog_database.c.id)
    )
    return bool(rows)
