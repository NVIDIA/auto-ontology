# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uploaded documents: the queue, the chunks, and one version replacing another.

**The table is the queue.** A ``queued`` row waits for a worker, which claims it
and keeps a heartbeat on it; a row whose heartbeat stopped is claimed again.

**One attempt at a time.** An attempt, a worker's or a delete's, is the row's
``id`` and ``claimed_at``. Every write checks that the row is still that
attempt's, so one that lost it -- to another worker, to a delete, to a reset --
writes nothing and is told so.

**A failed update never removes good content.** An update is a row of its own
beside the current version, which keeps answering until the update is ready.
One transaction then deletes the old version and makes the new one current.

Vectors are in another store that cannot join these transactions. Whatever
removes chunks returns their ids, and the caller deletes the vectors. The ids
belong to one version only, so that can never take another version's.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from sqlalchemy import (
    ColumnElement,
    and_,
    case,
    delete,
    exists,
    func,
    or_,
    select,
    true,
    update,
)
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.dal import schema as s
from auto_ontology.dal.conversation_uploads import (
    LockWaitExceeded,
    bounded_lock_waits,
    delete_scope_if_empty,
    scope_in_vault,
)
from auto_ontology.dal.schema import DocumentStatus
from auto_ontology.dal.scope_lock import wait_for_reset
from auto_ontology.dal.session import in_write_transaction, store, write_transaction
from auto_ontology.documents.model import Chunk

logger = logging.getLogger(__name__)

__all__ = [
    "DELETE_LEASE",
    "DeletedDocument",
    "DocumentExistsError",
    "DocumentInProgressError",
    "FailedDocument",
    "FinishedDocument",
    "claim_next_document",
    "create_document",
    "delete_document",
    "fail_delete",
    "fail_document",
    "find_chunk",
    "finish_document",
    "get_chunk_at",
    "get_chunks",
    "get_chunks_by_ids",
    "get_current_by_key",
    "get_document",
    "has_update",
    "heartbeat_document",
    "hold_for_delete",
    "holds_document",
    "list_documents",
    "processing_document_ids",
    "set_embedding",
    "store_chunks",
]

#: How long a ``deleting`` row is held. Clearing one document's vectors takes
#: seconds; a hold this old was left by a delete that died.
DELETE_LEASE = timedelta(minutes=10)

#: Tries at creating a row that other uploads and deletes keep moving under.
_CREATE_ATTEMPTS = 3

#: Chunks per INSERT, well inside Postgres's 65535 parameters per statement.
_CHUNK_BATCH = 1000

_WORKING = (DocumentStatus.PARSING.value, DocumentStatus.EMBEDDING.value)
_PROCESSING = (DocumentStatus.QUEUED.value, *_WORKING)


@dataclass(frozen=True)
class FinishedDocument:
    """A version now current, and the chunks of the one it replaced."""

    document: dict[str, Any]
    replaced_chunk_ids: list[str]


@dataclass(frozen=True)
class FailedDocument:
    """A version that failed, and the chunks it had stored by then."""

    document: dict[str, Any]
    chunk_ids: list[str]


@dataclass(frozen=True)
class DeletedDocument:
    """What a delete removed. *document_ids* has a pending update's id too."""

    database_name: str
    document_ids: list[str]
    chunk_ids: list[str]
    scope_removed: bool


class _DocumentConflictError(Exception):
    _state = ""

    def __init__(self, database_name: str, name: str) -> None:
        self.database_name = database_name
        self.name = name
        super().__init__(f"Document {name!r} {self._state}")


class DocumentExistsError(_DocumentConflictError):
    """The scope has a document of this name, and the upload did not say replace."""

    _state = "already exists."


class DocumentInProgressError(_DocumentConflictError):
    """A version of the document is still being processed or deleted."""

    _state = "is still being processed or deleted."


def has_update() -> ColumnElement[bool]:
    """Whether a row has a version waiting to replace it, or that failed to."""
    newer = s.document.alias("newer")
    return exists(select(newer.c.id).where(newer.c.replaces_id == s.document.c.id))


def _select_documents() -> Any:
    return select(
        s.document,
        s.catalog_database.c.name.label("database_name"),
        has_update().label("has_update"),
    ).select_from(
        s.document.join(
            s.catalog_database, s.catalog_database.c.id == s.document.c.database_id
        )
    )


def _busy() -> ColumnElement[bool]:
    """Whether the row is being processed or deleted, on the database's clock.

    A delete that recorded an error or outlived its lease has stopped.
    """
    return case(
        (s.document.c.status.in_(_PROCESSING), True),
        (
            s.document.c.status == DocumentStatus.DELETING.value,
            and_(
                s.document.c.error.is_(None),
                s.document.c.claimed_at > func.now() - DELETE_LEASE,
            ),
        ),
        else_=False,
    )


def _lock_versions(*where: ColumnElement[bool]) -> list[dict[str, Any]]:
    """Lock a document's versions, the current one first, and return them.

    Always in that order, so two transactions on one document cannot deadlock.
    Read twice because the first statement does not see an update inserted while
    it waited: inserting one takes the current version's lock, which is held
    here by the second.
    """
    query = (
        select(s.document, _busy().label("busy"))
        .where(*where)
        .order_by(s.document.c.replaces_id.is_not(None), s.document.c.id)
        .with_for_update()
    )
    store().query_read(query)
    return store().query_read(query)


# -- upload -------------------------------------------------------------------


def create_document(
    *,
    document_id: str,
    database_name: str,
    name: str,
    file_name: str,
    file_type: str,
    size_bytes: int,
    sha256: str,
    uploaded_by: str | None,
    replace: bool,
) -> dict[str, Any]:
    """Queue an uploaded file, creating its scope if it is new.

    A name already in the scope needs *replace*. Without it, nothing is written:
    a current version that is ready and has the same *sha256* is returned, its
    ``id`` not *document_id*, and any other raises :class:`DocumentExistsError`.
    With it even the same file is read again, as the page reader or a parser
    may have changed since. Either way :class:`DocumentInProgressError` is
    raised while any version is being processed or deleted. A refused upload
    writes nothing, not even the scope.

    A replacement waits beside the current version, whatever that one's status.
    It takes the place of an earlier replacement that failed.
    """
    values = {
        "id": document_id,
        "name": name,
        "file_name": file_name,
        "file_type": file_type,
        "size_bytes": size_bytes,
        "sha256": sha256,
        "status": DocumentStatus.QUEUED.value,
        "uploaded_by": uploaded_by,
    }
    with write_transaction():
        # Not bounded: a reset of the scope is waited out, however long it takes.
        wait_for_reset(database_name)
        try:
            with bounded_lock_waits():
                for _ in range(_CREATE_ATTEMPTS):
                    created = _create(database_name, values, replace=replace)
                    if created is not None:
                        return created
        except LockWaitExceeded:
            raise DocumentInProgressError(database_name, name) from None
        raise RuntimeError(
            f"could not create document {name!r} in {database_name!r}: its row "
            "kept changing between the lookup and the insert"
        )


def _create(
    database_name: str, values: Mapping[str, Any], *, replace: bool
) -> dict[str, Any] | None:
    """One try at :func:`create_document`; ``None`` when another write got between."""
    store().query_write(
        insert(s.catalog_database)
        .values(name=database_name)
        .on_conflict_do_nothing(index_elements=[s.catalog_database.c.name])
    )
    # Locked, so a delete emptying the scope cannot remove it before the insert.
    scope = store().query_read(
        select(s.catalog_database.c.id)
        .where(s.catalog_database.c.name == database_name)
        .with_for_update(read=True, key_share=True)
    )
    if not scope:
        return None
    database_id = str(scope[0]["id"])

    versions = _lock_versions(
        s.document.c.database_id == database_id, s.document.c.name == values["name"]
    )
    replacing: dict[str, Any] = {}
    if versions:
        current, *updates = versions
        # An update whose delete stopped may still have vectors, and only
        # finishing that delete clears them, so it is not dropped here.
        if any(version["busy"] for version in versions) or any(
            row["status"] == DocumentStatus.DELETING.value for row in updates
        ):
            raise DocumentInProgressError(database_name, values["name"])
        if not replace:
            if (
                current["status"] == DocumentStatus.READY.value
                and current["sha256"] == values["sha256"]
            ):
                return get_document(str(current["id"]))
            raise DocumentExistsError(database_name, values["name"])
        for failed in updates:
            store().query_write(
                delete(s.document).where(s.document.c.id == failed["id"])
            )
        replacing = {
            "replaces_id": current["id"],
            "document_key": current["document_key"],
        }
    created = store().query_write(
        insert(s.document)
        .values(database_id=database_id, **values, **replacing)
        .on_conflict_do_nothing()
        .returning(s.document.c.id)
    )
    return get_document(str(created[0]["id"])) if created else None


# -- reads --------------------------------------------------------------------


def get_document(document_id: str) -> dict[str, Any] | None:
    rows = store().query_read(_select_documents().where(s.document.c.id == document_id))
    return rows[0] if rows else None


def get_current_by_key(document_key: str) -> dict[str, Any] | None:
    """The document's current version, whatever its status, not a pending update."""
    rows = store().query_read(
        _select_documents().where(
            s.document.c.document_key == document_key,
            s.document.c.replaces_id.is_(None),
        )
    )
    return rows[0] if rows else None


def list_documents() -> list[dict[str, Any]]:
    """Every version, newest first; one with ``replaces_id`` is an update."""
    return store().query_read(
        _select_documents().order_by(s.document.c.uploaded_at.desc(), s.document.c.id)
    )


def processing_document_ids() -> set[str]:
    """The documents whose uploaded file is still needed."""
    rows = store().query_read(
        select(s.document.c.id).where(s.document.c.status.in_(_PROCESSING))
    )
    return {str(row["id"]) for row in rows}


def get_chunks(document_id: str) -> list[dict[str, Any]]:
    """One version's chunks, in reading order."""
    return store().query_read(
        select(s.document_chunk)
        .where(s.document_chunk.c.document_id == document_id)
        .order_by(s.document_chunk.c.ordinal)
    )


def find_chunk(document_id: str, content_hash: str) -> dict[str, Any] | None:
    """The chunk embedded from that text; the first, when the document repeats it."""
    rows = store().query_read(
        select(s.document_chunk)
        .where(
            s.document_chunk.c.document_id == document_id,
            s.document_chunk.c.content_hash == content_hash,
        )
        .order_by(s.document_chunk.c.ordinal)
        .limit(1)
    )
    return rows[0] if rows else None


def get_chunk_at(document_id: str, ordinal: int) -> dict[str, Any] | None:
    rows = store().query_read(
        select(s.document_chunk).where(
            s.document_chunk.c.document_id == document_id,
            s.document_chunk.c.ordinal == ordinal,
        )
    )
    return rows[0] if rows else None


def get_chunks_by_ids(ids: Sequence[str]) -> list[dict[str, Any]]:
    """The chunks that exist among *ids*, in the order asked for.

    Of any version: a pending update's vectors are written before it is ready,
    so a search has to check the document's status itself.
    """
    if not ids:
        return []
    rows = store().query_read(
        select(s.document_chunk).where(s.document_chunk.c.id.in_(list(ids)))
    )
    by_id = {str(row["id"]): row for row in rows}
    return [by_id[chunk_id] for chunk_id in dict.fromkeys(ids) if chunk_id in by_id]


def _chunk_ids(document_ids: Sequence[str]) -> list[str]:
    rows = store().query_read(
        select(s.document_chunk.c.id)
        .where(s.document_chunk.c.document_id.in_(list(document_ids)))
        .order_by(s.document_chunk.c.document_id, s.document_chunk.c.ordinal)
    )
    return [str(row["id"]) for row in rows]


# -- processing ---------------------------------------------------------------


def claim_next_document(
    *, stale_after_seconds: float, file_types: Collection[str] | None = None
) -> dict[str, Any] | None:
    """Take the oldest document waiting to be processed, as ``parsing``.

    Only one of *file_types*, when given.

    Waiting is ``queued``, or claimed by a worker whose last heartbeat is more
    than *stale_after_seconds* old. ``SKIP LOCKED``, so two workers never take
    the same row. Returns ``None`` when nothing waits.

    The row carries ``stale_chunk_ids``: chunks an earlier attempt stored, whose
    vectors the caller deletes before it stores its own. They are kept until
    :func:`store_chunks`, so an attempt that dies first leaves them to be found.

    ``attempts`` counts this one. Giving up is the caller's to decide.
    """
    waiting = (
        select(s.document.c.id)
        .where(
            or_(
                s.document.c.status == DocumentStatus.QUEUED.value,
                and_(
                    s.document.c.status.in_(_WORKING),
                    s.document.c.heartbeat_at
                    < func.now() - timedelta(seconds=stale_after_seconds),
                ),
            ),
            true() if file_types is None else s.document.c.file_type.in_(file_types),
        )
        .order_by(s.document.c.uploaded_at, s.document.c.id)
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    # One transaction, so the row is still locked when it is read back.
    with write_transaction():
        claimed = store().query_write(
            update(s.document)
            .where(s.document.c.id == waiting)
            .values(
                status=DocumentStatus.PARSING.value,
                claimed_at=func.clock_timestamp(),
                heartbeat_at=func.now(),
                attempts=s.document.c.attempts + 1,
            )
            .returning(s.document.c.id)
        )
        if not claimed:
            return None
        document_id = str(claimed[0]["id"])
        document = get_document(document_id)
        if document is None:
            raise RuntimeError(f"document {document_id} was claimed and is not there")
        return {**document, "stale_chunk_ids": _chunk_ids([document_id])}


def _this_attempt(document: Mapping[str, Any]) -> ColumnElement[bool]:
    """The row, while it is still *document*'s processing attempt."""
    return and_(
        s.document.c.id == document["id"],
        s.document.c.status.in_(_WORKING),
        s.document.c.claimed_at == document["claimed_at"],
    )


def _write_attempt(document: Mapping[str, Any], **values: Any) -> bool:
    """Write to the attempt's row and keep it locked; ``False`` when it was lost.

    The row is locked first, by a statement of its own: an update works out its
    values before it waits for a lock, so even ``clock_timestamp()`` would store
    the time the wait began.
    """
    with write_transaction():
        held = store().query_read(
            select(s.document.c.id)
            .where(_this_attempt(document))
            .with_for_update(key_share=True)
        )
        if held:
            store().query_write(
                update(s.document)
                .where(s.document.c.id == document["id"])
                .values(**values)
            )
    if not held:
        logger.warning(
            "Document %s was taken over, deleted or reset; dropping a late write",
            document["id"],
        )
    return bool(held)


def heartbeat_document(document: Mapping[str, Any]) -> bool:
    """Mark the attempt alive. ``False`` when it no longer has the row."""
    return _write_attempt(document, heartbeat_at=func.clock_timestamp())


def holds_document(document: Mapping[str, Any]) -> bool:
    """Whether the attempt still has the row, asked before writing vectors.

    Only inside a write transaction, and raises outside one: the row stays
    locked until it ends, so no delete, takeover or reset can come between this
    answer and the vectors written under it.
    """
    if not in_write_transaction():
        raise RuntimeError("holds_document answers only inside write_transaction()")
    # Before the row's lock: a reset takes the two in this order.
    wait_for_reset(document["database_name"])
    return bool(
        store().query_read(
            select(s.document.c.id)
            .where(_this_attempt(document))
            .with_for_update(read=True)
        )
    )


def set_embedding(
    document: Mapping[str, Any],
    *,
    parser: str,
    parser_version: str,
    page_count: int | None,
    picture_count: int,
    pictures_read: int,
    pictures_skipped: int,
) -> dict[str, Any] | None:
    """Record the parse and move on to ``embedding``. ``None`` when the row was lost."""
    with write_transaction():
        wait_for_reset(document["database_name"])
        held = _write_attempt(
            document,
            status=DocumentStatus.EMBEDDING.value,
            heartbeat_at=func.clock_timestamp(),
            parser=parser,
            parser_version=parser_version,
            page_count=page_count,
            picture_count=picture_count,
            pictures_read=pictures_read,
            pictures_skipped=pictures_skipped,
        )
        return get_document(str(document["id"])) if held else None


def store_chunks(
    document: Mapping[str, Any], chunks: Sequence[tuple[str, Chunk]]
) -> bool:
    """Store the version's chunks, each with its id, in place of any it had.

    ``False``, storing nothing, when the attempt lost the row.
    """
    rows = [
        {
            "id": chunk_id,
            "document_id": document["id"],
            "ordinal": chunk.ordinal,
            "kind": chunk.kind.value,
            "content": chunk.content,
            "locator": chunk.locator.to_json(),
            "content_hash": chunk.content_hash,
        }
        for chunk_id, chunk in chunks
    ]
    with write_transaction():
        wait_for_reset(document["database_name"])
        if not _write_attempt(document, heartbeat_at=func.clock_timestamp()):
            return False
        _delete_chunks(str(document["id"]))
        for start in range(0, len(rows), _CHUNK_BATCH):
            store().query_write(
                insert(s.document_chunk).values(rows[start : start + _CHUNK_BATCH])
            )
    return True


def _delete_chunks(document_id: str) -> None:
    store().query_write(
        delete(s.document_chunk).where(s.document_chunk.c.document_id == document_id)
    )


def finish_document(
    document: Mapping[str, Any],
    *,
    embedding_model: str,
    chunk_count: int,
    chunks_reused: int,
) -> FinishedDocument | None:
    """Make the version ready and current, deleting the one it replaces.

    One transaction, so a search finds the old version or the new one and never
    neither. ``None``, changing nothing, when the attempt lost the row. The
    caller deletes the vectors of ``replaced_chunk_ids`` afterwards.
    """
    document_id = str(document["id"])
    with write_transaction():
        wait_for_reset(document["database_name"])
        _lock_versions(s.document.c.document_key == document["document_key"])
        if not _write_attempt(
            document,
            status=DocumentStatus.READY.value,
            error=None,
            embedding_model=embedding_model,
            chunk_count=chunk_count,
            chunks_reused=chunks_reused,
            claimed_at=None,
            heartbeat_at=None,
        ):
            return None
        replaced_chunk_ids: list[str] = []
        # Read now rather than taken from *document*: the version it was to
        # replace may have been deleted since the claim.
        written = get_document(document_id)
        if written is not None and written["replaces_id"] is not None:
            replaced_chunk_ids = _chunk_ids([written["replaces_id"]])
            # The foreign key clears ``replaces_id`` as the old row goes. The
            # other order would have two current versions of one name.
            store().query_write(
                delete(s.document).where(s.document.c.id == written["replaces_id"])
            )
            written = get_document(document_id)
        if written is None:
            raise RuntimeError(f"document {document_id} was finished and is not there")
        return FinishedDocument(written, replaced_chunk_ids)


def fail_document(document: Mapping[str, Any], *, error: str) -> FailedDocument | None:
    """Mark the version failed and drop its chunks, leaving a current one as it was.

    ``None``, changing nothing, when the attempt lost the row. The caller
    deletes the vectors of ``chunk_ids`` afterwards.
    """
    document_id = str(document["id"])
    with write_transaction():
        wait_for_reset(document["database_name"])
        if not _write_attempt(
            document,
            status=DocumentStatus.FAILED.value,
            error=error,
            claimed_at=None,
            heartbeat_at=None,
        ):
            return None
        chunk_ids = _chunk_ids([document_id])
        _delete_chunks(document_id)
        failed = get_document(document_id)
        if failed is None:
            raise RuntimeError(f"document {document_id} was failed and is not there")
        return FailedDocument(failed, chunk_ids)


# -- delete -------------------------------------------------------------------


def hold_for_delete(document_id: str) -> dict[str, Any] | None:
    """Reserve a document for deletion, taking it from a worker processing it.

    Deleting the current version deletes the document, so a pending update is
    held with it; deleting an update leaves the current version alone.

    Returns the row with ``document_ids``, every version held, and
    ``chunk_ids``, whose vectors the caller clears before
    :func:`delete_document`. ``None`` when there is no such document. Raises
    :class:`DocumentInProgressError` while another delete holds it, or while a
    worker is in the middle of a write.
    """
    document = get_document(document_id)
    if document is None:
        return None
    try:
        with write_transaction():
            wait_for_reset(document["database_name"])
            with bounded_lock_waits():
                versions = _lock_versions(
                    s.document.c.document_key == document["document_key"]
                )
            target = next((row for row in versions if row["id"] == document_id), None)
            if target is None:
                return None
            if target["busy"] and target["status"] == DocumentStatus.DELETING.value:
                raise DocumentInProgressError(
                    document["database_name"], document["name"]
                )
            held = versions if target["replaces_id"] is None else [target]
            document_ids = [str(row["id"]) for row in held]
            # ``now()`` is the transaction's, so every version held gets one
            # time and is one attempt.
            store().query_write(
                update(s.document)
                .where(s.document.c.id.in_(document_ids))
                .values(
                    status=DocumentStatus.DELETING.value,
                    error=None,
                    claimed_at=func.now(),
                    heartbeat_at=None,
                )
            )
            row = get_document(document_id)
            if row is None:
                raise RuntimeError(f"document {document_id} was held and is not there")
            return {
                **row,
                "document_ids": document_ids,
                "chunk_ids": _chunk_ids(document_ids),
            }
    except LockWaitExceeded:
        raise DocumentInProgressError(
            document["database_name"], document["name"]
        ) from None


def _this_hold(held: Mapping[str, Any]) -> ColumnElement[bool]:
    """The versions still held by the delete that *held* describes."""
    return and_(
        s.document.c.id.in_(held["document_ids"]),
        s.document.c.status == DocumentStatus.DELETING.value,
        s.document.c.claimed_at == held["claimed_at"],
    )


def delete_document(held: Mapping[str, Any]) -> DeletedDocument | None:
    """Delete a held document, and its scope if now empty.

    *held* is what :func:`hold_for_delete` returned. ``None``, deleting nothing,
    when that hold is no longer on the row. An update uploaded after a hold ran
    out is not part of it, and becomes the current version.
    """
    database_name = str(held["database_name"])
    database_id = str(held["database_id"])
    # Asked before the transaction, so a slow Vault holds no locks.
    keep_scope = scope_in_vault(database_name)
    with write_transaction():
        wait_for_reset(database_name)
        # The scope before the versions, as an upload takes them.
        store().query_read(
            select(s.catalog_database.c.id)
            .where(s.catalog_database.c.id == database_id)
            .with_for_update()
        )
        versions = _lock_versions(_this_hold(held))
        if held["id"] not in {row["id"] for row in versions}:
            return None
        document_ids = [str(row["id"]) for row in versions]
        store().query_write(delete(s.document).where(s.document.c.id.in_(document_ids)))
        scope_removed = not keep_scope and delete_scope_if_empty(database_id)
    return DeletedDocument(
        database_name=database_name,
        document_ids=document_ids,
        chunk_ids=list(held["chunk_ids"]),
        scope_removed=scope_removed,
    )


def fail_delete(held: Mapping[str, Any], *, error: str) -> dict[str, Any] | None:
    """Record why a delete stopped, leaving the document ``deleting``.

    Some of its vectors may be gone, so it does not go back to ready; it is
    deleted again, or replaced. ``None`` when the hold is no longer on the row.
    """
    with write_transaction():
        wait_for_reset(held["database_name"])
        written = store().query_write(
            update(s.document)
            .where(_this_hold(held))
            .values(error=error)
            .returning(s.document.c.id)
        )
        if held["id"] not in {row["id"] for row in written}:
            return None
        return get_document(str(held["id"]))
