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
transcripts, no connection, no zone, nothing curated on the row -- the scope
row goes too, so a conversation-only scope does not outlive its conversations
as an empty database in every picker.

**One attempt at a time.** The upload row is the reservation: starting an
upload takes it under a row lock, and so does starting a delete, which holds
it as ``deleting`` while the vectors are cleared. A transcript held either way,
or having its graph built, cannot be replaced or deleted. Its start time is the
attempt's identity, so an attempt that outlived its lease and was taken over
cannot write its outcome onto the row that replaced it.

Reserving and recording an outcome both wait out a reset of the scope
(:mod:`auto_ontology.dal.scope_lock`), so an upload is never marked ingested
with vectors a reset is about to delete.

**The graph build's queue** is the table itself: an ``ingested`` row is
waiting for its graph. The worker claims one at a time and keeps a heartbeat
on it while it builds, so a build left by a process that died is claimed
again once the heartbeat is :data:`BUILD_LEASE` old -- nothing about the queue
lives only in memory.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, get_args

from sqlalchemy import (
    ColumnElement,
    and_,
    case,
    delete,
    exists,
    func,
    select,
    update,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.connectors.vault import has_secret
from auto_ontology.dal import schema as s
from auto_ontology.dal.groups import account_name_expr
from auto_ontology.dal.schema import ConversationOrigin, ConversationUploadStatus
from auto_ontology.dal.scope_lock import wait_for_reset
from auto_ontology.dal.sql_fragments import name_contains
from auto_ontology.dal.session import in_write_transaction, store, write_transaction

logger = logging.getLogger(__name__)

__all__ = [
    "BUILD_LEASE",
    "DELETE_LEASE",
    "INGEST_LEASE",
    "LOCK_WAIT",
    "NO_FILE_TYPE",
    "UPLOAD_SORTS",
    "UPLOAD_STATES",
    "BuildSupersededError",
    "DeletedUpload",
    "LostIngestAttempt",
    "NotBuildableError",
    "StartedUpload",
    "UploadConflictError",
    "claim_next_build",
    "count_uploads",
    "delete_conversation_graph",
    "delete_upload",
    "fail_build",
    "fail_delete",
    "fail_upload",
    "find_database_name",
    "finish_build",
    "finish_ingest",
    "get_upload",
    "heartbeat_build",
    "hold_for_delete",
    "holding_delete",
    "holds_build",
    "in_progress",
    "list_uploads",
    "lock_ingest_attempt",
    "page_uploads",
    "request_rebuild",
    "start_upload",
    "transcript_owners",
    "upload_summary",
    "uploader_files",
]

#: How long an ``ingesting`` row holds its transcript. Ingest runs inside the
#: upload request, so a row older than any request can live was left by a
#: process that died, and holding the transcript past that would lock it for
#: good.
INGEST_LEASE = timedelta(hours=1)

#: How long a ``building`` row holds its transcript after its last heartbeat.
#: Several missed heartbeats, so a slow store write does not hand a live build
#: to a second worker.
BUILD_LEASE = timedelta(minutes=5)

#: How long a ``deleting`` row holds its transcript. Clearing three vector
#: collections takes seconds; a hold this old was left by a delete that died,
#: and the transcript should not stay locked for an ingest's lease after it.
DELETE_LEASE = timedelta(minutes=10)

_LEASES = {
    ConversationUploadStatus.INGESTING.value: INGEST_LEASE,
    ConversationUploadStatus.DELETING.value: DELETE_LEASE,
}

#: Tries at reserving a transcript whose row a delete removes in between.
_RESERVE_ATTEMPTS = 3

#: How long a reserve or a delete waits for a row another attempt has locked
#: before it is told the transcript is busy. A delete clearing vectors holds
#: its row for seconds; a request should not hang behind it.
LOCK_WAIT = timedelta(seconds=5)
_LOCK_WAIT_MS = int(LOCK_WAIT.total_seconds() * 1000)
_LOCK_NOT_AVAILABLE = "55P03"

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
    s.conversation_upload.c.build_heartbeat_at,
    s.conversation_upload.c.build_claimed_at,
    s.conversation_upload.c.origin,
    s.conversation_upload.c.source_version,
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
    """The transcript is taken: it exists unasked-for, is busy, is another user's,
    or holds a newer version of the source than the write would."""

    def __init__(
        self,
        database_name: str,
        conversation_id: str,
        *,
        in_progress: bool,
        owned_by_another: bool = False,
        superseded: bool = False,
    ) -> None:
        self.database_name = database_name
        self.conversation_id = conversation_id
        self.in_progress = in_progress
        self.owned_by_another = owned_by_another
        self.superseded = superseded
        if owned_by_another:
            state = "belongs to another user."
        elif superseded:
            state = "already holds a newer version of its source."
        elif in_progress:
            state = "is still being ingested, built or deleted."
        else:
            state = "already exists."
        super().__init__(
            f"Conversation {conversation_id!r} in {database_name!r} {state}"
        )


class BuildSupersededError(Exception):
    """A build's claim ended while it ran -- taken over, deleted or reset.

    Raised by the build itself, before a write, once :func:`holds_build` says
    the row is no longer its attempt's; nothing after that is written.
    """


class NotBuildableError(Exception):
    """The upload has no ingested turns to build a graph from."""


def in_progress(upload: Mapping[str, Any]) -> bool:
    """Whether *upload* is an ingest, a build or a delete still inside its lease.

    A delete that recorded an error has stopped: deleting it again may start now.
    Measured on the database's clock, as :func:`claim_next_build` measures a
    lapsed build: on two clocks a skew would let a build be taken over while
    it still counts as running here, or the reverse.
    """
    now = store().query_read(select(func.now().label("now")))[0]["now"]
    if upload["status"] == ConversationUploadStatus.BUILDING.value:
        heartbeat = upload["build_heartbeat_at"]
        return heartbeat is not None and bool(heartbeat > now - BUILD_LEASE)
    if upload["status"] == ConversationUploadStatus.DELETING.value and upload["error"]:
        return False
    lease = _LEASES.get(upload["status"])
    if lease is None:
        return False
    return bool(upload["uploaded_at"] > now - lease)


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
    origin: str = ConversationOrigin.UPLOAD.value,
    source_version: datetime | None = None,
) -> StartedUpload:
    """Reserve the transcript as ``ingesting``, creating its scope if it is new.

    Raises :class:`UploadConflictError`, writing nothing, when the transcript
    is already in the scope and *replace* is false, or when it is still
    ingesting or building. "Already in the scope" is an upload row or turns alone: a
    transcript ingested outside the app has no row, and uploading over it
    unasked would replace it just the same.

    Two uploads of one transcript at once meet at the unique constraint, and
    the second waits there for the first to commit; it then finds the row and
    is refused, so exactly one of them ingests. A deliberate replace takes the
    row over, and the row then describes the file now being ingested.

    *uploaded_by* owns the transcript, and only they may replace it: a
    transcript another user owns is refused even with *replace*, since taking
    the row over would hand them its memory. One with no owner is anyone's to
    claim.

    *source_version* is how new the source was when its turns were read
    (``conversation_upload.source_version``). Replacing a row that holds a
    newer one is refused, superseded, under the row's lock: the write would put
    back an older copy of what the row already has.
    """
    values = {
        "file_name": file_name,
        "size_bytes": size_bytes,
        "turns": 0,
        "status": ConversationUploadStatus.INGESTING.value,
        "error": None,
        "uploaded_by": uploaded_by,
        "graph_built_at": None,
        "build_heartbeat_at": None,
        "build_claimed_at": None,
        "origin": origin,
        "source_version": source_version,
    }
    for _ in range(_RESERVE_ATTEMPTS):
        with write_transaction():
            started = _reserve(database_name, conversation_id, values, replace=replace)
        if started is not None:
            return started
    raise RuntimeError(
        f"could not reserve {conversation_id!r} in {database_name!r}: its upload "
        "row kept being deleted between the insert and the lock"
    )


def _reserve(
    database_name: str,
    conversation_id: str,
    values: Mapping[str, Any],
    *,
    replace: bool,
) -> StartedUpload | None:
    """One try at :func:`start_upload`; ``None`` when a delete removed the row."""
    # Not bounded: a reset of the scope is waited out, however long it takes.
    wait_for_reset(database_name)
    try:
        with _bounded_lock_waits():
            return _take_row(database_name, conversation_id, values, replace=replace)
    except _LockWaitExceeded:
        raise UploadConflictError(
            database_name, conversation_id, in_progress=True
        ) from None


def _take_row(
    database_name: str,
    conversation_id: str,
    values: Mapping[str, Any],
    *,
    replace: bool,
) -> StartedUpload | None:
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
        if existing is None:
            return None
        upload_id = str(existing["id"])
        replacing = True
        if existing["uploaded_by"] not in (None, values["uploaded_by"]):
            raise UploadConflictError(
                database_name,
                conversation_id,
                in_progress=False,
                owned_by_another=True,
            )
        if in_progress(existing):
            raise UploadConflictError(database_name, conversation_id, in_progress=True)
        held, writing = existing["source_version"], values["source_version"]
        if held is not None and writing is not None and writing < held:
            raise UploadConflictError(
                database_name, conversation_id, in_progress=False, superseded=True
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


def transcript_owners(
    database_name: str, conversation_ids: Sequence[str]
) -> dict[str, str | None]:
    """Who owns each of *conversation_ids* that has an upload row in the scope.

    An id with no row is absent; one whose row has no owner maps to ``None``.
    """
    if not conversation_ids:
        return {}
    rows = store().query_read(
        select(
            s.conversation_upload.c.conversation_id, s.conversation_upload.c.uploaded_by
        )
        .select_from(
            s.conversation_upload.join(
                s.catalog_database,
                s.catalog_database.c.id == s.conversation_upload.c.database_id,
            )
        )
        .where(
            s.catalog_database.c.name == database_name,
            s.conversation_upload.c.conversation_id.in_(list(conversation_ids)),
        )
    )
    return {str(row["conversation_id"]): row["uploaded_by"] for row in rows}


def uploader_files(
    owner: str,
    conversation_ids: Sequence[str],
    *,
    database_name: str | None = None,
) -> list[dict[str, str]]:
    """The files *owner* uploaded under one of *conversation_ids*, in any scope or one.

    Each is its ``database_name``, ``conversation_id`` and ``file_name``: which
    file made a transcript is what tells the uploader's own copy of a file
    apart from another of their files whose name it happens to share. Uploaded
    files only: an app chat is not a file anyone re-uploads.
    """
    if not conversation_ids:
        return []
    upload = s.conversation_upload
    query = (
        select(
            s.catalog_database.c.name.label("database_name"),
            upload.c.conversation_id,
            upload.c.file_name,
        )
        .select_from(
            upload.join(
                s.catalog_database,
                s.catalog_database.c.id == upload.c.database_id,
            )
        )
        .where(
            upload.c.uploaded_by == owner,
            upload.c.origin == ConversationOrigin.UPLOAD.value,
            upload.c.conversation_id.in_(list(conversation_ids)),
        )
        .order_by(s.catalog_database.c.name, upload.c.conversation_id)
    )
    if database_name is not None:
        query = query.where(s.catalog_database.c.name == database_name)
    return [
        {
            "database_name": str(row["database_name"]),
            "conversation_id": str(row["conversation_id"]),
            "file_name": str(row["file_name"]),
        }
        for row in store().query_read(query)
    ]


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


_ATTEMPT = (
    s.conversation_upload.c.id,
    s.conversation_upload.c.status,
    s.conversation_upload.c.turns,
    s.conversation_upload.c.uploaded_at,
    s.conversation_upload.c.build_heartbeat_at,
    s.conversation_upload.c.error,
    s.conversation_upload.c.uploaded_by,
    s.conversation_upload.c.source_version,
)


class _LockWaitExceeded(Exception):
    """Another transaction kept the row locked longer than :data:`LOCK_WAIT`."""


@contextmanager
def _bounded_lock_waits() -> Iterator[None]:
    """Wait at most :data:`LOCK_WAIT` on any lock for the rest of the transaction.

    A delete holds its row while it clears vectors in another store, then
    deletes it before committing; a request meeting it -- at the row's lock,
    or at an insert of the key being deleted -- is told the transcript is
    busy rather than held for that long. A wait cut short ends the
    transaction, so nothing after it in the block runs.
    """
    store().query_write(
        select(func.set_config("lock_timeout", f"{_LOCK_WAIT_MS}ms", True))
    )
    try:
        yield
    except OperationalError as exc:
        if getattr(exc.orig, "sqlstate", None) == _LOCK_NOT_AVAILABLE:
            raise _LockWaitExceeded from exc
        raise


def _lock_upload(database_id: str, conversation_id: str) -> dict[str, Any] | None:
    rows = store().query_read(
        select(*_ATTEMPT)
        .where(
            s.conversation_upload.c.database_id == database_id,
            s.conversation_upload.c.conversation_id == conversation_id,
        )
        .with_for_update()
    )
    return rows[0] if rows else None


def _lock_upload_by_id(upload_id: str) -> dict[str, Any] | None:
    rows = store().query_read(
        select(*_ATTEMPT)
        .where(s.conversation_upload.c.id == upload_id)
        .with_for_update()
    )
    return rows[0] if rows else None


def _set_status(upload: Mapping[str, Any], **values: Any) -> dict[str, Any] | None:
    """Write the outcome of *upload*'s attempt, unless another has taken the row.

    Returns ``None`` when it has -- the row describes a later file now -- or
    when the row is gone, deleted or reset away with its scope. The row read
    back is the one this write changed: the update's lock is held until it is
    read.
    """
    with write_transaction():
        wait_for_reset(upload["database_name"])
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
                "Upload %s was taken over, deleted or reset; not recording %s",
                upload["id"],
                values.get("status"),
            )
            return None
        return get_upload(str(upload["id"]))


class LostIngestAttempt(Exception):
    """The transcript no longer belongs to this ingest attempt."""


def lock_ingest_attempt(upload: Mapping[str, Any]) -> None:
    """Keep this ingest attempt current for the caller’s write transaction."""
    if not in_write_transaction():
        raise RuntimeError("lock_ingest_attempt requires a write_transaction()")
    wait_for_reset(upload["database_name"])
    current = _lock_upload_by_id(str(upload["id"]))
    if (
        current is None
        or current["status"] != ConversationUploadStatus.INGESTING.value
        or current["uploaded_at"] != upload["uploaded_at"]
        or current["uploaded_by"] != upload["uploaded_by"]
    ):
        raise LostIngestAttempt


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


def fail_delete(held: Mapping[str, Any], *, error: str) -> dict[str, Any] | None:
    """Record why the delete of *held* stopped, leaving the row ``deleting``.

    Some of its vectors may be gone, so it is not rebuilt; it is deleted again.
    """
    return _set_status(
        held, status=ConversationUploadStatus.DELETING.value, error=error
    )


def claim_next_build() -> dict[str, Any] | None:
    """Take the oldest upload waiting for its graph, as ``building``.

    Waiting is ``ingested``, or ``building`` with a heartbeat past
    :data:`BUILD_LEASE` -- a build whose worker died. ``SKIP LOCKED``, so two
    workers never take the same row. Returns ``None`` when nothing waits.

    Each claim is a new build attempt, ``build_claimed_at``: a build taken
    over while it still ran writes nothing more to the row.
    """
    stale = func.now() - BUILD_LEASE
    upload = s.conversation_upload
    waiting = (
        select(upload.c.id)
        .where(
            (upload.c.status == ConversationUploadStatus.INGESTED.value)
            | and_(
                upload.c.status == ConversationUploadStatus.BUILDING.value,
                func.coalesce(upload.c.build_heartbeat_at, upload.c.uploaded_at)
                < stale,
            )
        )
        .order_by(upload.c.uploaded_at, upload.c.id)
        .limit(1)
        .with_for_update(skip_locked=True)
        .scalar_subquery()
    )
    # One transaction, so the row is still locked when it is read back: read
    # after the commit, it could already carry a later worker's claim.
    with write_transaction():
        claimed = store().query_write(
            update(upload)
            .where(upload.c.id == waiting)
            .values(
                status=ConversationUploadStatus.BUILDING.value,
                build_heartbeat_at=func.now(),
                build_claimed_at=func.clock_timestamp(),
                error=None,
            )
            .returning(upload.c.id)
        )
        return get_upload(str(claimed[0]["id"])) if claimed else None


def _this_build(upload: Mapping[str, Any]) -> Any:
    """The row, while it is still *upload*'s build attempt."""
    return and_(
        s.conversation_upload.c.id == upload["id"],
        s.conversation_upload.c.status == ConversationUploadStatus.BUILDING.value,
        s.conversation_upload.c.build_claimed_at == upload["build_claimed_at"],
    )


def holds_build(upload: Mapping[str, Any]) -> bool:
    """Whether *upload*'s build attempt still has the row.

    For a build to ask before it writes: one taken over, deleted or reset
    while it ran must not write over what replaced it. Only inside a write
    transaction, and raises outside one: the answer is only good while the
    locks it takes are held, and they end with the transaction. Until then the
    row is locked ``FOR SHARE``, so the claim cannot move between this answer
    and the writes after it -- a takeover skips the row, and a delete waits --
    and a reset of the scope waits too.

    Waits out a reset of the scope first, as the build's outcome write does:
    the reset takes its lock and then the row, so taking them the other way
    round would deadlock against it.
    """
    if not in_write_transaction():
        raise RuntimeError("holds_build answers only inside write_transaction()")
    wait_for_reset(upload["database_name"])
    held = store().query_read(
        select(s.conversation_upload.c.id)
        .where(_this_build(upload))
        .with_for_update(read=True)
    )
    return bool(held)


def heartbeat_build(upload: Mapping[str, Any]) -> bool:
    """Mark *upload*'s build alive. ``False`` when it is no longer this build's."""
    written = store().query_write(
        update(s.conversation_upload)
        .where(_this_build(upload))
        .values(build_heartbeat_at=func.now())
        .returning(s.conversation_upload.c.id)
    )
    return bool(written)


def _set_build_status(
    upload: Mapping[str, Any], **values: Any
) -> dict[str, Any] | None:
    """Write the outcome of *upload*'s build, unless another attempt has the row.

    Returns ``None`` when one has -- a later claim, a replace or a delete -- or
    when the row is gone.
    """
    with write_transaction():
        wait_for_reset(upload["database_name"])
        written = store().query_write(
            update(s.conversation_upload)
            .where(_this_build(upload))
            .values(build_heartbeat_at=None, build_claimed_at=None, **values)
            .returning(s.conversation_upload.c.id)
        )
        if not written:
            logger.warning(
                "The build of upload %s was taken over, deleted or reset; "
                "not recording %s",
                upload["id"],
                values.get("status"),
            )
            return None
        return get_upload(str(upload["id"]))


def finish_build(upload: Mapping[str, Any]) -> dict[str, Any] | None:
    """Mark the graph built. Retrieval does not wait on this; its rows already answer."""
    return _set_build_status(
        upload,
        status=ConversationUploadStatus.READY.value,
        error=None,
        graph_built_at=func.now(),
    )


def fail_build(upload: Mapping[str, Any], *, error: str) -> dict[str, Any] | None:
    """Mark the build failed. The turns are kept: a rebuild reads them."""
    return _set_build_status(
        upload, status=ConversationUploadStatus.FAILED.value, error=error
    )


def request_rebuild(upload_id: str) -> dict[str, Any] | None:
    """Queue *upload_id*'s graph to be built again. ``None`` when there is no such upload.

    Raises :class:`UploadConflictError` while it is being processed, and
    :class:`NotBuildableError` when its ingest never finished: there are no
    turns to build from, and the remedy is uploading it again. One already
    waiting is left as it is. Back at ``ingested``, a graph already built
    still answers until the new build replaces it.
    """
    with write_transaction():
        locked = _lock_upload_by_id(upload_id)
        current = get_upload(upload_id) if locked is not None else None
        if locked is None or current is None:
            return None
        if in_progress(locked):
            raise UploadConflictError(
                current["database_name"], current["conversation_id"], in_progress=True
            )
        if locked["status"] == ConversationUploadStatus.INGESTED.value:
            return current
        # A delete that stopped or died part way may have cleared some of the
        # turns' vectors; what is left is not this transcript, so finish
        # deleting it instead.
        if locked["status"] == ConversationUploadStatus.DELETING.value:
            raise NotBuildableError(
                f"Conversation {current['conversation_id']!r} was being deleted "
                "when its delete stopped; delete it again."
            )
        # A failed ingest is the failed row without turns; a dead one is still
        # ``ingesting``. Either way the turns may be partly written.
        if (
            locked["turns"] == 0
            or locked["status"] == ConversationUploadStatus.INGESTING.value
        ):
            raise NotBuildableError(
                f"Conversation {current['conversation_id']!r} has no ingested "
                "turns to build from; upload it again with replace=true."
            )
        store().query_write(
            update(s.conversation_upload)
            .where(s.conversation_upload.c.id == upload_id)
            .values(
                status=ConversationUploadStatus.INGESTED.value,
                error=None,
                build_heartbeat_at=None,
                build_claimed_at=None,
            )
        )
        return get_upload(upload_id)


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


#: What the uploaded-files page can be ordered by.
UploadSort = Literal["name", "type", "status", "size", "uploaded_by", "uploaded_at"]
UPLOAD_SORTS: tuple[str, ...] = get_args(UploadSort)

#: The file-type filter's value for a name without an extension. Types are
#: upper case, so no extension can be mistaken for it.
NO_FILE_TYPE = "none"

#: What the page tells apart about an upload, in the order an upload moves
#: through them; the status sort follows this order. Finer than ``status``: a
#: failure says whether the ingest or the build failed, an ingest past its
#: lease is stalled, and a delete that recorded an error has stopped.
UPLOAD_STATES = (
    "ingesting",
    "ingest_stalled",
    "ingested",
    "building",
    "ready",
    "build_failed",
    "ingest_failed",
    "deleting",
    "delete_failed",
)

#: The states still on their way somewhere without anyone acting.
_PROCESSING_STATES = frozenset({"ingesting", "ingested", "building", "deleting"})


def _file_type() -> ColumnElement[str]:
    """The extension in upper case (``CSV``), or :data:`NO_FILE_TYPE`.

    The letters, digits, ``_`` and ``-`` after the last dot, when something
    precedes the dot: ``.env`` is a name without an extension, as on the page.
    So is ``report.data,old``, whose type a comma-separated filter could not
    carry.
    """
    return func.coalesce(
        func.upper(
            func.substring(s.conversation_upload.c.file_name, _EXTENSION_PATTERN)
        ),
        NO_FILE_TYPE,
    )


#: A name ending in an extension, captured; the page reads names the same way.
_EXTENSION_PATTERN = r"^.+\.([A-Za-z0-9_-]+)$"


def _base_name() -> ColumnElement[str]:
    """The file name without the extension :func:`_file_type` reads."""
    return func.regexp_replace(
        s.conversation_upload.c.file_name, r"^(.+)\.[A-Za-z0-9_-]+$", r"\1"
    )


def _state() -> ColumnElement[str]:
    """The upload's entry in :data:`UPLOAD_STATES`, on the database's clock."""
    upload = s.conversation_upload.c
    return case(
        (
            and_(
                upload.status == ConversationUploadStatus.DELETING.value,
                upload.error.is_not(None),
            ),
            "delete_failed",
        ),
        (
            and_(
                upload.status == ConversationUploadStatus.INGESTING.value,
                upload.uploaded_at < func.now() - INGEST_LEASE,
            ),
            "ingest_stalled",
        ),
        (
            and_(
                upload.status == ConversationUploadStatus.FAILED.value,
                upload.turns > 0,
            ),
            "build_failed",
        ),
        (upload.status == ConversationUploadStatus.FAILED.value, "ingest_failed"),
        else_=upload.status,
    )


def _uploaded_files(
    search: str | None, file_types: Sequence[str], states: Sequence[str]
) -> list[ColumnElement[bool]]:
    """The WHERE for the uploaded files matching every filter given.

    App chats are left out: the ingestion service keeps them in step with the
    chats, and the page lists only what someone uploaded.
    """
    where = [s.conversation_upload.c.origin == ConversationOrigin.UPLOAD.value]
    if search and search.strip():
        where.append(name_contains(s.conversation_upload.c.file_name, search))
    if file_types:
        where.append(_file_type().in_(list(file_types)))
    if states:
        where.append(_state().in_(list(states)))
    return where


def _upload_order(sort_by: str, descending: bool) -> list[Any]:
    """The ORDER BY for *sort_by*; ties fall to the newest upload, then the id.

    ``uploaded_by`` orders by the uploader's account name, case-insensitively,
    with no uploader or a deleted account last either way. Before Prisma has
    installed the account table it falls back to the id, which groups an
    uploader's files but is not alphabetical.
    """
    if sort_by not in UPLOAD_SORTS:
        raise ValueError(f"unknown upload sort {sort_by!r}")
    upload = s.conversation_upload.c
    if sort_by == "uploaded_at":
        key: Any = upload.uploaded_at
        return [key.desc() if descending else key.asc(), upload.id]
    if sort_by == "uploaded_by":
        uploader = account_name_expr(upload.uploaded_by)
        key = upload.uploaded_by if uploader is None else func.lower(uploader)
    elif sort_by == "name":
        key = func.lower(_base_name())
    elif sort_by == "type":
        key = _file_type()
    elif sort_by == "size":
        key = upload.size_bytes
    else:
        key = case(
            {state: rank for rank, state in enumerate(UPLOAD_STATES)},
            value=_state(),
            else_=len(UPLOAD_STATES),
        )
    return [
        key.desc().nulls_last() if descending else key.asc().nulls_last(),
        upload.uploaded_at.desc(),
        upload.id,
    ]


def page_uploads(
    *,
    search: str | None = None,
    file_types: Sequence[str] = (),
    states: Sequence[str] = (),
    sort_by: str = "uploaded_at",
    descending: bool = True,
    skip: int = 0,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """One page of the uploaded files matching the filters, in *sort_by* order.

    *search* is a case-insensitive substring of the file name; *file_types* and
    *states* keep files of any of the given values. Omitting *limit* returns
    every match.
    """
    query = (
        _select_uploads()
        .where(*_uploaded_files(search, file_types, states))
        .order_by(*_upload_order(sort_by, descending))
        .offset(skip)
    )
    if limit is not None:
        query = query.limit(limit)
    return store().query_read(query)


def count_uploads(
    *,
    search: str | None = None,
    file_types: Sequence[str] = (),
    states: Sequence[str] = (),
) -> int:
    """How many uploaded files :func:`page_uploads` would page through."""
    rows = store().query_read(
        select(func.count().label("n"))
        .select_from(s.conversation_upload)
        .where(*_uploaded_files(search, file_types, states))
    )
    return int(rows[0]["n"])


def upload_summary() -> dict[str, Any]:
    """What the page needs about every uploaded file, whatever the filters.

    The file types and states present, for the filters to offer, and how many
    files are still processing, for the page to know whether to look again.
    """
    files = (
        select(_file_type().label("file_type"), _state().label("state"))
        .where(*_uploaded_files(None, (), ()))
        .subquery()
    )
    rows = store().query_read(
        select(files.c.file_type, files.c.state, func.count().label("n")).group_by(
            files.c.file_type, files.c.state
        )
    )
    states = {row["state"] for row in rows}
    return {
        "file_types": sorted({row["file_type"] for row in rows}),
        "states": [state for state in UPLOAD_STATES if state in states],
        "processing": sum(
            int(row["n"]) for row in rows if row["state"] in _PROCESSING_STATES
        ),
    }


def delete_conversation_graph(database_name: str, conversation_id: str) -> int:
    """Delete one transcript's graph nodes and notes; edges cascade. Returns the nodes.

    For a transcript whose turns are about to be rewritten: the graph and the
    notes cite turns by index, a re-ingest renumbers them, and either left in
    place would point retrieval at the wrong turns until it is rebuilt.
    """
    database_ids = select(s.catalog_database.c.id).where(
        s.catalog_database.c.name == database_name
    )
    store().query_write(
        delete(s.conversation_digest).where(
            s.conversation_digest.c.database_id.in_(database_ids),
            s.conversation_digest.c.conversation_id == conversation_id,
        )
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


def hold_for_delete(
    upload_id: str, *, attempt: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    """Reserve an upload for deletion, so no replace can take it meanwhile.

    Returns the held row, which :func:`delete_upload` takes, or ``None`` when
    there is no such upload. Raises :class:`UploadConflictError` while another
    attempt holds it. The hold is a new attempt, as a replace is: a delete that
    dies leaves a row any later delete or replace can take once
    :data:`DELETE_LEASE` runs out.

    With *attempt*, only that attempt's row is held, as it was written: ``None``
    once a later attempt has the row, whose turns are not the ones to delete.
    """
    try:
        with write_transaction():
            return _hold_for_delete(upload_id, attempt)
    except _LockWaitExceeded:
        row = get_upload(upload_id)
        raise UploadConflictError(
            "" if row is None else row["database_name"],
            upload_id if row is None else row["conversation_id"],
            in_progress=True,
        ) from None


def _hold_for_delete(
    upload_id: str, attempt: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    with _bounded_lock_waits():
        rows = store().query_read(
            _select_uploads()
            .where(s.conversation_upload.c.id == upload_id)
            .with_for_update(of=s.conversation_upload)
        )
    if not rows:
        return None
    if attempt is not None and (
        rows[0]["uploaded_at"] != attempt["uploaded_at"]
        or rows[0]["status"] != attempt["status"]
    ):
        return None
    if in_progress(rows[0]):
        raise UploadConflictError(
            rows[0]["database_name"], rows[0]["conversation_id"], in_progress=True
        )
    store().query_write(
        update(s.conversation_upload)
        .where(s.conversation_upload.c.id == upload_id)
        .values(
            status=ConversationUploadStatus.DELETING.value,
            error=None,
            uploaded_at=func.now(),
        )
    )
    return get_upload(upload_id)


@contextmanager
def holding_delete(held: Mapping[str, Any]) -> Iterator[bool]:
    """Keep *held*'s row locked for the block; yields whether the hold is still on it.

    For clearing the vectors, which are in another store and outside any
    transaction here. A delete that outlived :data:`DELETE_LEASE` can find its
    row taken over by a replacement that wrote vectors of its own, and clearing
    by transcript would then take those. Under the lock a takeover waits, so
    what is cleared is what the hold describes; a hold already lost yields
    ``False`` and nothing should be cleared. :func:`delete_upload` may run
    inside the block, in the same transaction.
    """
    with write_transaction():
        locked = store().query_read(
            select(s.conversation_upload.c.id)
            .where(
                s.conversation_upload.c.id == held["id"],
                s.conversation_upload.c.uploaded_at == held["uploaded_at"],
                s.conversation_upload.c.status
                == ConversationUploadStatus.DELETING.value,
            )
            .with_for_update()
        )
        yield bool(locked)


def delete_upload(held: Mapping[str, Any]) -> DeletedUpload | None:
    """Delete a held upload with its turns and graph, and its scope if now empty.

    *held* is what :func:`hold_for_delete` returned. Returns ``None`` when that
    hold is no longer on the row -- it ran out and another attempt took the
    row, or the row is gone -- and deletes nothing then. Rows only: the vectors
    are in another store that cannot join this transaction, so the caller
    clears them first, while the hold keeps the row describing what to clear.
    """
    database = store().query_read(
        select(s.catalog_database.c.id, s.catalog_database.c.connection)
        .select_from(
            s.conversation_upload.join(
                s.catalog_database,
                s.catalog_database.c.id == s.conversation_upload.c.database_id,
            )
        )
        .where(s.conversation_upload.c.id == held["id"])
    )
    if not database:
        return None
    database_id = str(database[0]["id"])
    database_name = str(held["database_name"])
    conversation_id = str(held["conversation_id"])
    keep_scope = database[0]["connection"] is not None or _in_vault(database_name)

    with write_transaction():
        locked = store().query_read(
            select(s.conversation_upload.c.id)
            .where(
                s.conversation_upload.c.id == held["id"],
                s.conversation_upload.c.uploaded_at == held["uploaded_at"],
                s.conversation_upload.c.status
                == ConversationUploadStatus.DELETING.value,
            )
            .with_for_update()
        )
        if not locked:
            return None
        for table in (s.conversation, s.conversation_node, s.conversation_digest):
            store().query_write(
                delete(table).where(
                    table.c.database_id == database_id,
                    table.c.conversation_id == conversation_id,
                )
            )
        store().query_write(
            delete(s.conversation_upload).where(
                s.conversation_upload.c.id == held["id"]
            )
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

    A scope made for an upload holds a name and nothing else. A description,
    a certification, an owner, a dialect or an imported id was put there some
    other way -- the catalog page, a model import, a connection -- and deleting
    the row would lose it, so any of them keeps the scope. So does a Slack
    channel filed under it, which the delete would cascade to.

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
                s.catalog_database.c.description.is_(None),
                s.catalog_database.c.description_certified.is_(False),
                s.catalog_database.c.owner_id.is_(None),
                s.catalog_database.c.dialect.is_(None),
                s.catalog_database.c.imported_id.is_(None),
                ~holds(s.catalog_schema),
                ~holds(s.conversation),
                ~holds(s.conversation_node),
                ~holds(s.conversation_upload),
                ~holds(s.zone_target),
                ~holds(s.slack_channel_sync),
            )
        )
        .returning(s.catalog_database.c.id)
    )
    return bool(rows)
