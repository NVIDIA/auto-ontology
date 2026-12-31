# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uploaded files on disk, from their arrival until their document is done.

A file is only needed while its document is processed, and is deleted then. It
is named by the document's id and detected type, never by what the uploader
called it, so no name can lead out of the directory.

**A file and its row are not written together.** The file comes first, so a
worker never finds a row whose file is still arriving. Until the row is there
the file looks like one nobody needs, and what keeps :func:`remove_stray_files`
off it is a lock on the file, held until the row is committed. The system drops
the lock with the process, so what a crash leaves behind is free to remove at
once, and it holds between two processes sharing the directory as well.
"""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import re
import threading
import uuid
from collections.abc import AsyncIterator, Mapping
from datetime import timedelta
from pathlib import Path
from typing import Any, BinaryIO

from starlette.concurrency import run_in_threadpool

from auto_ontology.dal import documents as dal
from auto_ontology.dal.conversation_uploads import LockWaitExceeded, bounded_lock_waits
from auto_ontology.dal.session import write_transaction
from auto_ontology.documents import limits
from auto_ontology.documents.model import FileType
from auto_ontology.server.ingestion.proxy import DocumentUpload

logger = logging.getLogger(__name__)

__all__ = [
    "FileTooLargeError",
    "ScopeBusyError",
    "document_path",
    "receive_document",
    "remove_stray_files",
]

#: Added to a file's name until all of it has arrived.
_PARTIAL = ".partial"

#: The names given here and no others: the directory is configurable, and may
#: be one that holds other files.
_OUR_NAME = re.compile(
    r"(?P<id>[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})"
    rf"\.(?:{'|'.join(FileType)})(?:{re.escape(_PARTIAL)})?"
)

#: How long an upload waits for each of the two locks a reset may hold. Both
#: together stay under the API server's read timeout: once that has given up,
#: the uploader is told nothing was taken, and a document must not appear after.
RESET_WAIT = timedelta(seconds=20)

#: Between a file being created and locked it could be taken for a stray.
_locking = threading.Lock()


class FileTooLargeError(Exception):
    """The file is over the upload limit."""


class ScopeBusyError(Exception):
    """A reset kept the upload's scope for longer than :data:`RESET_WAIT`."""


def document_path(document: Mapping[str, Any]) -> Path:
    """Where the document's uploaded file is while it is processed."""
    return limits.processing_dir() / f"{document['id']}.{document['file_type']}"


async def receive_document(
    body: AsyncIterator[bytes], upload: DocumentUpload
) -> tuple[dict[str, Any], bool]:
    """Write *body* to disk and queue it as a document.

    Returns the document's row, and whether it was created: ``False`` when the
    current version was made from the same file, and there is nothing to do.
    Raises what :func:`~auto_ontology.dal.documents.create_document` does,
    :class:`FileTooLargeError` and :class:`ScopeBusyError`. Whatever is not queued is not kept.
    """
    document_id = str(uuid.uuid4())
    path = document_path({"id": document_id, "file_type": upload.file_type.value})
    partial = path.with_name(path.name + _PARTIAL)
    queued = False
    # On a worker thread throughout: the disk, and above all a row waiting for a
    # lock, would hold up every other request.
    out = await run_in_threadpool(_create_locked, partial)
    try:
        size_bytes, sha256 = await _write(out, body)
        partial.rename(path)
        document = await run_in_threadpool(
            _create_document,
            document_id=document_id,
            size_bytes=size_bytes,
            sha256=sha256,
            **upload.model_dump(mode="json"),
        )
        queued = document["id"] == document_id
    finally:
        if not queued:
            partial.unlink(missing_ok=True)
            path.unlink(missing_ok=True)
        # Last, as closing is what unlocks it.
        out.close()
    return document, queued


def _create_document(**values: Any) -> dict[str, Any]:
    """Create the row, waiting only so long for a reset of its scope to end."""
    try:
        with write_transaction(), bounded_lock_waits(RESET_WAIT):
            return dal.create_document(**values)
    except LockWaitExceeded as exc:
        raise ScopeBusyError(
            "Uploaded files are being reset. Try again in a moment."
        ) from exc


def _create_locked(path: Path) -> BinaryIO:
    # Uploads are private, and the default directory is under a shared one.
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _locking:
        out = open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")
        fcntl.flock(out, fcntl.LOCK_EX)
    return out


async def _write(out: BinaryIO, body: AsyncIterator[bytes]) -> tuple[int, str]:
    limit = limits.MAX_UPLOAD_BYTES
    size_bytes = 0
    digest = hashlib.sha256()
    async for chunk in body:
        size_bytes += len(chunk)
        if size_bytes > limit:
            raise FileTooLargeError(
                f"The file is larger than {limits.megabytes(limit)}."
            )
        digest.update(chunk)
        await run_in_threadpool(out.write, chunk)
    await run_in_threadpool(out.flush)
    return size_bytes, digest.hexdigest()


def remove_stray_files() -> int:
    """Delete the files no document being processed needs. Returns how many.

    Left by a process that died, or by a document deleted or reset away while
    it waited. A file whose upload is still in flight has no row yet either,
    and is left alone.
    """
    directory = limits.processing_dir()
    if not directory.is_dir():
        return 0
    needed = dal.processing_document_ids()
    removed = 0
    for path in directory.iterdir():
        name = _OUR_NAME.fullmatch(path.name)
        if name and name["id"] not in needed and _remove_if_stray(path, name["id"]):
            removed += 1
    if removed:
        logger.info("Removed %d uploaded file(s) no document needs", removed)
    return removed


def _remove_if_stray(path: Path, document_id: str) -> bool:
    try:
        with _locking, path.open("rb") as file:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Asked again under the lock: its upload may have ended, and its row
            # been committed, since the first answer.
            if document_id in dal.processing_document_ids():
                return False
            path.unlink()
            return True
    except (BlockingIOError, FileNotFoundError):
        # Still arriving, or renamed or removed meanwhile.
        return False
