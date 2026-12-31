# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Processes uploaded documents: one pdf, and one other file, at a time.

The queue is the ``document`` table (see :mod:`auto_ontology.dal.documents`).
Nothing here is scheduled: an upload wakes the worker, which takes the waiting
rows oldest first until none is left, then sleeps until the next one.

**Pdf files wait apart.** Every page is a request to the page reader, so a long
pdf, or a reader that does not answer, takes minutes, while most other files
take seconds. :func:`document_workers` makes a worker for each.

**Threads of its own**, for the reason the conversation graphs have them (see
:mod:`~auto_ontology.ingestion_service.conversation_graph_scheduler`): a
document can take many minutes, and a heartbeat queued behind the schedulers'
work for longer than the lease would give a live document to a second worker.

**Restarts.** The file outlives the process if its directory does. A document
whose heartbeat stopped is taken again once :data:`STALE_AFTER` has passed and
starts over from its file; one whose file is gone fails, asking for it again.
No upload announces such a document, so a sleeping worker also looks for one
every :data:`RECOVERY_INTERVAL`.

The files are on this service's own disk, so there can be only one of it: a
second would fail the documents the first one received.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
from collections.abc import Callable, Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any, TypeVar

from auto_ontology.dal import documents as dal
from auto_ontology.documents.ingest import run_document_ingest
from auto_ontology.documents.model import FileType
from auto_ontology.ingestion_service.document_files import (
    document_path,
    remove_stray_files,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: How often a sleeping worker looks for a document whose own worker died. An
#: upload does not wait for this: it wakes the worker itself.
RECOVERY_INTERVAL = timedelta(minutes=5)

#: How long after its last heartbeat a document is taken from its worker.
STALE_AFTER = timedelta(minutes=5)

#: Well inside the lease, so a slow write or two cannot let it lapse.
HEARTBEAT_INTERVAL = timedelta(minutes=1)

Ingest = Callable[[dict[str, Any], Path], dict[str, Any] | None]


class DocumentWorker:
    """Drains the queue of uploaded documents, or of those of *file_types*."""

    def __init__(
        self,
        *,
        recovery: timedelta = RECOVERY_INTERVAL,
        heartbeat: timedelta = HEARTBEAT_INTERVAL,
        ingest: Ingest = run_document_ingest,
        file_types: Collection[FileType] | None = None,
    ) -> None:
        self._file_types = file_types
        self._recovery = recovery.total_seconds()
        self._heartbeat = heartbeat.total_seconds()
        self._ingest = ingest
        self._processing = False
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._work_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="document-work"
        )
        self._beat_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="document-beat"
        )

    @property
    def processing(self) -> bool:
        """Whether a document's thread still runs, even one left by :meth:`stop`."""
        return self._processing

    def start(self) -> None:
        """Begin with whatever is waiting already. Does nothing the second time."""
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    def wake(self) -> None:
        """Say that a document is waiting. One that comes while busy is not missed."""
        self._wake.set()

    async def stop(self) -> None:
        """Stop without waiting for the document in flight.

        Its thread cannot be interrupted. Its heartbeat stops with this task, so
        the next process takes the document again. The interpreter would wait
        for the thread at exit, so the service exits without it while
        :attr:`processing` is true.
        """
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        for pool in (self._work_pool, self._beat_pool):
            pool.shutdown(wait=False, cancel_futures=True)

    async def _in_pool(
        self, pool: ThreadPoolExecutor, call: Callable[..., T], *args: Any, **kw: Any
    ) -> T:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(pool, functools.partial(call, *args, **kw))

    async def _run(self) -> None:
        while True:
            # Before the queue is read, so an upload from here on is seen by it
            # or ends the sleep below at once.
            self._wake.clear()
            try:
                await self._drain()
            except Exception:
                logger.exception("document: could not read the queue; will try again")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), self._recovery)

    async def _drain(self) -> None:
        """Process the waiting documents until none is left."""
        try:
            await self._in_pool(self._work_pool, remove_stray_files)
        except Exception:
            logger.exception("document: could not remove stray files")
        while True:
            document = await self._in_pool(
                self._work_pool,
                dal.claim_next_document,
                stale_after_seconds=STALE_AFTER.total_seconds(),
                file_types=self._file_types,
            )
            if document is None:
                return
            await self._process(document)

    async def _process(self, document: dict[str, Any]) -> None:
        """Run *document* to its end, keeping its claim alive meanwhile."""
        work = asyncio.ensure_future(
            self._in_pool(self._work_pool, self._run_ingest, document)
        )
        held = True
        while not (await asyncio.wait({work}, timeout=self._heartbeat))[0]:
            if held and not await self._beat(document):
                # The ingest finds out for itself, before its next write.
                held = False
                logger.warning(
                    "document: %s was deleted or taken over; letting its thread finish",
                    document["id"],
                )
        try:
            work.result()
        except Exception:
            # The outcome could not be stored. The file is kept, and the
            # document is taken again once its lease runs out.
            logger.exception("document: could not finish %s", document["id"])

    def _run_ingest(self, document: dict[str, Any]) -> None:
        self._processing = True
        try:
            path = document_path(document)
            # ``None`` is an attempt that lost the row. Another may have it now,
            # and need the file; if none does, it is a stray.
            if self._ingest(document, path) is not None:
                path.unlink(missing_ok=True)
        finally:
            self._processing = False

    async def _beat(self, document: Mapping[str, Any]) -> bool:
        """Refresh the lease. ``False`` once the document is no longer this one's."""
        # A missed beat is not a lost document: the lease outlasts several.
        try:
            return await self._in_pool(
                self._beat_pool, dal.heartbeat_document, document
            )
        except Exception:
            logger.warning(
                "document: could not record a heartbeat for %s",
                document["id"],
                exc_info=True,
            )
            return True


def document_workers() -> tuple[DocumentWorker, ...]:
    """The service's workers, which between them take every file type."""
    others = frozenset(FileType) - {FileType.PDF}
    return (
        DocumentWorker(file_types=frozenset({FileType.PDF})),
        DocumentWorker(file_types=others),
    )
