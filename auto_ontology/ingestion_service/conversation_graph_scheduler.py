# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Builds the graphs of uploaded conversations, a few at a time.

An upload returns once its turns are searchable; the graph over them is many
model calls and tens of minutes, so it is built here instead. The queue is the
``conversation_upload`` table (see :mod:`auto_ontology.dal.conversation_uploads`):
an ``ingested`` row is waiting, and a pass takes them oldest first until none
is left. A pass runs at startup, on a trigger from the API server after each
upload or rebuild, and on a timer, so a missed trigger only delays a build. A
trigger during a pass is taken by a lane left idle, so an upload that lands
while another builds does not wait for that build to end.

**A few builds at once, one budget of model calls.** Up to
:data:`GRAPH_BUILDS` builds run side by side, and all of them share
:data:`MAX_INFLIGHT` model calls in flight -- what a single build reaches at
its widest, adjudication. Most of a build is extraction, which makes one call
at a time, so overlapping builds is where the time goes; the shared bound is
what keeps them off the endpoint's rate limit. Unbounded, they were not: an
evaluation running eight at once saw 429s, which fail the builds rather than
finish any of them sooner. The bound is the process's (see
:func:`~auto_ontology.utils.llm_invoke.limit_inflight`), so while a pass runs
it also caps the model calls of anything else in this service -- semantic
compilation included -- at :data:`MAX_INFLIGHT`, if that is lower than their own.

**Threads of its own.** Builds run on a pool sized to :data:`GRAPH_BUILDS`, and
heartbeats on a second pool of the same size, one a lane, not on the default
pool every other scheduler's ``asyncio.to_thread`` shares. A build holds its
thread for tens of minutes; on the shared pool a few of them and the other
schedulers could fill it, and a heartbeat queued behind them for longer than
the lease would let another lane claim a transcript that is still building.
Claims and outcomes have a third: an outcome waits out a scope reset, and on
the heartbeats' threads two of those could hold up a third build's beat.

**A build that lost its claim.** Its thread cannot be stopped, so it is told:
the pipeline asks before each write whether the build is still this one's
(:func:`~auto_ontology.dal.conversation_uploads.holds_build`), and stops with
:class:`~auto_ontology.dal.conversation_uploads.BuildSupersededError`
rather than write over the graph of the build that replaced it.

**Restarts.** While a build runs its row gets a heartbeat; a process that dies
stops it, and once it is :data:`~auto_ontology.dal.conversation_uploads.BUILD_LEASE`
old a pass takes the row again -- the timer's, at most
:data:`GRAPH_POLL_INTERVAL` later, if no trigger comes first. Not the startup
pass: a process restarted at once finds a heartbeat still inside its lease, and
until it lapses the row stays ``building`` and a delete or rebuild of it is
refused. Nothing is resumed part way: a build replaces the transcript's whole
graph and its vectors, so starting over is what makes a half-written one whole.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Any, TypeVar

from auto_ontology.conversations.semantic.relate import ADJUDICATION_WORKERS
from auto_ontology.dal import conversation_uploads as uploads_dal
from auto_ontology.ingestion_service.scheduler import IntervalScheduler
from auto_ontology.utils.llm_invoke import limit_inflight

logger = logging.getLogger(__name__)

T = TypeVar("T")

_DEFAULT_GRAPH_BUILDS = 3


def _graph_builds() -> int:
    # Read at import, so a bad value must not raise: it would stop the whole
    # ingestion service, not just the graph builds.
    raw = os.environ.get("CONVERSATION_GRAPH_BUILDS", str(_DEFAULT_GRAPH_BUILDS))
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "CONVERSATION_GRAPH_BUILDS=%r is not a whole number; using %d",
            raw,
            _DEFAULT_GRAPH_BUILDS,
        )
        return _DEFAULT_GRAPH_BUILDS


#: Builds run side by side. Each one's extraction is a call at a time, so this
#: is roughly how many times faster a queue of uploads drains.
GRAPH_BUILDS = _graph_builds()

#: Threads for the claims and outcomes. One at a time per lane at most, and
#: each is a single short statement -- unless a scope reset holds it.
_STORE_THREADS = 2

#: Model calls in flight across every build of a pass: one build's widest.
#: Per process -- the chart runs one ingestion service; each more replica adds
#: as many calls again to the endpoint.
MAX_INFLIGHT = ADJUDICATION_WORKERS

#: How often a pass looks for waiting builds without being asked. Only a
#: backstop for a trigger that did not arrive.
GRAPH_POLL_INTERVAL = timedelta(minutes=10)

#: Well inside the lease, so a slow write or two cannot let it lapse.
HEARTBEAT_INTERVAL = timedelta(minutes=1)

#: Stored with a failed build, as with a failed ingest.
_MAX_ERROR_CHARS = 500

Build = Callable[[Mapping[str, Any]], None]


class GraphNotIndexedError(Exception):
    """The graph was written, and some of its vectors were not."""


def build_graph(upload: Mapping[str, Any]) -> None:
    """Build one uploaded transcript's graph, replacing any it had.

    Raises :class:`GraphNotIndexedError` when the graph landed and its vectors
    did not. The pipeline only logs that, but here the old vectors were cleared
    first, so the transcript would be listed ready while a route to it is gone.
    """
    from auto_ontology.conversations.semantic.pipeline import (
        populate_conversation_graph,
    )

    result = populate_conversation_graph(
        database_name=upload["database_name"],
        conversation_id=upload["conversation_id"],
        # A build that died part way may have left some of its vectors;
        # starting from none is what makes this one complete.
        reset_vectors=True,
        still_ours=lambda: uploads_dal.holds_build(upload),
        # Uploading clears the time and asking for a rebuild keeps it, so a
        # graph built before is one asked to be built again, notes included.
        reuse_notes=upload.get("graph_built_at") is None,
    )
    if result.index_failed:
        raise GraphNotIndexedError(
            f"The graph was built, but its {' and '.join(result.index_failed)} "
            "could not be written for search. Rebuild it to try again."
        )


class ConversationGraphScheduler(IntervalScheduler):
    """Drains the queue of conversation graphs waiting to be built."""

    name = "conversation-graph"

    def __init__(
        self,
        interval: timedelta = GRAPH_POLL_INTERVAL,
        *,
        heartbeat: timedelta = HEARTBEAT_INTERVAL,
        build: Build = build_graph,
        builds: int = GRAPH_BUILDS,
        max_inflight: int = MAX_INFLIGHT,
    ) -> None:
        super().__init__(interval)
        self._heartbeat = heartbeat.total_seconds()
        self._build = build
        self._builds = max(1, builds)
        self._max_inflight = max_inflight
        self._idle = 0
        self._drained = asyncio.Event()
        self._build_threads = 0
        self._builds_lock = threading.Lock()
        self._build_pool = ThreadPoolExecutor(
            max_workers=self._builds, thread_name_prefix="conversation-graph-build"
        )
        self._beat_pool = ThreadPoolExecutor(
            max_workers=self._builds, thread_name_prefix="conversation-graph-beat"
        )
        self._store_pool = ThreadPoolExecutor(
            max_workers=_STORE_THREADS, thread_name_prefix="conversation-graph-store"
        )

    @property
    def builds_running(self) -> int:
        """Build threads still running, including any abandoned by :meth:`stop`."""
        with self._builds_lock:
            return self._build_threads

    async def stop(self) -> None:
        """Stop without waiting for a build in flight.

        A build runs for tens of minutes in a thread that cannot be
        interrupted, and waiting for it would hold shutdown just as long. Its
        heartbeat stops with this task, so the next process takes it again.
        The interpreter would still wait for the thread at exit, so the
        service exits without it while :attr:`builds_running` is not zero.
        """
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        for pool in (self._build_pool, self._beat_pool, self._store_pool):
            pool.shutdown(wait=False, cancel_futures=True)

    async def _in_pool(
        self,
        pool: ThreadPoolExecutor,
        call: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            pool, functools.partial(call, *args, **kwargs)
        )

    async def _run_once(self) -> None:
        started = time.monotonic()
        self._idle = 0
        self._drained = asyncio.Event()
        # Each lane claims its next build when its last one ends; the claim's
        # row lock is what keeps two lanes off the same upload.
        with limit_inflight(self._max_inflight):
            lanes = await asyncio.gather(*(self._drain() for _ in range(self._builds)))
        built = sum(lane[0] for lane in lanes)
        failed = sum(lane[1] for lane in lanes)
        if built or failed:
            logger.info(
                "%s: %d graph(s) built, %d failed in %.1fs",
                self.name,
                built,
                failed,
                time.monotonic() - started,
            )

    async def _drain(self) -> tuple[int, int]:
        """Build until nothing is waiting. Returns how many built and failed.

        A lane with nothing to claim waits while another still builds, and
        claims again on the next trigger: an upload finishing mid-pass is built
        then, not after the longest build of the pass. The pass ends once every
        lane is idle at the same time.

        A claim that fails ends only this lane, counted idle for the rest of
        the pass: raised, it would end the pass and leave the other lanes
        running past it, beside the next pass's.
        """
        built = failed = 0
        while not (self.aborting or self._stop.is_set() or self._drained.is_set()):
            # Cleared before the claim, so a trigger after it wakes this lane.
            self._trigger.clear()
            try:
                upload = await self._in_pool(
                    self._store_pool, uploads_dal.claim_next_build
                )
            except Exception:
                logger.exception("%s: could not claim a build", self.name)
                self._idle += 1
                if self._idle == self._builds:
                    self._drained.set()
                break
            if upload is None:
                if self._idle + 1 == self._builds:
                    self._drained.set()
                    break
                self._idle += 1
                try:
                    await self._wait_for_work()
                finally:
                    self._idle -= 1
                continue
            if await self._build_one(upload):
                built += 1
            else:
                failed += 1
        return built, failed

    async def _wait_for_work(self) -> None:
        """Wait for a trigger, the end of the pass, a stop or an abort."""
        events = (self._trigger, self._drained, self._stop, self._abort)
        waiters = [asyncio.create_task(event.wait()) for event in events]
        try:
            await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                waiter.cancel()

    async def _build_one(self, upload: Mapping[str, Any]) -> bool:
        """Build *upload*'s graph and record how it went. Returns whether it did."""
        label = f"{upload['database_name']}/{upload['conversation_id']}"
        logger.info("%s: building %s", self.name, label)
        work = asyncio.ensure_future(
            self._in_pool(self._build_pool, self._run_build, upload)
        )
        alive = True
        try:
            while not (await asyncio.wait({work}, timeout=self._heartbeat))[0]:
                if alive and not await self._beat(upload):
                    # The thread cannot be stopped; its outcome is not recorded.
                    alive = False
                    logger.warning(
                        "%s: the build of %s was taken over, deleted or reset; "
                        "letting it finish without recording it",
                        self.name,
                        label,
                    )
            work.result()
        except uploads_dal.BuildSupersededError:
            # Not its outcome to record: the row is another attempt's, or gone.
            logger.warning(
                "%s: the build of %s stopped, as it was taken over, deleted or reset",
                self.name,
                label,
            )
            return False
        except Exception as exc:
            logger.exception("%s: building %s failed", self.name, label)
            if alive:
                error = (str(exc) or type(exc).__name__)[:_MAX_ERROR_CHARS]
                await self._record(uploads_dal.fail_build, upload, error=error)
            return False
        if not alive or not await self._record(uploads_dal.finish_build, upload):
            logger.warning(
                "%s: the build of %s finished, but it was taken over, deleted or "
                "reset meanwhile; not recorded",
                self.name,
                label,
            )
            return False
        logger.info("%s: built %s", self.name, label)
        return True

    def _run_build(self, upload: Mapping[str, Any]) -> None:
        with self._builds_lock:
            self._build_threads += 1
        try:
            self._build(upload)
        finally:
            with self._builds_lock:
                self._build_threads -= 1

    async def _record(
        self, write: Callable[..., Any], upload: Mapping[str, Any], **values: Any
    ) -> bool:
        """Write a build's outcome, once more if the store fails.

        ``False`` when the row was no longer this build's to write. Not raised:
        the pass would end with it. A write that fails twice leaves the row
        ``building``, and it is built again once its lease runs out.
        """
        for attempt in (1, 2):
            try:
                written = await self._in_pool(self._store_pool, write, upload, **values)
                return written is not None
            except Exception:
                if attempt == 2:
                    logger.exception(
                        "%s: could not record the build of upload %s",
                        self.name,
                        upload["id"],
                    )
        return True

    async def _beat(self, upload: Mapping[str, Any]) -> bool:
        """Refresh the build's lease. ``False`` once the build is no longer this one's."""
        # A missed beat is not a failed build: the lease outlasts several.
        try:
            return await self._in_pool(
                self._beat_pool, uploads_dal.heartbeat_build, upload
            )
        except Exception:
            logger.warning(
                "%s: could not record a heartbeat for upload %s",
                self.name,
                upload["id"],
                exc_info=True,
            )
            return True
