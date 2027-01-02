# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat streaming endpoint — wraps the text-to-SQL pipeline.

Each chat request runs in a prewarmed agent subprocess from
``WarmPool``. See ``worker.py`` for why subprocess isolation is
necessary (cancellation of sync, C-blocked agent code) and how the warm
pool keeps the cold-start cost off the request path.

Concurrency model
-----------------
Each conversation gets its own warm agent subprocess and may only have one
in-flight stream at a time; different conversations run concurrently up to
``WarmPool``'s configured worker cap (``AUTO_ONTOLOGY_MAX_CHAT_WORKERS``).
When all worker slots are occupied, new requests are rejected with HTTP 503
and a ``Retry-After`` header rather than spawning unbounded subprocesses.
Slots are keyed by the authenticated user plus ``conversation_id``. Stateless
calls (no ``conversation_id``, see ``ChatRequest``) get a fresh, unique key
per request instead and so never contend on a conversation slot, while still
sharing the bounded worker pool.

* If the conversation's slot is empty → request runs.
* If the slot is held by a stream whose **client is still connected**
  (typical case: a second browser window/tab posting concurrently into the
  same conversation) → the new request is rejected with HTTP 409.
* If the slot is held by an **orphaned** stream (its ASGI client disconnected
  and ``client_alive`` was cleared) → the new request preempts: the orphan
  worker is killed-and-replaced via the pool, and the new request takes the
  standby.

  **Web-app caveat:** the Next.js ``/api/chat/completions`` proxy tees the
  upstream SSE stream and keeps the FastAPI connection alive until the run
  finishes (so ``after()`` can persist the assistant turn). Browser
  navigate-away therefore does **not** free the slot for web-app requests —
  a second submit into the same conversation still gets 409 until the run
  completes. Use ``/chat/watch`` to reattach instead.

Disconnecting never cuts the answer short
------------------------------------------
A disconnected client (navigate-away, switch to another conversation, closed
tab) only clears ``client_alive`` — it does **not** cancel the run. ``_pump``
keeps draining the worker and persisting the result independently of any HTTP
connection, so the agent always finishes and the full answer always lands in
the conversation, whether or not anyone is still watching. The only things
that actually kill an in-flight worker are an explicit ``POST /chat/cancel``
(Stop button) or a genuinely new question preempting an orphaned slot above.
Reattach with ``/chat/watch`` to see a run that kept going after you left.

The chart/table bubble is guaranteed too
-----------------------------------------
Once the SQL answer ("Message 1") lands, ``_pump`` immediately generates and
persists the chart-or-table bubble ("Message 2") itself — see
``_build_charts_event``. It streams back as its own ``charts`` SSE event once
ready, so a still-connected client renders it with no extra request, and
``/chat/watch`` replays it for anyone who reattaches later. Same guarantee as
the SQL answer: it exists whether or not a browser tab is still around to ask
for it — provided the call had a ``conversation_id`` to persist into.
Stateless calls (no ``conversation_id``) don't get a chart step at all, same
as they never got the old client-driven visualize step without an
authenticated conversation to save into.

Disconnect detection
--------------------
A relying-on-write-failure ("the next heartbeat will fail") detection is too
slow in practice — the kernel buffers small writes and disconnect-triggered
GeneratorExit only fires when the response object is garbage-collected,
which can be tens of seconds. We instead spawn a per-request async watchdog
that polls ASGI ``http.disconnect`` and clears ``client_alive`` within one
poll interval (~100 ms), freeing the slot for any follow-up request.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
import json
import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Generator
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from auto_ontology.dal import datasources as datasources_dal
from auto_ontology.dal.terms import semantic_layer_calculated
from auto_ontology.infra.feature_flags import is_flag_enabled
from auto_ontology.retrieval.text_to_sql.visualization import (
    Visualization,
    analyze_and_visualize,
)
from auto_ontology.server.chat.helpers import (
    NODE_LABELS,
    ChatRequest,
    build_result_message,
)
from auto_ontology.server.chat.conversation_dal import (
    ConversationAccessError,
    ConversationTurnCancelledError,
    create_stateless_analytics,
    persist_analytics_result,
    persist_assistant_result,
    persist_result_message,
    prepare_conversation,
)
from auto_ontology.server.chat.worker import (
    PrewarmedWorker,
    WarmPool,
    WorkerLease,
    WorkerPoolExhaustedError,
    get_pool,
)
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.utils.llm_invoke import get_llm_client, get_non_reasoning_llm_client
from auto_ontology.server.chat.starters import as_payload, fetch_starter_questions
from auto_ontology.server.responses import (
    ChatCancelResponse,
    StarterQuestionsResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


class EventStreamResponse(StreamingResponse):
    """Declares the SSE media type so the spec doesn't also claim JSON."""

    media_type = "text/event-stream"


# The two streaming routes emit OpenAI-style SSE frames rather than a JSON
# body, so they document a media type instead of a response_model.
SSE_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "content": {"text/event-stream": {"schema": {"type": "string"}}},
        "description": "Server-sent events; the stream ends with `data: [DONE]`",
    }
}

# Built once at import time, same fallback order as the main agent pipeline
# (auto_ontology.retrieval.text_to_sql.main): prefer the cheaper non-reasoning model,
# fall back to the main reasoning model. Neither client does I/O at
# construction time, so this is safe to build eagerly; a missing API key
# just leaves the client as ``None`` and ``_build_charts_event`` soft-fails
# per run.
try:
    _non_reasoning_llm = get_non_reasoning_llm_client(max_tokens=2048)
except (ValueError, EnvironmentError) as e:
    logger.warning("Chart generation: failed to init non-reasoning LLM: %s", e)
    _non_reasoning_llm = None

try:
    _reasoning_llm = get_llm_client()
except (ValueError, EnvironmentError) as e:
    logger.warning("Chart generation: failed to init reasoning LLM: %s", e)
    _reasoning_llm = None

# Returned as the 409 detail when a chat is attempted before the semantic
# layer has been built.
_SEMANTIC_MISSING_MSG = (
    "The semantic layer hasn't been created yet, so I can't answer questions. "
    "Enable semantic compilation to build it."
)

# How often the watchdog polls the ASGI disconnect signal. Small enough that
# a navigate-away → come-back-and-ask flow always finds the slot free.
_DISCONNECT_POLL_S = 0.1

# How often `_stream_slot` re-checks `slot.buffer` for new events when it
# has caught up to the live tail. Also the SSE heartbeat cadence.
_BUFFER_POLL_S = 0.25

# Suggested backoff returned on HTTP 503 when every WarmPool worker slot is
# occupied (matches the model-import busy retry cadence).
_POOL_BUSY_RETRY_AFTER_S = "5"

# Headers every SSE response here carries. Shared so the two endpoints cannot
# drift apart — ``/chat/watch`` is a GET, so it is the one a shared cache would
# actually be willing to store.
#
# ``no-store``, not ``no-cache``: the latter permits storing the response and
# only requires revalidation before reuse, and these bodies carry the user's
# SQL and the rows it returned. ``X-Accel-Buffering`` is what stops nginx from
# buffering the stream; the cache directive has no bearing on that.
_SSE_HEADERS = {
    "Cache-Control": "no-store",
    "X-Accel-Buffering": "no",
}


def _resolve_chat_target_db(target_db: str | None) -> str | None:
    """Resolve a catalog database UUID or name to its canonical name."""
    if target_db is None or not target_db.strip():
        return None

    requested = target_db.strip()
    databases = datasources_dal.fetch_databases(zone_ids=None)
    for database in databases:
        database_id = str(database.get("id") or "").strip()
        database_name = str(database.get("name") or "").strip()
        if database_name and (
            requested == database_id or requested.casefold() == database_name.casefold()
        ):
            return database_name

    raise HTTPException(
        status_code=422,
        detail=(
            f"target_db {target_db!r} does not match a catalog database UUID or name."
        ),
    )


class _PendingSlotCancelledError(Exception):
    """Internal signal when Stop cancels a request before it submits to a worker."""


@dataclass
class _Slot:
    """In-flight stream descriptor stored in ``_active_slots``."""

    key: str
    worker: PrewarmedWorker | None
    user_id: str | None
    conversation_id: UUID | None
    analytics_id: str | None
    # The question this run answers — needed by ``_pump`` to generate the
    # chart step itself (mirrors what the client used to pass to
    # ``POST /chat/visualize``).
    question: str
    client_alive: threading.Event
    # Set if the watchdog detected a client disconnect. Tells the stream's
    # finally whether to ``replace`` the worker (cancel) or ``return_alive``
    # it to the warm pool (natural completion).
    cancelled: threading.Event
    # Latches the moment any path (watchdog or pump) has claimed ownership of
    # releasing the slot, so a second path doesn't double-release.
    released: threading.Event
    # Set once the owning release has finished calling ``pool.replace()`` or
    # ``pool.return_alive()`` (including on error, or immediately when no
    # worker/lease was ever bound), so callers awaiting cleanup (such as Stop)
    # wait until retirement finishes before reporting completion.
    release_done: threading.Event = field(default_factory=threading.Event)
    # Append-only log of every SSE event this run has produced so far,
    # filled by ``_pump`` independently of any HTTP connection. Any number
    # of ``_stream_slot`` consumers (the original submitter, plus any
    # ``/chat/watch`` reconnects) replay it from index 0 and then keep
    # tailing it live — this is what lets a reloaded browser tab resume
    # watching a run that started before the reload.
    buffer: list[dict] = field(default_factory=list)
    buffer_lock: threading.Lock = field(default_factory=threading.Lock)
    # Set once the worker's event generator ends (naturally or via error),
    # i.e. once ``buffer`` is complete and no more events will ever be
    # appended.
    finished: threading.Event = field(default_factory=threading.Event)
    # Last SQL the run streamed out (from a ``sql`` event). A failure after
    # the query was validated — execution errors that exhaust the retry
    # budget, or a hard error — produces an answer with no ``sql_code``, so
    # without remembering it here the query the user just watched fail would
    # vanish from the persisted turn the moment the page reloaded. A run that
    # never got a query past validation has no ``sql`` event and so persists
    # none. See ``_pump``.
    last_sql: str | None = None
    # Set when the run ended in a worker-reported error. The worker is then
    # replaced rather than returned to the pool: whatever failed may have left
    # it in a state the next question, possibly another user's, would inherit.
    worker_failed: bool = False
    # Distinct WarmPool checkout lease token so stale releases cannot disturb a
    # later caller that reused the same underlying PrewarmedWorker instance.
    lease: WorkerLease | None = None
    # Issuing WarmPool instance so releases target the originating pool even if
    # the module-level pool is shut down and recreated.
    pool: WarmPool | None = None
    # Durable user message UUID created by ``prepare_conversation`` so result
    # persistence can verify this turn is still current in Postgres.
    turn_id: str | None = None
    # Orphaned predecessor slot this pending replacement intends to preempt
    # once its preemption task starts, and while its retirement is still in
    # progress. Cleared once ``preempting.release_done`` is set or the slot
    # finishes/binds. Protected by ``_slot_lock``.
    preempting: _Slot | None = None
    # Event-loop wake callbacks invoked when ``chat_cancel`` cancels a pending
    # slot while it is awaiting pool admission or preemption. Protected by
    # ``_slot_lock``.
    cancel_callbacks: list[Callable[[], None]] = field(default_factory=list)


# Keyed by authenticated user + conversation_id (or a per-request unique key
# for stateless calls), so distinct users and conversations never contend.
_active_slots: dict[str, _Slot] = {}
_slot_lock = threading.Lock()

# Dedicated executors keep WarmPool capacity waits from starving FastAPI's
# default threadpool, orphan preemption, or Stop / cancellation / failed-setup
# cleanup.
_acquire_executor = ThreadPoolExecutor(
    max_workers=32,
    thread_name_prefix="chat-worker-acquire",
)
_preempt_executor = ThreadPoolExecutor(
    max_workers=16,
    thread_name_prefix="chat-worker-preempt",
)
_cleanup_executor = ThreadPoolExecutor(
    max_workers=16,
    thread_name_prefix="chat-worker-cleanup",
)


class _FallbackCleanupWorker:
    """Pre-started resident daemon thread for off-loop cleanup fallback.

    Started eagerly before any thread exhaustion occurs so enqueuing cleanup
    allocates no new OS thread and keeps subprocess ``kill()`` / ``join()``
    calls off the event loop even when ``_cleanup_executor.submit()`` fails.
    """

    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[
            tuple[Callable[..., Any], tuple[Any, ...], Future[Any]]
        ] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._ensure_started()

    def _ensure_started(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            thread = threading.Thread(
                target=self._run,
                name="chat-worker-cleanup-fallback",
                daemon=True,
            )
            thread.start()
            self._thread = thread

    def _run(self) -> None:
        while True:
            fn, args, fut = self._queue.get()
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                result = fn(*args)
            except BaseException as exc:  # noqa: BLE001
                fut.set_exception(exc)
            else:
                fut.set_result(result)

    def submit(self, fn: Callable[..., Any], *args: Any) -> Future[Any]:
        self._ensure_started()
        fut: Future[Any] = Future()
        self._queue.put((fn, args, fut))
        return fut


_fallback_cleanup_worker = _FallbackCleanupWorker()


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def _try_claim_slot(new_slot: _Slot) -> _Slot | None:
    """Install ``new_slot`` under its key if the previous holder is gone.

    Returns an unreleased displaced orphan (attached to ``new_slot.preempting``
    so Stop can cancel both the pending replacement and the orphan before
    preemption starts) on success. Raises HTTPException(409) if the previous
    slot for this key still has a live client.
    """

    with _slot_lock:
        prev = _active_slots.get(new_slot.key)
        if prev is not None and prev.client_alive.is_set():
            raise HTTPException(
                status_code=409,
                detail="Conversation in progress",
            )
        unreleased_orphan = (
            prev if (prev is not None and not prev.released.is_set()) else None
        )
        new_slot.preempting = unreleased_orphan
        _active_slots[new_slot.key] = new_slot
        return unreleased_orphan


def _release(slot: _Slot) -> None:
    """Free the slot and hand the worker back to the pool.

    Idempotent. The worker is killed after a cancel or a worker error and
    returned alive after a natural end. The first caller claims single-owner
    release via ``slot.released`` under ``_slot_lock``; later callers wait on
    ``slot.release_done`` so Stop and cleanup callers do not report completion
    before ``pool.replace()`` or ``pool.return_alive()`` finishes.
    """

    with _slot_lock:
        if slot.released.is_set():
            already_owned = True
            worker = None
            lease = None
            pool = None
        else:
            already_owned = False
            slot.released.set()
            slot.client_alive.clear()
            if _active_slots.get(slot.key) is slot:
                del _active_slots[slot.key]
            worker = slot.worker
            lease = slot.lease
            pool = slot.pool
            if worker is None and lease is None:
                slot.finished.set()
                slot.release_done.set()
                return

    if already_owned:
        slot.release_done.wait()
        return

    pool = pool if pool is not None else get_pool()
    target: PrewarmedWorker | WorkerLease = (
        lease if lease is not None else worker  # type: ignore[assignment]
    )
    try:
        if slot.cancelled.is_set() or slot.worker_failed:
            pool.replace(target)
        else:
            pool.return_alive(target)
    finally:
        slot.release_done.set()


def _consume_future_exception(done: asyncio.Future[Any]) -> None:
    if done.cancelled():
        return
    done.exception()


def _log_cf_cleanup_error(done: Future[Any]) -> None:
    if done.cancelled():
        return
    exc = done.exception()
    if exc is not None:
        logger.error("Background chat worker cleanup failed", exc_info=exc)


def _submit_cleanup(fn: Callable[..., Any], *args: Any) -> Future[Any]:
    """Schedule idempotent cleanup off-loop via ``_cleanup_executor`` or fallback thread."""
    try:
        cf_future = _cleanup_executor.submit(fn, *args)
    except Exception:  # noqa: BLE001 — fall back to pre-started resident thread
        logger.warning(
            "Cleanup executor dispatch failed; using fallback cleanup thread",
            exc_info=True,
        )
        cf_future = _fallback_cleanup_worker.submit(fn, *args)
    cf_future.add_done_callback(_log_cf_cleanup_error)
    return cf_future


def _dispatch_release_off_loop(
    slot: _Slot, loop: asyncio.AbstractEventLoop
) -> asyncio.Future[None]:
    """Schedule ``_release(slot)`` off-loop, falling back inline if all executors fail."""
    try:
        cf_future = _submit_cleanup(_release, slot)
        return asyncio.wrap_future(cf_future, loop=loop)
    except Exception:  # noqa: BLE001 — last-resort off-loop executor fallback
        logger.warning(
            "Fallback cleanup thread unavailable; using default executor",
            exc_info=True,
        )
    try:
        return loop.run_in_executor(None, _release, slot)
    except Exception:  # noqa: BLE001 — last-resort inline cleanup so lease cannot leak
        logger.error(
            "Default executor unavailable for chat slot release; releasing inline",
            exc_info=True,
        )
        fut: asyncio.Future[None] = loop.create_future()
        try:
            _release(slot)
        except Exception as exc:  # noqa: BLE001
            fut.set_exception(exc)
        else:
            fut.set_result(None)
        return fut


async def _release_off_loop(slot: _Slot) -> None:
    """Dispatch ``_release`` off the event loop with an independent fallback.

    Uses ``_cleanup_executor`` first and falls back to the pre-started resident
    ``_fallback_cleanup_worker`` (or the event loop's default executor, and
    inline release only if every executor refuses dispatch). Because ``_release``
    is idempotent under ``_slot_lock``, a fallback run and any late queued
    executor callback cannot release the same lease twice.
    """
    loop = asyncio.get_running_loop()
    fut = _dispatch_release_off_loop(slot, loop)
    try:
        await asyncio.shield(fut)
    except asyncio.CancelledError:
        fut.add_done_callback(_consume_future_exception)
        raise


def _schedule_cleanup_action(fn: Callable[..., Any], *args: Any, action: str) -> None:
    """Run an idempotent pool cleanup action off-loop with safe fallback."""
    try:
        _submit_cleanup(fn, *args)
        return
    except Exception:  # noqa: BLE001 — fall back off-loop if running on a loop
        logger.exception(
            "Failed to schedule %s on cleanup executor and fallback thread",
            action,
        )
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        fn(*args)
        return
    try:
        fut = loop.run_in_executor(None, fn, *args)
    except Exception:  # noqa: BLE001 — last-resort inline cleanup so lease cannot leak
        logger.error(
            "Default executor unavailable for %s; running inline",
            action,
            exc_info=True,
        )
        fn(*args)
        return
    fut.add_done_callback(_consume_future_exception)


def _return_lease_on_cleanup(pool: WarmPool, lease: WorkerLease) -> None:
    """Return an abandoned lease off-loop (idempotent per lease)."""
    _schedule_cleanup_action(pool.return_alive, lease, action="lease return")


async def _return_reclaimed_lease_and_signal(
    pool: WarmPool,
    lease: WorkerLease,
    done_event: threading.Event,
) -> None:
    """Return a cancelled-at-bind lease off-loop and signal ``done_event``.

    Uses the event loop's default executor (separate from ``_cleanup_executor``
    and the single-threaded ``_fallback_cleanup_worker``) with an inline
    fallback so a concurrent Stop awaiting ``done_event`` on the fallback
    thread can never deadlock behind this return.
    """

    def _return_and_signal() -> None:
        try:
            pool.return_alive(lease)
        except Exception:  # noqa: BLE001 — preserve [DONE] stream while signalling Stop
            logger.exception("Failed to return reclaimed chat worker lease")
        finally:
            done_event.set()

    loop = asyncio.get_running_loop()
    try:
        fut = loop.run_in_executor(None, _return_and_signal)
    except Exception:  # noqa: BLE001 — fall back inline so lease and signal cannot leak
        logger.error(
            "Default executor unavailable for reclaimed lease return; running inline",
            exc_info=True,
        )
        _return_and_signal()
        return

    try:
        await asyncio.shield(fut)
    except asyncio.CancelledError:
        fut.add_done_callback(_consume_future_exception)
        raise


async def _wait_until_started_or_done(
    started_evt: asyncio.Event,
    fut: asyncio.Future[Any],
    deadline: float,
    cancelled_evt: asyncio.Event | None = None,
) -> None:
    if cancelled_evt is not None and cancelled_evt.is_set():
        raise _PendingSlotCancelledError()
    remaining = deadline - time.monotonic()
    if remaining <= 0 or started_evt.is_set() or fut.done():
        return
    wait_started = asyncio.create_task(started_evt.wait())
    wait_tasks: set[asyncio.Future[Any]] = {wait_started, fut}
    wait_cancel: asyncio.Task[bool] | None = None
    if cancelled_evt is not None:
        wait_cancel = asyncio.create_task(cancelled_evt.wait())
        wait_tasks.add(wait_cancel)
    try:
        done, _ = await asyncio.wait(
            wait_tasks,
            timeout=remaining,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if wait_cancel is not None and wait_cancel in done:
            raise _PendingSlotCancelledError()
    finally:
        if not wait_started.done():
            wait_started.cancel()
        if wait_cancel is not None and not wait_cancel.done():
            wait_cancel.cancel()


async def _await_future_or_cancel(
    fut: asyncio.Future[WorkerLease],
    cancelled_evt: asyncio.Event | None,
) -> WorkerLease:
    if cancelled_evt is None:
        return await asyncio.shield(fut)
    if cancelled_evt.is_set():
        raise _PendingSlotCancelledError()
    wait_cancel = asyncio.create_task(cancelled_evt.wait())
    shielded = asyncio.shield(fut)
    result_consumed = False
    try:
        done, _ = await asyncio.wait(
            {shielded, wait_cancel},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if wait_cancel in done:
            raise _PendingSlotCancelledError()
        result_consumed = True
        return shielded.result()
    finally:
        if not wait_cancel.done():
            wait_cancel.cancel()
        if not result_consumed:
            shielded.add_done_callback(_consume_future_exception)


def _register_cancel_wake(
    pending_slot: _Slot | None,
    loop: asyncio.AbstractEventLoop,
) -> tuple[asyncio.Event | None, Callable[[], None] | None]:
    if pending_slot is None:
        return None, None
    cancelled_evt = asyncio.Event()

    def _wake() -> None:
        try:
            loop.call_soon_threadsafe(cancelled_evt.set)
        except RuntimeError:
            pass

    with _slot_lock:
        if pending_slot.cancelled.is_set() or pending_slot.released.is_set():
            raise _PendingSlotCancelledError()
        pending_slot.cancel_callbacks.append(_wake)
    return cancelled_evt, _wake


def _unregister_cancel_wake(
    pending_slot: _Slot | None,
    wake: Callable[[], None] | None,
) -> None:
    if pending_slot is None or wake is None:
        return
    with _slot_lock:
        try:
            pending_slot.cancel_callbacks.remove(wake)
        except ValueError:
            pass


async def _acquire_worker(
    pool: WarmPool,
    *,
    pending_slot: _Slot | None = None,
) -> WorkerLease:
    """Acquire a worker lease off the event loop without leaking on cancellation.

    Runs on ``_acquire_executor`` so positive ``acquire_timeout`` waits cannot
    exhaust the default executor, orphan preemption, or ``_cleanup_executor``.
    Executor queue time counts against ``pool.acquire_timeout``: if admission
    cannot start before the deadline, the call raises
    ``WorkerPoolExhaustedError`` without starting a late checkout. Every
    submitted callable guarantees single ownership of its lease — either
    delivered to the caller or returned off-loop — even if cancelled or if
    ``submit()`` raises after queuing the work item.
    """
    loop = asyncio.get_running_loop()
    cancelled_evt, cancel_wake = _register_cancel_wake(pending_slot, loop)

    timeout = pool.acquire_timeout
    if timeout == 0.0 and pool.active_count >= pool.max_workers:
        _unregister_cancel_wake(pending_slot, cancel_wake)
        raise WorkerPoolExhaustedError(max_workers=pool.max_workers)
    deadline = None if timeout == 0.0 else time.monotonic() + timeout

    state_lock = threading.Lock()
    started = False
    abandoned = False
    delivered = False
    result_lease: WorkerLease | None = None
    started_evt = asyncio.Event()

    def _run() -> WorkerLease:
        nonlocal started, abandoned, result_lease
        with state_lock:
            if abandoned or (
                pending_slot is not None
                and (pending_slot.cancelled.is_set() or pending_slot.released.is_set())
            ):
                abandoned = True
                if pending_slot is not None and pending_slot.cancelled.is_set():
                    raise _PendingSlotCancelledError()
                raise WorkerPoolExhaustedError(max_workers=pool.max_workers)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    abandoned = True
                    raise WorkerPoolExhaustedError(max_workers=pool.max_workers)
                call_timeout = remaining
            else:
                call_timeout = 0.0
            started = True
        try:
            loop.call_soon_threadsafe(started_evt.set)
        except RuntimeError:
            pass

        lease = pool.acquire_lease(timeout=call_timeout)
        with state_lock:
            if abandoned or (
                pending_slot is not None
                and (pending_slot.cancelled.is_set() or pending_slot.released.is_set())
            ):
                return_now = True
            else:
                result_lease = lease
                return_now = False
        if return_now:
            _return_lease_on_cleanup(pool, lease)
            if pending_slot is not None and pending_slot.cancelled.is_set():
                raise _PendingSlotCancelledError()
            raise WorkerPoolExhaustedError(max_workers=pool.max_workers)
        return lease

    cf_future: Future[WorkerLease] | None = None
    fut: asyncio.Future[WorkerLease] | None = None
    try:
        cf_future = _acquire_executor.submit(_run)
        fut = asyncio.wrap_future(cf_future, loop=loop)
        if deadline is not None:
            await _wait_until_started_or_done(
                started_evt, fut, deadline, cancelled_evt=cancelled_evt
            )
            if not fut.done():
                with state_lock:
                    if not started:
                        abandoned = True
                    timed_out_in_queue = abandoned
                if timed_out_in_queue:
                    raise WorkerPoolExhaustedError(max_workers=pool.max_workers)
        try:
            lease = await _await_future_or_cancel(fut, cancelled_evt)
        except WorkerPoolExhaustedError:
            if pending_slot is not None and pending_slot.cancelled.is_set():
                raise _PendingSlotCancelledError() from None
            raise
        with state_lock:
            if pending_slot is not None and (
                pending_slot.cancelled.is_set() or pending_slot.released.is_set()
            ):
                abandoned = True
                result_lease = lease
                raise _PendingSlotCancelledError()
            delivered = True
            result_lease = None
        return lease
    except BaseException:
        with state_lock:
            abandoned = True
            orphan_lease = None if delivered else result_lease
            result_lease = None
        if fut is not None:
            fut.add_done_callback(_consume_future_exception)
        if cf_future is not None:
            cf_future.cancel()
        if orphan_lease is not None:
            _return_lease_on_cleanup(pool, orphan_lease)
        raise
    finally:
        _unregister_cancel_wake(pending_slot, cancel_wake)


async def _replace_and_acquire_worker(
    pool: WarmPool,
    orphan: _Slot,
    *,
    pending_slot: _Slot | None = None,
) -> WorkerLease:
    """Atomically retire *orphan* and acquire its replacement worker lease.

    Dispatches on ``_preempt_executor`` so orphan preemption never queues behind
    ordinary capacity waiters on ``_acquire_executor`` and never starves
    Stop/release work on ``_cleanup_executor``. The orphan is only cancelled and
    claimed once the preemption task actually starts running, so a follow-up
    that expires in the queue or fails before start leaves the old run intact.
    """
    orphan_target: PrewarmedWorker | WorkerLease | None = (
        orphan.lease if orphan.lease is not None else orphan.worker
    )
    orphan_pool = orphan.pool if orphan.pool is not None else pool
    timeout = pool.acquire_timeout
    deadline = None if timeout == 0.0 else time.monotonic() + timeout
    loop = asyncio.get_running_loop()
    cancelled_evt, cancel_wake = _register_cancel_wake(pending_slot, loop)

    state_lock = threading.Lock()
    started = False
    orphan_claimed = False
    abandoned = False
    delivered = False
    result_lease: WorkerLease | None = None
    started_evt = asyncio.Event()

    def _mark_orphan_retired() -> None:
        orphan.release_done.set()
        if pending_slot is not None:
            with _slot_lock:
                if pending_slot.preempting is orphan:
                    pending_slot.preempting = None

    def _run() -> WorkerLease:
        nonlocal started, orphan_claimed, abandoned, result_lease
        with _slot_lock:
            with state_lock:
                if abandoned or (
                    pending_slot is not None
                    and (
                        pending_slot.cancelled.is_set()
                        or pending_slot.released.is_set()
                    )
                ):
                    abandoned = True
                    if pending_slot is not None and pending_slot.cancelled.is_set():
                        raise _PendingSlotCancelledError()
                    raise WorkerPoolExhaustedError(max_workers=pool.max_workers)
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        abandoned = True
                        raise WorkerPoolExhaustedError(max_workers=pool.max_workers)
                    call_timeout = remaining
                else:
                    call_timeout = 0.0
                started = True
                if not orphan.released.is_set() and orphan_target is not None:
                    orphan.cancelled.set()
                    orphan.released.set()
                    orphan.client_alive.clear()
                    orphan_claimed = True
                else:
                    orphan_claimed = False
                    if (
                        pending_slot is not None
                        and pending_slot.preempting is orphan
                        and orphan.release_done.is_set()
                    ):
                        pending_slot.preempting = None
        try:
            loop.call_soon_threadsafe(started_evt.set)
        except RuntimeError:
            pass

        cancel_event = pending_slot.cancelled if pending_slot is not None else None
        if orphan_claimed and orphan_target is not None:
            if orphan_pool is pool:
                try:
                    lease = pool.replace_and_acquire_lease(
                        orphan_target,
                        timeout=call_timeout,
                        cancel_event=cancel_event,
                        on_retire_done=_mark_orphan_retired,
                    )
                finally:
                    _mark_orphan_retired()
            else:
                # Retire directly on ``_preempt_executor`` (not ``_cleanup_executor``
                # or the single-threaded ``_fallback_cleanup_worker``) so a
                # concurrent Stop awaiting ``orphan.release_done`` on the cleanup
                # path can never deadlock behind this retirement.
                try:
                    try:
                        orphan_pool.replace(orphan_target)
                    except Exception:  # noqa: BLE001 — preserve replacement acquire
                        logger.exception(
                            "Failed to retire preempted orphan on prior pool"
                        )
                finally:
                    _mark_orphan_retired()
                if cancel_event is not None and cancel_event.is_set():
                    raise _PendingSlotCancelledError()
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise WorkerPoolExhaustedError(max_workers=pool.max_workers)
                    call_timeout = remaining
                lease = pool.acquire_lease(timeout=call_timeout)
        else:
            if cancel_event is not None and cancel_event.is_set():
                raise _PendingSlotCancelledError()
            lease = pool.acquire_lease(timeout=call_timeout)

        with state_lock:
            if abandoned or (
                pending_slot is not None
                and (pending_slot.cancelled.is_set() or pending_slot.released.is_set())
            ):
                return_now = True
            else:
                result_lease = lease
                return_now = False
        if return_now:
            _return_lease_on_cleanup(pool, lease)
            if pending_slot is not None and pending_slot.cancelled.is_set():
                raise _PendingSlotCancelledError()
            raise WorkerPoolExhaustedError(max_workers=pool.max_workers)
        return lease

    cf_future: Future[WorkerLease] | None = None
    fut: asyncio.Future[WorkerLease] | None = None
    try:
        cf_future = _preempt_executor.submit(_run)
        fut = asyncio.wrap_future(cf_future, loop=loop)
        if deadline is not None:
            await _wait_until_started_or_done(
                started_evt, fut, deadline, cancelled_evt=cancelled_evt
            )
            if not fut.done():
                with _slot_lock:
                    with state_lock:
                        if not started:
                            abandoned = True
                        timed_out_in_queue = abandoned
                if timed_out_in_queue:
                    raise WorkerPoolExhaustedError(max_workers=pool.max_workers)
        try:
            lease = await _await_future_or_cancel(fut, cancelled_evt)
        except WorkerPoolExhaustedError:
            if pending_slot is not None and pending_slot.cancelled.is_set():
                raise _PendingSlotCancelledError() from None
            raise
        with state_lock:
            if pending_slot is not None and (
                pending_slot.cancelled.is_set() or pending_slot.released.is_set()
            ):
                abandoned = True
                result_lease = lease
                raise _PendingSlotCancelledError()
            delivered = True
            result_lease = None
        return lease
    except BaseException:
        with _slot_lock:
            with state_lock:
                abandoned = True
                was_claimed = orphan_claimed
                orphan_lease = None if delivered else result_lease
                result_lease = None
            if pending_slot is not None:
                if _active_slots.get(pending_slot.key) is pending_slot:
                    if (
                        not was_claimed
                        and not orphan.released.is_set()
                        and not pending_slot.cancelled.is_set()
                    ):
                        # Preemption never started: leave the orphaned run
                        # undisturbed so it finishes and persists normally.
                        _active_slots[pending_slot.key] = orphan
                    else:
                        del _active_slots[pending_slot.key]
                pending_slot.preempting = None
                pending_slot.client_alive.clear()
                pending_slot.released.set()
                pending_slot.release_done.set()
                pending_slot.finished.set()
        if fut is not None:
            fut.add_done_callback(_consume_future_exception)
        if cf_future is not None:
            cf_future.cancel()
        if orphan_lease is not None:
            _return_lease_on_cleanup(pool, orphan_lease)
        raise
    finally:
        _unregister_cancel_wake(pending_slot, cancel_wake)


async def _watch_disconnect(http_request: Request, slot: _Slot) -> None:
    """Mark the slot orphaned the moment the ASGI client disconnects.

    Without this, the sync streaming generator only learns the client is
    gone when its next write to the socket fails — and the kernel happily
    buffers small heartbeat writes, so that signal can lag by tens of
    seconds, holding the slot and forcing follow-up requests into 409.

    Crucially, this only clears ``client_alive`` — it never cancels the
    run or releases the slot itself. A disconnected client (navigated
    away, switched to another conversation, closed the tab) must not cut
    the agent off mid-answer: ``_pump`` keeps draining the worker and
    persisting the result regardless of whether anyone is watching, so the
    run always finishes and the full answer always lands in the
    conversation. Clearing ``client_alive`` only makes the slot eligible
    for preemption — i.e. a genuinely new question posted into the same
    conversation (see ``_try_claim_slot``) is what actually cancels an
    orphaned run, not the mere act of disconnecting.
    """

    while slot.client_alive.is_set():
        try:
            disconnected = await http_request.is_disconnected()
        except Exception:  # noqa: BLE001 — defensive; never want to leak
            logger.exception("Disconnect watchdog failed")
            return
        if disconnected:
            slot.client_alive.clear()
            return
        await asyncio.sleep(_DISCONNECT_POLL_S)


def _build_charts_event(slot: _Slot, answer: dict[str, Any]) -> dict[str, Any] | None:
    """Compute and persist Message 2 (chart, or the raw result table) for ``answer``.

    Runs unconditionally from ``_pump`` — the same guarantee the SQL answer
    already gets — instead of depending on a browser tab staying around to
    ask for it. Returns the SSE event to buffer (so any live/reattached
    consumer renders it immediately), or ``None`` when there's nothing to
    show (no executed result).
    """

    # Stateless calls (no ``conversation_id``) have nowhere to persist a
    # chart bubble to, so they simply don't get one.
    if slot.conversation_id is None or slot.user_id is None:
        return None

    sql_response_from_db = answer.get("sql_response_from_db")
    if not sql_response_from_db:
        return None

    # A result shown as a table gets its short title from the same model call that
    # chose the table, so it never waits for a call of its own.
    visualization = Visualization()
    llm = _non_reasoning_llm or _reasoning_llm
    if llm is not None:
        try:
            is_visualization_enabled = is_flag_enabled("visualization_enabled")
            if is_visualization_enabled:
                visualization = analyze_and_visualize(
                    llm=llm,
                    question=slot.question,
                    sql=str(answer.get("sql_code") or ""),
                    sql_response_from_db=sql_response_from_db,
                )
        except Exception:  # noqa: BLE001 — charts are best-effort
            logger.exception("Chart generation failed")

    if slot.cancelled.is_set():
        return None

    built = build_result_message(
        sql_response_from_db, visualization.charts, visualization.table_title
    )
    if built is None:
        return None
    content, sql_response = built

    if slot.cancelled.is_set():
        return None

    try:
        wrote = persist_result_message(
            conversation_id=slot.conversation_id,
            user_id=slot.user_id,
            content=content,
            sql_response=sql_response,
            turn_id=slot.turn_id,
            is_cancelled=slot.cancelled.is_set,
        )
        if wrote is False:
            return None
    except Exception:  # noqa: BLE001 — persistence must not break SSE
        logger.exception("Failed to persist chart/result message")

    return {"type": "charts", "content": content, "sql_response": sql_response}


def _pump(slot: _Slot) -> None:
    """Drain ``slot.worker``'s event queue into ``slot.buffer``.

    Runs in its own thread, independent of any HTTP request/response — this
    decoupling is what lets a reloaded/reopened browser tab "reconnect" via
    ``/chat/watch`` and see every step of a run from the start, not just
    whatever happens to arrive after it joins. Releases the slot back to
    the pool once the run ends, naturally or via error, regardless of
    whether anyone is currently watching.
    """

    persisted = False

    def persist_event(event: dict) -> bool:
        """Persist a terminal event; return False if cancelled or superseded."""
        nonlocal persisted
        if slot.cancelled.is_set():
            return False
        if persisted or slot.user_id is None or slot.analytics_id is None:
            return True

        event_type = event.get("type")
        if event_type == "result":
            answer = event.get("answer") or {}
            response = str(answer.get("response") or "")
            # An answer the agent gave up on (``unconstructable_sql_response``)
            # carries no SQL, even when a query did run earlier in the turn.
            # Fall back to the last one streamed so the failed query is still
            # in history, matching what the user watched live.
            sql_code = answer.get("sql_code") or slot.last_sql
            target_db = event.get("target_db") or None
        elif event_type == "error":
            response = str(event.get("message") or "")
            sql_code = slot.last_sql
            target_db = None
        else:
            return True
        if not response and not sql_code:
            return True

        try:
            if slot.conversation_id is not None:
                wrote = persist_assistant_result(
                    conversation_id=slot.conversation_id,
                    user_id=slot.user_id,
                    analytics_id=slot.analytics_id,
                    response=response,
                    sql_code=sql_code,
                    target_db=target_db,
                    turn_id=slot.turn_id,
                    is_cancelled=slot.cancelled.is_set,
                )
                if wrote is False:
                    return False
            else:
                persist_analytics_result(
                    analytics_id=slot.analytics_id,
                    user_id=slot.user_id,
                    response=response,
                    sql_code=sql_code,
                    target_db=target_db,
                )
            persisted = True
        except Exception:  # noqa: BLE001 — persistence must not break SSE
            logger.exception("Failed to persist assistant conversation turn")
        return True

    completed = False
    try:
        assert slot.worker is not None
        for item in slot.worker.events():
            if slot.cancelled.is_set():
                break
            if item is None:
                # Just a queue-poll heartbeat from the worker side; the
                # heartbeat clients actually see is generated per-consumer
                # in `_stream_slot` instead, so there's nothing to buffer.
                continue
            event = item
            if event.get("type") == "step":
                node_name = event.get("node", "")
                event = {**event, "label": NODE_LABELS.get(node_name, node_name)}
            elif event.get("type") == "sql":
                # Streamed straight through for the live view; remembered so
                # the failure paths above have something to persist.
                slot.last_sql = str(event.get("sql") or "") or None
            if not persist_event(event):
                break
            with slot.buffer_lock:
                slot.buffer.append(event)
            if event.get("type") == "result" and not slot.cancelled.is_set():
                try:
                    charts_event = _build_charts_event(slot, event.get("answer") or {})
                except Exception:  # noqa: BLE001 — the chart step must not break the run
                    logger.exception("Chart step failed")
                    charts_event = None
                if charts_event is not None:
                    with slot.buffer_lock:
                        slot.buffer.append(charts_event)
        completed = True
    except Exception as exc:  # noqa: BLE001 — surface worker/IPC failures and retire worker
        logger.exception("Agent stream failed")
        slot.worker_failed = True
        error_event = {"type": "error", "message": f"Agent stream failed: {exc}"}
        if persist_event(error_event):
            with slot.buffer_lock:
                slot.buffer.append(error_event)
    finally:
        if not completed and not slot.cancelled.is_set():
            slot.worker_failed = True
        slot.finished.set()
        _release(slot)


def _subject_token(http_request: Request) -> str | None:
    """Return the caller's SSO JWT when a connection authenticates as the user.

    The frontend forwards the browser user's SSO token as
    ``Authorization: Bearer``. Fail closed: when any connection has
    "Authenticate as signed-in user" enabled, a request without a token is
    rejected rather than allowed to run under that connection's PAT.
    """
    from auto_ontology.connectors.databricks_oauth import (
        any_connection_uses_sso_federation,
    )

    if not any_connection_uses_sso_federation():
        return None

    header = http_request.headers.get("authorization") or ""
    scheme, _, token = header.partition(" ")
    token = token.strip()
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(
            status_code=401,
            detail=(
                "A connection is configured to authenticate as the signed-in "
                "user, but the request carried no SSO token."
            ),
        )
    return token


def _stream_slot(slot: _Slot) -> Generator[str, None, None]:
    """Replay ``slot.buffer`` from the start, then tail it live.

    Shared by the submitting request and any later ``/chat/watch``
    reconnects — every consumer just reads the same growing buffer, so a
    client that reconnects mid-run sees every step from the beginning
    before catching up to the live tail.
    """

    index = 0
    while True:
        with slot.buffer_lock:
            new_events = slot.buffer[index:]
            index = len(slot.buffer)
        for event in new_events:
            yield _sse(event)
        if new_events:
            continue
        if slot.finished.is_set():
            break
        # SSE comment — keeps the connection alive against any intermediary
        # (proxy/load balancer) that drops idle streams. Clients ignore
        # non-"data:" lines.
        yield ": ping\n\n"
        time.sleep(_BUFFER_POLL_S)

    yield "data: [DONE]\n\n"


@router.post(
    "/chat/completions",
    response_class=EventStreamResponse,
    responses=SSE_RESPONSES,
)
async def chat_completions(
    request: ChatRequest, http_request: Request
) -> StreamingResponse:
    """Run the agent on one chat message and stream OpenAI-style SSE frames back.

    The agent answers data questions with SQL, and answers greetings and
    questions about the catalog's tables, attributes and terms from the catalog
    without SQL. Emits a ``sql`` event once the agent has a validated query,
    just before it executes, so callers can show the SQL while it runs. Emits
    the final answer (with its SQL, when there is one) as a ``result`` event,
    then — if that
    answer has an executed result — generates and persists the chart/table
    bubble itself and streams it back as a ``charts`` event before the stream
    closes with ``[DONE]``. Callers that only care about the text/SQL answer
    can still stop reading after ``result``; the chart step and its
    persistence happen server-side regardless of whether anyone keeps
    listening (see ``_build_charts_event``).

    Requires a compiled semantic layer; without one the request is rejected with
    409 rather than run against a bare schema. ``conversation_id`` persists the
    turn and claims that conversation's single run slot — a second concurrent
    request for the same conversation gets 409 too. Omitting ``conversation_id``
    runs the question statelessly: no history, no persisted turn, and no chart
    step (``_build_charts_event`` needs a conversation to save into).
    """
    logger.info("Chat completions request: %s", request.model_dump())

    # Block chat when the semantic layer hasn't been built — no connectors/graph
    # run happens. The chat page gates on the status API; this is the backstop.
    if not semantic_layer_calculated():
        raise HTTPException(status_code=409, detail=_SEMANTIC_MISSING_MSG)

    target_db = await asyncio.to_thread(_resolve_chat_target_db, request.target_db)

    # Conversation persistence trusts identity forwarded by the private Next.js
    # gateway; only calls that persist (i.e. carry a conversation_id) need it.
    user_id = resolve_internal_user(
        http_request, required=request.conversation_id is not None
    )
    key = (
        f"{user_id}:{request.conversation_id}"
        if request.conversation_id is not None
        else str(uuid.uuid4())
    )

    subject_token = _subject_token(http_request)

    # Reserve the conversation slot BEFORE waiting for pool admission so:
    # - A concurrent request for the same conversation gets 409 (not 503) even
    #   while this request waits on cold startup or capacity.
    # - Stop can cancel this pending owner (and any unclaimed orphan it is
    #   waiting to preempt) instead of acknowledging a released orphan.
    # - An orphaned predecessor is only cancelled/retired once preemption
    #   actually starts executing, leaving it untouched on pre-start queue expiry.
    slot = _Slot(
        key=key,
        worker=None,
        user_id=user_id,
        conversation_id=request.conversation_id,
        analytics_id=None,
        question=request.question,
        client_alive=threading.Event(),
        cancelled=threading.Event(),
        released=threading.Event(),
    )
    slot.client_alive.set()

    preempted_orphan: _Slot | None = None
    if request.conversation_id is not None:
        preempted_orphan = _try_claim_slot(slot)

    try:
        pool = get_pool()
        if preempted_orphan is not None:
            lease = await _replace_and_acquire_worker(
                pool, preempted_orphan, pending_slot=slot
            )
        else:
            lease = await _acquire_worker(
                pool,
                pending_slot=slot if request.conversation_id is not None else None,
            )
    except _PendingSlotCancelledError:
        with _slot_lock:
            if _active_slots.get(key) is slot:
                del _active_slots[key]
            slot.preempting = None
            slot.client_alive.clear()
            slot.released.set()
            slot.release_done.set()
            slot.finished.set()
        return StreamingResponse(
            iter(["data: [DONE]\n\n"]),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )
    except WorkerPoolExhaustedError as exc:
        if request.conversation_id is not None:
            with _slot_lock:
                if _active_slots.get(key) is slot:
                    if (
                        preempted_orphan is not None
                        and not preempted_orphan.released.is_set()
                        and not slot.cancelled.is_set()
                    ):
                        _active_slots[key] = preempted_orphan
                    else:
                        del _active_slots[key]
                slot.preempting = None
                slot.client_alive.clear()
                slot.released.set()
                slot.release_done.set()
                slot.finished.set()
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"Retry-After": _POOL_BUSY_RETRY_AFTER_S},
        ) from exc
    except BaseException:
        if request.conversation_id is not None:
            with _slot_lock:
                if _active_slots.get(key) is slot:
                    if (
                        preempted_orphan is not None
                        and not preempted_orphan.released.is_set()
                        and not slot.cancelled.is_set()
                    ):
                        _active_slots[key] = preempted_orphan
                    else:
                        del _active_slots[key]
                slot.preempting = None
                slot.client_alive.clear()
                slot.released.set()
                slot.release_done.set()
                slot.finished.set()
        raise

    # Atomically bind the acquired lease to our slot. If Stop cancelled this
    # pending slot right as the lease arrived, return the clean worker alive
    # immediately without running DB prep or submitting.
    with _slot_lock:
        if (
            slot.cancelled.is_set()
            or slot.released.is_set()
            or (
                request.conversation_id is not None
                and _active_slots.get(key) is not slot
            )
        ):
            reclaim_lease = True
            if _active_slots.get(key) is slot:
                del _active_slots[key]
            slot.preempting = None
            slot.client_alive.clear()
            slot.released.set()
            slot.finished.set()
        else:
            slot.worker = lease.worker
            slot.lease = lease
            slot.pool = pool
            slot.preempting = None
            if request.conversation_id is None:
                _active_slots[key] = slot
            reclaim_lease = False

    if reclaim_lease:
        await _return_reclaimed_lease_and_signal(pool, lease, slot.release_done)
        return StreamingResponse(
            iter(["data: [DONE]\n\n"]),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    worker = lease.worker
    prep_cancelled = threading.Event()
    submitted = False
    pump_started = False
    try:
        conversation_history: list[dict[str, str | None]] = []
        if request.conversation_id is not None and user_id is not None:

            def _is_prep_cancelled() -> bool:
                return prep_cancelled.is_set() or slot.cancelled.is_set()

            prep_task = asyncio.create_task(
                asyncio.to_thread(
                    prepare_conversation,
                    conversation_id=request.conversation_id,
                    user_id=user_id,
                    question=request.question,
                    source=http_request.headers.get("x-auto-ontology-source") or "api",
                    is_cancelled=_is_prep_cancelled,
                )
            )
            try:
                prepared = await prep_task
            except ConversationTurnCancelledError:
                if not slot.released.is_set():
                    await _release_off_loop(slot)
                slot.finished.set()
                return StreamingResponse(
                    iter(["data: [DONE]\n\n"]),
                    media_type="text/event-stream",
                    headers=_SSE_HEADERS,
                )
            except ConversationAccessError as exc:
                raise HTTPException(
                    status_code=404, detail="Conversation not found"
                ) from exc
            except asyncio.CancelledError:
                prep_cancelled.set()
                prep_task.add_done_callback(_consume_future_exception)
                raise
            except Exception as exc:
                logger.exception("Failed to prepare conversation history")
                raise HTTPException(
                    status_code=503, detail="Conversation storage unavailable"
                ) from exc

            slot.analytics_id = prepared.analytics_id
            slot.turn_id = getattr(prepared, "user_message_id", None)
            conversation_history = [
                {
                    "question": turn.question,
                    "response": turn.response,
                    "sql_code": turn.sql_code,
                }
                for turn in prepared.history
            ]
        elif user_id is not None:
            try:
                slot.analytics_id = await asyncio.to_thread(
                    create_stateless_analytics,
                    user_id=user_id,
                    question=request.question,
                    source=http_request.headers.get("x-auto-ontology-source") or "api",
                )
            except Exception:  # noqa: BLE001 — analytics is best-effort
                logger.exception("Failed to create stateless conversation analytics")

        if slot.cancelled.is_set() or slot.released.is_set():
            if not slot.released.is_set():
                await _release_off_loop(slot)
            slot.finished.set()
            return StreamingResponse(
                iter(["data: [DONE]\n\n"]),
                media_type="text/event-stream",
                headers=_SSE_HEADERS,
            )

        # Once ``submit()`` is attempted, the worker's output queue may carry
        # events for this caller; until ``_pump`` owns draining it, any failure
        # (including ``Thread.start()`` raising) must retire the worker rather
        # than returning it alive for another caller to reuse.
        submitted = True
        worker.submit(
            request.question,
            prediction=request.prediction,
            target_db=target_db,
            subject_token=subject_token,
            conversation_history=conversation_history,
            evidence=request.evidence,
            user_id=user_id,
        )

        threading.Thread(target=_pump, args=(slot,), daemon=True).start()
        pump_started = True
    except BaseException:
        prep_cancelled.set()
        if not pump_started:
            slot.finished.set()
            if submitted:
                slot.worker_failed = True
            try:
                await _release_off_loop(slot)
            except Exception:  # noqa: BLE001 — preserve original setup error
                logger.exception("Failed to release chat slot after setup error")
        raise

    asyncio.create_task(_watch_disconnect(http_request, slot))

    return StreamingResponse(
        _stream_slot(slot),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@router.get(
    "/chat/watch",
    response_class=EventStreamResponse,
    responses=SSE_RESPONSES,
)
async def chat_watch(conversation_id: UUID, request: Request) -> StreamingResponse:
    """Reattach to an in-flight run for ``conversation_id``, if any.

    Purely a passive observer: it never submits a question, never touches
    ``client_alive``/``cancelled`` (so it can't trigger or block the 409
    "Conversation in progress" logic in `_try_claim_slot`), and has no
    effect on the run if it disconnects. This is what lets a reloaded or
    reopened browser tab recover the live progress UI (and, once it lands,
    the final answer) for a run it didn't itself start — replaying every
    buffered step from the beginning, then tailing new ones as they arrive.

    If nothing is running for this conversation, the stream ends
    immediately with `[DONE]` and no events, which the frontend treats
    identically to "nothing to resume" — no separate status endpoint
    needed.
    """

    user_id = resolve_internal_user(request, required=True)
    key = f"{user_id}:{conversation_id}"
    with _slot_lock:
        slot = _active_slots.get(key)

    if slot is None:
        return StreamingResponse(
            iter(["data: [DONE]\n\n"]),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    return StreamingResponse(
        _stream_slot(slot),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@router.get("/chat/starter-questions", response_model=StarterQuestionsResponse)
def chat_starter_questions() -> dict[str, Any]:
    """Suggested first questions for the empty chat.

    Built from the connected semantic layer (real measures, dates and entities
    joined by foreign keys), one per visual: a trend, a ranking, a comparison
    and a single total. Empty when the semantic layer has not been calculated.
    """
    return {"questions": as_payload(fetch_starter_questions())}


@router.post("/chat/cancel", response_model=ChatCancelResponse)
async def chat_cancel(conversation_id: UUID, request: Request) -> dict[str, bool]:
    """Abort the in-flight run for ``conversation_id``, if any.

    Backs the chat UI's Stop button. Without this, stopping only detached
    the browser while the agent kept running and holding the slot, so the
    very next question in the same conversation was rejected with 409.

    Killing the worker makes ``PrewarmedWorker.events()`` return rather
    than raise, so ``_pump`` appends no error event: the run's buffer ends
    with whatever steps completed and the stream closes with ``[DONE]``.
    Consumers therefore see a run that stopped without an answer, and the
    conversation keeps its user turn with no assistant reply.
    """

    user_id = resolve_internal_user(request, required=True)
    key = f"{user_id}:{conversation_id}"
    with _slot_lock:
        slot = _active_slots.get(key)
        if slot is None:
            return {"cancelled": False}
        slot.cancelled.set()
        callbacks = list(slot.cancel_callbacks)
        slot.cancel_callbacks.clear()
        preempted = slot.preempting
        if preempted is not None and not preempted.release_done.is_set():
            if not preempted.released.is_set():
                preempted.cancelled.set()
        else:
            slot.preempting = None
            preempted = None

    for callback in callbacks:
        try:
            callback()
        except Exception:  # noqa: BLE001
            logger.exception("Chat cancel wake callback failed")

    # Schedule both releases off-loop before awaiting either one so cancellation
    # during the first await cannot leak the preempted orphan's release.
    loop = asyncio.get_running_loop()
    targets = [slot] if preempted is None else [slot, preempted]
    release_futures = [_dispatch_release_off_loop(target, loop) for target in targets]
    first_error: Exception | None = None
    for idx, fut in enumerate(release_futures):
        try:
            await asyncio.shield(fut)
        except asyncio.CancelledError:
            for remaining_fut in release_futures[idx:]:
                remaining_fut.add_done_callback(_consume_future_exception)
            raise
        except Exception as exc:  # noqa: BLE001 — still await remaining releases
            if first_error is None:
                first_error = exc
    if first_error is not None:
        raise first_error
    return {"cancelled": True}
