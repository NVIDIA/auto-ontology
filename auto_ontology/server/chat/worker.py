# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Long-lived prewarmed agent subprocess + bounded warm worker pool.

The agent pipeline is sync Python that spends most of its time inside
C-level calls (psycopg, httpx, embedding clients). We can't interrupt
those from another Python thread, so cancellation has to go through the
OS via process kill — same constraint as before.

What's new vs. spawn-per-request: we keep **one** subprocess alive
between requests. It imports the agent and builds the
retriever/connector singletons once, then loops on an input queue:
``("ask", question)`` → stream agent events on the output queue → idle
again. The cold-start cost is paid at server boot and at each cancel
(when we kill+respawn), not per request.

The router (see ``router.py``) allows one in-flight stream *per
conversation* so distinct conversations may run concurrently, up to a
bounded maximum number of live checked-out workers configured by
``AUTO_ONTOLOGY_MAX_CHAT_WORKERS`` (default 8). The pool keeps at most one
prewarmed standby spare outside the active slots; additional concurrent
conversations cold-start on demand until the cap is reached, after which
``acquire()`` raises ``WorkerPoolExhaustedError`` (or waits up to
``AUTO_ONTOLOGY_CHAT_WORKER_ACQUIRE_TIMEOUT_S`` before failing).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import inspect
import itertools
import logging
import math
import multiprocessing as mp
import os
import threading
import time
from queue import Empty
from typing import Any, Callable, Generator, Iterator

logger = logging.getLogger(__name__)

# Wire-format tags. ``ready`` is sent once after imports + retriever/connector
# init complete, so the pool can tell a warming worker from a fully usable
# one (the parent doesn't strictly *need* to wait — submit() will just block
# on the worker's in_queue.get() until the loop runs — but knowing readiness
# helps with logging/health checks).
_TAG_READY = "ready"
_TAG_EVENT = "event"
_TAG_DONE = "done"
_TAG_ERROR = "error"

# Inbound message tags (parent → worker).
_MSG_ASK = "ask"

# How often events() polls the outbound queue. Doubles as the heartbeat
# cadence the router uses to write SSE comments.
_QUEUE_POLL_S = 0.25

# Grace window between SIGTERM and SIGKILL.
_TERMINATE_GRACE_S = 1.0

# Background reaper polling cadence when a retiring subprocess does not confirm
# exit immediately after ``kill()``.
_REAP_POLL_INITIAL_S = 0.05
_REAP_POLL_MAX_S = 0.5

# Maximum time ``WarmPool.shutdown()`` waits for in-flight startup threads to
# unwind after terminating their children.
_SHUTDOWN_STARTUP_WAIT_S = 0.5

# Bounded retry budget ``WarmPool.shutdown()`` spends retrying termination of
# children that survive the first kill pass before returning surviving count.
_SHUTDOWN_RETRY_BUDGET_S = 0.5

# Bounded concurrency configuration for ``WarmPool``.
# Each worker is a full Python subprocess importing LangChain, retrievers, and
# connectors, and each active worker drives paid LLM calls. Cap concurrent
# checkouts by default and fail fast on saturation so request floods cannot
# exhaust pod memory, LLM budgets, or FastAPI's shared threadpool.
MAX_CHAT_WORKERS_ENV = "AUTO_ONTOLOGY_MAX_CHAT_WORKERS"
CHAT_WORKER_ACQUIRE_TIMEOUT_ENV = "AUTO_ONTOLOGY_CHAT_WORKER_ACQUIRE_TIMEOUT_S"
CHAT_WORKER_STARTUP_TIMEOUT_ENV = "AUTO_ONTOLOGY_CHAT_WORKER_STARTUP_TIMEOUT_S"
DEFAULT_MAX_CHAT_WORKERS = 8
DEFAULT_ACQUIRE_TIMEOUT_S = 0.0
DEFAULT_STARTUP_TIMEOUT_S = 120.0

_POOL_ID_COUNTER = itertools.count(1)


class WorkerPoolExhaustedError(RuntimeError):
    """Raised when ``WarmPool`` cannot admit another concurrent chat worker."""

    def __init__(
        self,
        message: str | None = None,
        *,
        max_workers: int | None = None,
    ) -> None:
        if message is None:
            if max_workers is not None:
                message = (
                    "Chat service is busy: all "
                    f"{max_workers} worker slots are in use. Please retry shortly."
                )
            else:
                message = "Chat service is busy. Please retry shortly."
        super().__init__(message)
        self.max_workers = max_workers


class WorkerStartupTimeoutError(RuntimeError):
    """Raised when a cold-starting worker fails to report READY before its deadline."""

    def __init__(
        self,
        message: str | None = None,
        *,
        startup_timeout: float | None = None,
    ) -> None:
        if message is None:
            if startup_timeout is not None:
                message = (
                    f"Chat worker failed to start: timed out after "
                    f"{startup_timeout:g}s waiting for readiness."
                )
            else:
                message = "Chat worker failed to start: readiness timed out."
        super().__init__(message)
        self.startup_timeout = startup_timeout


def _parse_max_workers(raw: str | None) -> int:
    """Parse ``AUTO_ONTOLOGY_MAX_CHAT_WORKERS``, falling back safely on bad values."""
    if raw is None or not raw.strip():
        return DEFAULT_MAX_CHAT_WORKERS
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid %s=%r; falling back to default %d",
            MAX_CHAT_WORKERS_ENV,
            raw,
            DEFAULT_MAX_CHAT_WORKERS,
        )
        return DEFAULT_MAX_CHAT_WORKERS
    if value < 1:
        logger.warning(
            "Non-positive %s=%r; falling back to default %d",
            MAX_CHAT_WORKERS_ENV,
            raw,
            DEFAULT_MAX_CHAT_WORKERS,
        )
        return DEFAULT_MAX_CHAT_WORKERS
    return value


def _parse_acquire_timeout(raw: str | None) -> float:
    """Parse ``AUTO_ONTOLOGY_CHAT_WORKER_ACQUIRE_TIMEOUT_S``, falling back safely."""
    if raw is None or not raw.strip():
        return DEFAULT_ACQUIRE_TIMEOUT_S
    try:
        value = float(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid %s=%r; falling back to default %.1fs",
            CHAT_WORKER_ACQUIRE_TIMEOUT_ENV,
            raw,
            DEFAULT_ACQUIRE_TIMEOUT_S,
        )
        return DEFAULT_ACQUIRE_TIMEOUT_S
    if not math.isfinite(value) or value < 0 or value > threading.TIMEOUT_MAX:
        logger.warning(
            "Invalid %s=%r (must be finite, >= 0, and <= %s); "
            "falling back to default %.1fs",
            CHAT_WORKER_ACQUIRE_TIMEOUT_ENV,
            raw,
            threading.TIMEOUT_MAX,
            DEFAULT_ACQUIRE_TIMEOUT_S,
        )
        return DEFAULT_ACQUIRE_TIMEOUT_S
    return value


def _parse_startup_timeout(raw: str | None) -> float:
    """Parse ``AUTO_ONTOLOGY_CHAT_WORKER_STARTUP_TIMEOUT_S``, falling back safely."""
    if raw is None or not raw.strip():
        return DEFAULT_STARTUP_TIMEOUT_S
    try:
        value = float(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid %s=%r; falling back to default %.1fs",
            CHAT_WORKER_STARTUP_TIMEOUT_ENV,
            raw,
            DEFAULT_STARTUP_TIMEOUT_S,
        )
        return DEFAULT_STARTUP_TIMEOUT_S
    if not math.isfinite(value) or value <= 0 or value > threading.TIMEOUT_MAX:
        logger.warning(
            "Invalid %s=%r (must be finite, > 0, and <= %s); "
            "falling back to default %.1fs",
            CHAT_WORKER_STARTUP_TIMEOUT_ENV,
            raw,
            threading.TIMEOUT_MAX,
            DEFAULT_STARTUP_TIMEOUT_S,
        )
        return DEFAULT_STARTUP_TIMEOUT_S
    return value


def _validate_max_workers(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("max_workers must be a positive integer")
    return value


def _validate_timeout(value: float, *, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or value > threading.TIMEOUT_MAX
    ):
        raise ValueError(
            f"{name} must be a finite non-negative number <= {threading.TIMEOUT_MAX}"
        )
    return float(value)


def _validate_positive_timeout(value: float, *, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        or value > threading.TIMEOUT_MAX
    ):
        raise ValueError(
            f"{name} must be a finite positive number <= {threading.TIMEOUT_MAX}"
        )
    return float(value)


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get(name)
    if param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _accepts_stop_event(fn: Any) -> bool:
    return _accepts_kwarg(fn, "stop_event")


def _kill_worker(worker: PrewarmedWorker, *, timeout: float | None = None) -> None:
    kill_fn = worker.kill
    if timeout is not None and _accepts_kwarg(kill_fn, "timeout"):
        kill_fn(timeout=timeout)
    else:
        kill_fn()


def _worker_loop(
    in_q: "mp.Queue[tuple[str, Any]]",
    out_q: "mp.Queue[tuple[str, Any]]",
) -> None:
    """Subprocess entry: import once, then process ``ask`` messages forever."""

    # `multiprocessing` with the `spawn` start method does NOT inherit the
    # parent's logging configuration — the child runs straight into this
    # function, never executing the parent's `logging.basicConfig` call in
    # `auto_ontology.server.__main__`. Without re-applying it here, INFO-level logs
    # from the agent ("Final answer (Xs):", per-step traces, etc.) are
    # silently dropped because Python's default root level is WARNING.
    # Subprocess stdout/stderr are inherited from the parent, so once
    # configured, log lines flow into the same terminal as everything else.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        from auto_ontology.retrieval.text_to_sql.main import (
            stream_agent_response,
        )
        from auto_ontology.retrieval.text_to_sql.follow_up import resolve_follow_up

        from auto_ontology.connectors import get_connectors
        from auto_ontology.infra import feature_flags
        from auto_ontology.utils.llm_invoke import (
            get_llm_client,
            get_non_reasoning_llm_client,
        )
        from auto_ontology.utils import (
            get_data_objects_retriever,
            get_semantic_objects_retriever,
        )
        from auto_ontology.server.chat.settings_dal import (
            fetch_acronyms,
            fetch_custom_prompts,
        )

        # Eagerly build the heavyweights so they're hot before the first ask.
        data_retriever = get_data_objects_retriever()
        semantic_retriever = get_semantic_objects_retriever()
        connectors = get_connectors()
        try:
            follow_up_llm = get_non_reasoning_llm_client(max_tokens=4096)
        except Exception:
            try:
                follow_up_llm = get_llm_client(max_tokens=4096)
            except Exception:
                logger.exception(
                    "No LLM available for follow-up resolution; using raw questions"
                )
                follow_up_llm = None
    except BaseException as exc:  # noqa: BLE001 — surface init failure to parent
        logger.exception("Worker init failed")
        try:
            out_q.put((_TAG_ERROR, f"Worker init failed: {exc}"))
            out_q.put((_TAG_DONE, None))
        except Exception:  # noqa: BLE001
            pass
        return

    try:
        out_q.put((_TAG_READY, None))
    except Exception:  # noqa: BLE001
        return

    while True:
        try:
            message = in_q.get()
        except (EOFError, OSError):
            return
        if not isinstance(message, tuple) or len(message) != 2:
            continue
        tag, payload = message
        if tag != _MSG_ASK:
            continue

        (
            question,
            prediction,
            target_db,
            subject_token,
            conversation_history,
            evidence,
            user_id,
        ) = payload
        try:
            # Connections are resolved once at worker init. If that
            # lookup came back empty — the store not yet reachable when this
            # subprocess booted, or the first connection created afterwards —
            # the snapshot would stay empty for the life of the process and
            # every question would fail with "missing required 'connectors'"
            # until the pod restarted. Re-resolve lazily so the worker heals
            # itself; get_connectors() caches a non-empty result and only
            # retries while there is nothing to cache, so this costs nothing
            # on the normal path.
            #
            # This has to run BEFORE ``ask_connectors`` is bound: binding first
            # would capture the stale empty list, and rebinding ``connectors``
            # here would not update it, leaving the healing ineffective.
            if not connectors:
                connectors = get_connectors()

            # Per-user Databricks auth trades the prewarmed connectors for ones
            # bound to the caller's exchanged token. Databricks connectors open
            # connections per operation, so rebuilding them here is cheap.
            if subject_token is not None:
                from auto_ontology.connectors.registry import (
                    get_connectors_for_subject_token,
                )

                ask_connectors = get_connectors_for_subject_token(subject_token)
            else:
                ask_connectors = connectors

            is_follow_up, processing_question = resolve_follow_up(
                question=question,
                history=conversation_history,
                llm=follow_up_llm,
            )
            logger.info(
                "Conversation context resolution: follow_up=%s processing_question=%s",
                is_follow_up,
                processing_question,
            )
            custom_prompts = fetch_custom_prompts()

            agent_payload = {
                "question": question,
                "evidence": evidence or "",
                "processing_question": processing_question,
                "prediction": prediction,
                "data_retriever": data_retriever,
                "semantic_retriever": semantic_retriever,
                "connectors": ask_connectors,
                "acronyms": fetch_acronyms(),
                "custom_prompts": custom_prompts,
            }
            if target_db:
                agent_payload["target_db"] = target_db
            # Scoped to target_db when the agent starts with one, across every
            # memory when it does not, and to the asking user's transcripts
            # either way: a question with no user is answered without memory.
            try:
                conversation = user_id is not None and feature_flags.is_flag_enabled(
                    feature_flags.CONVERSATION_ENABLED_KEY
                )
            except Exception:  # noqa: BLE001 — answer without memory instead
                logger.warning(
                    "Could not read the conversation flag; answering without "
                    "conversation memory",
                    exc_info=True,
                )
                conversation = False
            if conversation:
                agent_payload["conversation"] = True
                agent_payload["user_id"] = user_id
            for event in stream_agent_response(agent_payload):
                out_q.put((_TAG_EVENT, event))
        except BaseException as exc:  # noqa: BLE001 — surface to parent
            logger.exception("Agent run failed")
            try:
                out_q.put((_TAG_ERROR, str(exc)))
            except Exception:  # noqa: BLE001
                pass
        finally:
            try:
                out_q.put((_TAG_DONE, None))
            except Exception:  # noqa: BLE001
                pass


class PrewarmedWorker:
    """A subprocess running ``_worker_loop`` — imports done, ready to ask.

    Lifecycle:

        worker = PrewarmedWorker()  # spawns subprocess; returns immediately
        worker.submit(question)     # enqueue question
        for event in worker.events():  # iterate until DONE / proc death
            ...
        # Optionally reuse: worker is now idle, can take another submit().
        worker.kill()               # SIGTERM → SIGKILL; idempotent
    """

    def __init__(self) -> None:
        self._ctx = mp.get_context("spawn")
        self._in_q: "mp.Queue[tuple[str, Any]]" = self._ctx.Queue()
        self._out_q: "mp.Queue[tuple[str, Any]]" = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_worker_loop,
            args=(self._in_q, self._out_q),
            daemon=True,
        )
        # Set by ``drain_until_ready`` when the subprocess reports an init
        # error or exits before sending READY; ``events()`` raises it.
        self._startup_error: str | None = None
        self._proc.start()

    def is_alive(self) -> bool:
        return self._proc.is_alive()

    @property
    def startup_error(self) -> str | None:
        """Why the subprocess failed to start, or None if it hasn't failed."""
        return self._startup_error

    def submit(
        self,
        question: str,
        prediction: bool | None = None,
        target_db: str | None = None,
        subject_token: str | None = None,
        conversation_history: list[dict[str, str | None]] | None = None,
        evidence: str | None = None,
        user_id: str | None = None,
    ) -> None:
        """Ask *question*, optionally forcing the prediction/SQL branch.

        *prediction* mirrors the API parameter: True or False skips the
        classification step, None classifies as usual.
        *target_db* scopes the run to one connected database when set.
        *subject_token* is the caller's SSO JWT. When present the worker builds
        per-user connectors for this question instead of using the prewarmed
        ones, so SQL executes under that user's own Databricks grants.
        *evidence* is optional authoritative evidence kept separate from
        the question.
        *user_id* is who is asking: conversation memory is read from their
        transcripts alone, and not at all without one.

        A worker whose startup failed has no child reading the input pipe, so
        nothing is queued. ``events()`` then reports the startup error.
        """
        if self._startup_error is not None:
            return
        self._in_q.put(
            (
                _MSG_ASK,
                (
                    question,
                    prediction,
                    target_db,
                    subject_token,
                    conversation_history or [],
                    evidence,
                    user_id,
                ),
            )
        )

    def events(self) -> Generator[dict[str, Any] | None, None, None]:
        """Yield agent events for the current question.

        ``None`` is yielded when the queue is empty so the router can write
        an SSE heartbeat comment to keep proxies/load balancers happy.
        Returns when the worker emits ``done`` or the subprocess dies.
        Raises ``RuntimeError`` on a worker-reported error once the worker has
        finished the question, and right away if the worker failed to start.
        """

        if self._startup_error is not None:
            raise RuntimeError(f"chat worker failed to start: {self._startup_error}")
        error: str | None = None
        while True:
            try:
                tag, value = self._out_q.get(timeout=_QUEUE_POLL_S)
            except Empty:
                if not self._proc.is_alive():
                    break
                yield None
                continue
            if tag == _TAG_DONE:
                break
            if tag == _TAG_ERROR:
                # The child sends ``done`` after every error. Raising before
                # reading it leaves it queued on a worker that goes back to the
                # pool, and the next question asked of that worker reads it as
                # its own end -- then receives the answer to that question in
                # place of the following one, whoever asks it.
                error = str(value)
                continue
            if tag == _TAG_READY:
                # Drained from a previous-readiness or warm-replay; ignore.
                continue
            yield value  # _TAG_EVENT
        if error is not None:
            raise RuntimeError(error)

    def drain_until_ready(
        self,
        timeout: float | None = None,
        *,
        stop_event: threading.Event | None = None,
    ) -> bool:
        """Block until the subprocess has finished its imports.

        Returns True once the worker reports READY. Returns False when the
        worker reports an init error or exits before READY — both record
        ``startup_error`` — or when *timeout* elapses or *stop_event* is set
        while it is still warming. The queue is polled so a child that dies
        during startup (import error, bad environment, OOM) or a pool shutdown
        ends the wait instead of blocking it forever.
        """

        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if stop_event is not None and stop_event.is_set():
                return False
            wait = _QUEUE_POLL_S
            if deadline is not None:
                wait = min(wait, max(deadline - time.monotonic(), 0.0))
            try:
                tag, value = self._out_q.get(timeout=wait)
            except Empty:
                if stop_event is not None and stop_event.is_set():
                    return False
                if not self._proc.is_alive():
                    # The child may have queued its error just before exiting.
                    try:
                        tag, value = self._out_q.get_nowait()
                    except Empty:
                        self._startup_error = (
                            "worker exited during startup "
                            f"(exit code {self._proc.exitcode})"
                        )
                        return False
                elif deadline is not None and time.monotonic() >= deadline:
                    return False
                else:
                    continue
            if tag == _TAG_READY:
                return True
            if tag == _TAG_ERROR:
                self._startup_error = str(value)
                return False
            # Nothing else is sent before READY; ignore anything stray.

    def kill(self, *, timeout: float | None = None) -> None:
        budget = None if timeout is None else _validate_timeout(timeout, name="timeout")
        proc = self._proc
        if not proc.is_alive():
            return
        if budget is None:
            proc.terminate()
            proc.join(timeout=_TERMINATE_GRACE_S)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=_TERMINATE_GRACE_S)
            return

        deadline = time.monotonic() + budget
        proc.terminate()
        term_wait = min(
            _TERMINATE_GRACE_S,
            max(0.0, (deadline - time.monotonic()) / 2.0),
        )
        proc.join(timeout=term_wait)
        if proc.is_alive():
            proc.kill()
            kill_wait = min(
                _TERMINATE_GRACE_S,
                max(0.0, deadline - time.monotonic()),
            )
            proc.join(timeout=kill_wait)


@dataclass(frozen=True)
class WorkerLease:
    """Distinct lease token representing a single checkout from ``WarmPool``.

    Matching ``return_alive()`` and ``replace()`` against a per-checkout lease
    bound to the issuing pool instance keeps releases idempotent across worker
    reuse and across pool recreation: if checkout A returns a worker and
    checkout B reuses it — or a recreated pool issues the same numeric
    ``lease_id`` — a stale release from A is ignored instead of disturbing B's
    live worker.
    """

    worker: PrewarmedWorker
    lease_id: int
    pool_id: int = 0


def _is_worker_exited(worker: PrewarmedWorker) -> bool:
    """Return True only when *worker* is confirmed no longer alive."""
    try:
        return not worker.is_alive()
    except Exception:  # noqa: BLE001 — uncertain liveness must not free capacity
        logger.exception("Failed to check chat worker liveness")
        return False


class WarmPool:
    """Bounded pool of chat workers with one prewarmed standby spare.

    * ``acquire(timeout=...)`` / ``acquire_lease(timeout=...)`` — reserve one
      of ``max_workers`` concurrent slots, then take the warm standby (or
      cold-start synchronously if none is ready). Raises
      ``WorkerPoolExhaustedError`` when all slots remain occupied past
      *timeout* without spawning another subprocess.
    * ``return_alive(w)`` — request finished naturally; release the checkout's
      slot and, if ``w`` is still healthy, seat it as the standby (waking any
      waiting caller so it reuses ``w`` warm). Otherwise retire ``w`` or spawn
      a replacement standby in the background. Idempotent per checkout lease.
    * ``replace(w)`` — request was cancelled or failed; kill ``w``, release
      its slot only once exit is confirmed, and ensure a standby replacement is
      warming. Idempotent per checkout lease.
    * ``replace_and_acquire_lease(w)`` — atomically retire ``w`` and retain
      its capacity slot for the caller's replacement worker so competing
      requests cannot steal the slot in between.

    Standby prewarming is tracked separately from active request slots so up
    to ``max_workers`` requests may execute concurrently while keeping at most
    one warm spare ready.
    """

    def __init__(
        self,
        max_workers: int | None = None,
        acquire_timeout: float | None = None,
        startup_timeout: float | None = None,
    ) -> None:
        self._pool_id = next(_POOL_ID_COUNTER)
        self._max_workers = (
            _parse_max_workers(os.environ.get(MAX_CHAT_WORKERS_ENV))
            if max_workers is None
            else _validate_max_workers(max_workers)
        )
        self._acquire_timeout = (
            _parse_acquire_timeout(os.environ.get(CHAT_WORKER_ACQUIRE_TIMEOUT_ENV))
            if acquire_timeout is None
            else _validate_timeout(acquire_timeout, name="acquire_timeout")
        )
        self._startup_timeout = (
            _parse_startup_timeout(os.environ.get(CHAT_WORKER_STARTUP_TIMEOUT_ENV))
            if startup_timeout is None
            else _validate_positive_timeout(startup_timeout, name="startup_timeout")
        )
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._standby: PrewarmedWorker | None = None
        # Checked-out workers keyed by unique per-checkout lease ID so
        # release/replace is strictly idempotent per checkout even when a
        # worker is returned and reused by another caller.
        self._next_lease_id = 0
        self._active_leases: dict[int, PrewarmedWorker] = {}
        # Reverse index for legacy callers releasing by bare PrewarmedWorker.
        self._worker_lease_ids: dict[int, int] = {}
        # Reserved slots currently cold-starting outside the lock, counted
        # alongside ``_active_leases`` so live worker processes never exceed
        # ``max_workers``.
        self._starting = 0
        # Pre-registration cold-start and standby-spawn counters: track
        # reserved startups whose child subprocess has not yet been registered
        # in ``_starting_*_workers`` or ``_*_retiring`` so ``shutdown()`` never
        # drops a pool while an unregistered child is still starting.
        self._unregistered_starts = 0
        self._unregistered_standby_spawns = 0
        # Subprocesses currently waiting on readiness, tracked immediately on
        # construction so ``shutdown()`` and ``refresh()`` can terminate them.
        self._starting_acquire_workers: dict[int, PrewarmedWorker] = {}
        self._starting_standby_workers: dict[int, PrewarmedWorker] = {}
        # Retiring request workers retained until ``is_alive()`` is False so
        # capacity is never released while the child still holds resources.
        self._retiring_workers: dict[int, PrewarmedWorker] = {}
        # Slots held exclusively by in-progress ``replace_and_acquire_lease()``
        # handoffs. Kept separate from ``_retiring_workers`` so competing
        # acquisitions cannot reap an exited orphan and steal or double-claim
        # its slot before replacement takes ownership.
        self._next_transfer_id = 0
        self._transferring_workers: dict[int, PrewarmedWorker] = {}
        # Retiring standby workers retained until exit so refresh generations
        # preserve the single-standby budget.
        self._standby_retiring: dict[int, PrewarmedWorker] = {}
        # Coalesce concurrent standby spawns and refreshes across generations.
        self._standby_generation = 0
        self._standby_spawning = False
        self._standby_pending = False
        # Single background reaper for retiring children that outlive kill().
        self._reaper_running = False
        self._reaper_needed = False
        self._reaper_stop = threading.Event()
        self._closed = False
        self._closed_event = threading.Event()
        self._spawn_async()

    @property
    def max_workers(self) -> int:
        """Maximum number of concurrently checked-out workers."""
        return self._max_workers

    @property
    def acquire_timeout(self) -> float:
        """Default seconds ``acquire()`` waits when all worker slots are busy."""
        return self._acquire_timeout

    @property
    def startup_timeout(self) -> float:
        """Maximum seconds a cold-starting worker may take to report READY."""
        return self._startup_timeout

    @property
    def active_count(self) -> int:
        """Number of worker capacity slots currently occupied."""
        with self._cond:
            self._reap_exited_retiring_locked()
            return self._occupied_locked()

    def _occupied_locked(self) -> int:
        return (
            len(self._active_leases)
            + self._starting
            + len(self._retiring_workers)
            + len(self._transferring_workers)
        )

    def _pop_active_locked(
        self, target: PrewarmedWorker | WorkerLease
    ) -> PrewarmedWorker | None:
        if isinstance(target, WorkerLease):
            if target.pool_id != self._pool_id:
                return None
            worker = self._active_leases.get(target.lease_id)
            if worker is None or worker is not target.worker:
                return None
            del self._active_leases[target.lease_id]
            if self._worker_lease_ids.get(id(worker)) == target.lease_id:
                del self._worker_lease_ids[id(worker)]
            return worker
        lease_id = self._worker_lease_ids.get(id(target))
        if lease_id is None:
            return None
        worker = self._active_leases.get(lease_id)
        if worker is not target:
            return None
        del self._worker_lease_ids[id(target)]
        return self._active_leases.pop(lease_id, None)

    def _register_lease_locked(self, worker: PrewarmedWorker) -> WorkerLease:
        self._next_lease_id += 1
        lease_id = self._next_lease_id
        self._active_leases[lease_id] = worker
        self._worker_lease_ids[id(worker)] = lease_id
        return WorkerLease(worker=worker, lease_id=lease_id, pool_id=self._pool_id)

    def _wait_until_ready(self, worker: PrewarmedWorker) -> bool:
        if self._closed_event.is_set():
            return False
        drain = worker.drain_until_ready
        if _accepts_stop_event(drain):
            return drain(
                timeout=self._startup_timeout,
                stop_event=self._closed_event,
            )
        return drain(timeout=self._startup_timeout)

    def _reap_exited_retiring_locked(self) -> bool:
        exited_ids = [
            wid
            for wid, worker in self._retiring_workers.items()
            if _is_worker_exited(worker)
        ]
        if not exited_ids:
            return False
        for wid in exited_ids:
            self._retiring_workers.pop(wid, None)
        self._cond.notify_all()
        return True

    def _reap_exited_standby_retiring_locked(self) -> bool:
        exited_ids = [
            wid
            for wid, worker in self._standby_retiring.items()
            if _is_worker_exited(worker)
        ]
        if not exited_ids:
            return False
        for wid in exited_ids:
            self._standby_retiring.pop(wid, None)
        self._cond.notify_all()
        return True

    def _standby_slot_occupied_locked(self) -> bool:
        """Return True when the single standby budget is held (ready, warming, or retiring)."""
        self._reap_exited_standby_retiring_locked()
        if self._standby is not None:
            if _is_worker_exited(self._standby):
                self._standby = None
            else:
                return True
        return (
            self._standby_spawning
            or bool(self._starting_standby_workers)
            or bool(self._standby_retiring)
        )

    def _collect_live_retiring_locked(self) -> list[PrewarmedWorker]:
        workers: dict[int, PrewarmedWorker] = {}
        workers.update(self._retiring_workers)
        workers.update(self._standby_retiring)
        return list(workers.values())

    def _should_spawn_standby_locked(
        self, *, reaped_active: bool, reaped_standby: bool
    ) -> bool:
        if self._closed:
            return False
        if self._standby is not None and not _is_worker_exited(self._standby):
            return False
        if self._standby is not None:
            self._standby = None
        if self._standby_spawning or self._standby_retiring:
            if reaped_active:
                self._standby_pending = True
            return False
        if reaped_active or (reaped_standby and self._standby_pending):
            self._standby_pending = False
            return True
        return False

    def _ensure_reaper(self) -> None:
        spawn_needed = False
        start_thread = False
        with self._cond:
            reaped_active = self._reap_exited_retiring_locked()
            reaped_standby = self._reap_exited_standby_retiring_locked()
            spawn_needed = self._should_spawn_standby_locked(
                reaped_active=reaped_active,
                reaped_standby=reaped_standby,
            )
            if self._closed or (
                not self._retiring_workers and not self._standby_retiring
            ):
                self._reaper_needed = False
            elif not self._reaper_running:
                self._reaper_running = True
                self._reaper_needed = False
                start_thread = True
        if start_thread:
            try:
                threading.Thread(target=self._reap_loop, daemon=True).start()
            except BaseException:
                with self._cond:
                    self._reaper_running = False
                    if not self._closed and (
                        self._retiring_workers or self._standby_retiring
                    ):
                        self._reaper_needed = True
                raise
        if spawn_needed:
            try:
                self._spawn_async()
            except Exception:  # noqa: BLE001 — reaper is already running for remaining children
                logger.exception(
                    "Failed to spawn standby chat worker after reaping exited children"
                )

    def _try_ensure_reaper(self, *, context: str) -> bool:
        """Best-effort restart of the background reaper for stranded retiring workers."""
        with self._cond:
            if self._closed or self._reaper_running:
                return True
            if not self._retiring_workers and not self._standby_retiring:
                self._reaper_needed = False
                return True
            if not self._reaper_needed:
                return True
        try:
            self._ensure_reaper()
        except Exception:  # noqa: BLE001 — preserve caller flow; may retry inline
            logger.exception("Failed to start reaper %s", context)
            return False
        with self._cond:
            return self._reaper_running or (
                not self._retiring_workers and not self._standby_retiring
            )

    def _reap_loop(self) -> None:
        delay = _REAP_POLL_INITIAL_S
        cleared_running = False
        try:
            while True:
                self._reaper_stop.wait(timeout=delay)
                with self._cond:
                    reaped_active = self._reap_exited_retiring_locked()
                    reaped_standby = self._reap_exited_standby_retiring_locked()
                    spawn_needed = self._should_spawn_standby_locked(
                        reaped_active=reaped_active,
                        reaped_standby=reaped_standby,
                    )
                    pending = list(self._retiring_workers.values()) + list(
                        self._standby_retiring.values()
                    )
                    if not pending or self._closed:
                        self._reaper_running = False
                        self._reaper_needed = False
                        cleared_running = True
                        should_exit = True
                    else:
                        should_exit = False
                if spawn_needed:
                    try:
                        self._spawn_async()
                    except Exception:  # noqa: BLE001 — keep reaper alive for retiring children
                        logger.exception(
                            "Failed to spawn standby chat worker from reaper"
                        )
                if should_exit:
                    return

                any_progress = False
                for worker in pending:
                    if _is_worker_exited(worker):
                        any_progress = True
                        continue
                    try:
                        worker.kill()
                    except Exception as exc:  # noqa: BLE001 — keep retrying until exit
                        logger.warning(
                            "Retry kill failed for retiring chat worker: %s", exc
                        )
                    if _is_worker_exited(worker):
                        any_progress = True

                with self._cond:
                    reaped_active = self._reap_exited_retiring_locked()
                    reaped_standby = self._reap_exited_standby_retiring_locked()
                    spawn_needed = self._should_spawn_standby_locked(
                        reaped_active=reaped_active,
                        reaped_standby=reaped_standby,
                    )
                    has_more = bool(self._retiring_workers or self._standby_retiring)
                    if not has_more or self._closed:
                        self._reaper_running = False
                        self._reaper_needed = False
                        cleared_running = True
                        should_exit = True
                    else:
                        should_exit = False
                if spawn_needed:
                    try:
                        self._spawn_async()
                    except Exception:  # noqa: BLE001 — keep reaper alive for retiring children
                        logger.exception(
                            "Failed to spawn standby chat worker from reaper"
                        )
                if should_exit:
                    return

                delay = (
                    _REAP_POLL_INITIAL_S
                    if any_progress
                    else min(delay * 2, _REAP_POLL_MAX_S)
                )
        finally:
            if not cleared_running:
                with self._cond:
                    self._reaper_running = False
                    if not self._closed and (
                        self._retiring_workers or self._standby_retiring
                    ):
                        self._reaper_needed = True

    def _finish_retirement(
        self, worker: PrewarmedWorker, *, spawn_standby: bool
    ) -> bool:
        """Release *worker*'s retiring slot only once exit is confirmed."""
        exited = _is_worker_exited(worker)
        should_spawn = False
        need_reaper = False
        with self._cond:
            if exited:
                self._retiring_workers.pop(id(worker), None)
                self._cond.notify_all()
                if (
                    spawn_standby
                    and not self._closed
                    and (self._standby is None or _is_worker_exited(self._standby))
                ):
                    self._standby = None
                    should_spawn = True
            else:
                logger.warning(
                    "Retiring chat worker still alive after kill(); "
                    "keeping capacity slot reserved until exit"
                )
                need_reaper = not self._closed
                if need_reaper:
                    self._reaper_needed = True
        if need_reaper:
            self._ensure_reaper()
        if should_spawn:
            self._spawn_async()
        return exited

    def _retire_worker(
        self, worker: PrewarmedWorker, *, spawn_standby: bool = True
    ) -> None:
        try:
            worker.kill()
        finally:
            self._finish_retirement(worker, spawn_standby=spawn_standby)

    def _finish_standby_retirement(
        self, worker: PrewarmedWorker, *, trigger_spawn: bool
    ) -> bool:
        exited = _is_worker_exited(worker)
        should_spawn = False
        need_reaper = False
        with self._cond:
            if exited:
                self._standby_retiring.pop(id(worker), None)
                self._cond.notify_all()
                if trigger_spawn:
                    should_spawn = self._should_spawn_standby_locked(
                        reaped_active=False,
                        reaped_standby=True,
                    )
            else:
                logger.warning(
                    "Retiring standby chat worker still alive after kill(); "
                    "deferring replacement until exit"
                )
                need_reaper = not self._closed
                if need_reaper:
                    self._reaper_needed = True
        if need_reaper:
            self._ensure_reaper()
        if should_spawn:
            self._spawn_async()
        return exited

    def _retire_standby_worker(
        self, worker: PrewarmedWorker, *, trigger_spawn: bool = True
    ) -> None:
        try:
            worker.kill()
        finally:
            self._finish_standby_retirement(worker, trigger_spawn=trigger_spawn)

    def _spawn_async(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._reap_exited_standby_retiring_locked()
            if self._standby is not None and not _is_worker_exited(self._standby):
                self._standby_pending = False
                return
            if self._standby_spawning or self._standby_retiring:
                # A prior standby is still loading or exiting; coalesce into a
                # single spawn of the newest generation once it exits.
                self._standby_pending = True
                return
            generation = self._standby_generation
            self._standby_spawning = True
            self._unregistered_standby_spawns += 1
            self._standby_pending = False

        try:
            threading.Thread(
                target=self._run_standby_spawn,
                args=(generation,),
                daemon=True,
            ).start()
        except BaseException:
            with self._cond:
                self._standby_spawning = False
                self._unregistered_standby_spawns -= 1
                self._cond.notify_all()
            raise

    def _run_standby_spawn(self, generation: int) -> None:
        try:
            self._spawn_sync(generation, _reserved_unregistered=True)
        finally:
            respawn = False
            with self._cond:
                self._standby_spawning = False
                self._reap_exited_standby_retiring_locked()
                if (
                    not self._closed
                    and self._standby_pending
                    and not self._standby_retiring
                    and (self._standby is None or _is_worker_exited(self._standby))
                ):
                    self._standby = None
                    self._standby_pending = False
                    respawn = True
                self._cond.notify_all()
            if respawn:
                self._spawn_async()

    def _spawn_sync(
        self,
        generation: int | None = None,
        *,
        _reserved_unregistered: bool = False,
    ) -> None:
        reserved = _reserved_unregistered
        try:
            with self._cond:
                if self._closed:
                    return
                if generation is None:
                    generation = self._standby_generation
                if generation != self._standby_generation:
                    return
                if not reserved:
                    self._unregistered_standby_spawns += 1
                    reserved = True

            worker = PrewarmedWorker()
            with self._cond:
                if reserved:
                    self._unregistered_standby_spawns -= 1
                    reserved = False
                if self._closed or generation != self._standby_generation:
                    self._standby_retiring[id(worker)] = worker
                    obsolete = True
                else:
                    self._starting_standby_workers[id(worker)] = worker
                    obsolete = False
                self._cond.notify_all()
        finally:
            if reserved:
                with self._cond:
                    self._unregistered_standby_spawns -= 1
                    self._cond.notify_all()

        if obsolete:
            try:
                self._retire_standby_worker(worker, trigger_spawn=False)
            except Exception:  # noqa: BLE001
                logger.exception("Failed to kill obsolete standby chat worker")
            return

        try:
            # Block here (off the request path) until imports complete, bounded
            # by ``startup_timeout`` and pool closure so a stalled child cannot
            # block standby tracking or shutdown indefinitely.
            ready = self._wait_until_ready(worker)
        except BaseException:
            claimed = False
            with self._cond:
                if self._starting_standby_workers.pop(id(worker), None) is not None:
                    self._standby_retiring[id(worker)] = worker
                    claimed = True
            if claimed:
                try:
                    self._retire_standby_worker(worker, trigger_spawn=False)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "Failed to retire standby chat worker after startup error"
                    )
            raise

        if not ready:
            claimed = False
            with self._cond:
                if self._starting_standby_workers.pop(id(worker), None) is not None:
                    self._standby_retiring[id(worker)] = worker
                    claimed = True
            if claimed:
                # Don't keep a worker that failed to start as the standby;
                # ``acquire()`` cold-starts one and reports the failure.
                logger.error(
                    "Standby chat worker failed to start: %s", worker.startup_error
                )
                try:
                    self._retire_standby_worker(worker, trigger_spawn=False)
                except Exception:  # noqa: BLE001
                    logger.exception("Failed to kill failed standby chat worker")
            return

        retire = False
        with self._cond:
            claimed = self._starting_standby_workers.pop(id(worker), None) is not None
            if not claimed:
                # Ownership was already transferred to refresh() or shutdown().
                return
            self._reap_exited_standby_retiring_locked()
            if (
                not self._closed
                and generation == self._standby_generation
                and not self._standby_retiring
                and (self._standby is None or _is_worker_exited(self._standby))
            ):
                self._standby = worker
                return
            # A concurrent return_alive filled the slot first, refresh() moved
            # on, or shutdown() closed the pool — drop the spare.
            self._standby_retiring[id(worker)] = worker
            retire = True

        if retire:
            try:
                self._retire_standby_worker(worker, trigger_spawn=False)
            except Exception:  # noqa: BLE001
                logger.exception("Failed to kill surplus standby chat worker")

    def _finish_acquire_from_reserved_slot(
        self, standby: PrewarmedWorker | None
    ) -> WorkerLease:
        """Complete an acquire that already incremented ``_starting`` and ``_unregistered_starts``."""
        unregistered = True
        try:
            if standby is not None and not _is_worker_exited(standby):
                with self._cond:
                    self._starting -= 1
                    self._unregistered_starts -= 1
                    unregistered = False
                    if self._closed:
                        self._retiring_workers[id(standby)] = standby
                        self._cond.notify_all()
                        closed_during_start = True
                    else:
                        lease = self._register_lease_locked(standby)
                        self._cond.notify_all()
                        closed_during_start = False
                if closed_during_start:
                    try:
                        self._retire_worker(standby, spawn_standby=False)
                    except Exception:  # noqa: BLE001
                        logger.exception("Failed to kill standby worker after shutdown")
                    raise WorkerPoolExhaustedError("Chat worker pool is shut down")
                return lease

            if standby is not None:
                try:
                    standby.kill()
                except Exception:  # noqa: BLE001
                    logger.warning("Failed to clean up dead standby chat worker")

            worker = PrewarmedWorker()
            with self._cond:
                self._unregistered_starts -= 1
                unregistered = False
                if self._closed:
                    self._starting -= 1
                    self._retiring_workers[id(worker)] = worker
                    self._cond.notify_all()
                    closed_before_ready = True
                else:
                    self._starting_acquire_workers[id(worker)] = worker
                    self._cond.notify_all()
                    closed_before_ready = False
        except BaseException:
            if unregistered:
                with self._cond:
                    self._starting -= 1
                    self._unregistered_starts -= 1
                    self._cond.notify_all()
            raise

        if closed_before_ready:
            try:
                self._retire_worker(worker, spawn_standby=False)
            except Exception:  # noqa: BLE001
                logger.exception("Failed to kill cold-start worker after shutdown")
            raise WorkerPoolExhaustedError("Chat worker pool is shut down")

        try:
            ready = self._wait_until_ready(worker)
        except BaseException:
            claimed = False
            with self._cond:
                self._starting -= 1
                if self._starting_acquire_workers.pop(id(worker), None) is not None:
                    self._retiring_workers[id(worker)] = worker
                    claimed = True
                self._cond.notify_all()
            if claimed:
                try:
                    self._retire_worker(worker, spawn_standby=False)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "Failed to retire chat worker after readiness error"
                    )
            raise

        if not ready:
            with self._cond:
                if self._closed:
                    claimed = (
                        self._starting_acquire_workers.pop(id(worker), None) is not None
                    )
                    self._starting -= 1
                    if claimed:
                        self._retiring_workers[id(worker)] = worker
                    self._cond.notify_all()
                    closed_during_start = True
                    startup_timed_out = False
                elif worker.startup_error is None:
                    claimed = (
                        self._starting_acquire_workers.pop(id(worker), None) is not None
                    )
                    self._starting -= 1
                    if claimed:
                        self._retiring_workers[id(worker)] = worker
                    self._cond.notify_all()
                    closed_during_start = False
                    startup_timed_out = True
                else:
                    claimed = id(worker) in self._starting_acquire_workers
                    closed_during_start = False
                    startup_timed_out = False

            if closed_during_start:
                if claimed:
                    try:
                        self._retire_worker(worker, spawn_standby=False)
                    except Exception:  # noqa: BLE001
                        logger.exception("Failed to kill worker after pool shutdown")
                raise WorkerPoolExhaustedError("Chat worker pool is shut down")

            if startup_timed_out:
                logger.error(
                    "Chat worker startup timed out after %.1fs; retiring stalled child",
                    self._startup_timeout,
                )
                if claimed:
                    try:
                        self._retire_worker(worker, spawn_standby=True)
                    except Exception:  # noqa: BLE001 — slot stays reserved until exit
                        logger.exception(
                            "Failed to retire timed-out chat worker during startup"
                        )
                raise WorkerStartupTimeoutError(startup_timeout=self._startup_timeout)

            # Hand the failed worker back anyway: its ``events()`` raises the
            # startup error, which the router streams as an error event, and
            # releasing it frees the slot and spawns a replacement standby.
            logger.error("Chat worker failed to start: %s", worker.startup_error)
            if claimed:
                try:
                    worker.kill()
                except BaseException:
                    with self._cond:
                        still_claimed = (
                            self._starting_acquire_workers.pop(id(worker), None)
                            is not None
                        )
                        self._starting -= 1
                        if still_claimed:
                            self._retiring_workers[id(worker)] = worker
                        self._cond.notify_all()
                    if still_claimed:
                        self._finish_retirement(worker, spawn_standby=False)
                    raise

            with self._cond:
                still_claimed = (
                    self._starting_acquire_workers.pop(id(worker), None) is not None
                )
                self._starting -= 1
                if self._closed:
                    if still_claimed and not _is_worker_exited(worker):
                        self._retiring_workers[id(worker)] = worker
                        need_retire = True
                    else:
                        need_retire = False
                    self._cond.notify_all()
                    closed_after_kill = True
                else:
                    lease = self._register_lease_locked(worker)
                    closed_after_kill = False
                    need_retire = False
            if closed_after_kill:
                if need_retire:
                    try:
                        self._retire_worker(worker, spawn_standby=False)
                    except Exception:  # noqa: BLE001
                        logger.exception("Failed to kill failed worker after shutdown")
                raise WorkerPoolExhaustedError("Chat worker pool is shut down")
            return lease

        with self._cond:
            claimed = self._starting_acquire_workers.pop(id(worker), None) is not None
            self._starting -= 1
            if self._closed:
                if claimed:
                    self._retiring_workers[id(worker)] = worker
                self._cond.notify_all()
                closed_during_start = True
            else:
                lease = self._register_lease_locked(worker)
                closed_during_start = False

        if closed_during_start:
            if claimed:
                try:
                    self._retire_worker(worker, spawn_standby=False)
                except Exception:  # noqa: BLE001
                    logger.exception("Failed to kill worker after pool shutdown")
            raise WorkerPoolExhaustedError("Chat worker pool is shut down")

        return lease

    def acquire_lease(self, timeout: float | None = None) -> WorkerLease:
        """Reserve a capacity slot and return a distinct per-checkout lease."""
        wait_timeout = (
            self._acquire_timeout
            if timeout is None
            else _validate_timeout(timeout, name="timeout")
        )
        deadline = None if wait_timeout == 0 else time.monotonic() + wait_timeout
        standby: PrewarmedWorker | None = None
        reap_delay = _REAP_POLL_INITIAL_S
        kick_reaper_after_reserve = False

        while True:
            inline_reap: list[PrewarmedWorker] | None = None
            need_reaper_restart = False
            exhausted = False
            with self._cond:
                while not self._closed:
                    self._reap_exited_retiring_locked()
                    if deadline is not None and time.monotonic() >= deadline:
                        need_reaper_restart = (
                            self._reaper_needed and not self._reaper_running
                        )
                        exhausted = True
                        break
                    if self._occupied_locked() < self._max_workers:
                        break
                    if deadline is None:
                        need_reaper_restart = (
                            self._reaper_needed and not self._reaper_running
                        )
                        exhausted = True
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        need_reaper_restart = (
                            self._reaper_needed and not self._reaper_running
                        )
                        exhausted = True
                        break
                    if (
                        self._reaper_needed
                        and self._retiring_workers
                        and not self._reaper_running
                    ):
                        need_reaper_restart = True
                        inline_reap = list(self._retiring_workers.values())
                        break
                    self._cond.wait(timeout=min(remaining, threading.TIMEOUT_MAX))

                if exhausted:
                    pass
                elif self._closed:
                    raise WorkerPoolExhaustedError("Chat worker pool is shut down")
                elif inline_reap is not None:
                    pass
                else:
                    if self._standby is not None:
                        standby = self._standby
                        self._standby = None
                    # Reserve the capacity slot atomically before spawning outside the lock.
                    self._starting += 1
                    self._unregistered_starts += 1
                    kick_reaper_after_reserve = (
                        self._reaper_needed and not self._reaper_running
                    )
                    break

            if exhausted:
                if need_reaper_restart:
                    self._try_ensure_reaper(context="after exhausted acquire")
                raise WorkerPoolExhaustedError(max_workers=self._max_workers)

            if inline_reap is not None:
                if self._try_ensure_reaper(
                    context="while waiting for chat worker capacity"
                ):
                    continue
                for retiring in inline_reap:
                    if self._closed_event.is_set():
                        break
                    if deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            break
                    else:
                        rem = None
                    if _is_worker_exited(retiring):
                        continue
                    try:
                        _kill_worker(retiring, timeout=rem)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "Inline retry kill failed for retiring chat worker: %s",
                            exc,
                        )
                with self._cond:
                    reaped = self._reap_exited_retiring_locked()
                    if not reaped and not self._closed and deadline is not None:
                        rem = deadline - time.monotonic()
                        if rem > 0:
                            self._cond.wait(
                                timeout=min(reap_delay, rem, threading.TIMEOUT_MAX)
                            )
                reap_delay = min(reap_delay * 2, _REAP_POLL_MAX_S)
                continue

        if kick_reaper_after_reserve:
            self._try_ensure_reaper(context="after reserving chat worker slot")

        return self._finish_acquire_from_reserved_slot(standby)

    def acquire(self, timeout: float | None = None) -> PrewarmedWorker:
        """Reserve a capacity slot and return a warm or cold-started worker."""
        return self.acquire_lease(timeout=timeout).worker

    def replace_and_acquire_lease(
        self,
        worker: PrewarmedWorker | WorkerLease,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
        on_retire_done: Callable[[], None] | None = None,
    ) -> WorkerLease:
        """Retire *worker* and retain its slot for the replacement checkout.

        Used by orphan preemption so a single-worker pool cannot have its freed
        slot stolen by an unrelated request between retiring the orphaned run
        and acquiring the replacement worker. When *on_retire_done* is provided,
        it is invoked once retiring/handoff of *worker* has completed (before
        starting or acquiring the replacement child).
        """
        wait_timeout = (
            self._acquire_timeout
            if timeout is None
            else _validate_timeout(timeout, name="timeout")
        )
        deadline = None if wait_timeout == 0 else time.monotonic() + wait_timeout
        retire_signalled = False

        def _signal_retire_done() -> None:
            nonlocal retire_signalled
            if retire_signalled or on_retire_done is None:
                return
            retire_signalled = True
            try:
                on_retire_done()
            except Exception:  # noqa: BLE001 — preserve slot ownership and teardown
                logger.exception("Preempted chat worker retirement callback failed")

        with self._cond:
            if self._closed:
                raise WorkerPoolExhaustedError("Chat worker pool is shut down")
            old_worker = self._pop_active_locked(worker)
            if old_worker is not None:
                self._next_transfer_id += 1
                transfer_id = self._next_transfer_id
                self._transferring_workers[transfer_id] = old_worker
            else:
                transfer_id = 0

        if old_worker is None:
            _signal_retire_done()
            if cancel_event is not None and cancel_event.is_set():
                raise WorkerPoolExhaustedError("Chat worker preemption was cancelled")
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise WorkerPoolExhaustedError(max_workers=self._max_workers)
                return self.acquire_lease(timeout=remaining)
            return self.acquire_lease(timeout=0.0)

        standby: PrewarmedWorker | None = None
        standby_gen = 0
        owns_transfer = True
        need_reaper_after_slot = False
        try:
            try:
                kill_budget = (
                    None if deadline is None else max(0.0, deadline - time.monotonic())
                )
                _kill_worker(old_worker, timeout=kill_budget)
            except Exception:  # noqa: BLE001 — still verify whether child exited
                logger.exception("Failed to kill preempted chat worker")

            delay = _REAP_POLL_INITIAL_S
            while True:
                exited = _is_worker_exited(old_worker)
                with self._cond:
                    if self._closed:
                        raise WorkerPoolExhaustedError("Chat worker pool is shut down")
                    if cancel_event is not None and cancel_event.is_set():
                        raise WorkerPoolExhaustedError(
                            "Chat worker preemption was cancelled"
                        )
                    # Enforce the admission deadline before either reservation
                    # branch so a slow kill past ``timeout`` never reserves a
                    # replacement slot or spawns a child after expiry.
                    if deadline is not None and time.monotonic() >= deadline:
                        raise WorkerPoolExhaustedError(max_workers=self._max_workers)
                    if exited:
                        # Exclusively convert our reserved transfer slot into a
                        # starting slot under ``_cond`` so no competing caller
                        # can reap the orphan or double-claim capacity.
                        still_held = self._transferring_workers.pop(transfer_id, None)
                        owns_transfer = False
                        if still_held is None:
                            raise WorkerPoolExhaustedError(
                                "Chat worker pool is shut down"
                            )
                        if self._standby is not None:
                            standby = self._standby
                            standby_gen = self._standby_generation
                            self._standby = None
                        self._starting += 1
                        self._unregistered_starts += 1
                        break

                    # The preempted child has not exited yet. Reap any unrelated
                    # retiring workers; if another capacity slot is open, hand
                    # ``old_worker`` to ordinary retirement and reserve that slot.
                    self._reap_exited_retiring_locked()
                    if deadline is not None and time.monotonic() >= deadline:
                        raise WorkerPoolExhaustedError(max_workers=self._max_workers)
                    if self._occupied_locked() < self._max_workers:
                        still_held = self._transferring_workers.pop(transfer_id, None)
                        owns_transfer = False
                        if still_held is not None:
                            self._retiring_workers[id(still_held)] = still_held
                            self._reaper_needed = True
                            need_reaper_after_slot = True
                        if self._standby is not None:
                            standby = self._standby
                            standby_gen = self._standby_generation
                            self._standby = None
                        self._starting += 1
                        self._unregistered_starts += 1
                        break

                    if deadline is None:
                        raise WorkerPoolExhaustedError(max_workers=self._max_workers)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise WorkerPoolExhaustedError(max_workers=self._max_workers)
                    self._cond.wait(
                        timeout=min(delay, remaining, threading.TIMEOUT_MAX)
                    )

                if (
                    deadline is not None
                    and time.monotonic() < deadline
                    and not self._closed_event.is_set()
                    and (cancel_event is None or not cancel_event.is_set())
                    and not _is_worker_exited(old_worker)
                ):
                    rem_kill = deadline - time.monotonic()
                    if rem_kill > 0:
                        try:
                            _kill_worker(old_worker, timeout=rem_kill)
                        except Exception as exc:  # noqa: BLE001 — keep retrying until exit
                            logger.warning(
                                "Retry kill failed for preempted chat worker: %s", exc
                            )
                    delay = min(delay * 2, _REAP_POLL_MAX_S)
        finally:
            if owns_transfer:
                need_reaper = False
                spawn_standby = False
                with self._cond:
                    still_held = self._transferring_workers.pop(transfer_id, None)
                    if still_held is not None:
                        if _is_worker_exited(still_held):
                            self._cond.notify_all()
                            if (
                                not self._closed
                                and not self._standby_slot_occupied_locked()
                            ):
                                spawn_standby = True
                        else:
                            self._retiring_workers[id(still_held)] = still_held
                            need_reaper = not self._closed
                            if need_reaper:
                                self._reaper_needed = True
                if need_reaper:
                    try:
                        self._ensure_reaper()
                    except Exception:  # noqa: BLE001 — preserve admission error; child remains tracked
                        logger.exception(
                            "Failed to start reaper for abandoned preempted chat worker"
                        )
                elif spawn_standby:
                    try:
                        self._spawn_async()
                    except Exception:  # noqa: BLE001 — preserve admission error
                        logger.exception(
                            "Failed to replenish standby after abandoned preemption"
                        )

        if need_reaper_after_slot:
            try:
                self._ensure_reaper()
            except BaseException:
                retire_standby: PrewarmedWorker | None = None
                with self._cond:
                    self._starting -= 1
                    self._unregistered_starts -= 1
                    if standby is not None and not _is_worker_exited(standby):
                        if (
                            not self._closed
                            and standby_gen == self._standby_generation
                            and not self._standby_slot_occupied_locked()
                        ):
                            self._standby = standby
                            self._standby_pending = False
                        else:
                            # Keep the detached standby accounted for under
                            # request retirement until exit so total live
                            # subprocesses never exceed max_workers + 1 even if
                            # another standby is already seated or warming.
                            self._retiring_workers[id(standby)] = standby
                            retire_standby = standby
                    self._cond.notify_all()
                if retire_standby is not None:
                    try:
                        self._retire_worker(retire_standby, spawn_standby=False)
                    except Exception:  # noqa: BLE001 — preserve original reaper error
                        logger.exception(
                            "Failed to retire detached standby after reaper startup error"
                        )
                raise
        else:
            self._try_ensure_reaper(context="after preemption slot transfer")

        _signal_retire_done()
        return self._finish_acquire_from_reserved_slot(standby)

    @contextmanager
    def checkout(self, timeout: float | None = None) -> Iterator[PrewarmedWorker]:
        """Acquire a worker and guarantee release/replacement on scope exit."""
        lease = self.acquire_lease(timeout=timeout)
        try:
            yield lease.worker
        except BaseException:
            self.replace(lease)
            raise
        else:
            self.return_alive(lease)

    def return_alive(self, worker: PrewarmedWorker | WorkerLease) -> None:
        retire_worker = False
        should_spawn = False

        with self._cond:
            tracked = self._pop_active_locked(worker)
            if tracked is None:
                return

            has_startup_error = getattr(tracked, "startup_error", None) is not None
            exited = _is_worker_exited(tracked)
            self._reap_exited_standby_retiring_locked()

            if self._closed:
                retire_worker = True
                self._retiring_workers[id(tracked)] = tracked
            elif exited:
                self._cond.notify_all()
                if not self._standby_slot_occupied_locked():
                    should_spawn = True
                elif self._standby is None:
                    self._standby_pending = True
            elif has_startup_error:
                retire_worker = True
                self._retiring_workers[id(tracked)] = tracked
            elif not self._standby_slot_occupied_locked():
                # Standby position is free across ready, warming, and retiring
                # states: seat the warm worker before waking a waiter so it is
                # reused directly without paying a cold start.
                self._standby = tracked
                self._standby_pending = False
                self._cond.notify_all()
            else:
                # Standby position is already occupied (ready, warming, or
                # retiring); keep tracked in request retirement until exit so
                # total live subprocesses stay within max_workers + 1 standby.
                retire_worker = True
                self._retiring_workers[id(tracked)] = tracked

        if retire_worker:
            self._retire_worker(tracked, spawn_standby=True)
        else:
            self._try_ensure_reaper(context="after return_alive")
            if should_spawn:
                self._spawn_async()

    def replace(self, worker: PrewarmedWorker | WorkerLease) -> None:
        with self._cond:
            tracked = self._pop_active_locked(worker)
            if tracked is None:
                return
            # Hold the slot until the subprocess is confirmed exited so a slow
            # SIGTERM grace window or kill error cannot exceed max_workers.
            self._retiring_workers[id(tracked)] = tracked

        self._retire_worker(tracked, spawn_standby=True)

    def refresh(self) -> None:
        """Replace the warm standby worker so the next request loads fresh connectors."""
        to_retire: list[PrewarmedWorker] = []
        with self._cond:
            if self._closed:
                return
            self._standby_generation += 1
            if self._standby is not None:
                to_retire.append(self._standby)
                self._standby_retiring[id(self._standby)] = self._standby
                self._standby = None
            if self._starting_standby_workers:
                for starting in self._starting_standby_workers.values():
                    to_retire.append(starting)
                    self._standby_retiring[id(starting)] = starting
                self._starting_standby_workers.clear()
            self._standby_pending = True

        for worker in to_retire:
            try:
                self._retire_standby_worker(worker, trigger_spawn=False)
            except Exception:  # noqa: BLE001
                logger.exception("Failed to kill standby chat worker during refresh")

        self._try_ensure_reaper(context="after refresh")
        self._spawn_async()

    def shutdown(self, *, retry_timeout: float | None = None) -> int:
        """Tear down on server shutdown so we don't leak orphaned subprocs.

        Completes immediately once all children exit. If any child survives the
        initial kill pass (or finishes spawning while closing), retries killing
        survivors within a bounded *retry_timeout* budget and returns the total
        count of confirmed surviving children plus unfinished cold-start and
        standby-spawn operations still tracked for retry.
        """
        retry_budget = (
            _SHUTDOWN_RETRY_BUDGET_S
            if retry_timeout is None
            else _validate_timeout(retry_timeout, name="retry_timeout")
        )
        with self._cond:
            self._closed = True
            self._closed_event.set()
            self._reaper_needed = False
            self._standby_pending = False
            if self._standby is not None:
                self._standby_retiring[id(self._standby)] = self._standby
                self._standby = None
            if self._active_leases:
                for active in self._active_leases.values():
                    self._retiring_workers[id(active)] = active
                self._active_leases.clear()
                self._worker_lease_ids.clear()
            if self._starting_standby_workers:
                for starting in self._starting_standby_workers.values():
                    self._standby_retiring[id(starting)] = starting
                self._starting_standby_workers.clear()
            if self._starting_acquire_workers:
                for starting in self._starting_acquire_workers.values():
                    self._retiring_workers[id(starting)] = starting
                self._starting_acquire_workers.clear()
            if self._transferring_workers:
                for transferring in self._transferring_workers.values():
                    self._retiring_workers[id(transferring)] = transferring
                self._transferring_workers.clear()
            to_kill = self._collect_live_retiring_locked()
            self._cond.notify_all()
        self._reaper_stop.set()

        for worker in to_kill:
            if _is_worker_exited(worker):
                continue
            try:
                worker.kill()
            except Exception:  # noqa: BLE001 — keep tearing down remaining children
                logger.exception("Failed to kill chat worker during shutdown")

        deadline = time.monotonic() + _SHUTDOWN_STARTUP_WAIT_S
        with self._cond:
            self._reap_exited_retiring_locked()
            self._reap_exited_standby_retiring_locked()
            while (
                self._starting > 0
                or self._standby_spawning
                or self._unregistered_starts > 0
                or self._unregistered_standby_spawns > 0
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(remaining, threading.TIMEOUT_MAX))
            self._reap_exited_retiring_locked()
            self._reap_exited_standby_retiring_locked()
            pending = self._collect_live_retiring_locked()

        if pending and retry_budget > 0:
            retry_deadline = time.monotonic() + retry_budget
            delay = _REAP_POLL_INITIAL_S
            while pending:
                if time.monotonic() >= retry_deadline:
                    break
                for worker in pending:
                    remaining = retry_deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if _is_worker_exited(worker):
                        continue
                    try:
                        _kill_worker(worker, timeout=remaining)
                    except Exception:  # noqa: BLE001 — keep retrying remaining children
                        logger.exception(
                            "Retry kill failed for chat worker during shutdown"
                        )
                with self._cond:
                    self._reap_exited_retiring_locked()
                    self._reap_exited_standby_retiring_locked()
                    pending = self._collect_live_retiring_locked()
                    if not pending:
                        break
                    remaining = retry_deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(
                        timeout=min(delay, remaining, threading.TIMEOUT_MAX)
                    )
                    self._reap_exited_retiring_locked()
                    self._reap_exited_standby_retiring_locked()
                    pending = self._collect_live_retiring_locked()
                delay = min(delay * 2, _REAP_POLL_MAX_S)

        with self._cond:
            self._reap_exited_retiring_locked()
            self._reap_exited_standby_retiring_locked()
            confirmed_survivors = len(self._retiring_workers) + len(
                self._standby_retiring
            )
            unfinished_startups = (
                self._unregistered_starts + self._unregistered_standby_spawns
            )
            unresolved = confirmed_survivors + unfinished_startups

        if confirmed_survivors and unfinished_startups:
            logger.warning(
                "Chat worker pool shutdown completed with %d surviving child(ren) "
                "and %d unfinished startup(s) still tracked for retry",
                confirmed_survivors,
                unfinished_startups,
            )
        elif confirmed_survivors:
            logger.warning(
                "Chat worker pool shutdown completed with %d surviving child(ren) "
                "still tracked for retry",
                confirmed_survivors,
            )
        elif unfinished_startups:
            logger.warning(
                "Chat worker pool shutdown completed with %d unfinished startup(s) "
                "still tracked for retry",
                unfinished_startups,
            )
        return unresolved


_pool: WarmPool | None = None
_draining_pools: list[WarmPool] = []
_pool_lock = threading.Lock()


def get_pool() -> WarmPool:
    """Lazily-initialised module-level pool. Safe under thread races."""

    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = WarmPool()
        return _pool


def shutdown_pool(*, retry_timeout: float | None = None) -> int:
    """Shut down the module-level pool and retry any previously surviving pools.

    Retains pools with surviving children or unfinished startups in
    ``_draining_pools`` so a follow-up teardown attempt can still terminate
    unresolved children rather than dropping ownership. Returns the total
    count of confirmed surviving children plus unfinished startups still
    tracked for retry after the bounded retry budget.
    """
    validated_retry_timeout = (
        None
        if retry_timeout is None
        else _validate_timeout(retry_timeout, name="retry_timeout")
    )
    remaining_budget = (
        _SHUTDOWN_RETRY_BUDGET_S
        if validated_retry_timeout is None
        else validated_retry_timeout
    )
    global _pool
    with _pool_lock:
        pools: list[WarmPool] = list(_draining_pools)
        _draining_pools.clear()
        if _pool is not None:
            pools.append(_pool)
            _pool = None

    total_survivors = 0
    still_draining: list[WarmPool] = []
    unhandled_start = 0
    try:
        for idx, pool in enumerate(pools):
            unhandled_start = idx
            t0 = time.monotonic()
            survivors = pool.shutdown(
                retry_timeout=(
                    validated_retry_timeout if idx == 0 else max(0.0, remaining_budget)
                )
            )
            remaining_budget = max(0.0, remaining_budget - (time.monotonic() - t0))
            unhandled_start = idx + 1
            if survivors > 0:
                total_survivors += survivors
                still_draining.append(pool)
    except BaseException:
        with _pool_lock:
            _draining_pools.extend(still_draining)
            _draining_pools.extend(pools[unhandled_start:])
        raise

    if still_draining:
        with _pool_lock:
            _draining_pools.extend(still_draining)

    return total_survivors


def refresh_chat_workers() -> None:
    """Replace the warm standby worker so the next request loads fresh connectors."""
    get_pool().refresh()
