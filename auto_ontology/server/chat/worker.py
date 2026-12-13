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
import logging
import math
import multiprocessing as mp
import os
import threading
import time
from queue import Empty
from typing import Any, Generator, Iterator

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

# Bounded concurrency configuration for ``WarmPool``.
# Each worker is a full Python subprocess importing LangChain, retrievers, and
# connectors, and each active worker drives paid LLM calls. Cap concurrent
# checkouts by default and fail fast on saturation so request floods cannot
# exhaust pod memory, LLM budgets, or FastAPI's shared threadpool.
MAX_CHAT_WORKERS_ENV = "AUTO_ONTOLOGY_MAX_CHAT_WORKERS"
CHAT_WORKER_ACQUIRE_TIMEOUT_ENV = "AUTO_ONTOLOGY_CHAT_WORKER_ACQUIRE_TIMEOUT_S"
DEFAULT_MAX_CHAT_WORKERS = 8
DEFAULT_ACQUIRE_TIMEOUT_S = 0.0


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
    if not math.isfinite(value) or value < 0:
        logger.warning(
            "Invalid %s=%r (must be finite and >= 0); falling back to default %.1fs",
            CHAT_WORKER_ACQUIRE_TIMEOUT_ENV,
            raw,
            DEFAULT_ACQUIRE_TIMEOUT_S,
        )
        return DEFAULT_ACQUIRE_TIMEOUT_S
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
    ):
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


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

    def drain_until_ready(self, timeout: float | None = None) -> bool:
        """Block until the subprocess has finished its imports.

        Returns True once the worker reports READY. Returns False when the
        worker reports an init error or exits before READY — both record
        ``startup_error`` — or when *timeout* elapses while it is still
        warming. The queue is polled so a child that dies during startup
        (import error, bad environment, OOM) ends the wait instead of
        blocking it forever.
        """

        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            wait = _QUEUE_POLL_S
            if deadline is not None:
                wait = min(wait, max(deadline - time.monotonic(), 0.0))
            try:
                tag, value = self._out_q.get(timeout=wait)
            except Empty:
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

    def kill(self) -> None:
        proc = self._proc
        if not proc.is_alive():
            return
        proc.terminate()
        proc.join(timeout=_TERMINATE_GRACE_S)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=_TERMINATE_GRACE_S)


class WarmPool:
    """Bounded pool of chat workers with one prewarmed standby spare.

    * ``acquire(timeout=...)`` — reserve one of ``max_workers`` concurrent
      slots, then take the warm standby (or cold-start synchronously if none
      is ready). Raises ``WorkerPoolExhaustedError`` when all slots remain
      occupied past *timeout* without spawning another subprocess.
    * ``return_alive(w)`` — request finished naturally; release ``w``'s slot
      and, if ``w`` is still healthy, seat it as the standby (waking any
      waiting caller so it reuses ``w`` warm). Otherwise retire ``w`` or spawn
      a replacement standby in the background. Idempotent.
    * ``replace(w)`` — request was cancelled or failed; kill ``w``, release
      its slot once terminated, and ensure a standby replacement is warming.
      Idempotent.

    Standby prewarming is tracked separately from active request slots so up
    to ``max_workers`` requests may execute concurrently while keeping at most
    one warm spare ready.
    """

    def __init__(
        self,
        max_workers: int | None = None,
        acquire_timeout: float | None = None,
    ) -> None:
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
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._standby: PrewarmedWorker | None = None
        # Checked-out workers keyed by object identity so release/replace is
        # strictly idempotent and can never over-release capacity.
        self._active_workers: dict[int, PrewarmedWorker] = {}
        # Reserved slots currently cold-starting or terminating outside the
        # lock, counted alongside ``_active_workers`` so live worker processes
        # never exceed ``max_workers``.
        self._starting = 0
        self._retiring = 0
        # Deduplicate concurrent background standby spawns and discard any
        # stale standby spawned before ``refresh()``.
        self._standby_generation = 0
        self._spawning_generation = -1
        self._closed = False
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
    def active_count(self) -> int:
        """Number of worker capacity slots currently occupied."""
        with self._cond:
            return len(self._active_workers) + self._starting + self._retiring

    def _occupied_locked(self) -> int:
        return len(self._active_workers) + self._starting + self._retiring

    def _spawn_async(self) -> None:
        with self._cond:
            if self._closed:
                return
            if self._standby is not None and self._standby.is_alive():
                return
            if self._spawning_generation == self._standby_generation:
                return
            generation = self._standby_generation
            self._spawning_generation = generation

        try:
            threading.Thread(
                target=self._spawn_sync,
                args=(generation,),
                daemon=True,
            ).start()
        except BaseException:
            with self._cond:
                if self._spawning_generation == generation:
                    self._spawning_generation = -1
            raise

    def _spawn_sync(self, generation: int | None = None) -> None:
        if generation is None:
            with self._cond:
                generation = self._standby_generation

        worker: PrewarmedWorker | None = None
        try:
            worker = PrewarmedWorker()
            # Block here (off the request path) until imports complete, so
            # ``acquire()`` is more likely to hand back a fully warm worker.
            # We don't enforce a timeout — initial imports can be slow on
            # cold caches and we'd rather wait than serve a half-warm one.
            if not worker.drain_until_ready():
                # Don't keep a worker that failed to start as the standby;
                # ``acquire()`` cold-starts one and reports the failure.
                logger.error(
                    "Standby chat worker failed to start: %s", worker.startup_error
                )
                worker.kill()
                worker = None
                return
            with self._cond:
                if (
                    not self._closed
                    and generation == self._standby_generation
                    and (self._standby is None or not self._standby.is_alive())
                ):
                    self._standby = worker
                    worker = None
                    return
        finally:
            with self._cond:
                if self._spawning_generation == generation:
                    self._spawning_generation = -1
            # A concurrent return_alive filled the slot first, refresh() moved
            # on, or shutdown() closed the pool — drop the spare.
            if worker is not None:
                worker.kill()

    def _cold_start(self) -> PrewarmedWorker:
        worker = PrewarmedWorker()
        if not worker.drain_until_ready():
            # Hand the failed worker back anyway: its ``events()`` raises the
            # startup error, which the router streams as an error event, and
            # releasing it frees the slot and spawns a replacement standby.
            logger.error("Chat worker failed to start: %s", worker.startup_error)
            worker.kill()
        return worker

    def acquire(self, timeout: float | None = None) -> PrewarmedWorker:
        wait_timeout = (
            self._acquire_timeout
            if timeout is None
            else _validate_timeout(timeout, name="timeout")
        )
        deadline = None if wait_timeout == 0 else time.monotonic() + wait_timeout
        standby: PrewarmedWorker | None = None

        with self._cond:
            while not self._closed and self._occupied_locked() >= self._max_workers:
                if deadline is None:
                    raise WorkerPoolExhaustedError(max_workers=self._max_workers)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise WorkerPoolExhaustedError(max_workers=self._max_workers)
                self._cond.wait(timeout=remaining)

            if self._closed:
                raise WorkerPoolExhaustedError("Chat worker pool is shut down")

            if self._standby is not None:
                standby = self._standby
                self._standby = None
            # Reserve the capacity slot atomically before spawning outside the lock.
            self._starting += 1

        try:
            if standby is not None and standby.is_alive():
                worker = standby
            else:
                if standby is not None:
                    standby.kill()
                worker = self._cold_start()
        except BaseException:
            with self._cond:
                self._starting -= 1
                self._cond.notify()
            raise

        with self._cond:
            self._starting -= 1
            if self._closed:
                self._cond.notify_all()
                closed_during_start = True
            else:
                self._active_workers[id(worker)] = worker
                closed_during_start = False

        if closed_during_start:
            worker.kill()
            raise WorkerPoolExhaustedError("Chat worker pool is shut down")

        return worker

    @contextmanager
    def checkout(self, timeout: float | None = None) -> Iterator[PrewarmedWorker]:
        """Acquire a worker and guarantee release/replacement on scope exit."""
        worker = self.acquire(timeout=timeout)
        try:
            yield worker
        except BaseException:
            self.replace(worker)
            raise
        else:
            self.return_alive(worker)

    def return_alive(self, worker: PrewarmedWorker) -> None:
        worker_id = id(worker)
        retire_worker = False
        should_spawn = False

        with self._cond:
            tracked = self._active_workers.pop(worker_id, None)
            if tracked is None:
                return

            has_startup_error = getattr(worker, "startup_error", None) is not None
            alive = worker.is_alive()

            if self._closed:
                retire_worker = True
                self._retiring += 1
            elif not alive:
                self._cond.notify()
                if self._standby is None or not self._standby.is_alive():
                    self._standby = None
                    should_spawn = True
            elif has_startup_error:
                retire_worker = True
                self._retiring += 1
            elif self._standby is None or not self._standby.is_alive():
                # Seat the warm worker before waking a waiter so it is reused
                # directly without paying a cold start.
                self._standby = worker
                self._cond.notify()
            else:
                retire_worker = True
                self._retiring += 1

        if retire_worker:
            try:
                worker.kill()
            finally:
                with self._cond:
                    self._retiring -= 1
                    self._cond.notify()
                    if not self._closed and (
                        self._standby is None or not self._standby.is_alive()
                    ):
                        self._standby = None
                        should_spawn = True

        if should_spawn:
            self._spawn_async()

    def replace(self, worker: PrewarmedWorker) -> None:
        worker_id = id(worker)
        with self._cond:
            tracked = self._active_workers.pop(worker_id, None)
            if tracked is None:
                return
            # Hold the slot until the subprocess has terminated so a slow
            # SIGTERM grace window cannot push live workers above max_workers.
            self._retiring += 1

        try:
            worker.kill()
        finally:
            should_spawn = False
            with self._cond:
                self._retiring -= 1
                self._cond.notify()
                if not self._closed and (
                    self._standby is None or not self._standby.is_alive()
                ):
                    self._standby = None
                    should_spawn = True
            if should_spawn:
                self._spawn_async()

    def refresh(self) -> None:
        """Replace the warm standby worker so the next request loads fresh connectors."""
        with self._cond:
            if self._closed:
                return
            self._standby_generation += 1
            standby = self._standby
            self._standby = None
        if standby is not None:
            standby.kill()
        self._spawn_async()

    def shutdown(self) -> None:
        """Tear down on server shutdown so we don't leak orphaned subprocs."""
        with self._cond:
            self._closed = True
            standby = self._standby
            self._standby = None
            active = list(self._active_workers.values())
            self._active_workers.clear()
            self._cond.notify_all()
        if standby is not None:
            standby.kill()
        for worker in active:
            worker.kill()


_pool: WarmPool | None = None
_pool_lock = threading.Lock()


def get_pool() -> WarmPool:
    """Lazily-initialised module-level pool. Safe under thread races."""

    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = WarmPool()
        return _pool


def shutdown_pool() -> None:
    global _pool
    with _pool_lock:
        pool = _pool
        _pool = None
    if pool is not None:
        pool.shutdown()


def refresh_chat_workers() -> None:
    """Replace the warm standby worker so the next request loads fresh connectors."""
    get_pool().refresh()
