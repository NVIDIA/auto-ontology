# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Long-lived prewarmed agent subprocess + a single-slot warm pool.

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

The router (see ``router.py``) now allows one in-flight stream *per
conversation* rather than one globally, so any number of conversations may
run concurrently. This pool still only keeps a single warm standby: the
first conversation to ask finds it prewarmed, and any additional concurrent
conversations simply pay a cold start (``acquire()`` spawns a fresh
subprocess on demand) — there is no cap on how many can run at once, just
no more than one pre-warmed spare at a time.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import threading
import time
from queue import Empty
from typing import Any, Generator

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
            # Re-resolve on every request. The boot snapshot can be
            # empty (store not yet reachable, first connection created
            # afterwards) or partial (a connection rejected at boot
            # whose CA file later comes back); either would otherwise
            # stay frozen for the life of the process. Guarding this
            # on the rejection count missed a heal done by another
            # path after the guard ran. get_connectors() serves the
            # cache and retries rejected connections in the
            # background, so this costs a lock and a list copy on the
            # normal path.
            #
            # This has to run BEFORE ``ask_connectors`` is bound: binding first
            # would capture the stale list, and rebinding ``connectors``
            # here would not update it, leaving the healing ineffective.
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

            # Fail closed on the snapshot that will actually execute.
            # The router admits a tokenless request from its own cached
            # federation check, which can predate a catalog recovery;
            # this worker re-resolves connectors per request, so it can
            # adopt a recovered connection that authenticates as the
            # signed-in user while the router still says no token is
            # needed. A shared connector built from such a connection
            # carries the stored credential and is tagged at build
            # time; never put it in a chat payload. The exchanged
            # per-user connector is built outside the registry and is
            # untagged, so a token-carrying request is unaffected.
            if any(
                getattr(connector, "requires_sso_federation", False)
                for connector in ask_connectors
            ):
                raise RuntimeError(
                    "This connection authenticates as the signed-in user, "
                    "but the request carried no SSO token"
                    if subject_token is None
                    else "This connection authenticates as the signed-in "
                    "user, and its stored credential cannot serve this chat"
                )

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
    """Maintains exactly one prewarmed standby worker.

    * ``acquire()`` — take the standby (or cold-start synchronously if it
      isn't there yet); does NOT immediately spawn a replacement, since the
      caller decides whether the acquired worker will be returned (natural
      end) or killed (cancel).
    * ``return_alive(w)`` — request finished naturally; if ``w`` is still
      alive, put it back as the standby (no fresh spawn needed). Otherwise
      spawn a new standby.
    * ``replace(w)`` — request was cancelled; kill ``w`` and spawn a new
      standby in the background.

    All spawn work happens off the request thread so we never block a POST
    on subprocess startup unless the standby genuinely isn't there yet.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._standby: PrewarmedWorker | None = None
        # Bumped by refresh() and shutdown(). Every worker is stamped
        # with the generation it was spawned for; a worker from an
        # older generation carries connection settings from before an
        # edit and is never installed or reused. Invariant: _standby
        # is None or stamped with the current generation.
        self._generation = 0
        self._closed = False
        self._spawn_async()

    def _spawn_async(self) -> None:
        with self._lock:
            generation = self._generation
        threading.Thread(
            target=self._spawn_sync, args=(generation,), daemon=True
        ).start()

    def _spawn_sync(self, generation: int | None = None) -> None:
        if generation is None:
            with self._lock:
                generation = self._generation
        worker = PrewarmedWorker()
        worker.generation = generation  # type: ignore[attr-defined]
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
            return
        with self._lock:
            if (
                not self._closed
                and generation == self._generation
                and self._standby is None
            ):
                self._standby = worker
                return
        # A concurrent return_alive filled the slot first, or a
        # settings edit overtook this spawn; drop the spare.
        worker.kill()

    def acquire(self) -> PrewarmedWorker:
        with self._lock:
            w = self._standby
            self._standby = None
        if w is not None and w.is_alive():
            return w
        # Standby missing/dead — pay cold start synchronously this once.
        with self._lock:
            generation = self._generation
        w = PrewarmedWorker()
        w.generation = generation  # type: ignore[attr-defined]
        if not w.drain_until_ready():
            # Hand the failed worker back anyway: its ``events()`` raises the
            # startup error, which the router streams as an error event, and
            # releasing it spawns a replacement standby.
            logger.error("Chat worker failed to start: %s", w.startup_error)
            w.kill()
        return w

    def return_alive(self, worker: PrewarmedWorker) -> None:
        if not worker.is_alive():
            with self._lock:
                closed = self._closed
            if not closed:
                self._spawn_async()
            return
        with self._lock:
            if self._closed:
                pass
            elif getattr(worker, "generation", None) != self._generation:
                # Checked out before a settings edit: it finished its
                # question on the old settings, which is fine, but it
                # must not reclaim the standby slot and discard the
                # fresh replacement. The refresh already spawned one.
                pass
            elif self._standby is None:
                self._standby = worker
                return
        worker.kill()

    def replace(self, worker: PrewarmedWorker) -> None:
        worker.kill()
        with self._lock:
            if self._closed:
                return
            if self._standby is not None and self._standby.is_alive():
                return
        self._spawn_async()

    def refresh(self) -> None:
        """Retire every worker spawned before now, checked out or not.

        Bumping the generation means a checked-out worker finishing
        after a settings edit is killed on return instead of
        reclaiming the standby slot, and a replacement still warming
        from before the edit is discarded when it finishes.
        """
        with self._lock:
            self._generation += 1
            standby = self._standby
            self._standby = None
        if standby is not None:
            standby.kill()
        self._spawn_async()

    def shutdown(self) -> None:
        """Tear down on server shutdown so we don't leak orphaned subprocs."""

        with self._lock:
            self._closed = True
            self._generation += 1
            standby = self._standby
            self._standby = None
        if standby is not None:
            standby.kill()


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
