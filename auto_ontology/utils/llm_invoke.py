# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM client construction and structured-output invocation wrappers."""

import contextlib
import contextvars
import json
import logging
import os
import random
import re
import threading
import time
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Iterator, ParamSpec, Type, TypeVar

import requests as _requests
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from auto_ontology.utils.model_config import (
    ModelConfigurationError,
    require_setting,
    resolve,
    structured_output_mode,
)

logger = logging.getLogger(__name__)


class StrictLLMOutputModel(BaseModel):
    """Base for LLM structured-output schemas.

    Forbids genuine hallucinated fields (``extra="forbid"``) but first strips any
    key starting with ``$`` — some models leak tool-calling metadata (e.g. a stray
    ``$FUNCTION_NAME`` field echoing the tool name) into the arguments payload,
    which would otherwise fail validation and burn all retry attempts even though
    the real data is fine. Opt a schema into this by inheriting from it instead of
    ``BaseModel``.
    """

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _strip_provider_artifact_keys(cls, data):
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if not k.startswith("$")}
        return data


RETRY_MAX_ATTEMPTS = 3
LLM_INVOKE_TIMEOUT_S = int(os.environ.get("LLM_INVOKE_TIMEOUT_S", "120"))

# Concurrent LLM requests are unbounded here by default. A process-wide cap used
# to live at this call site, defaulting to 6, to stop semantic compilation's
# nested fan-out (tables x terms) from saturating the endpoint's per-worker
# request cap and drawing HTTP 503s.
#
# The cost was paid by every caller. Callers that already bound their own
# concurrency -- a server handling N requests, an eval running N questions --
# gained nothing and hit a second, lower ceiling they could not see: measured on
# a 60-question benchmark at 12 workers, lifting this cap cut wall clock 25%
# with no change in error rate, because threads sat ~3s per node waiting on the
# semaphore before reaching the network.
#
# Fan-out that needs a bound now asks for one with `limit_inflight`, which
# applies it for the duration of a block. See `run_semantic_compilation`.
LLM_MAX_INFLIGHT = int(os.environ.get("LLM_MAX_INFLIGHT", "0"))

# The process-wide default, from the environment. None means unbounded. This is
# what the guard falls back to whenever no `limit_inflight` block is active.
_ENV_INFLIGHT: threading.BoundedSemaphore | None = (
    threading.BoundedSemaphore(LLM_MAX_INFLIGHT) if LLM_MAX_INFLIGHT > 0 else None
)

# Every `limit_inflight` block currently open, as (max_inflight, semaphore).
# Tracking the whole set rather than a save/restore of one global is what makes
# overlapping blocks safe: two blocks that overlap without nesting exit in the
# opposite order to a stack, and a save/restore would then have each one put
# back the value *it* captured -- dropping the bound of a block still running,
# and leaving a stale bound installed forever once both had exited.
_ACTIVE: list[tuple[int, threading.BoundedSemaphore]] = []
_ACTIVE_LOCK = threading.Lock()

# The bound in force. Rebound only under _ACTIVE_LOCK by `_refresh_inflight`,
# but read on the hot path without it: the read is a single attribute lookup,
# and a caller that reads a semaphore just as its block ends simply waits on a
# still-valid bound for that one invoke. That is a bounded staleness, not a
# correctness problem, and it keeps the lock off every LLM call.
_INFLIGHT: threading.BoundedSemaphore | None = _ENV_INFLIGHT


def _refresh_inflight() -> None:
    """Recompute the bound in force. Caller must hold ``_ACTIVE_LOCK``."""
    global _INFLIGHT
    # The most restrictive active block wins. Only one semaphore is ever
    # acquired, so nested blocks cannot deadlock against each other.
    _INFLIGHT = (
        min(_ACTIVE, key=lambda entry: entry[0])[1] if _ACTIVE else _ENV_INFLIGHT
    )


@contextlib.contextmanager
def limit_inflight(max_inflight: int) -> Iterator[None]:
    """Bound concurrent LLM invokes to *max_inflight* for the duration of the block.

    For call paths whose own parallelism multiplies -- semantic compilation runs
    tables in parallel and fans out again within each -- where the resulting
    request rate can exceed what the endpoint will serve and come back as 503.

    The bound is process-wide, because the fan-out it exists to limit spans
    worker threads the caller does not own. While several blocks overlap the
    most restrictive one applies, in any nesting or interleaving; once the last
    one exits the process returns to ``LLM_MAX_INFLIGHT``.

    A value of 0 or less registers nothing and leaves any other block's bound
    alone -- "I need no bound" must not mean "remove someone else's".
    """
    if max_inflight <= 0:
        yield
        return
    entry = (max_inflight, threading.BoundedSemaphore(max_inflight))
    with _ACTIVE_LOCK:
        _ACTIVE.append(entry)
        _refresh_inflight()
    try:
        yield
    finally:
        with _ACTIVE_LOCK:
            # Removal is by identity of the semaphore, so concurrent blocks
            # asking for the same size still remove their own entry.
            for index, candidate in enumerate(_ACTIVE):
                if candidate[1] is entry[1]:
                    del _ACTIVE[index]
                    break
            _refresh_inflight()


def _inflight_guard() -> "contextlib.AbstractContextManager[object]":
    """The active concurrency bound, or a no-op when unbounded."""
    semaphore = _INFLIGHT
    return semaphore if semaphore is not None else contextlib.nullcontext()


# Substrings that indicate a transient, retryable server condition.
_RETRYABLE_TOKENS = (
    "429",
    "Too Many Requests",
    "503",
    "ResourceExhausted",
    "Service Unavailable",
    "timed out",
    "APITimeoutError",
    "ReadTimeout",
    # Azure / LiteLLM connection failures
    "Connection error",
    "APIConnectionError",
    "AzureException",
    "InternalServerError",
    "litellm",
)

# Exception *type* names that are always transient/retryable regardless of
# message text. Needed because str(exception) for openai's typed errors
# (e.g. openai.InternalServerError) returns only the message body — never
# the class name — so a message like "upstream connect error or
# disconnect/reset before headers... Connection refused" silently fails
# every _RETRYABLE_TOKENS substring check above even though
# "InternalServerError" is right there in the token list. Matching on
# type(e).__name__ catches these regardless of how the provider phrases
# the underlying message.
_RETRYABLE_EXCEPTION_TYPES = frozenset(
    {
        "InternalServerError",
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "ServiceUnavailableError",
    }
)


def _is_retryable(e: Exception) -> bool:
    """Whether *e* signals a transient, retryable server condition."""
    return any(tok in str(e) for tok in _RETRYABLE_TOKENS) or (
        type(e).__name__ in _RETRYABLE_EXCEPTION_TYPES
    )


class _TimeoutSession(_requests.Session):
    """requests.Session that enforces a default timeout on every request."""

    def __init__(self, timeout: float = LLM_INVOKE_TIMEOUT_S, **kwargs):
        super().__init__(**kwargs)
        self._default_timeout = timeout

    def request(self, method, url, **kwargs):
        kwargs.setdefault("timeout", self._default_timeout)
        return super().request(method, url, **kwargs)


T = TypeVar("T", bound=BaseModel)
P = ParamSpec("P")
R = TypeVar("R")

# Each model role is a triplet (endpoint, model, API key) resolved from the
# environment when a client is built, not when this module is imported, so that
# nothing is frozen before the environment is loaded. There is no built-in
# endpoint or model: a client is never built with a blank one, because the SDKs
# below fill in a hosted default of their own (NVIDIA's catalog for ChatNVIDIA,
# OpenAI for ChatOpenAI) and would send the request there.

# Stands in for an absent API key where a client library insists on one. For a
# local server that does not check keys; never sent to a hosted service because
# the endpoint is always one the operator named.
_NO_KEY_PLACEHOLDER = "unused"


def _role_settings(prefix: str, model: str | None) -> tuple[str, str, str]:
    """(endpoint, model, API key) for the role *prefix*; the key may be empty."""
    endpoint = require_setting(prefix, "ENDPOINT")
    chosen = (model or "").strip() or require_setting(prefix, "MODEL")
    return endpoint, chosen, resolve(prefix, "API_KEY")


def _pin_nvidia_client(client: BaseChatModel, base_url: str) -> None:
    """Keep every request of a ChatNVIDIA client on *base_url*.

    The library polls a hosted NVIDIA service after an HTTP 202 reply. Point that
    at the configured server so no request can leave for another host.
    """
    template = base_url.rstrip("/") + "/status/{request_id}"
    for name in ("_client", "_async_client"):
        inner = getattr(client, name, None)
        if inner is not None and hasattr(inner, "polling_url_tmpl"):
            inner.polling_url_tmpl = template


def _build_client(
    *,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    max_tokens: int,
) -> BaseChatModel:
    """Build a chat client for the given model/endpoint.

    OpenAI-family models (``openai/``, ``azure/``, ``aws/`` prefixes) go through
    ``ChatOpenAI``, which supports structured output. Everything else uses
    ``ChatNVIDIA``. Raises :class:`ModelConfigurationError` for a blank
    *base_url* or *model*, and accepts an empty *api_key* for a server that
    needs none.
    """
    base_url = (base_url or "").strip()
    model = (model or "").strip()
    if not base_url or not model:
        raise ModelConfigurationError(
            "A model client needs an explicit endpoint and model; "
            "there is no built-in default."
        )
    if model.startswith(("openai/", "azure/", "aws/")):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=api_key or _NO_KEY_PLACEHOLDER,
            base_url=base_url,
            # temperature omitted: gpt-5.x/o-series reject any explicit value and
            # only allow the server default (1). Unset => langchain sends no
            # temperature field, so the provider default applies.
            # temperature=temperature,
            max_tokens=max_tokens,
            timeout=LLM_INVOKE_TIMEOUT_S,
            max_retries=0,
        )

    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    client = ChatNVIDIA(
        model=model,
        api_key=api_key or None,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    client._client.get_session_fn = lambda: _TimeoutSession(LLM_INVOKE_TIMEOUT_S)
    _pin_nvidia_client(client, base_url)
    return client


def get_llm_client(
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 8192,
) -> BaseChatModel:
    """Create an LLM client for the main reasoning model.

    Parameters
    ----------
    model : str | None
        Override the default ``REASONING_MODEL`` env var for this client.
    """
    endpoint, chosen, api_key = _role_settings("REASONING", model)
    return _build_client(
        model=chosen,
        api_key=api_key,
        base_url=endpoint,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def get_non_reasoning_llm_client(
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 8192,
) -> BaseChatModel:
    """Create an LLM client for the non-reasoning model.

    Uses ``NON_REASONING_API_KEY`` / ``NON_REASONING_ENDPOINT`` /
    ``NON_REASONING_MODEL`` so it can target a different endpoint than the
    main agent model.

    Parameters
    ----------
    model : str | None
        Override the default ``NON_REASONING_MODEL`` env var for this client.
    """
    endpoint, chosen, api_key = _role_settings("NON_REASONING", model)
    client = _build_client(
        model=chosen,
        api_key=api_key,
        base_url=endpoint,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    _remember_non_reasoning(client)
    return client


# Identity of every live non-reasoning client. Model name is not enough: the two
# roles can be configured to the same model string, and the langchain clients
# compare equal by their fields, so a reasoning call must not match a
# non-reasoning client that happens to share its configuration. ``.bind()``
# returns a wrapper whose ``bound`` is the client registered here.
_NON_REASONING_IDS: set[int] = set()
_NON_REASONING_STRONG_REFS: dict[int, object] = {}
_REASONING_FALLBACK_CLIENT: BaseChatModel | None = None
_REASONING_FALLBACK_LOCK = threading.Lock()

# How many ``bound`` links to follow. Real ``.bind()`` chains are a level or two
# deep; the cap stops the walk on objects whose ``bound`` never ends — a
# ``MagicMock`` returns a fresh mock for every attribute access.
_MAX_BINDING_DEPTH = 8


def _remember_non_reasoning(client: object) -> None:
    """Record *client* so a failed call on it can fall back to the reasoning model."""
    client_id = id(client)
    _NON_REASONING_IDS.add(client_id)
    try:
        weakref.finalize(client, _NON_REASONING_IDS.discard, client_id)
    except TypeError:
        # Keep non-weak-referenceable clients alive so Python cannot reuse their
        # registered id for an unrelated reasoning client.
        _NON_REASONING_STRONG_REFS[client_id] = client


def _is_non_reasoning_client(llm: object) -> bool:
    """Whether *llm* is a non-reasoning client, including a ``.bind()`` wrapper."""
    current = llm
    for _ in range(_MAX_BINDING_DEPTH):
        if id(current) in _NON_REASONING_IDS:
            registered = _NON_REASONING_STRONG_REFS.get(id(current))
            if registered is None or registered is current:
                return True
        bound = getattr(current, "bound", None)
        if bound is None or isinstance(bound, (str, bytes, int, float, bool)):
            return False
        current = bound
    return False


def _get_reasoning_fallback_client() -> BaseChatModel:
    """Build the default reasoning fallback once and reuse its connection pool."""
    global _REASONING_FALLBACK_CLIENT
    if _REASONING_FALLBACK_CLIENT is None:
        with _REASONING_FALLBACK_LOCK:
            if _REASONING_FALLBACK_CLIENT is None:
                _REASONING_FALLBACK_CLIENT = get_llm_client()
    return _REASONING_FALLBACK_CLIENT


def _reasoning_fallback_client(llm: object) -> BaseChatModel | None:
    """The reasoning client when *llm* is non-reasoning, else ``None``.

    A missing reasoning client leaves the original failure in place.
    """
    if not _is_non_reasoning_client(llm):
        return None
    try:
        return _get_reasoning_fallback_client()
    except Exception:
        logger.warning(
            "Non-reasoning LLM failed and the reasoning LLM client could not be created",
            exc_info=True,
        )
        return None


def _log_non_reasoning_fallback(exc: Exception, schema_name: str | None = None) -> None:
    """Log the handoff from a failed non-reasoning call to the reasoning model."""
    detail = (type(exc).__name__, str(exc)[:120])
    if schema_name is None:
        logger.warning(
            "Non-reasoning LLM exhausted %d retries (%s: %s) — falling back to reasoning LLM",
            RETRY_MAX_ATTEMPTS,
            *detail,
        )
        return
    logger.warning(
        "Non-reasoning LLM exhausted %d retries for %s (%s: %s) — falling back to reasoning LLM",
        RETRY_MAX_ATTEMPTS,
        schema_name,
        *detail,
    )


def _ensure_non_system_message(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Guarantee at least one non-system message.

    Anthropic/Bedrock (via the OpenAI-compatible gateway) reject requests that
    contain only system messages with "bedrock requires at least one non-system
    message". Many agents build a single ``SystemMessage`` prompt, so when no
    user/assistant message is present we promote the last system message to a
    ``HumanMessage`` (its content is the actual instruction). No-op when a
    non-system message already exists.
    """
    if not messages or any(not isinstance(m, SystemMessage) for m in messages):
        return messages
    converted = list(messages)
    converted[-1] = HumanMessage(content=converted[-1].content)
    return converted


def _is_claude(llm: BaseChatModel) -> bool:
    """True when *llm* serves an Anthropic/Claude model, matched by name."""
    model = str(getattr(llm, "model_name", "") or getattr(llm, "model", "") or "")
    lowered = model.lower()
    return "anthropic" in lowered or "claude" in lowered


def _system_messages_first(
    llm: BaseChatModel, messages: list[BaseMessage]
) -> list[BaseMessage]:
    """Move every system message ahead of the conversation for Claude models.

    Claude takes a single system prompt ahead of the conversation, but agents
    can interleave them, e.g. system, user, system, system, user, or a retry
    that appends a system message after the user turn.
    On the inference-api gateway, ``azure/anthropic/*`` rejects every request
    with a system message after a user message, because the gateway attaches
    prompt-cache markers in an order Anthropic refuses::

        messages.1.content.0.cache_control.ttl: a ttl='1h' cache_control block
        must not come after a ttl='5m' cache_control block.

    Measured against the live endpoint: system, user, system, user fails every
    time on ``azure/anthropic/claude-opus-5-5`` and succeeds once the system
    messages lead. Relative order within each group is kept. Other models keep
    the order they were given.
    """
    if not _is_claude(llm):
        return messages
    system = [m for m in messages if isinstance(m, SystemMessage)]
    rest = [m for m in messages if not isinstance(m, SystemMessage)]
    return system + rest


def _structured_output_kwargs(llm: BaseChatModel) -> dict:
    """Pick the ``with_structured_output`` method for *llm*.

    Anthropic/Claude models served through the OpenAI-compatible gateway (e.g.
    ``aws/anthropic/bedrock-claude-opus-4-8``) reject the default json_schema /
    ``response_format`` path ("output_config.format: Extra inputs are not
    permitted"), but they support tool calling — so force ``function_calling``
    for them. Everything else keeps langchain's default (json_schema for
    OpenAI), which is preferred where supported.

    ``tool_choice=None`` suppresses the tool-choice langchain would otherwise set.
    Bedrock behind LiteLLM rejects the request when one is present, because the gateway
    both maps it into ``toolConfig.toolChoice`` and forwards the original
    ``tool_choice.type``::

        The additional field tool_choice/type conflicts with the existing field
        toolConfig.toolChoice.tool. Remove tool_choice/type and try again.

    Measured against the live endpoint: every explicit value ("auto", "any",
    "required", and langchain's default of naming the tool) hits that conflict, and only
    omitting it succeeds. The model still calls the tool without being forced to, and
    the caller retries if it ever answers without one.
    """
    if _is_claude(llm):
        return {"method": "function_calling", "tool_choice": None}
    return {}


def _invoke_text_once(llm: BaseChatModel, prompt: str) -> str:
    response = llm.invoke([HumanMessage(content=prompt)])
    content = getattr(response, "content", response)
    return content if isinstance(content, str) else str(content)


def invoke_text(llm: BaseChatModel, prompt: str) -> str:
    """Invoke the LLM with a single system-message *prompt* and return its text.

    Free-text counterpart to :func:`invoke_with_structured_output`, for callers
    that parse the raw response themselves (e.g. the text-to-PQL pipeline).
    A non-reasoning client that fails is retried once on the reasoning model.
    """
    try:
        return _invoke_text_once(llm, prompt)
    except Exception as exc:
        fallback = _reasoning_fallback_client(llm)
        if fallback is None:
            raise
        logger.warning(
            "Non-reasoning LLM call failed (%s: %s) — falling back to reasoning LLM",
            type(exc).__name__,
            str(exc)[:120],
        )
        return _invoke_text_once(fallback, prompt)


def _safe_invoke_text(llm: BaseChatModel, prompt: str) -> str:
    """invoke_text with retry/backoff for 503/429 and the inflight semaphore."""
    messages = [HumanMessage(content=prompt)]
    for attempt in range(RETRY_MAX_ATTEMPTS):
        try:
            with _inflight_guard():
                response = llm.invoke(messages)
            content = getattr(response, "content", response)
            return content if isinstance(content, str) else str(content)
        except _requests.exceptions.ReadTimeout:
            logger.error(
                "LLM invoke timed out after %ds on attempt %d/%d",
                LLM_INVOKE_TIMEOUT_S,
                attempt + 1,
                RETRY_MAX_ATTEMPTS,
            )
            if attempt < RETRY_MAX_ATTEMPTS - 1:
                time.sleep(2 ** (attempt + 1) + random.uniform(0, 1))
                continue
            raise
        except Exception as e:
            is_retryable = _is_retryable(e)
            if is_retryable and attempt < RETRY_MAX_ATTEMPTS - 1:
                wait = 2 ** (attempt + 1) + random.uniform(0, 1)
                logger.warning(
                    "Retryable LLM error on attempt %d/%d — retrying in %.1fs: %s",
                    attempt + 1,
                    RETRY_MAX_ATTEMPTS,
                    wait,
                    str(e)[:120],
                )
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("safe_invoke_text exhausted retries")


def invoke_with_retry(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    *,
    max_attempts: int = RETRY_MAX_ATTEMPTS,
    base_wait: float = 2.0,
    max_wait: float = 60.0,
):
    """``llm.invoke(messages)``, retried with exponential backoff on transient errors.

    For a caller whose call sits in the middle of a longer conversation, where
    giving up means losing everything said so far. The waits double from
    *base_wait* up to *max_wait*, which is how long a saturated or
    rate-limited endpoint needs; the shorter waits of the other helpers here
    do not outlast it. An error that is not transient is raised at once, and
    so is the last one once the attempts run out.
    """
    for attempt in range(max(max_attempts, 1)):
        try:
            with _inflight_guard():
                return llm.invoke(messages)
        except Exception as e:
            if not _is_retryable(e) or attempt >= max_attempts - 1:
                raise
            wait = min(max_wait, base_wait * 2**attempt) + random.uniform(0, 1)
            logger.warning(
                "Retryable LLM error on attempt %d/%d — retrying in %.1fs: %s",
                attempt + 1,
                max_attempts,
                wait,
                str(e)[:120],
            )
            time.sleep(wait)
    raise RuntimeError("invoke_with_retry exhausted its attempts")


def safe_invoke_text(llm: BaseChatModel, prompt: str) -> str:
    """invoke_text with retry/backoff, then the reasoning model if this client is non-reasoning."""
    try:
        return _safe_invoke_text(llm, prompt)
    except Exception as exc:
        fallback = _reasoning_fallback_client(llm)
        if fallback is None:
            raise
        _log_non_reasoning_fallback(exc)
        return _safe_invoke_text(fallback, prompt)


class StructuredOutputError(ValueError):
    """A model reply could not be turned into the requested schema.

    Raised only in ``STRUCTURED_OUTPUT_MODE=prompt``.
    """


class ContextThreadPoolExecutor(ThreadPoolExecutor):
    """A thread pool whose tasks run in the context of the code that submitted them.

    ``ThreadPoolExecutor`` does not carry context variables into its workers, so
    a run-scoped setting made by the submitter, such as the structured-output
    run below, would otherwise be invisible to the work it fans out.
    """

    def submit(
        self, fn: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
    ) -> Future[R]:
        return super().submit(contextvars.copy_context().run, fn, *args, **kwargs)


class StructuredOutputRun:
    """Replies that failed validation during one bounded stretch of work.

    While a run is active in a context, a reply that does not validate raises
    :class:`StructuredOutputError` out of :func:`invoke_with_structured_output`
    and is counted here. Outside a run those callers keep the contract they
    always had: ``None``, "no answer".
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._failures = 0

    @property
    def failures(self) -> int:
        return self._failures

    def record(self) -> None:
        with self._lock:
            self._failures += 1


_current_run: contextvars.ContextVar[StructuredOutputRun | None] = (
    contextvars.ContextVar("structured_output_run", default=None)
)


@contextlib.contextmanager
def structured_output_run() -> Iterator[StructuredOutputRun]:
    """Open a run: failures inside it, and in pools made with
    :class:`ContextThreadPoolExecutor`, are counted and raised, and are not
    mixed up with any other run or caller in the process."""
    run = StructuredOutputRun()
    token = _current_run.set(run)
    try:
        yield run
    finally:
        _current_run.reset(token)


def current_structured_output_run() -> StructuredOutputRun | None:
    """The run active in this context, if any."""
    return _current_run.get()


# How many times prompt mode asks for one answer: the first request, plus one
# retry that shows the model what was wrong with its reply.
PROMPT_MODE_ATTEMPTS = 2

# The more guesses at where a JSON object starts, the longer a hopeless reply
# takes to reject. A reply with more brace-led spans than this is not JSON.
_MAX_JSON_START_CANDIDATES = 200

# The most of a bad reply that is shown back to the model on the retry.
_MAX_ECHOED_REPLY_CHARS = 4000

_THINK_TAG = re.compile(r"</?think>", re.IGNORECASE)


def _reply_text(response: object) -> str:
    """Plain text of a chat reply, whether its content is a string or blocks."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part
            if isinstance(part, str)
            else str(part.get("text", ""))
            if isinstance(part, dict)
            else ""
            for part in content
        )
    return str(content)


def _scan_json_objects(text: str) -> list[tuple[int, int, dict[str, Any]]]:
    """(start, end, object) for each top-level JSON object in *text*, in order.

    Decoded with a real JSON parser, so braces and backticks inside a string
    value do not matter. An object nested in another is not listed on its own.
    """
    decoder = json.JSONDecoder()
    found: list[tuple[int, int, dict[str, Any]]] = []
    index = 0
    failed_starts = 0
    while True:
        index = text.find("{", index)
        if index < 0 or failed_starts > _MAX_JSON_START_CANDIDATES:
            return found
        try:
            value, end = decoder.raw_decode(text, index)
        except ValueError:
            failed_starts += 1
            index += 1
            continue
        found.append((index, end, value))
        index = end


def _without_reasoning(text: str) -> str:
    """*text* minus its reasoning blocks, which are never the answer.

    A drafted object inside ``<think>`` is not the reply. A block cut off before
    its closing tag runs to the end, and a chat template that opens the block
    itself leaves only the closing tag, so everything before it is reasoning.
    A tag inside a JSON object is data, not markup: a column that holds the text
    ``<think>`` must not make the answer vanish.
    """
    lowered = text.lower()
    if "think>" not in lowered:
        return text
    spans = [(start, end) for start, end, _ in _scan_json_objects(text)]
    kept: list[str] = []
    position = 0
    in_reasoning = False
    for tag in _THINK_TAG.finditer(text):
        if any(start < tag.start() < end for start, end in spans):
            continue
        if tag.group().lower() == "<think>":
            if not in_reasoning:
                kept.append(text[position : tag.start()])
                in_reasoning = True
        elif in_reasoning:
            in_reasoning = False
            position = tag.end()
        else:
            # A closing tag with no opening one: all before it was reasoning.
            kept.clear()
            position = tag.end()
    if not in_reasoning:
        kept.append(text[position:])
    return "".join(kept)


def extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Every top-level JSON object in a model reply, in order.

    Models asked for bare JSON still wrap it: in a markdown fence, in a sentence,
    after a ``<think>`` block. Markdown fences are not parsed at all. Raises
    :class:`StructuredOutputError` when there is none.
    """
    found = [obj for _, _, obj in _scan_json_objects(_without_reasoning(text))]
    if not found:
        raise StructuredOutputError("the reply contains no JSON object")
    return found


def parse_json_reply(text: str) -> dict[str, Any]:
    """The JSON object in a model reply; the last one when there are several.

    A model puts its answer after any example or echo of the schema.
    """
    return extract_json_objects(text)[-1]


def _schema_field_names(schema: Type[BaseModel]) -> set[str]:
    """Every property name the schema declares, at any depth."""
    names: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            properties = node.get("properties")
            if isinstance(properties, dict):
                names.update(properties)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema.model_json_schema())
    return names


def _validation_summary(error: ValidationError, schema: Type[BaseModel]) -> str:
    """Where and why *error* failed, without echoing anything the model invented.

    Not the offending values, and not a key the schema does not declare: a weak
    model can put data it was shown in a key, and the summary is logged.
    """
    declared = _schema_field_names(schema)

    def where(loc: tuple[int | str, ...]) -> str:
        parts = [
            str(part) if isinstance(part, int) or part in declared else "<key>"
            for part in loc
        ]
        return ".".join(parts) or "(root)"

    return "; ".join(f"{where(item['loc'])}: {item['msg']}" for item in error.errors())


def _schema_instruction(schema: Type[BaseModel]) -> str:
    return (
        "Reply with ONE JSON object that conforms to this JSON Schema, and nothing "
        "else: no prose, no markdown fences, no comments.\n"
        f"JSON Schema:\n{json.dumps(schema.model_json_schema())}"
    )


def _with_instruction(
    messages: list[BaseMessage], instruction: str
) -> list[BaseMessage]:
    """*messages* with *instruction* added to the final user message.

    One user message, not two in a row: chat templates that require roles to
    alternate reject the second.
    """
    out = list(messages)
    last = out[-1] if out else None
    if isinstance(last, HumanMessage):
        if isinstance(last.content, str):
            merged: Any = f"{last.content}\n\n{instruction}"
        else:
            merged = [*last.content, {"type": "text", "text": instruction}]
        out[-1] = HumanMessage(content=merged)
    else:
        out.append(HumanMessage(content=instruction))
    return out


def _first_valid(
    candidates: list[dict[str, Any]], schema: Type[T]
) -> tuple[T | None, ValidationError | None]:
    """The candidate that is the answer, else the last candidate's error.

    A reply can hold several objects: an echo of the schema or of the input, an
    example in prose, then the answer. Of those that validate, prefer one that
    carries at least one field the schema declares, since a schema whose fields
    all have defaults accepts any object, including a copy of the input; among
    those take the last, because the answer comes after what it quotes.
    """
    declared = set(schema.model_fields) | {
        field.alias
        for field in schema.model_fields.values()
        if isinstance(field.alias, str)
    }
    valid: list[tuple[bool, T]] = []
    error: ValidationError | None = None
    for candidate in candidates:
        try:
            parsed = schema.model_validate(candidate)
        except ValidationError as exc:
            error = exc
            continue
        valid.append((bool(declared & set(candidate)), parsed))
    if not valid:
        return None, error
    with_fields = [parsed for has_field, parsed in valid if has_field]
    return (with_fields or [parsed for _, parsed in valid])[-1], None


def _invoke_structured_via_prompt(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    schema: Type[T],
) -> T:
    """Structured call for servers that reject ``response_format``/guided decoding.

    Puts the JSON schema in the prompt, sends none of the structured-output
    request parameters, and validates the reply itself. One invalid reply earns
    one retry that quotes the problem; a second raises
    :class:`StructuredOutputError`.
    """
    schema_name = getattr(schema, "__name__", str(schema))
    base = _ensure_non_system_message(messages.copy())
    conversation = _with_instruction(base, _schema_instruction(schema))
    problem = ""
    for attempt in range(PROMPT_MODE_ATTEMPTS):
        response = invoke_with_retry(llm, _system_messages_first(llm, conversation))
        text = _reply_text(response)
        try:
            result, error = _first_valid(extract_json_objects(text), schema)
        except StructuredOutputError as exc:
            result, problem = None, str(exc)
        else:
            if result is not None:
                return result
            problem = _validation_summary(error, schema) if error else "invalid"
        logger.warning(
            "Reply for %s did not validate on attempt %d/%d (%d characters): %s",
            schema_name,
            attempt + 1,
            PROMPT_MODE_ATTEMPTS,
            len(text),
            problem,
        )
        conversation = [
            *conversation,
            AIMessage(content=text[:_MAX_ECHOED_REPLY_CHARS] or "(no reply)"),
            HumanMessage(
                content=(
                    f"That reply was not valid: {problem}. Reply again with "
                    "only the corrected JSON object."
                )
            ),
        ]
    raise StructuredOutputError(
        f"{schema_name}: the model's reply did not validate after "
        f"{PROMPT_MODE_ATTEMPTS} attempts ({problem})"
    )


def safe_invoke_with_structured_output(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    schema: Type[T],
) -> T:
    """LLM structured call with retry."""
    if structured_output_mode() == "prompt":
        return _invoke_structured_via_prompt(llm, messages, schema)

    current_messages = _ensure_non_system_message(messages.copy())
    schema_name = getattr(schema, "__name__", str(schema))
    structured_kwargs = _structured_output_kwargs(llm)

    for attempt in range(RETRY_MAX_ATTEMPTS):
        try:
            model_llm = llm.with_structured_output(schema, **structured_kwargs)
            with _inflight_guard():
                result = model_llm.invoke(_system_messages_first(llm, current_messages))
        except _requests.exceptions.ReadTimeout:
            logger.error(
                "LLM invoke timed out after %ds on attempt %d/%d for %s",
                LLM_INVOKE_TIMEOUT_S,
                attempt + 1,
                RETRY_MAX_ATTEMPTS,
                schema_name,
            )
            if attempt < RETRY_MAX_ATTEMPTS - 1:
                wait = 2 ** (attempt + 1) + random.uniform(0, 1)
                time.sleep(wait)
                continue
            raise
        except ValidationError as e:
            if attempt < RETRY_MAX_ATTEMPTS - 1:
                if attempt == 0:
                    # First retry: append the error so the model can self-correct.
                    current_messages.append(
                        SystemMessage(
                            content=(
                                "Your previous output did not validate. "
                                f"Validation errors:\n{str(e)}\n"
                                "Please return a **fully valid** object that satisfies the schema. "
                                "Do not omit required fields. Do not include extra keys."
                            )
                        )
                    )
                else:
                    # Subsequent retries: the accumulated error context didn't help —
                    # reset to fresh messages to avoid compounding the confusion.
                    logger.warning(
                        "Structured output still failing after error-context retry "
                        "(attempt %d/%d) for %s — resetting to fresh messages",
                        attempt + 1,
                        RETRY_MAX_ATTEMPTS,
                        schema_name,
                    )
                    current_messages = _ensure_non_system_message(messages.copy())
                continue
            else:
                logger.error(
                    f"Validation failed after {RETRY_MAX_ATTEMPTS} attempts for {schema_name}"
                )
                raise
        except Exception as e:
            is_retryable = _is_retryable(e)
            if is_retryable and attempt < RETRY_MAX_ATTEMPTS - 1:
                wait = 2 ** (attempt + 1) + random.uniform(0, 1)
                logger.warning(
                    "Retryable LLM error (endpoint saturated/rate-limited) on attempt "
                    "%d/%d for %s — retrying in %.1fs",
                    attempt + 1,
                    RETRY_MAX_ATTEMPTS,
                    schema_name,
                    wait,
                )
                time.sleep(wait)
                continue
            logger.error(
                f"Unexpected error on attempt {attempt + 1}/{RETRY_MAX_ATTEMPTS} for {schema_name}: "
                f"{type(e).__name__}: {e}",
                exc_info=True,
            )
            raise

        if result is None:
            logger.warning(
                "LLM returned None for %s on attempt %d/%d — retrying.",
                schema_name,
                attempt + 1,
                RETRY_MAX_ATTEMPTS,
            )
            if attempt < RETRY_MAX_ATTEMPTS - 1:
                wait = 2 ** (attempt + 1) + random.uniform(0, 1)
                time.sleep(wait)
            continue
        if isinstance(result, schema):
            return result
        return schema.model_validate(result)


def _lost_reply(error: StructuredOutputError, schema_name: str) -> None:
    """Deal with a reply that arrived but did not validate, or never came as JSON.

    Inside a :func:`structured_output_run` it is counted and raised, so the work
    stops before it writes a half-finished result. Anywhere else the caller is
    given ``None`` (by the caller of this function), as it always was for a
    failed call, and carries on.
    """
    logger.error("Structured output failed for %s: %s", schema_name, error)
    run = _current_run.get()
    if run is not None:
        run.record()
        raise error


def _as_lost_reply(
    error: BaseException, schema: Type[BaseModel]
) -> StructuredOutputError | None:
    """*error* as a lost reply, when it is one: prompt-mode or native validation."""
    if isinstance(error, StructuredOutputError):
        return error
    if isinstance(error, ValidationError):
        name = getattr(schema, "__name__", str(schema))
        return StructuredOutputError(f"{name}: {_validation_summary(error, schema)}")
    return None


def invoke_with_structured_output(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    schema: Type[T],
) -> T | None:
    """Safe wrapper that returns None on failure.

    A non-reasoning client that still fails after its retries is tried once more
    on the reasoning model. Reasoning clients are not retried on a second model.
    Inside a :func:`structured_output_run` (semantic compilation opens one), in
    either structured-output mode, a reply that does not validate, or that the
    server never returned as structured JSON, raises
    :class:`StructuredOutputError` instead of returning None, so the work stops
    rather than carry on with a result missing.
    """
    schema_name = getattr(schema, "__name__", str(schema))
    lost: StructuredOutputError | None = None
    result: T | None = None
    try:
        result = safe_invoke_with_structured_output(llm, messages, schema)
    except Exception as e:
        lost = _as_lost_reply(e, schema)
        fallback = _reasoning_fallback_client(llm)
        if fallback is not None:
            _log_non_reasoning_fallback(e, schema_name)
            try:
                result = safe_invoke_with_structured_output(fallback, messages, schema)
                lost = None
            except Exception as e2:
                # A reply from the first model was lost even when the second
                # could not be reached, so keep whichever loss there is.
                lost = _as_lost_reply(e2, schema) or lost
                logger.error(
                    "Reasoning LLM also failed for %s: %s: %s",
                    schema_name,
                    type(e2).__name__,
                    str(e2)[:120],
                )
        elif lost is None:
            logger.error(
                f"invoke_with_structured_output failed for {schema_name} after {RETRY_MAX_ATTEMPTS} attempts: "
                f"{type(e).__name__}: {e}",
                exc_info=True,
            )
    else:
        if result is None:
            # Every attempt came back empty: a server that ignores the
            # structured-output parameters does exactly this.
            lost = StructuredOutputError(
                f"{schema_name}: the model returned no structured reply"
            )
    if lost is not None:
        _lost_reply(lost, schema_name)
        return None
    return result


def safe_invoke_text_nr(prompt: str) -> str:
    """Free-text call on the non-reasoning LLM.

    ``safe_invoke_text`` retries, then falls back to the reasoning model for
    that single call when the non-reasoning endpoint stays down.
    """
    try:
        client = get_non_reasoning_llm_client()
    except Exception as exc:
        _log_non_reasoning_fallback(exc)
        client = _get_reasoning_fallback_client()
    return safe_invoke_text(client, prompt)


def safe_invoke_structured_nr(
    messages: list[BaseMessage],
    schema: Type[T],
) -> T | None:
    """Structured call on the non-reasoning LLM.

    ``invoke_with_structured_output`` retries, then falls back to the reasoning
    model for that single call. Returns ``None`` when both models fail.
    """
    try:
        client = get_non_reasoning_llm_client()
    except Exception as exc:
        schema_name = getattr(schema, "__name__", str(schema))
        _log_non_reasoning_fallback(exc, schema_name)
        try:
            client = _get_reasoning_fallback_client()
        except Exception as fallback_exc:
            logger.error(
                "Reasoning LLM also failed for %s: %s: %s",
                schema_name,
                type(fallback_exc).__name__,
                str(fallback_exc)[:120],
            )
            return None
    return invoke_with_structured_output(client, messages, schema)
