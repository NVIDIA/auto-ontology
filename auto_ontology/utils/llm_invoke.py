# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM client construction and structured-output invocation wrappers."""

import contextlib
import contextvars
import logging
import os
import random
import threading
import time
import uuid
import weakref
from typing import Any, Callable, Iterator, Type, TypeVar

import requests as _requests
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from auto_ontology.utils.model_config import resolve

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

_LLM_OBSERVER: contextvars.ContextVar[Callable[[dict[str, Any]], None] | None] = (
    contextvars.ContextVar("_LLM_OBSERVER", default=None)
)
_LLM_STAGE: contextvars.ContextVar[tuple[str, str | None]] = contextvars.ContextVar(
    "_LLM_STAGE", default=("llm", None)
)


@contextlib.contextmanager
def observe_llm_calls(
    callback: Callable[[dict[str, Any]], None] | None,
) -> Iterator[None]:
    """Subscribe to ``llm_log`` start/end/error events on the current context."""
    token = _LLM_OBSERVER.set(callback)
    try:
        yield
    finally:
        _LLM_OBSERVER.reset(token)


@contextlib.contextmanager
def llm_stage(stage: str, action: str | None = None) -> Iterator[None]:
    """Label LLM calls inside this block with a logical *stage* and *action*."""
    token = _LLM_STAGE.set((stage, action))
    try:
        yield
    finally:
        _LLM_STAGE.reset(token)


def _llm_model_label(llm: object) -> str | None:
    """Best-effort model name across ``BaseChatModel`` and ``.bind()`` wrappers."""
    current = llm
    for _ in range(_MAX_BINDING_DEPTH):
        for attr in ("model_name", "model"):
            val = getattr(current, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
        bound = getattr(current, "bound", None)
        if bound is None or isinstance(bound, (str, bytes, int, float, bool)):
            break
        current = bound
    return None


def _current_stage_action(default_action: str) -> tuple[str, str]:
    stage, action = _LLM_STAGE.get()
    return stage or "llm", action or default_action


def _client_error_detail(exc: BaseException) -> str:
    """Return a client-safe label for a failed LLM call.

    ``llm_log`` events reach the chat UI, so they carry only the exception
    type: provider messages can include gateway hosts, request IDs or key
    fragments. The full exception is raised to the caller and logged there.
    """
    return f"{type(exc).__name__}: LLM call failed"


def _emit_llm_event(
    *,
    call_id: str,
    phase: str,
    stage: str,
    action: str,
    model: str | None = None,
    schema_name: str | None = None,
    detail: str | None = None,
    duration_ms: int | None = None,
) -> None:
    observer = _LLM_OBSERVER.get()
    if observer is None:
        return
    try:
        observer(
            {
                "type": "llm_log",
                "id": call_id,
                "phase": phase,
                "stage": stage,
                "action": action,
                "model": model,
                "schema": schema_name,
                "detail": detail,
                "duration_ms": duration_ms,
                "timestamp": time.time(),
            }
        )
    except Exception:  # noqa: BLE001 — telemetry must never abort LLM execution
        logger.debug("LLM observer callback failed", exc_info=True)


# Main (reasoning) model triplet. Each field falls back to DEFAULT_MODELS_<field>
# (and the API key additionally to the legacy NVIDIA_API_KEY) when unset.
_BASE_URL = resolve("REASONING", "ENDPOINT")
_MODEL_NAME = resolve("REASONING", "MODEL")
_API_KEY = resolve("REASONING", "API_KEY")

# Non-reasoning model. Kept fully separate (key/endpoint/model) so it can point at
# a different endpoint than the main model (e.g. inference vs integrate API). Each
# field falls back to DEFAULT_MODELS_<field> when unset.
_NON_REASONING_BASE_URL = resolve("NON_REASONING", "ENDPOINT")
_NON_REASONING_MODEL_NAME = resolve("NON_REASONING", "MODEL")
_NON_REASONING_API_KEY = resolve("NON_REASONING", "API_KEY")


def _llm_client_override() -> str:
    """The ``LLM_CLIENT`` setting, lower-cased; empty when unset."""
    return os.environ.get("LLM_CLIENT", "").strip().lower()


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
    ``ChatNVIDIA``, unless ``LLM_CLIENT=openai`` routes every model through
    ``ChatOpenAI``: for OpenAI-compatible servers such as vLLM, whose model
    names carry no such prefix. ``LLM_REASONING_EFFORT`` (e.g. ``none``) is
    passed to ``ChatOpenAI`` when set, to turn off reasoning tokens on hybrid
    reasoning models.
    """
    openai_family = model.startswith(("openai/", "azure/", "aws/"))
    use_nvidia = not openai_family and _llm_client_override() != "openai"
    if not use_nvidia:
        from langchain_openai import ChatOpenAI

        kwargs: dict = {
            "model": model,
            "api_key": api_key,
            "base_url": base_url,
            "max_tokens": max_tokens,
            "timeout": LLM_INVOKE_TIMEOUT_S,
            "max_retries": 0,
        }
        if not openai_family:
            # gpt-5.x/o-series reject an explicit temperature; other
            # OpenAI-compatible servers honour it.
            kwargs["temperature"] = temperature
        reasoning_effort = os.environ.get("LLM_REASONING_EFFORT", "").strip()
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        return ChatOpenAI(**kwargs)

    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    client = ChatNVIDIA(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        # ChatNVIDIA's client passes its own timeout (default 60 s) on every
        # request, which takes precedence over _TimeoutSession's default below.
        timeout=LLM_INVOKE_TIMEOUT_S,
    )
    client._client.get_session_fn = lambda: _TimeoutSession(LLM_INVOKE_TIMEOUT_S)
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
    if not _API_KEY:
        raise EnvironmentError("REASONING_API_KEY is not set")

    return _build_client(
        model=model or _MODEL_NAME,
        api_key=_API_KEY,
        base_url=_BASE_URL,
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
    if not _NON_REASONING_API_KEY:
        raise EnvironmentError("NON_REASONING_API_KEY is not set")

    client = _build_client(
        model=model or _NON_REASONING_MODEL_NAME,
        api_key=_NON_REASONING_API_KEY,
        base_url=_NON_REASONING_BASE_URL,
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


def _is_hosted_chat_nvidia(llm: object) -> bool:
    """Whether *llm* is a ``ChatNVIDIA`` client for the hosted NVIDIA API,
    including a ``.bind()`` wrapper.

    Self-hosted NIMs are left to ``with_structured_output``, whose format
    negotiation can fall back to ``response_format`` where ``guided_json`` is
    not supported.
    """
    try:
        from langchain_nvidia_ai_endpoints import ChatNVIDIA
    except ImportError:
        return False
    current = llm
    for _ in range(_MAX_BINDING_DEPTH):
        if isinstance(current, ChatNVIDIA):
            return bool(getattr(current._client, "is_hosted", False))
        bound = getattr(current, "bound", None)
        if bound is None or isinstance(bound, (str, bytes, int, float, bool)):
            return False
        current = bound
    return False


def _response_text(response: object) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "".join(
            part if isinstance(part, str) else str(part.get("text", ""))
            for part in content
            if isinstance(part, (str, dict))
        )
    return content if isinstance(content, str) else str(content)


def _invoke_guided_json(
    llm: BaseChatModel, messages: list[BaseMessage], schema: Type[T]
) -> T | None:
    """Structured call for ``ChatNVIDIA`` with ``guided_json`` at the payload top level.

    ``ChatNVIDIA.with_structured_output`` (langchain-nvidia-ai-endpoints 1.4.3)
    tries OpenAI ``response_format``, then top-level ``guided_json``, then
    ``nvext.guided_json``, re-raising only the last failure. Against the hosted
    ``integrate.api.nvidia.com`` endpoint ``response_format`` comes back with
    empty content and ``nvext.guided_json`` is rejected with HTTP 400 ("unknown
    field `guided_json`"), so every failed attempt cost three requests and
    surfaced the misleading ``nvext`` 400. Top-level ``guided_json`` is the shape
    the endpoint accepts, and the one self-hosted NIMs are tried with first.

    Parsing here instead of in langchain's forgiving parser means a malformed
    answer raises ``ValidationError`` and reaches the self-correcting retry,
    rather than turning into ``None``. Empty content returns ``None``.

    Thinking is turned off: a hybrid-reasoning model otherwise spends its token
    budget and the request timeout reasoning before it writes any JSON, which
    comes back as empty content or a timeout.
    """
    response = llm.bind(
        guided_json=schema.model_json_schema(),
        chat_template_kwargs={"enable_thinking": False},
    ).invoke(messages)
    text = _response_text(response).strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0].strip()
    if not text:
        return None
    return schema.model_validate_json(text)


def _invoke_text_once(llm: BaseChatModel, prompt: str) -> str:
    observer = _LLM_OBSERVER.get()
    if observer is None:
        response = llm.invoke([HumanMessage(content=prompt)])
        content = getattr(response, "content", response)
        return content if isinstance(content, str) else str(content)

    stage, action = _current_stage_action("Generating text")
    model_label = _llm_model_label(llm)
    call_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    _emit_llm_event(
        call_id=call_id,
        phase="start",
        stage=stage,
        action=action,
        model=model_label,
    )
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
    except Exception as exc:
        _emit_llm_event(
            call_id=call_id,
            phase="error",
            stage=stage,
            action=action,
            model=model_label,
            detail=_client_error_detail(exc),
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        raise
    _emit_llm_event(
        call_id=call_id,
        phase="end",
        stage=stage,
        action=action,
        model=model_label,
        duration_ms=int((time.perf_counter() - started) * 1000),
    )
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
    stage, action = _current_stage_action("Generating text")
    model_label = _llm_model_label(llm)
    call_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    _emit_llm_event(
        call_id=call_id,
        phase="start",
        stage=stage,
        action=action,
        model=model_label,
    )
    try:
        for attempt in range(RETRY_MAX_ATTEMPTS):
            try:
                with _inflight_guard():
                    response = llm.invoke(messages)
                content = getattr(response, "content", response)
                _emit_llm_event(
                    call_id=call_id,
                    phase="end",
                    stage=stage,
                    action=action,
                    model=model_label,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )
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
    except Exception as exc:
        _emit_llm_event(
            call_id=call_id,
            phase="error",
            stage=stage,
            action=action,
            model=model_label,
            detail=_client_error_detail(exc),
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        raise


class LLMCallCancelled(Exception):
    """Raised by :func:`invoke_with_retry` when its ``cancelled`` event is set."""


def invoke_with_retry(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    *,
    max_attempts: int = RETRY_MAX_ATTEMPTS,
    base_wait: float = 2.0,
    max_wait: float = 60.0,
    cancelled: threading.Event | None = None,
):
    """``llm.invoke(messages)``, retried with exponential backoff on transient errors.

    For a caller whose call sits in the middle of a longer conversation, where
    giving up means losing everything said so far. The waits double from
    *base_wait* up to *max_wait*, which is how long a saturated or
    rate-limited endpoint needs; the shorter waits of the other helpers here
    do not outlast it. An error that is not transient is raised at once, and
    so is the last one once the attempts run out.

    With *cancelled*, no request is sent once the event is set: it is checked
    before every attempt, after waiting for an in-flight slot, and it cuts a
    backoff wait short. :class:`LLMCallCancelled` is raised instead. A request
    already sent is not recalled.
    """
    stage, action = _current_stage_action("Calling LLM")
    model_label = _llm_model_label(llm)
    call_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    _emit_llm_event(
        call_id=call_id,
        phase="start",
        stage=stage,
        action=action,
        model=model_label,
    )
    try:
        for attempt in range(max(max_attempts, 1)):
            try:
                with _inflight_guard():
                    if cancelled is not None and cancelled.is_set():
                        raise LLMCallCancelled()
                    response = llm.invoke(messages)
                tool_calls = getattr(response, "tool_calls", None) or []
                tool_names = [
                    str(c.get("name"))
                    for c in tool_calls
                    if isinstance(c, dict) and c.get("name")
                ]
                detail = f"-> {', '.join(tool_names)}" if tool_names else None
                _emit_llm_event(
                    call_id=call_id,
                    phase="end",
                    stage=stage,
                    action=action,
                    model=model_label,
                    detail=detail,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )
                return response
            except LLMCallCancelled:
                raise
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
                if cancelled is None:
                    time.sleep(wait)
                elif cancelled.wait(wait):
                    raise LLMCallCancelled() from e
        raise RuntimeError("invoke_with_retry exhausted its attempts")
    except Exception as exc:
        _emit_llm_event(
            call_id=call_id,
            phase="error",
            stage=stage,
            action=action,
            model=model_label,
            detail=_client_error_detail(exc),
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        raise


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


def safe_invoke_with_structured_output(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    schema: Type[T],
) -> T:
    """LLM structured call with retry."""
    current_messages = _ensure_non_system_message(messages.copy())
    schema_name = getattr(schema, "__name__", str(schema))
    structured_kwargs = _structured_output_kwargs(llm)
    guided_json = _is_hosted_chat_nvidia(llm)
    stage, action = _current_stage_action(f"Structured output ({schema_name})")
    model_label = _llm_model_label(llm)
    call_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    _emit_llm_event(
        call_id=call_id,
        phase="start",
        stage=stage,
        action=action,
        model=model_label,
        schema_name=schema_name,
    )

    try:
        for attempt in range(RETRY_MAX_ATTEMPTS):
            try:
                ordered = _system_messages_first(llm, current_messages)
                if guided_json:
                    with _inflight_guard():
                        result = _invoke_guided_json(llm, ordered, schema)
                else:
                    model_llm = llm.with_structured_output(schema, **structured_kwargs)
                    with _inflight_guard():
                        result = model_llm.invoke(ordered)
            except _requests.exceptions.ReadTimeout:
                logger.error(
                    "LLM invoke timed out after %ds on attempt %d/%d for %s",
                    LLM_INVOKE_TIMEOUT_S,
                    attempt + 1,
                    RETRY_MAX_ATTEMPTS,
                    schema_name,
                )
                if attempt < RETRY_MAX_ATTEMPTS - 1:
                    time.sleep(2 ** (attempt + 1) + random.uniform(0, 1))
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
            validated = (
                result if isinstance(result, schema) else schema.model_validate(result)
            )
            _emit_llm_event(
                call_id=call_id,
                phase="end",
                stage=stage,
                action=action,
                model=model_label,
                schema_name=schema_name,
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
            return validated
        _emit_llm_event(
            call_id=call_id,
            phase="error",
            stage=stage,
            action=action,
            model=model_label,
            schema_name=schema_name,
            detail="Empty structured response (None) after retries",
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        return None  # type: ignore[return-value]
    except Exception as exc:
        _emit_llm_event(
            call_id=call_id,
            phase="error",
            stage=stage,
            action=action,
            model=model_label,
            schema_name=schema_name,
            detail=_client_error_detail(exc),
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
        raise


def invoke_with_structured_output(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    schema: Type[T],
) -> T | None:
    """Safe wrapper that returns None on failure.

    A non-reasoning client that still fails after its retries is tried once more
    on the reasoning model. Reasoning clients are not retried on a second model.
    """
    schema_name = getattr(schema, "__name__", str(schema))
    try:
        return safe_invoke_with_structured_output(llm, messages, schema)
    except Exception as e:
        fallback = _reasoning_fallback_client(llm)
        if fallback is not None:
            _log_non_reasoning_fallback(e, schema_name)
            try:
                return safe_invoke_with_structured_output(fallback, messages, schema)
            except Exception as e2:
                logger.error(
                    "Reasoning LLM also failed for %s: %s: %s",
                    schema_name,
                    type(e2).__name__,
                    str(e2)[:120],
                )
                return None
        logger.error(
            f"invoke_with_structured_output failed for {schema_name} after {RETRY_MAX_ATTEMPTS} attempts: "
            f"{type(e).__name__}: {e}",
            exc_info=True,
        )
        return None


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
