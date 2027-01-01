# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM client construction and structured-output invocation wrappers."""

import contextlib
import logging
import os
import random
import re
import threading
import time
import weakref
from typing import Any, Callable, Iterator, Type, TypeVar
from urllib.parse import urlsplit

import requests as _requests
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableBinding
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


def _timeout_from_env() -> int:
    raw = os.environ.get("LLM_INVOKE_TIMEOUT_S", "120")
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(
            f"LLM_INVOKE_TIMEOUT_S must be a whole number of seconds, got {raw!r}"
        ) from None
    if value <= 0:
        raise ValueError(f"LLM_INVOKE_TIMEOUT_S must be positive, got {raw!r}")
    return value


LLM_INVOKE_TIMEOUT_S = _timeout_from_env()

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
    # The most restrictive bound wins, and LLM_MAX_INFLIGHT is one of them: a
    # block may tighten the process-wide bound but never loosen it, or a
    # deployment that set LLM_MAX_INFLIGHT=1 to stay under a rate limit would
    # get the compilation default instead. Only one semaphore is ever
    # acquired, so nested blocks cannot deadlock against each other.
    bounds = list(_ACTIVE)
    if _ENV_INFLIGHT is not None:
        bounds.append((LLM_MAX_INFLIGHT, _ENV_INFLIGHT))
    _INFLIGHT = min(bounds, key=lambda entry: entry[0])[1] if bounds else None


@contextlib.contextmanager
def limit_inflight(max_inflight: int) -> Iterator[None]:
    """Bound concurrent LLM invokes to *max_inflight* for the duration of the block.

    For call paths whose own parallelism multiplies -- semantic compilation runs
    tables in parallel and fans out again within each -- where the resulting
    request rate can exceed what the endpoint will serve and come back as 503.

    The bound is process-wide, because the fan-out it exists to limit spans
    worker threads the caller does not own. While several blocks overlap the
    most restrictive one applies, in any nesting or interleaving; once the last
    one exits the process returns to ``LLM_MAX_INFLIGHT``. A block never
    loosens ``LLM_MAX_INFLIGHT``: when that is set and lower, it still applies.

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
    # A reverse proxy in front of a self-hosted model answers 502 while the
    # model server restarts or reloads. The SDK puts the status in brackets,
    # so "[502]" does not match a 502 that is only part of the message text.
    "[502]",
    "Bad Gateway",
    # The same proxy answers 504 when the model is too slow to reply. A proxy's
    # own HTML page may carry only the phrase, and nginx hyphenates it.
    "[504]",
    "Gateway Timeout",
    "Gateway Time-out",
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


def _chat_base_url(endpoint: str) -> str:
    """*endpoint* without a trailing ``/chat/completions``, which both clients append."""
    return endpoint.rstrip("/").removesuffix("/chat/completions")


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
    ``ChatNVIDIA``.
    """
    base_url = _chat_base_url(base_url)
    if model.startswith(("openai/", "azure/", "aws/")):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=api_key,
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


class _ThinkingSupport:
    """Only the first structured request for an endpoint needs to probe."""

    def __init__(self) -> None:
        self.supported: bool | None = None
        self.lock = threading.Lock()


_THINKING_SUPPORT: dict[tuple[str, str], _ThinkingSupport] = {}
_THINKING_LOCK = threading.Lock()


def _rejects_thinking(exc: Exception) -> bool:
    """Only a rejection of this extension may change later requests."""
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    # ChatNVIDIA renders the HTTP status into a plain Exception.
    if status is None and (match := re.match(r"^\[(400|422)\]", str(exc))):
        status = int(match[1])
    if status not in (400, 422):
        return False
    message = str(getattr(exc, "body", None) or getattr(response, "text", None) or exc)
    # Validation errors can echo the entire request under 'input'. An unrelated
    # parameter must not disable the switch for every caller of this model.
    message = re.split(r"""["']input["']\s*:""", message, maxsplit=1)[0]
    if not re.search(r"\b(chat_template_kwargs|enable_thinking)\b", message, re.I):
        return False
    return bool(
        re.search(
            r"unknown|unrecognized|unsupported|unexpected|extra_forbidden|not (?:allowed|permitted|supported)",
            message,
            re.I,
        )
    )


def _with_thinking_off(
    endpoint: str, model: str, body: dict, send: Callable[[dict], Any]
) -> Any:
    """Try the real request with thinking off. Never replace an explicit choice."""
    template = body.get("chat_template_kwargs", {})
    if (
        not isinstance(template, dict)
        or "enable_thinking" in template
        or "thinking" in template
        or "thinking" in body
    ):
        return send(body)
    key = (endpoint.rstrip("/"), model)
    with _THINKING_LOCK:
        if key not in _THINKING_SUPPORT:
            _THINKING_SUPPORT[key] = _ThinkingSupport()
        support = _THINKING_SUPPORT[key]

    def attempt() -> Any:
        try:
            answer = send(
                {
                    **body,
                    "chat_template_kwargs": {**template, "enable_thinking": False},
                }
            )
        except Exception as exc:
            if not _rejects_thinking(exc):
                raise
            with _THINKING_LOCK:
                warn = support.supported is not False
                support.supported = False
            if warn:
                logger.warning(
                    "Endpoint %s rejected chat_template_kwargs for model %s. "
                    "Structured calls will omit the automatic thinking switch.",
                    urlsplit(endpoint).netloc.rsplit("@", 1)[-1],
                    model,
                )
            return send(body)
        if support.supported is None:
            support.supported = True
        return answer

    if support.supported is None:
        with support.lock:
            if support.supported is None:
                return attempt()
    return attempt() if support.supported else send(body)


def _structured_nvidia(llm: BaseChatModel) -> BaseChatModel:
    """Retry the same NVIDIA payload before the SDK tries a different format."""
    from langchain_nvidia_ai_endpoints import ChatNVIDIA

    if isinstance(llm, RunnableBinding):
        return llm.model_copy(update={"bound": _structured_nvidia(llm.bound)})
    if not isinstance(llm, ChatNVIDIA) or _is_claude(llm):
        return llm
    transport = llm._client

    def get_req(payload: dict, **kwargs: Any) -> Any:
        return _with_thinking_off(
            transport.base_url,
            payload["model"],
            payload,
            lambda body: transport.get_req(payload=body, **kwargs),
        )

    # The SDK catches every exception inside with_structured_output. Scope the
    # transport hook to this invocation so other uses of the client are untouched.
    structured = llm.model_copy()
    structured._client = transport.model_copy(update={"get_req": get_req})
    return structured


def _invoke_structured_once(
    llm: BaseChatModel, messages: list[BaseMessage], schema: Type[T]
) -> T | None:
    from langchain_openai import ChatOpenAI

    if _is_hosted_chat_nvidia(llm):
        return _invoke_guided_json(llm, messages, schema)
    runnable = llm.with_structured_output(schema, **_structured_output_kwargs(llm))
    # with_structured_output is delegated to the underlying model. Forward
    # any call options that were bound on the wrapper.
    options = dict(llm.kwargs) if isinstance(llm, RunnableBinding) else {}
    client = llm.bound if isinstance(llm, RunnableBinding) else llm
    if isinstance(client, ChatOpenAI) and not _is_claude(client):
        body = {**(client.extra_body or {}), **(options.pop("extra_body", None) or {})}
        return _with_thinking_off(
            str(client.root_client.base_url),
            options.get("model", client.model_name),
            body,
            lambda body: runnable.invoke(messages, **options, extra_body=body),
        )
    return runnable.invoke(messages, **options)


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

    Thinking defaults to off: a hybrid-reasoning model otherwise spends its token
    budget and the request timeout reasoning before it writes any JSON, which
    comes back as empty content or a timeout.
    """
    response = llm.bind(guided_json=schema.model_json_schema()).invoke(messages)
    text = _response_text(response).strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0].strip()
    if not text:
        return None
    return schema.model_validate_json(text)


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


def safe_invoke_with_structured_output(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    schema: Type[T],
) -> T:
    """LLM structured call with retry."""
    current_messages = _ensure_non_system_message(messages.copy())
    schema_name = getattr(schema, "__name__", str(schema))
    llm = _structured_nvidia(llm)

    for attempt in range(RETRY_MAX_ATTEMPTS):
        try:
            ordered = _system_messages_first(llm, current_messages)
            with _inflight_guard():
                result = _invoke_structured_once(llm, ordered, schema)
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
            f"invoke_with_structured_output failed for {schema_name}: "
            f"{type(e).__name__}: {e}",
            exc_info=True,
        )
        return None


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
