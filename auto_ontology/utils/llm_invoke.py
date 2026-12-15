# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM client construction and structured-output invocation wrappers."""

import contextlib
import hashlib
import logging
import os
import random
import re
import threading
import time
import weakref
from urllib.parse import urlsplit
from typing import Iterator, Type, TypeVar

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
    "Too Many Requests",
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


# Standalone status codes only: a bare substring match would read the
# "429" inside a request identifier such as "request_id=req-429abc" as a
# rate limit and block the unforced fallback for a genuine refusal, and
# even \b matches a hyphen-delimited identifier segment
# ("req-429-abc", a UUID segment). Excluding word characters and hyphens
# on both sides keeps real statuses ("429 Too Many Requests",
# "Error code: 429", a bare "429") while ignoring identifier segments.
_OVERLOAD_STATUS_RE = re.compile(r"(?<![\w-])(?:429|503)(?![\w-])")


def _error_status(e: Exception) -> int | None:
    """HTTP status carried by *e*, when the provider exposes one."""
    for holder in (e, getattr(e, "response", None)):
        for attr in ("status_code", "status"):
            value = getattr(holder, attr, None)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return None


def _is_retryable(e: Exception) -> bool:
    """Whether *e* signals a transient, retryable server condition."""
    status = _error_status(e)
    return (
        status in (429, 503)
        # A standalone 429/503 in the message is only a status signal when
        # the exception carries no status of its own: a 400 whose diagnostic
        # body mentions 429 in unrelated metadata is still a 400.
        or (status is None and bool(_OVERLOAD_STATUS_RE.search(str(e))))
        or any(tok in str(e) for tok in _RETRYABLE_TOKENS)
        or type(e).__name__ in _RETRYABLE_EXCEPTION_TYPES
    )


# The overload subset of the retryable signals: the endpoint is asking
# callers to slow down, so the next request must wait for backoff rather
# than go out at once on some other path.
_OVERLOAD_TOKENS = (
    "Too Many Requests",
    "ResourceExhausted",
    "Service Unavailable",
)
_OVERLOAD_EXCEPTION_TYPES = frozenset({"RateLimitError", "ServiceUnavailableError"})


def _is_overload(e: Exception) -> bool:
    """Whether *e* signals rate limiting / service unavailability.

    A status carried by the exception is authoritative: a 400 with an
    explicit tool-choice conflict whose diagnostic body contains a
    standalone 429/503 in unrelated metadata is a refusal, not overload,
    and must still get the unforced fallback. Message text and type name
    are only consulted when no status is exposed.
    """
    status = _error_status(e)
    if status is not None:
        return status in (429, 503)
    return (
        bool(_OVERLOAD_STATUS_RE.search(str(e)))
        or any(tok in str(e) for tok in _OVERLOAD_TOKENS)
        or type(e).__name__ in _OVERLOAD_EXCEPTION_TYPES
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


# Endpoints that have refused a forced ``tool_choice``, learned at runtime by
# ``safe_invoke_with_structured_output``. Keyed by a hash of the base URL
# (see ``_refused_endpoint_key``); process-wide because the refusal is a
# property of the gateway, not of one client or call.
_TOOL_CHOICE_REFUSED_ENDPOINTS: set[str] = set()
_TOOL_CHOICE_REFUSED_LOCK = threading.Lock()


def _endpoint_key(llm: BaseChatModel) -> str:
    """Identity of the endpoint serving *llm*, for per-endpoint learning.

    The base URL is the identity: the same Claude model can sit behind a
    gateway that accepts a forced tool choice and one that refuses it.
    Clients name that URL differently (``ChatOpenAI`` exposes
    ``openai_api_base``, ``ChatNVIDIA`` ``base_url``), and a ``.bind()``
    wrapper hides it behind ``bound``, so all of those are checked. When no
    URL is exposed, fall back to the model name for this call only; that
    key is never remembered process-wide, since it would share the lesson
    across gateways for that model.
    """
    current: object = llm
    for _ in range(_MAX_BINDING_DEPTH):
        for holder in (current, getattr(current, "_client", None)):
            if holder is None:
                continue
            for attr in ("base_url", "openai_api_base", "api_base"):
                value = getattr(holder, attr, None)
                if isinstance(value, str) and value:
                    return value.rstrip("/")
        bound = getattr(current, "bound", None)
        if bound is None or isinstance(bound, (str, bytes, int, float, bool)):
            break
        current = bound
    model = str(getattr(llm, "model_name", "") or getattr(llm, "model", "") or "")
    return f"model:{model}"


def _refused_endpoint_key(llm: BaseChatModel) -> str | None:
    """Storage key for *llm*'s endpoint in the refused set, or ``None``.

    The endpoint key is the configured base URL, which can embed
    credentials or tokens in its user information, path, or query. The
    refused set is process-wide with no eviction, so it stores only a
    SHA-256 hash of that URL: identity is preserved (distinct paths on
    one host stay distinct) without retaining the credential-bearing
    value beyond the client's own lifetime. A model-only key (no URL
    exposed) yields ``None``: it cannot tell gateways apart.
    """
    key = _endpoint_key(llm)
    if key.startswith("model:"):
        return None
    return hashlib.sha256(key.encode()).hexdigest()


def _tool_choice_refused(llm: BaseChatModel) -> bool:
    """Whether *llm*'s endpoint is known to refuse a forced tool choice."""
    key = _refused_endpoint_key(llm)
    if key is None:
        return False
    with _TOOL_CHOICE_REFUSED_LOCK:
        return key in _TOOL_CHOICE_REFUSED_ENDPOINTS


def _remember_tool_choice_refusal(llm: BaseChatModel) -> None:
    """Record that *llm*'s endpoint refuses a forced tool choice.

    Only called once an unforced retry has succeeded, so a stray matching
    error cannot suppress forcing for later calls.
    """
    key = _refused_endpoint_key(llm)
    if key is None:
        return
    with _TOOL_CHOICE_REFUSED_LOCK:
        _TOOL_CHOICE_REFUSED_ENDPOINTS.add(key)


def _endpoint_label(llm: BaseChatModel) -> str:
    """Log-safe name for *llm*'s endpoint: scheme and host only.

    The endpoint key is the configured base URL, which can embed
    credentials or tokens in its user information, path, or query; none
    of those belong in a log line.
    """
    key = _endpoint_key(llm)
    if key.startswith("model:"):
        return key
    parts = urlsplit(key)
    if parts.hostname:
        port = f":{parts.port}" if parts.port else ""
        return f"{parts.scheme}://{parts.hostname}{port}"
    return "the configured endpoint"


def _is_tool_choice_refusal(e: Exception) -> bool:
    """Whether *e* explicitly rejects a forced ``tool_choice``.

    Covers both spellings in the Bedrock-behind-LiteLLM conflict::

        The additional field tool_choice/type conflicts with the existing field
        toolConfig.toolChoice.tool. Remove tool_choice/type and try again.

    A mere mention is not enough: an unrelated error (say an
    ``InternalServerError``) that happens to name the field must follow the
    normal retryable/backoff accounting, not trigger an immediate unforced
    resend -- possibly an extra dispatch after inference already ran, and
    even past the final counted attempt. Only the explicit conflict/remove
    phrasing overrides a retryable signal, since the gateway can wrap that
    rejection in one.
    """
    text = str(e).lower()
    if "tool_choice" not in text and "toolchoice" not in text:
        return False
    if "conflicts with" in text or "remove tool_choice" in text:
        return True
    explicit = any(
        marker in text
        for marker in (
            "not supported",
            "unsupported",
            "not permitted",
            "not allowed",
            "rejected",
            "refused",
            "invalid",
        )
    )
    if not explicit:
        return False
    # An explicit 400 rejection is a refusal even when a provider-name
    # heuristic ("litellm") makes _is_retryable match: retrying the same
    # forced request cannot succeed, so the unforced fallback must run.
    if (
        _error_status(e) == 400
        or type(e).__name__
        in (
            "BadRequestError",
            "InvalidRequestError",
        )
        or "badrequesterror" in text
    ):
        return True
    return not _is_retryable(e)


def _structured_output_kwargs(llm: BaseChatModel) -> dict:
    """Pick the ``with_structured_output`` method for *llm*.

    Anthropic/Claude models served through the OpenAI-compatible gateway (e.g.
    ``aws/anthropic/bedrock-claude-opus-4-8``) reject the default json_schema /
    ``response_format`` path ("output_config.format: Extra inputs are not
    permitted"), but they support tool calling — so use ``function_calling``
    for them. Everything else keeps langchain's default (json_schema for
    OpenAI), which is preferred where supported.

    For Claude the tool is forced by default: returning no ``tool_choice``
    lets langchain name the tool as the choice, so the model cannot answer
    in prose instead of calling it (an unforced Claude sometimes does, and
    the structured call comes back ``None``).

    Some endpoints refuse any forced choice. Bedrock behind LiteLLM rejects
    the request when one is present, because the gateway both maps it into
    ``toolConfig.toolChoice`` and forwards the original ``tool_choice.type``
    (see ``_is_tool_choice_refusal``). Rather than assuming every gateway
    does that, ``safe_invoke_with_structured_output`` learns which endpoints
    refuse: for those, ``tool_choice=None`` suppresses the choice langchain
    would otherwise set, and a prose (``None``) answer retries with a
    reminder to reply only by calling the tool.
    """
    if not _is_claude(llm):
        return {}
    if _tool_choice_refused(llm):
        return {"method": "function_calling", "tool_choice": None}
    return {"method": "function_calling"}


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


def _schema_tool_name(schema: Type[T]) -> str:
    """Name langchain registers for *schema*'s tool.

    That is the JSON-schema title, which a schema may set via
    ``model_config`` to something other than its class name; a reminder
    naming the class would then name a tool the model cannot call.
    """
    try:
        title = schema.model_json_schema().get("title")
    except Exception:
        logger.warning(
            "Could not read the JSON-schema title for %s; "
            "falling back to the class name for the tool reminder",
            getattr(schema, "__name__", schema),
            exc_info=True,
        )
        title = None
    return title or getattr(schema, "__name__", str(schema))


def safe_invoke_with_structured_output(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    schema: Type[T],
) -> T:
    """LLM structured call with retry."""
    current_messages = _ensure_non_system_message(messages.copy())
    schema_name = getattr(schema, "__name__", str(schema))
    tool_name = _schema_tool_name(schema)
    guided_json = _is_hosted_chat_nvidia(llm)
    # Set once the prose-answer reminder has been appended, so retries add
    # it a single time instead of stacking copies.
    tool_reminder_sent = False
    # Set when this call's forced attempt was refused; the endpoint is
    # remembered process-wide only once an unforced retry succeeds.
    tool_choice_refused_here = False

    attempt = 0
    while attempt < RETRY_MAX_ATTEMPTS:
        # Recomputed per attempt: learning that this endpoint refuses a
        # forced tool choice changes the kwargs for the retry. That retry
        # does not consume an attempt (see the refusal branch below), which
        # is why this is a while loop with a manual counter.
        structured_kwargs = (
            {"method": "function_calling", "tool_choice": None}
            if tool_choice_refused_here
            else _structured_output_kwargs(llm)
        )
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
                wait = 2 ** (attempt + 1) + random.uniform(0, 1)
                time.sleep(wait)
                attempt += 1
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
                    if tool_reminder_sent:
                        # The reset dropped the prose-answer reminder; the
                        # endpoint still needs it on the remaining attempt.
                        current_messages.append(
                            SystemMessage(
                                content=(
                                    f"Reply only by calling the {tool_name} tool. "
                                    "Do not answer in prose."
                                )
                            )
                        )
                attempt += 1
                continue
            else:
                logger.error(
                    f"Validation failed after {RETRY_MAX_ATTEMPTS} attempts for {schema_name}"
                )
                raise
        except Exception as e:
            if (
                not guided_json
                and structured_kwargs.get("method") == "function_calling"
                and "tool_choice" not in structured_kwargs
                and _is_tool_choice_refusal(e)
                and not _is_overload(e)
            ):
                # This endpoint refuses a forced tool choice (the
                # Bedrock-behind-LiteLLM conflict). Retry at
                # once unforced without consuming an attempt. Checked
                # before the retryable branch: the gateway error can also
                # carry a retryable token, and retrying it forced would
                # just hit the same conflict. The next pass is unforced,
                # so this branch cannot fire twice for one endpoint.
                # Guided JSON never sends a tool choice, so an error
                # naming one on that transport proves nothing here.
                # An overload error naming tool_choice is not a refusal:
                # it falls through to the backoff retry below, so the
                # fallback never sends an extra request at once while
                # the gateway is asking callers to slow down.
                tool_choice_refused_here = True
                logger.warning(
                    "Endpoint %s refused a forced tool_choice for %s — "
                    "retrying unforced",
                    _endpoint_label(llm),
                    schema_name,
                )
                continue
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
                attempt += 1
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
            if (
                not guided_json
                and structured_kwargs.get("tool_choice", "forced") is None
                and not tool_reminder_sent
                and attempt < RETRY_MAX_ATTEMPTS - 1
            ):
                # Unforced endpoint (it refuses a forced choice) and the
                # model answered in prose instead of calling the tool.
                # Guided JSON supplies no tool to call, so its empty
                # answer retries without the reminder even when the
                # function-calling kwargs computed for this endpoint
                # are unforced.
                # Retrying the identical request tends to repeat that, so
                # add one reminder naming the tool. _system_messages_first
                # moves it ahead of the conversation for Claude.
                tool_reminder_sent = True
                current_messages.append(
                    SystemMessage(
                        content=(
                            f"Reply only by calling the {tool_name} tool. "
                            "Do not answer in prose."
                        )
                    )
                )
            if attempt < RETRY_MAX_ATTEMPTS - 1:
                wait = 2 ** (attempt + 1) + random.uniform(0, 1)
                time.sleep(wait)
            attempt += 1
            continue
        if isinstance(result, schema):
            if tool_choice_refused_here:
                _remember_tool_choice_refusal(llm)
            return result
        validated = schema.model_validate(result)
        if tool_choice_refused_here:
            _remember_tool_choice_refusal(llm)
        return validated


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
