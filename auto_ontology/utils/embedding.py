# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Text embedding against the configured NIM / inference-api endpoint.

Both endpoints speak the OpenAI ``/embeddings`` API, plus three NVIDIA fields
sent through ``extra_body``. ``input_type`` is the one that matters: NVIDIA's
embedding models are asymmetric, so a stored row must be embedded as a
``passage`` and a search string as a ``query``. Mixing them up raises no error
-- it just makes every search worse.

Some deployments ignore ``input_type`` (see ``_TEXT_PREFIXED_MODELS``); for
those the type is written into the text as a ``query: `` / ``passage: ``
prefix, the instruction the model was trained with.

Ingest and query MUST use the same model; a mismatch produces garbage results
or a dimension error from pgvector.
"""

from __future__ import annotations

import itertools
import logging
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal

import httpx
from openai import APIStatusError, Omit, OpenAI

from auto_ontology.utils.model_config import provider, resolve
from auto_ontology.vdb.records import write_embedded_rows

if TYPE_CHECKING:
    import pandas as pd

    from auto_ontology.vdb.postgres import PostgresVDB

logger = logging.getLogger(__name__)

InputType = Literal["passage", "query"]

# Model ids (matched as substrings) whose endpoint drops ``input_type`` and
# needs the prefix in the text instead. Without it every vector shares one
# dominant direction and similarity ranking is close to random; models that do
# honour ``input_type`` get slightly worse with the prefix added on top. Only
# the inference-api nvfp4 deployment drops it: the hosted
# ``nvidia/nemotron-3.5-embed-1b`` on build.nvidia.com honours ``input_type``.
_TEXT_PREFIXED_MODELS = ("nemotron-3.5-embed-1b-nvfp4",)

# Per-request retries inside the client, for 408/409/429/5xx and dropped
# connections. They back off for seconds; the chunk-level retry below is the
# slow one, for a rate limit that needs minutes to clear.
_REQUEST_RETRIES = 5

# Interactive writes (an edited column, a saved analysis) run inside a
# request handler, so a dead endpoint has to surface in about a minute: one
# 60s attempt and one retry for a transient blip, instead of the ingest-sized
# 600s and five retries.
_INTERACTIVE_TIMEOUT_S = 60.0
_INTERACTIVE_RETRIES = 1

# Retry policy for a chunk the endpoint refused. Delays are long on purpose:
# the failure being retried is a rate limit, and the quota needs wall-clock time
# to refill — an immediate retry just burns another attempt against a closed
# window. Measured recovery after saturating the endpoint was under 3 minutes,
# which 15s doubling to 120s covers across four attempts.
_RETRY_ATTEMPTS = 4
_RETRY_BASE_SECONDS = 15.0
_RETRY_MAX_SECONDS = 120.0

# Statuses an endpoint may give a single text it refuses -- a content screen's
# 422, an input it cannot take -- which fail the whole request carrying it. A
# chunk refused with one of these is split down to the texts at fault, so only
# their rows go unembedded. Past _MAX_REJECTED_PER_CHUNK such texts the chunk
# is failed whole: the endpoint is refusing the chunk, not a few texts.
_INPUT_REJECTED_STATUSES = (400, 413, 422)
_MAX_REJECTED_PER_CHUNK = 16
# Sent once before splitting, to tell a refused text from a request that is
# wrong whatever it carries (a bad field, say), which fails at once as before.
_PROBE_TEXT = "probe"

# Why a chunk came back unembedded, kept on the frame rather than on every row.
_ERROR_ATTR = "embed_error"
# Set when retrying cannot help: the request is wrong (bad key, unknown model,
# wrong path), not the endpoint busy.
_FATAL_ATTR = "embed_error_fatal"


@dataclass(frozen=True)
class EmbedParams:
    """Where and how to embed. The key is kept out of ``repr`` and so out of logs."""

    model_name: str
    embed_invoke_url: str
    api_key: str = field(default="", repr=False)
    embed_modality: str = "text"
    inference_batch_size: int = 32
    nim_http_max_concurrent: int = 32
    request_timeout_s: float = 600.0


#: Metadata key recording which model produced a row's vector.
EMBED_MODEL_KEY = "embed_model"


def stamp_embed_model(rows: "list[dict[str, Any]]", params: EmbedParams) -> None:
    """Record, on each row's metadata, the model that is about to embed it.

    Lets a later ingest tell a vector made by another model from one that is
    merely old. Every writer of catalog rows should call this; a row without the
    stamp is taken to be current, so an unstamped writer hides a model change.
    """
    for row in rows:
        row.setdefault("metadata", {})[EMBED_MODEL_KEY] = params.model_name


def get_embed_params() -> EmbedParams:
    """The embedding settings as the environment holds them *now*.

    Resolved per call, not once at import: a command run as ``python -m`` has this
    module imported (through its package) before it loads ``.env``, and settings
    captured by then would silently be the defaults -- a different model than the
    one configured, stamped onto every row it writes. Each field falls back to
    DEFAULT_MODELS_<field>.
    """
    return EmbedParams(
        embed_invoke_url=resolve("EMBED", "ENDPOINT"),
        model_name=resolve("EMBED", "MODEL"),
        api_key=resolve("EMBED", "API_KEY"),
    )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

# A keyless self-hosted NIM expects no Authorization header, and the client
# only sends none when the header is omitted per request.
_NO_AUTH = {"Authorization": Omit()}

_clients: dict[tuple[str, str], OpenAI] = {}
_clients_lock = threading.Lock()


def _base_url(endpoint: str) -> str:
    """*endpoint* without a trailing ``/embeddings``, which the client appends.

    Configs carry both forms -- the built-in defaults end at ``/v1``, older
    deployments spell out ``/v1/embeddings`` -- and both have to keep working.
    """
    url = endpoint.rstrip("/")
    return url.removesuffix("/embeddings")


def _new_client(params: EmbedParams, http_client: httpx.Client | None = None) -> OpenAI:
    return OpenAI(
        base_url=_base_url(params.embed_invoke_url),
        # The client refuses to start without a key; a keyless endpoint gets a
        # placeholder here and no header at all, see _NO_AUTH.
        api_key=params.api_key or "unused",
        max_retries=_REQUEST_RETRIES,
        http_client=http_client,
    )


def _client(params: EmbedParams) -> OpenAI:
    """One client per endpoint and key, so its connection pool is shared."""
    key = (_base_url(params.embed_invoke_url), params.api_key)
    with _clients_lock:
        client = _clients.get(key)
        if client is None:
            client = _clients[key] = _new_client(params)
        return client


def _text_prefix(model_name: str, input_type: InputType) -> str:
    if any(model in model_name for model in _TEXT_PREFIXED_MODELS):
        return f"{input_type}: "
    return ""


def _litellm_model_provider(model_name: str) -> str:
    """LiteLLM provider prefix from ``provider/model``, or empty if none."""
    provider_name, separator, _rest = model_name.partition("/")
    return provider_name.lower() if separator else ""


def _litellm_embed_task(model_name: str, input_type: InputType) -> dict[str, str]:
    """Provider-specific query/passage fields for a LiteLLM embedding call.

    Symmetric providers such as OpenAI reject or ignore these fields, so they
    are omitted. Asymmetric providers need the mapped task or retrieval quality
    drops without an error.
    """
    provider_name = _litellm_model_provider(model_name)
    lowered = model_name.lower()
    if provider_name in {"cohere", "cohere_chat"} or "cohere.embed" in lowered:
        return {
            "input_type": (
                "search_document" if input_type == "passage" else "search_query"
            )
        }
    if provider_name in {"nvidia_nim", "nvidia"}:
        return {"input_type": input_type}
    if provider_name in {"voyage", "voyage_ai"}:
        return {"input_type": "document" if input_type == "passage" else "query"}
    if provider_name in {"gemini", "vertex_ai"}:
        return {
            "task_type": (
                "RETRIEVAL_DOCUMENT" if input_type == "passage" else "RETRIEVAL_QUERY"
            )
        }
    return {}


def _vertex_uses_embed_content(model_name: str) -> bool:
    """Whether LiteLLM will send *model_name* through Vertex embedContent.

    Predict-style Vertex embedding models copy each input into
    ``instances[].content``, which must stay a string. Lookup failures keep
    that string path.
    """
    try:
        import litellm

        info = litellm.get_model_info(model=model_name, custom_llm_provider="vertex_ai")
        return bool(info.get("uses_embed_content", False))
    except Exception as exc:
        logger.warning(
            "LiteLLM model lookup failed for %s; using string embedding inputs: %s",
            model_name,
            exc,
        )
        return False


def _litellm_embed_input(
    model_name: str, texts: list[str]
) -> list[str] | list[dict[str, str]]:
    """LiteLLM embedding inputs for *texts*.

    Gemini treats a bare string such as ``files/README`` as a Files API
    reference and fetches that file instead of embedding the literal text.
    Explicit text blocks skip that lookup. Vertex uses the same embedContent
    path only when the model advertises ``uses_embed_content``; predict-style
    Vertex models and every other provider keep string inputs.
    """
    provider_name = _litellm_model_provider(model_name)
    use_text_blocks = provider_name == "gemini" or (
        provider_name == "vertex_ai" and _vertex_uses_embed_content(model_name)
    )
    if use_text_blocks:
        return [{"type": "text", "text": text} for text in texts]
    return texts


def _assign_batch_embeddings(
    data: list[Any],
    indices: tuple[int, ...],
    vectors: list[list[float] | None],
) -> None:
    """Write one batch of embedding results onto *vectors*.

    Exactly one vector per input. A missing one would leave a row unembedded,
    and a duplicate or out-of-range index would overwrite another row's vector
    or raise later; either way the caller could persist it without noticing.
    Reordered complete responses are valid.
    """
    returned = [
        item.get("index") if isinstance(item, dict) else getattr(item, "index", None)
        for item in data
    ]
    try:
        complete = sorted(returned) == list(range(len(indices)))
    except TypeError:
        complete = False
    if not complete:
        raise RuntimeError(
            f"Embedding endpoint returned {len(data)} vector(s) "
            f"for {len(indices)} input(s)."
        )
    for item in data:
        index = item.get("index") if isinstance(item, dict) else item.index
        vector = item.get("embedding") if isinstance(item, dict) else item.embedding
        vectors[indices[index]] = list(vector)


#: The start of an inline image. A multimodal endpoint reads one anywhere in a
#: text as an attached image, whatever ``modality`` says, and rejects the whole
#: request for a text that has two -- code that builds a data URI is enough.
#: Every text embedded here is rewritten, not just conversation turns, so a
#: stored vector is of the rewritten text and a query must be embedded here too.
#: Not anchored to a word start: the endpoint finds the prefix inside a word as
#: well (``metadata:image/...``), and breaking it there costs one space.
_INLINE_IMAGE = re.compile(r"data:(?=image/)", re.IGNORECASE)

#: A whole inline image: its base64 would fill the input as text, and
#: ``truncate="END"`` would cut the words after it -- often the question. Any
#: MIME parameters may come before ``;base64``, as in
#: ``data:image/png;charset=utf-8;base64,``.
_IMAGE_PAYLOAD = re.compile(
    r"data:image/[\w.+-]+(?:;[\w.+-]+=[^;,\s]*)*;base64,[A-Za-z0-9+/]{64,}={0,2}",
    re.IGNORECASE,
)


def _no_inline_images(text: str) -> str:
    """*text* with every inline image dropped and every inline-image prefix broken."""
    return _INLINE_IMAGE.sub("data: ", _IMAGE_PAYLOAD.sub("[image]", text))


def embed_texts(
    texts: list[str],
    params: EmbedParams,
    input_type: InputType,
    *,
    timeout: float | None = None,
    retries: int | None = None,
) -> list[list[float] | None]:
    """Embed *texts*, returning one vector per text in the same order.

    Blank texts are not sent and come back as ``None``. Raises the client's
    error when a request fails after its retries -- an
    :class:`openai.APIStatusError` carries the HTTP status in its message.
    *timeout* (seconds per request) and *retries* (per request) default to the
    ingest-sized ``params.request_timeout_s`` and ``_REQUEST_RETRIES``; a caller
    with its own retry loop passes ``retries=0`` so the two do not multiply.
    """
    stripped = [text.strip() if isinstance(text, str) else "" for text in texts]
    to_send = [i for i, text in enumerate(stripped) if text]
    vectors: list[list[float] | None] = [None] * len(texts)
    if not to_send:
        return vectors

    # LiteLLM handles native provider credentials and maps the common
    # embeddings request to OpenAI, Azure, Bedrock, Vertex, Gemini, Cohere,
    # NVIDIA and other supported providers. Keep the existing OpenAI client
    # path for the legacy NVIDIA/NIM-specific modality fields.
    if provider("EMBED") not in {"nvidia", "openai_compatible"}:
        import litellm

        retry_budget = _REQUEST_RETRIES if retries is None else retries
        task_kwargs = _litellm_embed_task(params.model_name, input_type)
        batches = list(itertools.batched(to_send, max(1, params.inference_batch_size)))

        def _embed_litellm_batch(indices: tuple[int, ...]) -> None:
            kwargs: dict[str, Any] = {
                "model": params.model_name,
                "input": _litellm_embed_input(
                    params.model_name,
                    [_no_inline_images(stripped[i]) for i in indices],
                ),
                "timeout": timeout or params.request_timeout_s,
                "max_retries": retry_budget,
                **task_kwargs,
            }
            if params.api_key:
                kwargs["api_key"] = params.api_key
            if params.embed_invoke_url:
                kwargs["api_base"] = _base_url(params.embed_invoke_url)
            response = litellm.embedding(**kwargs)
            data = (
                response.get("data", [])
                if isinstance(response, dict)
                else response.data
            )
            _assign_batch_embeddings(list(data), indices, vectors)

        if len(batches) == 1:
            _embed_litellm_batch(batches[0])
        else:
            workers = min(len(batches), max(1, params.nim_http_max_concurrent))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_embed_litellm_batch, batches))
        return vectors

    client = _client(params)
    if retries is not None:
        client = client.with_options(max_retries=retries)
    batches = list(itertools.batched(to_send, max(1, params.inference_batch_size)))
    prefix = _text_prefix(params.model_name, input_type)

    def _embed_batch(indices: tuple[int, ...]) -> None:
        response = client.embeddings.create(
            model=params.model_name,
            input=[prefix + _no_inline_images(stripped[i]) for i in indices],
            encoding_format="float",
            extra_body={
                "input_type": input_type,
                "truncate": "END",
                "modality": params.embed_modality,
            },
            timeout=timeout or params.request_timeout_s,
            extra_headers=None if params.api_key else _NO_AUTH,
        )
        returned = [item.index for item in response.data]
        if sorted(returned) != list(range(len(indices))):
            # Exactly one vector per input. A missing one would leave a row
            # unembedded, and a duplicate would overwrite another row's
            # vector; either way the caller would persist it without noticing.
            raise RuntimeError(
                f"Embedding endpoint returned {len(response.data)} vector(s) "
                f"for {len(indices)} input(s)."
            )
        for item in response.data:
            vectors[indices[item.index]] = list(item.embedding)

    if len(batches) == 1:
        _embed_batch(batches[0])
    else:
        workers = min(len(batches), max(1, params.nim_http_max_concurrent))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # list() so the first failed batch re-raises here.
            list(pool.map(_embed_batch, batches))
    return vectors


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def _is_fatal(exc: Exception) -> bool:
    """Whether *exc* says the request itself is wrong, so waiting cannot help.

    Any 4xx except 408 (timeout), 409 and 429 (rate limit): a bad key, an
    unknown model id, a wrong path. The client has already retried the rest.
    """
    return isinstance(exc, APIStatusError) and (
        400 <= exc.status_code < 500 and exc.status_code not in (408, 409, 429)
    )


def _rejects_input(exc: Exception) -> bool:
    """Whether *exc* may be the endpoint refusing one of the texts sent."""
    return (
        isinstance(exc, APIStatusError) and exc.status_code in _INPUT_REJECTED_STATUSES
    )


def _embed_around_rejected(
    texts: list[str], params: EmbedParams, refusal: Exception
) -> tuple[list[list[float] | None], dict[int, str]]:
    """Embed *texts*, whose request was refused with *refusal*, skipping the texts at fault.

    Splits the texts in halves, and refused halves again, down to the single
    texts the endpoint refuses. Returns the vectors (``None`` for a refused
    text) and why each refused text was refused, by index. Raises *refusal*
    when the endpoint refuses a one-word probe too, or more than
    ``_MAX_REJECTED_PER_CHUNK`` texts: then the request is wrong, not a text.
    Any other error is raised as is, for the caller's retry.
    """
    try:
        embed_texts([_PROBE_TEXT], params, "passage")
    except Exception as exc:
        if _rejects_input(exc):
            raise refusal from exc
        raise

    vectors: list[list[float] | None] = [None] * len(texts)
    refused: dict[int, str] = {}

    def _embed(indices: range) -> None:
        try:
            got = embed_texts([texts[i] for i in indices], params, "passage")
        except Exception as exc:
            if not _rejects_input(exc):
                raise
            if len(indices) == 1:
                refused[indices[0]] = f"{type(exc).__name__}: {exc}"
                if len(refused) > _MAX_REJECTED_PER_CHUNK:
                    raise refusal from exc
                return
            middle = len(indices) // 2
            _embed(indices[:middle])
            _embed(indices[middle:])
            return
        for index, vector in zip(indices, got):
            vectors[index] = vector

    middle = len(texts) // 2
    _embed(range(middle))
    _embed(range(middle, len(texts)))
    return vectors, refused


def _embed_frame(frame: "pd.DataFrame", params: EmbedParams) -> "pd.DataFrame":
    """Embed *frame*'s ``text`` column as passages into ``metadata["embedding"]``.

    Never raises. A failure leaves every row without an embedding and the
    reason in ``frame.attrs``, which is what lets the caller retry the chunk,
    log why it failed, and still write the chunks that worked. A text the
    endpoint refuses on its own loses only its own row, with a warning naming
    the row; the rest of the chunk is embedded.
    """
    out = frame.copy()
    # A fresh dict per row: the caller's row dicts are not ours to mutate.
    out["metadata"] = [
        dict(m) if isinstance(m, dict) else {}
        for m in out.get("metadata", [None] * len(out))
    ]
    texts = list(out.get("text", [""] * len(out)))
    refused: dict[int, str] = {}
    split_after: str | None = None
    try:
        try:
            vectors = embed_texts(texts, params, "passage")
        except Exception as exc:
            if len(texts) < 2 or not _rejects_input(exc):
                raise
            split_after = f"{type(exc).__name__}: {exc}"
            vectors, refused = _embed_around_rejected(texts, params, exc)
    except Exception as exc:
        out.attrs[_ERROR_ATTR] = f"{type(exc).__name__}: {exc}"
        out.attrs[_FATAL_ATTR] = _is_fatal(exc)
        return out
    for metadata, vector in zip(out["metadata"], vectors):
        if vector is not None:
            metadata["embedding"] = vector
    for index, reason in refused.items():
        logger.warning(
            "Embedding endpoint refused row %s; leaving it unembedded: %s",
            out["metadata"].iloc[index].get("id", f"#{index}"),
            reason,
        )
    if split_after is not None and not refused:
        # Split, but no text was refused on its own: every row is embedded,
        # at the cost of the extra requests. Say so, since it repeats on every
        # chunk the endpoint refuses this way.
        logger.warning(
            "Embedding endpoint refused a request for %d text(s) but none of the "
            "texts on its own; embedded them in smaller requests. Refusal: %s",
            len(texts),
            split_after,
        )
    if refused and all(vector is None for vector in vectors):
        # Every text sent was refused. A retry would send the same texts to be
        # refused again, so fail the chunk as a refused chunk failed before it
        # was split: at once, with the endpoint's reason.
        out.attrs[_ERROR_ATTR] = next(iter(refused.values()))
        out.attrs[_FATAL_ATTR] = True
    return out


def embed_chunk_size(params: EmbedParams) -> int:
    """Rows per embed call.

    One chunk is one full wave through the endpoint — ``batch_size`` texts per
    request times ``max_concurrent`` requests in flight — so the HTTP pool stays
    saturated while each chunk still finishes in seconds rather than minutes.
    That cadence is what the per-chunk log line, the streaming write and the
    retry all hang off: smaller chunks mean more frequent progress and less work
    lost to — or redone by — a mid-run failure, larger ones mean less pgvector
    round-tripping.
    """
    return max(1, params.inference_batch_size * params.nim_http_max_concurrent)


def _embedded_row_count(frame: "pd.DataFrame") -> int:
    """Rows in *frame* that came back with a non-empty embedding."""
    return sum(
        1
        for metadata in frame.get("metadata", [])
        if isinstance(metadata, dict) and metadata.get("embedding")
    )


def _failure_reason(frame: "pd.DataFrame | None") -> str:
    """The endpoint's error for a chunk that came back unembedded."""
    if frame is None or frame.empty:
        return "embed returned no rows"
    return (
        frame.attrs.get(_ERROR_ATTR) or "no embeddings returned and no error reported"
    )


def _embed_with_retry(
    embed: "Callable[[pd.DataFrame], pd.DataFrame | None]",
    part: "pd.DataFrame",
    *,
    label: str,
    attempts: int = _RETRY_ATTEMPTS,
    sleep: "Callable[[float], None]" = time.sleep,
) -> "pd.DataFrame | None":
    """Embed *part*, retrying while the endpoint returns nothing usable.

    Retries the whole chunk on top of the client's per-request retries because
    a sustained run exhausts the endpoint's quota for minutes, longer than those
    back off for, and without this the chunk's rows are silently dropped and the
    catalog ends up missing entries no one notices. A request the endpoint
    rejects as wrong -- a bad key, an unknown model -- is not retried: waiting
    does not fix it.

    Returns the embedded frame, or the last empty result once attempts run out;
    the caller decides what to do with a chunk that never succeeded.
    """
    delay = _RETRY_BASE_SECONDS
    embedded = None
    for attempt in range(1, attempts + 1):
        embedded = embed(part)
        if (
            embedded is not None
            and not embedded.empty
            and _embedded_row_count(embedded)
        ):
            if attempt > 1:
                logger.info("%s: recovered on attempt %d/%d", label, attempt, attempts)
            return embedded
        reason = _failure_reason(embedded)
        fatal = embedded is not None and embedded.attrs.get(_FATAL_ATTR, False)
        if attempt == attempts or fatal:
            logger.error(
                "%s: giving up after %d attempt(s) — %s", label, attempt, reason
            )
            return embedded
        logger.warning(
            "%s: attempt %d/%d failed (%s); retrying in %.0fs",
            label,
            attempt,
            attempts,
            reason,
            delay,
        )
        sleep(delay)
        delay = min(delay * 2, _RETRY_MAX_SECONDS)
    return embedded


def batch_embed_chunks(
    rows: "list[dict] | pd.DataFrame",
    params: EmbedParams,
    *,
    label: str = "",
    chunk_size: int | None = None,
) -> "Iterator[pd.DataFrame]":
    """Embed *rows* chunk by chunk, yielding each chunk as it comes back.

    Generating instead of returning is what lets the caller write each chunk to
    the VDB while the next one is still embedding — see
    :func:`auto_ontology.ingestion_service.ingest.run_ingest`. Yields nothing when *rows*
    is empty; the caller decides whether that is an error.
    """
    import pandas as pd

    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    total = len(frame)
    if total == 0:
        return

    size = chunk_size or embed_chunk_size(params)
    chunks = math.ceil(total / size)
    prefix = f"Embed{f' {label}' if label else ''}"
    logger.info(
        "%s: %d row(s) in %d chunk(s) of %d via %s (model %s, batch %s, "
        "concurrency %s)",
        prefix,
        total,
        chunks,
        size,
        params.embed_invoke_url,
        params.model_name,
        params.inference_batch_size,
        params.nim_http_max_concurrent,
    )

    started = time.monotonic()
    done = 0
    embedded_total = 0

    for index in range(chunks):
        part = frame.iloc[index * size : (index + 1) * size]
        chunk_label = f"{prefix} chunk {index + 1}/{chunks}"
        chunk_started = time.monotonic()
        embedded = _embed_with_retry(
            lambda p: _embed_frame(p, params), part, label=chunk_label
        )
        chunk_elapsed = time.monotonic() - chunk_started

        if embedded is None or embedded.empty:
            logger.warning(
                "%s: embed returned nothing for %d row(s) in %.1fs",
                chunk_label,
                len(part),
                chunk_elapsed,
            )
            continue

        with_embeddings = _embedded_row_count(embedded)
        done += len(part)
        embedded_total += with_embeddings
        elapsed = time.monotonic() - started
        rate = done / elapsed if elapsed > 0 else 0.0
        log = logger.info if with_embeddings else logger.warning
        log(
            "%s chunk %d/%d: %d/%d row(s) embedded in %.1fs "
            "(%d/%d done, %.0f rows/s, ~%.0fs left)",
            prefix,
            index + 1,
            chunks,
            with_embeddings,
            len(part),
            chunk_elapsed,
            done,
            total,
            rate,
            (total - done) / rate if rate > 0 else 0.0,
        )
        yield embedded

    logger.info(
        "%s: %d/%d row(s) embedded in %.1fs",
        prefix,
        embedded_total,
        total,
        time.monotonic() - started,
    )


def batch_embed(
    rows: "list[dict] | pd.DataFrame",
    params: EmbedParams,
) -> "pd.DataFrame":
    """Embed *rows* and return one DataFrame with the embeddings.

    A concatenating wrapper over :func:`batch_embed_chunks`, for the callers
    that want the whole result in hand. Prefer the generator when the rows are
    going straight into a VDB — it bounds peak memory and starts persisting
    before the last chunk is embedded.

    Returns an empty DataFrame when *rows* is empty or the embed step yields
    nothing; the caller decides whether that is an error.
    """
    import pandas as pd

    frames = list(batch_embed_chunks(rows, params))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def embed_rows(
    rows: list[dict[str, Any]],
    params: EmbedParams,
    *,
    what: str,
) -> list[dict[str, Any]]:
    """Embed already-built rows as passages, all or nothing.

    For the small, interactive writes -- one analysis, one attribute, one
    edited column -- where a failure should reach the caller instead of being
    retried for minutes the way an ingest chunk is: one 60s attempt and one
    retry, so a dead endpoint fails the request in about two minutes rather
    than an hour. Returns copies of the rows
    that came back with an embedding, ready for
    :func:`~auto_ontology.vdb.records.write_embedded_rows`. Raises
    ``RuntimeError`` when the endpoint fails or returns no embeddings; *what*
    names the rows in that message.
    """
    if not rows:
        return []
    try:
        vectors = embed_texts(
            [row.get("text") or "" for row in rows],
            params,
            "passage",
            timeout=_INTERACTIVE_TIMEOUT_S,
            retries=_INTERACTIVE_RETRIES,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Embedding {len(rows)} {what} row(s) via {params.embed_invoke_url} "
            f"failed: {exc}"
        ) from exc

    embedded = [
        {**row, "metadata": {**(row.get("metadata") or {}), "embedding": vector}}
        for row, vector in zip(rows, vectors)
        if vector
    ]
    if not embedded:
        raise RuntimeError(
            f"Embedding step produced 0/{len(rows)} {what} rows with embeddings."
        )
    return embedded


def embed_rows_into_vdb(
    rows: list[dict[str, Any]],
    params: EmbedParams,
    vdb: "PostgresVDB",
    *,
    what: str,
) -> int:
    """:func:`embed_rows`, then append the result to *vdb*.

    Returns the number of rows written.
    """
    if not rows:
        return 0
    before = time.time()
    embedded = embed_rows(rows, params, what=what)
    written = write_embedded_rows(vdb, embedded)
    logger.info(
        "Embedded and appended %d/%d %s row(s) via %s in %.2fs.",
        len(embedded),
        len(rows),
        what,
        type(vdb).__name__,
        time.time() - before,
    )
    return written


def embed_docs_into_vdb(
    docs: list[dict],
    embed_params: EmbedParams,
    vdb: "PostgresVDB",
    database_name: str | None = None,
) -> int:
    """Embed *docs* and upsert them into *vdb*.

    Each doc must have at least ``id``, ``name``, ``label``, and ``text`` keys
    (the shape returned by ``fetch_sql_attribute_docs`` and
    ``fetch_suggested_sql_attribute_docs``). An optional ``source`` key is
    carried through to the metadata unchanged (empty string when absent) —
    used by SqlAttribute docs so retrieval hits know their provenance
    (``"sql"``, ``"bridgeTable"``, …) without an extra lookup.

    Returns the number of rows successfully embedded and ingested.
    Raises ``RuntimeError`` when the embedding call produces zero embedded rows
    so the caller can decide how to handle the failure.
    """
    if not docs:
        return 0

    rows = []
    for item in docs:
        node_id = item.get("id")
        path = (
            f"auto_ontology:{node_id}"
            if node_id is not None
            else "auto_ontology:unknown"
        )
        tabular_fields = {
            "id": node_id,
            "label": item.get("label", ""),
            "name": item.get("name", ""),
            "source_path": path,
            "database_name": database_name,
            "source": item.get("source", ""),
        }
        rows.append(
            {
                "text": (item.get("text") or "").strip(),
                "path": path,
                "page_number": -1,
                "metadata": {
                    **tabular_fields,
                    "content_metadata": dict(tabular_fields),
                },
            }
        )
    label = str(docs[0].get("label") or "document")
    return embed_rows_into_vdb(rows, embed_params, vdb, what=label)
