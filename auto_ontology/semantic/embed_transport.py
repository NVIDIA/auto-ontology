# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deadline and HTTP telemetry for compiler-owned embedding batches only."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import random
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from time import monotonic, time
from typing import Any

import httpx
from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from auto_ontology.utils.embedding import (
    _INPUT_REJECTED_STATUSES,
    _MAX_REJECTED_PER_CHUNK,
    _NO_AUTH,
    _PROBE_TEXT,
    EmbedParams,
    _base_url,
    _no_inline_images,
    _text_prefix,
)

logger = logging.getLogger(__name__)
_SLOTS = threading.BoundedSemaphore(3)
_ATTEMPTS = 3


class EmbeddingDeadlineExceeded(TimeoutError):
    """The shared deadline expired, including queueing and backoff."""


@dataclass
class _Attempt:
    started: float = field(default_factory=monotonic)
    connection_started: float | None = None
    connection_s: float = 0.0
    response_started: float | None = None
    response_s: float | None = None
    status: int | None = None

    async def trace(self, event: str, info: dict[str, Any]) -> None:
        now = monotonic()
        if event.startswith(("connection.connect_tcp.", "connection.start_tls.")):
            if event.endswith(".started"):
                self.connection_started = now
            elif self.connection_started is not None:
                self.connection_s += now - self.connection_started
                self.connection_started = None
        elif event.endswith(".send_request_body.complete"):
            self.response_started = now
        elif event.endswith(".receive_response_headers.complete"):
            # HTTP/1.1 puts the version before the status; HTTP/2 does not.
            headers = info.get("return_value")
            status_index = 0 if event.startswith("http2.") else 1
            if isinstance(headers, tuple) and len(headers) > status_index:
                status = headers[status_index]
                if isinstance(status, int):
                    self.status = status
        elif (
            event.endswith(".receive_response_body.complete")
            and self.response_started is not None
        ):
            self.response_s = now - self.response_started

    def finish(
        self, batch_id: str, attempt: int, outcome: str, status: int | None
    ) -> None:
        now = monotonic()
        connect = self.connection_s
        if self.connection_started is not None:
            connect += now - self.connection_started
        response = self.response_s
        if response is None and self.response_started is not None:
            response = now - self.response_started
        logger.log(
            logging.INFO if outcome == "success" else logging.WARNING,
            "Semantic embedding attempt finished batch=%s attempt=%d outcome=%s "
            "status=%s connect_ms=%.1f response_ms=%s elapsed_ms=%.1f",
            batch_id,
            attempt,
            outcome,
            status if status is not None else self.status,
            connect * 1000,
            f"{response * 1000:.1f}" if response is not None else "-",
            (now - self.started) * 1000,
        )


@contextmanager
def _batch_slot(batch_id: str, deadline: float) -> Iterator[None]:
    started = monotonic()
    acquired = _SLOTS.acquire(timeout=max(0.0, deadline - started))
    try:
        logger.log(
            logging.INFO if acquired else logging.WARNING,
            "Semantic embedding queue batch=%s outcome=%s queue_ms=%.1f",
            batch_id,
            "admitted" if acquired else "queue_timeout",
            (monotonic() - started) * 1000,
        )
        if not acquired:
            raise EmbeddingDeadlineExceeded("embedding queue deadline exceeded")
        yield
    finally:
        if acquired:
            _SLOTS.release()


def _reason(exc: BaseException) -> str:
    current: BaseException | None = exc
    while current is not None:
        for kind, reason in (
            (httpx.ConnectTimeout, "connect_timeout"),
            (httpx.ReadTimeout, "read_timeout"),
            (httpx.WriteTimeout, "write_timeout"),
            (httpx.PoolTimeout, "pool_timeout"),
        ):
            if isinstance(current, kind):
                return reason
        current = current.__cause__
    return type(exc).__name__


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, APIStatusError):
        hint = exc.response.headers.get("x-should-retry")
        if hint in ("true", "false"):
            return hint == "true"
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return isinstance(exc, APIConnectionError)


def _retry_delay(exc: Exception, attempt: int) -> float:
    if isinstance(exc, APIStatusError):
        if delay_ms := exc.response.headers.get("retry-after-ms"):
            try:
                seconds = float(delay_ms) / 1000
                if math.isfinite(seconds) and seconds >= 0:
                    return seconds
            except ValueError:
                pass
        if delay := exc.response.headers.get("Retry-After"):
            try:
                seconds = float(delay)
            except ValueError:
                try:
                    seconds = parsedate_to_datetime(delay).timestamp() - time()
                except (ValueError, OverflowError, TypeError):
                    seconds = -1
            if math.isfinite(seconds) and seconds >= 0:
                return seconds
    return 2**attempt + random.uniform(0, 0.5)


async def _embed(
    texts: list[str],
    params: EmbedParams,
    batch_id: str,
    deadline: float,
    read_timeout_s: float,
) -> list[list[float] | None]:
    active = _Attempt()

    async def on_request(request: httpx.Request) -> None:
        # Redirects stay within the same attempt and batch deadline.
        active.status = None
        active.response_started = None
        active.response_s = None
        request.extensions["trace"] = active.trace

    prefix = _text_prefix(params.model_name, "passage")
    async with AsyncOpenAI(
        base_url=_base_url(params.embed_invoke_url),
        api_key=params.api_key or "unused",
        max_retries=0,
        http_client=httpx.AsyncClient(
            event_hooks={"request": [on_request]}, follow_redirects=True
        ),
    ) as client:

        async def request(inputs: list[str]) -> list[list[float]]:
            nonlocal active
            for attempt in range(1, _ATTEMPTS + 1):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise EmbeddingDeadlineExceeded(
                        "embedding request deadline exceeded"
                    )
                active = _Attempt()
                status = None
                outcome = "cancelled"
                logger.info(
                    "Semantic embedding attempt started batch=%s attempt=%d",
                    batch_id,
                    attempt,
                )
                try:
                    response = await client.embeddings.with_raw_response.create(
                        model=params.model_name,
                        input=[
                            prefix + _no_inline_images(text.strip()) for text in inputs
                        ],
                        encoding_format="float",
                        extra_body={
                            "input_type": "passage",
                            "truncate": "END",
                            "modality": params.embed_modality,
                        },
                        timeout=httpx.Timeout(
                            min(read_timeout_s, remaining),
                            connect=min(10.0, remaining),
                            write=min(10.0, remaining),
                            pool=min(5.0, remaining),
                        ),
                        extra_headers=None if params.api_key else _NO_AUTH,
                    )
                    status = response.status_code
                    items = sorted(response.parse().data, key=lambda item: item.index)
                    if [item.index for item in items] != list(range(len(inputs))):
                        raise ValueError("Embedding response does not cover its input")
                    vectors = [list(item.embedding) for item in items]
                    if not all(vectors):
                        raise ValueError("Embedding response contains an empty vector")
                    outcome = "success"
                    return vectors
                except asyncio.CancelledError:
                    outcome = "deadline"
                    raise
                except Exception as exc:
                    status = (
                        exc.status_code if isinstance(exc, APIStatusError) else status
                    )
                    outcome = _reason(exc)
                    if attempt == _ATTEMPTS or not _retryable(exc):
                        raise
                    delay = _retry_delay(exc, attempt)
                    if monotonic() + delay >= deadline:
                        raise EmbeddingDeadlineExceeded(
                            "embedding retry exceeds deadline"
                        ) from exc
                finally:
                    active.finish(batch_id, attempt, outcome, status)
                await asyncio.sleep(delay)
            raise AssertionError("unreachable")

        # Preserve the shared embedder's isolation of rejected inputs, but charge
        # the probe and the split requests to the same deadline as the batch.
        result: list[list[float] | None] = [None] * len(texts)
        rejected = 0

        async def fill(start: int, end: int, *, probe: bool = False) -> None:
            nonlocal rejected
            try:
                result[start:end] = await request(texts[start:end])
            except APIStatusError as exc:
                if exc.status_code not in _INPUT_REJECTED_STATUSES:
                    raise
                if end - start == 1:
                    rejected += 1
                    if rejected >= _MAX_REJECTED_PER_CHUNK:
                        raise
                    return
                if probe:
                    await request([_PROBE_TEXT])
                middle = (start + end) // 2
                await fill(start, middle)
                await fill(middle, end)

        async with asyncio.timeout(max(0.0, deadline - monotonic())):
            await fill(0, len(texts), probe=True)
        return result


def embed_compiler_batch(
    texts: list[str],
    params: EmbedParams,
    *,
    batch_id: str,
    budget_s: float | None = None,
) -> list[list[float] | None]:
    """Return before another write can happen; the async client owns cancellation."""
    if budget_s is None:
        budget_s = float(os.getenv("SEMANTIC_EMBED_BATCH_BUDGET_S", "75"))
    if not math.isfinite(budget_s) or budget_s <= 0:
        raise ValueError("SEMANTIC_EMBED_BATCH_BUDGET_S must be positive and finite")
    read_timeout_s = float(os.getenv("SEMANTIC_EMBED_READ_TIMEOUT_S", "30"))
    if not math.isfinite(read_timeout_s) or read_timeout_s <= 0:
        raise ValueError("SEMANTIC_EMBED_READ_TIMEOUT_S must be positive and finite")
    deadline = monotonic() + budget_s
    with _batch_slot(batch_id, deadline):
        # asyncio.run() waits for the default executor at shutdown. In
        # particular a blocked OS DNS lookup could then hold this worker
        # well past the HTTP deadline. The request itself is cancelled and
        # the client closed before closing the loop without that extra wait.
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                _embed(texts, params, batch_id, deadline, read_timeout_s)
            )
        except TimeoutError as exc:
            raise EmbeddingDeadlineExceeded("semantic embedding batch expired") from exc
        finally:
            loop.close()
        if monotonic() >= deadline:
            raise EmbeddingDeadlineExceeded("semantic embedding batch expired")
        return result
