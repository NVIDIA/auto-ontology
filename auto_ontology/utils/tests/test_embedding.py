# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.utils.embedding`.

The endpoint is replaced by an ``httpx.MockTransport`` under the real OpenAI
client, so what is asserted is the request that actually goes over the wire:
the NVIDIA fields riding in the body, the auth header, batching, ordering and
which failures are retried.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Callable

import httpx
import pandas as pd
import pytest
from openai import AuthenticationError, OpenAI, RateLimitError

from auto_ontology.utils import embedding
from auto_ontology.utils.embedding import (
    EmbedParams,
    _embed_frame,
    _is_fatal,
    _embed_with_retry,
    batch_embed,
    embed_rows,
    embed_texts,
)

Handler = Callable[[httpx.Request], httpx.Response]


def _params(**overrides: Any) -> EmbedParams:
    fields: dict[str, Any] = {
        "model_name": "nvidia/embed",
        "embed_invoke_url": "https://embed.example/v1",
        "api_key": "sk-test",
    }
    fields.update(overrides)
    return EmbedParams(**fields)


def _vector(text: str) -> list[float]:
    """A distinct, recognisable vector per input text."""
    return [float(len(text)), float(ord(text[0]))]


def _ok(request: httpx.Request, *, reverse: bool = False) -> httpx.Response:
    body = json.loads(request.content)
    data = [
        {"object": "embedding", "index": i, "embedding": _vector(text)}
        for i, text in enumerate(body["input"])
    ]
    if reverse:
        data.reverse()
    return httpx.Response(200, json={"object": "list", "data": data, "model": "m"})


@pytest.fixture(autouse=True)
def _default_nvidia_embed_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the OpenAI/NVIDIA embed path unless a test opts into LiteLLM."""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("EMBED_PROVIDER", raising=False)


@pytest.fixture
def endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[Handler], list[httpx.Request]]:
    """Route the module's client through *handler*; returns the requests seen."""

    def _install(handler: Handler) -> list[httpx.Request]:
        seen: list[httpx.Request] = []

        def _record(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        def _client(params: EmbedParams) -> OpenAI:
            transport = httpx.MockTransport(_record)
            return embedding._new_client(params, httpx.Client(transport=transport))

        monkeypatch.setattr(embedding, "_client", _client)
        return seen

    return _install


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("input_type", ["passage", "query"])
def test_the_request_carries_the_nvidia_fields(endpoint, input_type: str) -> None:
    seen = endpoint(_ok)

    vectors = embed_texts(["  orders  "], _params(), input_type)

    assert vectors == [_vector("orders")]
    [request] = seen
    assert request.url.path == "/v1/embeddings"
    assert request.headers["authorization"] == "Bearer sk-test"
    assert json.loads(request.content) == {
        "model": "nvidia/embed",
        "input": ["orders"],
        "encoding_format": "float",
        "input_type": input_type,
        "truncate": "END",
        "modality": "text",
    }


@pytest.mark.parametrize("input_type", ["passage", "query"])
def test_a_model_that_ignores_input_type_gets_it_as_a_text_prefix(
    endpoint, input_type: str
) -> None:
    seen = endpoint(_ok)

    embed_texts(
        ["  orders  "],
        _params(model_name="nvidia/nvidia/nemotron-3.5-embed-1b-nvfp4"),
        input_type,
    )

    body = json.loads(seen[0].content)
    assert body["input"] == [f"{input_type}: orders"]
    assert body["input_type"] == input_type


def test_the_hosted_nemotron_3_5_model_gets_input_type_without_a_prefix(
    endpoint: Callable[[Handler], list[httpx.Request]],
) -> None:
    seen = endpoint(_ok)

    embed_texts(
        ["  orders  "],
        _params(model_name="nvidia/nemotron-3.5-embed-1b"),
        "query",
    )

    body = json.loads(seen[0].content)
    assert body["input"] == ["orders"]
    assert body["input_type"] == "query"


@pytest.mark.parametrize(
    "configured",
    [
        "https://embed.example/v1",
        "https://embed.example/v1/",
        "https://embed.example/v1/embeddings",
    ],
)
def test_both_endpoint_spellings_reach_the_same_url(endpoint, configured: str) -> None:
    seen = endpoint(_ok)
    embed_texts(["x"], _params(embed_invoke_url=configured), "passage")
    assert str(seen[0].url) == "https://embed.example/v1/embeddings"


def test_no_key_sends_no_authorization_header(endpoint) -> None:
    seen = endpoint(_ok)
    embed_texts(["x"], _params(api_key=""), "passage")
    assert "authorization" not in seen[0].headers


def test_the_key_stays_out_of_repr() -> None:
    assert "sk-test" not in repr(_params())


def test_batches_and_reassembles_in_input_order(endpoint) -> None:
    """Out-of-order ``data`` and concurrent batches still line up with the input."""
    seen = endpoint(lambda request: _ok(request, reverse=True))
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]

    vectors = embed_texts(texts, _params(inference_batch_size=2), "passage")

    assert vectors == [_vector(t) for t in texts]
    assert sorted(len(json.loads(r.content)["input"]) for r in seen) == [1, 2, 2]


def test_a_short_response_is_an_error_not_a_partial_batch(endpoint) -> None:
    """Silently leaving the missing rows unembedded would drop them from the store."""

    def _short(request: httpx.Request) -> httpx.Response:
        full = _ok(request)
        body = full.json()
        body["data"] = body["data"][:1]
        return httpx.Response(200, json=body)

    endpoint(_short)
    with pytest.raises(RuntimeError, match="1 vector"):
        embed_texts(["a", "b"], _params(), "passage")


def test_a_duplicated_index_is_an_error(endpoint) -> None:
    """``[0, 1, 1]`` for two inputs would let one row's vector overwrite another's."""

    def _duplicated(request: httpx.Request) -> httpx.Response:
        body = _ok(request).json()
        body["data"].append(dict(body["data"][1]))
        return httpx.Response(200, json=body)

    endpoint(_duplicated)
    with pytest.raises(RuntimeError, match="3 vector"):
        embed_texts(["a", "b"], _params(), "passage")


def test_blank_texts_are_not_sent(endpoint) -> None:
    seen = endpoint(_ok)

    vectors = embed_texts(["a", "  ", None, "b"], _params(), "passage")  # type: ignore[list-item]

    assert vectors == [_vector("a"), None, None, _vector("b")]
    assert json.loads(seen[0].content)["input"] == ["a", "b"]


def test_an_inline_image_in_the_text_is_sent_as_text(endpoint: Endpoint) -> None:
    """Two would make a multimodal endpoint reject the whole batch as images."""
    seen = endpoint(_ok)
    code = (
        'return {"a": f"data:image/png;base64,{x}", "b": f"DATA:image/jpeg;base64,{y}"}'
    )

    embed_texts([code, "data: plain"], _params(), "passage")

    sent = json.loads(seen[0].content)["input"]
    assert sent[0] == code.replace("data:image", "data: image").replace(
        "DATA:image", "data: image"
    )
    assert sent[1] == "data: plain"


def test_an_inline_image_is_dropped_and_the_words_around_it_kept(
    endpoint: Endpoint,
) -> None:
    """Embedded as text, its base64 would push the question past truncation."""
    seen = endpoint(_ok)
    turn = f"See ![chart](data:image/png;base64,{'iVBORw0KGgo' * 2000}==) why so low?"

    embed_texts([turn], _params(), "passage")

    assert json.loads(seen[0].content)["input"] == ["See ![chart]([image]) why so low?"]


@pytest.mark.parametrize(
    "prefix",
    [
        "data:image/png;charset=utf-8;base64,",
        "data:image/svg+xml;name=chart.svg;charset=utf-8;base64,",
    ],
)
def test_an_inline_image_with_mime_parameters_is_dropped(
    endpoint: Endpoint, prefix: str
) -> None:
    seen = endpoint(_ok)
    turn = f"See ![chart]({prefix}{'iVBORw0KGgo' * 2000}==) why so low?"

    embed_texts([turn], _params(), "passage")

    assert json.loads(seen[0].content)["input"] == ["See ![chart]([image]) why so low?"]


def test_nothing_to_send_makes_no_request(endpoint) -> None:
    seen = endpoint(_ok)
    assert embed_texts(["", " "], _params(), "passage") == [None, None]
    assert seen == []


def test_a_rate_limit_is_retried_by_the_client(endpoint) -> None:
    responses = [
        httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": "slow"}),
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0) if responses else _ok(request)

    seen = endpoint(_handler)
    assert embed_texts(["a"], _params(), "passage") == [_vector("a")]
    assert len(seen) == 2


def test_retries_zero_leaves_retrying_to_the_caller(endpoint) -> None:
    seen = endpoint(
        lambda request: httpx.Response(
            429, headers={"retry-after-ms": "1"}, json={"error": "slow"}
        )
    )
    with pytest.raises(RateLimitError):
        embed_texts(["a"], _params(), "query", retries=0)
    assert len(seen) == 1


def test_the_timeout_reaches_the_request(endpoint) -> None:
    seen = endpoint(_ok)
    embed_texts(["a"], _params(), "query", timeout=7.0)
    assert seen[0].extensions["timeout"]["read"] == 7.0


@pytest.mark.parametrize(
    "status, fatal",
    [
        (400, True),
        (401, True),
        (403, True),
        (404, True),
        (422, True),
        (408, False),
        (409, False),
        (429, False),
        (500, False),
        (503, False),
    ],
)
def test_only_a_wrong_request_is_fatal(status: int, fatal: bool) -> None:
    from openai import APIStatusError

    request = httpx.Request("POST", "https://embed.example/v1/embeddings")
    exc = APIStatusError(
        "x", response=httpx.Response(status, request=request), body=None
    )
    assert _is_fatal(exc) is fatal


def test_a_bad_key_fails_at_once(endpoint) -> None:
    seen = endpoint(lambda request: httpx.Response(401, json={"error": "bad key"}))
    with pytest.raises(AuthenticationError):
        embed_texts(["a"], _params(), "passage")
    assert len(seen) == 1


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def _rows(*texts: str) -> list[dict]:
    return [{"text": t, "metadata": {"id": t}} for t in texts]


def test_embed_frame_writes_the_embedding_without_touching_the_input(endpoint) -> None:
    endpoint(_ok)
    rows = _rows("a", "b")

    out = _embed_frame(pd.DataFrame(rows), _params())

    assert [m["embedding"] for m in out["metadata"]] == [_vector("a"), _vector("b")]
    assert "embedding" not in rows[0]["metadata"]


def test_embed_frame_reports_a_failure_instead_of_raising(endpoint) -> None:
    endpoint(lambda request: httpx.Response(401, json={"error": "bad key"}))

    out = _embed_frame(pd.DataFrame(_rows("a")), _params())

    assert not any(m.get("embedding") for m in out["metadata"])
    assert "AuthenticationError" in out.attrs["embed_error"]
    assert out.attrs["embed_error_fatal"] is True


def test_empty_rows_short_circuit_without_calling_the_endpoint(endpoint) -> None:
    seen = endpoint(_ok)
    assert batch_embed([], _params()).empty
    assert batch_embed(pd.DataFrame(), _params()).empty
    assert seen == []


def test_batch_embed_returns_every_row(endpoint) -> None:
    endpoint(_ok)
    out = batch_embed(_rows("a", "b", "c"), _params())
    assert [m["id"] for m in out["metadata"]] == ["a", "b", "c"]
    assert all(m["embedding"] for m in out["metadata"])


def test_embed_rows_keeps_only_the_embedded_rows(endpoint) -> None:
    endpoint(_ok)
    out = embed_rows(_rows("a", " "), _params(), what="Thing")
    assert [r["metadata"]["id"] for r in out] == ["a"]


def test_embed_rows_raises_when_the_endpoint_fails(endpoint) -> None:
    endpoint(lambda request: httpx.Response(401, json={"error": "bad key"}))
    with pytest.raises(RuntimeError, match="Thing"):
        embed_rows(_rows("a"), _params(), what="Thing")


def test_embed_rows_is_bounded_for_interactive_callers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A save in a request handler must fail in about a minute, not an hour."""
    seen: list[dict] = []

    def _embed(texts: list[str], params: Any, input_type: str, **kw: Any) -> list:
        seen.append(kw)
        return [[0.5] for _ in texts]

    monkeypatch.setattr(embedding, "embed_texts", _embed)
    embed_rows(_rows("a"), _params(), what="Thing")
    assert seen == [{"timeout": 60.0, "retries": 1}]


def test_embed_rows_raises_when_nothing_embeds(endpoint) -> None:
    endpoint(_ok)
    with pytest.raises(RuntimeError, match="0/1 Thing"):
        embed_rows(_rows(" "), _params(), what="Thing")


# ---------------------------------------------------------------------------
# Chunk retry
# ---------------------------------------------------------------------------
#
# The endpoint rate-limits: a sustained ingest gets 429 once its quota is gone,
# for longer than the client's own retries wait. The embed step reports that as
# rows without embeddings rather than an exception, so without a chunk-level
# retry those rows are silently dropped and the catalog is quietly incomplete.

_RATE_LIMITED = "RateLimitError: Error code: 429 - Too Many Requests"


def _embedded(rows: int = 2) -> pd.DataFrame:
    return pd.DataFrame({"metadata": [{"embedding": [0.1, 0.2]}] * rows})


def _refused(error: str = _RATE_LIMITED, *, fatal: bool = False) -> pd.DataFrame:
    frame = pd.DataFrame({"metadata": [{}] * 2})
    frame.attrs["embed_error"] = error
    frame.attrs["embed_error_fatal"] = fatal
    return frame


def _part() -> pd.DataFrame:
    return pd.DataFrame({"text": ["a", "b"]})


def test_retry_recovers_a_rate_limited_chunk() -> None:
    """Two 429s then success must yield the embeddings, not an empty frame."""
    attempts = [_refused(), _refused(), _embedded()]
    slept: list[float] = []

    result = _embed_with_retry(
        lambda part: attempts.pop(0),
        _part(),
        label="chunk 1/1",
        sleep=slept.append,
    )

    assert result is not None and not result.empty
    assert attempts == []
    # Backoff must grow: an immediate retry just hits the same closed window.
    assert slept == [15.0, 30.0]


def test_retry_gives_up_and_reports_the_endpoint_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """After the last attempt the endpoint's own error must reach the log."""
    calls: list[int] = []

    def _always_refused(part: pd.DataFrame) -> pd.DataFrame:
        calls.append(1)
        return _refused()

    with caplog.at_level(logging.WARNING):
        result = _embed_with_retry(
            _always_refused,
            _part(),
            label="chunk 1/1",
            attempts=3,
            sleep=lambda _seconds: None,
        )

    assert len(calls) == 3
    assert result is not None
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "giving up after 3 attempt(s)" in text
    assert "429 - Too Many Requests" in text


def test_a_rejected_request_is_not_retried() -> None:
    """Waiting does not fix a wrong key; four minutes of backoff would only hide it."""
    calls: list[int] = []
    slept: list[float] = []

    def _unauthorised(part: pd.DataFrame) -> pd.DataFrame:
        calls.append(1)
        return _refused("AuthenticationError: 401", fatal=True)

    _embed_with_retry(_unauthorised, _part(), label="chunk 1/1", sleep=slept.append)

    assert calls == [1]
    assert slept == []


def test_first_attempt_success_does_not_sleep() -> None:
    """The happy path must not pay any backoff."""
    slept: list[float] = []

    result = _embed_with_retry(
        lambda part: _embedded(),
        _part(),
        label="chunk 1/1",
        sleep=slept.append,
    )

    assert result is not None and not result.empty
    assert slept == []


# ---------------------------------------------------------------------------
# Texts the endpoint rejects
# ---------------------------------------------------------------------------


def _rejecting(*bad: str, status: int = 422) -> Handler:
    """Embed every request unless it carries one of *bad*; refuse those whole."""

    def handler(request: httpx.Request) -> httpx.Response:
        if any(text in bad for text in json.loads(request.content)["input"]):
            return httpx.Response(status, json={"error": "input rejected"})
        return _ok(request)

    return handler


# The ``endpoint`` fixture: installs a handler, returns the requests it saw.
Endpoint = Callable[[Handler], list[httpx.Request]]


def test_a_rejected_text_loses_only_its_own_row(
    endpoint: Endpoint, caplog: pytest.LogCaptureFixture
) -> None:
    seen = endpoint(_rejecting("bad"))
    rows = _rows("a", "b", "bad", "c", "d", "e", "f", "g")

    with caplog.at_level(logging.WARNING):
        out = _embed_frame(pd.DataFrame(rows), _params())

    embedded = [m["id"] for m in out["metadata"] if m.get("embedding")]
    assert embedded == ["a", "b", "c", "d", "e", "f", "g"]
    assert "embed_error" not in out.attrs
    # The chunk, a probe, then halves down to the one text: 1 + 1 + 2 * log2(8).
    assert len(seen) == 8
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "bad" in text and "422" in text


def test_a_rejected_text_does_not_cost_its_chunk_in_batch_embed(
    endpoint: Endpoint,
) -> None:
    endpoint(_rejecting("bad"))

    out = batch_embed(_rows("a", "bad", "c"), _params())

    assert [bool(m.get("embedding")) for m in out["metadata"]] == [True, False, True]


def test_a_request_wide_rejection_still_fails_the_chunk_at_once(
    endpoint: Endpoint,
) -> None:
    # Every request refused, the probe included: the request itself is wrong,
    # so the chunk fails as before instead of being split text by text.
    seen = endpoint(lambda request: httpx.Response(422, json={"error": "bad field"}))

    out = _embed_frame(pd.DataFrame(_rows(*"abcdefgh")), _params())

    assert not any(m.get("embedding") for m in out["metadata"])
    assert "422" in out.attrs["embed_error"]
    assert out.attrs["embed_error_fatal"] is True
    assert len(seen) == 2


def test_a_chunk_with_many_rejected_texts_fails_whole(
    endpoint: Endpoint, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(embedding, "_MAX_REJECTED_PER_CHUNK", 1)
    endpoint(_rejecting("x", "y"))

    out = _embed_frame(pd.DataFrame(_rows("a", "x", "b", "y")), _params())

    assert not any(m.get("embedding") for m in out["metadata"])
    assert out.attrs["embed_error_fatal"] is True


@pytest.mark.parametrize("status", [401, 403, 404])
def test_auth_and_path_errors_are_not_split(endpoint: Endpoint, status: int) -> None:
    seen = endpoint(lambda request: httpx.Response(status, json={"error": "no"}))

    out = _embed_frame(pd.DataFrame(_rows(*"abcd")), _params())

    assert out.attrs["embed_error_fatal"] is True
    assert len(seen) == 1


def test_a_chunk_whose_every_text_is_refused_is_not_retried(
    endpoint: Endpoint, caplog: pytest.LogCaptureFixture
) -> None:
    # The probe goes through but every text is refused on its own. Retrying
    # would only send the same texts to be refused again, so the chunk fails
    # at once, as a refused chunk did before splitting, and still names its rows.
    seen = endpoint(_rejecting("x", "y"))
    slept: list[float] = []

    with caplog.at_level(logging.WARNING):
        out = _embed_with_retry(
            lambda part: _embed_frame(part, _params()),
            pd.DataFrame(_rows("x", "y")),
            label="chunk 1/1",
            sleep=slept.append,
        )

    assert out is not None
    assert not any(m.get("embedding") for m in out["metadata"])
    assert out.attrs["embed_error_fatal"] is True
    assert "422" in out.attrs["embed_error"]
    assert slept == []
    # One attempt: the chunk, the probe, then one request per text.
    assert len(seen) == 4
    text = "\n".join(record.getMessage() for record in caplog.records)
    assert "refused row x" in text and "refused row y" in text


def test_refused_texts_are_found_when_a_chunk_spans_several_requests(
    endpoint: Endpoint,
) -> None:
    # As in production, a chunk is several requests sent at once (here 2 texts
    # each, 4 at a time), and the first refused one fails the chunk.
    endpoint(_rejecting("c", "h"))
    texts = list("abcdefghij")

    out = _embed_frame(
        pd.DataFrame(_rows(*texts)),
        _params(inference_batch_size=2, nim_http_max_concurrent=4),
    )

    embedded = [m["id"] for m in out["metadata"] if m.get("embedding")]
    assert embedded == [t for t in texts if t not in ("c", "h")]
    assert "embed_error" not in out.attrs


def test_a_split_that_finds_no_refused_text_says_so(
    endpoint: Endpoint, caplog: pytest.LogCaptureFixture
) -> None:
    # An endpoint that refuses any request of more than one text but takes each
    # text alone: every row is embedded, and the extra requests are logged.
    def one_at_a_time(request: httpx.Request) -> httpx.Response:
        if len(json.loads(request.content)["input"]) > 1:
            return httpx.Response(413, json={"error": "too many inputs"})
        return _ok(request)

    endpoint(one_at_a_time)

    with caplog.at_level(logging.WARNING):
        out = _embed_frame(pd.DataFrame(_rows(*"abcd")), _params())

    assert all(m.get("embedding") for m in out["metadata"])
    assert "embed_error" not in out.attrs
    [warning] = [r.getMessage() for r in caplog.records]
    assert "none of the texts on its own" in warning and "413" in warning


def test_embed_settings_are_read_when_asked_for_not_when_the_module_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``python -m`` imports this module (through its package) before it loads
    ``.env``; settings captured at import would be the defaults, and every row the
    command wrote would carry the wrong model."""
    from auto_ontology.utils.embedding import get_embed_params

    monkeypatch.setenv("EMBED_MODEL", "a-model-set-after-import")
    monkeypatch.setenv("EMBED_ENDPOINT", "https://embed.example/v1")
    monkeypatch.setenv("EMBED_API_KEY", "a-key")

    params = get_embed_params()

    assert params.model_name == "a-model-set-after-import"
    assert params.embed_invoke_url == "https://embed.example/v1"
    assert params.api_key == "a-key"


def _install_litellm_embed(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[..., dict[str, Any]],
    **attrs: Any,
) -> None:
    monkeypatch.setenv("EMBED_PROVIDER", "litellm")
    monkeypatch.setattr(embedding, "provider", lambda _prefix: "litellm")
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        type(
            "Litellm",
            (),
            {"embedding": staticmethod(handler), **attrs},
        ),
    )


def test_litellm_embed_uses_the_provider_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def _embedding(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "data": [
                {"index": 1, "embedding": [0.2, 0.3]},
                {"index": 0, "embedding": [0.1, 0.0]},
            ]
        }

    _install_litellm_embed(monkeypatch, _embedding)

    vectors = embed_texts(
        ["alpha", "beta"],
        _params(model_name="openai/text-embedding-3-small", api_key="sk-test"),
        "passage",
    )

    assert captured["model"] == "openai/text-embedding-3-small"
    assert captured["input"] == ["alpha", "beta"]
    assert captured["api_key"] == "sk-test"
    assert captured["max_retries"] == embedding._REQUEST_RETRIES
    assert "input_type" not in captured
    assert "task_type" not in captured
    assert vectors == [[0.1, 0.0], [0.2, 0.3]]


@pytest.mark.parametrize(
    ("model_name", "input_type", "expected"),
    [
        (
            "cohere/embed-english-v3.0",
            "passage",
            {"input_type": "search_document"},
        ),
        ("cohere/embed-english-v3.0", "query", {"input_type": "search_query"}),
        ("nvidia_nim/nvidia/nv-embedqa-e5-v5", "query", {"input_type": "query"}),
        ("voyage/voyage-3", "passage", {"input_type": "document"}),
        (
            "gemini/gemini-embedding-001",
            "query",
            {"task_type": "RETRIEVAL_QUERY"},
        ),
        (
            "vertex_ai/text-embedding-005",
            "passage",
            {"task_type": "RETRIEVAL_DOCUMENT"},
        ),
    ],
)
def test_litellm_embed_maps_query_and_passage_tasks(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    input_type: str,
    expected: dict[str, str],
) -> None:
    captured: dict[str, Any] = {}

    def _embedding(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}

    _install_litellm_embed(monkeypatch, _embedding)
    embed_texts(["alpha"], _params(model_name=model_name), input_type)  # type: ignore[arg-type]
    for key, value in expected.items():
        assert captured[key] == value


def test_litellm_embed_honors_the_configured_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[str]] = []

    def _embedding(**kwargs: Any) -> dict[str, Any]:
        texts = list(kwargs["input"])
        seen.append(texts)
        return {
            "data": [
                {"index": i, "embedding": [float(len(text)), float(i)]}
                for i, text in enumerate(texts)
            ]
        }

    _install_litellm_embed(monkeypatch, _embedding)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    vectors = embed_texts(
        texts,
        _params(
            model_name="openai/text-embedding-3-small",
            inference_batch_size=2,
        ),
        "passage",
    )

    assert vectors == [
        [1.0, 0.0],
        [2.0, 1.0],
        [3.0, 0.0],
        [4.0, 1.0],
        [5.0, 0.0],
    ]
    assert sorted(len(batch) for batch in seen) == [1, 2, 2]


def test_litellm_embed_rejects_a_short_or_duplicated_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _short(**_kwargs: Any) -> dict[str, Any]:
        return {"data": [{"index": 0, "embedding": [0.1]}]}

    _install_litellm_embed(monkeypatch, _short)
    with pytest.raises(RuntimeError, match="1 vector"):
        embed_texts(
            ["a", "b"],
            _params(model_name="openai/text-embedding-3-small"),
            "passage",
        )

    def _duplicated(**_kwargs: Any) -> dict[str, Any]:
        return {
            "data": [
                {"index": 0, "embedding": [0.1]},
                {"index": 0, "embedding": [0.2]},
            ]
        }

    _install_litellm_embed(monkeypatch, _duplicated)
    with pytest.raises(RuntimeError, match="2 vector"):
        embed_texts(
            ["a", "b"],
            _params(model_name="openai/text-embedding-3-small"),
            "passage",
        )


def test_litellm_gemini_embed_sends_literal_text_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A catalog string such as ``files/README`` must stay text, not a Files API lookup."""
    captured: dict[str, Any] = {}

    def _embedding(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "data": [
                {"index": 0, "embedding": [0.1]},
                {"index": 1, "embedding": [0.2]},
            ]
        }

    _install_litellm_embed(monkeypatch, _embedding)
    embed_texts(
        ["files/README", "ordinary text"],
        _params(model_name="gemini/gemini-embedding-001"),
        "passage",
    )

    assert captured["input"] == [
        {"type": "text", "text": "files/README"},
        {"type": "text", "text": "ordinary text"},
    ]


def test_litellm_vertex_predict_embed_keeps_string_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _embedding(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"data": [{"index": 0, "embedding": [0.1]}]}

    _install_litellm_embed(
        monkeypatch,
        _embedding,
        get_model_info=staticmethod(lambda **_kwargs: {"uses_embed_content": False}),
    )
    embed_texts(
        ["files/README"],
        _params(model_name="vertex_ai/text-embedding-005"),
        "passage",
    )
    assert captured["input"] == ["files/README"]


def test_litellm_vertex_lookup_failure_keeps_string_inputs_and_logs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured: dict[str, Any] = {}

    def _embedding(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"data": [{"index": 0, "embedding": [0.1]}]}

    def _lookup(**_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("model is not mapped")

    _install_litellm_embed(
        monkeypatch,
        _embedding,
        get_model_info=staticmethod(_lookup),
    )
    with caplog.at_level(logging.WARNING, logger=embedding.logger.name):
        embed_texts(
            ["files/README"],
            _params(model_name="vertex_ai/text-embedding-005"),
            "passage",
        )

    assert captured["input"] == ["files/README"]
    assert "vertex_ai/text-embedding-005" in caplog.text
    assert "model is not mapped" in caplog.text


def test_litellm_vertex_embed_content_sends_literal_text_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _embedding(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"data": [{"index": 0, "embedding": [0.1]}]}

    _install_litellm_embed(
        monkeypatch,
        _embedding,
        get_model_info=staticmethod(lambda **_kwargs: {"uses_embed_content": True}),
    )
    embed_texts(
        ["files/README"],
        _params(model_name="vertex_ai/gemini-embedding-001"),
        "passage",
    )
    assert captured["input"] == [{"type": "text", "text": "files/README"}]


def test_litellm_embed_honors_the_caller_retry_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _embedding(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"data": [{"index": 0, "embedding": [0.1]}]}

    _install_litellm_embed(monkeypatch, _embedding)
    embed_texts(
        ["a"],
        _params(model_name="openai/text-embedding-3-small"),
        "query",
        retries=0,
    )
    assert captured["max_retries"] == 0
