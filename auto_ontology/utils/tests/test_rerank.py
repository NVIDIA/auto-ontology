# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :func:`auto_ontology.utils.rerank.rerank_hits`.

The two built-in endpoints speak different ranking schemas -- inference-api's
``/rerank`` and NIM's ``/reranking`` -- so both are pinned here: a request in
the wrong shape is rejected by the server and every bridge-table owner falls
back to the first Term without anyone noticing.
"""

from __future__ import annotations

import json
from typing import Any, Callable
from unittest.mock import MagicMock

import httpx
import pytest

from auto_ontology.utils import rerank
from auto_ontology.utils.rerank import rerank_hits

Server = Callable[..., list[httpx.Request]]

_HITS = [
    {"id": "a", "text": "apples"},
    {"id": "b", "text": "bananas"},
    {"id": "c", "text": "cherries"},
]


@pytest.fixture
def server(
    monkeypatch: pytest.MonkeyPatch,
) -> Server:
    """Answer the next POST with *body*; returns the requests seen."""

    def _install(body: dict[str, Any], status: int = 200) -> list[httpx.Request]:
        seen: list[httpx.Request] = []

        def _post(url: str, **kwargs: Any) -> httpx.Response:
            request = httpx.Request(
                "POST", url, json=kwargs["json"], headers=kwargs["headers"]
            )
            seen.append(request)
            assert kwargs["timeout"] == rerank._TIMEOUT_S
            return httpx.Response(status, json=body, request=request)

        monkeypatch.setattr(rerank.httpx, "post", _post)
        return seen

    return _install


def test_the_inference_api_schema(server: Server) -> None:
    seen = server(
        {
            "results": [
                {"index": 2, "relevance_score": 0.9},
                {"index": 0, "relevance_score": 0.1},
            ]
        }
    )

    ranked = rerank_hits(
        "fruit",
        _HITS,
        rerank_invoke_url="https://inference.example/v1/rerank",
        model_name="m",
        api_key="sk-x",
    )

    [request] = seen
    assert str(request.url) == "https://inference.example/v1/rerank"
    assert request.headers["authorization"] == "Bearer sk-x"
    assert json.loads(request.content) == {
        "model": "m",
        "query": "fruit",
        "documents": ["apples", "bananas", "cherries"],
        "top_n": 3,
    }
    # b was not returned, so it ranks last rather than disappearing.
    assert [(h["id"], h["_rerank_score"]) for h in ranked] == [
        ("c", 0.9),
        ("a", 0.1),
        ("b", float("-inf")),
    ]


def test_the_nim_schema(server: Server) -> None:
    seen = server(
        {"rankings": [{"index": 1, "logit": 4.0}, {"index": 0, "logit": -2.0}]}
    )

    ranked = rerank_hits(
        "fruit",
        _HITS[:2],
        rerank_invoke_url="https://nim.example/v1/retrieval/x/reranking",
        model_name="m",
        top_n=1,
    )

    [request] = seen
    assert "authorization" not in request.headers
    assert json.loads(request.content) == {
        "model": "m",
        "query": {"text": "fruit"},
        "passages": [{"text": "apples"}, {"text": "bananas"}],
        "truncate": "END",
    }
    assert [h["id"] for h in ranked] == ["b"]


def test_a_base_url_gets_the_nim_ranking_path(server: Server) -> None:
    seen = server({"rankings": []})
    rerank_hits("q", _HITS, rerank_invoke_url="http://localhost:8015/", model_name="m")
    assert str(seen[0].url) == "http://localhost:8015/v1/ranking"


def test_an_endpoint_error_reaches_the_caller(server: Server) -> None:
    server({"error": "nope"}, status=500)
    with pytest.raises(httpx.HTTPStatusError):
        rerank_hits("q", _HITS, rerank_invoke_url="http://x/rerank", model_name="m")


def test_no_hits_makes_no_request(server: Server) -> None:
    seen = server({})
    assert (
        rerank_hits("q", [], rerank_invoke_url="http://x/rerank", model_name="m") == []
    )
    assert seen == []


@pytest.fixture
def bedrock(
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """Use the real LangChain adapter with an AWS client that records requests."""
    import langchain_aws.document_compressors.rerank as aws_rerank

    client = MagicMock()
    client.meta.region_name = "us-west-2"
    client.meta.partition = "aws"
    client.rerank.return_value = {
        "results": [
            {"index": 2, "relevanceScore": 0.9, "queryIndex": 0},
            {"index": 0, "relevanceScore": 0.1, "queryIndex": 0},
        ]
    }
    built: list[dict[str, Any]] = []

    def _build(**kwargs: Any) -> Any:
        built.append(kwargs)
        return client

    monkeypatch.setattr(aws_rerank, "create_aws_client", _build)
    monkeypatch.delenv("BEDROCK_REGION", raising=False)
    monkeypatch.delenv("BEDROCK_PROFILE", raising=False)
    rerank._bedrock_reranker.cache_clear()
    yield client, built
    rerank._bedrock_reranker.cache_clear()


def test_native_bedrock_request_preserves_scores_metadata_and_top_n(
    bedrock: Any,
) -> None:
    client, built = bedrock

    ranked = rerank_hits(
        "fruit", _HITS, model_name="cohere.rerank-v3-5:0", provider="bedrock", top_n=2
    )

    assert len(built) == 1
    assert built[0]["service_name"] == "bedrock-agent-runtime"
    for option in (
        "region_name",
        "credentials_profile_name",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
    ):
        assert built[0][option] is None
    client.rerank.assert_called_once_with(
        queries=[{"textQuery": {"text": "fruit"}, "type": "TEXT"}],
        sources=[
            {
                "inlineDocumentSource": {
                    "textDocument": {"text": hit["text"]},
                    "type": "TEXT",
                },
                "type": "INLINE",
            }
            for hit in _HITS
        ],
        rerankingConfiguration={
            "bedrockRerankingConfiguration": {
                "modelConfiguration": {
                    "modelArn": "arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0",
                    "additionalModelRequestFields": {},
                },
                "numberOfResults": 3,
            },
            "type": "BEDROCK_RERANKING_MODEL",
        },
    )
    assert ranked == [
        {**_HITS[2], "_rerank_score": 0.9},
        {**_HITS[0], "_rerank_score": 0.1},
    ]


def test_bedrock_keeps_unreturned_hits_and_stable_ties(bedrock: Any) -> None:
    client, _built = bedrock
    client.rerank.return_value = {
        "results": [
            {"index": 2, "relevanceScore": 0.9},
            {"index": 0, "relevanceScore": 0.9},
        ]
    }
    ranked = rerank_hits(
        "fruit", _HITS, model_name="cohere.rerank-v3-5:0", provider="bedrock"
    )

    assert [(hit["id"], hit["_rerank_score"]) for hit in ranked] == [
        ("a", 0.9),
        ("c", 0.9),
        ("b", float("-inf")),
    ]


def test_bedrock_accepts_a_model_arn_and_aws_overrides(
    bedrock: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, built = bedrock
    model_arn = "arn:aws:bedrock:eu-central-1::foundation-model/cohere.rerank-v3-5:0"
    monkeypatch.setenv("BEDROCK_REGION", "eu-central-1")
    monkeypatch.setenv("BEDROCK_PROFILE", "analysis")

    for _ in range(2):
        rerank_hits(
            "fruit",
            _HITS,
            model_name=model_arn,
            provider="bedrock",
            rerank_invoke_url="https://bedrock.example",
            api_key="ignored-nvidia-key",
        )

    assert len(built) == 1
    assert built[0]["region_name"] == "eu-central-1"
    assert built[0]["credentials_profile_name"] == "analysis"
    assert built[0]["endpoint_url"] == "https://bedrock.example"
    configuration = client.rerank.call_args.kwargs["rerankingConfiguration"]
    assert (
        configuration["bedrockRerankingConfiguration"]["modelConfiguration"]["modelArn"]
        == model_arn
    )


def test_bedrock_model_id_uses_the_aws_clients_partition(bedrock: Any) -> None:
    client, _built = bedrock
    client.meta.region_name = "us-gov-west-1"
    client.meta.partition = "aws-us-gov"

    rerank_hits("fruit", _HITS, model_name="m", provider="bedrock")

    configuration = client.rerank.call_args.kwargs["rerankingConfiguration"]
    assert configuration["bedrockRerankingConfiguration"]["modelConfiguration"][
        "modelArn"
    ] == ("arn:aws-us-gov:bedrock:us-gov-west-1::foundation-model/m")


def test_bedrock_errors_reach_the_caller(bedrock: Any) -> None:
    client, _built = bedrock
    client.rerank.side_effect = RuntimeError("access denied")

    with pytest.raises(RuntimeError, match="access denied"):
        rerank_hits("fruit", _HITS, model_name="m", provider="bedrock")


def test_bedrock_empty_hits_do_not_build_an_aws_client(bedrock: Any) -> None:
    client, built = bedrock

    assert rerank_hits("fruit", [], model_name="m", provider="bedrock") == []
    assert built == []
    client.rerank.assert_not_called()


def test_configured_provider_is_forwarded_to_the_compilation_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rerank, "_RERANK_PROVIDER", "bedrock")
    monkeypatch.setattr(rerank, "_RERANK_MODEL", "cohere.rerank-v3-5:0")
    monkeypatch.setattr(rerank, "_RERANK_ENDPOINT", "")
    monkeypatch.setattr(rerank, "_RERANK_API_KEY", "")

    assert rerank.get_rerank_kwargs() == {
        "provider": "bedrock",
        "model_name": "cohere.rerank-v3-5:0",
        "rerank_invoke_url": "",
        "api_key": "",
    }
