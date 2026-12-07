# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rerank candidate hits against a query using an endpoint or Amazon Bedrock.

Mirrors :mod:`auto_ontology.utils.embedding`: the endpoint, model, and API key
are read from the environment here. Two request schemas are in use, picked by
the URL, and each built-in default uses a different one:

* ``…/rerank`` (inference-api, ``sk-`` keys) --
  ``{"query": str, "documents": [str], "top_n"}``, scored by
  ``results[].relevance_score``.
* ``…/reranking`` or ``…/ranking`` (NIM, ``nvapi-`` keys) --
  ``{"query": {"text"}, "passages": [{"text"}], "truncate"}``, scored by
  ``rankings[].logit``.

Any other URL is treated as a NIM base and gets ``/v1/ranking`` appended.
Native Bedrock uses the AWS credential chain and the Bedrock Rerank API.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import httpx

from auto_ontology.utils.model_config import model_provider, resolve

# Hosted NeMo reranking endpoint — no local GPU required. Override RERANK_ENDPOINT
# to point at a self-hosted vLLM/NIM ranking server. Each field falls back to
# DEFAULT_MODELS_<field> when unset.
_RERANK_ENDPOINT = resolve("RERANK", "ENDPOINT")
_RERANK_MODEL = resolve("RERANK", "MODEL")
_RERANK_API_KEY = resolve("RERANK", "API_KEY")
_RERANK_PROVIDER = model_provider("RERANK")

_TIMEOUT_S = 30.0


def get_rerank_kwargs() -> dict[str, str]:
    """Keyword args for :func:`rerank_hits`, including the resolved provider."""
    return {
        "rerank_invoke_url": _RERANK_ENDPOINT,
        "model_name": _RERANK_MODEL,
        "api_key": _RERANK_API_KEY,
        "provider": _RERANK_PROVIDER,
    }


@lru_cache(maxsize=16)
def _bedrock_reranker(model_name: str, endpoint: str, region: str, profile: str) -> Any:
    """Build one native reranker per model, endpoint, region, and AWS profile."""
    try:
        from langchain_aws import BedrockRerank
    except ImportError as exc:
        raise RuntimeError(
            "Amazon Bedrock reranking was selected, but langchain-aws is not "
            "installed. Install the project dependencies before starting "
            "Auto Ontology."
        ) from exc

    kwargs: dict[str, Any] = {"model_arn": model_name}
    if region:
        kwargs["region_name"] = region
    if profile:
        kwargs["credentials_profile_name"] = profile
    if endpoint:
        kwargs["endpoint_url"] = endpoint
    # The library aliases endpoint_url as base_url, but its AWS client
    # initializer reads endpoint_url. Allow the field name so both receive it.
    reranker = BedrockRerank.model_validate(kwargs, by_name=True)
    if not model_name.startswith("arn:"):
        # Use the client's resolved region/partition so AWS profiles and the
        # standard region environment variables work without BEDROCK_REGION.
        meta = reranker.client.meta
        reranker.model_arn = (
            f"arn:{meta.partition}:bedrock:{meta.region_name}::"
            f"foundation-model/{model_name}"
        )
    return reranker


def _result_scores(items: Any, count: int, score_key: str) -> list[float]:
    """Align scores to input order, retaining unreturned hits at the end."""
    scores = [float("-inf")] * count
    for item in items if isinstance(items, list) else []:
        try:
            index, score = int(item["index"]), float(item[score_key])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= index < count:
            scores[index] = score
    return scores


def _ranking_url(endpoint: str) -> str:
    url = endpoint.rstrip("/")
    if url.endswith(("/reranking", "/ranking", "/rerank")):
        return url
    return f"{url}/v1/ranking"


def _scores(
    query: str, documents: list[str], *, url: str, model_name: str, api_key: str
) -> list[float]:
    """One score per document, higher is better; ``-inf`` for any not returned."""
    v1 = url.endswith("/rerank")
    if v1:
        payload: dict[str, Any] = {
            "model": model_name,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
        }
    else:
        payload = {
            "model": model_name,
            "query": {"text": query},
            "passages": [{"text": d} for d in documents],
            "truncate": "END",
        }
    headers = {"accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    response = httpx.post(url, json=payload, headers=headers, timeout=_TIMEOUT_S)
    response.raise_for_status()
    data = response.json()

    items = (
        data.get("results" if v1 else "rankings") if isinstance(data, dict) else None
    )
    score_key = "relevance_score" if v1 else "logit"
    return _result_scores(items, len(documents), score_key)


def rerank_hits(
    query: str,
    hits: list[dict[str, Any]],
    *,
    rerank_invoke_url: str = "",
    model_name: str,
    api_key: str = "",
    provider: str = "nvidia",
    top_n: int | None = None,
    text_key: str = "text",
) -> list[dict[str, Any]]:
    """*hits* sorted by relevance to *query*, best first, each with ``_rerank_score``.

    A hit that already carries ``_rerank_score`` keeps it. Ties keep their
    input order. Raises on an endpoint error; the caller picks the fallback.
    """
    if not hits:
        return hits
    documents = [str(hit.get(text_key) or "") for hit in hits]
    if provider == "bedrock":
        reranker = _bedrock_reranker(
            model_name,
            rerank_invoke_url,
            os.environ.get("BEDROCK_REGION", "").strip(),
            os.environ.get("BEDROCK_PROFILE", "").strip(),
        )
        items = reranker.rerank(documents, query, top_n=len(documents))
        scores = _result_scores(items, len(documents), "relevance_score")
    else:
        scores = _scores(
            query,
            documents,
            url=_ranking_url(rerank_invoke_url),
            model_name=model_name,
            api_key=api_key,
        )
    ranked = sorted(
        ({"_rerank_score": score, **hit} for hit, score in zip(hits, scores)),
        key=lambda hit: hit["_rerank_score"],
        reverse=True,
    )
    return ranked[:top_n] if top_n is not None else ranked
