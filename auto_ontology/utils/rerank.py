# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rerank candidate hits against a query with the configured ranking endpoint.

Mirrors :mod:`auto_ontology.utils.embedding`: the endpoint, model, and API key
are read from the environment here. Two request schemas are in use, picked by
the URL:

* ``…/rerank`` (vLLM, llama.cpp and other Cohere-style servers) --
  ``{"query": str, "documents": [str], "top_n"}``, scored by
  ``results[].relevance_score``.
* ``…/reranking`` or ``…/ranking`` (NVIDIA NIM) --
  ``{"query": {"text"}, "passages": [{"text"}], "truncate"}``, scored by
  ``rankings[].logit``.

Any other URL is treated as a NIM base and gets ``/v1/ranking`` appended.
"""

from __future__ import annotations

from typing import Any

import httpx

from auto_ontology.utils.model_config import (
    ModelConfigurationError,
    require_setting,
    resolve,
)

_TIMEOUT_S = 30.0


def get_rerank_kwargs() -> dict[str, str]:
    """Keyword args for :func:`rerank_hits`, from the environment.

    The endpoint is a self-hosted vLLM/llama.cpp/NIM ranking server, or a hosted
    one by explicit choice. Each field falls back to ``DEFAULT_MODELS_<field>``;
    there is no built-in default, and a missing endpoint or model raises.
    """
    return {
        "rerank_invoke_url": require_setting("RERANK", "ENDPOINT"),
        "model_name": require_setting("RERANK", "MODEL"),
        "api_key": resolve("RERANK", "API_KEY"),
    }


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
    scores = [float("-inf")] * len(documents)
    for item in items if isinstance(items, list) else []:
        try:
            index, score = int(item["index"]), float(item[score_key])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= index < len(scores):
            scores[index] = score
    return scores


def rerank_hits(
    query: str,
    hits: list[dict[str, Any]],
    *,
    rerank_invoke_url: str,
    model_name: str,
    api_key: str = "",
    top_n: int | None = None,
    text_key: str = "text",
) -> list[dict[str, Any]]:
    """*hits* sorted by relevance to *query*, best first, each with ``_rerank_score``.

    A hit that already carries ``_rerank_score`` keeps it. Ties keep their
    input order. Raises on an endpoint error; the caller picks the fallback.
    """
    if not hits:
        return hits
    if not rerank_invoke_url.strip() or not model_name.strip():
        raise ModelConfigurationError(
            "Reranking needs an explicit endpoint and model; "
            "there is no built-in default."
        )
    scores = _scores(
        query,
        [str(hit.get(text_key) or "") for hit in hits],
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
