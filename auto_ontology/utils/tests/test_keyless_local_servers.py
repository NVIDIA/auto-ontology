# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A local server that checks no API key works at runtime, not only at start."""

from __future__ import annotations

from typing import Any

import pytest

from auto_ontology.semantic import embed as semantic_embed
from auto_ontology.semantic import semantic_fk
from auto_ontology.utils import embedding, llm_invoke, model_config, rerank

_ENDPOINT = "http://models.internal:8000/v1"


@pytest.fixture(autouse=True)
def endpoints_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for role in ("DEFAULT_MODELS", *model_config.MODEL_ROLES):
        for field in ("ENDPOINT", "API_KEY", "MODEL"):
            monkeypatch.delenv(f"{role}_{field}", raising=False)
    for name in ("NVIDIA_API_KEY", "BASE_URL", "MODEL_NAME", "NVIDIA_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    for role in model_config.MODEL_ROLES:
        monkeypatch.setenv(f"{role}_ENDPOINT", _ENDPOINT)
        monkeypatch.setenv(f"{role}_MODEL", "local-model")


def test_startup_and_runtime_agree_that_no_key_is_fine() -> None:
    model_config.require_model_configuration()

    assert llm_invoke.get_llm_client() is not None
    assert llm_invoke.get_non_reasoning_llm_client() is not None


@pytest.mark.parametrize("model", ["local-model", "openai/local-model"])
def test_both_client_families_are_built_without_a_key(model: str) -> None:
    client = llm_invoke.get_llm_client(model=model)

    assert client is not None


def test_a_client_built_without_a_key_talks_to_the_configured_server() -> None:
    client = llm_invoke.get_llm_client(model="openai/local-model")

    assert str(client.openai_api_base) == _ENDPOINT


def test_embedding_and_rerank_settings_carry_an_empty_key() -> None:
    assert embedding.get_embed_params().api_key == ""
    assert rerank.get_rerank_kwargs()["api_key"] == ""


def test_the_semantic_embedder_is_built_without_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(semantic_embed, "get_semantic_vdb", lambda **_kw: object())

    embedder = semantic_embed.build_semantic_embedder("db", reset=False)

    assert embedder is not None
    assert embedder.embed_params.embed_invoke_url == _ENDPOINT
    assert embedder.embed_params.api_key == ""


def test_semantic_fk_inference_is_not_skipped_without_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[Any] = []
    monkeypatch.setattr(semantic_fk, "get_semantic_vdb", lambda **_kw: object())
    monkeypatch.setattr(
        semantic_fk, "Retriever", lambda vdb, params: built.append(params) or "r"
    )

    assert semantic_fk._build_retriever("db") == "r"
    assert built[0].embed_invoke_url == _ENDPOINT
