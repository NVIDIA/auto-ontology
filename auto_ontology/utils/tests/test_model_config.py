# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Built-in model defaults, chosen by the API key prefix."""

from __future__ import annotations

import pytest

from auto_ontology.utils import model_config

_PREFIXES = ("DEFAULT_MODELS", "REASONING", "NON_REASONING", "EMBED", "RERANK", "PARSE")
_FIELDS = ("ENDPOINT", "API_KEY", "MODEL")
_LEGACY = ("NVIDIA_API_KEY", "BASE_URL", "MODEL_NAME")


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for prefix in _PREFIXES:
        for field in _FIELDS:
            monkeypatch.delenv(f"{prefix}_{field}", raising=False)
    for name in _LEGACY:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


NVAPI_DEFAULTS = {
    ("REASONING", "MODEL"): "nvidia/nemotron-3.5-lightning-30b-a3b",
    ("REASONING", "ENDPOINT"): "https://integrate.api.nvidia.com/v1",
    ("NON_REASONING", "MODEL"): "nvidia/nemotron-3.5-lightning-30b-a3b",
    ("NON_REASONING", "ENDPOINT"): "https://integrate.api.nvidia.com/v1",
    ("EMBED", "MODEL"): "nvidia/nemotron-3.5-embed-1b",
    ("EMBED", "ENDPOINT"): "https://integrate.api.nvidia.com/v1",
    ("RERANK", "MODEL"): "nvidia/nemotron-3.5-rerank-8b",
    ("RERANK", "ENDPOINT"): (
        "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"
    ),
    ("PARSE", "MODEL"): "nvidia/nemotron-3.5-parse",
    ("PARSE", "ENDPOINT"): (
        "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse"
    ),
}


@pytest.mark.parametrize(("role", "field"), sorted(NVAPI_DEFAULTS))
def test_an_nvapi_key_selects_the_nemotron_3_5_defaults(
    clean_env: pytest.MonkeyPatch, role: str, field: str
) -> None:
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "nvapi-test")

    assert model_config.resolve(role, field) == NVAPI_DEFAULTS[(role, field)]


def test_an_sk_key_keeps_the_inference_api_defaults(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "sk-test")

    assert model_config.resolve("REASONING", "MODEL") == (
        "azure/anthropic/claude-opus-5-5"
    )
    assert model_config.resolve("NON_REASONING", "MODEL") == (
        "azure/anthropic/claude-opus-5-5"
    )
    assert model_config.resolve("EMBED", "MODEL") == (
        "nvidia/nvidia/nemotron-3.5-embed-1b-nvfp4"
    )


OPENROUTER_DEFAULTS = {
    ("REASONING", "ENDPOINT"): "https://openrouter.ai/api/v1/chat/completions",
    ("REASONING", "MODEL"): "anthropic/claude-opus-5.6",
    ("NON_REASONING", "ENDPOINT"): "https://openrouter.ai/api/v1/chat/completions",
    ("NON_REASONING", "MODEL"): "anthropic/claude-sonnet-5.6",
    ("EMBED", "ENDPOINT"): "https://openrouter.ai/api/v1/embeddings",
    ("EMBED", "MODEL"): "nvidia/nemotron-3.5-embed-1b",
    ("RERANK", "ENDPOINT"): "https://openrouter.ai/api/v1/rerank",
    ("RERANK", "MODEL"): "nvidia/nemotron-3.5-rerank-8b",
    ("PARSE", "ENDPOINT"): "",
    ("PARSE", "MODEL"): "",
}


@pytest.mark.parametrize(("role", "field"), sorted(OPENROUTER_DEFAULTS))
def test_an_openrouter_key_selects_the_openrouter_defaults(
    clean_env: pytest.MonkeyPatch, role: str, field: str
) -> None:
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "sk-or-v1-test")

    assert model_config.resolve(role, field) == OPENROUTER_DEFAULTS[(role, field)]


def test_an_openrouter_key_on_one_role_leaves_the_others_on_theirs(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "sk-test")
    clean_env.setenv("RERANK_API_KEY", "sk-or-v1-test")

    assert model_config.resolve("RERANK", "ENDPOINT") == (
        "https://openrouter.ai/api/v1/rerank"
    )
    assert model_config.resolve("EMBED", "ENDPOINT") == (
        "https://inference-api.nvidia.com/v1"
    )


def test_an_explicit_setting_wins_over_the_default(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "nvapi-test")
    clean_env.setenv("REASONING_MODEL", "nvidia/some-other-model")

    assert model_config.resolve("REASONING", "MODEL") == "nvidia/some-other-model"


def test_parse_shares_the_key_but_not_the_chat_endpoint_or_model(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "nvapi-test")
    clean_env.setenv("DEFAULT_MODELS_ENDPOINT", "https://chat.example/v1")
    clean_env.setenv("DEFAULT_MODELS_MODEL", "some/chat-model")
    clean_env.setenv("BASE_URL", "https://chat.example/v1")
    clean_env.setenv("MODEL_NAME", "some/chat-model")

    assert model_config.resolve("PARSE", "API_KEY") == "nvapi-test"
    assert model_config.resolve("PARSE", "MODEL") == "nvidia/nemotron-3.5-parse"
    assert model_config.resolve("PARSE", "ENDPOINT").endswith(
        "nemotron-3.5-parse/parse"
    )


@pytest.mark.parametrize("name", ["DEFAULT_MODELS_API_KEY", "NVIDIA_API_KEY"])
def test_an_sk_key_alone_configures_parse(
    clean_env: pytest.MonkeyPatch, name: str
) -> None:
    clean_env.setenv(name, "sk-test")

    assert model_config.resolve("PARSE", "ENDPOINT") == (
        "https://inference-api.nvidia.com/v1"
    )
    assert model_config.resolve("PARSE", "MODEL") == "nvidia/nvidia/nemotron-3.5-parse"


@pytest.mark.parametrize("name", ["DEFAULT_MODELS_ENDPOINT", "BASE_URL"])
def test_another_providers_key_is_not_sent_to_the_default_page_reader(
    clean_env: pytest.MonkeyPatch, name: str
) -> None:
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "sk-another-provider")
    clean_env.setenv(name, "https://chat.example/v1")
    assert model_config.resolve("PARSE", "ENDPOINT") == ""

    clean_env.setenv("PARSE_API_KEY", "sk-for-the-page-reader")
    assert model_config.resolve("PARSE", "ENDPOINT") == (
        "https://inference-api.nvidia.com/v1"
    )


def test_a_shared_nvidia_endpoint_keeps_the_default_page_reader(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "sk-test")
    clean_env.setenv("DEFAULT_MODELS_ENDPOINT", "https://inference-api.nvidia.com/v1")

    assert model_config.resolve("PARSE", "ENDPOINT") == (
        "https://inference-api.nvidia.com/v1"
    )
