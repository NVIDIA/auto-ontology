# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Built-in model defaults, chosen by the API key prefix."""

from __future__ import annotations

import pytest

from auto_ontology.utils import model_config

_PREFIXES = ("DEFAULT_MODELS", "REASONING", "NON_REASONING", "EMBED", "RERANK")
_FIELDS = ("ENDPOINT", "API_KEY", "MODEL", "PROVIDER")
_LEGACY = ("NVIDIA_API_KEY", "BASE_URL", "MODEL_NAME", "MODEL_PROVIDER")


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for prefix in _PREFIXES:
        for field in _FIELDS:
            monkeypatch.delenv(f"{prefix}_{field}", raising=False)
    for name in _LEGACY:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("BEDROCK_EMBED_DIMENSIONS", raising=False)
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


def test_an_explicit_setting_wins_over_the_default(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "nvapi-test")
    clean_env.setenv("REASONING_MODEL", "nvidia/some-other-model")

    assert model_config.resolve("REASONING", "MODEL") == "nvidia/some-other-model"


def test_provider_defaults_to_nvidia_when_auto_detection_has_no_match(
    clean_env: pytest.MonkeyPatch,
) -> None:
    assert model_config.model_provider("REASONING") == "nvidia"


def test_gateway_model_prefixes_keep_the_existing_gateway_path(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("REASONING_MODEL", "aws/anthropic/bedrock-claude-opus-5-5")

    assert model_config.model_provider("REASONING") == "gateway"


def test_a_direct_bedrock_model_id_is_detected(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("REASONING_MODEL", "anthropic.claude-sonnet-5-5")

    assert model_config.model_provider("REASONING") == "bedrock"


def test_global_provider_applies_to_all_roles(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("MODEL_PROVIDER", "bedrock")

    assert model_config.model_provider("REASONING") == "bedrock"
    assert model_config.model_provider("NON_REASONING") == "bedrock"
    assert model_config.model_provider("EMBED") == "bedrock"
    assert model_config.model_provider("RERANK") == "bedrock"


def test_role_provider_overrides_the_global_provider(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("MODEL_PROVIDER", "nvidia")
    clean_env.setenv("NON_REASONING_PROVIDER", "bedrock")

    assert model_config.model_provider("REASONING") == "nvidia"
    assert model_config.model_provider("NON_REASONING") == "bedrock"


def test_bedrock_models_do_not_require_an_nvidia_api_key(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("MODEL_PROVIDER", "bedrock")

    assert model_config.resolve("REASONING", "MODEL") == "anthropic.claude-sonnet-5-5"
    assert model_config.resolve("NON_REASONING", "MODEL") == (
        "anthropic.claude-sonnet-5-5"
    )
    assert model_config.resolve("EMBED", "MODEL") == "cohere.embed-v4:0"
    assert model_config.resolve("RERANK", "MODEL") == "cohere.rerank-v3-5:0"


def test_invalid_provider_is_rejected(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("MODEL_PROVIDER", "openrouter")

    with pytest.raises(ValueError, match="MODEL_PROVIDER"):
        model_config.model_provider("REASONING")


@pytest.mark.parametrize("role", ["REASONING", "NON_REASONING", "EMBED", "RERANK"])
def test_bedrock_does_not_inherit_nvidia_endpoint_or_key(
    clean_env: pytest.MonkeyPatch, role: str
) -> None:
    clean_env.setenv("MODEL_PROVIDER", "bedrock")
    clean_env.setenv("DEFAULT_MODELS_ENDPOINT", "https://nvidia.example/v1")
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "nvapi-test")

    assert model_config.resolve(role, "ENDPOINT") == ""
    assert model_config.resolve(role, "API_KEY") == ""


def test_bedrock_role_specific_endpoint_is_still_available_for_custom_endpoints(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("MODEL_PROVIDER", "bedrock")
    clean_env.setenv("REASONING_API_KEY", "bedrock-api-key")

    assert model_config.resolve("REASONING", "API_KEY") == "bedrock-api-key"


def test_reranking_can_keep_nvidia_when_the_other_roles_use_bedrock(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("MODEL_PROVIDER", "bedrock")
    clean_env.setenv("RERANK_PROVIDER", "nvidia")
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "nvapi-test")

    assert model_config.model_provider("RERANK") == "nvidia"
    assert (
        model_config.resolve("RERANK", "MODEL") == NVAPI_DEFAULTS[("RERANK", "MODEL")]
    )


def test_a_direct_bedrock_reranker_id_is_detected(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("RERANK_MODEL", "cohere.rerank-v3-5:0")

    assert model_config.model_provider("RERANK") == "bedrock"


@pytest.mark.parametrize("configured", [None, "", "1024"])
def test_bedrock_embedding_dimensions(
    clean_env: pytest.MonkeyPatch, configured: str | None
) -> None:
    clean_env.setenv("EMBED_PROVIDER", "bedrock")
    if configured is not None:
        clean_env.setenv("BEDROCK_EMBED_DIMENSIONS", configured)

    assert model_config.embedding_dimensions() == (1024 if configured else 1536)


@pytest.mark.parametrize("configured", ["0", "-1", "not-a-number"])
def test_invalid_bedrock_dimensions_are_rejected(
    clean_env: pytest.MonkeyPatch, configured: str
) -> None:
    clean_env.setenv("EMBED_PROVIDER", "bedrock")
    clean_env.setenv("BEDROCK_EMBED_DIMENSIONS", configured)

    with pytest.raises(ValueError, match="BEDROCK_EMBED_DIMENSIONS"):
        model_config.embedding_dimensions()


def test_nvidia_dimensions_do_not_use_the_bedrock_override(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("BEDROCK_EMBED_DIMENSIONS", "1024")

    assert model_config.embedding_dimensions() == 2048
