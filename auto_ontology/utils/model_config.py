# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared resolution of model and model-endpoint environment variables.

Chat, embedding, and reranking roles can use NVIDIA NIM or Amazon Bedrock.
``MODEL_PROVIDER`` selects the provider, while ``REASONING_PROVIDER``,
``NON_REASONING_PROVIDER``, ``EMBED_PROVIDER``, and ``RERANK_PROVIDER`` override it
independently. Supported values are ``nvidia`` and ``bedrock``; ``auto``
preserves the previous behavior by honoring OpenAI-compatible gateway model
prefixes (``openai/``, ``azure/``, and ``aws/``) and otherwise selecting NVIDIA.

Every triplet (``REASONING``, ``NON_REASONING``, ``EMBED``, ``RERANK``) exposes
three fields — ``ENDPOINT`` (URL), ``API_KEY``, and ``MODEL`` — as
``<PREFIX>_<FIELD>`` environment variables. Endpoint-based roles accept the
shared ``DEFAULT_MODELS_<FIELD>`` fallback and the legacy pre-triplet names
(``NVIDIA_API_KEY`` / ``BASE_URL`` / ``MODEL_NAME``). Native Bedrock roles do not
inherit those NVIDIA values.

When endpoint values are unset, a built-in default is selected from the
provider. NVIDIA has separate sets for ``sk-`` inference-api keys and
``nvapi-`` integrate/build.nvidia.com keys. Bedrock has model defaults that do
not require an NVIDIA API key.
"""

from __future__ import annotations

import os

# Built-in endpoint/model defaults, selected by the triplet's API key prefix.
# Keyed by ``<PREFIX>_<FIELD>``. API keys are intentionally absent (they have no
# safe hardcoded default and fall back to ``DEFAULT_MODELS_API_KEY`` /
# ``NVIDIA_API_KEY`` instead).
_DEFAULTS_BY_KEY_PREFIX: dict[str, dict[str, str]] = {
    # inference-api.nvidia.com (sk-... keys).
    "sk-": {
        "REASONING_ENDPOINT": "https://inference-api.nvidia.com/v1",
        "REASONING_MODEL": "azure/anthropic/claude-opus-5-5",
        "NON_REASONING_ENDPOINT": "https://inference-api.nvidia.com/v1",
        "NON_REASONING_MODEL": "azure/anthropic/claude-opus-5-5",
        "EMBED_ENDPOINT": "https://inference-api.nvidia.com/v1",
        "EMBED_MODEL": "nvidia/nvidia/nemotron-3.5-embed-1b-nvfp4",
        "RERANK_ENDPOINT": "https://inference-api.nvidia.com/v1/rerank",
        "RERANK_MODEL": "nvidia/nvidia/nemotron-3.5-rerank-8b-bf16",
    },
    # integrate.api.nvidia.com / build.nvidia.com (nvapi-... keys).
    "nvapi-": {
        "REASONING_ENDPOINT": "https://integrate.api.nvidia.com/v1",
        "REASONING_MODEL": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "NON_REASONING_ENDPOINT": "https://integrate.api.nvidia.com/v1",
        "NON_REASONING_MODEL": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "EMBED_ENDPOINT": "https://integrate.api.nvidia.com/v1",
        "EMBED_MODEL": "nvidia/nemotron-3.5-embed-1b",
        "RERANK_ENDPOINT": (
            "https://ai.api.nvidia.com/v1/retrieval/nvidia/"
            "nemotron-3.5-rerank-8b/reranking"
        ),
        "RERANK_MODEL": "nvidia/nemotron-3.5-rerank-8b",
    },
}

# Default set to use when the API key matches no known prefix (or is unset).
_FALLBACK_KEY_PREFIX = "sk-"


# Role built-in defaults for Amazon Bedrock. Existing collections must be rebuilt
# and re-embedded when switching embedding models or dimensions.
_BEDROCK_DEFAULTS: dict[str, str] = {
    "REASONING_MODEL": "anthropic.claude-sonnet-5-5",
    "NON_REASONING_MODEL": "anthropic.claude-sonnet-5-5",
    "EMBED_MODEL": "cohere.embed-v4:0",
    "RERANK_MODEL": "cohere.rerank-v3-5:0",
}

_PROVIDER_PREFIXES = frozenset({"REASONING", "NON_REASONING", "EMBED", "RERANK"})
_SUPPORTED_PROVIDERS = frozenset({"nvidia", "bedrock", "auto"})
_GATEWAY_MODEL_PREFIXES = ("openai/", "azure/", "aws/")
_BEDROCK_MODEL_PREFIXES = (
    "amazon.",
    "anthropic.",
    "cohere.",
    "deepseek.",
    "google.",
    "meta.",
    "minimax.",
    "mistral.",
    "moonshot",
    "nvidia.",
    "openai.",
    "qwen.",
    "writer.",
    "xai.",
    "zai.",
)

# Legacy (pre-triplet) env var names, still honored so existing deployments and
# --set nvidiaApiKey / BASE_URL / MODEL_NAME configs keep working.
_LEGACY_ENV: dict[str, str] = {
    "API_KEY": "NVIDIA_API_KEY",
    "ENDPOINT": "BASE_URL",
    "MODEL": "MODEL_NAME",
}


def _default(field: str) -> str:
    """Shared default for *field*: ``DEFAULT_MODELS_<field>`` then the legacy name."""
    value = os.environ.get(f"DEFAULT_MODELS_{field}", "")
    if not value and field in _LEGACY_ENV:
        value = os.environ.get(_LEGACY_ENV[field], "")
    return value


def _resolve_api_key(prefix: str) -> str:
    """Effective API key for *prefix* (own env var, else the shared default)."""
    return os.environ.get(f"{prefix}_API_KEY", "") or _default("API_KEY")


def _builtin_default(prefix: str, key: str) -> str:
    """Built-in default for ``<prefix>_<field>``, chosen by provider and key."""
    if model_provider(prefix) == "bedrock":
        return _BEDROCK_DEFAULTS.get(key, "")
    api_key = _resolve_api_key(prefix)
    for key_prefix, defaults in _DEFAULTS_BY_KEY_PREFIX.items():
        if api_key.startswith(key_prefix):
            return defaults.get(key, "")
    return _DEFAULTS_BY_KEY_PREFIX[_FALLBACK_KEY_PREFIX].get(key, "")


def _looks_like_bedrock_model(model: str) -> bool:
    """Whether *model* is a direct Bedrock model or inference-profile id."""
    lowered = model.strip().casefold()
    return lowered.startswith(_BEDROCK_MODEL_PREFIXES)


def model_provider(prefix: str) -> str:
    """Resolve the provider for *prefix* from environment configuration.

    ``<PREFIX>_PROVIDER`` takes precedence over ``MODEL_PROVIDER``. The default
    ``auto`` retains existing deployments: gateway-style model prefixes continue
    to use the OpenAI-compatible path, direct Bedrock ids select Bedrock, and
    everything else selects NVIDIA.
    """
    if prefix not in _PROVIDER_PREFIXES:
        return "nvidia"

    explicit = (
        os.environ.get(f"{prefix}_PROVIDER", "").strip().casefold()
        or os.environ.get("MODEL_PROVIDER", "").strip().casefold()
        or "auto"
    )
    if explicit not in _SUPPORTED_PROVIDERS:
        supported = ", ".join(sorted(_SUPPORTED_PROVIDERS))
        raise ValueError(
            f"{prefix}_PROVIDER/MODEL_PROVIDER must be one of {supported}; "
            f"got {explicit!r}"
        )
    if explicit != "auto":
        return explicit

    model = os.environ.get(f"{prefix}_MODEL", "") or os.environ.get("MODEL_NAME", "")
    if _looks_like_bedrock_model(model):
        return "bedrock"
    if model.startswith(_GATEWAY_MODEL_PREFIXES):
        return "gateway"
    return "nvidia"


def embedding_dimensions() -> int:
    """Use one dimension setting for Bedrock embeddings and vector collections.

    Endpoint-based NVIDIA deployments retain their existing 2048 dimensions.
    """
    if model_provider("EMBED") != "bedrock":
        return 2048
    configured = os.environ.get("BEDROCK_EMBED_DIMENSIONS", "").strip() or "1536"
    try:
        dimensions = int(configured)
    except ValueError as exc:
        raise ValueError("BEDROCK_EMBED_DIMENSIONS must be an integer") from exc
    if dimensions <= 0:
        raise ValueError("BEDROCK_EMBED_DIMENSIONS must be a positive integer")
    return dimensions


def resolve(prefix: str, field: str) -> str:
    """Resolve one triplet field.

    A native Bedrock provider uses its role-specific field and provider-aware
    built-in default, never NVIDIA's shared API-key or endpoint fallback.
    Otherwise the order is the ``<prefix>_<field>`` env var, the shared
    ``DEFAULT_MODELS_<field>``, then the provider-aware built-in default.
    """
    key = f"{prefix}_{field}"
    explicit = os.environ.get(key, "")
    if model_provider(prefix) == "bedrock":
        return explicit or _builtin_default(prefix, key)
    return explicit or _default(field) or _builtin_default(prefix, key)
