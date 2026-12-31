# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared resolution of model-endpoint env var triplets.

Every triplet (``REASONING``, ``NON_REASONING``, ``EMBED``, ``RERANK``, ``PARSE``)
exposes three fields — ``ENDPOINT`` (URL), ``API_KEY``, and ``MODEL`` — as
``<PREFIX>_<FIELD>`` env vars. Any field left unset falls back to the
corresponding ``DEFAULT_MODELS_<FIELD>``, so a single ``DEFAULT_MODELS_*`` triplet
can supply the shared endpoint/key/model for all of them. Each field also falls
back to its legacy pre-triplet env var name (``NVIDIA_API_KEY`` / ``BASE_URL`` /
``MODEL_NAME``) for backward compatibility. ``PARSE`` shares only the API key:
see ``_KEY_ONLY_PREFIXES``.

When even ``DEFAULT_MODELS_<FIELD>`` is unset, a built-in default is used. There
are three sets — ``sk-`` inference-api keys, ``nvapi-`` integrate/build.nvidia.com
keys and ``sk-or-v1-`` OpenRouter keys — and the set is chosen from the API key
that applies to the same triplet.
"""

from __future__ import annotations

import os
from urllib.parse import urlsplit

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
        "PARSE_ENDPOINT": "https://inference-api.nvidia.com/v1",
        "PARSE_MODEL": "nvidia/nvidia/nemotron-3.5-parse",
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
        "PARSE_ENDPOINT": (
            "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse"
        ),
        "PARSE_MODEL": "nvidia/nemotron-3.5-parse",
    },
    # openrouter.ai (sk-or-v1-... keys). No page reader: PARSE has no default.
    "sk-or-v1-": {
        "REASONING_ENDPOINT": "https://openrouter.ai/api/v1/chat/completions",
        "REASONING_MODEL": "anthropic/claude-opus-5.6",
        "NON_REASONING_ENDPOINT": "https://openrouter.ai/api/v1/chat/completions",
        "NON_REASONING_MODEL": "anthropic/claude-sonnet-5.6",
        "EMBED_ENDPOINT": "https://openrouter.ai/api/v1/embeddings",
        "EMBED_MODEL": "nvidia/nemotron-3.5-embed-1b",
        "RERANK_ENDPOINT": "https://openrouter.ai/api/v1/rerank",
        "RERANK_MODEL": "nvidia/nemotron-3.5-rerank-8b",
    },
}

# Default set to use when the API key matches no known prefix (or is unset).
_FALLBACK_KEY_PREFIX = "sk-"

# Triplets that take only the API key from ``DEFAULT_MODELS_*``. The shared
# endpoint and model are a chat model's, which cannot read a page image:
# inheriting them would send every page to a model that makes the text up.
_KEY_ONLY_PREFIXES = frozenset({"PARSE"})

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
    """Built-in default for ``<prefix>_<field>``, chosen by the longest key
    prefix the API key starts with (``sk-or-v1-`` before ``sk-``)."""
    api_key = _resolve_api_key(prefix)
    for key_prefix in sorted(_DEFAULTS_BY_KEY_PREFIX, key=len, reverse=True):
        if api_key.startswith(key_prefix):
            return _DEFAULTS_BY_KEY_PREFIX[key_prefix].get(key, "")
    return _DEFAULTS_BY_KEY_PREFIX[_FALLBACK_KEY_PREFIX].get(key, "")


def _takes_only_key(prefix: str, field: str) -> bool:
    return prefix in _KEY_ONLY_PREFIXES and field != "API_KEY"


def _shared_key_is_for_another_provider(prefix: str) -> bool:
    """Whether *prefix* inherits a key that belongs to a non-NVIDIA endpoint.

    Other providers' keys start with ``sk-`` too. ``nvapi-`` keys are NVIDIA's
    whatever the shared endpoint is.
    """
    if os.environ.get(f"{prefix}_API_KEY") or _default("API_KEY").startswith("nvapi-"):
        return False
    endpoint = _default("ENDPOINT")
    if not endpoint:
        return False
    try:
        host = urlsplit(endpoint).hostname or ""
    except ValueError:
        return True
    return not host.endswith(".nvidia.com")


def resolve(prefix: str, field: str) -> str:
    """Resolve one triplet field.

    Order of precedence: the ``<prefix>_<field>`` env var, then the shared
    ``DEFAULT_MODELS_<field>``, then a built-in default chosen by whether the
    triplet's API key is an ``sk-``, ``nvapi-`` or ``sk-or-v1-`` key. The shared default is
    skipped for the endpoint and model of ``_KEY_ONLY_PREFIXES``, and their
    endpoint is empty when the only key is another provider's: the built-in one
    would send that key, and the pages, to NVIDIA.
    """
    key = f"{prefix}_{field}"
    own = os.environ.get(key, "")
    if own:
        return own
    if _takes_only_key(prefix, field):
        if field == "ENDPOINT" and _shared_key_is_for_another_provider(prefix):
            return ""
        return _builtin_default(prefix, key)
    return _default(field) or _builtin_default(prefix, key)
