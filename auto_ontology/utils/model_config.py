# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared resolution of model-endpoint env var triplets.

Every triplet (``REASONING``, ``NON_REASONING``, ``EMBED``, ``RERANK``) exposes
three fields — ``ENDPOINT`` (URL), ``API_KEY``, and ``MODEL`` — as
``<PREFIX>_<FIELD>`` env vars. Any field left unset falls back to the
corresponding ``DEFAULT_MODELS_<FIELD>``, so a single ``DEFAULT_MODELS_*`` triplet
can supply the shared endpoint/key/model for all of them. Each field also falls
back to its legacy pre-triplet env var name (``NVIDIA_API_KEY`` / ``BASE_URL`` /
``MODEL_NAME``) for backward compatibility.

There is no built-in endpoint or model. A field that is set nowhere resolves to
an empty string, and :func:`require_model_configuration` — called when a service
starts — refuses to go on while an endpoint or model is missing. Nothing is sent
to a hosted service unless the operator names it. The NVIDIA API catalog
remains available as an explicit choice; see ``.env.example``.
"""

from __future__ import annotations

import os

# The four model roles and the fields that must be set for each. The API key is
# not listed: a local server may not need one.
MODEL_ROLES: tuple[str, ...] = ("REASONING", "NON_REASONING", "EMBED", "RERANK")
_REQUIRED_FIELDS: tuple[str, ...] = ("ENDPOINT", "MODEL")

# Legacy (pre-triplet) env var names, still honored so existing deployments and
# --set nvidiaApiKey / BASE_URL / MODEL_NAME configs keep working.
_LEGACY_ENV: dict[str, str] = {
    "API_KEY": "NVIDIA_API_KEY",
    "ENDPOINT": "BASE_URL",
    "MODEL": "MODEL_NAME",
}

STRUCTURED_OUTPUT_MODE_ENV = "STRUCTURED_OUTPUT_MODE"
STRUCTURED_OUTPUT_MODES: tuple[str, ...] = ("native", "prompt")


class ModelConfigurationError(ValueError):
    """A model endpoint or setting is missing or invalid.

    A ``ValueError`` so that the modules which build a client when they are
    imported, and already tolerate a missing key, tolerate this the same way.
    """


def _env(name: str) -> str:
    """The value of environment variable *name*, without surrounding whitespace."""
    return os.environ.get(name, "").strip()


def _default(field: str) -> str:
    """Shared default for *field*: ``DEFAULT_MODELS_<field>`` then the legacy name."""
    value = _env(f"DEFAULT_MODELS_{field}")
    if not value and field in _LEGACY_ENV:
        value = _env(_LEGACY_ENV[field])
    return value


def resolve(prefix: str, field: str) -> str:
    """Resolve one triplet field.

    Order of precedence: the ``<prefix>_<field>`` env var, then the shared
    ``DEFAULT_MODELS_<field>``, then its legacy name. Returns an empty string
    when none is set; there is no built-in default. A value of only whitespace
    counts as unset.
    """
    return _env(f"{prefix}_{field}") or _default(field)


def require_setting(prefix: str, field: str) -> str:
    """Like :func:`resolve`, but raises when the field is set nowhere.

    Every place that builds a client for a model endpoint goes through this, so
    that an empty value can never reach an SDK that would fill in a hosted
    default of its own.
    """
    value = resolve(prefix, field)
    if not value:
        raise ModelConfigurationError(
            f"{prefix}_{field} is not set (nor DEFAULT_MODELS_{field}). Auto "
            "Ontology has no built-in model endpoint; set it explicitly."
        )
    return value


def missing_model_variables() -> list[str]:
    """Names of the endpoint and model variables that are set nowhere."""
    return [
        f"{role}_{field}"
        for role in MODEL_ROLES
        for field in _REQUIRED_FIELDS
        if not resolve(role, field)
    ]


def structured_output_mode() -> str:
    """The configured structured-output mode: ``native`` (default) or ``prompt``."""
    return _env(STRUCTURED_OUTPUT_MODE_ENV).lower() or "native"


def require_model_configuration() -> None:
    """Refuse to start unless every model endpoint is set explicitly.

    Call once when a service starts. Raises :class:`ModelConfigurationError`
    naming every missing variable, so one failed start is enough to fix the
    whole configuration.
    """
    problems: list[str] = []
    missing = missing_model_variables()
    if missing:
        problems.append(
            "Model endpoints are not configured. Auto Ontology has no built-in "
            "model endpoint, so nothing is sent to a hosted service unless you "
            "name it. Set these variables:\n  "
            + "\n  ".join(missing)
            + "\nA shared DEFAULT_MODELS_ENDPOINT / DEFAULT_MODELS_MODEL fills "
            "every role that does not set its own. See .env.example for local "
            "and hosted examples."
        )
    mode = structured_output_mode()
    if mode not in STRUCTURED_OUTPUT_MODES:
        problems.append(
            f"{STRUCTURED_OUTPUT_MODE_ENV}={mode!r} is not valid. "
            f"Use one of: {', '.join(STRUCTURED_OUTPUT_MODES)}."
        )
    if problems:
        raise ModelConfigurationError("\n\n".join(problems))
