# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model endpoints are explicit: nothing is built in, and a gap stops the start."""

from __future__ import annotations

import logging

import pytest

from auto_ontology.utils import model_config
from auto_ontology.utils.model_config import ModelConfigurationError

_PREFIXES = ("DEFAULT_MODELS", *model_config.MODEL_ROLES)
_FIELDS = ("ENDPOINT", "API_KEY", "MODEL")
_LEGACY = ("NVIDIA_API_KEY", "BASE_URL", "MODEL_NAME")


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for prefix in _PREFIXES:
        for field in _FIELDS:
            monkeypatch.delenv(f"{prefix}_{field}", raising=False)
    for name in _LEGACY:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(model_config.STRUCTURED_OUTPUT_MODE_ENV, raising=False)
    return monkeypatch


def _set_every_endpoint(env: pytest.MonkeyPatch) -> None:
    for role in model_config.MODEL_ROLES:
        env.setenv(f"{role}_ENDPOINT", "http://models.internal:8000/v1")
        env.setenv(f"{role}_MODEL", "local-model")


@pytest.mark.parametrize("role", model_config.MODEL_ROLES)
@pytest.mark.parametrize("field", ["ENDPOINT", "MODEL"])
def test_an_unset_field_has_no_built_in_default(
    clean_env: pytest.MonkeyPatch, role: str, field: str
) -> None:
    # A key that used to select a hosted default must not select anything now.
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "nvapi-test")

    assert model_config.resolve(role, field) == ""


def test_an_explicit_setting_wins_over_the_shared_default(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("DEFAULT_MODELS_MODEL", "shared-model")
    clean_env.setenv("REASONING_MODEL", "own-model")

    assert model_config.resolve("REASONING", "MODEL") == "own-model"
    assert model_config.resolve("EMBED", "MODEL") == "shared-model"


def test_the_legacy_names_still_fill_the_shared_default(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("BASE_URL", "http://legacy.internal/v1")
    clean_env.setenv("MODEL_NAME", "legacy-model")

    assert model_config.resolve("RERANK", "ENDPOINT") == "http://legacy.internal/v1"
    assert model_config.resolve("RERANK", "MODEL") == "legacy-model"


def test_start_is_refused_when_nothing_is_set(clean_env: pytest.MonkeyPatch) -> None:
    with pytest.raises(ModelConfigurationError) as raised:
        model_config.require_model_configuration()

    message = str(raised.value)
    for role in model_config.MODEL_ROLES:
        assert f"{role}_ENDPOINT" in message
        assert f"{role}_MODEL" in message


def test_the_error_lists_only_what_is_missing(clean_env: pytest.MonkeyPatch) -> None:
    _set_every_endpoint(clean_env)
    clean_env.delenv("RERANK_ENDPOINT")

    with pytest.raises(ModelConfigurationError) as raised:
        model_config.require_model_configuration()

    message = str(raised.value)
    assert "RERANK_ENDPOINT" in message
    assert "RERANK_MODEL" not in message
    assert "REASONING_ENDPOINT" not in message


def test_a_key_alone_does_not_satisfy_the_check(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("DEFAULT_MODELS_API_KEY", "nvapi-test")
    clean_env.setenv("NVIDIA_API_KEY", "nvapi-test")

    with pytest.raises(ModelConfigurationError):
        model_config.require_model_configuration()


def test_one_shared_endpoint_and_model_satisfy_every_role(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("DEFAULT_MODELS_ENDPOINT", "http://models.internal:8000/v1")
    clean_env.setenv("DEFAULT_MODELS_MODEL", "local-model")

    model_config.require_model_configuration()


def test_start_is_allowed_with_every_endpoint_set_and_no_key(
    clean_env: pytest.MonkeyPatch,
) -> None:
    _set_every_endpoint(clean_env)

    model_config.require_model_configuration()


def test_an_unknown_structured_output_mode_is_refused(
    clean_env: pytest.MonkeyPatch,
) -> None:
    _set_every_endpoint(clean_env)
    clean_env.setenv("STRUCTURED_OUTPUT_MODE", "json")

    with pytest.raises(ModelConfigurationError, match="STRUCTURED_OUTPUT_MODE"):
        model_config.require_model_configuration()


@pytest.mark.parametrize("mode", ["native", "prompt", "PROMPT", " prompt "])
def test_a_known_structured_output_mode_is_accepted(
    clean_env: pytest.MonkeyPatch, mode: str
) -> None:
    _set_every_endpoint(clean_env)
    clean_env.setenv("STRUCTURED_OUTPUT_MODE", mode)

    model_config.require_model_configuration()


def test_the_structured_output_mode_defaults_to_native(
    clean_env: pytest.MonkeyPatch,
) -> None:
    assert model_config.structured_output_mode() == "native"


@pytest.mark.parametrize("blank", [" ", "\t", "  \n"])
def test_a_whitespace_only_value_counts_as_unset(
    clean_env: pytest.MonkeyPatch, blank: str
) -> None:
    clean_env.setenv("DEFAULT_MODELS_ENDPOINT", blank)
    clean_env.setenv("REASONING_MODEL", blank)

    assert model_config.resolve("REASONING", "ENDPOINT") == ""
    assert model_config.resolve("REASONING", "MODEL") == ""
    with pytest.raises(ModelConfigurationError, match="REASONING_ENDPOINT"):
        model_config.require_model_configuration()


def test_a_blank_own_value_falls_through_to_the_shared_default(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("EMBED_ENDPOINT", "  ")
    clean_env.setenv("DEFAULT_MODELS_ENDPOINT", "  http://models.internal/v1  ")

    assert model_config.resolve("EMBED", "ENDPOINT") == "http://models.internal/v1"


def test_a_blank_shared_default_falls_through_to_the_legacy_name(
    clean_env: pytest.MonkeyPatch,
) -> None:
    clean_env.setenv("DEFAULT_MODELS_MODEL", " ")
    clean_env.setenv("MODEL_NAME", "legacy-model")

    assert model_config.resolve("RERANK", "MODEL") == "legacy-model"


def test_require_setting_names_the_variable(clean_env: pytest.MonkeyPatch) -> None:
    with pytest.raises(ModelConfigurationError, match="EMBED_ENDPOINT"):
        model_config.require_setting("EMBED", "ENDPOINT")

    clean_env.setenv("EMBED_ENDPOINT", "http://models.internal/v1")
    assert model_config.require_setting("EMBED", "ENDPOINT") == (
        "http://models.internal/v1"
    )


# --- which endpoint each role uses, and where it came from -------------------


def test_setting_source_names_the_variable_used(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("DEFAULT_MODELS_ENDPOINT", "http://a/v1")
    clean_env.setenv("EMBED_ENDPOINT", "http://b/v1")
    clean_env.setenv("BASE_URL", "http://c/v1")

    assert model_config.setting_source("EMBED", "ENDPOINT") == "EMBED_ENDPOINT"
    assert (
        model_config.setting_source("RERANK", "ENDPOINT") == "DEFAULT_MODELS_ENDPOINT"
    )
    clean_env.delenv("DEFAULT_MODELS_ENDPOINT")
    assert model_config.setting_source("RERANK", "ENDPOINT") == "BASE_URL"
    clean_env.delenv("BASE_URL")
    assert model_config.setting_source("RERANK", "ENDPOINT") == ""


def test_start_logs_each_roles_endpoint_and_source(
    clean_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clean_env.setenv("DEFAULT_MODELS_ENDPOINT", "http://chat.internal:8000/v1")
    clean_env.setenv("DEFAULT_MODELS_MODEL", "chat-model")
    clean_env.setenv("EMBED_ENDPOINT", "http://embed.internal:8001/v1")
    clean_env.setenv("EMBED_MODEL", "embed-model")
    clean_env.setenv("RERANK_ENDPOINT", "http://rerank.internal:8002/rerank")
    caplog.set_level(logging.INFO)

    model_config.require_model_configuration()

    text = caplog.text
    assert "Model role REASONING: endpoint http://chat.internal:8000/v1" in text
    assert "(from DEFAULT_MODELS_ENDPOINT)" in text
    assert (
        "Model role EMBED: endpoint http://embed.internal:8001/v1 (from EMBED_ENDPOINT)"
        in text
    )
    assert "API key not set" in text
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


def test_an_inherited_embed_or_rerank_endpoint_is_warned_about(
    clean_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clean_env.setenv("DEFAULT_MODELS_ENDPOINT", "http://chat.internal:8000/v1")
    clean_env.setenv("DEFAULT_MODELS_MODEL", "chat-model")
    caplog.set_level(logging.INFO)

    model_config.require_model_configuration()

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("EMBED_ENDPOINT is not set" in w for w in warnings)
    assert any("RERANK_ENDPOINT is not set" in w for w in warnings)
    assert not any("REASONING" in w for w in warnings)


def test_credentials_in_an_endpoint_url_are_not_logged(
    clean_env: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clean_env.setenv(
        "DEFAULT_MODELS_ENDPOINT", "http://user:s3cret@chat.internal:8000/v1?k=1"
    )
    clean_env.setenv("DEFAULT_MODELS_MODEL", "chat-model")
    caplog.set_level(logging.INFO)

    model_config.require_model_configuration()

    assert "s3cret" not in caplog.text
    assert "chat.internal:8000/v1" in caplog.text
