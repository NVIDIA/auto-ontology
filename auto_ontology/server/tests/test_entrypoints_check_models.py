# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The command-line entrypoints check the model settings, and chat builds its LLM late."""

from __future__ import annotations

import runpy
import sys

import pytest

from auto_ontology.utils.model_config import MODEL_ROLES, ModelConfigurationError


@pytest.fixture(autouse=True)
def key_and_model_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # The entrypoints load a repo .env when first imported; it must not restore
    # what is cleared below.
    monkeypatch.setattr("auto_ontology.env.load_env", lambda: None)
    for name in ("NVIDIA_API_KEY", "BASE_URL", "MODEL_NAME"):
        monkeypatch.delenv(name, raising=False)
    for prefix in ("DEFAULT_MODELS", *MODEL_ROLES):
        for field in ("ENDPOINT", "API_KEY", "MODEL"):
            monkeypatch.delenv(f"{prefix}_{field}", raising=False)
    monkeypatch.setenv("DEFAULT_MODELS_API_KEY", "nvapi-secret-token")
    monkeypatch.setenv("DEFAULT_MODELS_MODEL", "local-model")


def test_the_semantic_cli_refuses_to_run_without_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.semantic.__main__ import main

    monkeypatch.setattr(sys, "argv", ["semantic", "--database-name", "db"])

    with pytest.raises(ModelConfigurationError, match="REASONING_ENDPOINT"):
        main()


def test_the_pii_values_entrypoint_refuses_to_run_without_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("auto_ontology.env.load_env", lambda: None)

    with pytest.raises(ModelConfigurationError, match="ENDPOINT"):
        runpy.run_module("auto_ontology.semantic.pii_values", run_name="__main__")


def test_the_chat_router_builds_no_client_when_it_is_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[str] = []
    from auto_ontology.utils import llm_invoke

    monkeypatch.setattr(
        llm_invoke, "get_llm_client", lambda **_kw: built.append("r") or object()
    )
    monkeypatch.setattr(
        llm_invoke,
        "get_non_reasoning_llm_client",
        lambda **_kw: built.append("n") or object(),
    )
    for name in [m for m in sys.modules if m == "auto_ontology.server.chat.router"]:
        monkeypatch.delitem(sys.modules, name)

    import auto_ontology.server.chat.router as router

    assert built == []
    assert router._get_chart_llm() is not None
    assert built == ["n"]
