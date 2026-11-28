# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Both services refuse to start while a model endpoint is not set."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI

from auto_ontology.utils.model_config import MODEL_ROLES, ModelConfigurationError


@pytest.fixture(autouse=True)
def no_model_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    # The entrypoints load a repo .env when first imported; it must not restore
    # what is cleared below.
    monkeypatch.setattr("auto_ontology.env.load_env", lambda: None)
    for prefix in ("DEFAULT_MODELS", *MODEL_ROLES):
        for field in ("ENDPOINT", "API_KEY", "MODEL"):
            monkeypatch.delenv(f"{prefix}_{field}", raising=False)
    for name in ("NVIDIA_API_KEY", "BASE_URL", "MODEL_NAME"):
        monkeypatch.delenv(name, raising=False)


def _enter(lifespan, app: FastAPI) -> None:
    async def run() -> None:
        async with lifespan(app):
            pass

    asyncio.run(run())


def test_the_api_server_refuses_to_start_without_model_endpoints() -> None:
    from auto_ontology.server.__main__ import lifespan

    with pytest.raises(ModelConfigurationError, match="REASONING_ENDPOINT"):
        _enter(lifespan, FastAPI())


def test_the_ingestion_service_refuses_to_start_without_model_endpoints() -> None:
    from auto_ontology.ingestion_service.__main__ import lifespan

    with pytest.raises(ModelConfigurationError, match="RERANK_MODEL"):
        _enter(lifespan, FastAPI())
