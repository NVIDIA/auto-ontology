# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""With an endpoint missing, nothing is sent anywhere, whatever is imported or built.

Every network attempt is caught below the HTTP libraries: a name lookup or a
socket connect. An operator who sets a key and a model but forgets an endpoint
must not find the key sent to a hosted default.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.utils import embedding, llm_invoke, rerank
from auto_ontology.utils.model_config import MODEL_ROLES, ModelConfigurationError

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def attempts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Record, and refuse, every name lookup and socket connect."""
    seen: list[tuple[str, str]] = []

    def lookup(host: Any, *_args: Any, **_kwargs: Any) -> Any:
        seen.append(("dns", str(host)))
        raise OSError("network blocked by the test")

    def connect(_self: Any, address: Any) -> Any:
        seen.append(("connect", str(address)))
        raise OSError("network blocked by the test")

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    monkeypatch.setattr(socket.socket, "connect", connect)
    return seen


@pytest.fixture
def key_and_model_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mistake: a key and a model are set, every endpoint is forgotten."""
    for role in ("DEFAULT_MODELS", *MODEL_ROLES):
        for field in ("ENDPOINT", "API_KEY", "MODEL"):
            monkeypatch.delenv(f"{role}_{field}", raising=False)
    for name in ("NVIDIA_API_KEY", "BASE_URL", "MODEL_NAME", "NVIDIA_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DEFAULT_MODELS_API_KEY", "nvapi-secret-token")
    monkeypatch.setenv("DEFAULT_MODELS_MODEL", "my-local-model")


def test_the_recorder_sees_a_connection_attempt(
    attempts: list[tuple[str, str]],
) -> None:
    # The control: a recorder that cannot see traffic would make the rest pass.
    with pytest.raises(OSError):
        socket.getaddrinfo("example.invalid", 443)

    assert attempts == [("dns", "example.invalid")]


def test_importing_the_server_sends_nothing_when_an_endpoint_is_missing() -> None:
    """The import path, in a fresh interpreter so nothing is already imported."""
    script = """
import json, os, socket, sys
seen = []
def lookup(host, *a, **k):
    seen.append(["dns", str(host)]); raise OSError("blocked")
def connect(self, address):
    seen.append(["connect", str(address)]); raise OSError("blocked")
import dotenv
# A developer's own .env must not fill in what this test deleted.
dotenv.load_dotenv = lambda *a, **k: False
socket.getaddrinfo = lookup
socket.socket.connect = connect
for name in list(os.environ):
    if name.startswith(("DEFAULT_MODELS", "REASONING", "NON_REASONING", "EMBED",
                        "RERANK", "NVIDIA", "BASE_URL", "MODEL_NAME")):
        del os.environ[name]
os.environ["DEFAULT_MODELS_API_KEY"] = "nvapi-secret-token"
os.environ["DEFAULT_MODELS_MODEL"] = "my-local-model"
sys.path.insert(0, sys.argv[1])
import auto_ontology.server.__main__
import auto_ontology.ingestion_service.__main__
print(json.dumps(seen))
"""
    done = subprocess.run(
        [sys.executable, "-c", script, str(_REPO_ROOT)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == []


@pytest.mark.parametrize(
    "build",
    [
        llm_invoke.get_llm_client,
        llm_invoke.get_non_reasoning_llm_client,
        lambda: llm_invoke.get_llm_client(model="openai/some-model"),
        lambda: llm_invoke.get_non_reasoning_llm_client(model="azure/some-model"),
        embedding.get_embed_params,
        rerank.get_rerank_kwargs,
    ],
)
def test_no_client_is_built_without_an_endpoint(
    attempts: list[tuple[str, str]], key_and_model_only: None, build: Any
) -> None:
    with pytest.raises(ModelConfigurationError, match="ENDPOINT"):
        build()

    assert attempts == []


@pytest.mark.parametrize("model", ["", "  ", "my-local-model", "openai/x"])
@pytest.mark.parametrize("base_url", ["", "   "])
def test_the_builder_refuses_a_blank_endpoint_even_when_called_directly(
    attempts: list[tuple[str, str]], model: str, base_url: str
) -> None:
    with pytest.raises(ModelConfigurationError):
        llm_invoke._build_client(
            model=model,
            api_key="nvapi-secret-token",
            base_url=base_url,
            temperature=0.0,
            max_tokens=16,
        )

    assert attempts == []


def test_the_builder_refuses_a_blank_model(attempts: list[tuple[str, str]]) -> None:
    with pytest.raises(ModelConfigurationError):
        llm_invoke._build_client(
            model=" ",
            api_key="k",
            base_url="http://models.internal:8000/v1",
            temperature=0.0,
            max_tokens=16,
        )

    assert attempts == []


def test_a_blank_embedding_endpoint_is_refused_before_any_request(
    attempts: list[tuple[str, str]],
) -> None:
    params = embedding.EmbedParams(
        model_name="m", embed_invoke_url=" ", api_key="nvapi-secret-token"
    )

    with pytest.raises(ModelConfigurationError):
        embedding.embed_texts(["text"], params, "passage")

    assert attempts == []


def test_a_blank_rerank_endpoint_is_refused_before_any_request(
    attempts: list[tuple[str, str]],
) -> None:
    with pytest.raises(ModelConfigurationError):
        rerank.rerank_hits(
            "q",
            [{"text": "a"}],
            rerank_invoke_url="",
            model_name="m",
            api_key="nvapi-secret-token",
        )

    assert attempts == []


def test_the_nvidia_client_polls_only_the_configured_server(
    monkeypatch: pytest.MonkeyPatch, attempts: list[tuple[str, str]]
) -> None:
    for name in ("NVIDIA_BASE_URL", "NVIDIA_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    client = llm_invoke._build_client(
        model="my-local-model",
        api_key="",
        base_url="http://models.internal:8000/v1",
        temperature=0.0,
        max_tokens=16,
    )

    assert client._client.polling_url_tmpl.startswith("http://models.internal:8000/")
    assert "nvidia.com" not in client._client.polling_url_tmpl
    assert client._client.base_url == "http://models.internal:8000/v1"
    assert attempts == []
