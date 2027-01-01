# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Settings reject an unusable environment at startup, not on first request."""

from __future__ import annotations

from urllib.parse import urlsplit

import pytest
from pytest import MonkeyPatch

from auto_ontology_mcp.config import (
    DEFAULT_CHAT_TIMEOUT_S,
    DEFAULT_PORT,
    DEFAULT_SPEC_PATH,
    DEFAULT_TIMEOUT_S,
    ConfigError,
    Settings,
    load_settings,
)

_VARS = (
    "AUTO_ONTOLOGY_API_URL",
    "AUTO_ONTOLOGY_API_TOKEN",
    "AUTO_ONTOLOGY_OPENAPI_SPEC",
    "AUTO_ONTOLOGY_MCP_HOST",
    "AUTO_ONTOLOGY_MCP_PORT",
    "AUTO_ONTOLOGY_MCP_TIMEOUT_S",
    "AUTO_ONTOLOGY_MCP_CHAT_TIMEOUT_S",
    "AUTO_ONTOLOGY_MCP_PUBLIC_URL",
    "AUTO_ONTOLOGY_API_INTERNAL_URL",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: MonkeyPatch) -> None:
    """Ignore whatever the developer happens to have exported."""
    for name in _VARS:
        monkeypatch.delenv(name, raising=False)


def test_starts_with_nothing_configured() -> None:
    # Every caller signs in for themselves, so there is no credential to supply
    # and a bare `auto-ontology-mcp` against a local Auto Ontology is a complete configuration.
    settings = load_settings()

    assert settings.api_url == "http://localhost:3000"
    assert settings.port == DEFAULT_PORT
    assert settings.timeout_s == DEFAULT_TIMEOUT_S
    assert settings.chat_timeout_s == DEFAULT_CHAT_TIMEOUT_S
    assert settings.spec_path == DEFAULT_SPEC_PATH


def test_holds_no_credential_of_its_own() -> None:
    # Guards the invariant rather than any one variable: a field for a
    # process-wide token is what would let one identity speak for everybody.
    assert not hasattr(load_settings(), "api_token")
    assert "token" not in " ".join(Settings.__dataclass_fields__)


def test_an_exported_api_token_is_ignored(monkeypatch: MonkeyPatch) -> None:
    # Anyone who used an earlier build may still have this exported. It must
    # neither be adopted as an identity nor refused at startup.
    monkeypatch.setenv("AUTO_ONTOLOGY_API_TOKEN", "auto_ontology_abc")

    assert load_settings().api_url == "http://localhost:3000"


def test_strips_trailing_slash_from_api_url(monkeypatch: MonkeyPatch) -> None:
    # httpx joins base_url with a leading-slash path, so a trailing slash here
    # would produce '//api/...' and 404 against the Next.js router.
    monkeypatch.setenv("AUTO_ONTOLOGY_API_URL", "https://auto_ontology.example.com/")

    assert load_settings().api_url == "https://auto_ontology.example.com"


def test_rejects_missing_spec(monkeypatch: MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("AUTO_ONTOLOGY_OPENAPI_SPEC", str(tmp_path / "nope.json"))

    with pytest.raises(ConfigError, match="OpenAPI spec not found"):
        load_settings()


@pytest.mark.parametrize("value", ["0", "-5", "not-a-number"])
def test_rejects_nonsense_timeouts(monkeypatch: MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("AUTO_ONTOLOGY_MCP_TIMEOUT_S", value)

    with pytest.raises(ConfigError, match="AUTO_ONTOLOGY_MCP_TIMEOUT_S"):
        load_settings()


@pytest.mark.parametrize("value", ["0", "70000", "http"])
def test_rejects_invalid_port(monkeypatch: MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("AUTO_ONTOLOGY_MCP_PORT", value)

    with pytest.raises(ConfigError, match="AUTO_ONTOLOGY_MCP_PORT"):
        load_settings()


def test_blank_values_fall_back_to_defaults(monkeypatch: MonkeyPatch) -> None:
    # Unset and empty-string are the same thing to a shell export, so an empty
    # value must not be read as "0" or as a literal blank URL.
    monkeypatch.setenv("AUTO_ONTOLOGY_MCP_PORT", "")
    monkeypatch.setenv("AUTO_ONTOLOGY_MCP_TIMEOUT_S", "  ")

    settings = load_settings()

    assert settings.port == DEFAULT_PORT
    assert settings.timeout_s == DEFAULT_TIMEOUT_S


def test_public_url_is_derived_when_unset(monkeypatch: MonkeyPatch) -> None:
    # 0.0.0.0 is the default bind address and no use to a browser.
    monkeypatch.setenv("AUTO_ONTOLOGY_MCP_PORT", "9999")

    assert load_settings().public_url == "http://localhost:9999"


def test_public_url_follows_an_explicit_host(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("AUTO_ONTOLOGY_MCP_HOST", "127.0.0.1")
    monkeypatch.setenv("AUTO_ONTOLOGY_MCP_PORT", "3003")

    # Clients compare this against the address they dialled, and '127.0.0.1' is
    # not the string 'localhost' even though it is the same interface.
    assert load_settings().public_url == "http://127.0.0.1:3003"


def test_public_url_brackets_a_raw_ipv6_host(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("AUTO_ONTOLOGY_MCP_HOST", "::1")

    public_url = load_settings().public_url

    assert public_url == "http://[::1]:3003"
    assert urlsplit(public_url).port == 3003


def test_public_url_preserves_an_already_bracketed_ipv6_host(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTO_ONTOLOGY_MCP_HOST", "[::1]")

    assert load_settings().public_url == "http://[::1]:3003"


def test_public_url_can_be_set_explicitly(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("AUTO_ONTOLOGY_MCP_PUBLIC_URL", "https://mcp.example/")

    assert load_settings().public_url == "https://mcp.example"


def test_reaches_the_api_at_its_public_url_by_default(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("AUTO_ONTOLOGY_API_URL", "https://auto_ontology.example.com")

    settings = load_settings()

    assert settings.upstream_url == "https://auto_ontology.example.com"


def test_an_internal_url_is_used_for_calls_but_not_advertised(
    monkeypatch: MonkeyPatch,
) -> None:
    # Behind a proxy the public address may not route from where this server
    # runs; callers are still sent to the public one to sign in.
    monkeypatch.setenv("AUTO_ONTOLOGY_API_URL", "https://auto_ontology.example.com")
    monkeypatch.setenv("AUTO_ONTOLOGY_API_INTERNAL_URL", "http://frontend:3000/")

    settings = load_settings()

    assert settings.api_url == "https://auto_ontology.example.com"
    assert settings.upstream_url == "http://frontend:3000"


def test_a_blank_internal_url_falls_back_to_the_public_one(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUTO_ONTOLOGY_API_URL", "https://auto_ontology.example.com")
    monkeypatch.setenv("AUTO_ONTOLOGY_API_INTERNAL_URL", "   ")

    assert load_settings().upstream_url == "https://auto_ontology.example.com"
