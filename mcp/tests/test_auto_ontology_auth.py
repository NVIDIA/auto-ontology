# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verifying a token Auto Ontology issued, and telling rejection apart from an outage."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

import httpx
import pytest
from mcp.server.auth.provider import AccessToken

from auto_ontology_mcp.auto_ontology_auth import (
    API_TOKEN_CLIENT_ID,
    API_TOKEN_PROBE_PATH,
    CLIENT_ID_CLAIM,
    SCOPE_CLAIM,
    USERINFO_PATH,
    AutoOntologyTokenVerifier,
)

API_URL = "https://auto_ontology.example"
TOKEN = "opaque-token"

Handler = Callable[[httpx.Request], httpx.Response]


def _verify(
    handler: Handler, token: str = TOKEN, *, accept_api_tokens: bool = False
) -> AccessToken | None:
    verifier = AutoOntologyTokenVerifier(
        API_URL,
        timeout_s=5.0,
        transport=httpx.MockTransport(handler),
        accept_api_tokens=accept_api_tokens,
    )
    return asyncio.run(verifier.verify_token(token))


def test_a_live_grant_identifies_its_owner() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == USERINFO_PATH
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        return httpx.Response(
            200,
            json={
                "sub": "user-1",
                CLIENT_ID_CLAIM: "client-9",
                SCOPE_CLAIM: "openid profile email",
            },
        )

    access = _verify(handler)

    assert access is not None
    assert access.subject == "user-1"
    assert access.client_id == "client-9"
    assert access.scopes == ["openid", "profile", "email"]
    # Forwarded upstream verbatim, so it has to survive verification unchanged.
    assert access.token == TOKEN


def test_an_unknown_token_is_refused_not_an_error() -> None:
    # UserInfo rejects an expired or unknown bearer as invalid_token.
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid_token"})

    assert _verify(handler) is None


def test_a_body_that_is_not_json_is_refused_not_a_crash() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>signed out</html>")

    assert _verify(handler) is None


def test_a_grant_without_an_owner_is_refused() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={CLIENT_ID_CLAIM: "client-9"})

    assert _verify(handler) is None


def test_a_grant_carrying_no_scopes_still_verifies() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"sub": "user-1", CLIENT_ID_CLAIM: "c"})

    access = _verify(handler)

    assert access is not None
    assert access.scopes == []


def test_an_unreachable_auto_ontology_is_not_reported_as_a_bad_token() -> None:
    # Answering "sign in again" during an outage would send everyone through a
    # sign-in that cannot succeed either.
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream down")

    with pytest.raises(httpx.HTTPStatusError):
        _verify(handler)


# --------------------------------------------------------------------------- #
# Auto Ontology API tokens, for agents that cannot complete a browser sign-in.
# --------------------------------------------------------------------------- #

API_TOKEN = "auto_ontology_" + "x" * 48


def test_an_api_token_is_refused_unless_enabled() -> None:
    # Off by default: the prefixed token goes to UserInfo, which refuses it,
    # so a deployment's sign-in behaviour does not change underneath it.
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == USERINFO_PATH
        return httpx.Response(401, json={"error": "invalid_token"})

    assert _verify(handler, API_TOKEN) is None


def test_an_enabled_api_token_is_checked_against_auto_ontology() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == API_TOKEN_PROBE_PATH
        assert request.headers["Authorization"] == f"Bearer {API_TOKEN}"
        return httpx.Response(200, json={"calculated": True})

    access = _verify(handler, API_TOKEN, accept_api_tokens=True)

    assert access is not None
    assert access.client_id == API_TOKEN_CLIENT_ID
    assert access.scopes == []
    # Forwarded upstream verbatim, where Auto Ontology resolves its owner.
    assert access.token == API_TOKEN
    # Attributed to a digest, never to the plaintext.
    assert access.subject is not None
    assert access.subject.startswith("api-token:")
    assert API_TOKEN not in access.subject


def test_the_same_api_token_is_attributed_the_same_way() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    first = _verify(handler, API_TOKEN, accept_api_tokens=True)
    second = _verify(handler, API_TOKEN, accept_api_tokens=True)
    other = _verify(handler, API_TOKEN + "y", accept_api_tokens=True)

    assert first is not None and second is not None and other is not None
    assert first.subject == second.subject
    assert first.subject != other.subject


def test_an_api_token_whose_owner_lacks_the_probe_permission_still_verifies() -> None:
    # 403 means Auto Ontology knows the caller; each tool call is authorized
    # upstream against the owner's role regardless.
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": "Forbidden"})

    assert _verify(handler, API_TOKEN, accept_api_tokens=True) is not None


def test_a_revoked_api_token_is_refused() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "Unauthorized"})

    assert _verify(handler, API_TOKEN, accept_api_tokens=True) is None


def test_an_outage_is_not_reported_as_a_bad_api_token() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream down")

    with pytest.raises(httpx.HTTPStatusError):
        _verify(handler, API_TOKEN, accept_api_tokens=True)


def test_oauth_tokens_still_use_userinfo_when_api_tokens_are_enabled() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == USERINFO_PATH
        return httpx.Response(200, json={"sub": "user-1", CLIENT_ID_CLAIM: "c"})

    access = _verify(handler, TOKEN, accept_api_tokens=True)

    assert access is not None
    assert access.subject == "user-1"
