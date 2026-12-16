# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sign-in, where Auto Ontology itself is the authorization server.

This server could instead sit between the client and the deployment's identity
provider. That works, but it has to be told a client id, a client secret, and a
redirect URI that someone registered with that provider first — a ticket for
every deployment, and a secret to hold and rotate. Auto Ontology already knows how to sign
a person in, including through SSO, so it does, and this server carries no
credentials at all.

What that buys, concretely:

* Nothing to configure beyond pointing at Auto Ontology. Clients register themselves
  through dynamic client registration, which Auto Ontology supports and most corporate
  providers do not, so no redirect URI is ever registered by hand.
* No secret on disk here, and no secret to rotate.
* The registrations and grants live in Auto Ontology's database, so replicas share them
  and a restart does not sign anyone out.
* Revocation is Auto Ontology's: deleting the grant, banning the user, or changing their
  role takes effect on the next call.

The token a caller presents is one Auto Ontology minted, so verifying it is a question
only Auto Ontology can answer — hence the round trip below. There is no local signature to
check: these tokens are opaque by design, which also means they leak nothing if
logged. The same token is then forwarded upstream unchanged, where
``frontend/auth/resolve-user.ts`` resolves it to its owner.

Unattended agents have no browser to complete that sign-in. With
``AUTO_ONTOLOGY_MCP_ACCEPT_API_TOKENS`` on, a caller may instead present its own
Auto Ontology API token as the bearer. This is still a per-caller credential,
not one the server holds: the token is checked against Auto Ontology, forwarded
unchanged, and every call runs as the token's owner with that owner's role.
"""

from __future__ import annotations

import hashlib

import httpx
from fastmcp.server.auth.auth import AccessToken, RemoteAuthProvider, TokenVerifier
from fastmcp.utilities.logging import get_logger
from pydantic import AnyHttpUrl

from auto_ontology_mcp.config import Settings

logger = get_logger(__name__)

# Better Auth 1.7's OAuth Provider validates a bearer at UserInfo without
# requiring this resource server to hold client credentials. Auto Ontology adds the
# issuing client and granted scope as private claims for FastMCP's AccessToken.
USERINFO_PATH = "/api/auth/oauth2/userinfo"
CLIENT_ID_CLAIM = "urn:auto-ontology:oauth:client_id"
SCOPE_CLAIM = "urn:auto-ontology:oauth:scope"

# Auto Ontology API tokens (user menu -> API Tokens) carry this prefix, and
# Auto Ontology's resolve-user claims any bearer that has it as an API token.
# OAuth access tokens never do, so the prefix alone says which check applies.
API_TOKEN_PREFIX = "auto_ontology_"

# UserInfo knows nothing about API tokens, so they are checked against an
# ordinary authenticated route instead: a cheap read that resolves the caller
# the same way every other `/api/...` route does. 401 means Auto Ontology does
# not recognise the token; 403 means it does, and the owner merely lacks this
# route's permission, which is still a valid identity — each tool call is
# authorized upstream against the owner's role anyway.
API_TOKEN_PROBE_PATH = "/api/semantic-compilation/status"

# Attributed to API-token sessions in place of an OAuth client id, which an
# API token does not have.
API_TOKEN_CLIENT_ID = "auto-ontology-api-token"


class AutoOntologyTokenVerifier(TokenVerifier):
    """Validates a token by asking Auto Ontology whether it still stands.

    A rejected token returns ``None`` so the caller is told to sign in again.
    A Auto Ontology that cannot be reached raises instead: an outage is not an expired
    token, and answering "unauthenticated" would send everyone through a
    sign-in that cannot succeed either.
    """

    def __init__(
        self,
        api_url: str,
        timeout_s: float,
        transport: httpx.AsyncBaseTransport | None = None,
        accept_api_tokens: bool = False,
    ) -> None:
        super().__init__()
        self._api_url = api_url
        self._timeout_s = timeout_s
        self._accept_api_tokens = accept_api_tokens
        # A short-lived client of its own rather than the one the tools share:
        # that one rewrites the Authorization header to the caller's credential,
        # which is the very thing being checked here. `transport` is a seam for
        # tests.
        self._transport = transport

    async def verify_token(self, token: str) -> AccessToken | None:
        # With API tokens disabled, a prefixed token still goes to UserInfo,
        # which refuses it exactly as before this option existed.
        if self._accept_api_tokens and token.startswith(API_TOKEN_PREFIX):
            return await self._verify_api_token(token)
        return await self._verify_oauth_token(token)

    async def _verify_api_token(self, token: str) -> AccessToken | None:
        """Accept an Auto Ontology API token if Auto Ontology still honours it.

        The token is forwarded upstream unchanged by ``CallerAuth``, where
        resolve-user maps it to its owner on every call, so revoking the token
        or banning the owner takes effect on the next call, as with OAuth.
        """
        async with httpx.AsyncClient(
            base_url=self._api_url,
            timeout=self._timeout_s,
            transport=self._transport,
        ) as client:
            response = await client.get(
                API_TOKEN_PROBE_PATH, headers={"Authorization": f"Bearer {token}"}
            )

        if response.status_code >= 500:
            response.raise_for_status()

        if response.status_code not in (200, 403):
            logger.debug("Auto Ontology rejected an API token")
            return None

        # The probe does not name the owner, and the plaintext must not become
        # an identifier that ends up in logs, so the session is attributed to a
        # digest: stable per token, useless to anyone who reads it.
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
        return AccessToken(
            token=token,
            client_id=API_TOKEN_CLIENT_ID,
            scopes=[],
            subject=f"api-token:{digest}",
        )

    async def _verify_oauth_token(self, token: str) -> AccessToken | None:
        async with httpx.AsyncClient(
            base_url=self._api_url,
            timeout=self._timeout_s,
            transport=self._transport,
        ) as client:
            response = await client.get(
                USERINFO_PATH, headers={"Authorization": f"Bearer {token}"}
            )

        if response.status_code >= 500:
            response.raise_for_status()

        # Unknown, expired, or revoked tokens receive a 4xx response. Anything
        # unparseable is treated the same way: a body we cannot read is not an
        # identity, and raising here would turn a refusal into a server error.
        try:
            user_info = response.json() if response.status_code == 200 else None
        except ValueError:
            user_info = None

        if not isinstance(user_info, dict) or not user_info.get("sub"):
            logger.debug("Auto Ontology rejected an access token")
            return None

        # Space-separated per RFC 6749, and absent when the grant carries none.
        scopes = str(user_info.get(SCOPE_CLAIM) or "").split()

        return AccessToken(
            token=token,
            # The client that was granted the token, which FastMCP uses to
            # attribute the session. Registration guarantees it.
            client_id=str(user_info.get(CLIENT_ID_CLAIM) or "unknown"),
            scopes=scopes,
            subject=str(user_info["sub"]),
        )


def build_auto_ontology_auth(settings: Settings) -> RemoteAuthProvider:
    """Advertise Auto Ontology as the authorization server for this MCP server.

    Publishing Auto Ontology's URL here is the whole handshake: a client that gets a 401
    reads this server's protected-resource metadata, finds Auto Ontology, discovers Auto Ontology's
    endpoints, registers itself, and sends the user to Auto Ontology's ordinary login
    page — which already knows how to do SSO.
    """
    return RemoteAuthProvider(
        token_verifier=AutoOntologyTokenVerifier(
            settings.api_url,
            timeout_s=settings.timeout_s,
            accept_api_tokens=settings.accept_caller_api_keys,
        ),
        authorization_servers=[AnyHttpUrl(settings.api_url)],
        base_url=settings.public_url,
        resource_name="Auto Ontology",
    )


def auto_ontology_access_token() -> str | None:
    """The token this request was authenticated with, to forward to Auto Ontology.

    Read back from FastMCP rather than off the incoming header so that what is
    forwarded is the token that actually passed verification.
    """

    # Imported here because it resolves request state: at module scope it would
    # bind at import time, outside any request.
    from fastmcp.server.dependencies import get_access_token

    try:
        token = get_access_token()
    except Exception:
        # Raised when there is no authenticated request in scope, which is a
        # normal state rather than a fault.
        return None

    return getattr(token, "token", None) or None


__all__ = [
    "API_TOKEN_CLIENT_ID",
    "API_TOKEN_PREFIX",
    "API_TOKEN_PROBE_PATH",
    "CLIENT_ID_CLAIM",
    "AutoOntologyTokenVerifier",
    "SCOPE_CLAIM",
    "USERINFO_PATH",
    "build_auto_ontology_auth",
    "auto_ontology_access_token",
]
