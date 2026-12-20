# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prove that a request to a backend service came from the trusted gateway.

The Next.js app is the only authenticated entry point. It tells the backend
who the caller is in ``x-auto-ontology-user-id``, and that header means
nothing on its own: anyone who can reach the port can write it. This module
adds the missing proof. Every request must also carry a token that only the
services holding ``AUTH_SECRET`` can compute, and a request without it is
refused before any route runs.

The token is not ``AUTH_SECRET`` itself. It is an HMAC of a fixed label keyed
by the secret, so a leaked token does not leak the session signing key, and
the two uses of the one secret stay separate. The frontend derives it the
same way in ``frontend/lib/server/gatewayAuth.ts``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from collections.abc import Iterable

from starlette.types import ASGIApp, Receive, Scope, Send

logger = logging.getLogger(__name__)

GATEWAY_TOKEN_HEADER = "x-auto-ontology-gateway-token"

# Only ASCII whitespace is trimmed from the secret. ``str.strip()`` and
# JavaScript's ``trim()`` disagree about other characters (U+FEFF, the
# \x1c-\x1f separators), and a secret that trimmed differently on each side
# would give each a different key. Must match ``SECRET_PADDING`` in the frontend.
_SECRET_PADDING = " \t\r\n"

# Changing the label rotates every token without touching AUTH_SECRET. It must
# match ``LABEL`` in the frontend module.
_LABEL = b"auto-ontology-gateway-v1"


def gateway_token() -> str | None:
    """The token for this deployment, or ``None`` when ``AUTH_SECRET`` is unset."""
    secret = (os.environ.get("AUTH_SECRET") or "").strip(_SECRET_PADDING)
    if not secret:
        return None
    return hmac.new(secret.encode(), _LABEL, hashlib.sha256).hexdigest()


def gateway_headers() -> dict[str, str]:
    """Headers a service sends to prove it is part of the deployment."""
    token = gateway_token()
    return {GATEWAY_TOKEN_HEADER: token} if token else {}


def require_gateway_secret() -> None:
    """Refuse to start a service that could not tell who is allowed to call it."""
    if gateway_token() is None:
        raise RuntimeError(
            "AUTH_SECRET is not set. The backend authenticates the gateway with a "
            "key derived from it, so without it every request would be refused."
        )


class GatewayAuthMiddleware:
    """Answer 401 to any HTTP request that lacks the gateway token.

    A WebSocket connection is held to the same rule and refused before it is
    accepted, so a socket route added later is not open by default. Only the
    lifespan scope passes untouched.

    Written against the raw ASGI interface rather than ``BaseHTTPMiddleware``
    so streamed responses (chat) pass through untouched. *exempt_paths* are
    matched exactly, for HTTP only; they are the liveness and readiness
    probes, which carry no credentials and return nothing but a status.
    """

    def __init__(self, app: ASGIApp, exempt_paths: Iterable[str] = ()) -> None:
        self.app = app
        self.exempt_paths = frozenset(exempt_paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope["type"]
        if kind not in ("http", "websocket") or (
            kind == "http" and scope["path"] in self.exempt_paths
        ):
            await self.app(scope, receive, send)
            return

        expected = gateway_token()
        supplied = ""
        for name, value in scope["headers"]:
            if name == GATEWAY_TOKEN_HEADER.encode():
                supplied = value.decode("latin-1")
                break

        # Both sides as bytes, so a non-ASCII header cannot raise from the
        # comparison. No expected token (secret unset) refuses everything.
        if expected is not None and hmac.compare_digest(
            supplied.encode(), expected.encode()
        ):
            await self.app(scope, receive, send)
            return

        logger.warning(
            "Refused %s %s: missing or invalid gateway token",
            scope.get("method", "WEBSOCKET"),
            scope["path"],
        )
        if kind == "websocket":
            # Closing before accepting is answered as an HTTP 403 handshake.
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps({"detail": "Gateway authentication required"}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
