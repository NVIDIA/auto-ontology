# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared bearer-token authentication for the ingestion service HTTP API.

The ingestion service exposes destructive and resource-intensive operational
endpoints (``/ingest``, ``/ingest/delete``, ``/semantic/reset``,
``/semantic/compile``, ``/semantic/stop``, ``/conversations/graph/build``, and
``/semantic/status``) intended exclusively for calls from the Auto Ontology API
server. Both processes share ``INGESTION_SERVICE_AUTH_TOKEN`` and authenticate
every operational request via ``Authorization: Bearer <token>``.

Health probes (``/health`` and ``/health/live``) remain unauthenticated so
container and Kubernetes liveness/readiness checks keep working without
credentials.
"""

from __future__ import annotations

import hmac
import logging
import os

from fastapi import HTTPException, Request, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

logger = logging.getLogger(__name__)

INGESTION_AUTH_TOKEN_ENV = "INGESTION_SERVICE_AUTH_TOKEN"

_bearer_scheme = HTTPBearer(
    auto_error=False,
    description=(
        "Shared service-to-service bearer token configured via "
        f"{INGESTION_AUTH_TOKEN_ENV}."
    ),
)


def get_ingestion_auth_token() -> str | None:
    """Return the configured shared ingestion bearer token, or ``None`` if unset.

    Surrounding whitespace (for example a trailing newline in a mounted secret
    file) is stripped. Empty, whitespace-only, non-ASCII, control-character, or
    whitespace-containing values are treated as unconfigured so blank or
    malformed secrets fail closed rather than matching empty headers or
    breaking outbound HTTP requests.
    """
    raw = os.environ.get(INGESTION_AUTH_TOKEN_ENV)
    if raw is None:
        return None
    token = raw.strip()
    if not token or not all(0x21 <= ord(ch) <= 0x7E for ch in token):
        return None
    return token


def build_ingestion_auth_headers() -> dict[str, str]:
    """Return the ``Authorization`` header for outbound ingestion calls.

    Returns an empty dict when ``INGESTION_SERVICE_AUTH_TOKEN`` is unconfigured
    so callers never emit a malformed ``Bearer `` header.
    """
    token = get_ingestion_auth_token()
    if token is None:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _extract_strict_bearer_token(request: Request) -> str | None:
    """Extract a bearer token strictly from a single ``Authorization`` header.

    Unlike FastAPI's ``HTTPBearer`` (which strips whitespace from credentials),
    this rejects duplicate ``Authorization`` headers, non-Bearer schemes, empty
    tokens, and leading/trailing whitespace around the token value.
    """
    values = request.headers.getlist("authorization")
    if len(values) != 1:
        return None
    raw = values[0]
    scheme, sep, token = raw.partition(" ")
    if sep != " " or scheme.lower() != "bearer" or not token:
        return None
    return token


async def require_ingestion_auth(
    request: Request,
    _credentials: HTTPAuthorizationCredentials | None = Security(_bearer_scheme),
) -> None:
    """FastAPI dependency enforcing bearer-token auth on ingestion endpoints.

    Fails closed with HTTP 503 when ``INGESTION_SERVICE_AUTH_TOKEN`` is unset
    or invalid, and rejects missing, malformed, or non-matching bearer tokens
    with HTTP 401 using constant-time comparison.
    """
    expected = get_ingestion_auth_token()
    if expected is None:
        logger.warning(
            "Rejecting %s %s: %s is not configured",
            request.method,
            request.url.path,
            INGESTION_AUTH_TOKEN_ENV,
        )
        raise HTTPException(
            status_code=503,
            detail="Ingestion service authentication is not configured",
        )

    presented = _extract_strict_bearer_token(request)
    if presented is None or not hmac.compare_digest(
        presented.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing ingestion service credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )


__all__ = [
    "INGESTION_AUTH_TOKEN_ENV",
    "build_ingestion_auth_headers",
    "get_ingestion_auth_token",
    "require_ingestion_auth",
]
