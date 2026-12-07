# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read identities forwarded by the trusted private Next.js gateway.

Lives at the top of ``auto_ontology.server`` rather than under ``chat``, where it started:
the header is a property of the gateway every router sits behind, and chat was
only the first feature to need a caller's name. Tags read it too, to record who
created and last renamed one.
"""

from __future__ import annotations

from uuid import UUID

import jwt
from fastapi import HTTPException, Request

from auto_ontology.infra.auth_settings import signing_key

INTERNAL_USER_HEADER = "x-auto-ontology-user-id"


def resolve_internal_user(request: Request, *, required: bool) -> str | None:
    """Return the Auto Ontology user id supplied by the trusted private gateway.

    Direct callers that do not use conversation persistence may omit these
    headers. FastAPI must not be publicly reachable because the header is not
    independently authenticated here.
    """

    user_id = (request.headers.get(INTERNAL_USER_HEADER) or "").strip()
    if user_id:
        return user_id

    if required:
        raise HTTPException(
            status_code=401, detail="Authenticated conversation required"
        )
    return None


def _verified_grant(request: Request) -> dict:
    """Verify the frontend assertion for this request's method and route."""
    try:
        key = signing_key(b"auto-ontology:connection-uploads:v1")
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from exc
    try:
        return jwt.decode(
            request.headers.get("x-auto-ontology-upload-grant", ""),
            key,
            algorithms=["HS256"],
            issuer="auto-ontology-frontend",
            # The ASGI path is already decoded. Reparsing it as a URL would
            # treat literal '#' and '?' in a database name as URL delimiters.
            audience=f"{request.method} {request.scope['path'].rstrip('/')}",
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        )
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            403,
            "The connection permission grant is missing or invalid. Verify the "
            "shared authentication secret on the frontend and API.",
        ) from exc


def require_file_grant(request: Request) -> str:
    """Verify the frontend checked permission for this exact method and route."""
    return _verified_grant(request)["sub"]


def require_conversation_grant(request: Request, conversation_id: UUID) -> str:
    """Verify the gateway authorized this user to act on this conversation."""
    user_id = resolve_internal_user(request, required=True)
    claims = _verified_grant(request)
    granted = claims.get("conversation_id")
    try:
        matches = isinstance(granted, str) and UUID(granted) == conversation_id
    except ValueError:
        matches = False
    if not matches or claims["sub"] != user_id:
        raise HTTPException(403, "A grant for this user and conversation is required.")
    return claims["sub"]


__all__ = [
    "require_file_grant",
    "require_conversation_grant",
    "INTERNAL_USER_HEADER",
    "resolve_internal_user",
]
