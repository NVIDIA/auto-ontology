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


def require_file_grant(request: Request) -> str:
    """Verify the frontend checked permission for this exact method and route."""
    return verify_file_grant(request, resource=request.url.path.rstrip("/"))


def verify_file_grant(request: Request, *, resource: str) -> str:
    """Return the subject of a frontend grant for the method and expected resource."""
    try:
        key = signing_key(b"auto-ontology:connection-uploads:v1")
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from exc
    try:
        claims = jwt.decode(
            request.headers.get("x-auto-ontology-upload-grant", ""),
            key,
            algorithms=["HS256"],
            issuer="auto-ontology-frontend",
            audience=f"{request.method} {resource}",
            options={"require": ["exp", "iat", "sub", "aud", "iss"]},
        )
        return claims["sub"]
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            403,
            "The connection permission grant is missing or invalid. Verify the "
            "shared authentication secret on the frontend and API.",
        ) from exc


__all__ = [
    "require_file_grant",
    "verify_file_grant",
    "INTERNAL_USER_HEADER",
    "resolve_internal_user",
]
