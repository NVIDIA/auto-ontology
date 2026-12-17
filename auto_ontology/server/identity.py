# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read and verify identities forwarded by the Next.js gateway.

Lives at the top of ``auto_ontology.server`` rather than under ``chat``, where it started:
the header is a property of the gateway every router sits behind, and chat was
only the first feature to need a caller's name. Tags, owners, groups, and edit
authorization read it too.

Forwarded user identities are authenticated with an HMAC-SHA256 signature over
the caller's user id so that a forged ``x-auto-ontology-user-id`` header cannot
impersonate another account even if FastAPI is reachable on the host or cluster
network.
"""

from __future__ import annotations

import hashlib
import hmac
import os

from fastapi import HTTPException, Request

INTERNAL_USER_HEADER = "x-auto-ontology-user-id"
INTERNAL_USER_SIGNATURE_HEADER = "x-auto-ontology-user-signature"
INTERNAL_AUTH_SECRET_ENV = "AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET"
AUTH_SECRET_ENV = "AUTH_SECRET"

_DERIVED_KEY_LABEL = b"auto-ontology-internal-identity-v1"
_SIGNATURE_PREFIX = b"auto-ontology-internal-user:v1:"


def _is_valid_user_id(user_id: str) -> bool:
    """Return True when *user_id* is non-empty, untrimmed-clean, and free of controls."""
    if not user_id or user_id != user_id.strip():
        return False
    return not any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in user_id)


def _resolve_signing_key() -> bytes | None:
    """Resolve the HMAC signing key for internal gateway identity headers.

    Uses ``AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET`` when explicitly configured.
    When that variable is unset or empty, derives a domain-separated key from
    ``AUTH_SECRET`` so standard Compose and Helm deployments authenticate
    internal hops out of the box without reusing Better Auth's raw secret.
    Returns ``None`` when no usable secret is configured (including when a
    secret variable is set to whitespace only), which causes verification to
    fail closed.
    """
    raw_internal = os.environ.get(INTERNAL_AUTH_SECRET_ENV)
    if raw_internal is not None and raw_internal != "":
        stripped = raw_internal.strip()
        if not stripped:
            return None
        return stripped.encode("utf-8")

    raw_auth = os.environ.get(AUTH_SECRET_ENV)
    if raw_auth is not None:
        stripped = raw_auth.strip()
        if stripped:
            return hmac.new(
                stripped.encode("utf-8"),
                _DERIVED_KEY_LABEL,
                hashlib.sha256,
            ).digest()

    return None


def sign_internal_user(user_id: str, *, key: bytes | None = None) -> str:
    """Compute the lowercase hex HMAC-SHA256 signature binding *user_id*."""
    if not _is_valid_user_id(user_id):
        raise ValueError("Invalid internal user id")
    signing_key = _resolve_signing_key() if key is None else key
    if not signing_key:
        raise RuntimeError(
            f"Cannot sign internal user identity: neither {INTERNAL_AUTH_SECRET_ENV} "
            f"nor {AUTH_SECRET_ENV} is configured"
        )
    return hmac.new(
        signing_key,
        _SIGNATURE_PREFIX + user_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def build_internal_identity_headers(
    user_id: str, *, key: bytes | None = None
) -> dict[str, str]:
    """Return signed gateway identity headers for *user_id*."""
    return {
        INTERNAL_USER_HEADER: user_id,
        INTERNAL_USER_SIGNATURE_HEADER: sign_internal_user(user_id, key=key),
    }


def resolve_internal_user(request: Request, *, required: bool) -> str | None:
    """Return the verified Auto Ontology user id supplied by the Next.js gateway.

    When identity headers are present, the ``x-auto-ontology-user-signature``
    HMAC-SHA256 digest must match ``x-auto-ontology-user-id`` under the shared
    internal signing key; forged, malformed, duplicated, unsigned, or
    unverifiable headers are always rejected with 401.

    Direct callers on endpoints that explicitly allow anonymous access
    (``required=False``) may omit both headers.
    """
    user_headers = request.headers.getlist(INTERNAL_USER_HEADER)
    sig_headers = request.headers.getlist(INTERNAL_USER_SIGNATURE_HEADER)

    if len(user_headers) > 1 or len(sig_headers) > 1:
        raise HTTPException(status_code=401, detail="Invalid internal identity headers")

    if not user_headers:
        if sig_headers:
            raise HTTPException(
                status_code=401, detail="Invalid internal identity headers"
            )
        if required:
            raise HTTPException(
                status_code=401, detail="Authenticated conversation required"
            )
        return None

    user_id = user_headers[0]
    if not _is_valid_user_id(user_id):
        raise HTTPException(status_code=401, detail="Invalid internal identity headers")

    if not sig_headers:
        raise HTTPException(
            status_code=401, detail="Missing internal identity signature"
        )

    signature = sig_headers[0]
    if not signature or signature != signature.strip() or not signature.isascii():
        raise HTTPException(
            status_code=401, detail="Invalid internal identity signature"
        )

    signing_key = _resolve_signing_key()
    if signing_key is None:
        raise HTTPException(
            status_code=401,
            detail="Internal identity verification is not configured",
        )

    expected = sign_internal_user(user_id, key=signing_key)
    if not hmac.compare_digest(signature.encode("utf-8"), expected.encode("ascii")):
        raise HTTPException(
            status_code=401, detail="Invalid internal identity signature"
        )

    return user_id


__all__ = [
    "AUTH_SECRET_ENV",
    "INTERNAL_AUTH_SECRET_ENV",
    "INTERNAL_USER_HEADER",
    "INTERNAL_USER_SIGNATURE_HEADER",
    "build_internal_identity_headers",
    "resolve_internal_user",
    "sign_internal_user",
]
