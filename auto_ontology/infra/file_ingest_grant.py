# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authorize a Settings notification for one saved database-file revision."""

from time import time

import jwt

from auto_ontology.infra.auth_settings import signing_key

HEADER = "x-auto-ontology-file-ingest-grant"
_ISSUER = "auto-ontology-backend"
_AUDIENCE = "POST /ingest"


def issue_grant(name: str, revision: str) -> str:
    now = int(time())
    return jwt.encode(
        {
            "iss": _ISSUER,
            "aud": _AUDIENCE,
            "sub": name,
            "revision": revision,
            "iat": now,
            "exp": now + 60,
        },
        signing_key(b"auto-ontology:file-ingestion:v1"),
        algorithm="HS256",
    )


def granted_revision(name: str, token: str | None) -> str | None:
    if not token:
        return None
    try:
        claims = jwt.decode(
            token,
            signing_key(b"auto-ontology:file-ingestion:v1"),
            algorithms=["HS256"],
            issuer=_ISSUER,
            audience=_AUDIENCE,
            subject=name,
            options={"require": ["iss", "aud", "sub", "revision", "iat", "exp"]},
        )
    except jwt.InvalidTokenError as exc:
        raise ValueError("Invalid file ingestion grant.") from exc
    revision = claims["revision"]
    if not isinstance(revision, str) or not revision:
        raise ValueError("Invalid file ingestion revision.")
    return revision
