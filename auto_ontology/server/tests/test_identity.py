# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the trusted Next.js-to-FastAPI identity contract."""

import pytest
from fastapi import HTTPException, Request

from auto_ontology.server.identity import resolve_internal_user


def _request(headers: dict[str, str]) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/chat/completions",
            "headers": [
                (key.lower().encode("ascii"), value.encode("ascii"))
                for key, value in headers.items()
            ],
        }
    )


def test_forwarded_header_resolves_user() -> None:
    user_id = resolve_internal_user(
        _request({"x-auto-ontology-user-id": "user-1"}),
        required=True,
    )

    assert user_id == "user-1"


def test_missing_required_identity_is_rejected() -> None:
    with pytest.raises(HTTPException) as exc_info:
        resolve_internal_user(_request({}), required=True)

    assert exc_info.value.status_code == 401


def test_stateless_request_without_identity_remains_supported() -> None:
    assert resolve_internal_user(_request({}), required=False) is None


@pytest.mark.parametrize(
    ("subject", "audience", "allowed"),
    [
        ("reader", "POST /api/chat/completions", True),
        ("other", "POST /api/chat/completions", False),
        ("reader", "GET /api/connections", False),
    ],
)
def test_chat_grant_is_bound_to_user_and_route(
    monkeypatch: pytest.MonkeyPatch, subject: str, audience: str, allowed: bool
) -> None:
    from time import time

    import jwt
    from auto_ontology.infra.auth_settings import signing_key
    from auto_ontology.server.chat.router import _has_file_access

    monkeypatch.setenv("AUTH_SECRET", "fixture-secret-32-bytes-long-for-test")
    token = jwt.encode(
        {
            "iss": "auto-ontology-frontend",
            "sub": subject,
            "aud": audience,
            "iat": int(time()),
            "exp": int(time()) + 60,
        },
        signing_key(b"auto-ontology:connection-uploads:v1"),
        algorithm="HS256",
    )
    assert (
        _has_file_access(_request({"x-auto-ontology-upload-grant": token}), "reader")
        is allowed
    )
    assert not _has_file_access(_request({}), "reader")
    assert not _has_file_access(_request({"x-auto-ontology-upload-grant": token}), None)
