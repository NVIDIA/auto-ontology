# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the HMAC-authenticated Next.js-to-FastAPI identity contract."""

from __future__ import annotations

import pytest
from fastapi import HTTPException, Request

from auto_ontology.server.identity import (
    AUTH_SECRET_ENV,
    INTERNAL_AUTH_SECRET_ENV,
    INTERNAL_USER_HEADER,
    INTERNAL_USER_SIGNATURE_HEADER,
    build_internal_identity_headers,
    resolve_internal_user,
    sign_internal_user,
)

_TEST_SECRET = "test-internal-gateway-secret"


def _request(
    headers: dict[str, str] | list[tuple[str, str]],
    *,
    encoding: str = "latin-1",
) -> Request:
    items = headers.items() if isinstance(headers, dict) else headers
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/chat/completions",
            "headers": [
                (key.lower().encode("ascii"), value.encode(encoding))
                for key, value in items
            ],
        }
    )


@pytest.fixture(autouse=True)
def _clean_secret_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(INTERNAL_AUTH_SECRET_ENV, raising=False)
    monkeypatch.delenv(AUTH_SECRET_ENV, raising=False)


def test_signed_header_resolves_user(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)
    headers = build_internal_identity_headers("user-1")

    assert resolve_internal_user(_request(headers), required=True) == "user-1"


def test_auth_secret_fallback_derives_signing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(AUTH_SECRET_ENV, "better-auth-secret-42")
    headers = build_internal_identity_headers("viewer-99")

    assert resolve_internal_user(_request(headers), required=True) == "viewer-99"


def test_empty_internal_secret_falls_back_to_auth_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, "")
    monkeypatch.setenv(AUTH_SECRET_ENV, "better-auth-secret-42")
    headers = build_internal_identity_headers("admin-1")

    assert resolve_internal_user(_request(headers), required=True) == "admin-1"


def test_internal_secret_takes_precedence_over_auth_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(AUTH_SECRET_ENV, "better-auth-secret-42")
    auth_only_headers = build_internal_identity_headers("admin-1")

    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)
    with pytest.raises(HTTPException) as exc_info:
        resolve_internal_user(_request(auth_only_headers), required=True)
    assert exc_info.value.status_code == 401

    internal_headers = build_internal_identity_headers("admin-1")
    assert resolve_internal_user(_request(internal_headers), required=True) == "admin-1"


def test_missing_required_identity_is_rejected() -> None:
    with pytest.raises(HTTPException) as exc_info:
        resolve_internal_user(_request({}), required=True)

    assert exc_info.value.status_code == 401


def test_stateless_request_without_identity_remains_supported() -> None:
    assert resolve_internal_user(_request({}), required=False) is None


@pytest.mark.parametrize("required", [True, False])
def test_missing_signature_header_is_rejected(
    monkeypatch: pytest.MonkeyPatch, required: bool
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)

    with pytest.raises(HTTPException) as exc_info:
        resolve_internal_user(
            _request({INTERNAL_USER_HEADER: "admin-1"}), required=required
        )

    assert exc_info.value.status_code == 401


@pytest.mark.parametrize("bad_signature", ["", "   ", "not-a-valid-hmac"])
def test_empty_or_malformed_signature_is_rejected(
    monkeypatch: pytest.MonkeyPatch, bad_signature: str
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)

    with pytest.raises(HTTPException) as exc_info:
        resolve_internal_user(
            _request(
                {
                    INTERNAL_USER_HEADER: "user-1",
                    INTERNAL_USER_SIGNATURE_HEADER: bad_signature,
                }
            ),
            required=True,
        )

    assert exc_info.value.status_code == 401


def test_unconfigured_secret_fails_closed() -> None:
    sig = sign_internal_user("admin-1", key=b"some-other-key")

    with pytest.raises(HTTPException) as exc_info:
        resolve_internal_user(
            _request(
                {
                    INTERNAL_USER_HEADER: "admin-1",
                    INTERNAL_USER_SIGNATURE_HEADER: sig,
                }
            ),
            required=False,
        )

    assert exc_info.value.status_code == 401


def test_whitespace_only_internal_secret_fails_closed_even_with_auth_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(AUTH_SECRET_ENV, "better-auth-secret-42")
    auth_headers = build_internal_identity_headers("admin-1")

    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, "   ")
    with pytest.raises(HTTPException) as exc_info:
        resolve_internal_user(_request(auth_headers), required=True)
    assert exc_info.value.status_code == 401

    whitespace_sig = sign_internal_user("admin-1", key=b"   ")
    with pytest.raises(HTTPException) as exc_info2:
        resolve_internal_user(
            _request(
                {
                    INTERNAL_USER_HEADER: "admin-1",
                    INTERNAL_USER_SIGNATURE_HEADER: whitespace_sig,
                }
            ),
            required=True,
        )
    assert exc_info2.value.status_code == 401


def test_whitespace_only_auth_secret_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(AUTH_SECRET_ENV, " \t ")
    sig = sign_internal_user("admin-1", key=b" \t ")

    with pytest.raises(HTTPException) as exc_info:
        resolve_internal_user(
            _request(
                {
                    INTERNAL_USER_HEADER: "admin-1",
                    INTERNAL_USER_SIGNATURE_HEADER: sig,
                }
            ),
            required=True,
        )

    assert exc_info.value.status_code == 401


def test_cross_user_signature_replay_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)
    viewer_sig = sign_internal_user("viewer-1")

    with pytest.raises(HTTPException) as exc_info:
        resolve_internal_user(
            _request(
                {
                    INTERNAL_USER_HEADER: "admin-1",
                    INTERNAL_USER_SIGNATURE_HEADER: viewer_sig,
                }
            ),
            required=True,
        )

    assert exc_info.value.status_code == 401


def test_case_insensitive_http_headers_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)
    sig = sign_internal_user("admin-1")
    req = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/api/groups",
            "headers": [
                (b"x-auto-ontology-user-id", b"admin-1"),
                (b"x-auto-ontology-user-signature", sig.encode("ascii")),
            ],
        }
    )

    assert resolve_internal_user(req, required=True) == "admin-1"

    # Starlette Headers lookup is case-insensitive even if mixed-case header
    # names are supplied before ASGI normalization.
    mixed = _request(
        {
            "X-Auto-Ontology-User-Id": "admin-1",
            "X-AUTO-ONTOLOGY-USER-SIGNATURE": sig,
        }
    )
    assert resolve_internal_user(mixed, required=True) == "admin-1"


@pytest.mark.parametrize(
    "bad_user_id",
    [
        "",
        "   ",
        " user-1",
        "user-1 ",
        " user-1 ",
        "user-1\n",
        "user-1\r\n",
        "user\x001",
    ],
)
def test_padded_blank_or_control_char_user_id_is_rejected(
    monkeypatch: pytest.MonkeyPatch, bad_user_id: str
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)
    sig = sign_internal_user("user-1")

    with pytest.raises(HTTPException) as exc_info:
        resolve_internal_user(
            _request(
                {
                    INTERNAL_USER_HEADER: bad_user_id,
                    INTERNAL_USER_SIGNATURE_HEADER: sig,
                }
            ),
            required=False,
        )

    assert exc_info.value.status_code == 401


def test_non_ascii_user_id_and_signature_handled_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)
    # Valid latin-1 non-ASCII user id signed with UTF-8 digest verifies cleanly.
    headers = build_internal_identity_headers("user-é")
    assert resolve_internal_user(_request(headers), required=True) == "user-é"

    # Non-ASCII signature must return 401 cleanly (never TypeError).
    with pytest.raises(HTTPException) as exc_info:
        resolve_internal_user(
            _request(
                {
                    INTERNAL_USER_HEADER: "user-1",
                    INTERNAL_USER_SIGNATURE_HEADER: "é" * 64,
                }
            ),
            required=True,
        )
    assert exc_info.value.status_code == 401


def test_padded_or_uppercase_signature_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)
    sig = sign_internal_user("user-1")

    for variant in (f" {sig}", f"{sig} ", sig.upper()):
        with pytest.raises(HTTPException) as exc_info:
            resolve_internal_user(
                _request(
                    {
                        INTERNAL_USER_HEADER: "user-1",
                        INTERNAL_USER_SIGNATURE_HEADER: variant,
                    }
                ),
                required=True,
            )
        assert exc_info.value.status_code == 401


def test_duplicate_identity_or_signature_headers_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)
    viewer_sig = sign_internal_user("viewer-1")
    admin_sig = sign_internal_user("admin-1")

    with pytest.raises(HTTPException) as dup_user:
        resolve_internal_user(
            _request(
                [
                    (INTERNAL_USER_HEADER, "viewer-1"),
                    (INTERNAL_USER_HEADER, "admin-1"),
                    (INTERNAL_USER_SIGNATURE_HEADER, viewer_sig),
                ]
            ),
            required=True,
        )
    assert dup_user.value.status_code == 401

    with pytest.raises(HTTPException) as dup_sig:
        resolve_internal_user(
            _request(
                [
                    (INTERNAL_USER_HEADER, "admin-1"),
                    (INTERNAL_USER_SIGNATURE_HEADER, viewer_sig),
                    (INTERNAL_USER_SIGNATURE_HEADER, admin_sig),
                ]
            ),
            required=True,
        )
    assert dup_sig.value.status_code == 401


def test_dangling_signature_without_user_header_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)
    sig = sign_internal_user("user-1")

    with pytest.raises(HTTPException) as exc_info:
        resolve_internal_user(
            _request({INTERNAL_USER_SIGNATURE_HEADER: sig}), required=False
        )

    assert exc_info.value.status_code == 401


@pytest.mark.parametrize(
    ("env", "user_id", "expected_hex"),
    [
        (
            {INTERNAL_AUTH_SECRET_ENV: "super-secret-key", AUTH_SECRET_ENV: ""},
            "admin-1",
            "a7bf926f1ea579fae9b1a064a434fa7f215df562b64b1039d8f0acd91f49661d",
        ),
        (
            {
                INTERNAL_AUTH_SECRET_ENV: "super-secret-key",
                AUTH_SECRET_ENV: "other-auth-secret",
            },
            "user:special/123+é",
            "695c45dcb06f575afbd7a09e3c6d08e09902932186b0e98e68e81e4d80914919",
        ),
        (
            {INTERNAL_AUTH_SECRET_ENV: "", AUTH_SECRET_ENV: "better-auth-secret-42"},
            "admin-1",
            "f128faf46d6a4bf512c2aaf8b6116112dce7bb299c954e45a9b3ff3f0c6757bc",
        ),
        (
            {AUTH_SECRET_ENV: "better-auth-secret-42"},
            "viewer-99",
            "c8bc3b44b1b03b0593e713f072a6ce745535ae8ceb471750c637e9def2654c5e",
        ),
    ],
)
def test_matches_frontend_nodejs_hmac_vectors(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    user_id: str,
    expected_hex: str,
) -> None:
    """Pin byte-for-byte parity with Node crypto.createHmac in frontend/lib/internalIdentity.ts."""
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    assert sign_internal_user(user_id) == expected_hex
