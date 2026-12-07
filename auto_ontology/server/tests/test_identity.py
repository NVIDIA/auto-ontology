# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the trusted Next.js-to-FastAPI identity contract."""

import asyncio
from time import time
from unittest.mock import Mock
from uuid import uuid4

import jwt
import pytest
from fastapi import HTTPException, Request

from auto_ontology.infra.auth_settings import signing_key
from auto_ontology.server.identity import require_file_grant, resolve_internal_user


def _request(
    headers: dict[str, str], method: str = "POST", path: str = "/api/chat/completions"
) -> Request:
    return Request(
        {
            "type": "http",
            "method": method,
            "path": path,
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


def _grant(subject: str, audience: str, conversation_id: str | None = None) -> str:
    return jwt.encode(
        {
            "iss": "auto-ontology-frontend",
            "sub": subject,
            **(
                {"conversation_id": conversation_id}
                if conversation_id is not None
                else {}
            ),
            "aud": audience,
            "iat": int(time()),
            "exp": int(time()) + 60,
        },
        signing_key(b"auto-ontology:connection-uploads:v1"),
        algorithm="HS256",
    )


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
    from auto_ontology.server.chat.router import _has_file_access

    monkeypatch.setenv("AUTH_SECRET", "fixture-secret-32-bytes-long-for-test")
    token = _grant(subject, audience)
    assert (
        _has_file_access(_request({"x-auto-ontology-upload-grant": token}), "reader")
        is allowed
    )
    assert not _has_file_access(_request({}), "reader")
    assert not _has_file_access(_request({"x-auto-ontology-upload-grant": token}), None)


@pytest.mark.parametrize(
    "grant", ["owner", "another conversation", "another reader", None]
)
def test_watch_authorizes_the_conversation_before_streaming(
    monkeypatch: pytest.MonkeyPatch, grant: str | None
) -> None:
    from auto_ontology.server.chat import router

    monkeypatch.setenv("AUTH_SECRET", "fixture-secret-32-bytes-long-for-test")
    conversation_id = uuid4()
    slot = Mock()
    stream = Mock(return_value=iter(()))
    monkeypatch.setattr(router, "_active_slots", {f"reader:{conversation_id}": slot})
    monkeypatch.setattr(router, "_stream_slot", stream)
    headers = {"x-auto-ontology-user-id": "reader"}
    if grant:
        selected = uuid4() if grant == "another conversation" else conversation_id
        subject = "different-reader" if grant == "another reader" else "reader"
        headers["x-auto-ontology-upload-grant"] = _grant(
            subject, "GET /api/chat/watch", str(selected).upper()
        )
    request = _request(headers, "GET", "/api/chat/watch")
    if grant == "owner":
        assert (
            asyncio.run(router.chat_watch(conversation_id, request)).status_code == 200
        )
        stream.assert_called_once_with(slot)
    else:
        with pytest.raises(HTTPException) as denied:
            asyncio.run(router.chat_watch(conversation_id, request))
        assert denied.value.status_code == 403
        stream.assert_not_called()


@pytest.mark.parametrize(
    "proof", [None, "stateless", "different conversation", "watch", "invalid id"]
)
def test_persistent_turn_requires_write_grant_before_loading_history(
    monkeypatch: pytest.MonkeyPatch, proof: str | None
) -> None:
    from auto_ontology.server.chat import router

    monkeypatch.setenv("AUTH_SECRET", "fixture-secret-32-bytes-long-for-test")
    monkeypatch.setattr(router, "semantic_layer_calculated", lambda: True)
    pool, prepare = Mock(), Mock()
    monkeypatch.setattr(router, "get_pool", pool)
    monkeypatch.setattr(router, "prepare_conversation", prepare)
    conversation_id = uuid4()
    headers = {"x-auto-ontology-user-id": "reader"}
    if proof:
        selected = {
            "stateless": None,
            "different conversation": str(uuid4()),
            "watch": str(conversation_id),
            "invalid id": "invalid",
        }[proof]
        audience = (
            "GET /api/chat/watch" if proof == "watch" else "POST /api/chat/completions"
        )
        headers["x-auto-ontology-upload-grant"] = _grant("reader", audience, selected)
    followup = router.ChatRequest(
        question="Continue the example", conversation_id=conversation_id
    )
    with pytest.raises(HTTPException) as denied:
        asyncio.run(router.chat_completions(followup, _request(headers)))
    assert denied.value.status_code == 403
    pool.assert_not_called()
    prepare.assert_not_called()


@pytest.mark.parametrize("name", ["sales#1", "sales?1", "sales%23"])
@pytest.mark.parametrize(
    ("method", "suffix"), [("PUT", ""), ("DELETE", "/versions/fixture")]
)
def test_file_grant_preserves_decoded_database_name(
    monkeypatch: pytest.MonkeyPatch, name: str, method: str, suffix: str
) -> None:
    monkeypatch.setenv("AUTH_SECRET", "fixture-secret-32-bytes-long-for-test")
    path = f"/api/connections/{name}{suffix}"
    token = _grant("manager", f"{method} {path}")
    request = _request({"x-auto-ontology-upload-grant": token}, method, path)
    assert require_file_grant(request) == "manager"


@pytest.mark.parametrize("proof", ["cancel", "watch", "other conversation", None])
def test_cancel_checks_conversation_grant_before_releasing_slot(
    monkeypatch: pytest.MonkeyPatch, proof: str | None
) -> None:
    from auto_ontology.server.chat import router

    monkeypatch.setenv("AUTH_SECRET", "fixture-secret-32-bytes-long-for-test")
    conversation_id = uuid4()
    slot, release = Mock(), Mock()
    slots = {f"reader:{conversation_id}": slot}
    monkeypatch.setattr(router, "_active_slots", slots)
    monkeypatch.setattr(router, "_release", release)
    headers = {"x-auto-ontology-user-id": "reader"}
    if proof:
        selected = uuid4() if proof == "other conversation" else conversation_id
        audience = (
            "GET /api/chat/watch" if proof == "watch" else "POST /api/chat/cancel"
        )
        headers["x-auto-ontology-upload-grant"] = _grant(
            "reader", audience, str(selected)
        )
    request = _request(headers, "POST", "/api/chat/cancel")
    if proof == "cancel":
        assert asyncio.run(router.chat_cancel(conversation_id, request)) == {
            "cancelled": True
        }
        slot.cancelled.set.assert_called_once()
        release.assert_called_once_with(slot)
        slots.clear()
        assert asyncio.run(router.chat_cancel(conversation_id, request)) == {
            "cancelled": False
        }
    else:
        with pytest.raises(HTTPException) as denied:
            asyncio.run(router.chat_cancel(conversation_id, request))
        assert denied.value.status_code == 403
        release.assert_not_called()
        slot.cancelled.set.assert_not_called()
