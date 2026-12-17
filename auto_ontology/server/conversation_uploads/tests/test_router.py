# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The conversation-upload routes: who may write, and how outcomes map to HTTP.

The service is replaced; its decisions are pinned in ``test_service.py``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.dal.conversation_uploads import DeletedUpload
from auto_ontology.server import owners
from auto_ontology.server.conversation_uploads import router as uploads_router
from auto_ontology.server.conversation_uploads import service
from auto_ontology.server.identity import (
    INTERNAL_AUTH_SECRET_ENV,
    INTERNAL_USER_HEADER,
    build_internal_identity_headers,
)

_TEST_SECRET = "conversation-uploads-test-secret"


@pytest.fixture(autouse=True)
def _internal_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, _TEST_SECRET)


UPLOAD = {
    "id": "u1",
    "database_name": "launch_plan",
    "conversation_id": "launch_plan",
    "file_name": "Launch Plan.json",
    "size_bytes": 12,
    "turns": 2,
    "status": "ingested",
    "error": None,
    "uploaded_by": "admin-1",
    "uploaded_at": datetime(2026, 12, 7, tzinfo=timezone.utc),
    "graph_built_at": None,
    "origin": "upload",
}

#: An app chat's memory, private to the user who had the chat.
CHAT = {
    **UPLOAD,
    "id": "chat-1",
    "conversation_id": "app:7f0c",
    "file_name": "App chat 7f0c",
    "uploaded_by": "user-7",
    "origin": "app",
}


@pytest.fixture(autouse=True)
def stored(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    """The upload rows the routes look up by id; tests add or remove rows."""
    rows = {UPLOAD["id"]: UPLOAD, CHAT["id"]: CHAT}
    monkeypatch.setattr(uploads_router.uploads_dal, "get_upload", rows.get)
    return rows


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(uploads_router.router, prefix="/api")
    return TestClient(app)


@pytest.fixture
def role(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The caller's role; admin unless a test says otherwise."""
    current = ["admin"]
    monkeypatch.setattr(
        owners.postgres_dal, "get_user_role", lambda _user_id: current[0]
    )
    return current


def _post(client: TestClient, *, data: dict[str, str] | None = None, **kw: Any):
    return client.post(
        "/api/conversation-uploads",
        files={"file": ("Launch Plan.json", b'{"chat": []}', "application/json")},
        data=data or {},
        headers=build_internal_identity_headers("admin-1"),
        **kw,
    )


def test_an_admin_upload_is_ingested_and_returned(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = MagicMock(return_value=UPLOAD)
    monkeypatch.setattr(service, "upload_conversation", upload)

    response = _post(client, data={"database_name": "Sales"}, params={"replace": True})

    assert response.status_code == 201
    assert response.json()["data"]["status"] == "ingested"
    upload.assert_called_once_with(
        raw=b'{"chat": []}',
        file_name="Launch Plan.json",
        database_name="Sales",
        conversation_id=None,
        replace=True,
        uploaded_by="admin-1",
    )


def test_a_viewer_cannot_upload(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    role[0] = "viewer"
    upload = MagicMock()
    monkeypatch.setattr(service, "upload_conversation", upload)

    assert _post(client).status_code == 403
    upload.assert_not_called()


def test_an_upload_with_no_user_is_refused(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The uploader owns the transcript, so an upload must say who that is."""
    upload = MagicMock()
    monkeypatch.setattr(service, "upload_conversation", upload)
    monkeypatch.setattr(uploads_router, "enforce_edit", lambda *_: None)

    response = client.post(
        "/api/conversation-uploads",
        files={"file": ("Launch Plan.json", b'{"chat": []}', "application/json")},
    )

    assert response.status_code == 401
    upload.assert_not_called()


def test_a_file_over_the_limit_is_refused_before_parsing(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, "MAX_UPLOAD_BYTES", 4)
    upload = MagicMock()
    monkeypatch.setattr(service, "upload_conversation", upload)

    assert _post(client).status_code == 413
    upload.assert_not_called()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (service.InvalidUploadError("not JSON"), 422),
        (service.ConversationExistsError("scope", "c1"), 409),
        (service.UploadInProgressError("scope", "c1"), 409),
        (service.IngestFailedError({"error": "embedding failed"}), 502),
    ],
)
def test_service_outcomes_map_to_statuses(
    client: TestClient,
    role: list[str],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    status: int,
) -> None:
    monkeypatch.setattr(service, "upload_conversation", MagicMock(side_effect=error))

    response = _post(client)

    assert response.status_code == status
    assert response.json()["detail"] == str(error)


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (service.ConversationExistsError("scope", "c1"), "exists"),
        (service.UploadInProgressError("scope", "c1"), "in_progress"),
        (service.UploadLostError("scope", "c1"), "lost"),
        (service.ConversationOwnedError("scope", "c1"), "owned"),
    ],
)
def test_a_conflict_says_whether_replacing_would_get_past_it(
    client: TestClient,
    role: list[str],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    code: str,
) -> None:
    monkeypatch.setattr(service, "upload_conversation", MagicMock(side_effect=error))

    response = _post(client)

    assert response.status_code == 409
    assert response.json() == {"detail": str(error), "code": code}


def test_a_narrower_conflict_keeps_its_code(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    class Replaced(service.UploadLostError):
        pass

    error = Replaced("scope", "c1")
    monkeypatch.setattr(service, "upload_conversation", MagicMock(side_effect=error))

    response = _post(client)

    assert response.status_code == 409
    assert response.json() == {"detail": str(error), "code": "lost"}


def test_scheduling_fields_stay_out_of_the_response(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    row = {**UPLOAD, "build_heartbeat_at": None, "build_claimed_at": None}
    monkeypatch.setattr(uploads_router.uploads_dal, "list_uploads", lambda: [row])

    listed = client.get(
        "/api/conversation-uploads",
        headers=build_internal_identity_headers("admin-1"),
    ).json()["data"][0]

    assert "build_heartbeat_at" not in listed
    assert "build_claimed_at" not in listed


def test_uploads_are_listed_with_a_count(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(uploads_router.uploads_dal, "list_uploads", lambda: [UPLOAD])

    body = client.get(
        "/api/conversation-uploads",
        headers=build_internal_identity_headers("admin-1"),
    ).json()

    assert body["count"] == 1
    assert body["data"][0]["id"] == "u1"


def test_app_chat_memory_is_listed_only_to_its_owner(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        uploads_router.uploads_dal, "list_uploads", lambda: [UPLOAD, CHAT]
    )

    def listed(user: str) -> list[str]:
        headers = build_internal_identity_headers(user)
        body = client.get("/api/conversation-uploads", headers=headers).json()
        assert body["count"] == len(body["data"])
        return [row["id"] for row in body["data"]]

    assert listed("user-7") == ["u1", "chat-1"]
    assert listed("admin-1") == ["u1"]


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/conversation-uploads/chat-1"),
        ("post", "/api/conversation-uploads/chat-1/rebuild"),
        ("delete", "/api/conversation-uploads/chat-1"),
    ],
)
def test_another_users_app_chat_memory_is_not_found(
    client: TestClient,
    role: list[str],
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
) -> None:
    """Managing uploads is no say over someone else's chats."""
    for name in ("rebuild_conversation_graph", "delete_conversation_upload"):
        monkeypatch.setattr(service, name, lambda *_a, **_k: pytest.fail("acted"))

    response = getattr(client, method)(
        path, headers=build_internal_identity_headers("admin-1")
    )

    assert response.status_code == 404


def test_the_owner_may_delete_their_app_chat_memory(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    deleted = DeletedUpload(
        database_name="launch_plan", conversation_id="app:7f0c", scope_removed=False
    )
    monkeypatch.setattr(service, "delete_conversation_upload", lambda _id: deleted)

    response = client.delete(
        "/api/conversation-uploads/chat-1",
        headers=build_internal_identity_headers("user-7"),
    )

    assert response.status_code == 200
    assert response.json()["data"]["conversation_id"] == "app:7f0c"


def test_reading_a_missing_upload_is_404(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(uploads_router.uploads_dal, "get_upload", lambda _id: None)

    assert (
        client.get(
            "/api/conversation-uploads/nope",
            headers=build_internal_identity_headers("admin-1"),
        ).status_code
        == 404
    )


def test_unauthenticated_and_forged_requests_are_rejected(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(uploads_router.uploads_dal, "list_uploads", lambda: [UPLOAD])

    assert client.get("/api/conversation-uploads").status_code == 401
    assert (
        client.get(
            "/api/conversation-uploads",
            headers={INTERNAL_USER_HEADER: "admin-1"},
        ).status_code
        == 401
    )


def test_deleting_reports_whether_the_scope_went_too(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        service,
        "delete_conversation_upload",
        lambda _id: DeletedUpload(
            database_name="launch_plan", conversation_id="c1", scope_removed=True
        ),
    )

    response = client.delete(
        "/api/conversation-uploads/u1",
        headers=build_internal_identity_headers("admin-1"),
    )

    assert response.status_code == 200
    assert response.json()["data"] == {
        "database_name": "launch_plan",
        "conversation_id": "c1",
        "scope_removed": True,
    }


def test_a_viewer_cannot_delete(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    role[0] = "viewer"
    delete = MagicMock()
    monkeypatch.setattr(service, "delete_conversation_upload", delete)

    response = client.delete(
        "/api/conversation-uploads/u1",
        headers=build_internal_identity_headers("viewer-1"),
    )

    assert response.status_code == 403
    delete.assert_not_called()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (service.UploadInProgressError("scope", "c1"), 409),
        (service.VectorCleanupError("pgvector down"), 502),
    ],
)
def test_a_delete_that_cannot_happen_yet_says_why(
    client: TestClient,
    role: list[str],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    status: int,
) -> None:
    monkeypatch.setattr(
        service, "delete_conversation_upload", MagicMock(side_effect=error)
    )

    response = client.delete(
        "/api/conversation-uploads/u1",
        headers=build_internal_identity_headers("admin-1"),
    )

    assert response.status_code == status
    assert response.json()["detail"] == str(error)


def _rebuild(client: TestClient, user: str = "admin-1"):
    return client.post(
        "/api/conversation-uploads/u1/rebuild",
        headers=build_internal_identity_headers(user),
    )


def test_a_rebuild_is_accepted_and_returns_the_queued_upload(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    queued = {**UPLOAD, "status": "ingested"}
    monkeypatch.setattr(service, "rebuild_conversation_graph", lambda _id: queued)

    response = _rebuild(client)

    assert response.status_code == 202
    assert response.json()["data"]["status"] == "ingested"


@pytest.mark.parametrize(
    ("outcome", "status"),
    [
        (service.UploadInProgressError("scope", "c1"), 409),
        (service.NotBuildableError("no ingested turns"), 409),
        (None, 404),
    ],
)
def test_a_rebuild_that_cannot_happen_says_why(
    client: TestClient,
    role: list[str],
    monkeypatch: pytest.MonkeyPatch,
    outcome: Exception | None,
    status: int,
) -> None:
    monkeypatch.setattr(
        service,
        "rebuild_conversation_graph",
        MagicMock(side_effect=outcome) if outcome else MagicMock(return_value=None),
    )

    assert _rebuild(client).status_code == status


def test_a_viewer_cannot_rebuild(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    role[0] = "viewer"
    rebuild = MagicMock()
    monkeypatch.setattr(service, "rebuild_conversation_graph", rebuild)

    assert _rebuild(client, "viewer-1").status_code == 403
    rebuild.assert_not_called()


def test_deleting_a_missing_upload_is_404(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, "delete_conversation_upload", lambda _id: None)

    response = client.delete(
        "/api/conversation-uploads/nope",
        headers=build_internal_identity_headers("admin-1"),
    )

    assert response.status_code == 404
