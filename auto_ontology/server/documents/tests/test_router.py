# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The uploaded-file routes: who may do what, and how outcomes map to HTTP.

The conversation service and the hand-over to the ingestion service are
replaced. What is decided about a file is pinned in ``test_service.py``.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

from auto_ontology.dal.conversation_uploads import DeletedUpload
from auto_ontology.dal.documents import DeletedDocument, DocumentInProgressError
from auto_ontology.dal.uploaded_files import UPLOADS_SCOPE
from auto_ontology.documents import (
    evidence,  # noqa: F401 -- registers the reader the tests replace
    limits,
)
from auto_ontology.retrieval.evidence import READERS, Excerpt, Reference
from auto_ontology.server import owners
from auto_ontology.server.conversation_uploads import service
from auto_ontology.server.documents import router as files_router
from auto_ontology.server.documents import service as files_service
from auto_ontology.server.ingestion import proxy

_USER_HEADER = "x-auto-ontology-user-id"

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

DOCUMENT = {
    "id": "d1",
    "database_id": "db1",
    "database_name": "sales",
    "document_key": "k1",
    "replaces_id": None,
    "has_update": False,
    "name": "Q3.pdf",
    "file_name": "Q3.pdf",
    "file_type": "pdf",
    "size_bytes": 99,
    "sha256": "abc",
    "status": "ready",
    "error": None,
    "parser": "nemotron",
    "parser_version": "3.5",
    "embedding_model": "embedder",
    "page_count": 3,
    "chunk_count": 3,
    "chunks_reused": 0,
    "picture_count": 0,
    "pictures_read": 0,
    "pictures_skipped": 0,
    "uploaded_by": "admin-2",
    "uploaded_at": datetime(2026, 12, 8, tzinfo=timezone.utc),
    "claimed_at": None,
    "heartbeat_at": None,
}

PUBLIC_UPLOAD = {
    "id": "u1",
    "kind": "conversation",
    "name": "launch_plan",
    "file_name": "Launch Plan.json",
    "file_type": "JSON",
    "size_bytes": 12,
    "status": "ingested",
    "error": None,
    "uploaded_by": "admin-1",
    "uploaded_at": "2026-12-07T00:00:00Z",
    "conversation": {
        "conversation_id": "launch_plan",
        "turns": 2,
        "graph_built_at": None,
        "origin": "upload",
    },
    "document": None,
}

PUBLIC_DOCUMENT = {
    "id": "d1",
    "kind": "document",
    "name": "Q3.pdf",
    "file_name": "Q3.pdf",
    "file_type": "PDF",
    "size_bytes": 99,
    "status": "ready",
    "error": None,
    "uploaded_by": "admin-2",
    "uploaded_at": "2026-12-08T00:00:00Z",
    "conversation": None,
    "document": {
        "document_key": "k1",
        "replaces_id": None,
        "has_update": False,
        "page_count": 3,
        "chunk_count": 3,
        "chunks_reused": 0,
        "picture_count": 0,
        "pictures_read": 0,
        "pictures_skipped": 0,
        "parser": "nemotron",
        "parser_version": "3.5",
        "embedding_model": "embedder",
    },
}

TRANSCRIPT = b'{"messages": [{"role": "user", "content": "hi"}]}'


@pytest.fixture(autouse=True)
def stored(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    """The upload rows the routes look up by id; tests add or remove rows."""
    rows = {UPLOAD["id"]: UPLOAD, CHAT["id"]: CHAT}
    monkeypatch.setattr(files_router.uploads_dal, "get_upload", rows.get)
    monkeypatch.setattr(
        files_router.documents_dal, "get_document", {DOCUMENT["id"]: DOCUMENT}.get
    )
    return rows


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(files_router.router, prefix="/api")
    return TestClient(app, headers={_USER_HEADER: "admin-1"})


@pytest.fixture(autouse=True)
def role(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The caller's role; admin unless a test says otherwise."""
    current = ["admin"]
    monkeypatch.setattr(
        owners.postgres_dal, "get_user_role", lambda _user_id: current[0]
    )
    return current


def _post(client: TestClient, *, data: dict[str, str] | None = None, **kw: Any):
    return client.post(
        "/api/documents",
        files={"file": ("Launch Plan.json", TRANSCRIPT, "application/json")},
        data=data or {},
        headers={_USER_HEADER: "admin-1"},
        **kw,
    )


def test_an_admin_upload_is_ingested_and_returned(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = MagicMock(return_value=UPLOAD)
    monkeypatch.setattr(service, "upload_conversation", upload)

    response = _post(client, params={"replace": True})

    assert response.status_code == 201
    assert response.json()["data"]["status"] == "ingested"
    upload.assert_called_once_with(
        raw=TRANSCRIPT,
        file_name="Launch Plan.json",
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
    monkeypatch.setattr(files_router, "enforce_edit", lambda *_: None)

    response = client.post(
        "/api/documents",
        files={"file": ("Launch Plan.json", TRANSCRIPT, "application/json")},
        headers={_USER_HEADER: ""},
    )

    assert response.status_code == 401
    upload.assert_not_called()


def test_a_file_over_the_limit_is_refused_before_parsing(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(limits, "MAX_UPLOAD_BYTES", 4)
    upload = MagicMock()
    monkeypatch.setattr(service, "upload_conversation", upload)

    assert _post(client).status_code == 413
    upload.assert_not_called()


def test_a_body_far_over_the_limit_is_read_but_not_stored(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stored, it would fill the disk before the handler could refuse it."""
    monkeypatch.setattr(limits, "MAX_UPLOAD_BYTES", 4)
    stored = 0
    write = UploadFile.write

    async def counted(file: UploadFile, data: bytes) -> None:
        nonlocal stored
        stored += len(data)
        await write(file, data)

    monkeypatch.setattr(UploadFile, "write", counted)
    sent = 0

    def body() -> Iterator[bytes]:
        nonlocal sent
        yield (
            b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.txt"\r\n\r\n'
        )
        for _ in range(64):
            sent += 1
            yield b"a" * 65536
        yield b"\r\n--b--\r\n"

    response = client.post(
        "/api/documents",
        content=body(),
        headers={"Content-Type": "multipart/form-data; boundary=b"},
    )

    assert response.status_code == 413
    assert "The file is larger than" in response.json()["detail"]
    assert sent == 64
    assert stored <= 1024 * 1024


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
        (service.AmbiguousScopeError("plan.json", ["a", "b"]), "ambiguous"),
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


SUMMARY = {"file_types": ["JSON"], "states": ["ingested"], "processing": 1}


@pytest.fixture
def listing(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    """The DAL reads the list route makes, answering with one upload."""
    calls = {
        "page_files": MagicMock(return_value=[{**UPLOAD, "kind": "conversation"}]),
        "count_files": MagicMock(return_value=7),
        "files_summary": MagicMock(return_value=SUMMARY),
    }
    for name, mock in calls.items():
        monkeypatch.setattr(files_router.files_dal, name, mock)
    monkeypatch.setattr(files_service, "unavailable_types", lambda: ["PDF"])
    return calls


def test_scheduling_fields_stay_out_of_the_response(
    client: TestClient, listing: dict[str, MagicMock]
) -> None:
    row = {
        **UPLOAD,
        "kind": "conversation",
        "build_heartbeat_at": None,
        "build_claimed_at": None,
    }
    listing["page_files"].return_value = [row]

    listed = client.get("/api/documents").json()["data"][0]

    assert "build_heartbeat_at" not in listed
    assert "build_claimed_at" not in listed


def test_an_unpaged_list_is_its_own_total(
    client: TestClient, listing: dict[str, MagicMock]
) -> None:
    body = client.get("/api/documents").json()

    assert body == {
        "data": [PUBLIC_UPLOAD],
        "count": 1,
        "total": 1,
        **SUMMARY,
        "unavailable_types": ["PDF"],
    }
    listing["count_files"].assert_not_called()


def test_a_page_is_read_with_its_filters_and_counted(
    client: TestClient, listing: dict[str, MagicMock]
) -> None:
    body = client.get(
        "/api/documents",
        params={
            "query": "plan",
            "kinds": "document,conversation",
            "file_types": "JSON, none,",
            "states": "ready,ingest_failed",
            "sort_by": "uploaded_by",
            "descending": "false",
            "skip": 10,
            "limit": 10,
        },
    ).json()

    filters = {
        "search": "plan",
        "kinds": ["document", "conversation"],
        "file_types": ["JSON", "none"],
        "states": ["ready", "ingest_failed"],
    }
    listing["page_files"].assert_called_once_with(
        **filters, sort_by="uploaded_by", descending=False, skip=10, limit=10
    )
    listing["count_files"].assert_called_once_with(**filters)
    assert (body["count"], body["total"]) == (1, 7)


def test_an_unknown_sort_is_refused(
    client: TestClient, listing: dict[str, MagicMock]
) -> None:
    response = client.get("/api/documents", params={"sort_by": "turns"})

    assert response.status_code == 422
    listing["page_files"].assert_not_called()


def test_an_unknown_state_is_refused(
    client: TestClient, listing: dict[str, MagicMock]
) -> None:
    response = client.get("/api/documents", params={"states": "ready,readyy"})

    assert response.status_code == 422
    assert "readyy" in response.json()["detail"]
    listing["page_files"].assert_not_called()


def test_file_types_are_read_in_upper_case(
    client: TestClient, listing: dict[str, MagicMock]
) -> None:
    client.get("/api/documents", params={"file_types": "csv,none,Json"})

    assert listing["page_files"].call_args.kwargs["file_types"] == [
        "CSV",
        "none",
        "JSON",
    ]


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/documents/chat-1"),
        ("post", "/api/documents/chat-1/rebuild"),
        ("delete", "/api/documents/chat-1"),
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

    response = getattr(client, method)(path, headers={_USER_HEADER: "admin-1"})

    assert response.status_code == 404


def test_the_owner_may_delete_their_app_chat_memory(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    deleted = DeletedUpload(
        database_name="launch_plan", conversation_id="app:7f0c", scope_removed=False
    )
    monkeypatch.setattr(service, "delete_conversation_upload", lambda _id: deleted)

    response = client.delete("/api/documents/chat-1", headers={_USER_HEADER: "user-7"})

    assert response.status_code == 200
    assert response.json()["data"]["id"] == "chat-1"


def test_reading_a_missing_upload_is_404(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(files_router.uploads_dal, "get_upload", lambda _id: None)

    assert client.get("/api/documents/nope").status_code == 404


def test_deleting_a_transcript_says_what_went(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        service,
        "delete_conversation_upload",
        lambda _id: DeletedUpload(
            database_name="launch_plan", conversation_id="c1", scope_removed=True
        ),
    )

    response = client.delete("/api/documents/u1", headers={_USER_HEADER: "admin-1"})

    assert response.status_code == 200
    assert response.json()["data"] == {
        "id": "u1",
        "kind": "conversation",
    }


def test_a_viewer_cannot_delete(
    client: TestClient, role: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    role[0] = "viewer"
    delete = MagicMock()
    monkeypatch.setattr(service, "delete_conversation_upload", delete)

    response = client.delete("/api/documents/u1", headers={_USER_HEADER: "viewer-1"})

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

    response = client.delete("/api/documents/u1", headers={_USER_HEADER: "admin-1"})

    assert response.status_code == status
    assert response.json()["detail"] == str(error)


def _rebuild(client: TestClient, user: str = "admin-1"):
    return client.post("/api/documents/u1/rebuild", headers={_USER_HEADER: user})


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

    response = client.delete("/api/documents/nope", headers={_USER_HEADER: "admin-1"})

    assert response.status_code == 404


@pytest.mark.parametrize("path", ["u1", "d1"])
def test_reading_a_file_needs_the_permission(
    client: TestClient, role: list[str], path: str
) -> None:
    role[0] = "viewer"

    for url in (
        f"/api/documents/{path}",
        "/api/documents",
        f"/api/documents/{path}/chunks",
    ):
        assert client.get(url).status_code == 403
    search = client.get("/api/documents/search", params={"query": "q"})
    assert search.status_code == 403


@pytest.mark.parametrize("kept", [DOCUMENT, UPLOAD], ids=["document", "transcript"])
def test_a_file_read_alone_says_its_delete_died(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, kept: dict[str, Any]
) -> None:
    deleting = {**kept, "status": "deleting"}
    is_document = kept is DOCUMENT
    monkeypatch.setattr(
        files_router.documents_dal,
        "get_document",
        lambda _: deleting if is_document else None,
    )
    monkeypatch.setattr(files_router.uploads_dal, "get_upload", lambda _: deleting)
    asked = MagicMock(return_value="It did not finish.")
    monkeypatch.setattr(files_router.files_dal, "shown_error", asked)

    data = client.get(f"/api/documents/{kept['id']}").json()["data"]

    assert (data["status"], data["error"]) == ("deleting", "It did not finish.")
    asked.assert_called_once_with(
        "document" if is_document else "conversation", kept["id"]
    )


def test_either_kind_is_read_by_its_id(client: TestClient) -> None:
    assert client.get("/api/documents/u1").json() == {"data": PUBLIC_UPLOAD}
    assert client.get("/api/documents/d1").json() == {"data": PUBLIC_DOCUMENT}


@pytest.mark.parametrize("user", ["admin-1", "user-7"])
def test_a_transcript_of_any_other_origin_is_hidden(
    client: TestClient, stored: dict[str, dict[str, Any]], user: str
) -> None:
    """Even from the user it names: an origin is shown only once it is allowed."""
    stored["s1"] = {**CHAT, "id": "s1", "origin": "slack"}
    headers = {_USER_HEADER: user}

    assert client.get("/api/documents/s1", headers=headers).status_code == 404
    assert client.delete("/api/documents/s1", headers=headers).status_code == 404
    rebuild = client.post("/api/documents/s1/rebuild", headers=headers)
    assert rebuild.status_code == 404


def test_an_unknown_kind_is_refused(
    client: TestClient, listing: dict[str, MagicMock]
) -> None:
    response = client.get("/api/documents", params={"kinds": "document,video"})

    assert response.status_code == 422
    assert "video" in response.json()["detail"]
    listing["page_files"].assert_not_called()


def _post_document(client: TestClient, **kw: Any):
    return client.post(
        "/api/documents",
        files={"file": ("notes.txt", b"some notes", "text/plain")},
        **kw,
    )


@pytest.fixture
def handed_over(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    send = MagicMock(return_value=proxy.QueuedDocument(DOCUMENT, created=True))
    monkeypatch.setattr(proxy, "send_document", send)
    return send


@pytest.mark.parametrize(("created", "status"), [(True, 202), (False, 200)])
def test_a_document_is_accepted_or_was_there_already(
    client: TestClient, handed_over: MagicMock, created: bool, status: int
) -> None:
    handed_over.return_value = proxy.QueuedDocument(DOCUMENT, created=created)

    response = _post_document(client, params={"replace": True})

    assert response.status_code == status
    assert response.json() == {"data": PUBLIC_DOCUMENT}
    sent = handed_over.call_args.args[1]
    assert (sent.name, sent.database_name) == ("notes.txt", UPLOADS_SCOPE)
    assert (sent.uploaded_by, sent.replace) == ("admin-1", True)


@pytest.mark.parametrize("code", ["exists", "in_progress"])
def test_a_document_conflict_keeps_its_code(
    client: TestClient, handed_over: MagicMock, code: str
) -> None:
    handed_over.side_effect = proxy.DocumentRefusedError(409, "It is there.", code)

    response = _post_document(client)

    assert response.status_code == 409
    assert response.json() == {"detail": "It is there.", "code": code}


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (proxy.DocumentRefusedError(413, "Too large.", None), 413),
        (proxy.IngestionUnavailableError("It is down."), 503),
    ],
)
def test_a_failed_hand_over_is_told(
    client: TestClient, handed_over: MagicMock, error: Exception, status: int
) -> None:
    handed_over.side_effect = error

    response = _post_document(client)

    assert response.status_code == status
    assert response.json()["detail"] == str(error)


def test_a_file_that_is_not_read_is_refused(
    client: TestClient, handed_over: MagicMock
) -> None:
    response = client.post(
        "/api/documents", files={"file": ("a.exe", b"MZ\x00", "application/pdf")}
    )

    assert response.status_code == 422
    handed_over.assert_not_called()


def test_a_document_has_no_graph_to_rebuild(client: TestClient) -> None:
    assert client.post("/api/documents/d1/rebuild").status_code == 422


def test_a_documents_chunks_are_paged(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunks = [
        {
            "id": f"c{i}",
            "document_id": "d1",
            "ordinal": i,
            "kind": "text",
            "content": f"part {i}",
            "locator": {"page": i + 1},
            "content_hash": "h",
        }
        for i in range(3)
    ]
    monkeypatch.setattr(files_router.documents_dal, "get_chunks", lambda _id: chunks)

    body = client.get("/api/documents/d1/chunks", params={"skip": 1, "limit": 1}).json()

    assert body == {
        "data": [
            {
                "id": "c1",
                "ordinal": 1,
                "kind": "text",
                "content": "part 1",
                "locator": {"page": 2},
            }
        ],
        "count": 1,
        "total": 3,
    }
    assert client.get("/api/documents/d1/chunks").json()["count"] == 3


def test_a_transcript_has_no_chunks(client: TestClient) -> None:
    assert client.get("/api/documents/u1/chunks").status_code == 422
    assert client.get("/api/documents/chat-1/chunks").status_code == 404


def test_deleting_a_document_says_what_went(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        files_service,
        "delete_document",
        lambda _id: DeletedDocument("sales", ["d1"], ["c1"], scope_removed=True),
    )

    assert client.delete("/api/documents/d1").json() == {
        "data": {
            "id": "d1",
            "kind": "document",
        }
    }


@pytest.mark.parametrize(
    ("outcome", "status"),
    [
        (DocumentInProgressError("sales", "Q3.pdf"), 409),
        (service.VectorCleanupError("pgvector down"), 502),
        (None, 404),
    ],
)
def test_a_document_that_cannot_be_deleted_says_why(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    outcome: Exception | None,
    status: int,
) -> None:
    delete = MagicMock(side_effect=outcome) if outcome else lambda _id: None
    monkeypatch.setattr(files_service, "delete_document", delete)

    assert client.delete("/api/documents/d1").status_code == status


def test_search_answers_with_every_field_of_a_hit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    @dataclass(frozen=True)
    class Hit:
        document_id: str = "d1"
        document_key: str = "k1"
        name: str = "Q3.pdf"
        file_name: str = "Q3.pdf"
        ordinal: int = 1
        label: str = "Q3.pdf, page 2"
        locator: dict[str, Any] = field(default_factory=lambda: {"page": 2})
        content: str = "Revenue rose."
        content_hash: str = "h"
        score: float = 0.5

    search = MagicMock(return_value=[Hit()])
    module = types.ModuleType("auto_ontology.documents.search")
    module.search_documents = search  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)

    response = client.get(
        "/api/documents/search",
        params={"query": "revenue", "k": 3},
    )

    assert response.json() == {"data": [asdict(Hit())]}
    search.assert_called_once_with("revenue", 3)


def test_the_old_routes_are_gone() -> None:
    from auto_ontology.server.__main__ import create_app

    paths = create_app().openapi()["paths"]

    assert "/api/documents" in paths
    assert not [path for path in paths if "conversation-uploads" in path]


_CITED = {"document_key": "k1", "ordinal": 2, "content_hash": "h"}


@pytest.fixture
def chat_uses_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(files_service, "is_flag_enabled", lambda _key: True)


@pytest.mark.usefixtures("chat_uses_documents")
@pytest.mark.parametrize(
    ("excerpt", "expected"),
    [
        (
            Excerpt("Q3.pdf, page 3", "The text."),
            {"status": "current", "label": "Q3.pdf, page 3", "text": "The text."},
        ),
        (
            Excerpt("Q3.pdf, page 3 (changed since cited)", "", truncated=True),
            {
                "status": "changed",
                "label": "Q3.pdf, page 3 (changed since cited)",
                "text": None,
            },
        ),
        (None, {"status": "unavailable", "label": None, "text": None}),
    ],
)
def test_anyone_in_chat_opens_a_cited_passage(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    excerpt: Excerpt | None,
    expected: dict[str, Any],
) -> None:
    # Where the router looks it up: it imports the name.
    monkeypatch.setattr(
        files_router, "enforce_edit", lambda *_a: pytest.fail("admin only")
    )
    read = MagicMock(return_value=excerpt)
    monkeypatch.setitem(READERS, "document", read)

    response = client.get(
        "/api/documents/passage", params=_CITED, headers={_USER_HEADER: "user-7"}
    )

    assert response.json() == {"data": expected}
    assert read.call_args.args[0] == Reference("document", "k1", "2", "h")


def test_a_passage_stays_closed_while_chat_does_not_use_documents(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(files_service, "is_flag_enabled", lambda _key: False)
    monkeypatch.setitem(READERS, "document", lambda *_a: pytest.fail("read"))

    response = client.get(
        "/api/documents/passage", params=_CITED, headers={_USER_HEADER: "user-7"}
    )

    # Not "unavailable": the document may well still exist.
    assert response.json()["data"]["status"] == "disabled"


def test_a_passage_is_not_opened_for_no_one(client: TestClient) -> None:
    response = client.get(
        "/api/documents/passage", params=_CITED, headers={_USER_HEADER: ""}
    )

    assert response.status_code == 401
