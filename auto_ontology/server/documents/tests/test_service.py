# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What becomes of an uploaded file: which kind it is, and what is refused.

The two places it can go, the conversation ingest and the ingestion service, are
replaced.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pypdfium2 as pdfium
import pytest

from auto_ontology.dal.documents import DeletedDocument, DocumentInProgressError
from auto_ontology.dal.uploaded_files import UPLOADS_SCOPE
from auto_ontology.documents import limits
from auto_ontology.documents.errors import (
    DocumentError,
    InvalidFileError,
    ParserUnavailableError,
    UnsupportedFileError,
)
from auto_ontology.documents.model import FileType
from auto_ontology.ingestion_service import document_files
from auto_ontology.server.conversation_uploads import service as conversations
from auto_ontology.server.documents import service
from auto_ontology.server.ingestion import proxy

TRANSCRIPT = {"messages": [{"role": "user", "content": "hi"}]}

DOCUMENT = {
    **dict.fromkeys(
        (
            "replaces_id",
            "page_count",
            "chunk_count",
            "chunks_reused",
            "picture_count",
            "pictures_read",
            "pictures_skipped",
            "parser",
            "parser_version",
            "embedding_model",
            "error",
        )
    ),
    "id": "d1",
    "document_key": "k1",
    "has_update": False,
    "database_name": "sales",
    "name": "a.txt",
    "file_name": "a.txt",
    "file_type": "txt",
    "size_bytes": 1,
    "status": "queued",
    "uploaded_by": "u",
    "uploaded_at": "2026-12-07T00:00:00Z",
}


@pytest.fixture
def ingest(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The conversation ingest."""
    upload = {
        "id": "u1",
        "database_name": "sales",
        "conversation_id": "chat",
        "file_name": "chat.json",
        "size_bytes": 1,
        "turns": 1,
        "status": "ingested",
        "error": None,
        "uploaded_by": "u",
        "uploaded_at": "2026-12-07T00:00:00Z",
        "graph_built_at": None,
        "origin": "upload",
    }
    mock = MagicMock(return_value=upload)
    monkeypatch.setattr(conversations, "upload_conversation", mock)
    return mock


@pytest.fixture
def send(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The hand-over to the ingestion service."""
    mock = MagicMock(return_value=proxy.QueuedDocument(DOCUMENT, created=True))
    monkeypatch.setattr(proxy, "send_document", mock)
    return mock


def _upload(raw: bytes, file_name: str, **values: Any) -> service.Upload:
    with service.received(io.BytesIO(raw)) as path:
        return service.upload_file(
            path,
            file_name=file_name,
            conversation_id=values.get("conversation_id"),
            replace=False,
            uploaded_by="user-1",
        )


def _pdf(tmp_path: Path, pages: int) -> bytes:
    document = pdfium.PdfDocument.new()
    for _ in range(pages):
        document.new_page(100, 100)
    path = tmp_path / "made.pdf"
    document.save(path)
    document.close()
    return path.read_bytes()


@pytest.mark.parametrize("name", ["chat.txt", "chat.md", "CHAT.TXT"])
@pytest.mark.parametrize("lead", [b"", b"\xef\xbb\xbf", b"\n  "])
def test_a_transcript_saved_as_text_is_still_private(
    ingest: MagicMock, send: MagicMock, name: str, lead: bytes
) -> None:
    raw = lead + json.dumps(TRANSCRIPT).encode()

    upload = _upload(raw, name)

    assert (upload.status_code, upload.file["kind"]) == (201, "conversation")
    assert ingest.call_args.kwargs["raw"] == raw
    send.assert_not_called()


@pytest.mark.parametrize(
    "text",
    [
        "Notes on role and content.",
        "[link](a.md) starts this one",
        '{"messages": [{"role": "user", "content": "cut off',
        '{"policy": {"days": 90}}',
        "[" * 200_000,
    ],
)
@pytest.mark.parametrize("name", ["notes.txt", "notes.md"])
def test_other_text_is_a_document(
    ingest: MagicMock, send: MagicMock, name: str, text: str
) -> None:
    assert _upload(text.encode(), name).status_code == 202
    ingest.assert_not_called()


def test_a_transcript_goes_to_the_conversation_ingest(
    ingest: MagicMock, send: MagicMock
) -> None:
    raw = json.dumps(TRANSCRIPT).encode()

    upload = _upload(raw, "chat.json", conversation_id="chat")

    assert (upload.status_code, upload.file["kind"]) == (201, "conversation")
    assert (upload.file["name"], upload.file["file_type"]) == ("chat", "JSON")
    ingest.assert_called_once_with(
        raw=raw,
        file_name="chat.json",
        conversation_id="chat",
        replace=False,
        uploaded_by="user-1",
    )
    send.assert_not_called()


@pytest.mark.parametrize(
    "payload", [{"orders": [1, 2]}, {"chat": []}, {"messages": [{"role": "user"}]}]
)
def test_any_other_json_is_a_document(
    ingest: MagicMock, send: MagicMock, payload: Any
) -> None:
    upload = _upload(json.dumps(payload).encode(), "data.json")

    assert (upload.status_code, upload.file["kind"]) == (202, "document")
    assert send.call_args.args[1].file_type is FileType.JSON
    ingest.assert_not_called()


@pytest.mark.parametrize("name", ["chat.json", "chat.txt", "chat.md"])
@pytest.mark.parametrize("limit", [None, 1])
def test_a_chat_that_cannot_be_read_is_refused_and_not_shared(
    ingest: MagicMock,
    send: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    limit: int | None,
) -> None:
    """Also one over a transcript's limit, which is looked at in a child process."""
    if limit is not None:
        monkeypatch.setattr(conversations, "MAX_UPLOAD_BYTES", limit)
    broken = {"messages": [*TRANSCRIPT["messages"], {"role": "assistant"}]}

    with pytest.raises(InvalidFileError, match="looks like a chat"):
        _upload(json.dumps(broken).encode(), name)

    ingest.assert_not_called()
    send.assert_not_called()


def test_a_transcript_has_a_lower_limit_of_its_own(
    ingest: MagicMock, send: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(conversations, "MAX_UPLOAD_BYTES", 20)

    with pytest.raises(service.FileTooLargeError, match="conversation transcript"):
        _upload(json.dumps(TRANSCRIPT).encode(), "chat.json")
    _upload(json.dumps({"orders": list(range(20))}).encode(), "data.json")

    ingest.assert_not_called()
    send.assert_called_once()


def test_json_too_large_for_a_transcript_is_not_parsed_in_this_process(
    ingest: MagicMock, send: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = json.dumps({"orders": list(range(20))}).encode()
    monkeypatch.setattr(service, "holds_transcript", MagicMock(return_value=False))

    monkeypatch.setattr(conversations, "MAX_UPLOAD_BYTES", len(raw))
    _upload(raw, "data.json")
    service.holds_transcript.assert_called_once()

    monkeypatch.setattr(conversations, "MAX_UPLOAD_BYTES", len(raw) - 1)
    _upload(raw, "data.json")
    service.holds_transcript.assert_called_once()
    assert send.call_count == 2


def test_broken_json_is_refused_with_its_place(
    ingest: MagicMock, send: MagicMock
) -> None:
    with pytest.raises(InvalidFileError, match="line 2, column"):
        _upload(b'{"a": 1,\n b}', "data.json")

    ingest.assert_not_called()
    send.assert_not_called()


def test_a_conversation_id_is_refused_for_a_document(send: MagicMock) -> None:
    with pytest.raises(DocumentError, match="conversation_id"):
        _upload(b"notes", "notes.txt", conversation_id="c1")
    _upload(b"notes", "notes.txt", conversation_id=" ")

    send.assert_called_once()


@pytest.mark.parametrize(
    ("file_name", "name"),
    [
        ("Q3 Review.md", "Q3 Review.md"),
        ("../../etc/passwd.md", "passwd.md"),
        ("C:\\Users\\me\\plan.md", "plan.md"),
        ("a\x00b\n.md", "ab.md"),
        ("résumé 履歴.md", "résumé 履歴.md"),
        ("Report 1\u00a02.md", "Report 1 2.md"),
        ("Screenshot 3.01\u202fPM.md", "Screenshot 3.01 PM.md"),
        ("履歴\u3000書.md", "履歴 書.md"),
        ("👩\u200d💻.md", "👩\u200d💻.md"),
        ("a\x85b\ud800.md", "ab.md"),
    ],
)
def test_a_document_is_named_by_its_file_without_a_path(
    send: MagicMock, file_name: str, name: str
) -> None:
    _upload(b"# Notes", file_name)

    sent = send.call_args.args[1]
    assert (sent.name, sent.file_name) == (name, name)
    assert (sent.database_name, sent.uploaded_by) == (UPLOADS_SCOPE, "user-1")


def test_a_name_too_long_is_refused(send: MagicMock) -> None:
    with pytest.raises(InvalidFileError, match="name"):
        _upload(b"notes", "a" * 300 + ".txt")
    send.assert_not_called()


def test_a_type_that_is_not_read_is_refused(send: MagicMock) -> None:
    with pytest.raises(UnsupportedFileError):
        _upload(b'{"a": 1}\n{"a": 2}', "log.jsonl")
    send.assert_not_called()


def test_the_limit_is_told_in_megabytes() -> None:
    assert limits.megabytes(limits.MAX_UPLOAD_BYTES) == "50 MB"
    assert limits.megabytes(conversations.MAX_UPLOAD_BYTES) == "10 MB"


def test_a_file_over_the_limit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(limits, "MAX_UPLOAD_BYTES", 4)

    with service.received(io.BytesIO(b"1234")) as path:
        assert path.read_bytes() == b"1234"
    assert not path.exists()
    with (
        pytest.raises(service.FileTooLargeError),
        service.received(io.BytesIO(b"12345")),
    ):
        pytest.fail("accepted")


def test_a_pdf_is_refused_when_nothing_can_read_it(
    send: MagicMock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(service, "unavailable_types", lambda: ["PDF"])

    with pytest.raises(ParserUnavailableError):
        _upload(_pdf(tmp_path, 1), "a.pdf")
    send.assert_not_called()


def test_a_pdf_with_too_many_pages_is_refused(
    send: MagicMock, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(service, "unavailable_types", lambda: [])
    monkeypatch.setattr(limits, "MAX_PDF_PAGES", 2)

    with pytest.raises(InvalidFileError, match="3 pages"):
        _upload(_pdf(tmp_path, 3), "a.pdf")
    send.assert_not_called()

    assert _upload(_pdf(tmp_path, 2), "a.pdf").status_code == 202


# -- the hand-over ------------------------------------------------------------


UPLOAD = proxy.DocumentUpload(
    database_name="sales",
    name="履歴.txt",
    file_name="履歴.txt",
    file_type=FileType.TXT,
    uploaded_by="u",
)


@pytest.fixture
def sent_file(tmp_path: Path) -> Path:
    path = tmp_path / "file"
    path.write_bytes(b"notes")
    return path


def _answer(monkeypatch: pytest.MonkeyPatch, status: int, body: Any) -> dict[str, Any]:
    """Make the service answer so; the request is put in the returned dict."""
    seen: dict[str, Any] = {}

    def post(url: str, **kw: Any) -> httpx.Response:
        seen.update(kw, body=kw["content"].read())
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(proxy.httpx, "post", post)
    return seen


def test_a_file_is_sent_with_its_description(
    monkeypatch: pytest.MonkeyPatch, sent_file: Path
) -> None:
    seen = _answer(monkeypatch, 202, {"data": DOCUMENT, "created": True})

    queued = proxy.send_document(sent_file, UPLOAD)

    assert (queued.document["id"], queued.created) == ("d1", True)
    assert seen["body"] == b"notes"
    header = seen["headers"][proxy.DOCUMENT_HEADER]
    assert header.isascii()
    assert proxy.DocumentUpload.model_validate_json(header) == UPLOAD


@pytest.mark.parametrize(
    ("status", "body", "code"),
    [
        (409, {"detail": "It is there.", "code": "exists"}, "exists"),
        (413, {"detail": "It is there."}, None),
    ],
)
def test_a_refusal_is_passed_on(
    monkeypatch: pytest.MonkeyPatch,
    sent_file: Path,
    status: int,
    body: dict[str, str],
    code: str | None,
) -> None:
    _answer(monkeypatch, status, body)

    with pytest.raises(proxy.DocumentRefusedError, match="It is there.") as refused:
        proxy.send_document(sent_file, UPLOAD)

    assert (refused.value.status_code, refused.value.code) == (status, code)


@pytest.mark.parametrize("status", [401, 404, 422, 500])
def test_any_other_answer_means_the_service_did_not_take_it(
    monkeypatch: pytest.MonkeyPatch, sent_file: Path, status: int
) -> None:
    _answer(monkeypatch, status, {"detail": "secret inner detail"})

    with pytest.raises(proxy.IngestionUnavailableError) as failed:
        proxy.send_document(sent_file, UPLOAD)
    assert "secret" not in str(failed.value)


def test_a_service_that_is_down_is_told_apart(
    monkeypatch: pytest.MonkeyPatch, sent_file: Path
) -> None:
    monkeypatch.setenv("INGESTION_SERVICE_URL", "http://127.0.0.1:1")

    with pytest.raises(proxy.IngestionUnavailableError):
        proxy.send_document(sent_file, UPLOAD)


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("slow"),
        httpx.ReadError("reset"),
        httpx.RemoteProtocolError("closed"),
    ],
)
def test_no_answer_is_not_told_as_a_file_not_taken(
    monkeypatch: pytest.MonkeyPatch, sent_file: Path, error: Exception
) -> None:
    monkeypatch.setattr(proxy.httpx, "post", MagicMock(side_effect=error))

    with pytest.raises(proxy.IngestionUnavailableError, match="may still be queued"):
        proxy.send_document(sent_file, UPLOAD)


def test_a_reset_is_waited_for_less_than_the_answer_is() -> None:
    """Each of a reset's two locks can be waited for in turn."""
    timeout = proxy._UPLOAD_TIMEOUT.read

    assert timeout is not None
    assert 2 * document_files.RESET_WAIT.total_seconds() < timeout


# -- delete -------------------------------------------------------------------


HELD = {**DOCUMENT, "document_ids": ["d1"], "chunk_ids": ["c1", "c2"]}


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The delete's steps in the order they ran, each succeeding."""
    done: list[str] = []
    dal = service.documents_dal
    vectors = MagicMock()
    vectors.delete_by_ids.side_effect = lambda ids: done.append(f"vectors {ids}")
    monkeypatch.setattr("auto_ontology.vdb.get_document_vdb", lambda: vectors)
    monkeypatch.setattr(dal, "hold_for_delete", lambda _id: HELD)
    monkeypatch.setattr(
        dal,
        "delete_document",
        lambda held: (
            done.append("rows") or DeletedDocument("sales", ["d1"], ["c1"], False)
        ),
    )
    monkeypatch.setattr(
        dal, "fail_delete", lambda held, *, error: done.append("failed")
    )
    monkeypatch.setattr(
        proxy, "trigger_document_file_cleanup", lambda: done.append("file")
    )
    return done


def test_a_delete_clears_the_vectors_before_the_rows(steps: list[str]) -> None:
    deleted = service.delete_document("d1")

    assert deleted is not None and deleted.database_name == "sales"
    assert steps == ["vectors ['c1', 'c2']", "rows", "file"]


def test_a_delete_that_cannot_clear_the_vectors_keeps_the_rows(
    steps: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "auto_ontology.vdb.get_document_vdb", MagicMock(side_effect=OSError("down"))
    )

    with pytest.raises(conversations.VectorCleanupError, match="Try again"):
        service.delete_document("d1")
    assert steps == ["failed"]


def test_a_delete_that_was_taken_over_says_so(
    steps: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service.documents_dal, "delete_document", lambda _held: None)

    with pytest.raises(DocumentInProgressError):
        service.delete_document("d1")


def test_deleting_nothing_does_nothing(
    steps: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service.documents_dal, "hold_for_delete", lambda _id: None)

    assert service.delete_document("d1") is None
    assert steps == []
