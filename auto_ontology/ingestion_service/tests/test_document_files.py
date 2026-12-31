# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An uploaded file on disk: arriving, queued, and removed once unneeded.

The document table is replaced by a set of ids.
"""

from __future__ import annotations

import asyncio
import hashlib
import stat
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.dal.conversation_uploads import LockWaitExceeded
from auto_ontology.dal.documents import DocumentExistsError, DocumentInProgressError
from auto_ontology.documents import limits
from auto_ontology.documents.model import FileType
from auto_ontology.ingestion_service import document_files as mod
from auto_ontology.ingestion_service.router import router
from auto_ontology.server.ingestion.proxy import DOCUMENT_HEADER, DocumentUpload

UPLOAD = DocumentUpload(
    database_name="sales",
    name="../../evil.txt",
    file_name="../../evil.txt",
    file_type=FileType.TXT,
    uploaded_by="u",
)


@pytest.fixture
def directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "uploads"
    monkeypatch.setenv("DOCUMENTS_PROCESSING_DIR", str(path))
    return path


class _Table:
    """The document rows: those being processed, and how the next is created."""

    def __init__(self) -> None:
        self.processing: set[str] = set()
        self.created: list[dict[str, Any]] = []
        self.create: Callable[[dict[str, Any]], dict[str, Any]] = self._create

    def _create(self, values: dict[str, Any]) -> dict[str, Any]:
        self.processing.add(values["document_id"])
        return {"id": values["document_id"], "file_type": values["file_type"]}

    def create_document(self, **values: Any) -> dict[str, Any]:
        self.created.append(values)
        return self.create(values)


@pytest.fixture
def table(monkeypatch: pytest.MonkeyPatch) -> _Table:
    fake = _Table()
    monkeypatch.setattr(mod, "write_transaction", nullcontext)
    monkeypatch.setattr(mod, "bounded_lock_waits", nullcontext)
    monkeypatch.setattr(mod.dal, "create_document", fake.create_document)
    monkeypatch.setattr(mod.dal, "processing_document_ids", lambda: fake.processing)
    return fake


async def _body(*chunks: bytes) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk


def _receive(body: AsyncIterator[bytes]) -> tuple[dict[str, Any], bool]:
    return asyncio.run(mod.receive_document(body, UPLOAD))


def test_a_file_is_stored_under_its_documents_id(
    directory: Path, table: _Table
) -> None:
    document, created = _receive(_body(b"some ", b"notes"))

    assert created
    [stored] = directory.iterdir()
    assert stored == mod.document_path(document) == directory / f"{document['id']}.txt"
    assert stored.read_bytes() == b"some notes"
    [row] = table.created
    assert (row["size_bytes"], row["name"]) == (10, "../../evil.txt")
    assert row["sha256"] == hashlib.sha256(b"some notes").hexdigest()


def test_an_uploaded_file_is_private(directory: Path, table: _Table) -> None:
    _receive(_body(b"notes"))

    [stored] = directory.iterdir()
    assert stat.S_IMODE(stored.stat().st_mode) == 0o600
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700


def test_the_row_is_created_only_once_the_file_is_whole(
    directory: Path, table: _Table
) -> None:
    seen: list[list[str]] = []

    async def body() -> AsyncIterator[bytes]:
        yield b"half"
        seen.append([path.suffix for path in directory.iterdir()])
        assert not table.created
        yield b"whole"

    def create(values: dict[str, Any]) -> dict[str, Any]:
        seen.append([path.suffix for path in directory.iterdir()])
        return {"id": values["document_id"]}

    table.create = create
    _receive(body())

    assert seen == [[".partial"], [".txt"]]


def test_a_file_already_current_is_not_kept(directory: Path, table: _Table) -> None:
    table.create = lambda _values: {"id": "the current one"}

    assert _receive(_body(b"notes")) == ({"id": "the current one"}, False)
    assert list(directory.iterdir()) == []


def _raise(error: Exception) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def create(_values: dict[str, Any]) -> dict[str, Any]:
        raise error

    return create


def test_a_refused_file_is_not_kept(directory: Path, table: _Table) -> None:
    table.create = _raise(DocumentExistsError("sales", "a"))

    with pytest.raises(DocumentExistsError):
        _receive(_body(b"notes"))
    assert list(directory.iterdir()) == []


def test_an_upload_cut_short_leaves_nothing(directory: Path, table: _Table) -> None:
    async def body() -> AsyncIterator[bytes]:
        yield b"half"
        raise ConnectionError("gone")

    with pytest.raises(ConnectionError):
        _receive(body())
    assert list(directory.iterdir()) == []
    assert not table.created


def test_a_file_over_the_limit_is_cut_off(
    directory: Path, table: _Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(limits, "MAX_UPLOAD_BYTES", 5)

    async def body() -> AsyncIterator[bytes]:
        yield b"1234"
        yield b"56"
        pytest.fail("read on past the limit")

    with pytest.raises(mod.FileTooLargeError):
        _receive(body())
    assert list(directory.iterdir()) == []


# -- strays -------------------------------------------------------------------


def _file(directory: Path, name: str) -> Path:
    directory.mkdir(exist_ok=True)
    path = directory / name
    path.write_bytes(b"x")
    return path


def test_only_files_no_document_needs_are_removed(
    directory: Path, table: _Table
) -> None:
    needed = str(uuid.uuid4())
    table.processing.add(needed)
    kept = [
        _file(directory, f"{needed}.pdf"),
        # Not ours: the directory is whatever the setting says.
        _file(directory, "notes.txt"),
        _file(directory, f"{uuid.uuid4()}.exe"),
        _file(directory, f"copy of {uuid.uuid4()}.pdf"),
    ]
    _file(directory, f"{uuid.uuid4()}.pdf")
    _file(directory, f"{uuid.uuid4()}.docx.partial")

    assert mod.remove_stray_files() == 2
    assert sorted(directory.iterdir()) == sorted(kept)


def test_no_directory_is_no_strays(directory: Path, table: _Table) -> None:
    assert mod.remove_stray_files() == 0


def test_an_upload_in_flight_is_not_a_stray(directory: Path, table: _Table) -> None:
    """Neither while it arrives nor between its last byte and its row."""
    removed: list[int] = []

    async def body() -> AsyncIterator[bytes]:
        yield b"half"
        removed.append(await asyncio.to_thread(mod.remove_stray_files))
        yield b"whole"

    def create(values: dict[str, Any]) -> dict[str, Any]:
        removed.append(mod.remove_stray_files())
        return table._create(values)

    table.create = create
    document, _ = _receive(body())

    assert removed == [0, 0]
    assert mod.document_path(document).read_bytes() == b"halfwhole"
    assert mod.remove_stray_files() == 0


def test_an_upload_queued_during_the_sweep_is_kept(
    directory: Path, table: _Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first look at the table came before its row; the second decides."""
    document_id = str(uuid.uuid4())
    path = _file(directory, f"{document_id}.pdf")
    answers = iter([set(), {document_id}])
    monkeypatch.setattr(mod.dal, "processing_document_ids", lambda: next(answers))

    assert mod.remove_stray_files() == 0
    assert path.exists()


# -- the route ----------------------------------------------------------------


@pytest.fixture
def scheduler() -> SimpleNamespace:
    return SimpleNamespace(start=lambda: False, trigger=MagicMock())


@pytest.fixture
def client(scheduler: SimpleNamespace, directory: Path, table: _Table) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.state.document_schedulers = (scheduler,)
    return TestClient(app)


def _post(client: TestClient, description: str | None = None) -> Any:
    header = description if description is not None else UPLOAD.model_dump_json()
    return client.post(
        "/documents", content=b"notes", headers={DOCUMENT_HEADER: header}
    )


def test_an_upload_is_queued_and_the_worker_told(
    client: TestClient, scheduler: SimpleNamespace, table: _Table
) -> None:
    response = _post(client)

    assert response.status_code == 202
    [row] = table.created
    assert response.json()["created"] is True
    assert response.json()["data"]["id"] == row["document_id"]
    scheduler.trigger.assert_called_once_with()


def test_a_file_already_current_wakes_nobody(
    client: TestClient, scheduler: SimpleNamespace, table: _Table
) -> None:
    table.create = lambda _values: {"id": "the current one"}

    response = _post(client)

    assert (response.status_code, response.json()["created"]) == (200, False)
    scheduler.trigger.assert_not_called()


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (DocumentExistsError("sales", "a"), "exists"),
        (DocumentInProgressError("sales", "a"), "in_progress"),
    ],
)
def test_a_conflict_says_which(
    client: TestClient, table: _Table, error: Exception, code: str
) -> None:
    table.create = _raise(error)

    response = _post(client)

    assert response.status_code == 409
    assert response.json() == {"detail": str(error), "code": code}


def test_a_scope_being_reset_is_503_and_keeps_nothing(
    client: TestClient, scheduler: SimpleNamespace, directory: Path, table: _Table
) -> None:
    table.create = _raise(LockWaitExceeded())

    response = _post(client)

    assert response.status_code == 503
    assert "being reset" in response.json()["detail"]
    assert list(directory.iterdir()) == []
    scheduler.trigger.assert_not_called()


def test_a_file_over_the_limit_is_413(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(limits, "MAX_UPLOAD_BYTES", 4)

    assert _post(client).status_code == 413


@pytest.mark.parametrize(
    "description",
    [
        "not json",
        "{}",
        '{"database_name": "s", "name": "a", "file_name": "a", "file_type": "../x"}',
    ],
)
def test_a_description_that_makes_no_sense_is_refused(
    client: TestClient, directory: Path, description: str
) -> None:
    assert _post(client, description).status_code == 422
    assert not directory.exists()


def test_cleanup_removes_strays(client: TestClient, directory: Path) -> None:
    stray = _file(directory, f"{uuid.uuid4()}.pdf")

    assert client.post("/documents/files/cleanup").status_code == 202
    assert not stray.exists()
