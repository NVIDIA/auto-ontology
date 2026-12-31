# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A document's whole life through the real services: upload, worker, search, delete.

The API app talks to the ingestion service over HTTP, which hands the file to
the real worker, parser, database and vector store. Only the embedder is a fake.

Needs a migrated database and skips without one.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import docx
import pptx
import psycopg
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

pytest.importorskip("sqlalchemy")

from auto_ontology.dal import conversation_uploads as uploads  # noqa: E402
from auto_ontology.dal import documents as dal  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.scope_lock import hold_scope  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402
from auto_ontology.documents import ingest, search  # noqa: E402
from auto_ontology.documents.chunking import TOO_LARGE  # noqa: E402
from auto_ontology.documents.errors import InvalidFileError  # noqa: E402
from auto_ontology.infra.postgres import get_postgres_connection_string  # noqa: E402
from auto_ontology.ingestion_service import document_files  # noqa: E402
from auto_ontology.ingestion_service.document_scheduler import (  # noqa: E402
    document_schedulers,
)
from auto_ontology.ingestion_service.router import router as ingestion_router  # noqa: E402
from auto_ontology.server import owners  # noqa: E402
from auto_ontology.server.documents import service  # noqa: E402
from auto_ontology.server.documents.router import router  # noqa: E402
from auto_ontology.server.ingestion import proxy  # noqa: E402
from auto_ontology.utils import embedding  # noqa: E402
from auto_ontology import vdb  # noqa: E402

logger = logging.getLogger(__name__)

FIRST = """# Travel policy

Book flights two weeks ahead.

# Expenses

Send receipts within a month.
"""
#: One of the two sections is changed.
SECOND = FIRST.replace("within a month", "within a week")


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM document LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        logger.exception("The document schema probe failed")
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


@pytest.fixture
def scope(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Where uploads go, a scope of this test's own."""
    monkeypatch.setattr(uploads, "has_secret", lambda _name: False)
    value = f"flow_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(service, "UPLOADS_SCOPE", value)
    yield value
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name == value)
    )


@pytest.fixture
def collection(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A vector table of this test's own, as wide as the fake embedder's vectors."""
    name = f"flow_{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("EMBED_DIMENSIONS", "3")
    monkeypatch.setattr(vdb, "DOCUMENT_VDB_COLLECTION", name)
    monkeypatch.setattr(search, "DOCUMENT_VDB_COLLECTION", name)
    yield name
    with psycopg.connect(get_postgres_connection_string()) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {vdb.VDB_SCHEMA}.{name}")


@pytest.fixture
def embedded(collection: str, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The texts sent to the embedder, which answers each with a vector."""
    monkeypatch.setenv("EMBED_MODEL", "fake-embedder")
    texts_seen: list[str] = []

    def embed(texts: list[str], *_args: Any, **_kw: Any) -> list[list[float]]:
        texts_seen.extend(texts)
        return [[1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr(embedding, "embed_texts", embed)
    return texts_seen


@pytest.fixture
def directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "uploads"
    monkeypatch.setenv("DOCUMENTS_PROCESSING_DIR", str(path))
    return path


@pytest.fixture
def ingestion(
    directory: Path, embedded: list[str], monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """The ingestion service's document half, on a port of its own."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.document_schedulers = document_schedulers()
        for scheduler in app.state.document_schedulers:
            scheduler.start()
        yield
        for scheduler in app.state.document_schedulers:
            await scheduler.stop()

    app = FastAPI(lifespan=lifespan)
    app.include_router(ingestion_router)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_config=None)
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    _until(lambda: server.started, "the ingestion service to start")
    port = server.servers[0].sockets[0].getsockname()[1]
    monkeypatch.setenv("INGESTION_SERVICE_URL", f"http://127.0.0.1:{port}")
    yield
    server.should_exit = True
    thread.join(30)


@pytest.fixture
def client(ingestion: None, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(owners.postgres_dal, "get_user_role", lambda _user: "admin")
    app = FastAPI()
    app.include_router(router, prefix="/api")
    return TestClient(app, headers={"x-auto-ontology-user-id": "admin-1"})


def _until(done: Callable[[], Any], what: str, seconds: float = 60) -> Any:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if result := done():
            return result
        time.sleep(0.05)
    pytest.fail(f"Timed out waiting for {what}")


def _upload(client: TestClient, text: str, **params: Any) -> Any:
    return client.post(
        "/api/documents",
        files={"file": ("policy.md", text.encode(), "text/markdown")},
        params=params,
    )


def _ended(client: TestClient, file_id: str) -> dict[str, Any]:
    def ended() -> dict[str, Any] | None:
        file = client.get(f"/api/documents/{file_id}").json()["data"]
        return file if file["status"] in ("ready", "failed") else None

    return _until(ended, f"document {file_id}")


def _listed(client: TestClient, scope: str) -> list[dict[str, Any]]:
    files = client.get("/api/documents", params={"kinds": "document"}).json()["data"]
    ids = {d["id"] for d in dal.list_documents() if d["database_name"] == scope}
    return [file for file in files if file["id"] in ids]


def _vectors(scope: str) -> set[str]:
    """The chunk ids that have a vector in *scope*."""
    with psycopg.connect(get_postgres_connection_string()) as conn:
        rows = conn.execute(
            f"SELECT langchain_metadata ->> 'id' FROM {vdb.VDB_SCHEMA}."
            f"{vdb.DOCUMENT_VDB_COLLECTION} WHERE database_name = %s",
            (scope,),
        ).fetchall()
    return {row[0] for row in rows}


def _chunks(client: TestClient, file_id: str) -> list[dict[str, Any]]:
    return client.get(f"/api/documents/{file_id}/chunks").json()["data"]


def test_a_document_is_uploaded_read_replaced_and_deleted(
    client: TestClient, scope: str, directory: Path, embedded: list[str]
) -> None:
    # Upload.
    response = _upload(client, FIRST)
    assert response.status_code == 202, response.text
    queued = response.json()["data"]
    assert (queued["kind"], queued["name"]) == ("document", "policy.md")

    # The worker reads and embeds it, and deletes the file.
    first = _ended(client, queued["id"])
    assert (first["status"], first["error"]) == ("ready", None)
    chunks = _chunks(client, first["id"])
    assert any("two weeks ahead" in chunk["content"] for chunk in chunks)
    assert {chunk["id"] for chunk in chunks} == _vectors(scope)
    assert len(embedded) == len(chunks) == first["document"]["chunk_count"]
    _until(lambda: not any(directory.iterdir()), "the file to be deleted")

    # The same file again is the same document; another needs replace.
    again = _upload(client, FIRST)
    assert (again.status_code, again.json()["data"]["id"]) == (200, first["id"])
    embedded.clear()
    reread = _upload(client, FIRST, replace=True)
    assert reread.status_code == 202
    first = _ended(client, reread.json()["data"]["id"])
    assert (first["status"], first["error"]) == ("ready", None)
    assert first["document"]["chunks_reused"] == len(chunks) and embedded == []
    refused = _upload(client, SECOND)
    assert (refused.status_code, refused.json()["code"]) == (409, "exists")
    assert not any(directory.iterdir())

    # Replace: only what changed is embedded, and the old version goes.
    embedded.clear()
    replacement = _upload(client, SECOND, replace=True)
    assert replacement.status_code == 202
    second = _ended(client, replacement.json()["data"]["id"])
    assert (second["status"], second["error"]) == ("ready", None)
    assert second["document"]["document_key"] == first["document"]["document_key"]
    assert second["document"]["chunks_reused"] == len(chunks) - 1
    assert len(embedded) == 1 and "within a week" in embedded[0]
    assert [file["id"] for file in _listed(client, scope)] == [second["id"]]
    assert client.get(f"/api/documents/{first['id']}").status_code == 404
    current = {chunk["id"] for chunk in _chunks(client, second["id"])}
    _until(lambda: _vectors(scope) == current, "the old vectors to be deleted")

    # Delete: nothing of it is left, its scope included.
    deleted = client.delete(f"/api/documents/{second['id']}")
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["data"] == {
        "id": second["id"],
        "kind": "document",
    }
    assert _listed(client, scope) == []
    assert _vectors(scope) == set()


def test_a_failed_replacement_leaves_the_current_version(
    client: TestClient,
    scope: str,
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current = _ended(client, _upload(client, FIRST).json()["data"]["id"])
    vectors = _vectors(scope)

    def too_large(*args: Any, **kw: Any) -> Any:
        raise InvalidFileError(TOO_LARGE)

    monkeypatch.setattr(ingest, "parse_file", too_large)

    update = _upload(client, SECOND, replace=True).json()["data"]
    failed = _ended(client, update["id"])

    assert failed["status"] == "failed"
    assert "Too large to index" in failed["error"]
    assert failed["document"]["replaces_id"] == current["id"]
    current["document"]["has_update"] = True
    assert _ended(client, current["id"]) == current
    assert _vectors(scope) == vectors
    _until(lambda: not any(directory.iterdir()), "the file to be deleted")


def test_a_document_can_be_deleted_while_it_is_read(
    client: TestClient,
    scope: str,
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reading, deleted = threading.Event(), threading.Event()
    parse = ingest.parse_file

    def slow_parse(*args: Any, **kw: Any) -> Any:
        result = parse(*args, **kw)
        reading.set()
        deleted.wait(30)
        return result

    monkeypatch.setattr(ingest, "parse_file", slow_parse)
    document = _upload(client, FIRST).json()["data"]
    assert reading.wait(30)

    response = client.delete(f"/api/documents/{document['id']}")

    assert response.status_code == 200, response.text
    _until(lambda: not any(directory.iterdir()), "the file to be deleted")
    # The worker carries on, finds the document gone and writes nothing.
    deleted.set()
    monkeypatch.setattr(ingest, "parse_file", parse)
    other = _upload(client, SECOND).json()["data"]
    assert _ended(client, other["id"])["status"] == "ready"
    assert _vectors(scope) == {chunk["id"] for chunk in _chunks(client, other["id"])}


def test_a_document_whose_file_is_lost_asks_for_it_again(
    client: TestClient, scope: str
) -> None:
    """As after a restart that took the directory with it."""
    document = dal.create_document(
        document_id=str(uuid.uuid4()),
        database_name=scope,
        name="lost.md",
        file_name="lost.md",
        file_type="md",
        size_bytes=1,
        sha256="a",
        uploaded_by="admin-1",
        replace=False,
    )

    # Any upload wakes the worker, which takes the oldest first.
    other = _upload(client, FIRST).json()["data"]

    lost = _ended(client, document["id"])
    assert _ended(client, other["id"])["status"] == "ready"
    assert lost["status"] == "failed"
    assert lost["error"].lower().startswith("upload lost, please upload again")


def test_an_upload_with_the_service_down_records_nothing(
    client: TestClient, scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGESTION_SERVICE_URL", "http://127.0.0.1:1")

    assert _upload(client, FIRST).status_code == 503
    assert _listed(client, scope) == []


def test_an_upload_during_a_long_reset_is_refused_for_good(
    client: TestClient,
    scope: str,
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It does not turn up once the reset ends, after its uploader was told no."""
    monkeypatch.setattr(document_files, "RESET_WAIT", timedelta(milliseconds=200))
    # A service that waits on regardless fails the test instead of hanging it.
    monkeypatch.setattr(proxy, "_UPLOAD_TIMEOUT", 5.0)

    with hold_scope(scope):
        response = _upload(client, FIRST)
        assert response.status_code == 503, response.text
        assert "could not take the file" in response.json()["detail"]
        assert not any(directory.iterdir())

    assert _listed(client, scope) == []
    assert _upload(client, FIRST).status_code == 202


def test_names_that_differ_only_by_a_space_character_are_kept_apart(
    client: TestClient, scope: str
) -> None:
    def upload(name: str) -> dict[str, Any]:
        response = client.post(
            "/api/documents",
            files={"file": (name, FIRST.encode(), "text/markdown")},
            params={"replace": True},
        )
        assert response.status_code == 202, response.text
        return _ended(client, response.json()["data"]["id"])

    upload("Report 12.md")
    upload("Report 1\u00a02.md")

    names = {file["name"] for file in _listed(client, scope)}
    assert names == {"Report 12.md", "Report 1 2.md"}


#: What the stand-in page reader answers for every image.
_READ = (
    "<x_0.05><y_0.1>Read by the page reader.<x_0.9><y_0.2><class_Text>\n\n"
    "<x_0.05><y_0.3>\\begin{tabular}{cc}\nRegion & Growth\\\\\nEMEA & 5\\\\\n"
    "\\end{tabular}<x_0.9><y_0.5><class_Table>"
)


@pytest.fixture
def page_reader(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """The hosted Parse API on a local port, as the parser runs in a process of
    its own; the content type of each request it gets."""
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            requests.append(self.headers["Content-Type"])
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"content": _READ, "finish_reason": "stop"}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("PARSE_ENDPOINT", f"http://127.0.0.1:{server.server_port}/parse")
    monkeypatch.setenv("PARSE_MODEL", "nemotron-parse")
    monkeypatch.setenv("PARSE_API_KEY", "test")
    yield requests
    server.shutdown()
    server.server_close()


def _picture() -> io.BytesIO:
    image = Image.new("RGB", (400, 400), "white")
    ImageDraw.Draw(image).rectangle((50, 50, 300, 300), fill="black")
    stream = io.BytesIO()
    image.save(stream, "PNG")
    stream.seek(0)
    return stream


def _docx() -> bytes:
    document = docx.Document()
    document.add_heading("Plan", 1)
    document.add_paragraph("Text of the docx.")
    document.add_picture(_picture())
    stream = io.BytesIO()
    document.save(stream)
    return stream.getvalue()


def _pptx() -> bytes:
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "Plan"
    slide.placeholders[1].text = "Text of the pptx."
    slide.notes_slide.notes_text_frame.text = "Notes of the pptx."
    stream = io.BytesIO()
    deck.save(stream)
    return stream.getvalue()


def _pdf() -> bytes:
    stream = io.BytesIO()
    Image.open(_picture()).save(stream, "PDF")
    return stream.getvalue()


@pytest.mark.parametrize(
    ("name", "make", "expected", "locator"),
    [
        ("a.docx", _docx, "Text of the docx.", {"section_path": ["Plan"]}),
        ("a.docx", _docx, "Read by the page reader.", {"section_path": ["Plan"]}),
        ("a.pptx", _pptx, "Text of the pptx.", {"slide": 1}),
        ("a.pptx", _pptx, "Notes of the pptx.", {"slide": 1}),
        ("a.pdf", _pdf, "| EMEA | 5 |", {"page": 1}),
        (
            "a.html",
            lambda: b"<html><body><h1>Plan</h1><p>Text of the html.</p></body></html>",
            "Text of the html.",
            {"section_path": ["Plan"]},
        ),
        ("a.txt", lambda: b"Text of the txt.", "Text of the txt.", {}),
        (
            "a.md",
            lambda: b"# Plan\n\nText of the md.",
            "Text of the md.",
            {"section_path": ["Plan"]},
        ),
        (
            "a.json",
            lambda: b'{"policy": {"days": 90}}',
            "days: 90",
            {"json_path": "$.policy"},
        ),
    ],
)
def test_every_type_is_read_and_found(
    client: TestClient,
    scope: str,
    page_reader: list[str],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    make: Callable[[], bytes],
    expected: str,
    locator: dict[str, Any],
) -> None:
    monkeypatch.setattr(search, "embed_query", lambda _text: [1.0, 0.0, 0.0])
    response = client.post(
        "/api/documents",
        files={"file": (name, make(), "application/octet-stream")},
    )
    assert response.status_code == 202, response.text

    document = _ended(client, response.json()["data"]["id"])

    assert (document["status"], document["error"]) == ("ready", None)
    [chunk] = [c for c in _chunks(client, document["id"]) if expected in c["content"]]
    assert chunk["locator"] == locator
    found = client.get("/api/documents/search", params={"query": "plan"})
    assert found.status_code == 200, found.text
    assert expected in "\n".join(hit["content"] for hit in found.json()["data"])
    reads_images = name in ("a.docx", "a.pdf")
    assert len(page_reader) == int(reads_images)
