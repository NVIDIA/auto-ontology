# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uploaded files of both kinds as one filtered, ordered and paged list.

Needs a migrated database and skips without one.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import pytest

pytest.importorskip("sqlalchemy")

from auto_ontology.dal import conversation_uploads as uploads  # noqa: E402
from auto_ontology.dal import documents  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal import uploaded_files as dal  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402

logger = logging.getLogger(__name__)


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
def scope() -> Iterator[str]:
    """A scope name unique to this test; the database it names is removed after."""
    value = f"files_{uuid.uuid4().hex[:8]}"
    yield value
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name == value)
    )


def _transcript(scope: str, conversation_id: str, **values: Any) -> dict[str, Any]:
    return uploads.start_upload(
        database_name=scope,
        conversation_id=conversation_id,
        file_name=values.get("file_name", f"{scope}_{conversation_id}.json"),
        size_bytes=values.get("size_bytes", 10),
        uploaded_by="admin-1",
        replace=False,
        origin=values.get("origin", "upload"),
    ).upload


def _transcript_ready(scope: str, conversation_id: str) -> dict[str, Any]:
    upload = _transcript(scope, conversation_id)
    uploads.finish_ingest(upload, turns=1)
    return upload


def _document(scope: str, name: str, **values: Any) -> dict[str, Any]:
    return documents.create_document(
        document_id=str(uuid.uuid4()),
        database_name=scope,
        name=name,
        file_name=f"{scope}_{name}",
        file_type=values.get("file_type", "pdf"),
        size_bytes=values.get("size_bytes", 10),
        sha256=values.get("sha256", "a"),
        uploaded_by="admin-1",
        replace=values.get("replace", False),
    )


def _set(table: Any, row: dict[str, Any], **values: Any) -> None:
    store().query_write(table.update().where(table.c.id == row["id"]).values(**values))


def _page(scope: str, **kw: Any) -> list[str]:
    """The file names a page of *scope*'s files reads, in order, without the scope."""
    rows = dal.page_files(search=scope, **kw)
    return [row["file_name"].removeprefix(f"{scope}_") for row in rows]


def test_the_page_filters_transcripts_by_type_and_state(scope: str) -> None:
    uploads.finish_ingest(_transcript(scope, "a", file_name=f"{scope}_a.csv"), turns=1)
    _transcript(scope, "b", file_name=f"{scope}_b.CSV")
    stalled = _transcript(scope, "c", file_name=f".{scope}")
    _set(
        s.conversation_upload,
        stalled,
        uploaded_at=stalled["uploaded_at"]
        - uploads.INGEST_LEASE
        - timedelta(minutes=1),
    )
    uploads.fail_upload(_transcript(scope, "d"), error="bad")
    _transcript(scope, "app:e", file_name=f"{scope} chat", origin="app")

    assert sorted(_page(scope)) == sorted(["a.csv", "b.CSV", f".{scope}", "d.json"])
    assert sorted(_page(scope, file_types=["CSV"])) == ["a.csv", "b.CSV"]
    assert _page(scope, file_types=[dal.NO_FILE_TYPE]) == [f".{scope}"]
    assert _page(scope, states=["ingest_stalled"]) == [f".{scope}"]
    assert _page(scope, states=["ingest_failed"]) == ["d.json"]
    assert dal.count_files(search=scope, states=["ingesting", "ingested"]) == 2


def test_both_kinds_share_one_order_and_its_pages(scope: str) -> None:
    _transcript(scope, "x", file_name=f"{scope}_b.json", size_bytes=30)
    _document(scope, "a.pdf", size_bytes=10)
    _transcript(scope, "z", file_name=f"{scope}_c.txt", size_bytes=20)
    _document(scope, "D.md", file_type="md", size_bytes=25)

    by_name = ["a.pdf", "b.json", "c.txt", "D.md"]
    assert _page(scope, sort_by="name", descending=False) == by_name
    assert _page(scope, sort_by="size") == ["b.json", "D.md", "c.txt", "a.pdf"]
    assert _page(scope, sort_by="uploaded_at") == ["D.md", "c.txt", "a.pdf", "b.json"]
    paged = [
        name
        for skip in range(0, 4, 2)
        for name in _page(scope, sort_by="name", descending=False, skip=skip, limit=2)
    ]
    assert paged == by_name
    assert dal.count_files(search=scope) == 4


@pytest.mark.parametrize("sort_by", dal.FILE_SORTS)
def test_every_sort_reads_both_kinds(scope: str, sort_by: str) -> None:
    _transcript(scope, "x")
    _document(scope, "a.pdf")

    assert sorted(_page(scope, sort_by=sort_by)) == ["a.pdf", "x.json"]


def test_a_kind_can_be_asked_for_alone(scope: str) -> None:
    _transcript(scope, "x")
    _document(scope, "a.pdf")

    assert _page(scope, kinds=["conversation"]) == ["x.json"]
    assert _page(scope, kinds=["document"]) == ["a.pdf"]
    assert dal.count_files(search=scope, kinds=["document"]) == 1


def test_a_row_has_its_own_kinds_fields(scope: str) -> None:
    upload = _transcript(scope, "x")
    document = _document(scope, "a.pdf")

    rows = {row["kind"]: row for row in dal.page_files(search=scope)}

    chat, report = rows["conversation"], rows["document"]
    assert (chat["id"], chat["conversation_id"], chat["turns"]) == (
        upload["id"],
        "x",
        0,
    )
    assert (chat["name"], chat["document_key"]) == (None, None)
    assert (report["id"], report["name"]) == (document["id"], "a.pdf")
    assert report["document_key"] == document["document_key"]
    assert (report["conversation_id"], report["file_type"]) == (None, "PDF")
    assert {row["database_name"] for row in rows.values()} == {scope}


def test_an_update_is_listed_beside_the_version_it_replaces(scope: str) -> None:
    current = _document(scope, "a.pdf")
    _set(s.document, current, status="ready")
    update = _document(scope, "a.pdf", sha256="b", replace=True)

    rows = {row["id"]: row for row in dal.page_files(search=scope)}

    assert rows[current["id"]]["state"] == "ready"
    assert rows[update["id"]]["state"] == "queued"
    assert rows[update["id"]]["replaces_id"] == current["id"]
    assert rows[current["id"]]["has_update"] is True
    assert rows[update["id"]]["has_update"] is False
    assert documents.get_document(current["id"])["has_update"] is True


def test_a_documents_state_says_when_its_delete_stopped(scope: str) -> None:
    for name, error in (("a.pdf", None), ("b.pdf", "vectors down")):
        _set(s.document, _document(scope, name), status="deleting", error=error)
    _set(s.document, _document(scope, "c.pdf"), status="failed", error="broken")

    assert _page(scope, states=["deleting"]) == ["a.pdf"]
    assert _page(scope, states=["delete_failed"]) == ["b.pdf"]
    assert _page(scope, states=["failed"]) == ["c.pdf"]


def test_a_delete_past_its_lease_reads_as_failed(scope: str) -> None:
    """Its process died, so nothing recorded an error and nothing will finish it."""
    before = dal.files_summary()["processing"]
    held = [
        documents.hold_for_delete(_document(scope, name)["id"])
        for name in ("a.pdf", "b.pdf")
    ]
    transcript = uploads.hold_for_delete(_transcript_ready(scope, "c")["id"])
    assert dal.files_summary()["processing"] == before + 3

    ago = documents.DELETE_LEASE + timedelta(minutes=1)
    _set(s.document, held[0], claimed_at=held[0]["claimed_at"] - ago)
    ago = uploads.DELETE_LEASE + timedelta(minutes=1)
    _set(s.conversation_upload, transcript, uploaded_at=transcript["uploaded_at"] - ago)

    assert dal.files_summary()["processing"] == before + 1
    assert _page(scope, states=["deleting"]) == ["b.pdf"]
    assert sorted(_page(scope, states=["delete_failed"])) == ["a.pdf", "c.json"]
    errors = {row["file_name"]: row["error"] for row in dal.page_files(search=scope)}
    assert errors == {
        f"{scope}_a.pdf": dal.DELETE_LAPSED,
        f"{scope}_b.pdf": None,
        f"{scope}_c.json": dal.DELETE_LAPSED,
    }
    # One file read alone says the same.
    assert dal.shown_error(dal.DOCUMENT, held[0]["id"]) == dal.DELETE_LAPSED
    assert dal.shown_error(dal.DOCUMENT, held[1]["id"]) is None
    assert dal.shown_error(dal.CONVERSATION, transcript["id"]) == dal.DELETE_LAPSED
    documents.fail_delete(documents.hold_for_delete(held[0]["id"]), error="down")
    assert dal.shown_error(dal.DOCUMENT, held[0]["id"]) == "down"
    assert dal.shown_error(dal.DOCUMENT, str(uuid.uuid4())) is None


def test_the_summary_offers_what_the_files_have(scope: str) -> None:
    before = dal.files_summary()["processing"]
    _transcript(scope, "a", file_name=f"{scope}.tsv")
    uploads.fail_upload(_transcript(scope, "b", file_name=f".{scope}"), error="bad")
    _document(scope, "c.pptx", file_type="pptx")

    summary = dal.files_summary()

    assert {"TSV", "PPTX", dal.NO_FILE_TYPE} <= set(summary["file_types"])
    assert {"ingesting", "ingest_failed", "queued"} <= set(summary["states"])
    assert summary["states"] == [
        state for state in dal.FILE_STATES if state in summary["states"]
    ]
    assert summary["processing"] == before + 2


def test_every_document_status_is_a_state() -> None:
    assert {status.value for status in s.DocumentStatus} <= set(dal.FILE_STATES)


@pytest.mark.parametrize(
    ("file_name", "extension"),
    [
        ("a.csv", "CSV"),
        ("a.tar.gz", "GZ"),
        (".env", ""),
        ("plan", ""),
        ("report.data,old", ""),
        ("notes. txt", ""),
        ("two\nlines.json", "JSON"),
        ("a.csv\n", ""),
    ],
)
def test_the_type_shown_is_the_type_filtered_by(
    scope: str, file_name: str, extension: str
) -> None:
    _transcript(scope, "a", file_name=file_name)

    [stored] = [row for row in dal.page_files() if row["database_name"] == scope]

    assert dal.file_extension(file_name) == extension
    assert stored["file_type"] == (extension or dal.NO_FILE_TYPE)
