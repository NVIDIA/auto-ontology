# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.documents.ingest`.

The store, the vectors and the embedder are fakes that keep the promises the
real ones make, so these check the order of the steps and what each way of
ending leaves behind.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import auto_ontology.dal
from auto_ontology import vdb as vdb_module
from auto_ontology.catalog.constants import Labels
from auto_ontology.documents import ingest
from auto_ontology.documents.chunking import chunk_document
from auto_ontology.documents.errors import InvalidFileError
from auto_ontology.documents.ingest import run_document_ingest
from auto_ontology.documents.model import (
    Chunk,
    Element,
    ElementKind,
    FileType,
    Locator,
    ParsedDocument,
)
from auto_ontology.utils.embedding import SETTINGS_ERROR_ATTR, EmbedParams

MODEL = "embed-v1"


@dataclass(frozen=True)
class _Finished:
    document: dict[str, Any]
    replaced_chunk_ids: list[str]


@dataclass(frozen=True)
class _Failed:
    document: dict[str, Any]
    chunk_ids: list[str]


class FakeDal:
    """The document rows. An attempt is lost once ``held`` is false."""

    def __init__(self) -> None:
        self.documents: dict[str, dict[str, Any]] = {}
        self.chunks: dict[str, list[dict[str, Any]]] = {}
        self.held = True
        self.lose_at: str | None = None
        self.in_transaction = False

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self.in_transaction = True
        try:
            yield
        finally:
            self.in_transaction = False

    def add(self, document_id: str, **values: Any) -> dict[str, Any]:
        row = {
            "id": document_id,
            "document_key": "key",
            "name": "Deck",
            "database_name": "sales",
            "file_type": "pptx",
            "status": "parsing",
            "replaces_id": None,
            "embedding_model": None,
            "error": None,
            "attempts": 1,
            **values,
        }
        self.documents[document_id] = row
        return row

    def _holds(self, step: str) -> bool:
        if self.lose_at == step:
            self.held = False
        return self.held

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        return self.documents.get(document_id)

    def get_chunks(self, document_id: str) -> list[dict[str, Any]]:
        return self.chunks.get(document_id, [])

    def get_chunks_by_ids(self, ids: Sequence[str]) -> list[dict[str, Any]]:
        return [
            row for rows in self.chunks.values() for row in rows if row["id"] in ids
        ]

    def holds_document(self, document: dict[str, Any]) -> bool:
        # As the real one does: outside one, nothing keeps the answer true.
        if not self.in_transaction:
            raise RuntimeError("holds_document answers only inside write_transaction()")
        return self._holds("holds_document")

    def set_embedding(
        self, document: dict[str, Any], **values: Any
    ) -> dict[str, Any] | None:
        if not self._holds("set_embedding"):
            return None
        self.documents[document["id"]].update(values, status="embedding")
        return self.documents[document["id"]]

    def store_chunks(
        self, document: dict[str, Any], chunks: Sequence[tuple[str, Chunk]]
    ) -> bool:
        if not self._holds("store_chunks"):
            return False
        self.chunks[document["id"]] = [
            {"id": chunk_id, "content_hash": chunk.content_hash}
            for chunk_id, chunk in chunks
        ]
        return True

    def finish_document(
        self, document: dict[str, Any], **values: Any
    ) -> _Finished | None:
        if not self._holds("finish_document"):
            # Whoever took the row over has replaced its chunks.
            self.chunks.pop(document["id"], None)
            return None
        row = self.documents[document["id"]]
        replaced = self.chunks.pop(row["replaces_id"], [])
        self.documents.pop(row["replaces_id"], None)
        row.update(values, status="ready", replaces_id=None)
        return _Finished(row, [chunk["id"] for chunk in replaced])

    def fail_document(self, document: dict[str, Any], *, error: str) -> _Failed | None:
        if not self._holds("fail_document"):
            return None
        row = self.documents[document["id"]]
        row.update(status="failed", error=error)
        removed = self.chunks.pop(document["id"], [])
        return _Failed(row, [chunk["id"] for chunk in removed])


class FakeVdb:
    """Vectors by chunk id, each with the text it was made from."""

    def __init__(self, dal: FakeDal) -> None:
        self.dal = dal
        self.rows: dict[str, dict[str, Any]] = {}
        self.copied_metadata: dict[str, dict[str, Any]] = {}
        self.fail_writes = False

    def run(self, records: list[Any], *, upsert: bool = False) -> int:
        assert upsert
        assert self.dal.in_transaction, "the row is not locked during the write"
        if self.fail_writes:
            raise ConnectionError("vdb is down")
        for record in records[0]:
            self.rows[record["metadata"]["id"]] = record["metadata"]
        return len(records[0])

    def copy_vectors(
        self, pairs: list[tuple[str, str]], metadata: dict[str, dict[str, Any]]
    ) -> set[str]:
        copied = {new_id for old_id, new_id in pairs if old_id in self.rows}
        for old_id, new_id in pairs:
            if new_id in copied:
                self.rows[new_id] = {**self.rows[old_id], **metadata[new_id]}
                self.copied_metadata[new_id] = metadata[new_id]
        return copied

    def delete_by_ids(self, ids: list[str]) -> int:
        return sum(self.rows.pop(chunk_id, None) is not None for chunk_id in ids)


class World:
    def __init__(self, tmp_path: Path) -> None:
        self.dal = FakeDal()
        self.vdb = FakeVdb(self.dal)
        self.model = MODEL
        self.slides: list[str] = ["One", "Two", "Three"]
        self.embedded: list[str] = []
        self.refused: set[str] = set()
        self.silent = False
        self.settings_error = False
        self.part_size = 2
        self.path = tmp_path / "doc.pptx"
        self.path.write_bytes(b"pptx")

    def parse(
        self, path: Path, file_type: FileType, *, title: str
    ) -> tuple[ParsedDocument, list[Chunk]]:
        document = ParsedDocument(
            file_type=file_type,
            elements=tuple(
                Element(ElementKind.PARAGRAPH, text, Locator(slide=n))
                for n, text in enumerate(self.slides, start=1)
            ),
            parser="fake",
            parser_version="1",
            page_count=len(self.slides),
            picture_count=3,
            pictures_read=2,
            pictures_skipped=1,
        )
        return document, chunk_document(document, title=title)

    def embed(
        self, rows: list[dict[str, Any]], params: EmbedParams, *, label: str
    ) -> Iterator[pd.DataFrame]:
        for start in range(0, len(rows), self.part_size):
            if self.silent:
                continue
            assert not self.dal.in_transaction, "the row is locked while embedding"
            part = []
            for row in rows[start : start + self.part_size]:
                content = row["text"].split("\n\n", 1)[1]
                self.embedded.append(content)
                metadata = dict(row["metadata"])
                if content not in self.refused:
                    metadata["embedding"] = [1.0]
                part.append({**row, "metadata": metadata})
            frame = pd.DataFrame(part)
            frame.attrs[SETTINGS_ERROR_ATTR] = self.settings_error
            yield frame

    def run(self, document: dict[str, Any]) -> dict[str, Any] | None:
        self.embedded.clear()
        return run_document_ingest(dict(document), self.path)

    def assert_every_vector_has_a_chunk(self) -> None:
        stored = {row["id"] for rows in self.dal.chunks.values() for row in rows}
        assert set(self.vdb.rows) <= stored


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    world = World(tmp_path)
    module = types.ModuleType("auto_ontology.dal.documents")
    for name in dir(world.dal):
        if not name.startswith("_") and callable(getattr(world.dal, name)):
            setattr(module, name, getattr(world.dal, name))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(auto_ontology.dal, "documents", module, raising=False)
    monkeypatch.setattr(
        vdb_module, "get_document_vdb", lambda: world.vdb, raising=False
    )
    monkeypatch.setattr(Labels, "DOCUMENT", "Document", raising=False)
    monkeypatch.setattr(ingest, "write_transaction", world.dal._transaction)
    monkeypatch.setattr(ingest, "parse_file", world.parse)
    monkeypatch.setattr(ingest, "batch_embed_chunks", world.embed)
    monkeypatch.setattr(
        ingest,
        "get_embed_params",
        lambda: EmbedParams(model_name=world.model, embed_invoke_url="http://x"),
    )
    return world


def test_a_new_document_is_embedded_whole_and_ready(world: World) -> None:
    row = world.run(world.dal.add("new"))

    assert row is not None
    assert row["status"] == "ready"
    assert (row["chunk_count"], row["chunks_reused"]) == (3, 0)
    assert row["embedding_model"] == MODEL
    assert (row["parser"], row["page_count"]) == ("fake", 3)
    assert (row["pictures_read"], row["pictures_skipped"]) == (2, 1)
    assert set(world.vdb.rows) == {chunk["id"] for chunk in world.dal.chunks["new"]}


def test_a_replacement_embeds_only_what_changed(world: World) -> None:
    world.run(world.dal.add("old"))
    old_ids = set(world.vdb.rows)
    world.slides = ["One", "Inserted", "Two", "Three, edited"]

    row = world.run(world.dal.add("new", replaces_id="old"))

    assert row is not None
    assert world.embedded == ["Inserted", "Three, edited"]
    assert (row["chunk_count"], row["chunks_reused"]) == (4, 2)
    assert not old_ids & set(world.vdb.rows)
    assert set(world.vdb.rows) == {chunk["id"] for chunk in world.dal.chunks["new"]}


def test_a_copied_vector_gets_the_metadata_an_embedded_one_has(world: World) -> None:
    world.run(world.dal.add("old"))
    world.slides = ["Changed", "Two"]
    world.run(world.dal.add("new", replaces_id="old"))

    [copied] = world.vdb.copied_metadata.values()
    [written] = [
        row
        for key, row in world.vdb.rows.items()
        if key not in world.vdb.copied_metadata
    ]

    assert set(copied) - {"document_type"} == set(written) - {"embedding"}
    assert copied["document_id"] == "new"
    assert copied["locator"] == {"slide": 2}
    assert copied["content"] == "document: Deck\n\nTwo"
    assert copied["embed_model"] == MODEL


def test_another_models_vectors_are_not_reused(world: World) -> None:
    world.run(world.dal.add("old"))
    world.model = "embed-v2"

    row = world.run(world.dal.add("new", replaces_id="old"))

    assert row is not None
    assert row["chunks_reused"] == 0
    assert world.embedded == ["One", "Two", "Three"]


def test_a_chunk_whose_old_vector_is_missing_is_embedded(world: World) -> None:
    world.run(world.dal.add("old"))
    del world.vdb.rows[world.dal.chunks["old"][1]["id"]]

    row = world.run(world.dal.add("new", replaces_id="old"))

    assert row is not None
    assert world.embedded == ["Two"]
    assert row["chunks_reused"] == 2


def test_a_refused_chunk_fails_the_document_and_leaves_no_vector(world: World) -> None:
    world.refused = {"Three"}

    row = world.run(world.dal.add("new"))

    assert row is not None
    assert row["status"] == "failed"
    assert "1 of 3 passages" in row["error"]
    assert "upload it again" in row["error"]
    assert world.vdb.rows == {}


def test_a_wrong_embedding_setting_is_not_told_as_worth_another_try(
    world: World,
) -> None:
    world.refused = {"One", "Two", "Three"}
    world.settings_error = True

    row = world.run(world.dal.add("new"))

    assert row is not None
    assert row["status"] == "failed"
    assert "EMBED_MODEL" in row["error"]
    assert "again" not in row["error"]


def test_an_embedder_that_returns_nothing_fails_the_document(world: World) -> None:
    world.silent = True

    row = world.run(world.dal.add("new"))

    assert row is not None
    assert row["status"] == "failed"
    assert "3 of 3 passages" in row["error"]


def test_a_failed_replacement_leaves_the_old_version_searchable(world: World) -> None:
    world.run(world.dal.add("old"))
    before = set(world.vdb.rows)
    world.slides = ["One", "Refused"]
    world.refused = {"Refused"}

    row = world.run(world.dal.add("new", replaces_id="old"))

    assert row is not None
    assert row["status"] == "failed"
    assert world.dal.documents["old"]["status"] == "ready"
    assert set(world.vdb.rows) == before


@pytest.mark.parametrize(
    "step", ["set_embedding", "store_chunks", "holds_document", "finish_document"]
)
def test_a_lost_attempt_reports_nothing_and_leaves_no_vector(
    world: World, step: str
) -> None:
    world.dal.lose_at = step
    if step == "holds_document":
        # The new holder has not stored its own chunks yet.
        world.part_size = 1
        world.dal.get_chunks_by_ids = lambda ids: []  # type: ignore[method-assign]
        sys.modules["auto_ontology.dal.documents"].get_chunks_by_ids = (  # type: ignore[attr-defined]
            world.dal.get_chunks_by_ids
        )

    assert world.run(world.dal.add("new")) is None

    assert world.dal.documents["new"]["status"] != "failed"
    assert world.vdb.rows == {}


def test_vectors_an_abandoned_attempt_left_are_removed(world: World) -> None:
    document = world.dal.add("new")
    world.dal.chunks["new"] = [{"id": "abandoned", "content_hash": "x"}]
    world.vdb.rows["abandoned"] = {"id": "abandoned"}

    world.run(document)

    assert "abandoned" not in world.vdb.rows
    world.assert_every_vector_has_a_chunk()


def test_vectors_in_use_survive_a_swap_whose_answer_was_lost(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def commits_then_disconnects(document: dict[str, Any], **values: Any) -> None:
        world.dal.finish_document(document, **values)
        world.dal.held = False
        raise ConnectionError("server closed the connection")

    monkeypatch.setattr(
        sys.modules["auto_ontology.dal.documents"],
        "finish_document",
        commits_then_disconnects,
    )

    assert world.run(world.dal.add("new")) is None

    assert world.dal.documents["new"]["status"] == "ready"
    assert len(world.vdb.rows) == 3


def test_a_file_error_is_shown_as_it_is(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(path: Path, file_type: FileType, *, title: str) -> None:
        raise InvalidFileError("Line 3, column 7: broken")

    monkeypatch.setattr(ingest, "parse_file", refuse)

    row = world.run(world.dal.add("new"))

    assert row is not None
    assert (row["status"], row["error"]) == ("failed", "Line 3, column 7: broken")


def test_an_internal_error_is_not_shown(world: World) -> None:
    world.vdb.fail_writes = True

    row = world.run(world.dal.add("new"))

    assert row is not None
    assert row["status"] == "failed"
    assert "vdb is down" not in row["error"]


def test_a_missing_file_asks_for_another_upload(world: World) -> None:
    world.path.unlink()

    row = world.run(world.dal.add("new"))

    assert row is not None
    assert row["error"] == ingest.UPLOAD_LOST


def test_a_file_that_keeps_killing_its_worker_is_given_up(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    last = world.run(world.dal.add("last try", attempts=ingest.MAX_ATTEMPTS))
    monkeypatch.setattr(ingest, "parse_file", lambda *_, **__: pytest.fail("read"))
    row = world.run(world.dal.add("over", attempts=ingest.MAX_ATTEMPTS + 1))

    assert last is not None and last["status"] == "ready"
    assert row is not None
    assert (row["status"], row["error"]) == ("failed", ingest.GAVE_UP)


def test_a_file_without_text_fails(world: World) -> None:
    world.slides = ["", "  "]

    row = world.run(world.dal.add("new"))

    assert row is not None
    assert (row["status"], row["error"]) == ("failed", "No text was found in the file.")
