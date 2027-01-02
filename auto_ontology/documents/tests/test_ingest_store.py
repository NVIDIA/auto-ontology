# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``run_document_ingest`` against the real tables and a real vector collection.

``test_ingest`` checks the order of the steps with fakes. This checks that the
steps fit the stores they are written for: after every way of ending, each chunk
row has one vector and each vector a chunk row. Only the embedder is a fake.

Needs a migrated database and skips without one.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest
from openai import BadRequestError

from auto_ontology import vdb as vdb_module
from auto_ontology.dal import documents as dal
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store
from auto_ontology.documents import ingest
from auto_ontology.documents.ingest import run_document_ingest
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.utils import embedding
from auto_ontology.utils.embedding import EmbedParams
from auto_ontology.vdb.postgres import PostgresVDB

logger = logging.getLogger(__name__)

STALE = 60
MODEL = "embedder"


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM document LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        logger.exception("The document schema probe failed")
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


class World:
    """One scope, one vector collection, and an embedder that does as told."""

    def __init__(self, scope: str, vdb: PostgresVDB, directory: Path) -> None:
        self.scope = scope
        self.vdb = vdb
        self.directory = directory
        self.embedded: list[str] = []
        #: Called with each passage before it is embedded; may raise.
        self.on_embed: Callable[[str], None] = lambda _: None

    def embed(self, texts: list[str], *_: Any, **__: Any) -> list[list[float]]:
        vectors = []
        for text in texts:
            passage = text.rsplit("\n", 1)[-1]
            self.on_embed(passage)
            self.embedded.append(passage)
            vectors.append([float(len(passage)), float(ord(passage[0])), 1.0])
        return vectors

    def upload(self, *passages: str, replace: bool = False) -> dict[str, Any]:
        """Queue a file with one section, and so one chunk, per passage."""
        text = "\n\n".join(f"# Part {n}\n\n{p}" for n, p in enumerate(passages, 1))
        document_id = str(uuid.uuid4())
        (self.directory / document_id).write_text(text)
        return dal.create_document(
            document_id=document_id,
            database_name=self.scope,
            name="plan",
            file_name="plan.md",
            file_type="md",
            size_bytes=len(text),
            sha256=text,
            uploaded_by="user-1",
            replace=replace,
        )

    def claim(self, document: dict[str, Any]) -> dict[str, Any]:
        claimed = dal.claim_next_document(stale_after_seconds=STALE)
        assert claimed is not None and claimed["id"] == document["id"]
        return claimed

    def run(self, attempt: dict[str, Any]) -> dict[str, Any] | None:
        return run_document_ingest(attempt, self.directory / attempt["id"])

    def ingest(self, *passages: str, replace: bool = False) -> dict[str, Any]:
        self.embedded.clear()
        row = self.run(self.claim(self.upload(*passages, replace=replace)))
        assert row is not None
        return row

    def vectors(self) -> dict[str, dict[str, Any]]:
        """The metadata of every stored vector, by the last line of its text."""
        with psycopg.connect(self.vdb.connection_string) as conn:
            rows = conn.execute(
                "SELECT content, embedding::text, database_name, label, "
                f"langchain_metadata FROM vdb.{self.vdb.collection_name}"
            ).fetchall()
        stored = {
            content.rsplit("\n", 1)[-1]: {
                **metadata,
                "embedding": vector,
                "database_name": database_name,
                "label": label,
            }
            for content, vector, database_name, label, metadata in rows
        }
        assert len(stored) == len(rows), "a passage has two vectors"
        return stored

    def assert_only(self, document: dict[str, Any], *passages: str) -> None:
        """*document* is all there is, with one vector for each of its chunks."""
        versions = [r for r in dal.list_documents() if r["database_name"] == self.scope]
        assert [r["id"] for r in versions if r["status"] == "ready"] == [document["id"]]
        chunks = dal.get_chunks(document["id"])
        assert [chunk["content"] for chunk in chunks] == list(passages)
        assert document["chunk_count"] == len(passages)
        vectors = self.vectors()
        assert {p: v["id"] for p, v in vectors.items()} == {
            chunk["content"]: chunk["id"] for chunk in chunks
        }
        assert {v["document_id"] for v in vectors.values()} == {document["id"]}


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    connection_string = get_postgres_connection_string()
    name = f"doc_{uuid.uuid4().hex[:8]}"
    vdb = PostgresVDB(
        connection_string=connection_string,
        collection_name=name,
        schema_name="vdb",
        vector_size=3,
    )
    world = World(name, vdb, tmp_path)
    monkeypatch.setattr(vdb_module, "get_document_vdb", lambda: vdb)
    monkeypatch.setattr(embedding, "embed_texts", world.embed)
    monkeypatch.setattr(
        ingest,
        "get_embed_params",
        # One passage per request, so an attempt can end with some written.
        lambda: EmbedParams(
            model_name=MODEL,
            embed_invoke_url="http://embedder.invalid",
            inference_batch_size=1,
            nim_http_max_concurrent=1,
        ),
    )
    try:
        yield world
    finally:
        store().query_write(
            s.catalog_database.delete().where(s.catalog_database.c.name == name)
        )
        with psycopg.connect(connection_string) as conn:
            conn.execute(f"DROP TABLE IF EXISTS vdb.{name}")


def _refuse(refused: str) -> Callable[[str], None]:
    """The endpoint's answer to a text it will not take, which is not retried."""

    def on_embed(passage: str) -> None:
        if passage == refused:
            request = httpx.Request("POST", "http://embedder.invalid")
            raise BadRequestError(
                "refused", response=httpx.Response(400, request=request), body=None
            )

    return on_embed


def test_a_new_document_is_stored_with_a_vector_per_chunk(world: World) -> None:
    row = world.ingest("alpha", "beta")

    assert (row["status"], row["error"]) == ("ready", None)
    assert (row["embedding_model"], row["chunks_reused"]) == (MODEL, 0)
    assert (row["parser"], row["picture_count"]) == ("text", 0)
    world.assert_only(row, "alpha", "beta")
    vector = world.vectors()["beta"]
    assert (vector["database_name"], vector["label"]) == (world.scope, "Document")
    assert (vector["ordinal"], vector["embed_model"]) == (1, MODEL)
    assert vector["locator"] == {"section_path": ["Part 2"]}


def test_a_replacement_reuses_the_vectors_of_unchanged_chunks(world: World) -> None:
    old = world.ingest("alpha", "beta")
    before = world.vectors()

    row = world.ingest("alpha", "gamma", "delta", replace=True)

    assert (row["status"], row["chunks_reused"]) == ("ready", 1)
    assert (row["document_key"], row["replaces_id"]) == (old["document_key"], None)
    assert world.embedded == ["gamma", "delta"]
    world.assert_only(row, "alpha", "gamma", "delta")
    assert dal.get_document(old["id"]) is None
    after = world.vectors()
    assert after["alpha"]["embedding"] == before["alpha"]["embedding"]
    # A copied row says what a written one does, and nothing of its origin.
    assert set(after["alpha"]) == set(after["gamma"])


def test_a_failed_replacement_leaves_the_old_version_as_it_was(world: World) -> None:
    old = world.ingest("alpha", "beta")
    before = world.vectors()
    world.on_embed = _refuse("delta")

    row = world.ingest("alpha", "gamma", "delta", replace=True)

    assert row["status"] == "failed"
    assert "1 of 2 passages" in row["error"]
    # Copied and written by then, and both removed again.
    assert world.embedded == ["gamma"]
    assert dal.get_chunks(row["id"]) == []
    assert dal.get_current_by_key(old["document_key"]) == {**old, "has_update": True}
    world.assert_only(old, "alpha", "beta")
    assert world.vectors() == before


@pytest.mark.parametrize("finished", [True, False], ids=["finished", "just claimed"])
def test_an_attempt_taken_over_leaves_the_document_to_the_other(
    world: World, finished: bool
) -> None:
    """Whether the other worker is done by then or has not stored anything."""
    document = world.upload("alpha", "beta")
    first = world.claim(document)
    taken: list[dict[str, Any]] = []
    results: list[dict[str, Any] | None] = []

    def take_over(passage: str) -> None:
        if passage != "beta" or taken:
            return
        lapsed = first["heartbeat_at"] - timedelta(seconds=STALE + 1)
        store().query_write(
            s.document.update()
            .where(s.document.c.id == first["id"])
            .values(heartbeat_at=lapsed)
        )
        taken.append(world.claim(document))
        assert len(taken[0]["stale_chunk_ids"]) == 2
        if finished:
            results.append(world.run(taken[0]))

    world.on_embed = take_over

    assert world.run(first) is None

    if not finished:
        current = dal.get_document(document["id"])
        assert current is not None and current["status"] == "parsing"
        results.append(world.run(taken[0]))
    [row] = results
    assert row is not None and row["status"] == "ready"
    world.assert_only(row, "alpha", "beta")


def test_an_attempt_whose_document_is_deleted_leaves_no_vector(world: World) -> None:
    attempt = world.claim(world.upload("alpha", "beta"))

    def delete(passage: str) -> None:
        if passage == "beta":
            store().query_write(
                s.document.delete().where(s.document.c.id == attempt["id"])
            )

    world.on_embed = delete

    assert world.run(attempt) is None

    assert world.vectors() == {}
    assert dal.get_document(attempt["id"]) is None
