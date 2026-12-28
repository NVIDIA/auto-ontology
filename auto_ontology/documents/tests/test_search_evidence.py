# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Searching documents, and opening a citation of one, on Postgres.

Real rows and real vectors, since most of what can go wrong is the two stores
disagreeing. Only the embedding call is faked. Skips without a migrated database.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator, Sequence
from typing import Any

import psycopg
import pytest

from auto_ontology.dal import conversation_uploads as uploads
from auto_ontology.dal import documents as dal
from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store
from auto_ontology.documents import search
from auto_ontology.documents.embedding_rows import DocumentEmbeddingRowsOp
from auto_ontology.documents.evidence import DOCUMENT, chunk_label
from auto_ontology.documents.model import Chunk, ChunkKind, Locator
from auto_ontology.documents.search import DocumentHit, search_documents
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.retrieval.evidence import Excerpt, Reference, resolve
from auto_ontology.vdb.postgres import PostgresVDB
from auto_ontology.vdb.records import write_embedded_rows

#: What the fake embedder makes of every query.
QUERY = [1.0, 0.0, 0.0]


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM document LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


@pytest.fixture(autouse=True)
def no_vault(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uploads, "has_secret", lambda _name: False)


@pytest.fixture
def scopes() -> Iterator[tuple[str, str]]:
    """Two scope names unique to this test, removed after it."""
    names = (f"doc_{uuid.uuid4().hex[:8]}", f"doc_{uuid.uuid4().hex[:8]}")
    yield names
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name.in_(names))
    )


@pytest.fixture
def scope(scopes: tuple[str, str]) -> str:
    return scopes[0]


@pytest.fixture
def vdb(monkeypatch: pytest.MonkeyPatch) -> Iterator[PostgresVDB]:
    """A collection of this test's own, which the search reads."""
    connection_string = get_postgres_connection_string()
    name = f"search_{uuid.uuid4().hex[:8]}"
    collection = PostgresVDB(
        connection_string=connection_string,
        collection_name=name,
        schema_name="vdb",
        vector_size=3,
    )
    monkeypatch.setattr(search, "shared_vdb", lambda _name: collection)
    monkeypatch.setattr(search, "embed_query", lambda _text: QUERY)
    try:
        yield collection
    finally:
        with psycopg.connect(connection_string) as conn:
            conn.execute(f"DROP TABLE IF EXISTS vdb.{name}")


def _chunks(texts: Sequence[str]) -> list[tuple[str, Chunk]]:
    return [
        (
            str(uuid.uuid4()),
            Chunk(
                ordinal=ordinal,
                kind=ChunkKind.SLIDE,
                content=text,
                locator=Locator(slide=ordinal + 1),
                content_hash=f"hash of {text}",
            ),
        )
        for ordinal, text in enumerate(texts)
    ]


def _start(
    scope: str, *texts: str, name: str = "review", replace: bool = False
) -> tuple[dict[str, Any], list[tuple[str, Chunk]]]:
    """A document with its chunks stored, one step short of ready."""
    created = dal.create_document(
        document_id=str(uuid.uuid4()),
        database_name=scope,
        name=name,
        file_name=f"{name}.pptx",
        file_type="pptx",
        size_bytes=10,
        sha256=uuid.uuid4().hex,
        uploaded_by="user-1",
        replace=replace,
    )
    attempt = dal.claim_next_document(stale_after_seconds=60)
    assert attempt is not None and attempt["id"] == created["id"]
    embedding = dal.set_embedding(
        attempt,
        parser="docling",
        parser_version="2",
        page_count=len(texts),
        picture_count=0,
        pictures_read=0,
        pictures_skipped=0,
    )
    assert embedding is not None
    chunks = _chunks(texts)
    assert dal.store_chunks(attempt, chunks)
    return attempt, chunks


def _finish(attempt: dict[str, Any]) -> dict[str, Any]:
    finished = dal.finish_document(
        attempt, embedding_model="embedder", chunk_count=1, chunks_reused=0
    )
    assert finished is not None
    return finished.document


def _ready(
    scope: str, *texts: str, name: str = "review", replace: bool = False
) -> dict[str, Any]:
    return _finish(_start(scope, *texts, name=name, replace=replace)[0])


def _index(
    vdb: PostgresVDB,
    document: dict[str, Any],
    chunks: list[tuple[str, Chunk]],
    distance: float,
) -> None:
    """Write the vectors as ingest does, each a little further than the last."""
    rows = DocumentEmbeddingRowsOp(document)(chunks).to_dict(orient="records")
    for offset, row in enumerate(rows):
        row["metadata"]["embedding"] = [1.0, distance + offset / 100, 0.0]
    assert write_embedded_rows(vdb, rows) == len(chunks)


def _cite(document: dict[str, Any], ordinal: int, text: str) -> Reference:
    return Reference(
        DOCUMENT, str(document["document_key"]), str(ordinal), f"hash of {text}"
    )


# -- search -------------------------------------------------------------------


def test_a_hit_carries_the_chunk_and_its_document(vdb: PostgresVDB, scope: str) -> None:
    attempt, chunks = _start(scope, "revenue", "costs")
    _index(vdb, attempt, chunks, 0.0)
    document = _finish(attempt)

    hits = search_documents("how much?")

    assert [hit.content for hit in hits] == ["revenue", "costs"]
    assert hits[0] == DocumentHit(
        document_id=str(document["id"]),
        document_key=str(document["document_key"]),
        name="review",
        file_name="review.pptx",
        ordinal=0,
        label="review.pptx, slide 1",
        locator={"slide": 1},
        content="revenue",
        content_hash="hash of revenue",
        score=pytest.approx(1.0),
    )
    assert hits[0].score > hits[1].score


def test_documents_are_searched_whatever_scope_they_are_in(
    vdb: PostgresVDB, scopes: tuple[str, str]
) -> None:
    for distance, scope in enumerate(scopes):
        attempt, chunks = _start(scope, f"text {distance}")
        _index(vdb, attempt, chunks, float(distance))
        _finish(attempt)

    assert [hit.content for hit in search_documents("q")] == ["text 0", "text 1"]


def test_a_pending_update_neither_shows_nor_takes_a_slot(
    vdb: PostgresVDB, scope: str
) -> None:
    attempt, chunks = _start(scope, "old 1", "old 2")
    _index(vdb, attempt, chunks, 0.5)
    _finish(attempt)
    update, update_chunks = _start(scope, "new 1", "new 2", replace=True)
    _index(vdb, update, update_chunks, 0.0)

    found = [hit.content for hit in search_documents("q", k=2)]
    assert found == ["old 1", "old 2"]

    # Its vectors are left behind here; a search must not depend on them going.
    _finish(update)
    found = [hit.content for hit in search_documents("q", k=2)]
    assert found == ["new 1", "new 2"]


def test_k_results_come_back_when_nearer_vectors_have_no_chunk(
    vdb: PostgresVDB, scope: str
) -> None:
    attempt, chunks = _start(scope, "a", "b", "c")
    # Left by an earlier attempt at the same document, whose rows were replaced.
    _index(vdb, attempt, _chunks([f"gone {i}" for i in range(9)]), 0.0)
    _index(vdb, attempt, chunks, 0.5)
    _finish(attempt)

    assert [hit.content for hit in search_documents("q", k=2)] == ["a", "b"]
    # And the search ends when there are not k to be had.
    assert len(search_documents("q", k=5)) == 3


def test_an_update_that_takes_over_mid_search_is_searched(
    vdb: PostgresVDB, scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt, chunks = _start(scope, "old")
    _index(vdb, attempt, chunks, 0.0)
    _finish(attempt)
    update, update_chunks = _start(scope, "new", replace=True)
    _index(vdb, update, update_chunks, 0.0)
    read = dal.get_chunks_by_ids
    pending = [update]

    def swapped_first(ids: Sequence[str]) -> list[dict[str, Any]]:
        if pending:
            _finish(pending.pop())
        return read(ids)

    monkeypatch.setattr(dal, "get_chunks_by_ids", swapped_first)

    assert [hit.content for hit in search_documents("q")] == ["new"]


@pytest.mark.parametrize(
    ("k", "found"), [(1, ["new"]), (2, ["new", "other"]), (10, ["new", "other"])]
)
def test_an_update_that_takes_over_while_the_query_is_embedded_is_searched(
    vdb: PostgresVDB,
    scope: str,
    monkeypatch: pytest.MonkeyPatch,
    k: int,
    found: list[str],
) -> None:
    attempt, chunks = _start(scope, "old")
    _index(vdb, attempt, chunks, 0.0)
    _finish(attempt)
    # Further away, and enough to fill k=1 without the updated document.
    other, other_chunks = _start(scope, "other", name="other")
    _index(vdb, other, other_chunks, 0.5)
    _finish(other)
    update, update_chunks = _start(scope, "new", replace=True)
    _index(vdb, update, update_chunks, 0.0)

    def embed_slowly(_text: str) -> list[float]:
        finished = dal.finish_document(
            update, embedding_model="embedder", chunk_count=1, chunks_reused=0
        )
        assert finished is not None
        # As the ingest does right after the commit.
        assert vdb.delete_by_ids(finished.replaced_chunk_ids) == 1
        return QUERY

    monkeypatch.setattr(search, "embed_query", embed_slowly)

    assert [hit.content for hit in search_documents("q", k=k)] == found


def test_the_only_document_being_updated_mid_search_is_still_found(
    vdb: PostgresVDB, scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt, chunks = _start(scope, "old")
    _index(vdb, attempt, chunks, 0.0)
    _finish(attempt)
    update, update_chunks = _start(scope, "new", replace=True)
    _index(vdb, update, update_chunks, 0.0)

    def embed_slowly(_text: str) -> list[float]:
        _finish(update)
        vdb.delete_by_ids([chunk_id for chunk_id, _ in chunks])
        return QUERY

    monkeypatch.setattr(search, "embed_query", embed_slowly)

    assert [hit.content for hit in search_documents("q")] == ["new"]


def test_a_document_deleted_mid_search_ends_it(
    vdb: PostgresVDB, scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempt, chunks = _start(scope, "text")
    _index(vdb, attempt, chunks, 0.0)
    document = _finish(attempt)

    def embed_slowly(_text: str) -> list[float]:
        assert dal.hold_for_delete(document["id"]) is not None
        return QUERY

    monkeypatch.setattr(search, "embed_query", embed_slowly)

    assert search_documents("q") == []


def test_nothing_is_embedded_when_there_is_nothing_to_find(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_text: str) -> list[float]:
        raise AssertionError("embedded a query")

    monkeypatch.setattr(search, "embed_query", refuse)

    with monkeypatch.context() as empty:
        empty.setattr(dal, "list_documents", list)
        assert search_documents("q") == []
    _ready(scope, "text")
    assert search_documents("  ") == []
    assert search_documents("q", k=0) == []


# -- citations ----------------------------------------------------------------


def test_a_cited_chunk_is_read_back(scope: str) -> None:
    document = _ready(scope, "revenue", "costs")

    assert resolve(_cite(document, 1, "costs"), scope, None) == Excerpt(
        label="review.pptx, slide 2", text="costs"
    )


def test_a_cited_text_that_moved_still_holds(scope: str) -> None:
    cited = _cite(_ready(scope, "revenue", "costs"), 1, "costs")
    _ready(scope, "agenda", "revenue", "costs", replace=True)

    assert resolve(cited, scope, None) == Excerpt(
        label="review.pptx, slide 3", text="costs"
    )


def test_a_repeated_text_is_read_where_it_was_cited(scope: str) -> None:
    document = _ready(scope, "thanks", "costs", "thanks")

    excerpt = resolve(_cite(document, 2, "thanks"), scope, None)

    assert excerpt is not None and excerpt.label == "review.pptx, slide 3"


def test_a_changed_text_is_reported_and_the_new_one_is_not_shown(scope: str) -> None:
    cited = _cite(_ready(scope, "revenue", "costs"), 1, "costs")
    _ready(scope, "revenue", "costs, revised", replace=True)

    assert resolve(cited, scope, None) == Excerpt(
        label="review.pptx, slide 2 (changed since cited)", text="", truncated=True
    )


def test_a_changed_text_past_the_new_end_names_the_file(scope: str) -> None:
    cited = _cite(_ready(scope, "revenue", "costs"), 1, "costs")
    _ready(scope, "summary", replace=True)

    excerpt = resolve(cited, scope, None)

    assert excerpt is not None
    assert (excerpt.label, excerpt.text) == ("review.pptx (changed since cited)", "")


def test_an_update_taking_over_mid_read_is_not_a_change(
    scope: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cited = _cite(_ready(scope, "costs"), 0, "costs")
    pending = [_start(scope, "costs", replace=True)[0]]
    read = dal.get_chunk_at

    def swapped_first(document_id: str, ordinal: int) -> dict[str, Any] | None:
        if pending:
            _finish(pending.pop())
        return read(document_id, ordinal)

    monkeypatch.setattr(dal, "get_chunk_at", swapped_first)

    excerpt = resolve(cited, scope, None)

    assert excerpt is not None and excerpt.text == "costs"


def test_a_deleted_document_is_unavailable(scope: str) -> None:
    document = _ready(scope, "costs")
    cited = _cite(document, 0, "costs")

    held = dal.hold_for_delete(document["id"])
    assert held is not None
    assert resolve(cited, scope, None) is None
    assert dal.delete_document(held) is not None
    assert resolve(cited, scope, None) is None


@pytest.mark.parametrize("chat_scope", ["another_database", "", None])
def test_a_document_is_read_whichever_database_a_chat_is_about(
    scope: str, chat_scope: str | None
) -> None:
    cited = _cite(_ready(scope, "costs"), 0, "costs")

    assert resolve(cited, chat_scope, None) == Excerpt(
        label="review.pptx, slide 1", text="costs"
    )


@pytest.mark.parametrize(
    ("locator", "revision"), [("one", "hash of costs"), ("0", None)]
)
def test_a_reference_that_does_not_say_what_it_cites_is_refused(
    scope: str, locator: str, revision: str | None
) -> None:
    key = str(_ready(scope, "costs")["document_key"])

    assert resolve(Reference(DOCUMENT, key, locator, revision), scope, None) is None


@pytest.mark.parametrize("locator", ["99999999999", "2147483648", "-1"])
def test_an_ordinal_no_chunk_can_have_is_unavailable(scope: str, locator: str) -> None:
    key = str(_ready(scope, "costs")["document_key"])

    cited = Reference(DOCUMENT, key, locator, "hash of costs")
    assert resolve(cited, scope, None) is None


@pytest.mark.parametrize("bad", ["\0", "\ud800"])
def test_text_postgres_cannot_hold_is_unavailable(scope: str, bad: str) -> None:
    key = str(_ready(scope, "costs")["document_key"])

    for cited in (
        Reference(DOCUMENT, key + bad, "0", "hash of costs"),
        Reference(DOCUMENT, key, "0", "hash of costs" + bad),
    ):
        assert resolve(cited, scope, None) is None


@pytest.mark.parametrize(
    ("locator", "label"),
    [
        (Locator(slide=2, section_path=("Costs",)), "f, slide 2"),
        (Locator(page=4, section_path=("Costs",)), "f, page 4"),
        (Locator(json_path="$.items[0]"), "f, $.items[0]"),
        (Locator(section_path=("Costs", "Travel")), "f, section Costs > Travel"),
        (Locator(), "f, passage 1"),
    ],
)
def test_a_label_names_the_place_the_format_has(locator: Locator, label: str) -> None:
    assert chunk_label("f", {"locator": locator.to_json(), "ordinal": 0}) == label
