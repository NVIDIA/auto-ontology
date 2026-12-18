# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Database and conversation searches can recover rows the HNSW index misses.

The case it exists for: many rows outside the slice sit nearer the query than
any row inside it. The index hands only its ``hnsw.ef_search`` nearest to the
``WHERE``, so a filtered index search returns nothing; the first test shows
that against a real index, so the second is known to test something.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from unittest.mock import Mock, patch

import psycopg
import pytest
from langchain_core.documents import Document

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.vdb.postgres import PostgresVDB, dispose_engine

_THEIRS = 200


@pytest.fixture
def collection(request: pytest.FixtureRequest) -> Iterator[str]:
    """A small HNSW-indexed collection: theirs near the query, mine far."""
    vector_type = (
        "halfvec" if getattr(request, "param", None) == "halfvec" else "vector"
    )
    name = f"probe_{uuid.uuid4().hex[:8]}"
    try:
        conn = psycopg.connect(get_postgres_connection_string(), connect_timeout=3)
    except Exception as exc:  # noqa: BLE001 -- no database, nothing to assert
        pytest.skip(f"postgres not reachable: {exc}")

    with conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute("CREATE SCHEMA IF NOT EXISTS vdb")
            cur.execute(
                f"CREATE TABLE vdb.{name} ("
                "  langchain_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),"
                "  content text,"
                f"  embedding {vector_type}(3),"
                "  database_name varchar(100),"
                "  label varchar(100),"
                "  langchain_metadata jsonb)"
            )
            rows = [
                (f"theirs {n}", f"[1,{n / 10_000},0]", "mem", "t")
                for n in range(_THEIRS)
            ] + [
                ("mine near", "[0.6,0.8,0]", "mem", "m"),
                ("mine far", "[0,1,0]", "mem", "m"),
                ("mine elsewhere", "[1,0,0]", "other", "m"),
            ]
            for content, vector, database, conversation in rows:
                cur.execute(
                    f"INSERT INTO vdb.{name} "
                    "(content, embedding, database_name, label, langchain_metadata) "
                    "VALUES (%s, %s, %s, 'Conversation', %s)",
                    (
                        content,
                        vector,
                        database,
                        psycopg.types.json.Jsonb({"conversation_id": conversation}),
                    ),
                )
            cur.execute(
                f"CREATE INDEX ON vdb.{name} USING hnsw (embedding {vector_type}_cosine_ops)"
            )
        conn.commit()
    try:
        yield name
    finally:
        with psycopg.connect(get_postgres_connection_string()) as cleanup:
            with cleanup.cursor() as cur:
                cur.execute(f"DROP TABLE IF EXISTS vdb.{name}")
            cleanup.commit()


def _store(name: str) -> PostgresVDB:
    return PostgresVDB(
        connection_string=get_postgres_connection_string(),
        schema_name="vdb",
        collection_name=name,
        vector_size=3,
    )


def test_a_filtered_index_search_misses_the_slice(collection: str) -> None:
    # One candidate, and no scanning on for more: whichever row the graph
    # walk lands on, it is one of theirs, so the filter leaves nothing.
    query = (
        f"SELECT content FROM vdb.{collection} "
        "WHERE database_name = 'mem' "
        "AND langchain_metadata ->> 'conversation_id' = 'm' "
        "ORDER BY embedding <=> '[1,0,0]' LIMIT 2"
    )
    with psycopg.connect(get_postgres_connection_string()) as conn:
        with conn.cursor() as cur:
            cur.execute("SET enable_seqscan = off")
            cur.execute("SET hnsw.ef_search = 1")
            cur.execute("SET hnsw.iterative_scan = off")
            cur.execute(f"EXPLAIN {query}")
            plan = "\n".join(row[0] for row in cur.fetchall())
            cur.execute(query)
            assert cur.fetchall() == [], plan


def test_the_slice_is_searched_exactly(collection: str) -> None:
    hits = _store(collection).retrieval_within(
        [1.0, 0.0, 0.0],
        {("mem", "m")},
        field="conversation_id",
        label="Conversation",
        top_k=5,
    )

    assert [hit["text"] for hit in hits] == ["mine near", "mine far"]
    assert hits[0]["metadata"] == {
        "conversation_id": "m",
        "database_name": "mem",
        "label": "Conversation",
    }
    assert hits[0]["_distance"] == pytest.approx(0.4, abs=1e-3)


def test_a_pair_is_matched_on_both_its_halves(collection: str) -> None:
    hits = _store(collection).retrieval_within(
        [1.0, 0.0, 0.0],
        {("other", "m"), ("mem", "nobody")},
        field="conversation_id",
        label="Conversation",
        top_k=5,
    )

    assert [hit["text"] for hit in hits] == ["mine elsewhere"]


def test_top_k_caps_the_hits(collection: str) -> None:
    hits = _store(collection).retrieval_within(
        [1.0, 0.0, 0.0],
        {("mem", "m")},
        field="conversation_id",
        label="Conversation",
        top_k=1,
    )

    assert [hit["text"] for hit in hits] == ["mine near"]


@pytest.fixture
def search(
    collection: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[PostgresVDB, Mock]:
    # Control just the first pass so the test doesn't depend on the planner
    # choosing HNSW on a tiny table. The retry runs against real pgvector.
    vdb = _store(collection)
    store = vdb._get_store()
    assert store is not None
    first = Mock(return_value=[])
    monkeypatch.setattr(store, "similarity_search_with_score_by_vector", first)
    return vdb, first


@pytest.mark.parametrize(
    "collection, top_k", [("vector", 1), ("halfvec", 5)], indirect=["collection"]
)
def test_database_search_recovers_a_missed_label(
    collection: str, search: tuple[PostgresVDB, Mock], top_k: int
) -> None:
    # The closer rows have the wrong label, the wrong database, or both.
    with psycopg.connect(get_postgres_connection_string()) as conn:
        conn.execute(
            f"UPDATE vdb.{collection} SET label = 'Term' "
            "WHERE langchain_metadata ->> 'conversation_id' = 'm'"
        )
    vdb, _ = search
    hits = vdb.retrieval(
        [[1.0, 0.0, 0.0]], top_k=top_k, where={"database_name": "mem", "label": "Term"}
    )[0]
    assert [hit["text"] for hit in hits] == ["mine near", "mine far"][:top_k]
    assert hits[0]["metadata"] == {
        "database_name": "mem",
        "label": "Term",
        "conversation_id": "m",
    }
    assert hits[0]["_distance"] == pytest.approx(0.4, abs=1e-3)


def test_retry_replaces_partial_hits_even_when_now_empty(
    search: tuple[PostgresVDB, Mock],
) -> None:
    vdb, first = search
    first.return_value = [(Document(page_content="since removed"), 0.0)]
    for database, expected in [("other", ["mine elsewhere"]), ("missing", [])]:
        hits = vdb.retrieval(
            [[1.0, 0.0, 0.0]], top_k=2, where={"database_name": database}
        )[0]
        assert [hit["text"] for hit in hits] == expected


@pytest.mark.parametrize(
    "where, top_k",
    [
        (None, 2),
        ({"label": "Term"}, 2),
        ({"database_name": "mem", "label": "Term"}, 1),
        ({"database_name": "mem", "schema_name": "public"}, 2),
        ({"database_name": "mem", "label": {"$in": ["Term"]}}, 2),
    ],
)
def test_no_retry_for_full_or_unsupported_searches(
    search: tuple[PostgresVDB, Mock], where: dict | None, top_k: int
) -> None:
    vdb, first = search
    first.return_value = [(Document(page_content="first"), 0.25)]
    with patch.object(vdb, "_exact_database_hits") as retry:
        hits = vdb.retrieval([[1.0, 0.0, 0.0]], top_k=top_k, where=where)
    retry.assert_not_called()
    assert hits[0][0]["text"] == "first"


def test_failed_retry_keeps_first_hits_and_the_rest_of_the_batch(
    search: tuple[PostgresVDB, Mock],
) -> None:
    vdb, first = search
    first.side_effect = [
        [(Document(page_content="first"), 0.25)],
        [(Document(page_content="second"), 0.5)],
    ]
    with patch.object(
        vdb, "_exact_database_hits", side_effect=psycopg.errors.QueryCanceled()
    ) as retry:
        hits = vdb.retrieval(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], top_k=2, where={"database_name": "mem"}
        )
    assert retry.call_count == 2
    assert [[row["text"] for row in page] for page in hits] == [["first"], ["second"]]


def test_a_busy_pool_cannot_be_bypassed_by_a_retry(
    collection: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTO_ONTOLOGY_VDB_POOL_SIZE", "1")
    monkeypatch.setenv("AUTO_ONTOLOGY_VDB_MAX_OVERFLOW", "0")
    dispose_engine()
    try:
        vdb = _store(collection)
        store = vdb._get_store()
        assert store is not None
        first = [(Document(page_content="first"), 0.25)]
        monkeypatch.setattr(
            store, "similarity_search_with_score_by_vector", Mock(return_value=first)
        )

        def lookup() -> list[str]:
            page = vdb.retrieval(
                [[1.0, 0.0, 0.0]], top_k=2, where={"database_name": "other"}
            )[0]
            return [hit["text"] for hit in page]

        # Hold the only checkout through the retry, then return it and try again.
        engine = vdb._get_engine()
        held = engine._run_as_sync(engine._pool.connect().start())
        try:
            assert lookup() == ["first"]
        finally:
            engine._run_as_sync(held.close())
        assert lookup() == ["mine elsewhere"]
    finally:
        dispose_engine()
