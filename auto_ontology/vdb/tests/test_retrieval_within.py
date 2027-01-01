# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``PostgresVDB.retrieval_within`` finds a slice's rows the HNSW index misses.

The case it exists for: many rows outside the slice sit nearer the query than
any row inside it. The index hands only its ``hnsw.ef_search`` nearest to the
``WHERE``, so a filtered index search returns nothing; the first test shows
that against a real index, so the second is known to test something.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import psycopg
import pytest

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.vdb.postgres import PostgresVDB

_THEIRS = 200


@pytest.fixture
def collection() -> Iterator[str]:
    """A small HNSW-indexed collection: theirs near the query, mine far."""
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
                "  embedding vector(3),"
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
                f"CREATE INDEX ON vdb.{name} USING hnsw (embedding vector_cosine_ops)"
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
