# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``PostgresVDB.stored_placements`` against a real collection table."""

from __future__ import annotations

import json
import uuid

import psycopg
import pytest

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.vdb.postgres import PostgresVDB


@pytest.fixture
def vdb():
    """A collection with the promoted ``database_name`` column."""
    name = f"placements_{uuid.uuid4().hex[:8]}"
    try:
        conn = psycopg.connect(get_postgres_connection_string(), connect_timeout=3)
    except Exception as exc:  # noqa: BLE001 -- no database, nothing to assert
        pytest.skip(f"postgres not reachable: {exc}")

    rows = [("t-shared", "a"), ("t-shared", "a"), ("t-only-b", "b"), ("t-none", None)]
    with conn:
        with conn.cursor() as cur:
            cur.execute("CREATE SCHEMA IF NOT EXISTS vdb")
            cur.execute(
                f"CREATE TABLE vdb.{name} ("
                "  langchain_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),"
                "  content text,"
                "  database_name text,"
                "  langchain_metadata jsonb)"
            )
            cur.executemany(
                f"INSERT INTO vdb.{name} (content, database_name, langchain_metadata)"
                " VALUES ('x', %s, %s)",
                [(db, json.dumps({"id": node_id})) for node_id, db in rows],
            )
        conn.commit()
    try:
        yield PostgresVDB(
            connection_string=get_postgres_connection_string(),
            collection_name=name,
            schema_name="vdb",
        )
    finally:
        with psycopg.connect(get_postgres_connection_string()) as cleanup:
            with cleanup.cursor() as cur:
                cur.execute(f"DROP TABLE IF EXISTS vdb.{name}")
            cleanup.commit()


def test_each_named_id_with_every_database_it_has_a_vector_in(
    vdb: PostgresVDB,
) -> None:
    assert vdb.stored_placements(["t-shared", "t-only-b", "t-none", "t-missing"]) == {
        ("t-shared", "a"),
        ("t-only-b", "b"),
        ("t-none", ""),
    }


def test_no_ids_asks_nothing(vdb: PostgresVDB) -> None:
    assert vdb.stored_placements([]) == set()


def test_lookups_are_chunked(vdb: PostgresVDB) -> None:
    assert vdb.stored_placements(["t-shared", "t-only-b"], batch_size=1) == {
        ("t-shared", "a"),
        ("t-only-b", "b"),
    }


def test_a_placement_delete_leaves_the_id_s_other_databases(vdb: PostgresVDB) -> None:
    """A NULL database is the ``""`` placement."""
    deleted = vdb.delete_placements(
        [("t-shared", "a"), ("t-none", ""), ("t-only-b", "a")]
    )

    assert deleted == 3
    assert vdb.stored_placements(["t-shared", "t-only-b", "t-none"]) == {
        ("t-only-b", "b")
    }
