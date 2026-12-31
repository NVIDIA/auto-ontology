# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``PostgresVDB.delete_by_conversation`` against a real collection table."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator

import psycopg
import pytest

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.vdb.postgres import PostgresVDB


@pytest.fixture
def vdb() -> Iterator[PostgresVDB]:
    """Turn rows of two conversations, one of them in two databases."""
    name = f"conv_delete_{uuid.uuid4().hex[:8]}"
    try:
        conn = psycopg.connect(get_postgres_connection_string(), connect_timeout=3)
    except Exception as exc:  # noqa: BLE001 -- no database, nothing to assert
        pytest.skip(f"postgres not reachable: {exc}")

    rows = [
        ("shared", "42", "turn-0"),
        ("shared", "42", "turn-1"),
        ("shared", "42", "turn-stale"),
        ("shared", "42", None),
        ("shared", "7", "turn-9"),
        ("other", "42", "turn-0"),
    ]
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
                [
                    (db, json.dumps({"conversation_id": conv, "id": turn}))
                    for db, conv, turn in rows
                ],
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


def _remaining(vdb: PostgresVDB) -> set[tuple[str, str, str | None]]:
    with psycopg.connect(vdb.connection_string) as conn:
        rows = conn.execute(
            f"SELECT database_name, langchain_metadata ->> 'conversation_id', "
            f"langchain_metadata ->> 'id' FROM vdb.{vdb.collection_name}"
        ).fetchall()
    return {tuple(row) for row in rows}


def test_kept_ids_survive_and_the_rest_of_the_conversation_goes(
    vdb: PostgresVDB,
) -> None:
    deleted = vdb.delete_by_conversation("shared", "42", keep_ids=["turn-0", "turn-1"])

    assert deleted == 2
    assert _remaining(vdb) == {
        ("shared", "42", "turn-0"),
        ("shared", "42", "turn-1"),
        ("shared", "7", "turn-9"),
        ("other", "42", "turn-0"),
    }


def test_without_kept_ids_the_whole_conversation_goes(vdb: PostgresVDB) -> None:
    assert vdb.delete_by_conversation("shared", "42") == 4
    assert _remaining(vdb) == {("shared", "7", "turn-9"), ("other", "42", "turn-0")}
