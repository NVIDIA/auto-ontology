# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``PostgresVDB.copy_vectors`` against a real collection table.

A copied row has to be the row an embedding call would have written: same
vector and text, and metadata that says nothing about the row it came from.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.utils.embedding_rows import build_embed_row
from auto_ontology.vdb.postgres import PostgresVDB
from auto_ontology.vdb.records import write_embedded_rows


@pytest.fixture
def vdb() -> Iterator[PostgresVDB]:
    connection_string = get_postgres_connection_string()
    try:
        psycopg.connect(connection_string, connect_timeout=3).close()
    except Exception as exc:  # noqa: BLE001 -- no database, nothing to assert
        pytest.skip(f"postgres not reachable: {exc}")
    name = f"copy_{uuid.uuid4().hex[:8]}"
    try:
        yield PostgresVDB(
            connection_string=connection_string,
            collection_name=name,
            schema_name="vdb",
            vector_size=3,
        )
    finally:
        with psycopg.connect(connection_string) as conn:
            conn.execute(f"DROP TABLE IF EXISTS vdb.{name}")


def _row(node_id: str, text: str, **extra: Any) -> dict[str, Any]:
    return build_embed_row(
        text=text,
        node_id=node_id,
        label="Document",
        name="report",
        schema_name="",
        database_name="shop",
        extra=extra,
    )


def _write(vdb: PostgresVDB, row: dict[str, Any], vector: list[float]) -> None:
    row["metadata"]["embedding"] = vector
    assert write_embedded_rows(vdb, [row]) == 1


def _stored(vdb: PostgresVDB) -> dict[str, tuple[Any, ...]]:
    with psycopg.connect(vdb.connection_string) as conn:
        rows = conn.execute(
            "SELECT langchain_metadata ->> 'id', content, embedding::text, "
            f"database_name, label, langchain_metadata FROM vdb.{vdb.collection_name}"
        ).fetchall()
    assert len({row[0] for row in rows}) == len(rows), "an id is stored twice"
    return {row[0]: row[1:] for row in rows}


def test_a_copy_is_the_row_an_embedding_call_would_have_written(
    vdb: PostgresVDB,
) -> None:
    _write(vdb, _row("old", "Q3 revenue", document_id="d1", gone="x"), [1, 0, 0])
    _write(vdb, _row("written", "Q3 revenue", document_id="d2"), [1, 0, 0])
    copy = _row("new", "Q3 revenue", document_id="d2")

    assert vdb.copy_vectors([("old", "new")], {"new": copy["metadata"]}) == {"new"}

    stored = _stored(vdb)
    *columns, metadata = stored["new"]
    *expected_columns, expected = stored["written"]
    assert columns == expected_columns
    # Rows from the row builders carry page -1; a copy is given none.
    expected["content_metadata"].pop("page_number")
    assert metadata == json.loads(json.dumps(expected).replace("written", "new"))
    assert stored["old"][-1]["document_id"] == "d1"


def test_an_old_id_without_a_vector_is_left_for_the_caller(vdb: PostgresVDB) -> None:
    _write(vdb, _row("old", "text"), [1, 0, 0])
    metadata = {key: _row(key, "text")["metadata"] for key in ("a", "b", "c")}

    copied = vdb.copy_vectors([("old", "a"), ("gone", "b"), ("old", "c")], metadata)

    assert copied == {"a", "c"}
    assert set(_stored(vdb)) == {"old", "a", "c"}


def test_copying_again_and_from_a_doubled_row_stores_one(vdb: PostgresVDB) -> None:
    for _ in range(2):
        _write(vdb, _row("old", "text"), [0, 1, 0])
    metadata = {"new": _row("new", "text")["metadata"]}

    for _ in range(2):
        assert vdb.copy_vectors([("old", "new")], metadata) == {"new"}

    assert vdb.delete_by_ids(["old"]) == 2
    assert set(_stored(vdb)) == {"new"}


def test_every_batch_is_copied(vdb: PostgresVDB) -> None:
    for index in range(3):
        _write(vdb, _row(f"old{index}", f"text {index}"), [index, 1, 0])
    pairs = [(f"old{index}", f"new{index}") for index in range(3)]
    metadata = {new: _row(new, "")["metadata"] for _, new in pairs}

    assert vdb.copy_vectors(pairs, metadata, batch_size=2) == set(metadata)

    stored = _stored(vdb)
    for old, new in pairs:
        assert stored[new][:2] == stored[old][:2]


def test_a_collection_never_written_has_nothing_to_copy(vdb: PostgresVDB) -> None:
    metadata = {"new": _row("new", "text")["metadata"]}
    assert vdb.copy_vectors([("old", "new")], metadata) == set()
    assert vdb.copy_vectors([], {}) == set()
