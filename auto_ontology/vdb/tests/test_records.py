# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embedded rows must reach the store in the shape retrieval reads back.

Retrieval reads a hit's ``metadata["id"]``, ``label``, ``name`` and friends
from the *top level* of the stored metadata, so a converter that tucked them
away, or a search that returned something else, would make every hit look
empty without raising. The round trip below writes through the real
:class:`PostgresVDB` and reads back through the real :class:`Retriever`; only
the embedding endpoint is replaced.
"""

from __future__ import annotations

import uuid
from typing import Any, Iterator

import psycopg
import pytest

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.utils.embedding import EmbedParams
from auto_ontology.utils.embedding_rows import build_embed_row
from auto_ontology.vdb.postgres import PostgresVDB, _COPY_COLUMN_NAMES
from auto_ontology.vdb.records import to_vdb_records, write_embedded_rows

_DIMENSIONS = 2048


def _row(node_id: str, embedding: Any, text: str = "orders table") -> dict:
    row = build_embed_row(
        text=text,
        node_id=node_id,
        label="Table",
        name=node_id,
        schema_name="public",
        database_name="shop",
    )
    if embedding is not None:
        row["metadata"]["embedding"] = embedding
    return row


def test_a_record_keeps_the_metadata_retrieval_reads() -> None:
    [[record]] = to_vdb_records([_row("t1", [0.5, 0.25])])

    assert record["document_type"] == "text"
    metadata = record["metadata"]
    assert {k: metadata[k] for k in ("id", "label", "name", "database_name")} == {
        "id": "t1",
        "label": "Table",
        "name": "t1",
        "database_name": "shop",
    }
    assert metadata["embedding"] == [0.5, 0.25]
    assert metadata["content"] == "orders table"
    assert metadata["content_metadata"]["page_number"] == -1
    assert metadata["content_metadata"]["id"] == "t1"
    assert metadata["source_metadata"] == {
        "source_id": "auto_ontology:t1",
        "source_name": "auto_ontology:t1",
    }


def test_the_callers_row_is_not_mutated() -> None:
    row = _row("t1", [0.5])
    to_vdb_records([row])
    assert "content" not in row["metadata"]


@pytest.mark.parametrize(
    "row",
    [
        _row("missing", None),
        # What a failed request leaves: present, but empty.
        _row("empty", []),
        _row("blank", [0.5], text="   "),
    ],
    ids=["missing", "empty", "blank-text"],
)
def test_rows_that_cannot_be_searched_are_dropped(row: dict) -> None:
    assert to_vdb_records([row]) == []


def test_nothing_to_write_is_falsy() -> None:
    """``[[]]`` is truthy, and callers use truthiness to decide whether to write."""
    assert to_vdb_records([]) == []
    assert to_vdb_records([_row("empty", [])]) == []


def test_a_dataframe_is_accepted() -> None:
    import pandas as pd

    [[record]] = to_vdb_records(pd.DataFrame([_row("t1", [0.5])]))
    assert record["metadata"]["id"] == "t1"


# ---------------------------------------------------------------------------
# Round trip through Postgres
# ---------------------------------------------------------------------------


def _unit(axis: int) -> list[float]:
    vector = [0.0] * _DIMENSIONS
    vector[axis] = 1.0
    return vector


@pytest.fixture
def vdb() -> Iterator["PostgresVDB"]:
    connection_string = get_postgres_connection_string()
    try:
        psycopg.connect(connection_string, connect_timeout=3).close()
    except Exception as exc:  # noqa: BLE001 -- no database, nothing to assert
        pytest.skip(f"postgres not reachable: {exc}")

    name = f"probe_{uuid.uuid4().hex[:8]}"
    store = PostgresVDB(
        connection_string=connection_string,
        collection_name=name,
        schema_name="vdb",
    )
    try:
        yield store
    finally:
        store.close()
        with psycopg.connect(connection_string) as conn:
            conn.execute(f"DROP TABLE IF EXISTS vdb.{name}")


def test_written_rows_come_back_from_a_search(
    vdb: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.utils import retriever as retriever_mod

    written = write_embedded_rows(
        vdb,
        [
            _row("orders", _unit(0), text="orders table"),
            _row("customers", _unit(1), text="customers table"),
            _row("failed", [], text="never embedded"),
        ],
    )
    assert written == 2

    sent: list[tuple[list[str], str, dict]] = []

    def _embed(texts: list[str], params: Any, input_type: str, **kw: Any) -> list:
        sent.append((texts, input_type, kw))
        return [_unit(1)]

    monkeypatch.setattr(retriever_mod, "embed_texts", _embed)
    retriever = retriever_mod.Retriever(vdb, EmbedParams("m", "http://unused"))

    hits = retriever.query(
        "who buys", top_k=5, vdb_kwargs={"where": {"database_name": "shop"}}
    )

    # Retriever.query's own retry is the only one on this path, and each
    # attempt is bounded, so a dead endpoint cannot hold a question for long.
    assert sent == [(["who buys"], "query", {"timeout": 60.0, "retries": 0})]
    assert [hit["metadata"]["id"] for hit in hits] == ["customers", "orders"]
    best = hits[0]
    assert best["text"] == "customers table"
    assert best["metadata"]["label"] == "Table"
    assert best["_distance"] == pytest.approx(0.0, abs=1e-3)
    assert "embedding" not in best["metadata"]
    # The filter is applied by the store, not after the fact.
    assert (
        retriever.query("who buys", vdb_kwargs={"where": {"database_name": "x"}}) == []
    )


def _turn(node_id: str, conversation_id: str, axis: int) -> dict:
    row = build_embed_row(
        text=f"turn {node_id}",
        node_id=node_id,
        label="Conversation",
        name=node_id,
        schema_name="",
        database_name="shared",
        extra={"conversation_id": conversation_id},
    )
    row["metadata"]["embedding"] = _unit(axis)
    return row


def _count(vdb: Any) -> int:
    with psycopg.connect(vdb.connection_string) as conn:
        return conn.execute(
            f"SELECT count(*) FROM vdb.{vdb.collection_name}"
        ).fetchone()[0]


def _snapshot(vdb: Any) -> list[tuple[str, str, str]]:
    with psycopg.connect(vdb.connection_string) as conn:
        return conn.execute(
            f"SELECT langchain_metadata ->> 'id', content, embedding::text "
            f"FROM vdb.{vdb.collection_name} "
            "ORDER BY langchain_metadata ->> 'id'"
        ).fetchall()


@pytest.mark.parametrize("upsert", [False, True])
def test_a_failed_copy_chunk_rolls_back_the_whole_write(vdb: Any, upsert: bool) -> None:
    """A later failing chunk must undo earlier chunks in the same write."""
    vdb.create_index()
    if upsert:
        vdb.run(to_vdb_records([_turn("existing", "c1", 0)]), upsert=True)
    before = _snapshot(vdb)

    good = _turn("existing" if upsert else "new", "c1", 1)
    bad = _turn("bad", "c1", 0)
    bad["metadata"]["embedding"] = [1.0]

    # The first chunk is valid. The second fails while COPY is writing it.
    with pytest.raises(psycopg.Error):
        vdb.write_to_index(
            to_vdb_records([good, bad]),
            batch_size=1,
            upsert=upsert,
        )

    assert _snapshot(vdb) == before


def test_an_upsert_replaces_the_vector_rather_than_adding_a_copy(vdb: Any) -> None:
    vdb.run(to_vdb_records([_turn("t1", "c1", 0)]), upsert=True)
    vdb.run(to_vdb_records([_turn("t1", "c1", 1)]), upsert=True)

    assert _count(vdb) == 1
    with psycopg.connect(vdb.connection_string) as conn:
        content, vector = conn.execute(
            f"SELECT langchain_metadata ->> 'id', embedding::text "
            f"FROM vdb.{vdb.collection_name}"
        ).fetchone()
    assert content == "t1"
    # The second vector, not the first. One row with the right id is also what
    # a write that did nothing on conflict would leave behind.
    assert [float(value) for value in vector.strip("[]").split(",")] == _unit(1)


def test_duplicate_ids_in_one_upsert_batch_keep_the_last_row(vdb: Any) -> None:
    written = vdb.write_to_index(
        to_vdb_records(
            [
                _turn("t1", "c1", 0),
                _turn("t1", "c1", 1),
            ]
        ),
        batch_size=1,
        upsert=True,
    )

    assert written == 1
    assert _count(vdb) == 1
    with psycopg.connect(vdb.connection_string) as conn:
        node_id, vector = conn.execute(
            f"SELECT langchain_metadata ->> 'id', embedding::text "
            f"FROM vdb.{vdb.collection_name}"
        ).fetchone()
    assert node_id == "t1"
    assert [float(value) for value in vector.strip("[]").split(",")] == _unit(1)


def test_copy_columns_match_the_real_collection_schema(vdb: Any) -> None:
    vdb.create_index()
    with psycopg.connect(vdb.connection_string) as conn:
        columns = {
            row[0]
            for row in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = %s AND table_name = %s",
                (vdb.schema_name, vdb.collection_name),
            )
        }
    assert columns == set(_COPY_COLUMN_NAMES)


def _row_ids(vdb: Any, node_id: str) -> list[str]:
    with psycopg.connect(vdb.connection_string) as conn:
        return [
            row[0]
            for row in conn.execute(
                f"SELECT langchain_id::text FROM vdb.{vdb.collection_name} "
                "WHERE langchain_metadata ->> 'id' = %s",
                (node_id,),
            )
        ]


def test_superseding_spares_a_row_another_writer_added_in_the_meantime(
    vdb: Any,
) -> None:
    vdb.run(to_vdb_records([_turn("t1", "c1", 0)]))
    read = _row_ids(vdb, "t1")
    # Another writer's own vector for the node, appended after the read.
    vdb.run(to_vdb_records([_turn("t1", "c1", 2)]))
    vdb.run(to_vdb_records([_turn("t1", "c1", 1)]), upsert=True)

    vdb.delete_superseded({"t1": read})

    # The old row is gone; the other writer's and the upserted rows are not.
    assert len(_row_ids(vdb, "t1")) == 2
    assert not set(read) & set(_row_ids(vdb, "t1"))


def test_superseding_keeps_a_row_that_is_both_read_and_the_upserted_one(
    vdb: Any,
) -> None:
    vdb.run(to_vdb_records([_turn("t1", "c1", 0)]), upsert=True)
    read = _row_ids(vdb, "t1")
    vdb.run(to_vdb_records([_turn("t1", "c1", 1)]), upsert=True)

    assert vdb.delete_superseded({"t1": read}) == 0

    assert _row_ids(vdb, "t1") == read


def test_superseding_deletes_the_rows_that_were_read_and_spares_the_upserted_one(
    vdb: Any,
) -> None:
    # An old row (random id, written before upserts), its replacement, and a
    # bystander that is not being replaced.
    vdb.run(to_vdb_records([_turn("t1", "c1", 0), _turn("t2", "c1", 0)]))
    read = _row_ids(vdb, "t1")
    vdb.run(to_vdb_records([_turn("t1", "c1", 1)]), upsert=True)
    assert _count(vdb) == 3

    assert vdb.delete_superseded({"t1": read}) == 1

    assert _count(vdb) == 2
    with psycopg.connect(vdb.connection_string) as conn:
        vector = conn.execute(
            f"SELECT embedding::text FROM vdb.{vdb.collection_name} "
            "WHERE langchain_metadata ->> 'id' = 't1'"
        ).fetchone()[0]
    # The replacement survived, not the old row.
    assert [float(value) for value in vector.strip("[]").split(",")] == _unit(1)


def test_an_id_is_hashed_as_given(vdb: Any) -> None:
    """Padding is part of the id everywhere else that reads this metadata, so
    folding it away here would have one record replace the other."""
    vdb.run(to_vdb_records([_turn("t1", "c1", 0)]), upsert=True)
    vdb.run(to_vdb_records([_turn(" t1", "c1", 1)]), upsert=True)

    assert _count(vdb) == 2


def test_a_plain_write_still_appends(vdb: Any) -> None:
    vdb.run(to_vdb_records([_turn("t1", "c1", 0)]))
    vdb.run(to_vdb_records([_turn("t1", "c1", 0)]))

    assert _count(vdb) == 2


def test_clearing_one_conversation_leaves_the_others(vdb: Any) -> None:
    vdb.run(to_vdb_records([_turn("a", "c1", 0), _turn("b", "c2", 1)]), upsert=True)

    assert vdb.delete_by_conversation("shared", "c1") == 1
    with psycopg.connect(vdb.connection_string) as conn:
        left = conn.execute(
            f"SELECT langchain_metadata ->> 'conversation_id' "
            f"FROM vdb.{vdb.collection_name}"
        ).fetchall()
    assert left == [("c2",)]


def test_collection_dimension_mismatch_preserves_existing_rows(
    vdb: PostgresVDB,
) -> None:
    vdb.run(to_vdb_records([_turn("old", "c1", 0)]), upsert=True)
    wrong_size = PostgresVDB(
        connection_string=vdb.connection_string,
        collection_name=vdb.collection_name,
        schema_name=vdb.schema_name,
        vector_size=2,
    )
    row = _turn("new", "c1", 1)
    row["metadata"]["embedding"] = [0.0, 1.0]

    with pytest.raises(ValueError, match=f"stored {_DIMENSIONS}, configured 2"):
        wrong_size.replace_conversation(
            to_vdb_records([row]), database_name="shared", conversation_id="c1"
        )

    assert _count(vdb) == 1
    assert _row_ids(vdb, "old")


def test_invalid_vector_in_replacement_batch_preserves_existing_rows(
    vdb: PostgresVDB,
) -> None:
    vdb.run(to_vdb_records([_turn("old", "c1", 0)]), upsert=True)
    invalid = _turn("invalid", "c1", 1)
    invalid["metadata"]["embedding"] = [0.0, 1.0]

    # The column rejects the wrong-size vector, which aborts the one transaction
    # holding both the delete and the writes.
    with pytest.raises(psycopg.Error, match=f"expected {_DIMENSIONS} dimensions"):
        vdb.replace_conversation(
            to_vdb_records([_turn("valid", "c1", 1), invalid]),
            database_name="shared",
            conversation_id="c1",
        )

    assert _count(vdb) == 1
    assert _row_ids(vdb, "old")


def test_erasing_a_database_needs_no_valid_embedding_setting(vdb: PostgresVDB) -> None:
    """Cleanup after a disconnect must not depend on the embedding model's size."""
    vdb.run(to_vdb_records([_turn("a", "c1", 0)]), upsert=True)
    for bad_size in (2, "not-a-number"):
        erasing = PostgresVDB(
            connection_string=vdb.connection_string,
            collection_name=vdb.collection_name,
            schema_name=vdb.schema_name,
            vector_size=bad_size,
        )
        assert erasing.delete_by_database("other") == []
        assert _count(vdb) == 1

    assert len(erasing.delete_by_database("shared")) == 1
    assert _count(vdb) == 0
