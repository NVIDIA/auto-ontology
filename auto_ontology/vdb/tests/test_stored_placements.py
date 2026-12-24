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
from auto_ontology.vdb.postgres import PostgresVDB, placement_row_id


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


def test_a_placement_s_own_row_survives_its_clear(vdb: PostgresVDB) -> None:
    """A write by placement, then a clear that keeps it, leaves exactly one."""
    own = placement_row_id("t-shared", "a")
    with psycopg.connect(get_postgres_connection_string()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"INSERT INTO vdb.{vdb.collection_name}"
                " (langchain_id, content, database_name, langchain_metadata)"
                " VALUES (%s, 'mine', 'a', %s)",
                (own, json.dumps({"id": "t-shared"})),
            )
        conn.commit()

    deleted = vdb.delete_placements([("t-shared", "a")], keep_placement_rows=True)

    assert deleted == 2
    with psycopg.connect(get_postgres_connection_string()) as conn:
        left = conn.execute(
            f"SELECT langchain_id::text FROM vdb.{vdb.collection_name}"
            " WHERE langchain_metadata ->> 'id' = 't-shared'"
        ).fetchall()
    assert left == [(own,)]
    assert vdb.stored_placements(["t-only-b"]) == {("t-only-b", "b")}


def test_placement_row_ids_differ_by_database() -> None:
    assert placement_row_id("t", "a") != placement_row_id("t", "b")
    assert placement_row_id("t", None) == placement_row_id("t", "")


def test_writing_a_placement_twice_keeps_one_row() -> None:
    """Through a real store: the second write by placement replaces the first,
    and the same id in another database is a row of its own."""
    from auto_ontology.vdb.records import to_vdb_records

    name = f"placement_write_{uuid.uuid4().hex[:8]}"
    try:
        psycopg.connect(get_postgres_connection_string(), connect_timeout=3).close()
    except Exception as exc:  # noqa: BLE001 -- no database, nothing to assert
        pytest.skip(f"postgres not reachable: {exc}")
    store = PostgresVDB(
        connection_string=get_postgres_connection_string(),
        collection_name=name,
        schema_name="vdb",
    )

    def row(database: str, text: str) -> dict:
        return {
            "text": text,
            "metadata": {
                "id": "t1",
                "database_name": database,
                "embedding": [0.001] * 2048,
            },
        }

    try:
        store.run(
            to_vdb_records([row("a", "first"), row("b", "other")]), by_placement=True
        )
        store.run(to_vdb_records([row("a", "second")]), by_placement=True)

        with psycopg.connect(get_postgres_connection_string()) as conn:
            rows = conn.execute(
                f"SELECT database_name, content FROM vdb.{name} ORDER BY 1"
            ).fetchall()
        assert rows == [("a", "second"), ("b", "other")]
    finally:
        store.close()
        with psycopg.connect(get_postgres_connection_string()) as conn:
            conn.execute(f"DROP TABLE IF EXISTS vdb.{name}")
            conn.commit()


def test_fetch_placement_rows_for_diff_scopes_by_placement_and_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.vdb.postgres as pg_mod

    executed: list[tuple[str, tuple]] = []

    class FakeCursor:
        def execute(self, query: object, params: tuple = ()) -> None:
            executed.append((str(query), params))

        def fetchall(self) -> list[tuple]:
            return [
                ("t1", "db_a", "Term: Order.", "m1", "row-a"),
                ("t1", "db_b", "Term: Order.", None, "row-b"),
                ("pql1", "", "PQL text", "m1", "row-pql"),
            ]

        def __enter__(self) -> FakeCursor:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    class FakeConn:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def __enter__(self) -> FakeConn:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    vdb = PostgresVDB(
        connection_string="postgresql://unused",
        collection_name="col",
        schema_name="vdb",
    )
    monkeypatch.setattr(vdb, "_table_exists", lambda: True)
    monkeypatch.setattr(pg_mod.psycopg, "connect", lambda *a, **kw: FakeConn())

    rows = vdb.fetch_placement_rows_for_diff(["Term", "PqlAnalysis"])

    assert rows == {
        ("t1", "db_a"): [("Term: Order.", "m1", "row-a")],
        ("t1", "db_b"): [("Term: Order.", None, "row-b")],
        ("pql1", ""): [("PQL text", "m1", "row-pql")],
    }
    assert executed[0][1] == (["Term", "PqlAnalysis"],)

    vdb.fetch_placement_rows_for_diff(["Term"], database_name="db_a")
    assert executed[1][1] == (["Term"], "db_a")


def test_delete_superseded_placements_keeps_placement_row_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.vdb.postgres as pg_mod

    executed: list[tuple] = []

    class FakeCursor:
        rowcount = 2

        def execute(self, query: object, params: tuple = ()) -> None:
            executed.append(params)

        def __enter__(self) -> FakeCursor:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    class FakeConn:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def __enter__(self) -> FakeConn:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    vdb = PostgresVDB(
        connection_string="postgresql://unused",
        collection_name="col",
        schema_name="vdb",
    )
    monkeypatch.setattr(vdb, "_table_exists", lambda: True)
    monkeypatch.setattr(pg_mod.psycopg, "connect", lambda *a, **kw: FakeConn())

    deleted = vdb.delete_superseded_placements(
        {
            ("t1", "db_a"): ["old-a1"],
            ("pql1", ""): ["old-pql"],
        }
    )

    assert deleted == 2
    assert executed == [
        (
            ["old-a1", "old-pql"],
            [placement_row_id("t1", "db_a"), placement_row_id("pql1", "")],
        )
    ]
