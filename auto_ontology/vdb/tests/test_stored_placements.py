# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``PostgresVDB.stored_placements`` against a real collection table."""

from __future__ import annotations

import json
import uuid
from typing import Any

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
            # Verify index eligibility, not the planner's cost choice on two rows.
            conn.execute("SET LOCAL enable_seqscan = off")
            plan = conn.execute(
                f"EXPLAIN SELECT langchain_id FROM vdb.{name} "
                "WHERE langchain_metadata ->> 'id' = ANY(%s)",
                (["t1", "missing"],),
            ).fetchall()
        assert rows == [("a", "second"), ("b", "other")]
        assert any("Index" in line and "Scan" in line for (line,) in plan)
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
                (
                    "t1",
                    "db_a",
                    "Term: Order.",
                    "m1",
                    "row-a",
                    "Term",
                    {"id": "t1", "embed_model": "m1", "content": "Term: Order."},
                ),
                (
                    "t1",
                    "db_b",
                    "Term: Order.",
                    None,
                    "row-b",
                    "Term",
                    {"id": "t1"},
                ),
                (
                    "pql1",
                    "",
                    "PQL text",
                    "m1",
                    "row-pql",
                    "PqlAnalysis",
                    {"id": "pql1", "embed_model": "m1"},
                ),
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
        ("t1", "db_a"): [
            ("Term: Order.", "m1", "row-a", {"id": "t1", "label": "Term"})
        ],
        ("t1", "db_b"): [
            ("Term: Order.", None, "row-b", {"id": "t1", "label": "Term"})
        ],
        ("pql1", ""): [
            ("PQL text", "m1", "row-pql", {"id": "pql1", "label": "PqlAnalysis"})
        ],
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


def test_fetch_placement_rows_for_diff_raises_on_storage_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.vdb.postgres as pg_mod

    vdb = PostgresVDB(
        connection_string="postgresql://unused",
        collection_name="col",
        schema_name="vdb",
    )
    monkeypatch.setattr(
        pg_mod.psycopg,
        "connect",
        lambda *a, **kw: (_ for _ in ()).throw(psycopg.OperationalError("db down")),
    )

    with pytest.raises(psycopg.OperationalError, match="db down"):
        vdb.fetch_placement_rows_for_diff(["Term"])


def test_prune_placements_acquires_lock_before_rechecking_and_deleting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.vdb.postgres as pg_mod

    events: list[tuple[str, Any]] = []

    class FakeCursor:
        rowcount = 1

        def execute(self, query: object, params: tuple = ()) -> None:
            sql_text = str(query)
            if "pg_advisory_xact_lock" in sql_text:
                events.append(("advisory_lock", params))
            elif "LOCK TABLE" in sql_text:
                events.append(("lock", sql_text))
            elif "DELETE FROM" in sql_text:
                events.append(("delete", (sql_text, params[:2])))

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

    def confirm(candidates: set[tuple[str, str]]) -> set[tuple[str, str]]:
        events.append(("confirm", sorted(candidates)))
        return {("gone", "db_a")}

    deleted = vdb.prune_placements(
        [("t1", "db_b"), ("gone", "db_a")],
        confirm,
        advisory_locks=(12345,),
        live_placements_sql="SELECT id, db FROM live",
    )

    assert deleted == 1
    assert events[0] == ("advisory_lock", (12345,))
    assert events[1][0] == "lock"
    assert "SHARE ROW EXCLUSIVE MODE" in events[1][1]
    assert events[2] == ("confirm", [("gone", "db_a"), ("t1", "db_b")])
    assert events[3][0] == "delete"
    assert "NOT EXISTS" in events[3][1][0]
    assert "SELECT id, db FROM live" in events[3][1][0]
    assert events[3][1][1] == (["gone"], ["db_a"])


def test_publish_placements_locks_filters_upserts_and_deletes_superseded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.vdb.postgres as pg_mod

    events: list[tuple[str, Any]] = []

    class FakeCursor:
        rowcount = 1

        def execute(self, query: object, params: tuple = ()) -> None:
            sql_text = str(query)
            if "LOCK TABLE" in sql_text:
                events.append(("lock", "SHARE ROW EXCLUSIVE MODE" in sql_text))
            elif "DELETE FROM" in sql_text:
                events.append(("delete_superseded", params))

        def __enter__(self) -> FakeCursor:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    class FakeConn:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def commit(self) -> None:
            pass

        def __enter__(self) -> FakeConn:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    vdb = PostgresVDB(
        connection_string="postgresql://unused",
        collection_name="col",
        schema_name="vdb",
    )
    monkeypatch.setattr(
        vdb, "create_index", lambda: events.append(("create_index", True))
    )
    monkeypatch.setattr(
        vdb,
        "_upsert_copy_with_cursor",
        lambda cur, target, rows, batch_size: events.append(
            ("upsert", [r[0] for r in rows])
        ),
    )
    monkeypatch.setattr(pg_mod.psycopg, "connect", lambda *a, **kw: FakeConn())

    records = [
        [
            {
                "text": "stale",
                "metadata": {"id": "t1", "database_name": "a", "embedding": [0.1]},
            },
            {
                "text": "keep",
                "metadata": {"id": "t2", "database_name": "b", "embedding": [0.2]},
            },
        ]
    ]
    written = vdb.publish_placements(
        records,
        {("t1", "a"): ["old-1"], ("t2", "b"): ["old-2"]},
        filter_current=lambda items: [r for r in items if r["metadata"]["id"] == "t2"],
    )

    assert written == 1
    assert events == [
        ("create_index", True),
        ("lock", True),
        ("upsert", [placement_row_id("t2", "b")]),
        ("delete_superseded", (["old-2"], [placement_row_id("t2", "b")])),
    ]


def test_two_session_delayed_prune_keeps_reattached_placement() -> None:
    """@cafzal regression: a blocked prune must re-read committed state after
    the table lock is released and spare a placement reattached in the meantime.
    """
    import threading
    import time

    from auto_ontology.vdb.records import to_vdb_records

    name = f"delayed_prune_{uuid.uuid4().hex[:8]}"
    try:
        dsn = get_postgres_connection_string()
        psycopg.connect(dsn, connect_timeout=3).close()
    except Exception as exc:  # noqa: BLE001 -- no database, nothing to assert
        pytest.skip(f"postgres not reachable: {exc}")

    store = PostgresVDB(
        connection_string=dsn,
        collection_name=name,
        schema_name="vdb",
    )

    def row(database: str, text: str) -> dict:
        return {
            "text": text,
            "metadata": {
                "id": "t1",
                "label": "Term",
                "database_name": database,
                "embedding": [0.001] * 2048,
            },
        }

    # Simulated committed memberships modified by another session.
    committed_lock = threading.Lock()
    committed: set[tuple[str, str]] = {("t1", "a")}

    def confirm_removed(candidates: set[tuple[str, str]]) -> set[tuple[str, str]]:
        with committed_lock:
            return {p for p in candidates if p not in committed}

    result_box: list[int] = []
    errors: list[BaseException] = []

    def run_prune() -> None:
        try:
            result_box.append(store.prune_placements([("t1", "b")], confirm_removed))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    try:
        store.run(
            to_vdb_records([row("a", "sibling"), row("b", "target")]),
            by_placement=True,
        )
        # Session 1 holds SHARE lock while Session 2's prune waits.
        with psycopg.connect(dsn) as blocker:
            blocker.execute(f"LOCK TABLE vdb.{name} IN SHARE MODE")
            worker = threading.Thread(target=run_prune)
            worker.start()

            deadline = time.monotonic() + 5.0
            blocked = False
            with psycopg.connect(dsn, autocommit=True) as observer:
                while time.monotonic() < deadline:
                    row_wait = observer.execute(
                        "SELECT 1 FROM pg_stat_activity "
                        "WHERE pid <> pg_backend_pid() "
                        "  AND wait_event_type = 'Lock' "
                        "  AND query LIKE %s",
                        (f"%{name}%",),
                    ).fetchone()
                    if row_wait is not None:
                        blocked = True
                        break
                    time.sleep(0.05)
            assert blocked, "prune worker did not block on SHARE lock"

            # Session 3 restores the target placement before lock release.
            with committed_lock:
                committed.add(("t1", "b"))
            blocker.commit()
            worker.join(timeout=5.0)

        assert not errors
        assert result_box == [0]
        assert store.stored_placements(["t1"]) == {("t1", "a"), ("t1", "b")}
    finally:
        store.close()
        with psycopg.connect(dsn) as cleanup:
            cleanup.execute(f"DROP TABLE IF EXISTS vdb.{name}")
            cleanup.commit()
