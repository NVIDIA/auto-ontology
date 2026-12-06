# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A refresh's rows are invisible until published, then replace the live ones.

Against a real Postgres: the behaviour under test is SQL -- a rename inside one
transaction, and a search filter -- so a fake would prove nothing. Skipped when
no database is reachable, like the other store tests.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Iterator

import psycopg
import pytest

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.vdb.postgres import PostgresVDB, new_pending_name

_QUERY = [1.0, 0.0, 0.0, 0.0]


@pytest.fixture
def vdb() -> Iterator[PostgresVDB]:
    try:
        dsn = get_postgres_connection_string()
        psycopg.connect(dsn, connect_timeout=3).close()
    except (KeyError, psycopg.OperationalError) as exc:
        # Unset POSTGRES_* variables, or no server there: nothing to assert.
        # Anything else is a real setup failure and should fail the test.
        pytest.skip(f"postgres not reachable: {exc!r}")

    store = PostgresVDB(
        connection_string=dsn,
        collection_name=f"probe_{uuid.uuid4().hex[:8]}",
        schema_name="vdb",
        vector_size=4,
    )
    yield store
    try:
        with psycopg.connect(dsn) as conn:
            conn.execute(f'DROP TABLE IF EXISTS vdb."{store.collection_name}"')
    finally:
        store.close()


def _record(node: str, database: str | None, label: str = "Table") -> dict[str, Any]:
    return {
        "document_type": "text",
        "text": f"text {node}",
        "metadata": {
            "id": node,
            "label": label,
            "database_name": database,
            "embedding": [1.0, 0.0, 0.0, int(node) / 10],
        },
    }


def _publish(vdb: PostgresVDB, pending: str, database: str, rows: int) -> int:
    """Publish as a refresh that is the newest for *database*."""
    return vdb.publish_pending(pending, database, rows, vdb.begin_attempt(database))


def _ids(vdb: PostgresVDB, where: dict[str, Any] | None = None) -> list[str]:
    hits = vdb.retrieval([_QUERY], top_k=50, where=where)[0]
    return sorted(hit["metadata"]["id"] for hit in hits)


def test_pending_rows_are_hidden_from_every_kind_of_search(vdb: PostgresVDB) -> None:
    pending = new_pending_name("a")
    vdb.run([[_record("1", "a"), _record("2", None)]])
    vdb.run([[_record("3", "a")]], database_name=pending)

    # Unfiltered, filtered by database, and filtered by something else: none
    # sees the pending row, and the row with no database stays visible.
    assert _ids(vdb) == ["1", "2"]
    assert _ids(vdb, {"database_name": "a"}) == ["1"]
    assert _ids(vdb, {"label": "Table"}) == ["1", "2"]
    assert _ids(vdb, {"label": "Column"}) == []


def test_publish_swaps_pending_in_for_the_live_rows(vdb: PostgresVDB) -> None:
    pending = new_pending_name("a")
    vdb.run([[_record("1", "a"), _record("2", "b")]])
    vdb.run([[_record("3", "a"), _record("4", "a")]], database_name=pending)

    assert _publish(vdb, pending, "a", 2) == 2

    assert _ids(vdb, {"database_name": "a"}) == ["3", "4"]
    # Another database is not touched, and the metadata readers see is real.
    assert _ids(vdb, {"database_name": "b"}) == ["2"]
    hit = vdb.retrieval([_QUERY], where={"database_name": "a"})[0][0]
    assert hit["metadata"]["database_name"] == "a"


def test_a_row_count_mismatch_publishes_nothing(vdb: PostgresVDB) -> None:
    """Something removed this run's rows (a reset mid-run): keep the live ones."""
    pending = new_pending_name("a")
    vdb.run([[_record("1", "a")]])
    vdb.run([[_record("2", "a")]], database_name=pending)

    with pytest.raises(RuntimeError, match="expected 2"):
        _publish(vdb, pending, "a", 2)

    assert _ids(vdb, {"database_name": "a"}) == ["1"]
    assert vdb.discard_pending(pending) == 1


def test_concurrent_refreshes_stay_separate(vdb: PostgresVDB) -> None:
    first, second = new_pending_name("a"), new_pending_name("a")
    vdb.run([[_record("1", "a")]], database_name=first)
    vdb.run([[_record("2", "a"), _record("3", "a")]], database_name=second)

    # Discarding one leaves the other whole, which a count over the database
    # could not tell apart.
    assert vdb.discard_pending(first) == 1
    assert _publish(vdb, second, "a", 2) == 2
    assert _ids(vdb, {"database_name": "a"}) == ["2", "3"]


def test_purge_removes_only_stale_pending_rows(vdb: PostgresVDB) -> None:
    stale = f"~pending~{int(time.time()) - 7200}~deadbeef0000"
    fresh = new_pending_name("a")
    vdb.run([[_record("1", "a")]])
    vdb.run([[_record("2", "a")]], database_name=stale)
    vdb.run([[_record("3", "a")]], database_name=fresh)

    assert vdb.purge_stale_pending(older_than_s=3600) == 1

    assert vdb.discard_pending(stale) == 0
    assert vdb.discard_pending(fresh) == 1
    assert _ids(vdb, {"database_name": "a"}) == ["1"]


def test_deleting_a_database_takes_its_in_flight_refresh_with_it(
    vdb: PostgresVDB,
) -> None:
    """Otherwise the refresh would publish and bring the deleted catalog back."""
    mine, other = new_pending_name("a"), new_pending_name("b")
    vdb.run([[_record("1", "a")]])
    vdb.run([[_record("2", "a")]], database_name=mine)
    vdb.run([[_record("3", "b")]], database_name=other)

    vdb.delete_by_database("a")

    assert _ids(vdb, {"database_name": "a"}) == []
    with pytest.raises(RuntimeError, match="expected 1"):
        _publish(vdb, mine, "a", 1)
    # Another database's refresh is untouched.
    assert _publish(vdb, other, "b", 1) == 1
    assert _ids(vdb, {"database_name": "b"}) == ["3"]


def test_content_lookup_ignores_pending_rows(vdb: PostgresVDB) -> None:
    vdb.run([[_record("1", "a")]])
    vdb.run([[_record("1", "a")]], database_name=new_pending_name("a"))

    assert vdb.ids_with_content_containing(["1"], "text 1") == ["1"]


def test_a_negated_database_filter_still_hides_pending_rows(vdb: PostgresVDB) -> None:
    """``$ne`` and ``$nin`` match the reserved name unless it is excluded."""
    vdb.run([[_record("1", "a"), _record("2", "b")]])
    vdb.run([[_record("3", "a")]], database_name=new_pending_name("a"))

    assert _ids(vdb, {"database_name": {"$ne": "a"}}) == ["2"]
    assert _ids(vdb, {"database_name": {"$nin": ["b"]}}) == ["1"]


def _wait_until_blocked_on_update(dsn: str, timeout_s: float = 10.0) -> None:
    """Block until some backend is waiting on a lock inside an ``UPDATE``.

    That is the publish's rename waiting for the staged rows another connection
    holds: the checkpoint the race needs, which a fixed sleep only guesses at.
    """
    deadline = time.monotonic() + timeout_s
    with psycopg.connect(dsn, autocommit=True) as watcher:
        while time.monotonic() < deadline:
            blocked = watcher.execute(
                "SELECT count(*) FROM pg_stat_activity"
                " WHERE datname = current_database()"
                "   AND wait_event_type = 'Lock' AND query ILIKE 'UPDATE%'"
            ).fetchone()[0]
            if blocked:
                return
            time.sleep(0.05)
    pytest.fail("publish never reached the rename")


def test_staged_rows_removed_mid_publish_leave_the_live_ones(
    vdb: PostgresVDB,
) -> None:
    """The sweep and a delete take no advisory lock, so they can win the race.

    A second connection holds the staged rows locked; publish counts them, then
    blocks on the rename. When the other connection commits its delete the rename
    matches nothing. It must roll back, not commit an empty catalog.
    """
    pending = new_pending_name("a")
    vdb.run([[_record("1", "a")]])
    vdb.run([[_record("2", "a")]], database_name=pending)
    attempt = vdb.begin_attempt("a")

    outcome: list[BaseException | int] = []

    def _run_publish() -> None:
        try:
            outcome.append(vdb.publish_pending(pending, "a", 1, attempt))
        except BaseException as exc:  # noqa: BLE001 -- handed back to the test
            outcome.append(exc)

    other = psycopg.connect(vdb.connection_string)
    try:
        other.execute(
            f'DELETE FROM vdb."{vdb.collection_name}" WHERE database_name = %s',
            (pending,),
        )  # uncommitted: row locks held, still visible to the publish's count
        worker = threading.Thread(target=_run_publish)
        worker.start()
        _wait_until_blocked_on_update(vdb.connection_string)
        other.commit()
        worker.join(timeout=20)
    finally:
        other.close()

    assert not worker.is_alive()
    assert len(outcome) == 1 and isinstance(outcome[0], RuntimeError)
    assert "renamed 0" in str(outcome[0])
    assert _ids(vdb, {"database_name": "a"}) == ["1"]


def test_an_older_refresh_finishing_last_cannot_overwrite_the_newer_one(
    vdb: PostgresVDB,
) -> None:
    """Equal row counts, so only the attempt number can tell them apart (#788)."""
    older, newer = new_pending_name("a"), new_pending_name("a")
    first = vdb.begin_attempt("a")
    second = vdb.begin_attempt("a")
    assert second > first
    vdb.run([[_record("1", "a")]], database_name=older)
    vdb.run([[_record("2", "a")]], database_name=newer)

    assert vdb.publish_pending(newer, "a", 1, second) == 1
    with pytest.raises(RuntimeError, match="superseded"):
        vdb.publish_pending(older, "a", 1, first)

    assert _ids(vdb, {"database_name": "a"}) == ["2"]
    # Its rows are still staged for the caller to discard, not live.
    assert vdb.discard_pending(older) == 1


def test_a_refresh_is_superseded_as_soon_as_a_newer_one_starts(
    vdb: PostgresVDB,
) -> None:
    """Not only once the newer one publishes: it may yet fail, or still be running."""
    pending = new_pending_name("a")
    vdb.run([[_record("1", "a")]])
    vdb.run([[_record("2", "a")]], database_name=pending)
    stale = vdb.begin_attempt("a")
    vdb.begin_attempt("a")

    with pytest.raises(RuntimeError, match="superseded"):
        vdb.publish_pending(pending, "a", 1, stale)

    assert _ids(vdb, {"database_name": "a"}) == ["1"]


def test_attempts_are_numbered_per_database(vdb: PostgresVDB) -> None:
    assert [vdb.begin_attempt("a"), vdb.begin_attempt("a")] == [1, 2]
    assert vdb.begin_attempt("b") == 1
    # Other databases are not superseded by a's refreshes.
    pending = new_pending_name("b")
    vdb.run([[_record("3", "b")]], database_name=pending)
    assert vdb.publish_pending(pending, "b", 1, 1) == 1


def test_a_delete_before_the_first_chunk_still_cancels_the_refresh(
    vdb: PostgresVDB,
) -> None:
    """The refresh has its number but staged nothing, so the delete finds no rows.

    Without superseding its attempt it would stage afterwards and publish, and the
    deleted database would come back.
    """
    vdb.run([[_record("1", "a")]])
    attempt = vdb.begin_attempt("a")

    vdb.delete_by_database("a")

    pending = new_pending_name("a")
    vdb.run([[_record("2", "a")]], database_name=pending)
    with pytest.raises(RuntimeError, match="superseded"):
        vdb.publish_pending(pending, "a", 1, attempt)
    assert _ids(vdb, {"database_name": "a"}) == []


def test_a_full_reset_cancels_refreshes_of_every_database(vdb: PostgresVDB) -> None:
    first = vdb.begin_attempt("a")
    second = vdb.begin_attempt("b")

    vdb.delete_all()

    for database, attempt in (("a", first), ("b", second)):
        pending = new_pending_name(database)
        vdb.run([[_record("1", database)]], database_name=pending)
        with pytest.raises(RuntimeError, match="superseded"):
            vdb.publish_pending(pending, database, 1, attempt)


def _wait_until_blocked_on_advisory_lock(dsn: str, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    with psycopg.connect(dsn, autocommit=True) as watcher:
        while time.monotonic() < deadline:
            blocked = watcher.execute(
                "SELECT count(*) FROM pg_stat_activity"
                " WHERE datname = current_database()"
                "   AND wait_event_type = 'Lock' AND wait_event = 'advisory'"
            ).fetchone()[0]
            if blocked:
                return
            time.sleep(0.05)
    pytest.fail("nothing ever waited on the advisory lock")


def test_numbering_a_refresh_waits_for_a_publish_in_progress(
    vdb: PostgresVDB,
) -> None:
    """A publish holds the per-database lock from its check to its commit.

    If numbering did not take the same lock, a newer attempt could start in
    between and the older publish would still commit as if it were the latest.
    """
    outcome: list[int] = []
    holder = psycopg.connect(vdb.connection_string)
    try:
        holder.execute(
            "SELECT pg_advisory_xact_lock(hashtext(%s))", (vdb._lock_key("a"),)
        )  # what publish_pending holds; released when this transaction ends
        worker = threading.Thread(target=lambda: outcome.append(vdb.begin_attempt("a")))
        worker.start()
        _wait_until_blocked_on_advisory_lock(vdb.connection_string)
        assert outcome == []  # still waiting, not numbered past the publish
        holder.commit()
        worker.join(timeout=20)
    finally:
        holder.close()

    assert not worker.is_alive()
    assert outcome == [1]
