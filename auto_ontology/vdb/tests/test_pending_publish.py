# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A refresh's rows are invisible until published, then replace the live ones.

Against a real Postgres: the behaviour under test is SQL -- a rename inside one
transaction, and a search filter -- so a fake would prove nothing. Skipped when
no database is reachable, like the other store tests.
"""

from __future__ import annotations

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
    except Exception as exc:  # noqa: BLE001 -- no database, nothing to assert
        pytest.skip(f"postgres not reachable: {exc}")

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

    assert vdb.publish_pending(pending, "a", expected_rows=2) == 2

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
        vdb.publish_pending(pending, "a", expected_rows=2)

    assert _ids(vdb, {"database_name": "a"}) == ["1"]
    assert vdb.discard_pending(pending) == 1


def test_concurrent_refreshes_stay_separate(vdb: PostgresVDB) -> None:
    first, second = new_pending_name("a"), new_pending_name("a")
    vdb.run([[_record("1", "a")]], database_name=first)
    vdb.run([[_record("2", "a"), _record("3", "a")]], database_name=second)

    # Discarding one leaves the other whole, which a count over the database
    # could not tell apart.
    assert vdb.discard_pending(first) == 1
    assert vdb.publish_pending(second, "a", expected_rows=2) == 2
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
        vdb.publish_pending(mine, "a", expected_rows=1)
    # Another database's refresh is untouched.
    assert vdb.publish_pending(other, "b", expected_rows=1) == 1
    assert _ids(vdb, {"database_name": "b"}) == ["3"]


def test_content_lookup_ignores_pending_rows(vdb: PostgresVDB) -> None:
    vdb.run([[_record("1", "a")]])
    vdb.run([[_record("1", "a")]], database_name=new_pending_name("a"))

    assert vdb.ids_with_content_containing(["1"], "text 1") == ["1"]
