# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``PostgresVDB.publish_from`` against a real pair of collections.

The publish is the swap the catalog refresh stands on: one transaction
deletes the database's live rows, copies the staged rows in, and clears
them from staging. The SQL is the whole mechanism -- transaction scoping,
other databases' rows surviving, staging cleared -- so it is tested
against a real Postgres, skipping when none is reachable.

The staged-count check is the concurrency guard: staging is shared by
every run on a database, so a copy that moves more or fewer rows than the
caller wrote must roll the whole swap back, live rows and staged rows
alike, rather than install a set that is not the caller's complete index.

The attempt check is the ownership guard the count cannot be: two runs
that stage the same number of rows are indistinguishable to a count, so
each run's rows carry its attempt id and a publish moves exactly the
rows carrying the caller's id -- asserted here by the identity of the
published rows, not their number -- leaving the other run's rows staged.

Publishes for one database are serialized: two swaps overlapping used
to be able to commit on top of each other and leave both runs' rows
live, so the concurrent case is pinned here too.
"""

from __future__ import annotations

import threading
import uuid
from typing import Iterator

import psycopg
import pytest

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.utils.embedding_rows import build_embed_row
from auto_ontology.vdb.postgres import PostgresVDB
from auto_ontology.vdb.records import write_embedded_rows

_DIMENSIONS = 2048
_DATABASE = "pagila"
_OTHER_DATABASE = "otherdb"


def _unit(axis: int) -> list[float]:
    vector = [0.0] * _DIMENSIONS
    vector[axis] = 1.0
    return vector


def _row(node_id: str, database_name: str, axis: int) -> dict:
    row = build_embed_row(
        text=node_id,
        node_id=node_id,
        label="Table",
        name=node_id,
        schema_name="public",
        database_name=database_name,
    )
    row["metadata"]["embedding"] = _unit(axis)
    return row


@pytest.fixture
def stores() -> Iterator[tuple[PostgresVDB, PostgresVDB]]:
    """A live store and a staging store, both bound to ``_DATABASE``."""
    try:
        connection_string = get_postgres_connection_string()
        psycopg.connect(connection_string, connect_timeout=3).close()
    except Exception as exc:  # noqa: BLE001 -- no database, nothing to assert
        pytest.skip(f"postgres not reachable: {exc}")

    suffix = uuid.uuid4().hex[:8]
    names = (f"publish_live_{suffix}", f"publish_staging_{suffix}")
    live, staging = (
        PostgresVDB(
            connection_string=connection_string,
            collection_name=name,
            schema_name="vdb",
            database_name=_DATABASE,
        )
        for name in names
    )
    try:
        yield live, staging
    finally:
        live.close()
        staging.close()
        with psycopg.connect(connection_string) as conn:
            for name in names:
                conn.execute(f"DROP TABLE IF EXISTS vdb.{name}")


def _contents(collection_name: str, database_name: str) -> set[str]:
    """The ``content`` values a collection holds for one database."""
    with psycopg.connect(get_postgres_connection_string()) as conn:
        rows = conn.execute(
            f"SELECT content FROM vdb.{collection_name} WHERE database_name = %s",
            (database_name,),
        ).fetchall()
    return {row[0] for row in rows}


def test_publish_swaps_staging_into_live_for_the_target_database_only(
    stores: tuple[PostgresVDB, PostgresVDB],
) -> None:
    live, staging = stores

    write_embedded_rows(
        live,
        [
            _row("old-a", _DATABASE, 0),
            _row("old-b", _DATABASE, 1),
            _row("other-1", _OTHER_DATABASE, 2),
        ],
    )
    write_embedded_rows(
        staging,
        [
            _row("new-a", _DATABASE, 3),
            _row("new-b", _DATABASE, 4),
            _row("new-c", _DATABASE, 5),
            _row("other-staged", _OTHER_DATABASE, 6),
        ],
    )

    published = live.publish_from(staging, expected=3)

    assert published == 3
    # The target database's live rows are the staged set, nothing else.
    assert _contents(live.collection_name, _DATABASE) == {"new-a", "new-b", "new-c"}
    # Another database's live rows are not the publish's business.
    assert _contents(live.collection_name, _OTHER_DATABASE) == {"other-1"}
    # Staging is cleared for the published database only.
    assert _contents(staging.collection_name, _DATABASE) == set()
    assert _contents(staging.collection_name, _OTHER_DATABASE) == {"other-staged"}


def test_a_staged_count_mismatch_rolls_the_publish_back(
    stores: tuple[PostgresVDB, PostgresVDB],
) -> None:
    """Staging holds two rows but the caller wrote three -- a concurrent
    run cleared one, or the caller's count is simply not what is staged.
    The swap must roll back whole: the live rows stay and the staged rows
    stay staged."""
    live, staging = stores

    write_embedded_rows(live, [_row("old-a", _DATABASE, 0)])
    write_embedded_rows(
        staging,
        [_row("new-a", _DATABASE, 1), _row("new-b", _DATABASE, 2)],
    )

    with pytest.raises(RuntimeError, match="expected 3"):
        live.publish_from(staging, expected=3)

    assert _contents(live.collection_name, _DATABASE) == {"old-a"}
    assert _contents(staging.collection_name, _DATABASE) == {"new-a", "new-b"}


def _attempt_row(node_id: str, database_name: str, axis: int, attempt: str) -> dict:
    row = _row(node_id, database_name, axis)
    row["metadata"]["ingest_attempt"] = attempt
    return row


def test_a_publish_installs_only_the_publishing_attempts_rows(
    stores: tuple[PostgresVDB, PostgresVDB],
) -> None:
    """Two runs stage the same number of rows for one database. A count
    cannot tell their sets apart -- the first run to publish used to
    install whichever set staging held and report success. The publish
    must install the publishing attempt's rows, identified by their
    contents, and leave the other attempt's rows staged."""
    live, staging = stores

    write_embedded_rows(live, [_row("old-a", _DATABASE, 0)])
    write_embedded_rows(
        staging,
        [
            _attempt_row("a-1", _DATABASE, 1, "attempt-a"),
            _attempt_row("a-2", _DATABASE, 2, "attempt-a"),
            _attempt_row("a-3", _DATABASE, 3, "attempt-a"),
        ],
    )
    write_embedded_rows(
        staging,
        [
            _attempt_row("b-1", _DATABASE, 4, "attempt-b"),
            _attempt_row("b-2", _DATABASE, 5, "attempt-b"),
            _attempt_row("b-3", _DATABASE, 6, "attempt-b"),
        ],
    )

    # The attempt tag the publish filters on actually lands in the
    # staged rows' metadata -- if a future change dropped unknown
    # metadata keys on write, every publish would copy zero rows and
    # only the count check would say so.
    with psycopg.connect(get_postgres_connection_string()) as conn:
        tags = {
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT langchain_metadata ->> 'ingest_attempt' "
                f"FROM vdb.{staging.collection_name} WHERE database_name = %s",
                (_DATABASE,),
            ).fetchall()
        }
    assert tags == {"attempt-a", "attempt-b"}

    published = live.publish_from(staging, expected=3, attempt="attempt-a")

    assert published == 3
    # The live rows are attempt A's own set, by identity -- not the
    # equal-sized set attempt B staged.
    assert _contents(live.collection_name, _DATABASE) == {"a-1", "a-2", "a-3"}
    # Attempt B's rows are still staged, and attempt A's are cleared.
    assert _contents(staging.collection_name, _DATABASE) == {"b-1", "b-2", "b-3"}

    # Attempt B can still publish its own set afterwards.
    published = live.publish_from(staging, expected=3, attempt="attempt-b")

    assert published == 3
    assert _contents(live.collection_name, _DATABASE) == {"b-1", "b-2", "b-3"}
    assert _contents(staging.collection_name, _DATABASE) == set()


def test_an_attempt_publish_with_a_wrong_count_rolls_back(
    stores: tuple[PostgresVDB, PostgresVDB],
) -> None:
    """The attempt's staged rows number fewer than the caller wrote --
    some never landed. The swap rolls back whole, and neither attempt's
    staged rows are cleared by the failed publish."""
    live, staging = stores

    write_embedded_rows(live, [_row("old-a", _DATABASE, 0)])
    write_embedded_rows(
        staging,
        [
            _attempt_row("a-1", _DATABASE, 1, "attempt-a"),
            _attempt_row("a-2", _DATABASE, 2, "attempt-a"),
            _attempt_row("b-1", _DATABASE, 3, "attempt-b"),
        ],
    )

    with pytest.raises(RuntimeError, match="expected 3"):
        live.publish_from(staging, expected=3, attempt="attempt-a")

    assert _contents(live.collection_name, _DATABASE) == {"old-a"}
    assert _contents(staging.collection_name, _DATABASE) == {"a-1", "a-2", "b-1"}


def test_concurrent_publishes_do_not_merge_their_sets(
    stores: tuple[PostgresVDB, PostgresVDB],
) -> None:
    """Two publishes for one database, started together. Without
    serialization, the second publish's delete can miss the rows the
    first is still inserting, so both swaps commit and the live index
    holds both attempts' rows while both runs report success. Serialized,
    the later swap replaces the earlier one wholesale: the live rows are
    exactly one attempt's set.

    The barrier makes overlap likely, not certain -- the deterministic
    proof of the race is replaying the two swaps' statements on separate
    connections with the first held uncommitted. This test pins the
    fixed behavior: with the lock, the outcome below is the only one
    possible."""
    live, staging = stores

    write_embedded_rows(live, [_row("old-a", _DATABASE, 0)])
    write_embedded_rows(
        staging,
        [
            _attempt_row("a-1", _DATABASE, 1, "attempt-a"),
            _attempt_row("a-2", _DATABASE, 2, "attempt-a"),
            _attempt_row("a-3", _DATABASE, 3, "attempt-a"),
            _attempt_row("b-1", _DATABASE, 4, "attempt-b"),
            _attempt_row("b-2", _DATABASE, 5, "attempt-b"),
            _attempt_row("b-3", _DATABASE, 6, "attempt-b"),
        ],
    )

    barrier = threading.Barrier(2)
    published: list[int] = []
    errors: list[BaseException] = []

    def _publish(attempt: str) -> None:
        try:
            barrier.wait(timeout=30)
            published.append(live.publish_from(staging, expected=3, attempt=attempt))
        except BaseException as exc:  # noqa: BLE001 -- asserted below
            errors.append(exc)

    threads = [
        threading.Thread(target=_publish, args=(attempt,))
        for attempt in ("attempt-a", "attempt-b")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
        assert not thread.is_alive()

    assert errors == []
    assert sorted(published) == [3, 3]
    # Exactly one attempt's set is live -- never the union of both.
    assert _contents(live.collection_name, _DATABASE) in (
        {"a-1", "a-2", "a-3"},
        {"b-1", "b-2", "b-3"},
    )
    assert _contents(staging.collection_name, _DATABASE) == set()


def test_delete_by_database_with_an_attempt_takes_only_its_rows(
    stores: tuple[PostgresVDB, PostgresVDB],
) -> None:
    """A failed run discards its staged rows; in the shared collection
    that discard must not take a concurrent run's rows with it."""
    _, staging = stores

    write_embedded_rows(
        staging,
        [
            _attempt_row("a-1", _DATABASE, 1, "attempt-a"),
            _attempt_row("a-2", _DATABASE, 2, "attempt-a"),
            _attempt_row("b-1", _DATABASE, 3, "attempt-b"),
        ],
    )

    deleted = staging.delete_by_database(_DATABASE, attempt="attempt-a")

    assert len(deleted) == 2
    assert _contents(staging.collection_name, _DATABASE) == {"b-1"}
