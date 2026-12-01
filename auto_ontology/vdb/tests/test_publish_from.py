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
"""

from __future__ import annotations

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
