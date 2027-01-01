# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import delete

from auto_ontology.dal import schema as s
from auto_ontology.dal.join_roles import parallel_references
from auto_ontology.dal.session import store


@pytest.fixture
def databases() -> Iterator[tuple[str, str]]:
    if not os.getenv("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not configured")
    prefix = "role-" + uuid.uuid4().hex
    dbs = (prefix + "a", prefix + "b")
    db = store()
    try:
        for name in dbs:
            db.query_write(s.catalog_database.insert().values(id=name, name=name))
            db.query_write(
                s.catalog_schema.insert().values(
                    id=name + "s", database_id=name, name="main"
                )
            )
            for t, cols in [
                ("flight", ["id", "takeoff", "landing"]),
                ("airport", ["id", "region"]),
            ]:
                table = name + t
                db.query_write(
                    s.catalog_table.insert().values(
                        id=table, name=t, schema_id=name + "s", pk=["id"]
                    )
                )
                for i, n in enumerate(cols):
                    db.query_write(
                        s.catalog_column.insert().values(
                            id=table + n,
                            table_id=table,
                            name=n,
                            data_type="INTEGER",
                            ordinal_position=i,
                        )
                    )
            for k in ["takeoff", "landing"]:
                db.query_write(
                    s.column__foreign_key.insert().values(
                        source_column_id=name + "flight" + k,
                        target_column_id=name + "airportid",
                    )
                )
        yield dbs
    finally:
        db.query_write(
            delete(s.catalog_database).where(s.catalog_database.c.id.in_(dbs))
        )


def test_discovery_from_either_end_and_database_boundary(
    databases: tuple[str, str],
) -> None:
    a, b = databases
    for side in ("airport", "flight"):
        assert parallel_references(a, [a + side, b + side]) == [
            {
                "source": a + "flight",
                "target": a + "airport",
                "target_key": "id",
                "columns": ["takeoff", "landing"],
            }
        ]
    assert parallel_references(a, [b + "flight"]) == []
    assert parallel_references("", [a + "airport"]) == []
    assert parallel_references(
        a, [], named_tables={"airport", "flight"}
    ) == parallel_references(a, [a + "flight"])
    assert not parallel_references(a, [], named_tables={"airport"})


def test_alternative_keys_must_not_be_inferred_from_partial_group(
    databases: tuple[str, str],
) -> None:
    a, _ = databases
    db = store()
    db.query_write(
        s.column__foreign_key.insert().values(
            source_column_id=a + "flightid", target_column_id=a + "airportregion"
        )
    )
    assert not parallel_references(a, [a + "flight"])


def test_hidden_key_cannot_be_counted_as_an_alternative(
    databases: tuple[str, str],
) -> None:
    a, _ = databases
    db = store()
    db.query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.id == a + "flightlanding")
        .values(is_not_useful=True)
    )
    assert not parallel_references(a, [a + "airport"])
