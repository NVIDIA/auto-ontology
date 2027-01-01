# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``store_column_sample_values``/``store_column_uniqueness``/``store_column_date_formats``.

All three are thin wrappers over ``_set_column_property``, which had no direct
test coverage of its own — only mocked out in ``auto_ontology/semantic/tests/test_visit_enter.py``,
which checks that profiling *calls* these with the right arguments, never that
the arguments actually land in the database the way each function's docstring
promises (JSON-encoding, bool coercion, skip-if-falsy).
"""

from __future__ import annotations

import json
import os
import uuid

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import select  # noqa: E402

from auto_ontology.dal import datasources as d  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import StoreConn, store, write_transaction  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def require_schema():
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM catalog_column LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


def _add(table, **values) -> str:
    return store().query_write(table.insert().values(**values).returning(table.c.id))[
        0
    ]["id"]


class World:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.db = _add(s.catalog_database, name=prefix)
        self.schema = _add(s.catalog_schema, database_id=self.db, name="public")
        self.tables: dict[str, str] = {}
        self.columns: dict[str, str] = {}

    def table(self, name: str) -> str:
        tid = _add(s.catalog_table, schema_id=self.schema, name=name)
        self.tables[name] = tid
        return tid

    def column(
        self,
        table: str,
        name: str,
        position: int = 1,
        is_nullable: bool | None = None,
    ) -> str:
        cid = _add(
            s.catalog_column,
            table_id=self.tables[table],
            name=name,
            ordinal_position=position,
            is_nullable=is_nullable,
        )
        self.columns[f"{table}.{name}"] = cid
        return cid


@pytest.fixture
def world():
    w = World(f"cp-{uuid.uuid4().hex[:8]}")
    yield w
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.id == w.db)
    )


def _row(column_id: str) -> dict:
    return store().query_read(
        select(
            s.catalog_column.c.sample_values,
            s.catalog_column.c.is_unique,
            s.catalog_column.c.distinct_ratio,
            s.catalog_column.c.format,
        ).where(s.catalog_column.c.id == column_id)
    )[0]


# --------------------------------------------------------------------------
# store_column_sample_values
# --------------------------------------------------------------------------


def test_store_column_sample_values_writes_json_encoded_lists(world) -> None:
    world.table("orders")
    world.column("orders", "status")

    d.store_column_sample_values(world.tables["orders"], {"status": ["open", "closed"]})

    row = _row(world.columns["orders.status"])
    assert json.loads(row["sample_values"]) == ["open", "closed"]


def test_store_column_sample_values_is_a_noop_for_empty_input(world) -> None:
    world.table("orders")
    world.column("orders", "status")

    d.store_column_sample_values(world.tables["orders"], {})

    assert _row(world.columns["orders.status"])["sample_values"] is None


# --------------------------------------------------------------------------
# store_empty_column_marks
# --------------------------------------------------------------------------


def test_store_empty_column_marks_writes_the_empty_list(world) -> None:
    """What ``store_column_sample_values`` refuses to write: an empty list."""
    world.table("orders")
    world.column("orders", "spare")
    world.column("orders", "status", position=2)
    orders = world.tables["orders"]
    d.store_column_sample_values(orders, {"spare": [], "status": ["open"]})
    assert _row(world.columns["orders.spare"])["sample_values"] is None

    d.store_empty_column_marks(orders, ["spare"], ["status"])

    assert _row(world.columns["orders.spare"])["sample_values"] == "[]"
    assert json.loads(_row(world.columns["orders.status"])["sample_values"]) == ["open"]


def test_store_empty_column_marks_clears_only_the_mark_of_unproven_columns(
    world,
) -> None:
    world.table("orders")
    for position, name in enumerate(("was_empty", "has_samples", "still_empty"), 1):
        world.column("orders", name, position=position)
    orders = world.tables["orders"]
    d.store_empty_column_marks(orders, ["was_empty", "still_empty"], [])
    d.store_column_sample_values(orders, {"has_samples": ["open"]})

    d.store_empty_column_marks(orders, [], ["was_empty", "has_samples"])

    assert _row(world.columns["orders.was_empty"])["sample_values"] is None
    assert json.loads(_row(world.columns["orders.has_samples"])["sample_values"]) == [
        "open"
    ]
    # Named in neither list, so its mark stays.
    assert _row(world.columns["orders.still_empty"])["sample_values"] == "[]"


def test_store_empty_column_marks_clears_a_list_of_json_nulls(world) -> None:
    """Older versions could store ``[null]``, which reads back as no value."""
    world.table("orders")
    world.column("orders", "legacy")
    store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.id == world.columns["orders.legacy"])
        .values(sample_values="[null]")
    )

    d.store_empty_column_marks(world.tables["orders"], [], ["legacy"])

    assert _row(world.columns["orders.legacy"])["sample_values"] is None


def test_store_empty_column_marks_writes_nothing_when_the_clearing_fails(
    world, monkeypatch
) -> None:
    """The new marks and the clearing of old ones commit together or not at all."""
    world.table("orders")
    world.column("orders", "was_empty")
    world.column("orders", "now_empty", position=2)
    orders = world.tables["orders"]
    d.store_empty_column_marks(orders, ["was_empty"], [])
    writes = []
    query_write = StoreConn.query_write

    def fail_the_second_write(self, statement, parameters=None):
        writes.append(statement)
        if len(writes) == 2:
            raise RuntimeError("catalog write failed")
        return query_write(self, statement, parameters)

    monkeypatch.setattr(StoreConn, "query_write", fail_the_second_write)

    with pytest.raises(RuntimeError, match="catalog write failed"):
        d.store_empty_column_marks(orders, ["now_empty"], ["was_empty"])

    monkeypatch.undo()
    assert len(writes) == 2
    assert _row(world.columns["orders.now_empty"])["sample_values"] is None
    assert _row(world.columns["orders.was_empty"])["sample_values"] == "[]"


def test_samples_roll_back_with_a_failed_marks_write_in_one_transaction(
    world, monkeypatch
) -> None:
    """The caller's transaction takes in the marks write, nested or not.

    Profiling stores a table's samples and then its marks inside one
    ``write_transaction``. A failing marks write must leave the samples, and
    the mark an earlier compilation left, as they were.
    """
    world.table("orders")
    world.column("orders", "was_empty")
    world.column("orders", "status", position=2)
    orders = world.tables["orders"]
    d.store_empty_column_marks(orders, ["was_empty"], [])
    d.store_column_sample_values(orders, {"status": ["open"]})
    query_write = StoreConn.query_write
    writes = []

    def fail_the_clearing(self, statement, parameters=None):
        writes.append(statement)
        if len(writes) == 3:
            raise RuntimeError("catalog write failed")
        return query_write(self, statement, parameters)

    monkeypatch.setattr(StoreConn, "query_write", fail_the_clearing)

    with pytest.raises(RuntimeError, match="catalog write failed"):
        with write_transaction():
            d.store_column_sample_values(orders, {"status": ["closed"]})
            d.store_empty_column_marks(orders, ["status"], ["was_empty"])

    monkeypatch.undo()
    assert len(writes) == 3
    assert json.loads(_row(world.columns["orders.status"])["sample_values"]) == ["open"]
    assert _row(world.columns["orders.was_empty"])["sample_values"] == "[]"


def test_store_empty_column_marks_scopes_to_the_given_table(world) -> None:
    world.table("orders")
    world.column("orders", "note")
    world.table("line_items")
    world.column("line_items", "note")
    d.store_empty_column_marks(world.tables["orders"], ["note"], [])
    d.store_empty_column_marks(world.tables["line_items"], ["note"], [])

    d.store_empty_column_marks(world.tables["orders"], [], ["note"])

    assert _row(world.columns["orders.note"])["sample_values"] is None
    assert _row(world.columns["line_items.note"])["sample_values"] == "[]"


# --------------------------------------------------------------------------
# store_column_uniqueness
# --------------------------------------------------------------------------


def test_store_column_uniqueness_writes_bool_flags(world) -> None:
    world.table("orders")
    world.column("orders", "id")
    world.column("orders", "status", position=2)

    d.store_column_uniqueness(world.tables["orders"], {"id": True, "status": False})

    assert _row(world.columns["orders.id"])["is_unique"] is True
    assert _row(world.columns["orders.status"])["is_unique"] is False


def test_store_column_uniqueness_coerces_truthy_values(world) -> None:
    """The docstring promises ``bool(flag)``, not "whatever truthy value was passed"."""
    world.table("orders")
    world.column("orders", "id")

    d.store_column_uniqueness(world.tables["orders"], {"id": 1})

    assert _row(world.columns["orders.id"])["is_unique"] is True


def test_store_column_distinct_ratios_writes_the_measured_share(world) -> None:
    world.table("orders")
    world.column("orders", "id")
    world.column("orders", "email", position=2)

    d.store_column_distinct_ratios(world.tables["orders"], {"id": 1, "email": 0.97})

    assert _row(world.columns["orders.id"])["distinct_ratio"] == 1.0
    assert _row(world.columns["orders.email"])["distinct_ratio"] == 0.97


def test_store_column_distinct_values_keeps_them_apart_from_samples(world) -> None:
    world.table("orders")
    world.column("orders", "id")
    orders = world.tables["orders"]
    d.store_column_sample_values(orders, {"id": [7, 3]})

    d.store_column_distinct_values(orders, {"id": [1, 2, 3]})

    row = store().query_read(
        select(
            s.catalog_column.c.sample_values, s.catalog_column.c.distinct_values
        ).where(s.catalog_column.c.id == world.columns["orders.id"])
    )[0]
    assert json.loads(row["distinct_values"]) == [1, 2, 3]
    assert json.loads(row["sample_values"]) == [7, 3]


def test_clear_column_values_nulls_only_the_named_columns(world) -> None:
    world.table("users")
    world.column("users", "email")
    world.column("users", "status", position=2)
    users = world.tables["users"]
    d.store_column_sample_values(users, {"email": ["a@b.c"], "status": ["open"]})
    d.store_column_distinct_values(users, {"email": ["a@b.c"], "status": ["open"]})
    d.store_column_uniqueness(users, {"email": True, "status": True})
    d.store_column_distinct_ratios(users, {"email": 1.0, "status": 1.0})
    d.store_column_date_formats(users, {"email": "YYYY-MM-DD", "status": "YYYY"})

    d.clear_column_values(users, ["email"])

    rows = {
        row["name"]: row
        for row in store().query_read(
            select(
                s.catalog_column.c.name,
                s.catalog_column.c.sample_values,
                s.catalog_column.c.distinct_values,
                s.catalog_column.c.is_unique,
                s.catalog_column.c.distinct_ratio,
                s.catalog_column.c.format,
            ).where(s.catalog_column.c.table_id == users)
        )
    }
    assert rows["email"]["sample_values"] is None
    assert rows["email"]["distinct_values"] is None
    assert rows["email"]["is_unique"] is None
    assert rows["email"]["distinct_ratio"] is None
    assert rows["email"]["format"] is None
    assert json.loads(rows["status"]["sample_values"]) == ["open"]
    assert json.loads(rows["status"]["distinct_values"]) == ["open"]
    assert rows["status"]["is_unique"] is True
    assert rows["status"]["distinct_ratio"] == 1.0
    assert rows["status"]["format"] == "YYYY"


def test_key_columns_count_only_fully_distinct_unique_columns(world) -> None:
    """A mostly-distinct column is unique for the semantic layer, but cannot
    prove a GROUP BY vacuous or a join 1:1 for the text-to-SQL validators."""
    world.table("orders")
    for position, name in enumerate(("id", "email", "legacy_code", "status"), 1):
        world.column("orders", name, position=position)
    orders = world.tables["orders"]
    d.store_column_uniqueness(
        orders, {"id": True, "email": True, "legacy_code": True, "status": False}
    )
    d.store_column_distinct_ratios(orders, {"id": 1.0, "email": 0.97, "status": 0.2})

    keys = d.find_table_key_columns("orders", world.prefix)

    assert sorted(keys["unique"]) == ["id", "legacy_code"]


def test_table_key_profile_keeps_the_columns_that_repeat(world: World) -> None:
    """The fanout check needs the measured repeats, not only the unique columns."""
    world.table("asn")
    for position, name in enumerate(("ID", "supplier_id", "note"), 1):
        world.column("asn", name, position=position)
    asn = world.tables["asn"]
    store().query_write(
        s.catalog_table.update().where(s.catalog_table.c.id == asn).values(pk=["ID"])
    )
    d.store_column_uniqueness(asn, {"ID": True, "supplier_id": False})
    d.store_column_distinct_ratios(asn, {"ID": 1.0, "supplier_id": 0.25})

    profile = d.fetch_table_key_profile(asn)

    assert profile == {
        "pk": ["id"],
        "columns": {
            "id": (True, 1.0),
            "supplier_id": (False, 0.25),
            "note": (None, None),
        },
    }
    assert d.fetch_table_key_profile(str(uuid.uuid4())) is None


def test_table_ranking_profile_includes_nullability(world: World) -> None:
    """The ranked-evidence check needs nullability alongside key and repeat stats."""
    world.table("observations")
    world.column("observations", "OBS_ID", position=1, is_nullable=False)
    world.column("observations", "measured_delta", position=2, is_nullable=True)
    world.column("observations", "note", position=3, is_nullable=None)
    obs = world.tables["observations"]
    store().query_write(
        s.catalog_table.update()
        .where(s.catalog_table.c.id == obs)
        .values(pk=["OBS_ID"])
    )
    d.store_column_uniqueness(obs, {"OBS_ID": True, "measured_delta": False})
    d.store_column_distinct_ratios(obs, {"OBS_ID": 1.0, "measured_delta": 0.5})

    profile = d.fetch_table_ranking_profile(obs)

    assert profile == {
        "pk": ["obs_id"],
        "columns": {
            "obs_id": (True, 1.0, False),
            "measured_delta": (False, 0.5, True),
            "note": (None, None, None),
        },
    }
    assert d.fetch_table_ranking_profile(str(uuid.uuid4())) is None


# --------------------------------------------------------------------------
# store_column_date_formats
# --------------------------------------------------------------------------


def test_store_column_date_formats_writes_the_inferred_notation(world) -> None:
    world.table("events")
    world.column("events", "occurred_on")

    d.store_column_date_formats(world.tables["events"], {"occurred_on": "YYYY-MM-DD"})

    assert _row(world.columns["events.occurred_on"])["format"] == "YYYY-MM-DD"


def test_store_column_date_formats_skips_falsy_formats(world) -> None:
    """A column the inference declined to guess on (falsy format) is left alone.

    Not written as NULL -- that would discard a notation a previous run
    established, per the function's own docstring.
    """
    world.table("events")
    world.column("events", "occurred_on")
    d.store_column_date_formats(world.tables["events"], {"occurred_on": "YYYY-MM-DD"})

    d.store_column_date_formats(world.tables["events"], {"occurred_on": ""})

    assert _row(world.columns["events.occurred_on"])["format"] == "YYYY-MM-DD"


def test_store_column_date_formats_is_a_noop_for_empty_input(world) -> None:
    world.table("events")
    world.column("events", "occurred_on")

    d.store_column_date_formats(world.tables["events"], {})

    assert _row(world.columns["events.occurred_on"])["format"] is None


# --------------------------------------------------------------------------
# _set_column_property -- shared scoping behavior
# --------------------------------------------------------------------------


def test_set_column_property_only_touches_named_columns(world) -> None:
    """A column not named in *values* keeps whatever it already had."""
    world.table("orders")
    world.column("orders", "id")
    world.column("orders", "status", position=2)
    d.store_column_uniqueness(world.tables["orders"], {"id": True, "status": True})

    d.store_column_uniqueness(world.tables["orders"], {"id": False})

    assert _row(world.columns["orders.id"])["is_unique"] is False
    assert _row(world.columns["orders.status"])["is_unique"] is True


def test_set_column_property_scopes_to_the_given_table(world) -> None:
    """Same column name in a different table must not be touched."""
    world.table("orders")
    world.column("orders", "id")
    world.table("line_items")
    world.column("line_items", "id")

    d.store_column_uniqueness(world.tables["orders"], {"id": True})

    assert _row(world.columns["orders.id"])["is_unique"] is True
    assert _row(world.columns["line_items.id"])["is_unique"] is None
