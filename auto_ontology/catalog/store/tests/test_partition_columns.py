# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An ingest stores the partition columns of the tables it settled; views stay unset."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator

import pandas as pd
import pytest

pytest.importorskip("psycopg")

from sqlalchemy import select, text, update  # noqa: E402
from sqlalchemy.exc import OperationalError  # noqa: E402

from auto_ontology.catalog.constants import TableTypes  # noqa: E402
from auto_ontology.catalog.store import schemas  # noqa: E402
from auto_ontology.catalog.store.rows import upsert_row  # noqa: E402
from auto_ontology.catalog.write import populate_partition_columns  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store, write_transaction  # noqa: E402

_FIELDS = ["table_schema", "table_name", "partition_columns"]


@pytest.fixture(scope="module", autouse=True)
def require_schema() -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM catalog_database LIMIT 1")
    except OperationalError as exc:
        pytest.skip(f"catalog database not reachable: {exc}")


def _database() -> str:
    return f"part-{uuid.uuid4().hex[:8]}"


@pytest.fixture
def db_names() -> Iterator[list[str]]:
    names: list[str] = []
    yield names
    for name in names:
        store().query_write(
            s.catalog_database.delete().where(s.catalog_database.c.name == name)
        )


def _tables(db_name: str, schema: str, **types: str) -> dict[str, str]:
    db = upsert_row("Database", {"name": db_name}, {"name": db_name})
    schema_id = upsert_row("Schema", {"name": schema}, {"name": schema}, parent_id=db)
    return {
        name: upsert_row(
            "Table",
            {"name": name},
            {"name": name, "table_type": kind},
            parent_id=schema_id,
        )
        for name, kind in types.items()
    }


def _set(table_id: str, columns: list[str] | None) -> None:
    store().query_write(
        update(s.catalog_table)
        .where(s.catalog_table.c.id == table_id)
        .values(partition_columns=columns)
    )


def _stored(table_id: str) -> list[str] | None:
    rows = store().query_read(
        select(s.catalog_table.c.partition_columns).where(
            s.catalog_table.c.id == table_id
        )
    )
    return rows[0]["partition_columns"]


def test_an_ingest_writes_the_list_or_the_empty_list_and_keeps_the_rest(
    db_names: list[str],
) -> None:
    name = _database()
    db_names.append(name)
    ids = _tables(
        name,
        "shop",
        orders=TableTypes.BASE_TABLE,
        customers=TableTypes.BASE_TABLE,
        events=TableTypes.BASE_TABLE,
    )
    # An answer from an earlier ingest for a table this one read but left
    # unsettled (another format, or a DESCRIBE that was refused).
    _set(ids["events"], ["event_day"])

    populate_partition_columns(
        pd.DataFrame(
            [
                ("shop", "orders", ["order_day", "region"]),
                ("shop", "customers", []),
            ],
            columns=_FIELDS,
        ),
        name,
    )

    assert _stored(ids["orders"]) == ["order_day", "region"]
    assert _stored(ids["customers"]) == []
    assert _stored(ids["events"]) == ["event_day"]


def test_a_settled_read_replaces_a_stored_list_however_it_changed(
    db_names: list[str],
) -> None:
    """A table read again and settled gets the new list, not the stored one.

    A table no longer partitioned gets ``[]``, and a column that left the
    partitioning leaves the list, so neither is rendered as a partition column.
    """
    name = _database()
    db_names.append(name)
    ids = _tables(
        name,
        "shop",
        orders=TableTypes.BASE_TABLE,
        events=TableTypes.BASE_TABLE,
        visits=TableTypes.BASE_TABLE,
    )
    _set(ids["orders"], ["order_day"])
    _set(ids["events"], ["event_day", "region"])
    _set(ids["visits"], ["visit_day"])

    populate_partition_columns(
        pd.DataFrame(
            [
                ("shop", "orders", []),
                ("shop", "events", ["event_day"]),
                ("shop", "visits", ["visit_month"]),
            ],
            columns=_FIELDS,
        ),
        name,
    )

    assert _stored(ids["orders"]) == []
    assert _stored(ids["events"]) == ["event_day"]
    assert _stored(ids["visits"]) == ["visit_month"]


def test_an_ingest_of_one_schema_keeps_the_lists_of_the_others(
    db_names: list[str],
) -> None:
    """A scoped ingest reports only its schemas; the others keep their hints."""
    name = _database()
    db_names.append(name)
    read = _tables(name, "shop", orders=TableTypes.BASE_TABLE)
    skipped = _tables(
        name, "sales", invoices=TableTypes.BASE_TABLE, refunds=TableTypes.BASE_TABLE
    )
    _set(skipped["invoices"], ["invoice_day"])
    _set(skipped["refunds"], [])

    populate_partition_columns(
        pd.DataFrame([("shop", "orders", ["order_day"])], columns=_FIELDS), name
    )

    assert _stored(read["orders"]) == ["order_day"]
    assert _stored(skipped["invoices"]) == ["invoice_day"]
    assert _stored(skipped["refunds"]) == []


def test_views_are_reset_and_never_settled(db_names: list[str]) -> None:
    """Ingestion does not settle a view, whatever the connector reports for it.

    A view's earlier list is cleared, reported or not: it may be the answer
    for a table that has since been re-created as a view under the same name.
    """
    name = _database()
    db_names.append(name)
    ids = _tables(
        name,
        "shop",
        orders_view=TableTypes.VIEW,
        daily=TableTypes.MATERIALIZED_VIEW,
    )
    elsewhere = _tables(name, "sales", invoices_view=TableTypes.VIEW)
    _set(ids["orders_view"], ["order_day"])
    _set(ids["daily"], [])
    _set(elsewhere["invoices_view"], ["invoice_day"])

    populate_partition_columns(
        pd.DataFrame(
            [("shop", "orders_view", []), ("shop", "daily", ["day"])],
            columns=_FIELDS,
        ),
        name,
    )

    assert _stored(ids["orders_view"]) is None
    assert _stored(ids["daily"]) is None
    assert _stored(elsewhere["invoices_view"]) is None


def test_a_read_that_settles_no_table_still_resets_the_views(
    db_names: list[str],
) -> None:
    """A table re-created as a view loses its list even when no table settles.

    The tables keep their lists: a frame with no rows settles none of them.
    """
    name = _database()
    db_names.append(name)
    ids = _tables(name, "shop", orders=TableTypes.VIEW, customers=TableTypes.BASE_TABLE)
    _set(ids["orders"], ["order_day"])
    _set(ids["customers"], ["signup_day"])

    populate_partition_columns(pd.DataFrame(columns=_FIELDS), name)

    assert _stored(ids["orders"]) is None
    assert _stored(ids["customers"]) == ["signup_day"]


def test_an_ingest_leaves_other_databases_alone(db_names: list[str]) -> None:
    ingested, other = _database(), _database()
    db_names.extend([ingested, other])
    _tables(ingested, "shop", orders=TableTypes.BASE_TABLE)
    others = _tables(other, "shop", orders=TableTypes.BASE_TABLE)
    _set(others["orders"], ["order_day"])

    populate_partition_columns(
        pd.DataFrame([("shop", "orders", [])], columns=_FIELDS), ingested
    )

    assert _stored(others["orders"]) == ["order_day"]


@pytest.mark.parametrize(
    "partitions", [None, pd.DataFrame(columns=_FIELDS)], ids=["none", "no rows"]
)
def test_a_read_that_settles_no_table_keeps_what_is_stored(
    db_names: list[str], partitions: pd.DataFrame | None
) -> None:
    """Such as a Databricks schema where every DESCRIBE failed or was refused."""
    name = _database()
    db_names.append(name)
    ids = _tables(
        name, "shop", orders=TableTypes.BASE_TABLE, customers=TableTypes.BASE_TABLE
    )
    _set(ids["orders"], ["order_day"])
    _set(ids["customers"], [])

    populate_partition_columns(partitions, name)

    assert _stored(ids["orders"]) == ["order_day"]
    assert _stored(ids["customers"]) == []


def test_many_tables_are_written_in_several_statements(
    db_names: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """PostgreSQL binds at most 65,535 parameters in one statement."""
    monkeypatch.setattr(schemas, "_PARTITION_ROWS_PER_STATEMENT", 2)
    name = _database()
    db_names.append(name)
    ids = _tables(name, "shop", **{f"t{n}": TableTypes.BASE_TABLE for n in range(5)})

    populate_partition_columns(
        pd.DataFrame(
            [("shop", f"t{n}", [f"day{n}"]) for n in range(5)], columns=_FIELDS
        ),
        name,
    )

    assert [_stored(ids[f"t{n}"]) for n in range(5)] == [[f"day{n}"] for n in range(5)]


_real_store = schemas.store


class _FailingWrite:
    """Passes writes to the real store until the *failing*-th, which raises."""

    def __init__(self, failing: int) -> None:
        self.failing = failing
        self.writes = 0

    def __getattr__(self, attribute: str) -> object:
        return getattr(_real_store(), attribute)

    def query_write(self, statement: object, *args: object) -> object:
        self.writes += 1
        if self.writes == self.failing:
            raise RuntimeError("connection lost")
        return _real_store().query_write(statement, *args)


def _two_batches(db_names: list[str], monkeypatch: pytest.MonkeyPatch) -> dict:
    """Two tables with stored lists, written one per statement."""
    monkeypatch.setattr(schemas, "_PARTITION_ROWS_PER_STATEMENT", 1)
    name = _database()
    db_names.append(name)
    ids = _tables(
        name, "shop", orders=TableTypes.BASE_TABLE, customers=TableTypes.BASE_TABLE
    )
    _set(ids["orders"], ["order_day"])
    _set(ids["customers"], ["signup_day"])
    return {"name": name, **ids}


_NEW_LISTS = pd.DataFrame(
    [("shop", "orders", ["region"]), ("shop", "customers", [])], columns=_FIELDS
)


def test_a_failed_write_keeps_what_is_stored_and_does_not_stop_the_ingest(
    db_names: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ids = _two_batches(db_names, monkeypatch)
    # The view reset and the first batch go through, the second batch does not.
    failing = _FailingWrite(failing=3)
    monkeypatch.setattr(schemas, "store", lambda: failing)

    populate_partition_columns(_NEW_LISTS, ids["name"])

    # Rolled back as one unit: the first batch did not stick either.
    assert _stored(ids["orders"]) == ["order_day"]
    assert _stored(ids["customers"]) == ["signup_day"]
    assert any("Partition columns not stored" in r.getMessage() for r in caplog.records)


def test_the_store_function_alone_is_one_unit(
    db_names: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Called outside any transaction, it opens its own instead of autocommitting."""
    ids = _two_batches(db_names, monkeypatch)
    failing = _FailingWrite(failing=3)
    monkeypatch.setattr(schemas, "store", lambda: failing)

    with pytest.raises(RuntimeError, match="connection lost"):
        schemas.replace_partition_columns(_NEW_LISTS, ids["name"])

    assert _stored(ids["orders"]) == ["order_day"]
    assert _stored(ids["customers"]) == ["signup_day"]


def test_a_failed_write_inside_an_outer_transaction_leaves_it_usable(
    db_names: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hint is written under a savepoint when a transaction is already open.

    A statement Postgres rejects aborts the transaction it runs in; without the
    savepoint every later statement of the outer transaction would fail too.
    """
    name = _database()
    db_names.append(name)
    ids = _tables(
        name, "shop", orders=TableTypes.BASE_TABLE, customers=TableTypes.BASE_TABLE
    )
    _set(ids["orders"], ["order_day"])
    real = schemas.store

    class _RejectedSecondWrite:
        """The view reset goes through; Postgres rejects the write of the lists."""

        def __init__(self) -> None:
            self.writes = 0

        def __getattr__(self, attribute: str) -> object:
            return getattr(real(), attribute)

        def query_write(self, statement: object, *args: object) -> object:
            self.writes += 1
            if self.writes == 2:
                statement = text("SELECT 1 / 0")
            return real().query_write(statement, *args)

    rejected = _RejectedSecondWrite()
    with write_transaction():
        monkeypatch.setattr(schemas, "store", lambda: rejected)
        populate_partition_columns(
            pd.DataFrame([("shop", "orders", ["region"])], columns=_FIELDS), name
        )
        monkeypatch.setattr(schemas, "store", real)
        # The outer transaction goes on and commits.
        _set(ids["customers"], [])

    assert _stored(ids["orders"]) == ["order_day"]
    assert _stored(ids["customers"]) == []
