# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A certified ColumnAttribute against refreshes of the column it describes."""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from auto_ontology.catalog import ingest, ingest_catalog
from auto_ontology.catalog.tests import catalog_inspector as catalog
from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.dal import column_attribute_reviews, reset
from auto_ontology.dal import schema as s
from auto_ontology.dal.attributes import merge_column_attribute
from auto_ontology.dal.catalog_refreshes import key_checkpoint, list_refreshes
from auto_ontology.dal.column_attribute_reviews import (
    effective_certified,
    mark_column_reviews_of_attributes,
    mark_incompatible_column_reviews,
    review_status,
    with_review,
)
from auto_ontology.dal.datasources import fetch_item_by_id, patch_catalog_node
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.semantic.constants import SEMANTIC_SOURCE
from auto_ontology.server import sql_utils
from auto_ontology.server.terms import service
from auto_ontology.server.terms.router import router as terms_router

_DDL = """
    CREATE TABLE orders (id INTEGER PRIMARY KEY, amount INTEGER, status TEXT);
    INSERT INTO orders VALUES (1, 10, 'Active'), (2, 20, 'Closed');
"""


class ColumnWorld:
    def __init__(self, path: Path) -> None:
        self.prefix = f"car_{uuid4().hex[:10]}"
        self.path = path / f"{self.prefix}_shop.sqlite"
        with sqlite3.connect(self.path) as db:
            db.executescript(_DDL)
        self.source = SQLiteDatabase(str(self.path))
        self.term_id = store().query_write(
            s.term.insert()
            .values(name=f"{self.prefix} Order", source=SEMANTIC_SOURCE)
            .returning(s.term.c.id)
        )[0]["id"]
        self.attribute_ids: list[str] = []

    def ingest(self) -> None:
        ingest_catalog(self.source)

    def attribute(self, column: str, *, label: str | None = None) -> str:
        table_id = catalog._pg(
            "SELECT t.id FROM catalog_table t JOIN catalog_schema s ON s.id=t.schema_id "
            "JOIN catalog_database d ON d.id=s.database_id "
            "WHERE d.name=:db AND t.name='orders'",
            db=self.source.database_name,
        )[0]["id"]
        attr_id = merge_column_attribute(
            term_name=f"{self.prefix} Order",
            table_id=table_id,
            source_column=column,
            attr_name=f"{self.prefix} {label or column}",
            datatype="INTEGER",
        )
        assert attr_id is not None
        self.attribute_ids.append(attr_id)
        return attr_id

    def certify(self, attr_id: str) -> dict:
        row = service.update_column_attribute(self.term_id, attr_id, certified=True)
        assert row is not None
        return row

    def alter(self, *statements: str) -> None:
        with sqlite3.connect(self.path) as db:
            for statement in statements:
                db.execute(statement)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ColumnWorld]:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read(select(s.column_attribute_review.c.attribute_id).limit(1))
    except Exception as exc:
        pytest.skip(f"Catalog migration unavailable: {exc}")
    w = ColumnWorld(tmp_path)
    monkeypatch.setattr(sql_utils, "get_connectors", lambda: [w.source])
    w.ingest()
    yield w
    if w.attribute_ids:
        store().query_write(
            s.column_attribute.delete().where(
                s.column_attribute.c.id.in_(w.attribute_ids)
            )
        )
    store().query_write(s.term.delete().where(s.term.c.id == w.term_id))
    store().query_write(
        s.catalog_refresh.delete().where(
            s.catalog_refresh.c.database_name == w.source.database_name
        )
    )
    store().query_write(
        s.catalog_refresh_checkpoint.delete().where(
            s.catalog_refresh_checkpoint.c.database_name == w.source.database_name
        )
    )
    catalog.wipe(w.source.database_name)
    w.source.close()


def _status(attr_id: str) -> str:
    rows = store().query_read(
        select(
            review_status().label("status"),
            effective_certified().label("certified"),
        )
        .select_from(with_review(s.column_attribute))
        .where(s.column_attribute.c.id == attr_id)
    )
    assert len(rows) == 1
    status = rows[0]["status"]
    assert rows[0]["certified"] is (status in {"current", "untracked"})
    return status


def _review(attr_id: str) -> dict | None:
    """The review's flag and timestamp, with its bindings under ``bindings``."""
    rows = store().query_read(
        select(s.column_attribute_review).where(
            s.column_attribute_review.c.attribute_id == attr_id
        )
    )
    if not rows:
        return None
    binding = s.column_attribute_review_binding
    bindings = store().query_read(
        select(binding)
        .where(binding.c.attribute_id == attr_id)
        .order_by(binding.c.column_id)
    )
    return {**rows[0], "bindings": [dict(b) for b in bindings]}


def _retype_amount_to_text(world: ColumnWorld) -> None:
    world.alter(
        "CREATE TABLE new_orders (id INTEGER PRIMARY KEY, amount TEXT, status TEXT)",
        "INSERT INTO new_orders SELECT * FROM orders",
        "DROP TABLE orders",
        "ALTER TABLE new_orders RENAME TO orders",
    )


def test_certifying_records_the_owning_column(world: ColumnWorld) -> None:
    attr_id = world.attribute("amount")
    assert _status(attr_id) == "pending"
    assert _review(attr_id) is None

    row = world.certify(attr_id)

    assert row["certified"] is True and row["review_status"] == "current"
    review = _review(attr_id)
    assert review is not None
    [binding] = review["bindings"]
    assert binding["database_name"] == world.source.database_name
    assert binding["table_name"] == "orders"
    assert binding["column_name"] == "amount"
    assert binding["column_id"] == catalog.column_property(
        world.source.database_name, "orders", "amount", "id"
    )
    assert not review["incompatible"]
    assert _status(attr_id) == "current"


def test_a_refresh_that_keeps_the_column_keeps_the_review(world: ColumnWorld) -> None:
    attr_id = world.attribute("amount")
    world.certify(attr_id)
    approved = _review(attr_id)
    world.alter("ALTER TABLE orders ADD COLUMN unused TEXT")

    world.ingest()

    assert _review(attr_id) == approved
    assert _status(attr_id) == "current"


def test_a_retype_flags_the_review_until_recertified(world: ColumnWorld) -> None:
    attr_id = world.attribute("amount")
    untouched = world.attribute("status")
    world.certify(attr_id)
    world.certify(untouched)
    column_id = catalog.column_property(
        world.source.database_name, "orders", "amount", "id"
    )
    _retype_amount_to_text(world)

    world.ingest()

    assert (
        catalog.column_property(world.source.database_name, "orders", "amount", "id")
        == column_id
    )
    assert _review(attr_id)["incompatible"] is True
    assert _status(attr_id) == "incompatible"
    assert _status(untouched) == "current"

    row = world.certify(attr_id)

    assert row["review_status"] == "current"
    assert _review(attr_id)["incompatible"] is False
    assert _status(attr_id) == "current"


def test_a_refresh_reports_what_it_changed_and_made_incompatible(
    world: ColumnWorld,
) -> None:
    retyped = world.attribute("amount")
    untouched = world.attribute("status")
    world.certify(retyped)
    world.certify(untouched)
    _retype_amount_to_text(world)
    world.alter(
        "ALTER TABLE orders RENAME COLUMN status TO state",
        "CREATE TABLE returns (id INTEGER PRIMARY KEY)",
    )

    world.ingest()

    [latest, first] = list_refreshes(world.source.database_name, 2)
    assert first["report"]["tables"]["added"] == [{"schema": "main", "table": "orders"}]
    report = latest["report"]
    assert report["tables"]["added"] == [{"schema": "main", "table": "returns"}]
    assert report["columns"]["changed"] == [
        {
            "schema": "main",
            "table": "orders",
            "column": "amount",
            "id_kept": True,
            "changes": {"data_type": {"before": "INTEGER", "after": "TEXT"}},
        }
    ]
    assert [c["column"] for c in report["columns"]["removed"]] == ["status"]
    assert [c["column"] for c in report["columns"]["added"]] == ["state"]
    assert sorted(report["incompatible"]["column_attributes"]) == sorted(
        [retyped, untouched]
    )
    assert report["incompatible"]["sql_attributes"] == []


def test_a_foreign_key_change_flags_reviews_of_its_columns(
    world: ColumnWorld,
) -> None:
    referenced = world.attribute("id")
    untouched = world.attribute("amount")
    world.certify(referenced)
    world.certify(untouched)
    world.alter(
        "CREATE TABLE returns (id INTEGER PRIMARY KEY, "
        "order_id INTEGER REFERENCES orders(id))"
    )

    world.ingest()

    assert _status(referenced) == "incompatible"
    assert _status(untouched) == "current"
    [latest] = list_refreshes(world.source.database_name, 1)
    assert latest["report"]["foreign_keys"]["added"] == [
        {"source": "main.returns.order_id", "target": "main.orders.id"}
    ]
    assert latest["report"]["incompatible"]["column_attributes"] == [referenced]


def test_column_certification_cannot_read_the_catalog_mid_publication(
    world: ColumnWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    pending = world.attribute("id", label="new review")
    referenced = world.attribute("id")
    world.certify(referenced)
    previous_review = _review(referenced)
    world.alter("CREATE TABLE returns (order_id INTEGER REFERENCES orders(id))")
    write_catalog = ingest.populate_tabular_data

    app = FastAPI()
    app.include_router(terms_router, prefix="/api")
    path = f"/api/terms/{world.term_id}/column-attributes"
    with TestClient(app) as client:

        def attempt_certification(*args: object, **kwargs: object) -> dict:
            assert key_checkpoint(world.source.database_name) is not None
            for attr_id in (pending, referenced):
                response = client.patch(f"{path}/{attr_id}", json={"certified": True})
                assert response.status_code == 409
                assert "Retry certification" in response.json()["detail"]
            assert _review(pending) is None
            assert _review(referenced) == previous_review
            return write_catalog(*args, **kwargs)

        with monkeypatch.context() as overlap:
            overlap.setattr(ingest, "populate_tabular_data", attempt_certification)
            world.ingest()
        assert _status(pending) == "pending"
        assert _status(referenced) == "incompatible"
        for attr_id in (pending, referenced):
            response = client.patch(f"{path}/{attr_id}", json={"certified": True})
            assert response.status_code == 200, response.text
            assert response.json()["data"]["review_status"] == "current"


def test_failed_key_check_is_retried_without_another_catalog_change(
    world: ColumnWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    referenced = world.attribute("id")
    reviewed_again = world.attribute("id", label="reviewed again")
    world.certify(referenced)
    world.certify(reviewed_again)
    world.alter(
        "CREATE TABLE returns (id INTEGER PRIMARY KEY, "
        "order_id INTEGER REFERENCES orders(id))"
    )

    def unavailable(*args: object, **kwargs: object) -> list[str]:
        raise RuntimeError("Transient review failure")

    with monkeypatch.context() as active:
        active.setattr(ingest, "mark_column_reviews_reading_keys", unavailable)
        world.ingest()
    assert _status(referenced) == "current"
    checkpoint = key_checkpoint(world.source.database_name)
    assert checkpoint is not None
    [failed] = list_refreshes(world.source.database_name, 1)
    assert failed["report"]["key_check_pending"] is True
    world.certify(reviewed_again)
    # Review eligibility is determined by publication, not by clock ordering.
    store().query_write(
        s.column_attribute_review.update()
        .where(s.column_attribute_review.c.attribute_id == reviewed_again)
        .values(reviewed_at=checkpoint["started_at"])
    )

    world.ingest()

    assert _status(referenced) == "incompatible"
    assert _status(reviewed_again) == "current"
    assert key_checkpoint(world.source.database_name) is None
    [latest] = list_refreshes(world.source.database_name, 1)
    assert latest["report"]["foreign_keys"]["added"] == []
    assert latest["report"]["incompatible"]["column_attributes"] == [referenced]
    assert "key_check_pending" not in latest["report"]


def test_a_persistently_failing_key_check_does_not_block_refreshes(
    world: ColumnWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    referenced = world.attribute("id")
    world.certify(referenced)
    world.alter(
        "CREATE TABLE returns (id INTEGER PRIMARY KEY, "
        "order_id INTEGER REFERENCES orders(id))"
    )

    def unavailable(*args: object, **kwargs: object) -> list[str]:
        raise RuntimeError("Persistent review failure")

    with monkeypatch.context() as active:
        active.setattr(ingest, "mark_column_reviews_reading_keys", unavailable)
        world.ingest()
        first = key_checkpoint(world.source.database_name)
        assert first is not None
        world.alter("ALTER TABLE orders ADD COLUMN note TEXT")

        world.ingest()

    assert (
        catalog.column_property(world.source.database_name, "orders", "note", "id")
        is not None
    )
    carried = key_checkpoint(world.source.database_name)
    assert carried is not None and carried["started_at"] == first["started_at"]
    [failed] = list_refreshes(world.source.database_name, 1)
    assert failed["report"]["key_check_pending"] is True
    assert _status(referenced) == "current"

    world.ingest()

    assert _status(referenced) == "incompatible"
    assert key_checkpoint(world.source.database_name) is None


@pytest.mark.parametrize("second_key_change", [True, False])
def test_a_carried_check_only_exempts_keys_visible_at_recertification(
    world: ColumnWorld, monkeypatch: pytest.MonkeyPatch, second_key_change: bool
) -> None:
    before_first_change = world.attribute("id")
    reviewed_between_changes = world.attribute("id", label="reviewed between")
    reviewed_after_both = world.attribute("id", label="reviewed after both")
    untouched = world.attribute("amount")
    for attr_id in (before_first_change, reviewed_between_changes, untouched):
        world.certify(attr_id)

    def unavailable(*args: object, **kwargs: object) -> list[str]:
        raise RuntimeError("Persistent review failure")

    with monkeypatch.context() as active:
        active.setattr(ingest, "mark_column_reviews_reading_keys", unavailable)
        world.alter("CREATE TABLE returns (order_id INTEGER REFERENCES orders(id))")
        world.ingest()
        world.certify(reviewed_between_changes)

        if second_key_change:
            # Returning to the original key set must not erase either transition.
            world.alter("DROP TABLE returns")
        else:
            world.alter("ALTER TABLE orders ADD COLUMN note TEXT")
        world.ingest()
        world.certify(reviewed_after_both)

    world.ingest()

    assert _status(before_first_change) == "incompatible"
    assert _status(reviewed_between_changes) == (
        "incompatible" if second_key_change else "current"
    )
    assert _status(reviewed_after_both) == "current"
    assert _status(untouched) == "current"
    assert key_checkpoint(world.source.database_name) is None
    [latest] = list_refreshes(world.source.database_name, 1)
    expected = {before_first_change}
    if second_key_change:
        expected.add(reviewed_between_changes)
    assert set(latest["report"]["incompatible"]["column_attributes"]) == expected


def test_a_recovery_before_an_incomplete_extract_is_still_reported(
    world: ColumnWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    referenced = world.attribute("id")
    world.certify(referenced)
    world.alter(
        "CREATE TABLE returns (id INTEGER PRIMARY KEY, "
        "order_id INTEGER REFERENCES orders(id))"
    )

    def unavailable(*args: object, **kwargs: object) -> list[str]:
        raise RuntimeError("Transient review failure")

    with monkeypatch.context() as active:
        active.setattr(ingest, "mark_column_reviews_reading_keys", unavailable)
        world.ingest()
    assert key_checkpoint(world.source.database_name) is not None

    with monkeypatch.context() as incomplete:
        incomplete.setattr(ingest, "populate_tabular_data", lambda *_a, **_k: {})
        world.ingest()

    assert _status(referenced) == "incompatible"
    assert key_checkpoint(world.source.database_name) is None
    [latest] = list_refreshes(world.source.database_name, 1)
    assert latest["report"]["incompatible"]["column_attributes"] == [referenced]
    assert "key_check_pending" not in latest["report"]


def _describe_columns(
    world: ColumnWorld, monkeypatch: pytest.MonkeyPatch, descriptions: dict[str, str]
) -> None:
    """Have the source report *descriptions* for its columns, as BigQuery does."""
    columns = SQLiteDatabase.get_columns

    def described(source: SQLiteDatabase):
        frame = columns(source)
        frame["description"] = frame["column_name"].map(descriptions)
        return frame

    monkeypatch.setattr(world.source, "get_columns", described.__get__(world.source))


def _description(world: ColumnWorld, column: str) -> str | None:
    return catalog.column_property(
        world.source.database_name, "orders", column, "description"
    )


def test_no_drift_still_publishes_a_report_without_reconciling(
    world: ColumnWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("An unchanged catalog without descriptions needs no extra scan")

    read_snapshot = ingest.catalog_snapshot
    reverse = iter((False, True))

    def read_in_different_order(database_name: str) -> dict:
        # SQL does not promise result order, even when only tuple positions changed.
        snapshot = read_snapshot(database_name)
        descending = next(reverse)
        snapshot["columns"].sort(key=lambda row: row["id"], reverse=descending)
        return snapshot

    monkeypatch.setattr(ingest, "catalog_snapshot", read_in_different_order)
    monkeypatch.setattr(ingest, "description_rows", unexpected)
    monkeypatch.setattr(ingest, "_reconcile_generated", unexpected)

    world.ingest()

    assert key_checkpoint(world.source.database_name) is None
    [latest, first] = list_refreshes(world.source.database_name, 2)
    assert latest["id"] > first["id"]
    assert latest["report"]["summary"]["tables"]["unchanged"] == 1
    assert latest["report"]["descriptions"] == {"tables": [], "columns": []}
    assert "semantic_reconciliation" not in latest["report"]


def test_reports_when_the_source_removes_its_only_description(
    world: ColumnWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _describe_columns(world, monkeypatch, {"amount": "Order amount"})
    world.ingest()
    _describe_columns(world, monkeypatch, {})

    world.ingest()

    [latest] = list_refreshes(world.source.database_name, 1)
    [change] = latest["report"]["descriptions"]["columns"]
    assert change["column"] == "amount"
    assert change["before"] == "Order amount"
    assert change["after"] is None
    assert change["applied"] is False
    assert _description(world, "amount") == "Order amount"


def test_source_descriptions_move_unless_someone_edited_them(
    world: ColumnWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _describe_columns(
        world, monkeypatch, {"amount": "Order amount", "status": "Order status"}
    )
    world.ingest()
    assert _description(world, "amount") == "Order amount"
    store().query_write(
        s.catalog_column.update()
        .where(
            s.catalog_column.c.id
            == catalog.column_property(
                world.source.database_name, "orders", "status", "id"
            )
        )
        .values(description="Where the order is in fulfilment")
    )
    _describe_columns(
        world,
        monkeypatch,
        {"amount": "Order total in cents", "status": "Fulfilment status"},
    )

    world.ingest()

    assert _description(world, "amount") == "Order total in cents"
    assert _description(world, "status") == "Where the order is in fulfilment"
    [latest] = list_refreshes(world.source.database_name, 1)
    changes = {c["column"]: c for c in latest["report"]["descriptions"]["columns"]}
    assert set(changes) == {"amount", "status"}
    assert changes["amount"]["applied"] is True
    assert changes["amount"]["before"] == "Order amount"
    assert changes["status"]["applied"] is False
    assert changes["status"]["after"] == "Fulfilment status"
    assert latest["report"]["summary"]["descriptions"] == {"applied": 1, "kept": 1}

    world.ingest()

    [latest] = list_refreshes(world.source.database_name, 1)
    assert latest["report"]["descriptions"] == {"tables": [], "columns": []}
    assert _description(world, "status") == "Where the order is in fulfilment"


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        ({"description": "Manual description"}, "Manual description"),
        ({"description_certified": True}, "Order amount"),
    ],
)
def test_preserves_descriptions_edited_during_refresh(
    world: ColumnWorld,
    monkeypatch: pytest.MonkeyPatch,
    edit: dict,
    expected: str,
) -> None:
    _describe_columns(world, monkeypatch, {"amount": "Order amount"})
    world.ingest()
    column_id = catalog.column_property(
        world.source.database_name, "orders", "amount", "id"
    )
    _describe_columns(world, monkeypatch, {"amount": "New source description"})
    write = ingest.write_descriptions

    def edit_then_write(tables: list[dict], columns: list[dict]) -> dict[str, set[str]]:
        store().query_write(
            s.catalog_column.update()
            .where(s.catalog_column.c.id == column_id)
            .values(**edit)
        )
        return write(tables, columns)

    monkeypatch.setattr(ingest, "write_descriptions", edit_then_write)
    world.ingest()

    assert _description(world, "amount") == expected
    [latest] = list_refreshes(world.source.database_name, 1)
    [change] = latest["report"]["descriptions"]["columns"]
    assert change["applied"] is False
    assert change["after"] == "New source description"
    assert (
        catalog.column_property(
            world.source.database_name, "orders", "amount", "source_description"
        )
        == "New source description"
    )


def test_node_properties_do_not_expose_or_write_the_description_baseline(
    world: ColumnWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _describe_columns(world, monkeypatch, {"amount": "Order amount"})
    world.ingest()
    column_id = catalog.column_property(
        world.source.database_name, "orders", "amount", "id"
    )

    patched = patch_catalog_node(
        column_id,
        {"description": "Manual edit", "source_description": "Not the source"},
    )
    assert patched is not None and "source_description" not in patched["props"]
    read = fetch_item_by_id(column_id, "Column")
    assert read is not None and "source_description" not in read
    assert read["description"] == "Manual edit"
    assert (
        catalog.column_property(
            world.source.database_name, "orders", "amount", "source_description"
        )
        == "Order amount"
    )


def test_a_concurrent_retype_waits_for_certification_and_flags_it(
    world: ColumnWorld,
) -> None:
    attr_id = world.attribute("amount")
    database_name = world.source.database_name
    column_id = catalog.column_property(database_name, "orders", "amount", "id")
    refresh_pid: Queue[int] = Queue()

    def retype_and_scan() -> list[str]:
        with write_transaction():
            store().query_write("SET LOCAL statement_timeout = '10s'")
            refresh_pid.put(
                store().query_read("SELECT pg_backend_pid() AS pid")[0]["pid"]
            )
            store().query_write(
                s.catalog_column.update()
                .where(s.catalog_column.c.id == column_id)
                .values(data_type="TEXT")
            )
        return mark_incompatible_column_reviews(database_name)

    with ThreadPoolExecutor(max_workers=1) as pool:
        with write_transaction():
            world.certify(attr_id)
            cert_pid = store().query_read("SELECT pg_backend_pid() AS pid")[0]["pid"]
            refresh = pool.submit(retype_and_scan)
            pid = refresh_pid.get(timeout=5)
            deadline = time.monotonic() + 5
            # Keep certification uncommitted until the refresh either blocks on
            # it or finishes its scan without seeing the review.
            while not refresh.done():
                if store().query_read(
                    "SELECT :cert_pid = ANY(pg_blocking_pids(:pid)) AS blocked",
                    {"cert_pid": cert_pid, "pid": pid},
                )[0]["blocked"]:
                    break
                if time.monotonic() >= deadline:
                    pytest.fail(
                        "the refresh neither finished nor waited for certification"
                    )
                time.sleep(0.02)

        assert refresh.result(timeout=5) == [attr_id]
    assert _status(attr_id) == "incompatible"


def test_a_rename_flags_the_review_and_refuses_recertifying(
    world: ColumnWorld,
) -> None:
    attr_id = world.attribute("amount")
    world.certify(attr_id)
    world.alter("ALTER TABLE orders RENAME COLUMN amount TO total")

    world.ingest()

    assert _review(attr_id)["incompatible"] is True
    assert _status(attr_id) == "incompatible"
    with pytest.raises(ValueError, match="not linked to any column"):
        world.certify(attr_id)
    assert _review(attr_id)["incompatible"] is True


def test_certifying_an_attribute_without_its_column_writes_nothing(
    world: ColumnWorld,
) -> None:
    attr_id = world.attribute("amount")
    world.alter("ALTER TABLE orders RENAME COLUMN amount TO total")
    world.ingest()
    assert _status(attr_id) == "pending"

    with pytest.raises(ValueError, match="not linked to any column"):
        world.certify(attr_id)

    certified = store().query_read(
        select(s.column_attribute.c.certified).where(s.column_attribute.c.id == attr_id)
    )[0]["certified"]
    assert certified is False
    assert _review(attr_id) is None
    assert _status(attr_id) == "pending"


def test_a_source_reset_flags_the_review(world: ColumnWorld) -> None:
    attr_id = world.attribute("amount")
    world.certify(attr_id)

    with write_transaction():
        reset._delete_data_rows(world.source.database_name)

    assert _review(attr_id)["incompatible"] is True
    assert _status(attr_id) == "incompatible"
    world.ingest()
    assert _status(attr_id) == "incompatible"


def _certify_untracked(attr_id: str) -> None:
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == attr_id)
        .values(certified=True)
    )


def test_a_refresh_baselines_a_certification_that_predates_reviews(
    world: ColumnWorld,
) -> None:
    attr_id = world.attribute("amount")
    _certify_untracked(attr_id)
    assert _status(attr_id) == "untracked"

    world.ingest()

    review = _review(attr_id)
    assert review is not None
    assert [b["column_name"] for b in review["bindings"]] == ["amount"]
    assert _status(attr_id) == "current"


def test_a_failed_baseline_leaves_no_review_without_bindings(
    world: ColumnWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    attr_id = world.attribute("amount")
    _certify_untracked(attr_id)

    def _fail() -> None:
        raise RuntimeError("binding insert failed")

    with monkeypatch.context() as patched:
        patched.setattr(column_attribute_reviews, "_owning_columns", _fail)
        with pytest.raises(RuntimeError):
            column_attribute_reviews.backfill_column_reviews(world.source.database_name)

    assert _review(attr_id) is None
    assert _status(attr_id) == "untracked"
    world.ingest()
    assert [b["column_name"] for b in _review(attr_id)["bindings"]] == ["amount"]


def test_the_baseline_predates_the_refresh_that_changes_the_column(
    world: ColumnWorld,
) -> None:
    retyped = world.attribute("amount")
    unchanged = world.attribute("status")
    _certify_untracked(retyped)
    _certify_untracked(unchanged)
    _retype_amount_to_text(world)

    world.ingest()

    assert _review(retyped)["incompatible"] is True
    assert _status(retyped) == "incompatible"
    assert _status(unchanged) == "current"


def _link_owner(world: ColumnWorld, attr_id: str, column: str) -> None:
    store().query_write(
        s.column__has_attribute.insert().values(
            column_id=catalog.column_property(
                world.source.database_name, "orders", column, "id"
            ),
            attribute_id=attr_id,
        )
    )


def test_uncertifying_an_incompatible_attribute_makes_it_pending(
    world: ColumnWorld,
) -> None:
    attr_id = world.attribute("amount")
    world.certify(attr_id)
    _retype_amount_to_text(world)
    world.ingest()
    assert _status(attr_id) == "incompatible"

    row = service.update_column_attribute(world.term_id, attr_id, certified=False)

    assert row is not None and row["review_status"] == "pending"
    assert _status(attr_id) == "pending"
    assert _review(attr_id)["incompatible"] is True


def test_drift_in_any_owning_column_flags_the_review(world: ColumnWorld) -> None:
    attr_id = world.attribute("amount")
    _link_owner(world, attr_id, "status")
    world.certify(attr_id)
    assert {b["column_name"] for b in _review(attr_id)["bindings"]} == {
        "amount",
        "status",
    }
    world.alter("ALTER TABLE orders RENAME COLUMN status TO state")

    world.ingest()

    assert _review(attr_id)["incompatible"] is True
    assert _status(attr_id) == "incompatible"


def test_an_owning_column_linked_after_review_needs_a_new_review(
    world: ColumnWorld,
) -> None:
    attr_id = world.attribute("amount")
    world.certify(attr_id)
    _link_owner(world, attr_id, "status")

    assert _status(attr_id) == "incompatible"
    assert [b["column_name"] for b in _review(attr_id)["bindings"]] == ["amount"]

    world.certify(attr_id)

    assert _status(attr_id) == "current"
    assert {b["column_name"] for b in _review(attr_id)["bindings"]} == {
        "amount",
        "status",
    }


def test_relinking_an_attribute_flags_its_review(world: ColumnWorld) -> None:
    attr_id = world.attribute("amount")
    untouched = world.attribute("status")
    world.certify(attr_id)
    world.certify(untouched)
    store().query_write(
        s.column__has_attribute.delete().where(
            s.column__has_attribute.c.attribute_id == attr_id
        )
    )
    _link_owner(world, attr_id, "id")

    assert mark_column_reviews_of_attributes([attr_id, untouched]) == [attr_id]

    assert _status(attr_id) == "incompatible"
    assert _status(untouched) == "current"


def test_an_untracked_certification_whose_column_is_gone_is_incompatible(
    world: ColumnWorld,
) -> None:
    attr_id = world.attribute("amount")
    _certify_untracked(attr_id)

    with write_transaction():
        reset._delete_data_rows(world.source.database_name)

    assert _review(attr_id) is None
    assert _status(attr_id) == "incompatible"
