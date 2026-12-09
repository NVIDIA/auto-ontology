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
from sqlalchemy import select

from auto_ontology.catalog import ingest_catalog
from auto_ontology.catalog.tests import catalog_inspector as catalog
from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.dal import column_attribute_reviews, reset
from auto_ontology.dal import schema as s
from auto_ontology.dal.attributes import merge_column_attribute
from auto_ontology.dal.column_attribute_reviews import (
    effective_certified,
    mark_column_reviews_of_attributes,
    mark_incompatible_column_reviews,
    review_status,
    with_review,
)
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.semantic.constants import SEMANTIC_SOURCE
from auto_ontology.server import sql_utils
from auto_ontology.server.terms import service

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

    def attribute(self, column: str) -> str:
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
            attr_name=f"{self.prefix} {column}",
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


def test_empty_managed_file_retires_current_and_legacy_column_reviews(
    world: ColumnWorld,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    import json
    from unittest.mock import Mock
    from auto_ontology.connectors.registry import open_notified_connector
    from auto_ontology.dal import connections
    from auto_ontology.ingestion_service import ingest

    tracked = world.attribute("amount")
    world.certify(tracked)
    legacy = world.attribute("status")
    _certify_untracked(legacy)
    assert _status(legacy) == "untracked"
    name = world.source.database_name
    folder = tmp_path / "replacement"
    folder.mkdir()
    empty = folder / world.path.name
    with sqlite3.connect(empty) as db:
        db.execute("VACUUM")
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(folder))
    revision = connections.insert_connection(
        database_name=name,
        connection=json.dumps(
            {"type": "sqlite", "database": name, "file_path": empty.name}
        ),
        file_digest=hashlib.sha256(empty.read_bytes()).hexdigest(),
    )["file_revision"]
    with open_notified_connector(name, revision) as source:
        assert source is not None
        with monkeypatch.context() as interrupted:
            interrupted.setattr(
                ingest,
                "mark_incompatible_column_reviews",
                Mock(side_effect=RuntimeError("review unavailable")),
            )
            with pytest.raises(RuntimeError, match="review unavailable"):
                ingest.run_ingest(source)
        assert connections.file_ingestion_revisions()[name] == (revision, None)
        # The catalog reader already captured the legacy baseline before the
        # interrupted transaction. Both reviews still bind to the old columns.
        assert _status(tracked) == _status(legacy) == "current"
        assert ingest.run_ingest(source)
    assert connections.file_ingestion_revisions()[name] == (revision, revision)
    for attr_id, column in ((tracked, "amount"), (legacy, "status")):
        review = _review(attr_id)
        assert review and review["incompatible"]
        assert [binding["column_name"] for binding in review["bindings"]] == [column]
        assert _status(attr_id) == "incompatible"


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
