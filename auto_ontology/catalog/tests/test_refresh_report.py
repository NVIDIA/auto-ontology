# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What :func:`auto_ontology.catalog.refresh_report.diff_snapshots` reports."""

from __future__ import annotations

from hashlib import sha256
from json import dumps
from typing import Any

import pytest

from auto_ontology.catalog.refresh_report import (
    changed_semantic_tables,
    diff_snapshots,
    key_dependencies,
    reconcile_descriptions,
)


def _table(name: str, *, pk: list[str] | None = None, kind: str = "BASE TABLE"):
    return {
        "schema": "main",
        "table": name,
        "id": f"t-{name}",
        "table_type": kind,
        "pk": pk,
    }


def _column(
    table: str, name: str, data_type: str, *, id: str | None = None, nullable=True
) -> dict[str, Any]:
    return {
        "schema": "main",
        "table": table,
        "column": name,
        "id": id or f"c-{table}-{name}",
        "data_type": data_type,
        "is_nullable": nullable,
    }


def _fk(src: tuple[str, str], dst: tuple[str, str]) -> dict[str, str]:
    return {
        "source_schema": "main",
        "source_table": src[0],
        "source_column": src[1],
        "target_schema": "main",
        "target_table": dst[0],
        "target_column": dst[1],
        "source_column_id": f"c-{src[0]}-{src[1]}",
        "target_column_id": f"c-{dst[0]}-{dst[1]}",
    }


def _snapshot(tables=(), columns=(), foreign_keys=()) -> dict[str, list]:
    return {
        "tables": list(tables),
        "columns": list(columns),
        "foreign_keys": list(foreign_keys),
    }


def test_an_unchanged_catalog_reports_nothing_but_what_it_kept() -> None:
    snapshot = _snapshot([_table("orders")], [_column("orders", "id", "INTEGER")])

    report = diff_snapshots(snapshot, snapshot)

    assert report["summary"] == {
        "tables": {"added": 0, "removed": 0, "changed": 0, "unchanged": 1},
        "columns": {"added": 0, "removed": 0, "changed": 0},
        "foreign_keys": {"added": 0, "removed": 0},
    }


def test_fingerprints_are_stable_for_forced_jobs_without_drift() -> None:
    table = {**_table("orders", pk=["id"]), "term_ids": ["old-term"]}
    first = _column("orders", "id", "INTEGER")
    second = _column("orders", "note", "TEXT")
    before = _snapshot([table], [first, second])
    after = _snapshot([table], [second, first])

    assert changed_semantic_tables(before, after) == []
    [job] = changed_semantic_tables(before, after, regenerate={"t-orders"})
    # The serialization of a queued fingerprint is unchanged.
    facts = (
        ("main", "orders"),
        "BASE TABLE",
        ["id"],
        None,
        [
            ("id", first["id"], "INTEGER", True, None, None),
            ("note", second["id"], "TEXT", True, None, None),
        ],
        [],
    )
    assert job == {
        "table_id": "t-orders",
        "fingerprint": sha256(dumps(facts).encode()).hexdigest(),
        "previous_term_ids": ["old-term"],
    }


def test_additions_get_jobs_without_previous_terms() -> None:
    orders = _table("orders", pk=["id"])
    orders_id = _column("orders", "id", "INTEGER")
    customers = _table("customers", pk=["id"])
    customers_id = _column("customers", "id", "INTEGER")
    before = _snapshot([customers], [customers_id])
    after = _snapshot([orders, customers], [orders_id, customers_id])

    [initial] = changed_semantic_tables(_snapshot(), _snapshot([orders], [orders_id]))

    assert initial["table_id"] == "t-orders"
    assert initial["fingerprint"]
    assert initial["previous_term_ids"] == []
    assert changed_semantic_tables(before, after) == [initial]


def test_a_retype_keeps_the_id_and_a_readd_does_not() -> None:
    before = _snapshot(
        [_table("orders")],
        [_column("orders", "amount", "INTEGER"), _column("orders", "note", "TEXT")],
    )
    after = _snapshot(
        [_table("orders")],
        [
            _column("orders", "amount", "TEXT"),
            _column("orders", "note", "BLOB", id="c-new"),
        ],
    )

    changed = diff_snapshots(before, after)["columns"]["changed"]

    assert changed == [
        {
            "schema": "main",
            "table": "orders",
            "column": "amount",
            "id_kept": True,
            "changes": {"data_type": {"before": "INTEGER", "after": "TEXT"}},
        },
        {
            "schema": "main",
            "table": "orders",
            "column": "note",
            "id_kept": False,
            "changes": {"data_type": {"before": "TEXT", "after": "BLOB"}},
        },
    ]


def test_a_rename_is_a_column_removed_and_one_added() -> None:
    before = _snapshot([_table("orders")], [_column("orders", "amount", "INTEGER")])
    after = _snapshot([_table("orders")], [_column("orders", "total", "INTEGER")])

    columns = diff_snapshots(before, after)["columns"]

    assert columns["removed"] == [
        {
            "schema": "main",
            "table": "orders",
            "column": "amount",
            "data_type": "INTEGER",
        }
    ]
    assert columns["added"] == [
        {"schema": "main", "table": "orders", "column": "total", "data_type": "INTEGER"}
    ]


def test_tables_are_reported_whole_rather_than_column_by_column() -> None:
    before = _snapshot(
        [_table("orders"), _table("legacy")],
        [_column("orders", "id", "INTEGER"), _column("legacy", "id", "INTEGER")],
    )
    after = _snapshot(
        [_table("orders"), _table("returns")],
        [_column("orders", "id", "INTEGER"), _column("returns", "id", "INTEGER")],
    )

    report = diff_snapshots(before, after)

    assert report["tables"]["added"] == [{"schema": "main", "table": "returns"}]
    assert report["tables"]["removed"] == [{"schema": "main", "table": "legacy"}]
    assert report["columns"]["added"] == report["columns"]["removed"] == []


def test_key_changes_are_reported() -> None:
    before = _snapshot(
        [_table("orders", pk=["id"]), _table("customers", pk=["id"])],
        foreign_keys=[_fk(("orders", "customer_id"), ("customers", "id"))],
    )
    after = _snapshot(
        [_table("orders", pk=["id", "line"]), _table("customers", pk=["id"])],
    )

    report = diff_snapshots(before, after)

    assert report["tables"]["changed"] == [
        {
            "schema": "main",
            "table": "orders",
            "changes": {"pk": {"before": ["id"], "after": ["id", "line"]}},
        }
    ]
    assert report["foreign_keys"]["removed"] == [
        {"source": "main.orders.customer_id", "target": "main.customers.id"}
    ]
    assert report["summary"]["tables"]["unchanged"] == 1


def test_foreign_key_endpoints_do_not_merge_identifiers_with_dots() -> None:
    old = _fk(("c", "id"), ("customers", "id"))
    old["source_schema"] = "a.b"
    new = {
        **old,
        "source_schema": "a",
        "source_table": "b.c",
        "source_column_id": "c-dot-table-id",
    }
    before = _snapshot(foreign_keys=[old])
    after = _snapshot(foreign_keys=[new])

    assert diff_snapshots(before, after)["foreign_keys"] == {
        "added": [{"source": 'a."b.c".id', "target": "main.customers.id"}],
        "removed": [{"source": '"a.b".c.id', "target": "main.customers.id"}],
    }
    assert key_dependencies(before, after) == (
        [],
        ["c-c-id", "c-customers-id", "c-dot-table-id"],
    )


def test_key_dependencies_are_the_regrained_tables_and_both_ends_of_a_join() -> None:
    before = _snapshot(
        [_table("orders", pk=["id"]), _table("customers", pk=["id"])],
        foreign_keys=[_fk(("orders", "customer_id"), ("customers", "id"))],
    )
    after = _snapshot(
        [_table("orders", pk=["id", "line"]), _table("customers", pk=["id"])],
        foreign_keys=[_fk(("orders", "shipper_id"), ("shippers", "id"))],
    )

    assert key_dependencies(before, after) == (
        ["t-orders"],
        [
            "c-customers-id",
            "c-orders-customer_id",
            "c-orders-shipper_id",
            "c-shippers-id",
        ],
    )
    assert key_dependencies(after, after) == ([], [])


def _described(
    description: str | None,
    source: str | None,
    *,
    certified: bool = False,
) -> dict[str, Any]:
    return {
        "key": ("main", "orders"),
        "name": {"schema": "main", "table": "orders"},
        "id": "t-orders",
        "description": description,
        "description_certified": certified,
        "source_description": source,
    }


@pytest.mark.parametrize(
    ("row", "new", "update", "applied"),
    [
        # Unchanged at the source: nothing to write.
        (_described("Orders", "Orders"), "Orders", None, None),
        # Untouched since the source last said it: follows the source.
        (_described("Orders", "Orders"), "Placed orders", "Placed orders", True),
        # Empty: takes the source's.
        (_described(None, None), "Placed orders", "Placed orders", True),
        # Edited by someone: kept, reported.
        (_described("Mine", "Orders"), "Placed orders", None, False),
        # Certified: kept even though it matched the source.
        (_described("Orders", "Orders", certified=True), "Placed", None, False),
        # Dropped by the source: never cleared.
        (_described("Orders", "Orders"), None, None, False),
        # Already what the source now says: baseline only, nothing to report.
        (_described("Placed orders", "Orders"), "Placed orders", None, None),
    ],
)
def test_reconcile_descriptions(
    row: dict[str, Any], new: str | None, update: str | None, applied: bool | None
) -> None:
    updates, changes = reconcile_descriptions([row], {("main", "orders"): new})

    if new == row["source_description"]:
        assert updates == changes == []
        return
    assert updates == [
        {
            "id": "t-orders",
            "source_description": new,
            "previous_source_description": row["source_description"],
            **(
                {"description": update, "previous_description": row["description"]}
                if update is not None
                else {}
            ),
        }
    ]
    if applied is None:
        assert changes == []
    else:
        [change] = changes
        assert change["applied"] is applied
        assert (change["before"], change["after"]) == (row["source_description"], new)
        assert change["table"] == "orders"


def test_reconcile_descriptions_skips_objects_the_source_did_not_list() -> None:
    assert reconcile_descriptions([_described("Orders", None)], {}) == ([], [])
