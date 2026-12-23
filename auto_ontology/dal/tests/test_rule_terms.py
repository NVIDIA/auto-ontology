# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Business-rule Terms, and the reads that must not take one for a table's Term."""

from __future__ import annotations

import os
import uuid

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import select, update  # noqa: E402

from auto_ontology.dal import rule_terms as rt  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.attributes import fetch_extension_candidates  # noqa: E402
from auto_ontology.dal.datasources import fetch_all_tables_without_term  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402
from auto_ontology.dal.sql_fragments import table_description_expr  # noqa: E402
from auto_ontology.dal.term_families import fetch_family_candidates  # noqa: E402
from auto_ontology.dal.terms import (  # noqa: E402
    fetch_semantic_coverage,
    fetch_terms_and_attributes_for_table,
    get_term_record_for_table,
    upsert_table_term,
)


@pytest.fixture(scope="module", autouse=True)
def require_schema():
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM term__column_attribute LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


def _add(table, **values) -> str:
    return store().query_write(table.insert().values(**values).returning(table.c.id))[
        0
    ]["id"]


def _link(table, **values) -> None:
    store().query_write(table.insert().values(**values))


class Shop:
    """``orders`` with a Term and an attribute on ``amount``; ``customers`` bare."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.name = f"{prefix}-shop"
        self.id = _add(s.catalog_database, name=self.name)
        schema = _add(s.catalog_schema, database_id=self.id, name="dw")
        self.orders = _add(s.catalog_table, schema_id=schema, name="orders", pk=["id"])
        self.customers = _add(s.catalog_table, schema_id=schema, name="customers")
        order_id = _add(
            s.catalog_column, table_id=self.orders, name="id", ordinal_position=1
        )
        amount = _add(
            s.catalog_column, table_id=self.orders, name="amount", ordinal_position=2
        )
        _add(
            s.catalog_column,
            table_id=self.customers,
            name="customer_id",
            ordinal_position=1,
        )
        self.order_term_name = f"{prefix} Order"
        self.order_term = _add(
            s.term, name=self.order_term_name, description="One row per order"
        )
        _link(s.table__term, table_id=self.orders, term_id=self.order_term)
        self.amount_attr = self._attribute("Amount", amount, "amount")
        self.id_attr = self._attribute("Order Id", order_id, "id")

    def _attribute(self, name: str, column_id: str, column: str) -> str:
        attr = _add(
            s.column_attribute,
            name=name,
            source_column=column,
            term_name=self.order_term_name,
            table_id=self.orders,
        )
        _link(s.column__has_attribute, column_id=column_id, attribute_id=attr)
        _link(s.column_attribute__term, attribute_id=attr, term_id=self.order_term)
        return attr

    def rule(self, rule_id: str, **values) -> dict[str, str]:
        defaults = {
            "name": f"{self.prefix} rule {rule_id}",
            "description": f"Rule {rule_id} text",
            "table_ids": [self.orders, self.customers],
            "attribute_ids": [self.amount_attr],
        }
        return rt.upsert_rule_term(
            rule_key=f"{rt.rule_key_prefix(self.name)}{rule_id}",
            **{**defaults, **values},
        )


@pytest.fixture
def shop():
    value = Shop(f"rt-{uuid.uuid4().hex[:8]}")
    yield value
    store().query_write(
        s.term.delete().where(
            s.term.c.rule_key.startswith(rt.rule_key_prefix(value.name))
            | s.term.c.name.like(f"{value.prefix}%")
        )
    )
    store().query_write(
        s.column_attribute.delete().where(
            s.column_attribute.c.term_name.like(f"{value.prefix}%")
        )
    )
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.id == value.id)
    )


def _links(term_id: str) -> tuple[set[str], set[str]]:
    tables = store().query_read(
        select(s.table__term.c.table_id).where(s.table__term.c.term_id == term_id)
    )
    attrs = store().query_read(
        select(s.term__column_attribute.c.attribute_id).where(
            s.term__column_attribute.c.term_id == term_id
        )
    )
    return {r["table_id"] for r in tables}, {r["attribute_id"] for r in attrs}


def test_a_rule_term_links_its_tables_and_existing_attributes(shop: Shop) -> None:
    term = shop.rule("r1")

    assert _links(term["id"]) == ({shop.orders, shop.customers}, {shop.amount_attr})
    owner = store().query_read(
        select(s.column_attribute__term.c.term_id).where(
            s.column_attribute__term.c.attribute_id == shop.amount_attr
        )
    )
    assert [r["term_id"] for r in owner] == [shop.order_term]


def test_recompiling_a_rule_updates_its_term_in_place(shop: Shop) -> None:
    first = shop.rule("r1")
    second = shop.rule(
        "r1",
        name=f"{shop.prefix} renamed",
        description="New text",
        table_ids=[shop.orders],
        attribute_ids=[shop.id_attr],
    )

    assert second == {
        "id": first["id"],
        "name": f"{shop.prefix} renamed",
        "description": "New text",
    }
    assert _links(first["id"]) == ({shop.orders}, {shop.id_attr})


def test_a_taken_name_is_qualified_with_the_rule_key(shop: Shop) -> None:
    term = shop.rule("r1", name=shop.order_term_name)

    assert term["name"] == f"{shop.order_term_name} ({shop.name}:r1)"


@pytest.mark.parametrize("incoming_description", ["Reviewed", "Recompiled"])
def test_a_certified_rule_keeps_its_description_and_scope(
    shop: Shop, incoming_description: str
) -> None:
    term = shop.rule("r1", table_ids=[shop.orders])
    store().query_write(
        update(s.term)
        .where(s.term.c.id == term["id"])
        .values(description="Reviewed", description_certified=True)
    )

    recompiled = shop.rule(
        "r1",
        description=incoming_description,
        table_ids=[shop.orders, shop.customers],
        attribute_ids=[shop.id_attr],
    )

    assert recompiled["id"] == term["id"]
    assert _links(term["id"]) == ({shop.orders}, {shop.amount_attr})
    assert rt.fetch_rule_terms_for_tables([shop.customers]) == []
    [shown] = rt.fetch_rule_terms_for_tables([shop.orders])
    assert shown["description"] == "Reviewed"
    assert shown["description_certified"] is True
    assert shown["columns"] == ["dw.orders.amount"]


@pytest.mark.parametrize("keep_first", [True, False])
def test_only_rules_left_out_of_the_database_are_deleted(
    shop: Shop, keep_first: bool
) -> None:
    kept, stale = shop.rule("r1"), shop.rule("archive:r2")
    archive = f"{shop.name}:archive"
    archive_key = rt.rule_key_prefix(archive) + "r2"
    elsewhere = rt.upsert_rule_term(
        rule_key=archive_key,
        name=f"{shop.prefix} other",
        description="x",
        table_ids=[],
        attribute_ids=[],
    )

    assert stale["id"] != elsewhere["id"]
    names = rt.fetch_rule_term_names(shop.name)
    assert set(names) == {f"{shop.name}:r1", f"{shop.name}:archive:r2"}
    assert rt.fetch_rule_term_names(archive) == {archive_key: elsewhere["name"]}

    keep_keys = {f"{shop.name}:r1"} if keep_first else set()
    deleted = rt.delete_rule_terms(shop.name, keep_keys)

    assert set(deleted) == ({stale["id"]} if keep_first else {kept["id"], stale["id"]})
    assert rt.fetch_rule_term_names(archive) == {archive_key: elsewhere["name"]}


def test_rule_names_are_read_back_by_key_for_one_database(shop: Shop) -> None:
    term = shop.rule("r1")

    assert rt.fetch_rule_term_names(shop.name) == {f"{shop.name}:r1": term["name"]}
    assert rt.fetch_rule_term_names(f"{shop.name}-other") == {}


def test_rules_are_read_back_with_the_columns_they_apply_to(shop: Shop) -> None:
    term = shop.rule("r1")

    rows = rt.fetch_rule_terms_for_tables([shop.customers])

    assert [(r["id"], r["table_ids"], r["columns"]) for r in rows] == [
        (term["id"], [shop.customers], ["dw.orders.amount"])
    ]
    assert rt.fetch_rule_terms_for_tables([]) == []


def test_the_catalog_lists_each_column_with_its_attributes(shop: Shop) -> None:
    rows = {
        (r["table_name"], r["column_name"]): r["attribute_ids"]
        for r in rt.fetch_rule_catalog(shop.name)
    }

    assert rows == {
        ("customers", "customer_id"): [],
        ("orders", "id"): [shop.id_attr],
        ("orders", "amount"): [shop.amount_attr],
    }


def test_a_table_with_only_a_rule_term_is_still_compiled(shop: Shop) -> None:
    shop.rule("r1")

    assert [t["id"] for t in fetch_all_tables_without_term(shop.name)] == [
        shop.customers
    ]
    assert get_term_record_for_table(shop.customers) is None
    assert fetch_terms_and_attributes_for_table(shop.customers)[0] == []
    assert fetch_semantic_coverage([], [shop.orders, shop.customers])[1] == {
        shop.orders
    }


def test_a_rule_term_is_never_the_tables_term(shop: Shop) -> None:
    shop.rule("r1", name=f"{shop.prefix} A first by name")

    assert get_term_record_for_table(shop.orders)["id"] == shop.order_term
    terms, _ = fetch_terms_and_attributes_for_table(shop.orders)
    assert [t["id"] for t in terms] == [shop.order_term]
    assert [r["term_id"] for r in fetch_family_candidates(shop.name)] == [
        shop.order_term
    ]
    assert [r["table_id"] for r in fetch_extension_candidates(shop.name)] == [
        shop.orders
    ]


def test_a_rule_is_never_a_tables_description_fallback(shop: Shop) -> None:
    shop.rule("r1")

    rows = store().query_read(
        select(s.catalog_table.c.id, table_description_expr().label("description"))
        .where(s.catalog_table.c.id.in_([shop.orders, shop.customers]))
        .order_by(s.catalog_table.c.name)
    )

    assert [(r["id"], r["description"]) for r in rows] == [
        (shop.customers, None),
        (shop.orders, "One row per order"),
    ]


def test_compiling_a_table_never_takes_over_a_rule_term(shop: Shop) -> None:
    rule = shop.rule("r1", table_ids=[shop.customers], attribute_ids=[])

    term_id, name = upsert_table_term(rule["name"], "Customers", shop.customers)

    assert term_id != rule["id"]
    assert name != rule["name"]
