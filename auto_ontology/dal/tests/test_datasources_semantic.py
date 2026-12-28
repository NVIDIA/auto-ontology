# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The seven `datasources` functions that reach the semantic tier.

These need terms and attributes to join to, so they get a hand-built fixture
rather than the Pagila ingest: a catalog with exactly the
semantic shapes that make each join distinguishable from a wrong one.

Pagila is not enough on its own for the case that matters most.
``fetch_bridge_table_candidates`` returns **nothing** on Pagila — its junction
tables (``film_actor``, ``film_category``) each carry a ``last_update`` column,
so no table has an FK on every column -- the query returns nothing, which tells
you nothing about whether it works. Hence the hand-built bridge fixture below.
"""

from __future__ import annotations

import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import MagicMock

import pandas as pd
import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import select, update  # noqa: E402

from auto_ontology.dal import datasources as d  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402
from auto_ontology.semantic.constants import (  # noqa: E402
    SQL_ATTR_SOURCE_BRIDGE,
    SQL_ATTR_SOURCE_MANUAL,
)


@pytest.fixture(scope="module", autouse=True)
def require_schema():
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM column_attribute LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


def _add(table, **values) -> str:
    return store().query_write(table.insert().values(**values).returning(table.c.id))[
        0
    ]["id"]


def _link(table, **values) -> None:
    store().query_write(table.insert().values(**values))


class World:
    """A tiny catalog, built so each join has something to get wrong.

    ``orders`` and ``customers`` are ordinary tables. ``order_tag`` is a pure
    junction: two columns, both foreign keys, nothing else — the shape
    ``fetch_bridge_table_candidates`` is looking for.
    """

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.db = _add(s.catalog_database, name=prefix)
        self.schema = _add(s.catalog_schema, database_id=self.db, name="shop")
        self.tables: dict[str, str] = {}
        self.columns: dict[str, str] = {}

    def table(self, name: str, **kwargs) -> str:
        tid = _add(s.catalog_table, schema_id=self.schema, name=name, **kwargs)
        self.tables[name] = tid
        return tid

    def column(self, table: str, name: str, position: int = 1, **kwargs) -> str:
        cid = _add(
            s.catalog_column,
            table_id=self.tables[table],
            name=name,
            ordinal_position=position,
            **kwargs,
        )
        self.columns[f"{table}.{name}"] = cid
        return cid

    def term(self, name: str, description: str | None = None) -> str:
        return _add(s.term, name=f"{self.prefix}-{name}", description=description)

    def attribute(self, name: str, description: str | None = None) -> str:
        return _add(
            s.column_attribute,
            name=f"{self.prefix}-{name}",
            description=description,
            source_column=name,
            term_name=name,
            table_id="",
        )


@pytest.fixture
def world():
    w = World(f"t-{uuid.uuid4().hex[:8]}")

    w.table("customers", table_type="base table", description="People who buy")
    w.column("customers", "customer_id", 1)
    w.column("customers", "name", 2)

    w.table("orders", table_type="base table")
    w.column("orders", "order_id", 1)
    w.column("orders", "customer_id", 2)
    w.column("orders", "total", 3)

    # A pure junction: every column is a foreign key, and nothing else.
    w.table("order_tag", table_type="base table")
    w.column("order_tag", "order_id", 1)
    w.column("order_tag", "tag_id", 2)

    w.table("tags", table_type="base table")
    w.column("tags", "tag_id", 1)

    _link(
        s.column__foreign_key,
        source_column_id=w.columns["orders.customer_id"],
        target_column_id=w.columns["customers.customer_id"],
    )
    _link(
        s.column__foreign_key,
        source_column_id=w.columns["order_tag.order_id"],
        target_column_id=w.columns["orders.order_id"],
    )
    _link(
        s.column__foreign_key,
        source_column_id=w.columns["order_tag.tag_id"],
        target_column_id=w.columns["tags.tag_id"],
    )

    yield w

    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name == w.prefix)
    )
    for table in (s.term, s.column_attribute, s.sql_attribute, s.tag):
        store().query_write(table.delete().where(table.c.name.like(f"{w.prefix}%")))


def _by_name(rows: list[dict]) -> dict[str, dict]:
    return {r["name"]: r for r in rows}


# --------------------------------------------------------------------------
# fetch_tables_for_schema
# --------------------------------------------------------------------------


def test_tables_for_schema_counts_columns_and_terms(world) -> None:
    """The Term count is a union of two routes, deduplicated.

    A table reaches a Term directly (`REPRESENTS`) and through its columns'
    attributes. Counting only one route, or counting the union with duplicates,
    both produce a plausible-looking number — so the fixture makes one Term
    reachable *both* ways and asserts it is counted once.
    """
    shared = world.term("Customer", "a buyer")
    other = world.term("Contact")
    _link(s.table__term, table_id=world.tables["customers"], term_id=shared)

    attribute = world.attribute("customer-name")
    _link(
        s.column__has_attribute,
        column_id=world.columns["customers.name"],
        attribute_id=attribute,
    )
    # Same Term as the direct link -> must not count twice.
    _link(s.column_attribute__term, attribute_id=attribute, term_id=shared)
    # A second, distinct Term via the SEMANTIC_FK route.
    fk_attribute = world.attribute("customer-ref")
    _link(
        s.column__semantic_fk,
        column_id=world.columns["customers.customer_id"],
        attribute_id=fk_attribute,
    )
    _link(s.column_attribute__term, attribute_id=fk_attribute, term_id=other)

    rows = _by_name(d.fetch_tables_for_schema(world.schema))
    assert rows["customers"]["terms_count"] == 2
    assert rows["customers"]["columns_count"] == 2
    assert rows["orders"]["terms_count"] == 0
    assert rows["orders"]["columns_count"] == 3


def test_tables_for_schema_counts_sql(world) -> None:
    query = _add(s.sql_query, sql_full_query=f"SELECT 1 -- {world.prefix}")
    _link(s.sql_query__table, sql_query_id=query, table_id=world.tables["orders"])

    rows = _by_name(d.fetch_tables_for_schema(world.schema))
    assert rows["orders"]["sql_count"] == 1
    assert rows["customers"]["sql_count"] == 0

    store().query_write(s.sql_query.delete().where(s.sql_query.c.id == query))


def test_tables_for_schema_uses_the_description_fallback(world) -> None:
    """`orders` has no description of its own; its Term supplies one."""
    term = world.term("Order", "a purchase")
    _link(s.table__term, table_id=world.tables["orders"], term_id=term)

    rows = _by_name(d.fetch_tables_for_schema(world.schema))
    assert rows["orders"]["description"] == "a purchase"
    # `customers` has its own, which outranks any Term.
    assert rows["customers"]["description"] == "People who buy"


def test_tables_for_schema_is_ordered_by_name(world) -> None:
    """Compared against the *database's* sort, not Python's.

    They disagree: `order_tag` sorts before `orders` by codepoint and after it
    under a locale collation that ignores punctuation at the first level. The
    contract is "ordered by name", and the database is what defines that order.
    """
    names = [r["name"] for r in d.fetch_tables_for_schema(world.schema)]
    expected = [
        r["name"]
        for r in store().query_read(
            select(s.catalog_table.c.name)
            .where(s.catalog_table.c.schema_id == world.schema)
            .order_by(s.catalog_table.c.name)
        )
    ]
    assert names == expected
    assert len(names) > 1


def test_tables_for_schema_ignores_database_name(world) -> None:
    """Accepted for call compatibility; schema ids are globally unique.

    Pinned because the argument is silently unused — a future reader would
    otherwise be right to assume it filters, and wrong.
    """
    assert d.fetch_tables_for_schema(
        world.schema, database_name="not-this-database"
    ) == d.fetch_tables_for_schema(world.schema)


def test_tables_for_schema_carries_each_tables_tags(world) -> None:
    """Where a table's chips come from, there being no table detail read."""
    tag = _add(s.tag, name=f"{world.prefix}-pii")
    _link(s.tag_target, tag_id=tag, table_id=world.tables["orders"])

    rows = _by_name(d.fetch_tables_for_schema(world.schema))
    assert [t["name"] for t in rows["orders"]["tags"]] == [f"{world.prefix}-pii"]
    assert rows["customers"]["tags"] == []


# --------------------------------------------------------------------------
# fetch_all_tables_without_term
# --------------------------------------------------------------------------


def test_tables_without_term_excludes_termed_tables(world) -> None:
    before = {r["name"] for r in d.fetch_all_tables_without_term(world.prefix)}
    assert before == {"customers", "orders", "order_tag", "tags"}

    term = world.term("Order")
    _link(s.table__term, table_id=world.tables["orders"], term_id=term)

    after = {r["name"] for r in d.fetch_all_tables_without_term(world.prefix)}
    assert after == before - {"orders"}


@pytest.mark.parametrize("raises", [True, False], ids=["write-error", "missing-column"])
def test_incomplete_table_term_write_can_be_retried(
    world: World, monkeypatch: pytest.MonkeyPatch, raises: bool
) -> None:
    from auto_ontology.semantic import visit_enter
    from auto_ontology.semantic.models import (
        ColumnAttributeSpec,
        TermAttributeAssignment,
        TermProposal,
    )

    table_id = world.tables["orders"]
    specs = {
        column: ColumnAttributeSpec(
            source_column=column,
            name=column,
            display_name=f"{world.prefix}-{column}",
            datatype="numeric",
        )
        for column in ("order_id", "total")
    }
    terms = [
        TermProposal(
            name=f"{spec.display_name}-term",
            attributes=[
                TermAttributeAssignment(
                    source_column=spec.source_column, display_name=spec.display_name
                )
            ],
        )
        for spec in specs.values()
    ]
    assignments = [(term, term.attributes) for term in terms]
    term_names = [term.name for term in terms]
    result_terms: list[str] = []
    result_attrs: list[str] = []
    merge = visit_enter.merge_column_attribute

    def fail_second_attribute(**kwargs: str) -> str | None:
        if kwargs["source_column"] == "total":
            if raises:
                raise RuntimeError("injected column write error")
            return None
        return merge(**kwargs)

    with monkeypatch.context() as patches:
        patches.setattr(visit_enter, "merge_column_attribute", fail_second_attribute)
        message = "injected column write error" if raises else "Could not link column"
        with pytest.raises(RuntimeError, match=message):
            visit_enter.commit_terms(
                assignments, specs, table_id, result_terms, result_attrs
            )

    assert "orders" in _by_name(d.fetch_all_tables_without_term(world.prefix))
    persisted_terms = select(s.term.c.name).where(s.term.c.name.in_(term_names))
    persisted_attrs = select(s.column_attribute.c.name).where(
        s.column_attribute.c.table_id == table_id
    )
    assert store().query_read(persisted_terms) == []
    assert store().query_read(persisted_attrs) == []
    assert result_terms == result_attrs == []

    visit_enter.commit_terms(assignments, specs, table_id, result_terms, result_attrs)

    assert "orders" not in _by_name(d.fetch_all_tables_without_term(world.prefix))
    assert {row["name"] for row in store().query_read(persisted_terms)} == set(
        term_names
    )
    expected_attrs = [spec.display_name for spec in specs.values()]
    assert {row["name"] for row in store().query_read(persisted_attrs)} == set(
        expected_attrs
    )
    assert result_terms == term_names
    assert result_attrs == expected_attrs


def test_table_term_writes_retry_a_deadlock(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.dal.terms import fetch_terms_and_attributes_for_table
    from auto_ontology.semantic import visit_enter
    from auto_ontology.semantic.models import (
        ColumnAttributeSpec,
        TermAttributeAssignment,
        TermProposal,
    )

    first_allocated = Barrier(2, timeout=10)
    started: set[str] = set()
    allocate = visit_enter.upsert_table_term

    def overlap_allocations(name, description, table_id, **kwargs):
        result = allocate(name, description, table_id, **kwargs)
        if table_id not in started:
            started.add(table_id)
            first_allocated.wait()
        return result

    monkeypatch.setattr(visit_enter, "upsert_table_term", overlap_allocations)

    def compile_terms(
        table_id: str, term_labels: tuple[str, str], columns: tuple[str, str]
    ) -> None:
        specs = {
            column: ColumnAttributeSpec(
                source_column=column,
                name=column,
                display_name=f"{world.prefix}-{column}",
                datatype="text",
            )
            for column in columns
        }
        terms = [
            TermProposal(
                name=f"{world.prefix}-{label}",
                attributes=[
                    TermAttributeAssignment(
                        source_column=column, display_name=specs[column].display_name
                    )
                ],
            )
            for label, column in zip(term_labels, columns, strict=True)
        ]
        term_names: list[str] = []
        attr_names: list[str] = []
        visit_enter.commit_terms(
            [(term, term.attributes) for term in terms],
            specs,
            table_id,
            term_names,
            attr_names,
        )
        stored_terms, stored_attrs = fetch_terms_and_attributes_for_table(table_id)
        assert len(term_names) == 2
        assert set(term_names) == {term["name"] for term in stored_terms}
        assert attr_names == [specs[column].display_name for column in columns]
        assert set(attr_names) == {attr["name"] for attr in stored_attrs}

    with ThreadPoolExecutor(max_workers=2) as pool:
        orders = pool.submit(
            compile_terms, world.tables["orders"], ("a", "b"), ("order_id", "total")
        )
        customers = pool.submit(
            compile_terms,
            world.tables["customers"],
            ("b", "a"),
            ("customer_id", "name"),
        )
        orders.result(timeout=15)
        customers.result(timeout=15)


@pytest.mark.parametrize(
    "has_second_target", [False, True], ids=["single-target", "two-targets"]
)
def test_fk_stages_wait_for_a_declared_target_that_rolled_back(
    world: World, monkeypatch: pytest.MonkeyPatch, has_second_target: bool
) -> None:
    from auto_ontology.dal.attributes import (
        find_column_attribute_by_column_id,
        find_unlinked_fk_columns,
        merge_column_attribute,
    )
    from auto_ontology.dal.session import write_transaction
    from auto_ontology.dal.terms import upsert_table_term
    from auto_ontology.semantic import semantic_fk, unmatched_fks

    def write_attributes(table: str, *columns: str) -> None:
        table_id = world.tables[table]
        term_name = f"{world.prefix}-{table}"
        assert upsert_table_term(term_name, "", table_id) is not None
        for column in columns:
            assert (
                merge_column_attribute(
                    term_name=term_name,
                    table_id=table_id,
                    source_column=column,
                    attr_name=f"{world.prefix}-{column}",
                    datatype="text",
                )
                is not None
            )

    source = world.columns["orders.customer_id"]
    backup = world.column("orders", "backup_customer_id", 4)
    target = world.columns["customers.customer_id"]
    _link(s.column__foreign_key, source_column_id=backup, target_column_id=target)
    if has_second_target:
        _link(
            s.column__foreign_key,
            source_column_id=source,
            target_column_id=world.columns["tags.tag_id"],
        )
    write_attributes("orders", "order_id", "total")
    write_attributes("tags", "tag_id")
    substitute = find_column_attribute_by_column_id(world.columns["tags.tag_id"])
    assert substitute is not None

    with pytest.raises(RuntimeError, match="later write failed"), write_transaction():
        write_attributes("customers", "customer_id")
        raise RuntimeError("later write failed")
    assert find_column_attribute_by_column_id(target) is None

    monkeypatch.setattr(semantic_fk, "_build_retriever", lambda _db: object())
    monkeypatch.setattr(semantic_fk, "is_flag_enabled", lambda _key: False)
    monkeypatch.setattr(
        semantic_fk,
        "_resolve_via_vdb",
        lambda col, *_: substitute if col["id"] == source else None,
    )
    monkeypatch.setattr(unmatched_fks, "is_flag_enabled", lambda _key: False)
    failed_ids = frozenset({world.tables["customers"]})
    d.set_pending_fk_checks({source, backup}, {source})
    semantic_fk.resolve_semantic_fks(world.prefix, excluded_table_ids=failed_ids)
    unmatched_fks.attach_unmatched_fk_columns(
        world.prefix, excluded_table_ids=failed_ids
    )

    # Defer the entire source even with a healthy second target or an inferred
    # substitute. The backup must also stay eligible through unmatched attachment.
    assert {source, backup} <= {
        row["id"] for row in find_unlinked_fk_columns(world.prefix)
    }
    # Neither was looked at, so the check pending from before still is.
    assert _pending_checks(world) == {"orders.customer_id"}
    healthy_fk = select(s.column__semantic_fk.c.attribute_id).where(
        s.column__semantic_fk.c.column_id == world.columns["order_tag.tag_id"]
    )
    assert [row["attribute_id"] for row in store().query_read(healthy_fk)] == [
        substitute
    ]

    with write_transaction():
        write_attributes("customers", "customer_id", "name")
    recovered = find_column_attribute_by_column_id(target)
    assert recovered is not None
    expected_edges = {(source, recovered), (backup, recovered)}
    if has_second_target:
        expected_edges.add((source, substitute))
    assert semantic_fk.resolve_semantic_fks(world.prefix) == len(expected_edges)
    edges = select(
        s.column__semantic_fk.c.column_id, s.column__semantic_fk.c.attribute_id
    ).where(s.column__semantic_fk.c.column_id.in_([source, backup]))
    assert {
        (row["column_id"], row["attribute_id"]) for row in store().query_read(edges)
    } == expected_edges
    assert _pending_checks(world) == set()


def test_columns_whose_count_could_not_run_are_linked_by_a_later_compile(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whole compiles over a source too slow to count, then one that answers.

    ``transfers`` is a junction: with both of its columns deferred it has no
    Term, so the stages after FK resolution have to pass over it, and the next
    compile runs its table step again. The model names its keys only the first
    time, and later calls one the table's own key; they must not become ordinary
    attributes for that.
    """
    from auto_ontology.dal.attributes import (
        find_column_attribute_by_column_id,
        find_unlinked_fk_columns,
        merge_column_attribute,
    )
    from auto_ontology.dal.terms import upsert_table_term
    from auto_ontology.semantic import attribute_descriptions, bridge_tables
    from auto_ontology.semantic import compile as compile_mod
    from auto_ontology.semantic import (
        fk_suggester,
        pipeline,
        semantic_fk,
        unmatched_fks,
        visit_enter,
    )
    from auto_ontology.semantic.models import (
        FkAndPkResult,
        PotentialFkSuggestion,
        TableTermsResult,
        TermAttributeAssignment,
        TermProposal,
    )

    def build(name: str) -> World:
        w = World(f"{world.prefix}-{name}")
        # Stored values that cannot be compared: only a count over the full
        # columns can confirm the link.
        w.table("accounts")
        w.column(
            "accounts",
            "account_id",
            is_unique=True,
            distinct_values=json.dumps(list(range(1, 21))),
        )
        w.table("payments")
        w.column("payments", "amount")
        w.column("payments", "account_id", 2, distinct_values="[1000, 1003]")
        w.table("transfers")
        w.column("transfers", "from_account_id")
        w.column("transfers", "to_account_id", 2)
        for table, column in (("accounts", "account_id"), ("payments", "amount")):
            term = f"{w.prefix}-{table}"
            assert upsert_table_term(term, "", w.tables[table]) is not None
            assert merge_column_attribute(
                term_name=term,
                table_id=w.tables[table],
                source_column=column,
                attr_name=f"{w.prefix}-{column}",
                datatype="integer",
            )
        return w

    def unlinked(w: World) -> set[str]:
        return {row["id"] for row in find_unlinked_fk_columns(w.prefix)}

    down, other = build("down"), build("other")
    keys = {
        w.prefix: find_column_attribute_by_column_id(w.columns["accounts.account_id"])
        for w in (down, other)
    }
    source = MagicMock(dialect="postgres", supports_statement_timeout=False)
    source.qualify.side_effect = lambda _schema, table: f'"{table}"'
    count = MagicMock(side_effect=TimeoutError("statement timeout"))

    def execute(sql: str) -> pd.DataFrame:
        if "duplicate_key" in sql:
            return pd.DataFrame()
        if "joined_rows" in sql:
            return pd.DataFrame([[2, 2, 2]])
        if "COUNT(*)" in sql:
            return count()
        return pd.DataFrame({"v": [1000, 1003] if "DISTINCT" in sql else [1]})

    source.execute.side_effect = execute

    monkeypatch.setattr(compile_mod, "load_domain_summary", lambda _db: None)
    monkeypatch.setattr(pipeline, "load_domain_summary", lambda _db: None)
    monkeypatch.setattr(compile_mod, "build_semantic_embedder", lambda _db: None)
    monkeypatch.setattr(compile_mod, "resolve_extension_tables", lambda *_a: 0)
    monkeypatch.setattr(
        compile_mod, "is_flag_enabled", lambda key: key != "term_families_enabled"
    )
    for module in (pipeline, semantic_fk):
        monkeypatch.setattr(
            module,
            "is_flag_enabled",
            lambda key: key == "semantic_fk_validation_enabled",
        )
    for module in (visit_enter, semantic_fk):
        monkeypatch.setattr(module, "_resolve_connector", lambda _db: source)
    nominate = MagicMock(
        side_effect=[
            FkAndPkResult(
                fk_suggestions=[
                    PotentialFkSuggestion(column_name=name, rationale="an account")
                    for name in ("from_account_id", "to_account_id")
                ]
            ),
            FkAndPkResult(),
            FkAndPkResult(),
            FkAndPkResult(pk_column_names=["from_account_id"]),
        ]
    )
    monkeypatch.setattr(fk_suggester, "get_llm_client", MagicMock())
    monkeypatch.setattr(fk_suggester, "invoke_with_structured_output", nominate)
    monkeypatch.setattr(semantic_fk, "_build_retriever", lambda _db: object())
    monkeypatch.setattr(
        semantic_fk,
        "_vector_hits",
        lambda _col, _retriever, db, **_k: [
            {"metadata": {"id": keys[db], "table_id": "accounts"}}
        ],
    )
    monkeypatch.setattr(
        semantic_fk, "_llm_pick_hit", lambda _col, hits, **_k: hits[0]["metadata"]["id"]
    )
    no_model = MagicMock(side_effect=EnvironmentError("no model configured"))
    monkeypatch.setattr(semantic_fk, "get_llm_client", no_model)
    monkeypatch.setattr(unmatched_fks, "is_flag_enabled", lambda _key: False)
    extract_term = MagicMock(
        side_effect=lambda _table, _ctx, specs, **_k: TableTermsResult(
            terms=[
                TermProposal(
                    name=f"{world.prefix}-Transfer",
                    attributes=[
                        TermAttributeAssignment(
                            source_column=spec.source_column, display_name=spec.name
                        )
                        for spec in specs
                    ],
                )
            ]
        )
    )
    for module in (visit_enter, unmatched_fks):
        monkeypatch.setattr(module, "extract_term", extract_term)
    monkeypatch.setattr(
        attribute_descriptions, "describe_columns", lambda *_a, **_k: {}
    )
    bridge = MagicMock(return_value=None)
    monkeypatch.setattr(bridge_tables, "_generate_bridge_sql_attribute", bridge)

    pending = {
        down.columns[name]
        for name in (
            "payments.account_id",
            "transfers.from_account_id",
            "transfers.to_account_id",
        )
    }
    untouched = unlinked(other)
    try:
        # A source that is always too slow defers its columns every time.
        for _ in range(2):
            compile_mod.run_semantic_compilation(down.prefix)
            assert unlinked(down) == pending
        # A compile that cannot search for a target does not use the retry up.
        with monkeypatch.context() as offline:
            offline.setattr(semantic_fk, "_build_retriever", lambda _db: None)
            compile_mod.run_semantic_compilation(down.prefix)
        assert unlinked(down) == pending
        extract_term.assert_not_called()
        bridge.assert_not_called()
        assert "transfers" in _by_name(d.fetch_all_tables_without_term(down.prefix))
        assert unlinked(other) == untouched

        count.side_effect = None
        count.return_value = pd.DataFrame({"total": [100], "matched": [100]})
        compile_mod.run_semantic_compilation(down.prefix)

        assert nominate.call_count == 4
        assert unlinked(down) == set()
        edges = select(
            s.column__semantic_fk.c.column_id, s.column__semantic_fk.c.attribute_id
        ).where(s.column__semantic_fk.c.column_id.in_(pending))
        assert {
            (row["column_id"], row["attribute_id"]) for row in store().query_read(edges)
        } == {(column, keys[down.prefix]) for column in pending}
        # With its keys linked, the junction is found as a bridge table.
        assert [call.args[0]["table_name"] for call in bridge.call_args_list] == [
            "transfers"
        ]
        assert unlinked(other) == untouched
    finally:
        store().query_write(
            s.catalog_database.delete().where(
                s.catalog_database.c.name.in_([down.prefix, other.prefix])
            )
        )


@pytest.mark.parametrize("lost_to", ["failure", "reset"])
def test_a_table_of_only_its_own_key_columns_gets_its_term_back(
    world: World, monkeypatch: pytest.MonkeyPatch, lost_to: str
) -> None:
    """Stored key values do not make a column a suspected foreign key.

    ``calendar`` holds nothing but its composite key, whose values are stored
    before its Term is written. A compile that fails in between, or a semantic
    reset later, leaves the values without the Term.
    """
    from auto_ontology.dal import reset
    from auto_ontology.dal.attributes import find_column_attribute_by_column_id
    from auto_ontology.semantic import fk_suggester, pipeline, visit_enter
    from auto_ontology.semantic.models import (
        FkAndPkResult,
        TableTermsResult,
        TermAttributeAssignment,
        TermProposal,
    )

    w = World(f"{world.prefix}-keys")
    w.table("calendar", pk=["year", "month"])
    columns = [w.column("calendar", "year"), w.column("calendar", "month", 2)]
    source = MagicMock(dialect="postgres", supports_statement_timeout=False)
    source.qualify.side_effect = lambda _schema, table: f'"{table}"'
    source.execute.return_value = pd.DataFrame({"v": [1, 2, 3]})
    terms = TableTermsResult(
        terms=[
            TermProposal(
                name=f"{w.prefix}-Month",
                attributes=[
                    TermAttributeAssignment(
                        source_column=name, display_name=f"{w.prefix}-{name}"
                    )
                    for name in ("year", "month")
                ],
            )
        ]
    )
    first = RuntimeError("model unavailable") if lost_to == "failure" else terms
    monkeypatch.setattr(pipeline, "load_domain_summary", lambda _db: None)
    monkeypatch.setattr(
        pipeline, "is_flag_enabled", lambda key: key == "semantic_fk_validation_enabled"
    )
    monkeypatch.setattr(visit_enter, "_resolve_connector", lambda _db: source)
    monkeypatch.setattr(
        visit_enter, "extract_term", MagicMock(side_effect=[first, terms])
    )
    monkeypatch.setattr(fk_suggester, "get_llm_client", MagicMock())
    monkeypatch.setattr(
        fk_suggester, "invoke_with_structured_output", lambda *_a, **_k: FkAndPkResult()
    )
    monkeypatch.setattr(reset, "_delete_semantic_vectors", lambda _db: 0)

    try:
        if lost_to == "failure":
            with pytest.raises(pipeline.TableCompilationError):
                pipeline.compile_semantic_layer(w.prefix)
        else:
            pipeline.compile_semantic_layer(w.prefix)
            reset.delete_semantic_layer(w.prefix)
        stored = select(s.catalog_column.c.distinct_values).where(
            s.catalog_column.c.id.in_(columns)
        )
        assert all(row["distinct_values"] for row in store().query_read(stored))
        assert "calendar" in _by_name(d.fetch_all_tables_without_term(w.prefix))

        pipeline.compile_semantic_layer(w.prefix)

        assert d.fetch_all_tables_without_term(w.prefix) == []
        assert all(find_column_attribute_by_column_id(column) for column in columns)
    finally:
        store().query_write(
            s.catalog_database.delete().where(s.catalog_database.c.id == w.db)
        )


def test_table_keys_include_termed_tables_and_scope_to_one_database(
    world: World,
) -> None:
    """Every table's key, compiled or not, and only from the database asked for."""
    _add(s.catalog_table, schema_id=world.schema, name="ledger", pk=["entry_id"])
    _link(
        s.table__term,
        table_id=world.tables["orders"],
        term_id=world.term("Order"),
    )
    other_db = _add(s.catalog_database, name=f"{world.prefix}-other")
    other_schema = _add(s.catalog_schema, database_id=other_db, name="shop")
    _add(s.catalog_table, schema_id=other_schema, name="elsewhere", pk=["id"])
    try:
        rows = d.fetch_table_keys(world.prefix)

        by_name = {row["name"]: row for row in rows}
        assert set(by_name) == {"customers", "orders", "order_tag", "tags", "ledger"}
        assert by_name["ledger"]["pk"] == ["entry_id"]
        assert by_name["ledger"]["schema_name"] == "shop"
    finally:
        store().query_write(
            s.catalog_database.delete().where(s.catalog_database.c.id == other_db)
        )


def test_tables_without_term_scopes_to_one_database(world) -> None:
    """Unscoped means every database, not the default one.

    Several databases share a store, and each compile pass tags its embeddings
    with a database name — so an unscoped pass would file one database's tables
    under another's.
    """
    # The second database is created here rather than assumed. The fixture
    # builds exactly one, so comparing against whatever else happens to be in
    # the store passes only on a dirty database and fails on a clean one.
    other_db = _add(s.catalog_database, name=f"{world.prefix}-other")
    other_schema = _add(s.catalog_schema, database_id=other_db, name="shop")
    _add(s.catalog_table, schema_id=other_schema, name="elsewhere")
    try:
        scoped = d.fetch_all_tables_without_term(world.prefix)
        everything = d.fetch_all_tables_without_term()

        scoped_names = {r["name"] for r in scoped}
        all_names = {r["name"] for r in everything}
        assert scoped_names <= all_names
        assert "elsewhere" in all_names, "unscoped must reach the other database"
        assert "elsewhere" not in scoped_names, "scoped must not leak across databases"
        assert len(everything) > len(scoped)
    finally:
        store().query_write(
            s.catalog_database.delete().where(s.catalog_database.c.id == other_db)
        )


def test_tables_without_term_reads_the_tables_own_description(world) -> None:
    """No Term means no Term description to fall back to, by construction."""
    rows = _by_name(d.fetch_all_tables_without_term(world.prefix))
    assert rows["customers"]["description"] == "People who buy"
    assert rows["orders"]["description"] is None


# --------------------------------------------------------------------------
# fetch_columns_for_table
# --------------------------------------------------------------------------


def test_columns_for_table_returns_every_column_by_default(world) -> None:
    table = d.fetch_columns_for_table(world.tables["orders"])
    assert table["table_name"] == "orders"
    assert table["schema_name"] == "shop"
    assert table["database_name"] == world.prefix
    assert [c["column_name"] for c in table["columns"]] == [
        "order_id",
        "customer_id",
        "total",
    ]


def test_columns_for_table_pages_in_ordinal_order(world) -> None:
    first = d.fetch_columns_for_table(world.tables["orders"], limit=2)
    second = d.fetch_columns_for_table(world.tables["orders"], skip=2, limit=2)
    assert [c["column_name"] for c in first["columns"]] == ["order_id", "customer_id"]
    assert [c["column_name"] for c in second["columns"]] == ["total"]


def test_a_page_past_the_end_is_not_a_missing_table(world) -> None:
    """The distinction the two-query split exists to preserve.

    A single join with OFFSET would return no rows here, and the caller would
    read "page 3 of a 2-page table" as "no such table".
    """
    table = d.fetch_columns_for_table(world.tables["orders"], skip=99)
    assert table is not None
    assert table["table_name"] == "orders"
    assert table["columns"] == []


def test_columns_for_table_returns_none_for_a_missing_table() -> None:
    assert d.fetch_columns_for_table("no-such-table") is None


def test_columns_for_table_uses_the_description_fallback(world) -> None:
    attribute = world.attribute("order-total", "money, in cents")
    _link(
        s.column__has_attribute,
        column_id=world.columns["orders.total"],
        attribute_id=attribute,
    )
    columns = {
        c["column_name"]: c
        for c in d.fetch_columns_for_table(world.tables["orders"])["columns"]
    }
    assert columns["total"]["description"] == "money, in cents"
    assert columns["order_id"]["description"] is None


def test_columns_for_table_parses_sample_values(world) -> None:
    """Stored as a JSON string; callers expect a list."""
    store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.id == world.columns["orders.total"])
        .values(sample_values='["1", "2"]')
    )
    columns = {
        c["column_name"]: c
        for c in d.fetch_columns_for_table(world.tables["orders"])["columns"]
    }
    assert columns["total"]["sample_values"] == ["1", "2"]


def test_columns_for_table_carries_each_columns_tags(world) -> None:
    """Read for the whole page at once, so an untagged column is an empty list."""
    tag = _add(s.tag, name=f"{world.prefix}-pii")
    _link(s.tag_target, tag_id=tag, column_id=world.columns["orders.total"])

    columns = {
        c["column_name"]: c
        for c in d.fetch_columns_for_table(world.tables["orders"])["columns"]
    }
    assert [t["name"] for t in columns["total"]["tags"]] == [f"{world.prefix}-pii"]
    assert columns["order_id"]["tags"] == []


# --------------------------------------------------------------------------
# fetch_tables_by_ids
# --------------------------------------------------------------------------


def test_tables_by_ids_nests_column_summaries(world) -> None:
    store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.id == world.columns["orders.order_id"])
        .values(is_nullable=False)
    )
    store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.id == world.columns["orders.customer_id"])
        .values(is_nullable=True)
    )
    customer_ref = world.attribute("customer-ref")
    _link(
        s.column__semantic_fk,
        column_id=world.columns["orders.customer_id"],
        attribute_id=customer_ref,
    )
    _link(
        s.column__has_attribute,
        column_id=world.columns["customers.customer_id"],
        attribute_id=customer_ref,
    )
    rows = {
        r["name"]: r
        for r in d.fetch_tables_by_ids(
            [world.tables["orders"], world.tables["customers"]]
        )
    }
    assert set(rows) == {"orders", "customers"}
    assert rows["orders"]["label"] == "Table"
    assert [c["name"] for c in rows["orders"]["columns"]] == [
        "order_id",
        "customer_id",
        "total",
    ]
    columns = {column["name"]: column for column in rows["orders"]["columns"]}
    assert columns["order_id"]["is_nullable"] is False
    assert columns["customer_id"]["is_nullable"] is True
    assert columns["total"]["is_nullable"] is None
    assert columns["order_id"]["semantic_fk"] is None
    assert columns["customer_id"]["semantic_fk"] == "shop.customers.customer_id"
    assert columns["total"]["semantic_fk"] is None


def test_tables_by_ids_describes_a_column_by_its_own_text_then_its_attribute(
    world,
) -> None:
    """Both certified: own text first, a repeat of it left out."""
    store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.id == world.columns["orders.total"])
        .values(description="Order total", description_certified=True)
    )
    total = world.attribute("total", "What the order cost, in cents.")
    _link(
        s.column__has_attribute,
        column_id=world.columns["orders.total"],
        attribute_id=total,
    )
    order_id = world.attribute("order-id", "order id")
    _link(
        s.column__has_attribute,
        column_id=world.columns["orders.order_id"],
        attribute_id=order_id,
    )
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id.in_([total, order_id]))
        .values(certified=True)
    )
    store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.id == world.columns["orders.order_id"])
        .values(description="Order ID", description_certified=True)
    )
    row = d.fetch_tables_by_ids([world.tables["orders"]])[0]
    columns = {column["name"]: column for column in row["columns"]}

    assert columns["total"]["description"] == (
        "Order total. What the order cost, in cents."
    )
    assert columns["order_id"]["description"] == "Order ID."
    assert columns["customer_id"]["description"] is None


def test_tables_by_ids_is_empty_for_an_empty_list() -> None:
    assert d.fetch_tables_by_ids([]) == []


def test_tables_by_ids_drops_a_table_with_no_columns(world) -> None:
    """The column join is inner, deliberately.

    Not fixed here: a column-less table in the catalog is a symptom worth seeing
    where it originates, not something to paper over in a read.
    """
    empty = world.table("empty_table")
    assert d.fetch_tables_by_ids([empty]) == []


def test_tables_by_ids_normalises_absent_strings_to_empty(world) -> None:
    """Callers concatenate these into prompts; None would render as "None"."""
    row = d.fetch_tables_by_ids([world.tables["orders"]])[0]
    assert row["description"] == ""


@pytest.mark.parametrize(
    ("stored", "read"),
    [
        (None, None),
        ("[]", []),
        ("[null]", None),
        ("[null, null]", None),
        ("[ ]", None),
        ('["open", "closed"]', ["open", "closed"]),
        ('[null, "open"]', ["open"]),
    ],
)
def test_tables_by_ids_reads_an_empty_list_only_for_the_empty_column_mark(
    world, stored: str | None, read: list | None
) -> None:
    """An empty list is a claim that every row is NULL; only the mark makes it.

    A stored list of JSON nulls decodes to ``[]`` too, but no count proved it.
    """
    store().query_write(
        update(s.catalog_column)
        .where(s.catalog_column.c.id == world.columns["orders.total"])
        .values(sample_values=stored)
    )

    row = d.fetch_tables_by_ids([world.tables["orders"]])[0]
    columns = {column["name"]: column for column in row["columns"]}

    assert columns["total"]["sample_values"] == read


# --------------------------------------------------------------------------
# fetch_table_context
# --------------------------------------------------------------------------


def test_table_context_marks_linked_and_unchecked_foreign_keys(world: World) -> None:
    """Not a column that merely has stored key values, as a table's own key does."""
    d.store_column_distinct_values(world.tables["orders"], {"order_id": [1, 2]})
    customer_id = world.columns["orders.customer_id"]
    d.set_pending_fk_checks({customer_id}, {customer_id})
    _link(
        s.column__semantic_fk,
        column_id=world.columns["orders.total"],
        attribute_id=world.attribute("total"),
    )

    columns = d.fetch_table_context(world.tables["orders"])["columns"]

    assert {c["name"]: c["is_suspected_foreign_key"] for c in columns} == {
        "order_id": False,
        "customer_id": True,
        "total": True,
    }


def _pending_checks(world: World) -> set[str]:
    rows = store().query_read(
        select(s.catalog_column.c.id).where(s.catalog_column.c.fk_check_pending)
    )
    pending = {row["id"] for row in rows}
    return {name for name, column in world.columns.items() if column in pending}


def test_only_the_columns_looked_at_change_their_pending_flag(world: World) -> None:
    customer, order, tag = (
        world.columns[name]
        for name in ("orders.customer_id", "order_tag.order_id", "order_tag.tag_id")
    )

    d.set_pending_fk_checks({customer, order, tag}, {customer, tag})
    assert _pending_checks(world) == {"orders.customer_id", "order_tag.tag_id"}

    d.set_pending_fk_checks({order, tag}, {order})
    assert _pending_checks(world) == {"orders.customer_id", "order_tag.order_id"}

    d.set_pending_fk_checks(set(), set())
    assert _pending_checks(world) == {"orders.customer_id", "order_tag.order_id"}


def test_table_context_returns_columns_and_outgoing_fks(world) -> None:
    context = d.fetch_table_context(world.tables["orders"])
    assert [c["name"] for c in context["columns"]] == [
        "order_id",
        "customer_id",
        "total",
    ]
    assert context["fks"] == [
        {
            "source_column": "customer_id",
            "target_column": "customer_id",
            "target_table": "customers",
            "target_table_id": world.tables["customers"],
        }
    ]


def test_table_context_fks_are_outgoing_only(world) -> None:
    """`customers` is *pointed at* by orders, and has no FKs of its own.

    Reversing the direction would look correct on any self-referential table
    and wrong everywhere else, so it is worth one explicit assertion.
    """
    assert d.fetch_table_context(world.tables["customers"])["fks"] == []


def test_table_context_of_a_missing_table_is_empty_not_an_error() -> None:
    assert d.fetch_table_context("no-such-table") == {"columns": [], "fks": []}


def test_table_context_keeps_the_columns_own_description_apart(world) -> None:
    world.table("notes")
    world.column("notes", "body")
    attr = world.attribute("body", description="Borrowed")
    _link(
        s.column__has_attribute,
        column_id=world.columns["notes.body"],
        attribute_id=attr,
    )

    (column,) = d.fetch_table_context(world.tables["notes"])["columns"]

    assert column["description"] == "Borrowed"
    assert column["own_description"] is None


# --------------------------------------------------------------------------
# store_column_descriptions
# --------------------------------------------------------------------------


def test_column_descriptions_fill_only_missing_or_name_only_ones(world) -> None:
    world.table("ledger")
    world.column("ledger", "blank", 1)
    world.column("ledger", "echo", 2, description="ECHO")
    world.column("ledger", "real", 3, description="Curated")

    written = d.store_column_descriptions(
        world.tables["ledger"],
        {"blank": "Filled", "echo": "Replaced", "real": "Overwritten"},
    )

    assert sorted(written) == sorted(
        [world.columns["ledger.blank"], world.columns["ledger.echo"]]
    )
    rows = store().query_read(
        select(s.catalog_column.c.name, s.catalog_column.c.description).where(
            s.catalog_column.c.table_id == world.tables["ledger"]
        )
    )
    assert {r["name"]: r["description"] for r in rows} == {
        "blank": "Filled",
        "echo": "Replaced",
        "real": "Curated",
    }


def test_column_descriptions_never_replace_a_certified_one(world: World) -> None:
    world.table("ledger")
    world.column("ledger", "blank", 1)
    world.column("ledger", "echo", 2, description="ECHO")
    store().query_write(
        update(s.catalog_column)
        .where(s.catalog_column.c.table_id == world.tables["ledger"])
        .values(description_certified=True)
    )

    written = d.store_column_descriptions(
        world.tables["ledger"], {"blank": "Filled", "echo": "Replaced"}
    )

    assert written == []
    rows = store().query_read(
        select(
            s.catalog_column.c.name,
            s.catalog_column.c.description,
            s.catalog_column.c.description_certified,
        ).where(s.catalog_column.c.table_id == world.tables["ledger"])
    )
    assert {
        r["name"]: (r["description"], r["description_certified"]) for r in rows
    } == {"blank": (None, True), "echo": ("ECHO", True)}


# --------------------------------------------------------------------------
# replace_column_descriptions
# --------------------------------------------------------------------------


def test_descriptions_are_replaced_only_while_unchanged(world: World) -> None:
    world.table("ledger")
    world.column("ledger", "kind", 1, description="Kind. Possible values: A, B.")
    world.column("ledger", "edited", 2, description="Edited since it was read")
    world.column(
        "ledger",
        "certified",
        3,
        description="Certified. Possible values: X.",
        description_certified=True,
    )

    written = d.replace_column_descriptions(
        world.tables["ledger"],
        {
            "kind": ("Kind. Possible values: A, B.", "Kind."),
            "edited": ("As it was read", "Stale"),
            "certified": ("Certified. Possible values: X.", "Certified."),
        },
    )

    assert sorted(written) == ["certified", "kind"]
    rows = store().query_read(
        select(
            s.catalog_column.c.name,
            s.catalog_column.c.description,
            s.catalog_column.c.description_certified,
        ).where(s.catalog_column.c.table_id == world.tables["ledger"])
    )
    assert {
        r["name"]: (r["description"], r["description_certified"]) for r in rows
    } == {
        "kind": ("Kind.", False),
        "edited": ("Edited since it was read", False),
        "certified": ("Certified.", True),
    }


# --------------------------------------------------------------------------
# fetch_tables_and_columns_by_node_ids
# --------------------------------------------------------------------------


def test_a_table_id_pulls_in_all_of_its_columns(world) -> None:
    tables, columns, database = d.fetch_tables_and_columns_by_node_ids(
        [world.tables["orders"]]
    )
    assert list(tables["table_name"]) == ["orders"]
    assert sorted(columns["column_name"]) == ["customer_id", "order_id", "total"]
    assert database == world.prefix


def test_a_column_id_pulls_in_only_itself(world) -> None:
    tables, columns, database = d.fetch_tables_and_columns_by_node_ids(
        [world.columns["orders.total"]]
    )
    assert tables.empty
    assert list(columns["column_name"]) == ["total"]
    # The database name still resolves, from the column frame.
    assert database == world.prefix


def test_no_ids_yields_empty_frames_and_no_database() -> None:
    tables, columns, database = d.fetch_tables_and_columns_by_node_ids([])
    assert tables.empty and columns.empty
    assert database == ""


def test_node_ids_uses_the_fallback_for_columns_but_not_tables(world) -> None:
    """Asymmetric, deliberately.

    These frames feed embeddings. Widening what gets embedded — by applying the
    table fallback here too — would shift retrieval results with no test
    anywhere failing.
    """
    table__term = world.term("Order", "a purchase")
    _link(s.table__term, table_id=world.tables["orders"], term_id=table__term)
    attribute = world.attribute("order-total", "money, in cents")
    _link(
        s.column__has_attribute,
        column_id=world.columns["orders.total"],
        attribute_id=attribute,
    )

    tables, columns, _ = d.fetch_tables_and_columns_by_node_ids(
        [world.tables["orders"]]
    )
    assert tables.iloc[0]["description"] is None
    by_name = columns.set_index("column_name")["description"].to_dict()
    assert by_name["total"] == "money, in cents"


# --------------------------------------------------------------------------
# fetch_bridge_table_candidates
# --------------------------------------------------------------------------


def test_mark_table_as_junction_is_idempotent_and_promote_only(world) -> None:
    table_id = world.tables["order_tag"]
    before = store().query_read(
        select(s.catalog_table.c.is_junction_table).where(
            s.catalog_table.c.id == table_id
        )
    )
    assert before[0]["is_junction_table"] is False

    d.mark_table_as_junction(table_id)
    d.mark_table_as_junction(table_id)

    after = store().query_read(
        select(s.catalog_table.c.is_junction_table).where(
            s.catalog_table.c.id == table_id
        )
    )
    assert after[0]["is_junction_table"] is True


def test_a_pure_junction_table_is_a_candidate(world) -> None:
    rows = d.fetch_bridge_table_candidates(world.prefix)
    assert [r["table_name"] for r in rows] == ["order_tag"]

    pairs = sorted(rows[0]["fk_pairs"], key=lambda p: p["source_column"])
    assert pairs == [
        {
            "source_column": "order_id",
            "target_table": "orders",
            "target_schema": "shop",
            "target_column": "order_id",
            "target_table_id": world.tables["orders"],
        },
        {
            "source_column": "tag_id",
            "target_table": "tags",
            "target_schema": "shop",
            "target_column": "tag_id",
            "target_table_id": world.tables["tags"],
        },
    ]


def test_one_non_fk_column_disqualifies_the_table(world) -> None:
    """Exactly what rules out Pagila's `film_actor`: a `last_update` column."""
    world.column("order_tag", "last_update", 3)
    assert d.fetch_bridge_table_candidates(world.prefix) == []


def test_an_existing_attribute_disqualifies_the_table(world) -> None:
    """A column already carrying meaning is not raw join plumbing."""
    attribute = world.attribute("tag-ref")
    _link(
        s.column__has_attribute,
        column_id=world.columns["order_tag.tag_id"],
        attribute_id=attribute,
    )
    assert d.fetch_bridge_table_candidates(world.prefix) == []


def test_an_existing_bridge_disqualifies_the_table(world) -> None:
    """Without this the suggester re-proposes a bridge it already created."""
    query = _add(s.sql_query, sql_full_query=f"SELECT 2 -- {world.prefix}")
    _link(s.sql_query__table, sql_query_id=query, table_id=world.tables["order_tag"])
    attribute = _add(
        s.sql_attribute,
        name=f"{world.prefix}-bridge",
        source=SQL_ATTR_SOURCE_BRIDGE,
    )
    _link(s.sql_attribute__sql, attribute_id=attribute, sql_query_id=query)

    assert d.fetch_bridge_table_candidates(world.prefix) == []

    store().query_write(s.sql_query.delete().where(s.sql_query.c.id == query))


def test_a_bridge_from_some_other_source_does_not_disqualify(world) -> None:
    """The source filter is load-bearing; any SqlAttribute would over-exclude."""
    query = _add(s.sql_query, sql_full_query=f"SELECT 3 -- {world.prefix}")
    _link(s.sql_query__table, sql_query_id=query, table_id=world.tables["order_tag"])
    attribute = _add(
        s.sql_attribute, name=f"{world.prefix}-manual", source=SQL_ATTR_SOURCE_MANUAL
    )
    _link(s.sql_attribute__sql, attribute_id=attribute, sql_query_id=query)

    assert [r["table_name"] for r in d.fetch_bridge_table_candidates(world.prefix)] == [
        "order_tag"
    ]

    store().query_write(s.sql_query.delete().where(s.sql_query.c.id == query))


def test_a_semantic_fk_counts_as_a_foreign_key(world) -> None:
    """SEMANTIC_FK stands in for a constraint the source database never declared.

    Its direction is the subtle part: the column points at a ColumnAttribute
    that some *other* column owns, and that other column is the join target.
    Read backwards, every bridge would point at itself — which this asserts is
    not what happens.
    """
    world.table("order_note", table_type="base table")
    world.column("order_note", "order_ref", 1)
    world.column("order_note", "tag_ref", 2)

    _link(
        s.column__foreign_key,
        source_column_id=world.columns["order_note.order_ref"],
        target_column_id=world.columns["orders.order_id"],
    )
    # No real constraint for tag_ref -- only a semantic one, owned by tags.tag_id.
    attribute = world.attribute("tag-identity")
    _link(
        s.column__has_attribute,
        column_id=world.columns["tags.tag_id"],
        attribute_id=attribute,
    )
    _link(
        s.column__semantic_fk,
        column_id=world.columns["order_note.tag_ref"],
        attribute_id=attribute,
    )

    rows = {r["table_name"]: r for r in d.fetch_bridge_table_candidates(world.prefix)}
    assert "order_note" in rows
    semantic = next(
        p for p in rows["order_note"]["fk_pairs"] if p["source_column"] == "tag_ref"
    )
    assert semantic["target_table"] == "tags"
    assert semantic["target_column"] == "tag_id"


def test_a_self_referential_bridge_is_allowed(world) -> None:
    """`also_buy(product_id, also_buy_product_id)` — both ends the same table."""
    world.table("also_order", table_type="base table")
    world.column("also_order", "order_id", 1)
    world.column("also_order", "also_order_id", 2)
    for column in ("order_id", "also_order_id"):
        _link(
            s.column__foreign_key,
            source_column_id=world.columns[f"also_order.{column}"],
            target_column_id=world.columns["orders.order_id"],
        )

    rows = {r["table_name"]: r for r in d.fetch_bridge_table_candidates(world.prefix)}
    assert "also_order" in rows
    assert {p["target_table"] for p in rows["also_order"]["fk_pairs"]} == {"orders"}
    assert len(rows["also_order"]["fk_pairs"]) == 2


def test_a_single_column_table_is_not_a_bridge(world) -> None:
    """`tags` is all-FK-free but more to the point has one column."""
    world.table("solo", table_type="base table")
    world.column("solo", "order_id", 1)
    _link(
        s.column__foreign_key,
        source_column_id=world.columns["solo.order_id"],
        target_column_id=world.columns["orders.order_id"],
    )
    names = [r["table_name"] for r in d.fetch_bridge_table_candidates(world.prefix)]
    assert "solo" not in names


def test_an_fk_pointing_outside_the_catalog_disqualifies(world) -> None:
    """The second of the two size checks, and the reason both exist.

    A column with a `column__foreign_key` row whose target column is gone passes
    "every column has an outgoing edge" and fails "every edge lands somewhere".
    Here the target column is deleted after the fact, which is what a partial
    ingest leaves behind.
    """
    orphan = world.column("tags", "external_id", 2)
    world.table("tag_link", table_type="base table")
    world.column("tag_link", "tag_id", 1)
    world.column("tag_link", "other_id", 2)
    _link(
        s.column__foreign_key,
        source_column_id=world.columns["tag_link.tag_id"],
        target_column_id=world.columns["tags.tag_id"],
    )
    _link(
        s.column__foreign_key,
        source_column_id=world.columns["tag_link.other_id"],
        target_column_id=orphan,
    )
    assert "tag_link" in [
        r["table_name"] for r in d.fetch_bridge_table_candidates(world.prefix)
    ]

    # The FK row cascades away with its target, leaving other_id unresolvable.
    store().query_write(
        s.catalog_column.delete().where(s.catalog_column.c.id == orphan)
    )
    assert "tag_link" not in [
        r["table_name"] for r in d.fetch_bridge_table_candidates(world.prefix)
    ]


# --------------------------------------------------------------------------
# Certification of the description a table or column shows
# --------------------------------------------------------------------------


def _shown(world: World, table: str) -> dict:
    [found] = d.fetch_tables_by_ids([world.tables[table]])
    return found


def _certify(table, row_id: str, **values) -> None:
    store().query_write(update(table).where(table.c.id == row_id).values(**values))


def test_a_tables_certification_is_its_own_when_it_has_a_description(
    world: World,
) -> None:
    _certify(s.catalog_table, world.tables["customers"], description_certified=True)

    assert _shown(world, "customers")["description_certified"] is True


def test_a_table_showing_its_terms_description_reports_the_terms_flag(
    world: World,
) -> None:
    """``orders`` has no description, so it shows its Term's: the flag shown
    must be the Term's, not the table's own unrelated one."""
    term = world.term("Order", description="A purchase")
    _link(s.table__term, table_id=world.tables["orders"], term_id=term)
    assert _shown(world, "orders")["description_certified"] is False

    _certify(s.term, term, description_certified=True)

    shown = _shown(world, "orders")
    assert shown["description"] == "A purchase"
    assert shown["description_certified"] is True


@pytest.fixture
def notes(world: World):
    """``notes.body`` with its own description and an attribute's."""
    world.table("notes")
    world.column("notes", "body", description="Own text")
    attribute = world.attribute("body", description="Attribute text")
    _link(
        s.column__has_attribute,
        column_id=world.columns["notes.body"],
        attribute_id=attribute,
    )

    def body() -> dict:
        [column] = _shown(world, "notes")["columns"]
        return column

    return world.columns["notes.body"], attribute, body


def test_without_certification_the_attributes_description_is_shown(notes) -> None:
    _, _, body = notes

    assert body()["description"] == "Attribute text."
    assert body()["description_certified"] is False


def test_a_certified_own_description_is_shown_alone(notes) -> None:
    column, _, body = notes
    _certify(s.catalog_column, column, description_certified=True)

    assert body()["description"] == "Own text."
    assert body()["description_certified"] is True


def test_a_certified_attribute_description_is_shown_alone(notes) -> None:
    _, attribute, body = notes
    _certify(s.column_attribute, attribute, certified=True)

    assert body()["description"] == "Attribute text."
    assert body()["description_certified"] is True


def test_both_certified_are_shown_own_first(notes) -> None:
    column, attribute, body = notes
    _certify(s.catalog_column, column, description_certified=True)
    _certify(s.column_attribute, attribute, certified=True)

    assert body()["description"] == "Own text. Attribute text."
    assert body()["description_certified"] is True


def test_without_an_attribute_the_own_description_is_shown(world: World) -> None:
    world.table("notes")
    world.column("notes", "body", description="Own text")

    [column] = _shown(world, "notes")["columns"]

    assert column["description"] == "Own text."
    assert column["description_certified"] is False


def test_a_certified_flag_on_a_blank_description_certifies_nothing(
    notes, world: World
) -> None:
    """A flag set on a column with no text must not certify the attribute's."""
    column, _, body = notes
    _certify(s.catalog_column, column, description=None, description_certified=True)

    assert body()["description"] == "Attribute text."
    assert body()["description_certified"] is False
