# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The attribute filters of global search, against a real database.

One small world, every row named after the run's prefix. Each test narrows by
one filter and checks which names survive, because what can go wrong is a
kind slipping past a filter it cannot answer (a Tag returned for an owner) or a
comparison off by one -- neither visible in compiled SQL.

``_agree`` also runs the count and the rule-replay statements over the same
narrowing, since a filter wired into the list alone would put a number on a tab
that the page under it cannot produce.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("sqlalchemy")

from auto_ontology.catalog.constants import Labels, TableTypes  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal import search  # noqa: E402
from auto_ontology.dal.search_filters import (  # noqa: E402
    NarrowingError,
    parse_narrowing,
)
from auto_ontology.dal.session import store, write_transaction  # noqa: E402
from auto_ontology.dal.sql_attribute_reviews import expression_hash  # noqa: E402
from auto_ontology.dal.terms import get_term_certification  # noqa: E402
from auto_ontology.semantic.constants import SEMANTIC_SOURCE  # noqa: E402

ALL_TYPES = set(search.SEARCH_OBJECT_TYPES)


@pytest.fixture(scope="module", autouse=True)
def require_schema():
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM column_attribute_review LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


def _add(table, **values) -> str:
    return store().query_write(table.insert().values(**values).returning(table.c.id))[
        0
    ]["id"]


class World:
    def __init__(self) -> None:
        p = self.prefix = f"fz{uuid.uuid4().hex[:8]}"
        old = datetime.now(timezone.utc) - timedelta(days=800)
        now = datetime.now(timezone.utc)

        self.owner_a, self.owner_b = (
            _add(
                s.user_group,
                name=f"{p}_{owner}",
                color="blue",
                role=s.GROUP_ROLE_VIEWER,
            )
            for owner in ("owner_a", "owner_b")
        )
        self.database = _add(s.catalog_database, name=f"{p}_db", owner_id=self.owner_a)
        self.schema = _add(s.catalog_schema, database_id=self.database, name=f"{p}_sch")
        self.other_schema = _add(
            s.catalog_schema, database_id=self.database, name=f"{p}_sch2"
        )
        # The documented, owned, zoned, queried table with two columns.
        self.table = _add(
            s.catalog_table,
            schema_id=self.schema,
            name=f"{p}_orders",
            description="what was ordered",
            owner_id=self.owner_a,
            table_type=TableTypes.BASE_TABLE,
        )
        # Undocumented, owned by someone else, in no zone, never queried.
        self.bare = _add(
            s.catalog_table,
            schema_id=self.other_schema,
            name=f"{p}_bare",
            description="   ",
            owner_id=self.owner_b,
            table_type=TableTypes.BASE_TABLE,
        )
        self.view = _add(
            s.catalog_table,
            schema_id=self.schema,
            name=f"{p}_orders_view",
            table_type=TableTypes.VIEW,
        )
        self.int_col = _add(
            s.catalog_column,
            table_id=self.table,
            name=f"{p}_qty",
            data_type="BIGINT",
        )
        self.text_col = _add(
            s.catalog_column,
            table_id=self.table,
            name=f"{p}_note",
            data_type="character varying(40)",
            description="free text",
        )
        self.json_col = _add(
            s.catalog_column, table_id=self.bare, name=f"{p}_blob", data_type="jsonb"
        )

        self.zone = _add(s.zone, name=f"{p}_zone")
        store().query_write(
            s.zone_target.insert().values(zone_id=self.zone, schema_id=self.schema)
        )

        # Queries: the table is read by two statements, its int column by one.
        self.q1 = _add(s.sql_query, sql_full_query=f"select 1 -- {p} a")
        self.q2 = _add(s.sql_query, sql_full_query=f"select 2 -- {p} b")
        for q in (self.q1, self.q2):
            store().query_write(
                s.sql_query__table.insert().values(sql_query_id=q, table_id=self.table)
            )
        store().query_write(
            s.sql_query__column.insert().values(
                sql_query_id=self.q1, column_id=self.int_col
            )
        )

        self.term = _add(
            s.term,
            name=f"{p}_Revenue",
            description="money in",
            source=SEMANTIC_SOURCE,
            owner_id=self.owner_a,
            name_certified=True,
            description_certified=True,
            modified=now,
        )
        self.partial_term = _add(
            s.term,
            name=f"{p}_Margin",
            source=SEMANTIC_SOURCE,
            owner_id=self.owner_b,
            name_certified=True,
            description_certified=False,
            modified=old,
        )
        for term in (self.term, self.partial_term):
            store().query_write(
                s.table__term.insert().values(table_id=self.table, term_id=term)
            )

        self.attribute = _add(
            s.column_attribute,
            name=f"{p}_net",
            description="net",
            source_column=f"{p}_qty",
            term_name=f"{p}_Revenue",
            table_id=self.table,
            certified=True,
        )
        store().query_write(
            s.column_attribute__term.insert().values(
                attribute_id=self.attribute, term_id=self.term
            )
        )
        store().query_write(
            s.column__has_attribute.insert().values(
                column_id=self.int_col, attribute_id=self.attribute
            )
        )

        self.sql_attr = _add(
            s.sql_attribute,
            name=f"{p}_calc",
            expression="select 1",
            source="manual",
            certified=False,
            owner_id=self.owner_b,
        )
        self.conflicted = _add(
            s.sql_attribute,
            name=f"{p}_clash",
            description="two meanings",
            source="manual",
            certified=False,
        )
        for q in (self.q1, self.q2):
            store().query_write(
                s.sql_attribute__sql.insert().values(
                    attribute_id=self.conflicted, sql_query_id=q
                )
            )
        store().query_write(
            s.sql_attribute__sql.insert().values(
                attribute_id=self.sql_attr, sql_query_id=self.q1
            )
        )
        for attr in (self.sql_attr, self.conflicted):
            store().query_write(
                s.sql_attribute__term.insert().values(
                    attribute_id=attr, term_id=self.term
                )
            )

        self.analysis = _add(
            s.custom_analysis, name=f"{p}_analysis", owner_id=self.owner_a, modified=old
        )
        self.pql = _add(s.pql_analysis, name=f"{p}_pql", owner_id=self.owner_b)
        self.tag = _add(s.tag, name=f"{p}_tag", created=old, modified=now)


@pytest.fixture(scope="module")
def world() -> Iterator[World]:
    with write_transaction():
        built = World()
    yield built
    with write_transaction():
        w = built
        for table, ids in (
            (s.user_group, [w.owner_a, w.owner_b]),
            (s.zone, [w.zone]),
            (s.tag, [w.tag]),
            (s.catalog_database, [w.database]),
            (s.sql_query, [w.q1, w.q2]),
            (s.column_attribute, [w.attribute]),
            (s.sql_attribute, [w.sql_attr, w.conflicted]),
            (s.term, [w.term, w.partial_term]),
            (s.custom_analysis, [w.analysis]),
            (s.pql_analysis, [w.pql]),
        ):
            store().query_write(table.delete().where(table.c.id.in_(ids)))


def _found(world: World, **narrowing) -> set[str]:
    """Names (prefix stripped) a prefix search returns under *narrowing*.

    Also holds the count and the rule's id statements to the same answer.
    """
    p = world.prefix
    narrow = parse_narrowing(narrowing)
    kwargs = dict(
        include_description=False,
        synonym_tokens=search.synonym_word_tokens(p),
        narrow=narrow,
    )
    tokens = search.search_tokens(p)
    rows = search.fetch_global_search(tokens, ALL_TYPES, **kwargs)
    counted = search.count_global_search(tokens, ALL_TYPES, **kwargs)
    assert sum(counted.values()) == len(rows)

    selected = search.matching_id_selects(tokens, ALL_TYPES, **kwargs)
    ids = {row["id"] for stmt in selected.values() for row in store().query_read(stmt)}
    assert ids == {row["id"] for row in rows}
    return {row["name"].removeprefix(f"{p}_") for row in rows}


def test_no_narrowing_returns_everything_in_the_world(world: World) -> None:
    assert {
        "db",
        "orders",
        "bare",
        "qty",
        "Revenue",
        "net",
        "calc",
        "analysis",
        "pql",
        "tag",
    } <= _found(world)


def test_owners_reach_each_kind_through_its_displayed_owner(world: World) -> None:
    # The table, its columns, the database, a Term and its column attribute
    # and SQL attributes (all with the Term's owner), an analysis -- and no Tag.
    assert _found(world, owners=[world.owner_a]) == {
        "db",
        "orders",
        "qty",
        "note",
        "Revenue",
        "net",
        "calc",
        "clash",
        "analysis",
    }
    assert _found(world, owners=[world.owner_b]) == {"bare", "blob", "Margin", "pql"}
    assert _found(world, owners=["nobody"]) == set()


def test_an_attribute_with_a_hidden_term_has_no_owner_to_filter_by(
    world: World,
) -> None:
    # A Term the catalog shows no page for (another source, nothing representing it)
    # names no owner on the attribute's card, so the owners filter must not match it.
    hidden = _add(
        s.term, name=f"zz{uuid.uuid4().hex[:8]}", source="manual", owner_id="owner-c"
    )
    attribute = _add(
        s.column_attribute,
        name=f"{world.prefix}_hid",
        description="hidden term",
        source_column=f"{world.prefix}_qty",
        term_name="hidden",
        table_id=world.table,
        certified=True,
    )
    try:
        store().query_write(
            s.column_attribute__term.insert().values(
                attribute_id=attribute, term_id=hidden
            )
        )
        assert "hid" not in _found(world, owners=["owner-c"])
    finally:
        store().query_write(
            s.column_attribute.delete().where(s.column_attribute.c.id == attribute)
        )
        store().query_write(s.term.delete().where(s.term.c.id == hidden))


def test_unassigned_owners_are_the_sentinel(world: World) -> None:
    assert _found(world, owners=["(blanks)"]) == {
        "sch",
        "sch2",
        "orders_view",
    }
    # Beside a real owner it widens the selection.
    assert _found(world, owners=[world.owner_b, "(blanks)"]) == {
        "bare",
        "blob",
        "Margin",
        "pql",
        "sch",
        "sch2",
        "orders_view",
    }


def test_deleted_group_counts_as_unassigned_on_term_and_attribute(world: World) -> None:
    inherited = {"Revenue", "net", "calc", "clash"}
    with write_transaction():
        group = _add(
            s.user_group,
            name=f"{world.prefix}_deleted",
            color="blue",
            role=s.GROUP_ROLE_VIEWER,
        )
        update_term = s.term.update().where(s.term.c.id == world.term)
        store().query_write(update_term.values(owner_id=group))
        assert not inherited & _found(world, owners=["(blanks)"])
        store().query_write(s.user_group.delete().where(s.user_group.c.id == group))
        try:
            assert inherited <= _found(world, owners=["(blanks)"])
        finally:
            store().query_write(update_term.values(owner_id=world.owner_a))


def test_modified_reaches_only_kinds_that_record_an_edit(world: World) -> None:
    assert _found(world, modified="year") == {"Revenue", "tag"}
    assert _found(world, modified="today") == {"Revenue", "tag"}
    # Never edited: the SQL attributes and the PQL analysis. Tables have no
    # such column and are ruled out rather than counted as never edited.
    assert _found(world, modified="never") == {"net", "calc", "clash", "pql"}


def test_unedited_tags_are_never_modified(world: World) -> None:
    fresh = _add(s.tag, name=f"{world.prefix}_fresh")
    try:
        assert "fresh" in _found(world, modified="never")
        assert "fresh" not in _found(world, modified="today")
    finally:
        store().query_write(s.tag.delete().where(s.tag.c.id == fresh))


def test_documentation_judges_the_trimmed_description(world: World) -> None:
    documented = _found(world, documentation="documented")
    assert {"orders", "note", "Revenue", "net", "clash"} <= documented
    assert "bare" not in documented  # whitespace only
    assert "tag" not in documented
    undocumented = _found(world, documentation="undocumented")
    assert {"bare", "qty", "Margin", "calc"} <= undocumented
    assert "orders" not in undocumented
    assert "tag" not in undocumented


def test_zones_include_what_lives_under_a_zoned_schema(world: World) -> None:
    zoned = _found(world, zones=[world.zone])
    # The schema is zoned; its tables, views and their columns follow it.
    assert zoned == {"sch", "orders", "orders_view", "qty", "note"}


def test_blank_zones_are_the_kinds_in_no_zone(world: World) -> None:
    blanks = _found(world, zones=["(blanks)"])
    assert {"db", "sch2", "bare", "blob"} <= blanks
    assert not {"orders", "qty", "Revenue"} & blanks


def test_queries_count_comparisons(world: World) -> None:
    def count(**spec):
        return _found(world, queries_count=spec)

    assert count(op="eq", value=2) == {"orders", "clash"}
    assert count(op="gt", value=1) == {"orders", "clash"}
    assert count(op="gte", value=1) == {"orders", "qty", "calc", "clash"}
    assert count(op="lt", value=1) >= {"bare", "note", "blob", "analysis"}
    assert "orders" not in count(op="lt", value=1)
    assert count(op="lte", value=1) >= {"qty", "calc", "bare"}
    assert count(op="between", value=1, value_to=2) == {
        "orders",
        "qty",
        "calc",
        "clash",
    }
    # The bounds may arrive either way round.
    assert count(op="between", value=2, value_to=1) == count(
        op="between", value=1, value_to=2
    )


def test_columns_count_reaches_tables_and_views(world: World) -> None:
    assert _found(world, columns_count={"op": "eq", "value": 2}) == {"orders"}
    assert _found(world, columns_count={"op": "eq", "value": 0}) == {"orders_view"}
    assert _found(world, columns_count={"op": "gte", "value": 1}) == {"orders", "bare"}


def test_data_types_are_families(world: World) -> None:
    assert _found(world, data_types=["integer"]) == {"qty"}
    assert _found(world, data_types=["text"]) == {"note"}
    assert _found(world, data_types=["unrecognized"]) == {"blob"}
    assert _found(world, data_types=["integer", "text"]) == {"qty", "note"}
    assert _found(world, data_types=["boolean"]) == set()


def test_certification_has_a_middle_state_only_for_terms(world: World) -> None:
    assert _found(world, certification=["certified"]) == {"net"}
    # Revenue's own fields are certified, but its two pending SQL attributes
    # make it partial in the glossary and in every search path.
    assert get_term_certification(world.term) == "partial"
    assert _found(world, certification=["partial"]) == {"Margin", "Revenue"}
    assert _found(world, certification=["pending"]) == {"calc", "clash"}
    assert _found(world, certification=["error"]) == set()

    hits = search.fetch_global_search(
        search.search_tokens(world.prefix),
        ALL_TYPES,
        include_description=False,
        narrow=parse_narrowing({"certification": ["partial"]}),
    )
    assert {hit["certification_status"] for hit in hits} == {"partial"}
    assert {hit["certified"] for hit in hits} == {"partial"}


def test_incompatible_reviews_are_errors_not_pending(world: World) -> None:
    with write_transaction():
        store().query_write(
            s.column_attribute_review.insert().values(
                attribute_id=world.attribute, incompatible=True
            )
        )
        store().query_write(
            s.sql_attribute.update()
            .where(s.sql_attribute.c.id == world.sql_attr)
            .values(certified=True)
        )
        store().query_write(
            s.sql_attribute_review.insert().values(
                attribute_id=world.sql_attr,
                database_id=world.database,
                database_name=f"{world.prefix}_db",
                expression="select 1",
                expression_hash=expression_hash("select 1"),
                bindings=[],
                incompatible=True,
            )
        )
        try:
            assert _found(world, certification=["error"]) == {"net", "calc"}
            assert _found(world, certification=["pending"]) == {"clash"}
            hits = search.fetch_global_search(
                search.search_tokens(world.prefix),
                ALL_TYPES,
                include_description=False,
                narrow=parse_narrowing({"certification": ["error"]}),
            )
            assert {hit["id"] for hit in hits} == {world.attribute, world.sql_attr}
            assert all(
                hit["certification_status"] == "error" and hit["certified"] is False
                for hit in hits
            )
        finally:
            for table, attr_id in (
                (s.column_attribute_review, world.attribute),
                (s.sql_attribute_review, world.sql_attr),
            ):
                store().query_write(
                    table.delete().where(table.c.attribute_id == attr_id)
                )
            store().query_write(
                s.sql_attribute.update()
                .where(s.sql_attribute.c.id == world.sql_attr)
                .values(certified=False)
            )


def test_attributes_count_counts_both_kinds(world: World) -> None:
    # One column attribute and two SQL attributes.
    assert _found(world, attributes_count={"op": "eq", "value": 3}) == {"Revenue"}
    assert "Margin" in _found(world, attributes_count={"op": "eq", "value": 0})


def test_attributes_count_ignores_sql_attributes_without_statements(
    world: World,
) -> None:
    with write_transaction():
        empty = _add(s.sql_attribute, name=f"{world.prefix}_no_sql", source="manual")
        store().query_write(
            s.sql_attribute__term.insert().values(
                attribute_id=empty, term_id=world.partial_term
            )
        )
        try:
            assert "Margin" in _found(world, attributes_count={"op": "eq", "value": 0})
            assert "Margin" not in _found(
                world, attributes_count={"op": "eq", "value": 1}
            )
        finally:
            store().query_write(
                s.sql_attribute.delete().where(s.sql_attribute.c.id == empty)
            )


def test_conflicted_keeps_sql_attributes_with_several_snippets(world: World) -> None:
    assert _found(world, conflicted=True) == {"clash"}


def test_filters_combine(world: World) -> None:
    assert _found(world, owners=[world.owner_a], documentation="undocumented") == {
        "db",
        "qty",
        "calc",
        "analysis",
    }


def test_bad_values_are_rejected() -> None:
    for bad in (
        {"modified": "yesterday"},
        {"data_types": ["blob"]},
        {"queries_count": {"op": "near", "value": 1}},
        {"queries_count": {"op": "between", "value": 1}},
        {"owners": "owner-a"},
    ):
        with pytest.raises(NarrowingError):
            parse_narrowing(bad)


def test_the_rule_out_table_matches_the_documented_kinds() -> None:
    narrow = parse_narrowing({"owners": ["x"]})
    assert narrow.rules_out("Tag")
    assert not narrow.rules_out(Labels.TABLE)
    assert parse_narrowing({"conflicted": True}).rules_out(Labels.TABLE)
    assert not parse_narrowing({}).rules_out("Tag")


def test_no_text_browses_by_filter_alone(world: World) -> None:
    """An empty term matches every row, so the filters are all that narrow."""
    narrow = parse_narrowing({"conflicted": True})
    rows = search.fetch_global_search(
        [], ALL_TYPES, include_description=False, narrow=narrow
    )
    assert world.prefix + "_clash" in {r["name"] for r in rows}
    assert {r["label"] for r in rows} == {"SqlAttribute"}
    counted = search.count_global_search(
        [], ALL_TYPES, include_description=False, narrow=narrow
    )
    assert counted["SqlAttribute"] == len(rows)


def test_no_text_lists_a_to_z_by_name(world: World) -> None:
    """With nothing typed there is no relevance, so the list is sorted by name."""
    rows = search.fetch_global_search(
        [], ALL_TYPES, include_description=False, narrow=parse_narrowing({})
    )
    names = [(r["name"] or "").lower() for r in rows]
    assert names == sorted(names)
