# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise search predicates without requiring the PostgreSQL fixtures."""

import pytest
from sqlalchemy import create_engine, select

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal import groups, schema as s
from auto_ontology.dal import search
from auto_ontology.dal.search_filters import LABEL_TAG, parse_narrowing
from auto_ontology.dal.session import StoreConn
from auto_ontology.infra.postgres import FRONTEND_SCHEMA
from auto_ontology.semantic.constants import (
    LABEL_SQL_ATTRIBUTE,
    LABEL_TERM,
    SEMANTIC_SOURCE,
)


@pytest.mark.parametrize("has_accounts", [False, True])
def test_unassigned_checks_users_and_groups(
    monkeypatch: pytest.MonkeyPatch, has_accounts: bool
) -> None:
    with create_engine("sqlite://").begin() as conn:
        conn.connection.driver_connection.create_function(
            "to_regclass", 1, lambda name: name if has_accounts else None
        )
        monkeypatch.setattr(groups, "store", lambda: StoreConn(conn))
        conn.exec_driver_sql("CREATE TABLE catalog_table (id TEXT, owner_id TEXT)")
        conn.exec_driver_sql("CREATE TABLE user_group (id TEXT PRIMARY KEY)")
        conn.exec_driver_sql("INSERT INTO user_group VALUES ('group')")
        if has_accounts:
            conn.exec_driver_sql(f"ATTACH DATABASE ':memory:' AS {FRONTEND_SCHEMA}")
            conn.exec_driver_sql(
                f'CREATE TABLE {FRONTEND_SCHEMA}."user" (id TEXT PRIMARY KEY)'
            )
            conn.exec_driver_sql(
                f"""INSERT INTO {FRONTEND_SCHEMA}."user" VALUES ('user')"""
            )
        conn.exec_driver_sql(
            "INSERT INTO catalog_table VALUES ('unset', NULL), ('empty', ''), "
            "('stale', 'deleted'), ('group-owned', 'group'), ('user-owned', 'user')"
        )

        def matches(*owners: str) -> set[str]:
            narrow = parse_narrowing({"owners": owners}).with_owner_directory()
            return set(
                conn.scalars(
                    select(s.catalog_table.c.id).where(narrow.where(Labels.TABLE))
                )
            )

        unassigned = {"unset", "empty", "stale"}
        if not has_accounts:
            unassigned.add("user-owned")
        assert matches("(blanks)") == unassigned
        assert matches("(blanks)", "group") == unassigned | {"group-owned"}

        if has_accounts:
            conn.exec_driver_sql(f'DELETE FROM {FRONTEND_SCHEMA}."user"')
            assert matches("(blanks)") == unassigned | {"user-owned"}


def test_sql_attribute_filter_and_hit_use_the_term_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with create_engine("sqlite://").begin() as conn:
        conn.connection.driver_connection.create_function(
            "to_regclass", 1, lambda _: None
        )
        monkeypatch.setattr(groups, "store", lambda: StoreConn(conn))
        monkeypatch.setattr(search, "store", lambda: StoreConn(conn))
        conn.exec_driver_sql("CREATE TABLE user_group (id TEXT PRIMARY KEY)")
        conn.exec_driver_sql(
            "INSERT INTO user_group VALUES ('term-owner'), ('sql-owner')"
        )
        conn.exec_driver_sql(
            "CREATE TABLE term (id TEXT, name TEXT, source TEXT, owner_id TEXT)"
        )
        conn.exec_driver_sql(
            "INSERT INTO term VALUES ('parent', 'Term', ?, 'term-owner')",
            (SEMANTIC_SOURCE,),
        )
        conn.exec_driver_sql("CREATE TABLE table__term (term_id TEXT)")
        conn.exec_driver_sql("INSERT INTO table__term VALUES ('parent')")
        conn.exec_driver_sql(
            "CREATE TABLE sql_attribute (id TEXT, owner_id TEXT, modified TEXT)"
        )
        conn.exec_driver_sql(
            "INSERT INTO sql_attribute VALUES ('attribute', 'sql-owner', NULL)"
        )
        conn.exec_driver_sql(
            "CREATE TABLE sql_attribute__term (attribute_id TEXT, term_id TEXT)"
        )
        conn.exec_driver_sql(
            "INSERT INTO sql_attribute__term VALUES ('attribute', 'parent')"
        )
        conn.exec_driver_sql("CREATE TABLE tag (id TEXT, name TEXT)")
        conn.exec_driver_sql(
            "CREATE TABLE tag_target (tag_id TEXT, sql_attribute_id TEXT)"
        )

        def matches(owner: str) -> set[str]:
            narrow = parse_narrowing({"owners": [owner]}).with_owner_directory()
            return set(
                conn.scalars(
                    select(s.sql_attribute.c.id).where(
                        narrow.where(LABEL_SQL_ATTRIBUTE)
                    )
                )
            )

        hits = {LABEL_SQL_ATTRIBUTE: ["attribute"]}
        crumbs = search._attribute_breadcrumbs(hits)
        assert crumbs["attribute"][0]["id"] == "parent"
        assert search._hit_meta(hits, crumbs)["attribute"]["owner_id"] == "term-owner"
        assert matches("term-owner") == {"attribute"}
        assert matches("sql-owner") == matches("(blanks)") == set()

        conn.exec_driver_sql("DELETE FROM user_group WHERE id = 'term-owner'")
        assert matches("(blanks)") == {"attribute"}

        conn.exec_driver_sql("UPDATE term SET owner_id = NULL")
        assert matches("(blanks)") == {"attribute"}
        assert search._hit_meta(hits, crumbs)["attribute"]["owner_id"] is None


def test_attributes_count_counts_only_visible_attributes_once() -> None:
    with create_engine("sqlite://").begin() as conn:
        conn.exec_driver_sql("CREATE TABLE term (id TEXT)")
        conn.exec_driver_sql("INSERT INTO term VALUES ('empty'), ('visible')")
        conn.exec_driver_sql("CREATE TABLE column_attribute (id TEXT, source TEXT)")
        conn.exec_driver_sql(
            "CREATE TABLE column_attribute__term (term_id TEXT, attribute_id TEXT)"
        )
        conn.exec_driver_sql("INSERT INTO column_attribute VALUES ('hidden', 'manual')")
        conn.exec_driver_sql(
            "INSERT INTO column_attribute__term VALUES ('empty', 'hidden')"
        )
        conn.exec_driver_sql(
            "CREATE TABLE sql_attribute__term (term_id TEXT, attribute_id TEXT)"
        )
        conn.exec_driver_sql("CREATE TABLE sql_attribute__sql (attribute_id TEXT)")
        conn.exec_driver_sql(
            "INSERT INTO sql_attribute__term VALUES ('empty', 'no-sql'), ('visible', 'with-sql')"
        )
        conn.exec_driver_sql(
            "INSERT INTO sql_attribute__sql VALUES ('with-sql'), ('with-sql')"
        )

        for count, expected in ((0, "empty"), (1, "visible")):
            narrow = parse_narrowing({"attributes_count": {"op": "eq", "value": count}})
            assert conn.scalars(
                select(s.term.c.id).where(narrow.where(LABEL_TERM))
            ).all() == [expected]


def test_tag_creation_time_is_not_an_edit() -> None:
    with create_engine("sqlite://").begin() as conn:
        conn.exec_driver_sql("CREATE TABLE tag (id TEXT, created TEXT, modified TEXT)")
        conn.exec_driver_sql(
            "INSERT INTO tag VALUES ('fresh', '2026-12-14', '2026-12-14'), "
            "('edited', '2026-12-14', '2026-12-15')"
        )
        narrow = parse_narrowing({"modified": "never"})
        assert not narrow.rules_out(LABEL_TAG)
        assert conn.scalars(
            select(s.tag.c.id).where(narrow.where(LABEL_TAG))
        ).all() == ["fresh"]
