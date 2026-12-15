# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise rule tag-name matching against a minimal, in-memory catalog."""

from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.dialects import postgresql

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal.search import fetch_global_search, matching_id_selects
from auto_ontology.semantic.constants import LABEL_TERM
from auto_ontology.server.rules.service import replay_search


@pytest.mark.parametrize("exclude_rule_tag_names", [False, True])
def test_list_uses_same_tag_sources_for_main_and_alias_queries(
    exclude_rule_tag_names: bool,
) -> None:
    with patch("auto_ontology.dal.search.store") as store:
        read = store.return_value.query_read
        read.return_value = []
        fetch_global_search(
            ["revenue"],
            {LABEL_TERM},
            include_description=False,
            include_tag_names=True,
            exclude_rule_tag_names=exclude_rule_tag_names,
            synonym_tokens=["revenue"],
        )
    assert read.call_count == 2
    for call in read.call_args_list:
        sql = str(call.args[0].compile(dialect=postgresql.dialect()))
        assert ("tag_target.rule_id IS NULL" in sql) == exclude_rule_tag_names


@pytest.mark.parametrize(
    ("label", "table_name", "target_field"),
    [
        (Labels.SCHEMA, "catalog_schema", "schema_id"),
        (Labels.TABLE, "catalog_table", "table_id"),
    ],
)
def test_tag_name_matching_can_exclude_all_rule_labels(
    label: str, table_name: str, target_field: str
) -> None:
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.exec_driver_sql(
            f"CREATE TABLE {table_name} (id TEXT, name TEXT, table_type TEXT)"
        )
        connection.exec_driver_sql("CREATE TABLE tag (id TEXT, name TEXT)")
        connection.exec_driver_sql(
            f"CREATE TABLE tag_target (tag_id TEXT, {target_field} TEXT, rule_id TEXT)"
        )
        connection.exec_driver_sql(
            f"INSERT INTO {table_name} VALUES (?, ?, 'BASE TABLE')",
            [
                ("own", "orders"),
                ("manual", "sales"),
                ("other", "returns"),
                ("name", "revenue"),
            ],
        )
        connection.exec_driver_sql("INSERT INTO tag VALUES ('tag-1', 'Revenue')")
        connection.exec_driver_sql(
            "INSERT INTO tag_target VALUES ('tag-1', ?, ?)",
            [
                ("own", "rule-1"),
                ("manual", None),
                ("other", "rule-2"),
                ("name", "rule-1"),
            ],
        )

        def matches(
            *,
            include_tag_names: bool,
            exclude_rule_tag_names: bool = False,
            tag_ids: list[str] | None = None,
        ) -> set[str]:
            selects = matching_id_selects(
                ["revenue"],
                {label},
                include_description=False,
                include_tag_names=include_tag_names,
                exclude_rule_tag_names=exclude_rule_tag_names,
                tag_ids=tag_ids,
            )
            return set(connection.scalars(selects[label]))

        assert matches(include_tag_names=False) == {"name"}
        assert matches(include_tag_names=True) == {"own", "manual", "other", "name"}
        assert matches(include_tag_names=True, exclude_rule_tag_names=True) == {
            "manual",
            "name",
        }
        assert matches(
            include_tag_names=True, exclude_rule_tag_names=True, tag_ids=["tag-1"]
        ) == {"manual", "name"}


def test_replay_breaks_a_cycle_of_rule_tag_names() -> None:
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE catalog_table "
            "(id TEXT, name TEXT, description TEXT, table_type TEXT)"
        )
        connection.exec_driver_sql("CREATE TABLE tag (id TEXT, name TEXT)")
        connection.exec_driver_sql(
            "CREATE TABLE tag_target (tag_id TEXT, table_id TEXT, rule_id TEXT)"
        )
        connection.exec_driver_sql(
            "INSERT INTO catalog_table VALUES ('orders', 'orders', 'alpha', 'BASE TABLE')"
        )
        connection.exec_driver_sql(
            "INSERT INTO tag VALUES ('a', 'alpha'), ('b', 'beta')"
        )
        connection.exec_driver_sql(
            "INSERT INTO tag_target VALUES ('b', 'orders', 'rule-a'), "
            "('a', 'orders', 'rule-b')"
        )

        def replay(rule_id: str, token: str) -> set[str]:
            targets = replay_search(
                {
                    "id": rule_id,
                    "search_term": token,
                    "text_match_option": "contains",
                    "filters": {
                        "objects": [Labels.TABLE],
                        "description": True,
                        "tag_names": True,
                    },
                }
            )
            return set(connection.scalars(targets["table"]))

        assert replay("rule-a", "alpha") == {"orders"}
        assert replay("rule-b", "beta") == set()

        connection.exec_driver_sql("UPDATE catalog_table SET description = NULL")
        assert replay("rule-a", "alpha") == set()
        assert replay("rule-b", "beta") == set()
