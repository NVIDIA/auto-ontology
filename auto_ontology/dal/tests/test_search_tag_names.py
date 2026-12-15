# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise rule tag-name matching against a minimal, in-memory catalog."""

import pytest
from sqlalchemy import create_engine

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal.search import matching_id_selects


@pytest.mark.parametrize(
    ("label", "table_name", "target_field"),
    [
        (Labels.SCHEMA, "catalog_schema", "schema_id"),
        (Labels.TABLE, "catalog_table", "table_id"),
    ],
)
def test_rule_tag_names_ignore_only_its_own_labels(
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

        def matches(*, include_tag_names: bool, rule_id: str | None = None) -> set[str]:
            selects = matching_id_selects(
                ["revenue"],
                {label},
                include_description=False,
                include_tag_names=include_tag_names,
                ignore_tag_name_rule_id=rule_id,
            )
            return set(connection.scalars(selects[label]))

        assert matches(include_tag_names=False) == {"name"}
        assert matches(include_tag_names=True) == {"own", "manual", "other", "name"}
        assert matches(include_tag_names=True, rule_id="rule-1") == {
            "manual",
            "other",
            "name",
        }
