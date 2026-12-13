# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ordering and owner filter both analysis lists share, compiled not run."""

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from auto_ontology.dal import schema as s
from auto_ontology.dal.analysis_audit import analysis_order, owner_matching


def _sql(table, sort_by: str, descending: bool, creator_order=None) -> str:
    statement = select(table.c.id).order_by(
        *analysis_order(table, sort_by, descending, creator_order)
    )
    return str(statement.compile(dialect=postgresql.dialect()))


@pytest.mark.parametrize("table", [s.custom_analysis, s.pql_analysis])
def test_name_order_breaks_ties_on_id(table) -> None:
    assert _sql(table, "name", True).endswith(
        f"lower({table.name}.name) DESC, {table.name}.id"
    )


@pytest.mark.parametrize("table", [s.custom_analysis, s.pql_analysis])
@pytest.mark.parametrize("descending", [False, True])
def test_date_orders_put_undated_rows_last(table, descending: bool) -> None:
    for sort_by in ("created", "modified"):
        assert "NULLS LAST" in _sql(table, sort_by, descending)


def test_modified_falls_back_to_created() -> None:
    assert (
        "coalesce(custom_analysis.modified, custom_analysis.created)"
        in _sql(s.custom_analysis, "modified", False).lower()
    )


def test_unknown_sort_is_rejected() -> None:
    with pytest.raises(ValueError):
        analysis_order(s.custom_analysis, "owner", False)


def test_owner_filter_is_empty_without_owners() -> None:
    assert owner_matching(s.pql_analysis, None) == []
    assert owner_matching(s.pql_analysis, []) == []
    assert len(owner_matching(s.pql_analysis, ["u1"])) == 1


@pytest.mark.parametrize("table", [s.custom_analysis, s.pql_analysis])
def test_created_by_orders_by_position_in_the_given_list(table) -> None:
    sql = _sql(table, "created_by", False, ["u2", "u1"])
    assert "array_position" in sql.lower()
    assert "NULLS LAST" in sql


def test_created_by_without_a_list_falls_back_to_the_id() -> None:
    sql = _sql(s.custom_analysis, "created_by", False)
    assert "array_position" not in sql.lower()
    assert "custom_analysis.created_by" in sql
