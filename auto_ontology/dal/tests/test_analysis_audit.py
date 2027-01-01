# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ordering and owner filter both analysis lists share, compiled not run."""

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from auto_ontology.dal import groups
from auto_ontology.dal import schema as s
from auto_ontology.dal.analysis_audit import analysis_order, owner_matching


def _sql(table, sort_by: str, descending: bool) -> str:
    statement = select(table.c.id).order_by(*analysis_order(table, sort_by, descending))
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
@pytest.mark.parametrize("descending", [False, True])
def test_created_by_orders_by_the_account_name(
    monkeypatch: pytest.MonkeyPatch, table, descending: bool
) -> None:
    monkeypatch.setattr(groups, "_accounts_installed", lambda: True)
    sql = _sql(table, "created_by", descending)
    assert f'{table.name}.created_by = frontend."user".id' in sql
    assert 'lower((SELECT frontend."user".name' in sql
    assert "NULLS LAST" in sql


def test_created_by_falls_back_to_the_id_without_accounts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(groups, "_accounts_installed", lambda: False)
    sql = _sql(s.custom_analysis, "created_by", False)
    assert '"user"' not in sql
    assert "custom_analysis.created_by" in sql
