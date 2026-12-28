# SPDX-FileCopyrightText: Copyright (c) 2026 Siddhesh Jajurley
# SPDX-License-Identifier: Apache-2.0

"""Tests for nominating FK candidates named after a single-column-keyed table (#1114)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from auto_ontology.semantic.fk_suggester import (
    build_column_table_index,
    build_key_table_index,
    name_rule_target,
    same_name_rule_tables,
    suggest_potential_foreign_keys,
)
from auto_ontology.semantic.models import FkAndPkResult


_KEYED = build_key_table_index(
    [
        {"name": "account", "schema_name": "main", "pk": ["account_id"]},
        {"name": "races", "schema_name": "main", "pk": ["raceId"]},
        {"name": "gas_stations", "schema_name": "main", "pk": ["GasStationID"]},
        {"name": "category", "schema_name": "main", "pk": ["id"]},
        {"name": "companies", "schema_name": "main", "pk": ["id"]},
        {"name": "loan", "schema_name": "main", "pk": ["loan_id"]},
        # A composite key: no single value names one of its rows.
        {"name": "lapTimes", "schema_name": "main", "pk": ["raceId", "lap"]},
        # Present in two schemas: only the one in the asking table's schema counts.
        {"name": "region", "schema_name": "sales", "pk": ["region_id"]},
        {"name": "region", "schema_name": "hr", "pk": ["region_id"]},
    ]
)
_LOAN = {"name": "loan", "schema_name": "main"}


@pytest.mark.parametrize(
    ("column", "target"),
    [
        ("account_id", "main.account"),
        ("ACCOUNT_ID", "main.account"),
        ("raceId", "main.races"),
        ("GasStationID", "main.gas_stations"),
        ("gas_station_id", "main.gas_stations"),
        ("category_id", "main.category"),
        ("company_id", "main.companies"),
    ],
)
def test_name_rule_names_a_single_column_keyed_table(column: str, target: str) -> None:
    assert name_rule_target(column, _LOAN, _KEYED) == target


@pytest.mark.parametrize(
    "column",
    [
        "paid",  # no separated suffix
        "valid",
        "id",  # no stem
        "customer_id",  # no such table
        "loan_id",  # the table's own name
        "lapTimes_id",  # composite key
        "region_id",  # two schemas, neither this table's
        "accountid",  # suffix not separated
    ],
)
def test_name_rule_leaves_other_columns_alone(column: str) -> None:
    assert name_rule_target(column, _LOAN, _KEYED) is None


@pytest.mark.parametrize(
    ("column", "target"),
    [
        ("customers_id", "customer"),
        ("CustomersID", "customer"),
        ("companies_id", "company"),
        ("branches_id", "branch"),
        ("statuses_id", "status"),
        ("status_id", "status"),
        ("business_id", "business"),
        ("analysis_id", "analysis"),
    ],
)
def test_reverse_plural(column: str, target: str) -> None:
    keyed = build_key_table_index(
        [{"name": target, "schema_name": "main", "pk": ["id"]}]
    )
    assert name_rule_target(column, _LOAN, keyed) == f"main.{target}"


@pytest.mark.parametrize(
    ("column", "target"),
    [("status_id", "statu"), ("business_id", "busines"), ("analysis_id", "analysi")],
)
def test_singular_s_is_not_stripped(column: str, target: str) -> None:
    keyed = build_key_table_index(
        [{"name": target, "schema_name": "main", "pk": ["id"]}]
    )
    assert name_rule_target(column, _LOAN, keyed) is None


@pytest.mark.parametrize(
    ("targets", "source", "expected"),
    [
        (["main.customer", "main.customers"], _LOAN, None),
        (["sales.customer", "hr.customer"], _LOAN, None),
        (["sales.customer", "main.customer"], _LOAN, "main.customer"),
        (["main.customer"], {"name": "customer", "schema_name": "main"}, None),
    ],
)
def test_reverse_plural_preserves_exclusions(
    targets: list[str], source: dict[str, str], expected: str | None
) -> None:
    keyed = build_key_table_index(
        [
            {"name": name, "schema_name": schema, "pk": ["id"]}
            for schema, name in (target.split(".") for target in targets)
        ]
    )
    assert name_rule_target("customers_id", source, keyed) == expected


def test_reverse_plural_requires_single_column_key() -> None:
    keyed = build_key_table_index(
        [{"name": "customer", "schema_name": "main", "pk": ["id", "tenant"]}]
    )
    assert name_rule_target("customers_id", _LOAN, keyed) is None


def test_name_rule_prefers_the_tables_own_schema() -> None:
    staff = {"name": "staff", "schema_name": "hr"}

    assert name_rule_target("region_id", staff, _KEYED) == "hr.region"


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(
        fk_suggestions=[],
        pk_column_names=[],
        is_junction_table=False,
        junction_table_rationale="",
        not_useful_column_names=["district_id"],
    ),
)
def test_a_column_named_after_a_keyed_table_is_nominated(
    _mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    """The model left account_id out; the name rule adds it (#1114)."""
    keyed = build_key_table_index(
        [
            {"name": "account", "schema_name": "main", "pk": ["account_id"]},
            {"name": "district", "schema_name": "main", "pk": ["district_id"]},
        ]
    )
    table = {"id": "l", "name": "loan", "schema_name": "main", "pk": ["loan_id"]}
    ctx = {
        "columns": [
            {"name": "loan_id", "data_type": "integer"},
            {"name": "account_id", "data_type": "integer"},
            {"name": "district_id", "data_type": "integer", "description": "unused"},
            {"name": "amount", "data_type": "integer"},
        ],
        "fks": [],
    }

    result = suggest_potential_foreign_keys(table, ctx, key_tables=keyed)

    assert [s.column_name for s in result.suggestions] == ["account_id"]
    assert "main.account" in result.suggestions[0].rationale
    # Without the index nothing is added.
    assert suggest_potential_foreign_keys(table, ctx).suggestions == []


_COLUMN_TABLES = build_column_table_index(
    [
        {"name": "zone_v", "schema_name": "main", "columns": ["ZoneName", "Status"]},
        {"name": "hosts_v", "schema_name": "main", "columns": ["ZoneName", "Status"]},
        {"name": "sessions_v", "schema_name": "main", "columns": ["ZoneName"]},
    ]
)
_SESSIONS = {"name": "sessions_v", "schema_name": "main"}


def _keys(*unique: tuple[str, str]) -> MagicMock:
    """A key check where only the given (table, column) pairs hold each value once."""
    return MagicMock(
        side_effect=lambda _schema, table, column: (table, column) in unique
    )


@pytest.mark.parametrize(
    ("data_type", "is_unique", "expected"),
    [
        ("VARCHAR", False, ["main.zone_v"]),
        # A column without repeats is a key itself, not a reference.
        ("VARCHAR", True, []),
        # Unknown uniqueness nominates nothing.
        ("VARCHAR", None, []),
        # Integer columns are left to the model and the table-name rule.
        ("INTEGER", False, []),
    ],
)
def test_same_name_rule_nominates_repeating_text_columns(
    data_type: str, is_unique: bool | None, expected: list[str]
) -> None:
    column = {"name": "ZoneName", "data_type": data_type}

    assert (
        same_name_rule_tables(
            column,
            _SESSIONS,
            _COLUMN_TABLES,
            is_unique=is_unique,
            is_key=_keys(("zone_v", "ZoneName")),
        )
        == expected
    )


def test_same_name_rule_needs_the_other_column_to_be_a_key() -> None:
    # Status repeats in every table, so it names no table's rows.
    status = {"name": "Status", "data_type": "VARCHAR"}
    zone = {"name": "ZoneName", "data_type": "VARCHAR"}
    is_key = _keys(("zone_v", "ZoneName"))

    assert (
        same_name_rule_tables(
            status, _SESSIONS, _COLUMN_TABLES, is_unique=False, is_key=is_key
        )
        == []
    )
    assert same_name_rule_tables(
        zone,
        {"name": "hosts_v", "schema_name": "main"},
        _COLUMN_TABLES,
        is_unique=False,
        is_key=is_key,
    ) == ["main.zone_v"]


@pytest.mark.parametrize("is_key", [None, _keys()])
def test_same_name_rule_nominates_nothing_without_a_confirmed_key(
    is_key: MagicMock | None,
) -> None:
    column = {"name": "ZoneName", "data_type": "VARCHAR"}

    assert (
        same_name_rule_tables(
            column, _SESSIONS, _COLUMN_TABLES, is_unique=False, is_key=is_key
        )
        == []
    )
