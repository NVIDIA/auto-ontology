# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Starter questions come from the semantic layer, never from fixed text."""

from __future__ import annotations

from dataclasses import replace

import pytest

from auto_ontology.server.chat import starters
from auto_ontology.server.chat.starters import (
    _Attr,
    _family,
    _measure_score,
    build_starters,
)


def _attr(term: str, name: str, datatype: str, table: str) -> _Attr:
    return _Attr(term, name, datatype, table, name.lower().replace(" ", ""))


# invoice_line -> invoice -> customer, and invoice_line -> package_type
_ATTRS = [
    _attr("Invoice Line", "Extended Price", "numeric", "lines"),
    _attr("Invoice Line", "Line Profit", "numeric", "lines"),
    _attr("Invoice Line", "Invoice Line ID", "integer", "lines"),
    _attr("Sales Invoice", "Invoice Date", "date", "invoices"),
    _attr("Customer", "Customer Name", "character varying", "customers"),
    _attr("Package Type", "Package Type Name", "character varying", "packages"),
    _attr("Sales Payment", "Payment Amount", "numeric", "payments"),
    _attr("Sales Payment", "Payment Date", "date", "payments"),
    _attr("Product", "Product Name", "character varying", "products"),
]
_GRAPH = {
    "lines": {"invoices", "packages", "products"},
    "invoices": {"lines", "customers", "payments"},
    "customers": {"invoices"},
    "packages": {"lines"},
    "products": {"lines"},
    "payments": {"invoices"},
}


def test_one_question_per_visual_built_from_the_schema() -> None:
    questions = build_starters(_ATTRS, _GRAPH)

    assert [q.kind for q in questions] == ["trend", "ranking", "comparison", "kpi"]
    by_kind = {q.kind: q.text for q in questions}
    assert by_kind["trend"] == "Show monthly sales payment amount over time"
    assert by_kind["ranking"].startswith("Top 10 ")
    assert "invoice line extended price" in by_kind["ranking"]
    assert by_kind["comparison"].endswith("by package type and year")
    assert by_kind["kpi"].startswith("How many ") and by_kind["kpi"].endswith(
        " are there?"
    )


@pytest.mark.parametrize(
    ("number_type", "date_type", "text_type"),
    [
        ("int", "datetime", "varchar"),
        ("tinyint", "timestamp", "char"),
        ("mediumint", "datetime", "text"),
        ("double", "timestamp", "varchar"),
        ("float", "datetime", "varchar"),
    ],
)
def test_mysql_catalog_types_produce_the_same_questions(
    number_type: str, date_type: str, text_type: str
) -> None:
    aliases = {
        "numeric": number_type,
        "integer": "int",
        "date": date_type,
        "character varying": text_type,
    }
    attrs = [replace(a, datatype=aliases[a.datatype]) for a in _ATTRS]

    assert build_starters(attrs, _GRAPH) == build_starters(_ATTRS, _GRAPH)


@pytest.mark.parametrize(
    ("number_type", "date_type", "text_type", "id_type"),
    [
        # BigQuery, Snowflake, Databricks, ClickHouse, Oracle, Fabric,
        # Athena/Trino and HeavyDB spellings, as their connectors report them. Matching
        # only the Postgres/MySQL names left these catalogs with few starters
        # or none.
        ("float64", "timestamp", "string", "int64"),
        ("number(12,2)", "timestamp_ntz", "text", "number(38,0)"),
        ("decimal(18,2)", "timestamp", "string", "bigint"),
        ("nullable(decimal(18,2))", "datetime", "lowcardinality(string)", "int64"),
        ("number", "timestamp(6)", "varchar2", "number"),
        ("decimal(18,2)", "datetime2", "nvarchar", "bigint"),
        ("decimal(10,2)", "timestamp(3)", "varchar(255)", "bigint"),
        ("decimal", "timestamp", "str", "bigint"),
    ],
)
def test_other_catalog_types_produce_the_same_questions(
    number_type: str, date_type: str, text_type: str, id_type: str
) -> None:
    aliases = {
        "numeric": number_type,
        "integer": id_type,
        "date": date_type,
        "character varying": text_type,
    }
    attrs = [replace(a, datatype=aliases[a.datatype]) for a in _ATTRS]

    assert build_starters(attrs, _GRAPH) == build_starters(_ATTRS, _GRAPH)


def test_array_types_are_not_measures_or_labels() -> None:
    for datatype in (
        "numeric[]",
        "decimal(18,2)[]",
        "decimal(18,2)[3]",
        "array<decimal(18,2)>",
    ):
        assert _measure_score(_attr("Stock", "Quantity", datatype, "t")) == 0
    assert _family("decimal(18,2)") == "numeric"
    for datatype in ("string[]", "array<string>", "str[]", "varchar(10)[2]"):
        assert _family(datatype) is None


@pytest.mark.parametrize(
    ("term", "name", "expected"),
    [
        ("Monthly PnL", "Payment Amount", "Show monthly pnl payment amount over time"),
        (
            "Sales Payment",
            "Monthly Amount",
            "Show sales payment monthly amount over time",
        ),
    ],
)
def test_trend_does_not_repeat_monthly_in_named_measure(
    term: str, name: str, expected: str
) -> None:
    attrs = [
        replace(a, term=term, name=name)
        if a.term == "Sales Payment" and a.name == "Payment Amount"
        else a
        for a in _ATTRS
    ]

    by_kind = {q.kind: q.text for q in build_starters(attrs, _GRAPH)}

    assert by_kind["trend"] == expected


def test_nothing_is_asked_that_the_schema_cannot_answer() -> None:
    # Ids are not measures, and with no date there is no trend or comparison.
    attrs = [a for a in _ATTRS if a.datatype != "date"]

    kinds = {q.kind for q in build_starters(attrs, _GRAPH)}

    assert "trend" not in kinds
    assert "comparison" not in kinds


def test_no_semantic_layer_means_no_starters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(starters, "_load", lambda: ([], {}, {}))

    assert starters.fetch_starter_questions() == []


def test_disconnected_tables_are_not_joined() -> None:
    questions = build_starters(_ATTRS, {})

    # Without foreign keys no entity or category is reachable from a measure's
    # table, so only the questions that need no join remain.
    assert {q.kind for q in questions} == {"trend", "kpi"}


def test_integer_quantities_are_measures_but_integer_keys_are_not() -> None:
    assert _measure_score(_attr("Stock", "Quantity", "integer", "t")) > 0
    assert _measure_score(_attr("Stock", "Quantity", "numeric", "t")) > 0
    # A camelCase key must not rank as a "sales" measure just because it is an integer.
    assert _measure_score(_attr("Sales", "salesRegionId", "integer", "t")) == 0
    assert _measure_score(_attr("Sales", "Sales Region ID", "integer", "t")) == 0


def test_order_measures_stay_eligible_but_ordering_metadata_does_not() -> None:
    for name in ("Order Total", "Order Amount", "Order Quantity"):
        assert _measure_score(_attr("Sales Order", name, "numeric", "t")) > 0, name
    for name in ("Sort Order", "Display Order"):
        assert _measure_score(_attr("Sales Order", name, "integer", "t")) == 0, name


def test_comparison_keeps_the_selected_category_of_an_entity() -> None:
    attrs = [a for a in _ATTRS if a.term != "Package Type"] + [
        _attr("Customer", "Customer Region", "character varying", "customers")
    ]

    by_kind = {q.kind: q.text for q in build_starters(attrs, _GRAPH)}

    assert by_kind["comparison"].endswith("by customer region and year")
