# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Table-derived SqlAttribute extraction: prompt input and post-LLM filters."""

from __future__ import annotations

from typing import Any

import pytest
from pytest import MonkeyPatch

from auto_ontology.semantic import sql_attribute_extractor as extractor
from auto_ontology.semantic.models import (
    SqlAttributeExtractionResult,
    SqlAttributeProposal,
)

TABLE = {"id": "t1", "name": "orderlines"}
TERM = {"name": "Order Line", "description": "One line of an order"}
COLUMNS = [
    {"name": "unitprice", "data_type": "numeric", "sample_values": [10, 12.5]},
    {"name": "unitcost", "data_type": "numeric"},
    {"name": "status", "data_type": "text", "sample_values": '["Shipped", "Open"]'},
]


def _proposal(name: str, expression: str) -> SqlAttributeProposal:
    return SqlAttributeProposal(
        question=f"What is the {name}?",
        name=name,
        description=name,
        expression=expression,
    )


def _stub_llm(
    monkeypatch: MonkeyPatch, proposals: list[SqlAttributeProposal]
) -> list[Any]:
    """Return the messages each LLM call received."""
    calls: list[Any] = []
    monkeypatch.setattr(extractor, "get_llm_client", lambda **_k: object())

    def _invoke(_llm: Any, messages: Any, _schema: Any) -> Any:
        calls.append(messages)
        return SqlAttributeExtractionResult(metrics=proposals)

    monkeypatch.setattr(extractor, "invoke_with_structured_output", _invoke)
    return calls


def _run(columns: list[dict[str, Any]] = COLUMNS) -> list[str]:
    return [
        p.name for p in extractor.extract_sql_attributes(TABLE, columns, "sales", TERM)
    ]


def test_fewer_than_two_columns_skips_the_llm(monkeypatch: MonkeyPatch) -> None:
    calls = _stub_llm(monkeypatch, [_proposal("x", "SELECT 1")])

    assert _run(COLUMNS[:1]) == []
    assert calls == []


def test_prompt_lists_columns_with_native_and_json_samples(
    monkeypatch: MonkeyPatch,
) -> None:
    calls = _stub_llm(monkeypatch, [])

    _run()

    prompt = calls[0][1].content
    assert "Table: sales.orderlines" in prompt
    assert "unitprice (numeric) [sample values: 10, 12.5]" in prompt
    assert "status (text) [sample values: 'Shipped', 'Open']" in prompt


def test_good_metric_survives(monkeypatch: MonkeyPatch) -> None:
    _stub_llm(
        monkeypatch,
        [
            _proposal(
                "Order Line Gross Margin",
                "SELECT (sales.orderlines.unitprice - sales.orderlines.unitcost) "
                '/ NULLIF(sales.orderlines.unitprice, 0) AS "Gross Margin" '
                "FROM sales.orderlines",
            )
        ],
    )

    assert _run() == ["Order Line Gross Margin"]


def test_duplicate_expressions_are_dropped(monkeypatch: MonkeyPatch) -> None:
    sql = "SELECT a.b.unitprice - a.b.unitcost AS m FROM a.b"
    _stub_llm(monkeypatch, [_proposal("one", sql), _proposal("two", sql.upper())])

    assert _run() == ["one"]


def test_differently_formatted_duplicates_are_dropped(
    monkeypatch: MonkeyPatch,
) -> None:
    _stub_llm(
        monkeypatch,
        [
            _proposal("one", _MARGIN + "status = 'Open'"),
            _proposal(
                "two",
                "select  unitprice-unitcost as X\nfrom sales.orderlines "
                "where STATUS = 'Open'",
            ),
        ],
    )

    assert _run() == ["one"]


def test_expressions_differing_only_in_a_literal_are_kept(
    monkeypatch: MonkeyPatch,
) -> None:
    columns = [
        *COLUMNS[:2],
        {"name": "status", "data_type": "text", "sample_values": ["Open", "OPEN"]},
    ]
    _stub_llm(
        monkeypatch,
        [
            _proposal("one", _MARGIN + "status = 'Open'"),
            _proposal("two", _MARGIN + "status = 'OPEN'"),
        ],
    )

    assert _run(columns) == ["one", "two"]


@pytest.mark.parametrize(
    "expression",
    [
        'SELECT unitprice AS "Price" FROM sales.orderlines',
        "SELECT LENGTH(status) - LENGTH(unitcost) AS x FROM sales.orderlines",
        "SELECT unitprice / year AS x FROM sales.orderlines",
        "SELECT unitprice / EXTRACT(month FROM orderdate) AS x FROM sales.orderlines",
        "SELECT validto - valid_from AS x FROM sales.orderlines",
        "SELECT unitprice - unitcost AS x FROM sales.orderlines "
        "WHERE status = 'Cancelled'",
    ],
    ids=[
        "single-column-alias",
        "length-arithmetic",
        "year-divisor",
        "month-divisor",
        "validfrom-validto",
        "unsampled-where-literal",
    ],
)
def test_filtered_proposals_are_dropped(
    monkeypatch: MonkeyPatch, expression: str
) -> None:
    _stub_llm(monkeypatch, [_proposal("bad", expression)])

    assert _run() == []


_MARGIN = "SELECT unitprice - unitcost AS x FROM sales.orderlines WHERE "


@pytest.mark.parametrize(
    "where",
    [
        "sales.orderlines.status = 'Shipped'",
        "'Shipped' = status",
        "status IN ('Open', 'Shipped') AND unitprice <> 12.5",
        "unitprice = 10",
        "unitprice = 10.0",
        "unitcost > 0",
        "unitcost > -5",
        "status = ('Shipped')",
    ],
    ids=[
        "qualified",
        "literal-first",
        "in-and-numeric",
        "numeric-eq",
        "numeric-eq-other-form",
        "range",
        "negative-range",
        "parenthesized-string",
    ],
)
def test_where_literal_backed_by_its_columns_samples_survives(
    monkeypatch: MonkeyPatch, where: str
) -> None:
    _stub_llm(monkeypatch, [_proposal("Margin", _MARGIN + where)])

    assert _run() == ["Margin"]


@pytest.mark.parametrize(
    "where",
    [
        "status = 'shipped'",
        "status = '10'",
        "unitprice = '10'",
        "unitcost = 5",
        "status IN ('Open', 'Cancelled')",
        "LOWER(status) = 'Shipped'",
        "status LIKE 'Ship%'",
        "unitprice = -10",
        "unitprice IN (10, -999)",
        "unitprice = 10.000000000000001",
        "unitprice = (999)",
        "(unitprice) = 999",
        "unitprice = -(999)",
    ],
    ids=[
        "case-mismatch",
        "another-columns-sample",
        "string-vs-numeric-sample",
        "unsampled-column",
        "one-in-value-unsampled",
        "wrapped-column",
        "untied-string-literal",
        "negative-number",
        "negative-in-value",
        "float-precision",
        "parenthesized-number",
        "parenthesized-column",
        "negated-parenthesized-number",
    ],
)
def test_where_literal_not_in_its_columns_samples_is_dropped(
    monkeypatch: MonkeyPatch, where: str
) -> None:
    _stub_llm(monkeypatch, [_proposal("Margin", _MARGIN + where)])

    assert _run() == []


def test_negative_sample_matches_negative_literal(monkeypatch: MonkeyPatch) -> None:
    columns = [
        {"name": "unitprice", "data_type": "numeric", "sample_values": [-1]},
        COLUMNS[1],
    ]
    _stub_llm(monkeypatch, [_proposal("Margin", _MARGIN + "unitprice = -1")])

    assert _run(columns) == ["Margin"]


def test_large_integers_are_compared_exactly(monkeypatch: MonkeyPatch) -> None:
    columns = [
        {"name": "unitprice", "data_type": "bigint", "sample_values": [2**53]},
        COLUMNS[1],
    ]
    _stub_llm(
        monkeypatch,
        [_proposal("Margin", _MARGIN + f"unitprice = {2**53 + 1}")],
    )

    assert _run(columns) == []


@pytest.mark.parametrize(
    ("where", "kept"),
    [("status = 'Cancelled'", False), ("status = 'Shipped'", True)],
    ids=["unsampled", "sampled"],
)
def test_where_in_a_subquery_is_validated(
    monkeypatch: MonkeyPatch, where: str, kept: bool
) -> None:
    sql = (
        "SELECT o.unitprice - o.unitcost AS x "
        f"FROM (SELECT * FROM sales.orderlines WHERE {where}) AS o"
    )
    _stub_llm(monkeypatch, [_proposal("Margin", sql)])

    assert _run() == (["Margin"] if kept else [])


def test_untokenizable_proposal_does_not_drop_the_others(
    monkeypatch: MonkeyPatch,
) -> None:
    good = (
        "SELECT sales.orderlines.unitprice - sales.orderlines.unitcost AS m "
        "FROM sales.orderlines"
    )
    _stub_llm(
        monkeypatch,
        [
            _proposal("broken", _MARGIN + "status = 'Shipped"),
            _proposal("good", good),
        ],
    )

    assert _run() == ["good"]


def test_llm_failure_raises(monkeypatch: MonkeyPatch) -> None:
    """A failed call is not reported as an empty proposal list."""
    monkeypatch.setattr(extractor, "get_llm_client", lambda **_k: object())
    monkeypatch.setattr(extractor, "invoke_with_structured_output", lambda *_a: None)

    with pytest.raises(extractor.SqlAttributeExtractionFailed):
        _run()


def test_zero_proposals_is_not_a_failure(monkeypatch: MonkeyPatch) -> None:
    _stub_llm(monkeypatch, [])

    assert _run() == []


# Integer division (#1111): SQLite and Postgres truncate int / int, so a ratio
# of two integer columns must not be stored as written.

_INT_COLUMNS = [
    {"name": "h", "data_type": "INTEGER"},
    {"name": "ab", "data_type": "integer"},
    {"name": "w", "data_type": "bigint"},
    {"name": "l", "data_type": "INT"},
    {"name": "price", "data_type": "numeric"},
]


def _run_expressions(
    monkeypatch: MonkeyPatch,
    expressions: list[str],
    columns: list[dict[str, Any]] = _INT_COLUMNS,
    dialect: str | None = None,
) -> list[str]:
    _stub_llm(
        monkeypatch,
        [_proposal(f"metric {i}", sql) for i, sql in enumerate(expressions)],
    )
    proposals = extractor.extract_sql_attributes(
        TABLE, columns, "sales", TERM, dialect=dialect
    )
    return [p.expression for p in proposals]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        (
            'SELECT h / NULLIF(ab, 0) AS "Batting Average" FROM sales.batting',
            'SELECT 1.0 * (h) / NULLIF(ab, 0) AS "Batting Average" FROM sales.batting',
        ),
        (
            "SELECT w / NULLIF(w + l, 0) AS x FROM sales.batting",
            "SELECT 1.0 * (w) / NULLIF(w + l, 0) AS x FROM sales.batting",
        ),
        (
            "SELECT (h - w) / NULLIF(ab, 0) AS x FROM sales.batting",
            "SELECT 1.0 * (h - w) / NULLIF(ab, 0) AS x FROM sales.batting",
        ),
        (
            "SELECT h / 2 AS x FROM sales.batting",
            "SELECT 1.0 * (h) / 2 AS x FROM sales.batting",
        ),
        (
            "SELECT (h / ab) / w AS x FROM sales.batting",
            "SELECT (1.0 * (h) / ab) / w AS x FROM sales.batting",
        ),
        (
            "SELECT CASE WHEN ab > 0 THEN h ELSE 0 END / ab AS x FROM sales.batting",
            "SELECT 1.0 * (CASE WHEN ab > 0 THEN h ELSE 0 END) / ab AS x "
            "FROM sales.batting",
        ),
        (
            "SELECT COALESCE(h, 0) / NULLIF(ab, 0) AS x FROM sales.batting",
            "SELECT 1.0 * (COALESCE(h, 0)) / NULLIF(ab, 0) AS x FROM sales.batting",
        ),
    ],
    ids=[
        "nullif",
        "sum-denominator",
        "arithmetic-numerator",
        "literal",
        "nested",
        "case-numerator",
        "coalesce-numerator",
    ],
)
def test_integer_division_is_rewritten_fractional(
    monkeypatch: MonkeyPatch, expression: str, expected: str
) -> None:
    assert _run_expressions(monkeypatch, [expression]) == [expected]


def test_rewritten_ratio_runs_fractional_on_sqlite(
    monkeypatch: MonkeyPatch,
) -> None:
    import sqlite3

    (expression,) = _run_expressions(
        monkeypatch, ["SELECT h / NULLIF(ab, 0) AS x FROM batting"]
    )
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE batting (h INTEGER, ab INTEGER)")
    conn.executemany("INSERT INTO batting VALUES (?, ?)", [(1, 4), (1, 2)])

    assert [row[0] for row in conn.execute(expression)] == [0.25, 0.5]


@pytest.mark.parametrize(
    "expression",
    [
        "SELECT CAST(h AS REAL) / ab AS x FROM sales.batting",
        "SELECT 1.0 * h / ab AS x FROM sales.batting",
        "SELECT price / ab AS x FROM sales.batting",
        "SELECT h / price AS x FROM sales.batting",
        "SELECT h / 2.0 AS x FROM sales.batting",
        "SELECT h / mystery AS x FROM sales.batting",
        "SELECT mystery / ab AS x FROM sales.batting",
    ],
    ids=[
        "already-cast",
        "already-fractional",
        "numeric-numerator",
        "numeric-denominator",
        "decimal-literal",
        "unknown-denominator",
        "unknown-numerator",
    ],
)
def test_fractional_or_unknown_division_is_left_as_written(
    monkeypatch: MonkeyPatch, expression: str
) -> None:
    assert _run_expressions(monkeypatch, [expression]) == [expression]


def test_rewrite_collapses_duplicates(monkeypatch: MonkeyPatch) -> None:
    expressions = _run_expressions(
        monkeypatch,
        [
            "SELECT h / ab AS x FROM sales.batting",
            "SELECT 1.0 * (h) / ab AS x FROM sales.batting",
        ],
    )

    assert expressions == ["SELECT 1.0 * (h) / ab AS x FROM sales.batting"]


def test_prompt_tells_the_model_to_avoid_integer_division(
    monkeypatch: MonkeyPatch,
) -> None:
    calls = _stub_llm(monkeypatch, [])

    _run(_INT_COLUMNS)

    assert "truncate" in calls[0][0].content
    assert "integer / integer" in calls[0][0].content


def test_rewrite_preserves_postgres_json_and_types(
    monkeypatch: MonkeyPatch,
) -> None:
    expressions = _run_expressions(
        monkeypatch,
        [
            "SELECT (payload->>'qty')::int / NULLIF(ab, 0) AS x FROM sales.batting",
            "SELECT h / ab + CAST(w AS DOUBLE PRECISION) AS x FROM sales.batting",
        ],
        dialect="postgres",
    )

    assert "->> 'qty'" in expressions[0]
    assert "JSON_EXTRACT_SCALAR" not in expressions[0]
    assert expressions[0].startswith("SELECT 1.0 * (")
    assert "DOUBLE PRECISION" in expressions[1]
    assert expressions[1].startswith("SELECT 1.0 * (h) / ab")


def test_rewrite_skips_dialect_sql_it_cannot_reprint(
    monkeypatch: MonkeyPatch,
) -> None:
    # With no dialect known, reprinting would mangle ->> into a function
    # Postgres does not have; leaving the metric as written is safer.
    expression = "SELECT (payload->>'qty')::int / NULLIF(ab, 0) AS x FROM sales.batting"

    assert _run_expressions(monkeypatch, [expression]) == [expression]


def test_no_rewrite_where_division_is_already_fractional(
    monkeypatch: MonkeyPatch,
) -> None:
    expression = "SELECT h / NULLIF(ab, 0) AS x FROM sales.batting"

    assert _run_expressions(monkeypatch, [expression], dialect="mysql") == [expression]
