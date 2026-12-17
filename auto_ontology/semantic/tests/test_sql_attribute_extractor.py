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
    dialect: str | None = "postgres",
) -> list[str]:
    _stub_llm(
        monkeypatch,
        [_proposal(f"metric {i}", sql) for i, sql in enumerate(expressions)],
    )
    proposals = extractor.extract_sql_attributes(
        {"id": "t1", "name": "batting"}, columns, "sales", TERM, dialect=dialect
    )
    return [p.expression for p in proposals]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        (
            'SELECT h / NULLIF(ab, 0) AS "Batting Average" FROM sales.batting',
            'SELECT 1.0 * h / NULLIF(ab, 0) AS "Batting Average" FROM sales.batting',
        ),
        (
            "SELECT w / NULLIF(w + l, 0) AS x FROM sales.batting",
            "SELECT 1.0 * w / NULLIF(w + l, 0) AS x FROM sales.batting",
        ),
        (
            "SELECT (h - w) / NULLIF(ab, 0) AS x FROM sales.batting",
            "SELECT 1.0 * (h - w) / NULLIF(ab, 0) AS x FROM sales.batting",
        ),
        (
            "SELECT h / 2 AS x FROM sales.batting",
            "SELECT 1.0 * h / 2 AS x FROM sales.batting",
        ),
        (
            "SELECT (h / ab) / w AS x FROM sales.batting",
            "SELECT (1.0 * h / ab) / w AS x FROM sales.batting",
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
        monkeypatch, ["SELECT h / NULLIF(ab, 0) AS x FROM batting"], dialect="sqlite"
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


def test_rewrite_keeps_both_spellings_for_the_catalog(monkeypatch: MonkeyPatch) -> None:
    # Dedupe is on the as-proposed text, as before the rewrite: if the
    # first proposal cannot be stored (name conflict, legacy preflight),
    # the explicitly fractional second one must still reach the catalog,
    # which rejects it as an expression duplicate only if the first
    # was actually created.
    expressions = _run_expressions(
        monkeypatch,
        [
            "SELECT h / ab AS x FROM sales.batting",
            "SELECT 1.0 * h / ab AS x FROM sales.batting",
        ],
    )

    assert expressions == [
        "SELECT 1.0 * h / ab AS x FROM sales.batting",
        "SELECT 1.0 * h / ab AS x FROM sales.batting",
    ]


def test_prompt_tells_the_model_to_avoid_integer_division(
    monkeypatch: MonkeyPatch,
) -> None:
    calls = _stub_llm(monkeypatch, [])

    extractor.extract_sql_attributes(
        TABLE, _INT_COLUMNS, "sales", TERM, dialect="postgres"
    )

    assert "truncate" in calls[0][0].content
    assert "integer / integer" in calls[0][0].content
    # Scoped to fractional ratios: a model-written 1.0 * in a date offset
    # is a Postgres type error the rewrite guard cannot undo.
    assert "day offsets" in calls[0][0].content
    assert "must stay an integer" in calls[0][0].content
    # Whole-unit quotients need an explicit spelling: a bare integer
    # ratio is treated as fractional, so the model must write an
    # integer CAST (with NULLIF, so a zero divisor cannot error) when
    # truncation is the intent.
    assert "CAST(a / NULLIF(b, 0) AS INTEGER)" in calls[0][0].content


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
    assert expressions[1].startswith("SELECT 1.0 * h / ab")


def test_rewrite_skips_dialect_sql_it_cannot_reprint(
    monkeypatch: MonkeyPatch,
) -> None:
    # With no dialect known the rewrite is skipped entirely; leaving the
    # metric as written is safer than guessing the engine's semantics.
    expression = "SELECT (payload->>'qty')::int / NULLIF(ab, 0) AS x FROM sales.batting"

    assert _run_expressions(monkeypatch, [expression], dialect=None) == [expression]


def test_no_rewrite_where_division_is_already_fractional(
    monkeypatch: MonkeyPatch,
) -> None:
    expression = "SELECT h / NULLIF(ab, 0) AS x FROM sales.batting"

    assert _run_expressions(monkeypatch, [expression], dialect="mysql") == [expression]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        (
            "SELECT h / ab AS x FROM sales.batting WHERE h / ab = 0",
            "SELECT 1.0 * h / ab AS x FROM sales.batting WHERE h / ab = 0",
        ),
        (
            "SELECT h / ab AS x FROM sales.batting JOIN sales.teams ON h / ab = 0",
            "SELECT 1.0 * h / ab AS x FROM sales.batting "
            "JOIN sales.teams ON h / ab = 0",
        ),
        (
            "SELECT h / ab AS x FROM sales.batting "
            "GROUP BY h / ab HAVING h / ab = 0 ORDER BY h / ab",
            "SELECT h / ab AS x FROM sales.batting "
            "GROUP BY h / ab HAVING h / ab = 0 ORDER BY h / ab",
        ),
        (
            "SELECT CASE WHEN h / ab = 0 THEN w / ab ELSE h / ab END AS x "
            "FROM sales.batting",
            "SELECT CASE WHEN h / ab = 0 THEN 1.0 * w / ab "
            "ELSE 1.0 * h / ab END AS x FROM sales.batting",
        ),
        (
            "SELECT (SELECT h / ab FROM sales.batting WHERE h / ab = 0) AS x "
            "FROM sales.batting",
            "SELECT (SELECT h / ab FROM sales.batting "
            "WHERE h / ab = 0) AS x FROM sales.batting",
        ),
        (
            "SELECT h / ab AS x FROM sales.batting "
            "UNION ALL SELECT w / ab AS x FROM sales.batting WHERE h / ab = 0",
            "SELECT h / ab AS x FROM sales.batting "
            "UNION ALL SELECT w / ab AS x FROM sales.batting "
            "WHERE h / ab = 0",
        ),
        (
            "SELECT CASE h / ab WHEN 0 THEN w / ab ELSE h / ab END AS x "
            "FROM sales.batting",
            "SELECT CASE h / ab WHEN 0 THEN 1.0 * w / ab "
            "ELSE 1.0 * h / ab END AS x FROM sales.batting",
        ),
        (
            "SELECT CASE WHEN h / ab THEN w / ab ELSE h / ab END AS x "
            "FROM sales.batting",
            "SELECT CASE WHEN h / ab THEN 1.0 * w / ab "
            "ELSE 1.0 * h / ab END AS x FROM sales.batting",
        ),
        (
            "SELECT SUM(h / ab) OVER (PARTITION BY h / ab) AS x FROM sales.batting",
            "SELECT SUM(1.0 * h / ab) OVER (PARTITION BY h / ab) AS x "
            "FROM sales.batting",
        ),
        (
            "SELECT SUM(h / ab) FILTER (WHERE h / ab = 0) AS x FROM sales.batting",
            "SELECT SUM(1.0 * h / ab) FILTER(WHERE h / ab = 0) AS x FROM sales.batting",
        ),
        (
            "SELECT SUM(h) / SUM(ab) AS x FROM sales.batting GROUP BY w",
            "SELECT 1.0 * (SUM(h)) / SUM(ab) AS x FROM sales.batting GROUP BY w",
        ),
        # A projection referenced outside the projection list is left
        # alone: rewriting it would change grouping or row selection
        # (SQLite allows aliases in WHERE), or break GROUP BY / DISTINCT
        # expression matching on Postgres.
        (
            "SELECT h / NULLIF(ab, 0) AS x FROM sales.batting WHERE x > 0",
            "SELECT h / NULLIF(ab, 0) AS x FROM sales.batting WHERE x > 0",
        ),
        (
            "SELECT h / ab AS x FROM sales.batting GROUP BY x",
            "SELECT h / ab AS x FROM sales.batting GROUP BY x",
        ),
        (
            "SELECT h / ab AS x FROM sales.batting GROUP BY 1",
            "SELECT h / ab AS x FROM sales.batting GROUP BY 1",
        ),
        (
            "SELECT DISTINCT h / ab AS x FROM sales.batting ORDER BY h / ab",
            "SELECT DISTINCT h / ab AS x FROM sales.batting ORDER BY h / ab",
        ),
        (
            "SELECT h / ab AS x FROM sales.batting ORDER BY x LIMIT 5",
            "SELECT h / ab AS x FROM sales.batting ORDER BY x LIMIT 5",
        ),
        (
            "WITH c AS (SELECT h / ab AS r FROM sales.batting) SELECT r AS x FROM c",
            "WITH c AS (SELECT h / ab AS r FROM sales.batting) SELECT r AS x FROM c",
        ),
        (
            "SELECT r AS x FROM (SELECT h / ab AS r FROM sales.batting) s WHERE r > 0",
            "SELECT r AS x FROM (SELECT h / ab AS r FROM sales.batting) s WHERE r > 0",
        ),
        (
            "SELECT DISTINCT ON (1) h / ab AS x, w FROM sales.batting ORDER BY 1, w",
            "SELECT DISTINCT ON (1) h / ab AS x, w FROM sales.batting ORDER BY 1, w",
        ),
    ],
    ids=[
        "where",
        "join",
        "group-having-order",
        "case-condition",
        "scalar-subquery",
        "union",
        "case-operand",
        "case-when-numeric",
        "window-partition",
        "filter",
        "aggregate-group-by-other",
        "alias-in-where",
        "alias-in-group-by",
        "ordinal-in-group-by",
        "distinct-order-by",
        "alias-order-by-limit",
        "cte",
        "derived-table",
        "distinct-on-ordinal",
    ],
)
def test_rewrite_preserves_row_selection_logic(
    monkeypatch: MonkeyPatch, expression: str, expected: str
) -> None:
    # Only the metric calculation in the projection is normalised. A
    # predicate that treats a quotient below one as zero must keep matching
    # the same rows it matched as written.
    assert _run_expressions(monkeypatch, [expression]) == [expected]


def test_predicate_only_division_is_left_as_written(
    monkeypatch: MonkeyPatch,
) -> None:
    expression = "SELECT h AS x FROM sales.batting WHERE h / ab = 0"

    assert _run_expressions(monkeypatch, [expression]) == [expression]


def test_unknown_dialect_logs_a_warning(
    monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    expression = "SELECT h / NULLIF(ab, 0) AS x FROM sales.batting"

    with caplog.at_level("WARNING", logger=extractor.__name__):
        expressions = _run_expressions(
            monkeypatch, [expression], dialect="not-a-dialect"
        )

    assert expressions == [expression]
    assert any(
        record.levelname == "WARNING"
        and record.name == extractor.__name__
        and "not-a-dialect" in record.getMessage()
        for record in caplog.records
    )


def test_iif_condition_is_preserved_on_sqlite(
    monkeypatch: MonkeyPatch,
) -> None:
    expression = "SELECT IIF(h / ab = 0, w / ab, h / ab) AS x FROM sales.batting"

    assert _run_expressions(monkeypatch, [expression], dialect="sqlite") == [
        "SELECT IIF(h / ab = 0, 1.0 * w / ab, 1.0 * h / ab) AS x FROM sales.batting"
    ]


@pytest.mark.parametrize(
    "expression",
    [
        "SELECT h / ab AS x FROM sales.batting GROUP BY h / ab",
        "SELECT DISTINCT h / ab AS x FROM sales.batting ORDER BY h / ab",
    ],
    ids=["group-by", "distinct-order-by"],
)
def test_postgres_group_and_distinct_matching_is_preserved(
    monkeypatch: MonkeyPatch, expression: str
) -> None:
    # Rewriting only the projection would break Postgres expression
    # matching for GROUP BY and SELECT DISTINCT ... ORDER BY.
    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [
        expression
    ]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        (
            "SELECT ROUND(h / ab, w / ab) AS x FROM sales.batting",
            "SELECT ROUND(1.0 * h / ab, w / ab) AS x FROM sales.batting",
        ),
        (
            "SELECT LAG(h, w / ab) OVER (ORDER BY w) AS x FROM sales.batting",
            "SELECT LAG(h, w / ab) OVER (ORDER BY w) AS x FROM sales.batting",
        ),
        (
            "SELECT LEAD(h, w / ab) OVER (ORDER BY w) AS x FROM sales.batting",
            "SELECT LEAD(h, w / ab) OVER (ORDER BY w) AS x FROM sales.batting",
        ),
        (
            "SELECT (b.h) / b.ab AS x FROM sales.batting AS b GROUP BY b.h / b.ab",
            "SELECT (b.h) / b.ab AS x FROM sales.batting AS b GROUP BY b.h / b.ab",
        ),
        (
            "SELECT DISTINCT h / ab AS x FROM sales.batting",
            "SELECT DISTINCT h / ab AS x FROM sales.batting",
        ),
        (
            "SELECT DISTINCT ON (w) h / ab AS x, l FROM sales.batting ORDER BY w, x, l",
            "SELECT DISTINCT ON (w) h / ab AS x, l FROM sales.batting ORDER BY w, x, l",
        ),
        (
            "SELECT h / ab AS x FROM sales.batting INTERSECT SELECT 0",
            "SELECT h / ab AS x FROM sales.batting INTERSECT SELECT 0",
        ),
        (
            "SELECT h / ab AS x FROM sales.batting EXCEPT SELECT 0",
            "SELECT h / ab AS x FROM sales.batting EXCEPT SELECT 0",
        ),
        (
            "SELECT h / ab AS x FROM sales.batting UNION SELECT h / ab "
            "FROM sales.batting",
            "SELECT h / ab AS x FROM sales.batting UNION SELECT h / ab "
            "FROM sales.batting",
        ),
        (
            "SELECT h / ab AS x FROM sales.batting UNION ALL SELECT h / ab "
            "FROM sales.batting ORDER BY h / ab",
            "SELECT h / ab AS x FROM sales.batting UNION ALL SELECT h / ab "
            "FROM sales.batting ORDER BY h / ab",
        ),
        (
            "SELECT batting.*, h / ab AS x FROM sales.batting ORDER BY 4, w LIMIT 1",
            "SELECT batting.*, h / ab AS x FROM sales.batting ORDER BY 4, w LIMIT 1",
        ),
    ],
    ids=[
        "round-decimals",
        "lag-offset",
        "lead-offset",
        "qualified-paren-group-by",
        "plain-distinct",
        "distinct-on-order-alias",
        "intersect",
        "except",
        "union-distinct",
        "union-all-order-by-expression",
        "wildcard-ordinal",
    ],
)
def test_rewrite_preserves_type_and_set_semantics(
    monkeypatch: MonkeyPatch, expression: str, expected: str
) -> None:
    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [expected]


def test_rewrite_keeps_prompt_spelling_for_the_catalog(
    monkeypatch: MonkeyPatch,
) -> None:
    expressions = _run_expressions(
        monkeypatch,
        [
            "SELECT h / ab AS x FROM sales.batting",
            "SELECT 1.0 * h / ab AS x FROM sales.batting",
        ],
    )

    assert expressions == [
        "SELECT 1.0 * h / ab AS x FROM sales.batting",
        "SELECT 1.0 * h / ab AS x FROM sales.batting",
    ]


def test_date_offset_division_is_left_as_written(
    monkeypatch: MonkeyPatch,
) -> None:
    # Postgres adds an integer to a date, not the numeric a rewrite makes.
    columns = [*_INT_COLUMNS, {"name": "game_date", "data_type": "date"}]
    expressions = [
        "SELECT game_date + h / ab AS x FROM sales.batting",
        "SELECT CURRENT_DATE + h / ab AS x FROM sales.batting",
    ]

    assert (
        _run_expressions(monkeypatch, expressions, columns, dialect="postgres")
        == expressions
    )


@pytest.mark.parametrize(
    "expression",
    [
        "SELECT ARRAY_AGG(DISTINCT h / ab ORDER BY h / ab) AS x FROM sales.batting",
        "SELECT COUNT(DISTINCT h / ab) AS x FROM sales.batting",
        "SELECT CAST(h / ab AS INTEGER) AS x FROM sales.batting",
        "SELECT (h / ab)::int AS x FROM sales.batting",
    ],
    ids=["array-agg-distinct", "count-distinct", "cast-int", "cast-int-shorthand"],
)
def test_aggregate_distinct_and_int_cast_are_left_as_written(
    monkeypatch: MonkeyPatch, expression: str
) -> None:
    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [
        expression
    ]


def test_nested_date_offset_division_is_left_as_written(
    monkeypatch: MonkeyPatch,
) -> None:
    columns = [*_INT_COLUMNS, {"name": "game_date", "data_type": "date"}]
    expressions = [
        "SELECT game_date + 1 + h / ab AS x FROM sales.batting",
        "SELECT MAX(game_date) + h / ab AS x FROM sales.batting",
    ]

    assert (
        _run_expressions(monkeypatch, expressions, columns, dialect="postgres")
        == expressions
    )


def test_unknown_date_offset_division_is_left_as_written(
    monkeypatch: MonkeyPatch,
) -> None:
    columns = [*_INT_COLUMNS, {"name": "game_date", "data_type": "date"}]
    expressions = [
        "SELECT MAX(game_date) OVER (PARTITION BY w) + h / ab AS x FROM sales.batting",
        "SELECT TO_DATE(status, 'YYYY-MM-DD') + h / ab AS x FROM sales.batting",
        "SELECT GREATEST(game_date, CURRENT_DATE) + h / ab AS x FROM sales.batting",
        "SELECT o.start_date + h / ab AS x FROM sales.batting",
    ]

    assert (
        _run_expressions(monkeypatch, expressions, columns, dialect="postgres")
        == expressions
    )


def test_ratio_added_to_a_number_is_still_rewritten(
    monkeypatch: MonkeyPatch,
) -> None:
    assert _run_expressions(
        monkeypatch,
        [
            "SELECT h / ab + price AS x FROM sales.batting",
            "SELECT h / ab + w AS x FROM sales.batting",
        ],
        dialect="postgres",
    ) == [
        "SELECT 1.0 * h / ab + price AS x FROM sales.batting",
        "SELECT 1.0 * h / ab + w AS x FROM sales.batting",
    ]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        # Round 3: integer-only consumers and comparison operands are not
        # value positions, so the rewrite must not reach them. The
        # traversal is default-deny: only known numeric value positions
        # are entered, everything else is left as written.
        (
            "SELECT NTILE(h / ab) OVER (ORDER BY w) AS x FROM sales.batting",
            "SELECT NTILE(h / ab) OVER (ORDER BY w) AS x FROM sales.batting",
        ),
        (
            "SELECT h / NULLIF(ab, w / l) AS x FROM sales.batting",
            "SELECT 1.0 * h / NULLIF(ab, w / l) AS x FROM sales.batting",
        ),
        (
            "SELECT NULLIF(h / ab, 0) AS x FROM sales.batting",
            "SELECT NULLIF(h / ab, 0) AS x FROM sales.batting",
        ),
        (
            "SELECT w << (h / ab) AS x FROM sales.batting",
            "SELECT w << (h / ab) AS x FROM sales.batting",
        ),
        (
            "SELECT w % (h / ab) AS x FROM sales.batting",
            "SELECT w % (h / ab) AS x FROM sales.batting",
        ),
        (
            "SELECT GREATEST(h / ab, 0) AS x FROM sales.batting",
            "SELECT GREATEST(h / ab, 0) AS x FROM sales.batting",
        ),
        (
            "SELECT my_udf(h / ab) AS x FROM sales.batting",
            "SELECT my_udf(h / ab) AS x FROM sales.batting",
        ),
        (
            "SELECT TRY_CAST(h / ab AS DOUBLE) AS x FROM sales.batting",
            "SELECT TRY_CAST(h / ab AS DOUBLE) AS x FROM sales.batting",
        ),
        (
            "SELECT LAG(h / ab) OVER (ORDER BY w) AS x FROM sales.batting",
            "SELECT LAG(h / ab) OVER (ORDER BY w) AS x FROM sales.batting",
        ),
        (
            "SELECT h / ab AS x, w FROM sales.batting ORDER BY (1), w LIMIT 1",
            "SELECT h / ab AS x, w FROM sales.batting ORDER BY (1), w LIMIT 1",
        ),
        (
            "SELECT h / ab AS x, w FROM sales.batting ORDER BY 1, w",
            "SELECT h / ab AS x, w FROM sales.batting ORDER BY 1, w",
        ),
        (
            "WITH c AS (SELECT price AS h, ab FROM sales.batting) "
            "SELECT h / ab AS x FROM c",
            "WITH c AS (SELECT price AS h, ab FROM sales.batting) "
            "SELECT h / ab AS x FROM c",
        ),
        (
            "SELECT t.h / t.ab AS x FROM sales.batting "
            "JOIN sales.teams AS t ON t.w = batting.w",
            "SELECT t.h / t.ab AS x FROM sales.batting "
            "JOIN sales.teams AS t ON t.w = batting.w",
        ),
        # Known numeric value positions still rewrite.
        (
            "SELECT ROUND(h / NULLIF(ab, 0), 3) AS x FROM sales.batting",
            "SELECT ROUND(1.0 * h / NULLIF(ab, 0), 3) AS x FROM sales.batting",
        ),
        (
            "SELECT COALESCE(h / NULLIF(ab, 0), 0) AS x FROM sales.batting",
            "SELECT COALESCE(1.0 * h / NULLIF(ab, 0), 0) AS x FROM sales.batting",
        ),
        (
            "SELECT CASE WHEN ab > 0 THEN h / ab END AS x FROM sales.batting",
            "SELECT CASE WHEN ab > 0 THEN 1.0 * h / ab END AS x FROM sales.batting",
        ),
        (
            "SELECT CAST(h / ab AS DECIMAL(10, 4)) AS x FROM sales.batting",
            "SELECT CAST(1.0 * h / ab AS DECIMAL(10, 4)) AS x FROM sales.batting",
        ),
        (
            "SELECT AVG(h / ab) AS x FROM sales.batting",
            "SELECT AVG(1.0 * h / ab) AS x FROM sales.batting",
        ),
        (
            "SELECT b.h / b.ab AS x FROM sales.batting AS b",
            "SELECT 1.0 * b.h / b.ab AS x FROM sales.batting AS b",
        ),
    ],
    ids=[
        "ntile",
        "nullif-guard",
        "nullif-root",
        "bit-shift",
        "modulo",
        "greatest",
        "unknown-function",
        "try-cast",
        "lag-value",
        "parenthesized-ordinal",
        "ordinal-no-limit",
        "cte-shadow",
        "foreign-qualifier",
        "round-value",
        "coalesce-value",
        "case-no-else",
        "cast-fractional",
        "avg-value",
        "own-alias",
    ],
)
def test_rewrite_only_enters_known_value_positions(
    monkeypatch: MonkeyPatch, expression: str, expected: str
) -> None:
    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [expected]


def test_rewrite_preserves_quoted_column_identity(
    monkeypatch: MonkeyPatch,
) -> None:
    # "Price" is a DATE and price is NUMERIC. On Postgres the quoted
    # reference binds the DATE, so it is left as written; the unquoted
    # reference folds to the stored price, so it is numeric and the
    # ratio rewrites, exactly as Postgres binds it.
    columns = [
        *_INT_COLUMNS,
        {"name": "Price", "data_type": "date"},
    ]
    expressions = [
        'SELECT "Price" + h / ab AS x FROM sales.batting',
        "SELECT price + h / ab AS x FROM sales.batting",
    ]

    assert _run_expressions(monkeypatch, expressions, columns, dialect="postgres") == [
        expressions[0],
        "SELECT price + 1.0 * h / ab AS x FROM sales.batting",
    ]


def test_unquoted_postgres_column_never_binds_a_quoted_catalog_name(
    monkeypatch: MonkeyPatch,
) -> None:
    # The catalog has only "Price" NUMERIC, so unquoted price binds a
    # joined table's column on Postgres, never the Term's "Price":
    # typing it numeric could promote a date + integer to the invalid
    # date + numeric. SQLite folds quoted names too, so there the
    # same reference does resolve and rewrites.
    columns = [
        {"name": "h", "data_type": "INTEGER"},
        {"name": "ab", "data_type": "INTEGER"},
        {"name": "Price", "data_type": "numeric"},
    ]
    expression = "SELECT price + h / ab AS x FROM sales.batting"

    assert _run_expressions(monkeypatch, [expression], columns, dialect="postgres") == [
        expression
    ]
    assert _run_expressions(monkeypatch, [expression], columns, dialect="sqlite") == [
        "SELECT price + 1.0 * h / ab AS x FROM sales.batting"
    ]


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        (
            'SELECT "B".h / "B".ab AS x FROM sales.batting AS b '
            'JOIN sales.teams AS "B" ON batting.w = "B".w',
            'SELECT "B".h / "B".ab AS x FROM sales.batting AS b '
            'JOIN sales.teams AS "B" ON batting.w = "B".w',
        ),
        (
            "SELECT other.batting.h / other.batting.ab AS x "
            "FROM sales.batting JOIN other.batting ON batting.w = other.batting.w",
            "SELECT other.batting.h / other.batting.ab AS x "
            "FROM sales.batting JOIN other.batting ON batting.w = other.batting.w",
        ),
        (
            "SELECT sales.batting.h / sales.batting.ab AS x FROM sales.batting",
            "SELECT 1.0 * sales.batting.h / sales.batting.ab AS x FROM sales.batting",
        ),
    ],
    ids=["quoted-alias", "foreign-schema", "own-schema"],
)
def test_rewrite_preserves_qualifier_identity(
    monkeypatch: MonkeyPatch, expression: str, expected: str
) -> None:
    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [expected]


@pytest.mark.parametrize("dialect", ["trino", "tsql", "fabric", "mysql", None])
def test_no_rewrite_outside_postgres_and_sqlite(
    monkeypatch: MonkeyPatch, dialect: str | None
) -> None:
    # 1.0 * numerator is only proven fractional on Postgres and SQLite;
    # on Trino/T-SQL decimal scale rules can round the ratio instead.
    expression = "SELECT h / NULLIF(ab, 0) AS x FROM sales.batting"

    assert _run_expressions(monkeypatch, [expression], dialect=dialect) == [expression]


@pytest.mark.parametrize(
    "expression",
    [
        "SELECT h / ab AS x, COUNT(*) AS n FROM sales.batting GROUP BY ROLLUP (1)",
        "SELECT h / ab AS x, COUNT(*) AS n FROM sales.batting GROUP BY CUBE (1)",
        "SELECT h / ab AS x, COUNT(*) AS n FROM sales.batting "
        "GROUP BY GROUPING SETS ((1), ())",
    ],
    ids=["rollup", "cube", "grouping-sets"],
)
def test_grouping_set_ordinals_are_left_as_written(
    monkeypatch: MonkeyPatch, expression: str
) -> None:
    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [
        expression
    ]


def test_aliased_table_name_does_not_resolve(
    monkeypatch: MonkeyPatch,
) -> None:
    # FROM sales.batting AS b hides the name batting, so batting.game_day
    # is the joined table's DATE column, not the Term's integer column.
    columns = [*_INT_COLUMNS, {"name": "game_day", "data_type": "INTEGER"}]
    expression = (
        "SELECT batting.game_day + b.h / b.ab AS x "
        "FROM other.batting JOIN sales.batting AS b ON b.w = batting.w"
    )

    assert _run_expressions(monkeypatch, [expression], columns, dialect="postgres") == [
        expression
    ]


def test_only_postgres_and_sqlite_connectors_truncate_integer_division() -> None:
    # HeavyDB reports the postgres sqlglot dialect for syntax, but its
    # arithmetic is its own engine's, so the flag must stay off there.
    from auto_ontology.connectors.heavydb import HeavyDBDatabase
    from auto_ontology.connectors.postgres import PostgresDatabase
    from auto_ontology.connectors.sqlite import SQLiteDatabase
    from auto_ontology.connectors.trino import TrinoDatabase

    assert PostgresDatabase.truncates_integer_division is True
    assert SQLiteDatabase.truncates_integer_division is True
    assert HeavyDBDatabase.truncates_integer_division is False
    assert TrinoDatabase.truncates_integer_division is False


def test_prompt_integer_division_rule_is_engine_specific(
    monkeypatch: MonkeyPatch,
) -> None:
    calls = _stub_llm(monkeypatch, [])

    extractor.extract_sql_attributes(
        TABLE, _INT_COLUMNS, "sales", TERM, dialect="trino"
    )

    assert "1.0 *" not in calls[0][0].content


def test_sqlite_numeric_affinity_columns_are_rewritten(
    monkeypatch: MonkeyPatch,
) -> None:
    # Lahman-style SQLite count columns are declared NUMERIC but store
    # whole values as integers, so h / ab still truncates there. On
    # Postgres NUMERIC is a true decimal and must be left alone.
    columns = [
        {"name": "h", "data_type": "NUMERIC"},
        {"name": "ab", "data_type": "NUMERIC"},
        {"name": "w", "data_type": "INTEGER"},
    ]
    expression = "SELECT h / NULLIF(ab, 0) AS x FROM sales.batting"

    assert _run_expressions(monkeypatch, [expression], columns, dialect="sqlite") == [
        "SELECT 1.0 * h / NULLIF(ab, 0) AS x FROM sales.batting"
    ]
    assert _run_expressions(monkeypatch, [expression], columns, dialect="postgres") == [
        expression
    ]


def test_window_aggregate_denominator_is_rewritten(
    monkeypatch: MonkeyPatch,
) -> None:
    expression = "SELECT w / NULLIF(SUM(w) OVER (), 0) AS x FROM sales.batting"

    assert _run_expressions(monkeypatch, [expression], dialect="sqlite") == [
        "SELECT 1.0 * w / NULLIF(SUM(w) OVER (), 0) AS x FROM sales.batting"
    ]


def test_filtered_count_ratio_is_rewritten(monkeypatch: MonkeyPatch) -> None:
    expression = (
        "SELECT COUNT(*) FILTER (WHERE w > 0) / COUNT(*) AS x FROM sales.batting"
    )

    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [
        "SELECT 1.0 * (COUNT(*) FILTER(WHERE w > 0)) / COUNT(*) AS x FROM sales.batting"
    ]


def test_sqlite_scaled_decimal_affinity_columns_are_rewritten(
    monkeypatch: MonkeyPatch,
) -> None:
    # SQLite DECIMAL(10,2) has NUMERIC affinity and stores whole values as
    # integers, so h / ab truncates there; Postgres decimal does not.
    columns = [
        {"name": "h", "data_type": "DECIMAL(10,2)"},
        {"name": "ab", "data_type": "decimal ( 10 , 2 )"},
    ]
    expression = "SELECT h / ab AS x FROM sales.batting"

    assert _run_expressions(monkeypatch, [expression], columns, dialect="sqlite") == [
        "SELECT 1.0 * h / ab AS x FROM sales.batting"
    ]
    assert _run_expressions(monkeypatch, [expression], columns, dialect="postgres") == [
        expression
    ]


def test_division_inside_a_divisor_is_left_as_written(
    monkeypatch: MonkeyPatch,
) -> None:
    # Rewriting w / l could zero the outer divisor (ab - 2 * (w / l)) and
    # turn a result into an error/NULL; only the outer numerator promotes.
    expression = "SELECT h / (ab - 2 * (w / l)) AS x FROM sales.batting"

    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [
        "SELECT 1.0 * h / (ab - 2 * (w / l)) AS x FROM sales.batting"
    ]


@pytest.mark.parametrize(
    "expression",
    [
        "SELECT b.price + b.h / b.ab AS x FROM sales.batting AS b"
        "(unused, price, h, ab)",
        "SELECT h / ab AS x FROM sales.batting "
        "JOIN sales.teams AS t(h) ON t.w = batting.w",
        "SELECT w / ab AS x FROM sales.batting JOIN sales.teams USING (w)",
    ],
    ids=["alias-column-list", "join-alias-column-list", "using-join"],
)
def test_rebinding_sources_are_left_as_written(
    monkeypatch: MonkeyPatch, expression: str
) -> None:
    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [
        expression
    ]


@pytest.mark.parametrize(
    ("expression", "dialect", "expected"),
    [
        (
            "SELECT MAX(h / ab - w / ab) AS x, id FROM batting",
            "sqlite",
            "SELECT MAX(h / ab - w / ab) AS x, id FROM batting",
        ),
        (
            "SELECT MAX(h / ab) AS x FROM batting",
            "sqlite",
            "SELECT MAX(h / ab) AS x FROM batting",
        ),
        (
            "SELECT MAX(h / ab) OVER () AS x, id FROM batting",
            "sqlite",
            "SELECT MAX(h / ab) OVER () AS x, id FROM batting",
        ),
        (
            "SELECT MAX(h / ab) AS x, w FROM batting GROUP BY w",
            "sqlite",
            "SELECT MAX(h / ab) AS x, w FROM batting GROUP BY w",
        ),
    ],
    ids=["bare-column", "aggregate-only", "window", "group-key"],
)
def test_min_max_arguments_are_left_as_written(
    monkeypatch: MonkeyPatch, expression: str, dialect: str, expected: str
) -> None:
    columns = [*_INT_COLUMNS, {"name": "id", "data_type": "INTEGER"}]
    assert _run_expressions(monkeypatch, [expression], columns, dialect=dialect) == [
        expected
    ]


@pytest.mark.parametrize(
    ("expression", "dialect", "expected"),
    [
        (
            'SELECT b.h / b.ab AS x FROM sales.batting AS "B" '
            'JOIN sales.teams AS b ON b.w = "B".w',
            "postgres",
            'SELECT b.h / b.ab AS x FROM sales.batting AS "B" '
            'JOIN sales.teams AS b ON b.w = "B".w',
        ),
        (
            'SELECT b.h / b.ab AS x FROM sales.batting AS "B"',
            "sqlite",
            'SELECT 1.0 * b.h / b.ab AS x FROM sales.batting AS "B"',
        ),
        (
            'SELECT "H" / "AB" AS x FROM sales.batting',
            "sqlite",
            'SELECT 1.0 * "H" / "AB" AS x FROM sales.batting',
        ),
    ],
    ids=["postgres-quoted-alias", "sqlite-quoted-alias", "sqlite-quoted-columns"],
)
def test_qualifier_identity_follows_dialect_case_rules(
    monkeypatch: MonkeyPatch, expression: str, dialect: str, expected: str
) -> None:
    assert _run_expressions(monkeypatch, [expression], dialect=dialect) == [expected]


@pytest.mark.parametrize(
    "expression",
    [
        "SELECT (w / 10) * 10 AS x FROM sales.batting",
        "SELECT h - (h / ab) * ab AS x FROM sales.batting",
        "SELECT (b.h / b.ab) * ab AS x FROM sales.batting AS b",
        "SELECT 2 * (h / ab) * ab AS x FROM sales.batting",
        "SELECT (w / 10) * 10.0 AS x FROM sales.batting",
        "SELECT (w / 10) * (5 * 2) AS x FROM sales.batting",
        "SELECT (w / 10) * -10 AS x FROM sales.batting",
        "SELECT (h / ab) * w AS x FROM sales.batting",
    ],
    ids=[
        "bucketing",
        "remainder-idiom",
        "bucketing-two-spellings",
        "bucketing-scaled",
        "bucketing-decimal-literal",
        "bucketing-split-literal",
        "bucketing-negative-literal",
        "ratio-times-column",
    ],
)
def test_intentional_truncation_idioms_are_left_as_written(
    monkeypatch: MonkeyPatch, expression: str
) -> None:
    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [
        expression
    ]


@pytest.mark.parametrize(
    "expression",
    [
        "SELECT MAX(h / ab) + ab AS ab FROM batting",
        "SELECT MAX(h / ab) AS x, SUM(id) OVER () AS y FROM batting",
        "SELECT SUM(MAX(h / ab - w / ab)) OVER () AS x, id FROM batting",
        "SELECT MAX(h / ab - w / ab) AS x, SUM(id) AS id FROM batting HAVING id = 1",
    ],
    ids=[
        "alias-shadowed-bare-column",
        "window-over-aggregate",
        "max-inside-window-sum",
        "having-alias-shadow",
    ],
)
@pytest.mark.parametrize("dialect", ["sqlite", "postgres"])
def test_min_max_bare_reference_gaps(
    monkeypatch: MonkeyPatch, expression: str, dialect: str
) -> None:
    # The bare-column row choice is SQLite's, but MIN/MAX arguments
    # are never entered on either engine, so pin both.
    columns = [*_INT_COLUMNS, {"name": "id", "data_type": "INTEGER"}]
    assert _run_expressions(monkeypatch, [expression], columns, dialect=dialect) == [
        expression
    ]


def test_sqlite_max_beside_count_is_left_as_written(monkeypatch: MonkeyPatch) -> None:
    # MIN/MAX arguments are never entered: the prompt already tells the
    # model to produce row-level expressions, and ordinary MIN/MAX can
    # choose which row bare columns come from on SQLite.
    expression = "SELECT MAX(h / ab) AS x, COUNT(*) AS n FROM batting"
    assert _run_expressions(monkeypatch, [expression], dialect="sqlite") == [expression]


def test_percentage_ratio_still_rewrites(monkeypatch: MonkeyPatch) -> None:
    # ratio * 100 has the bucketing shape but is the common percentage
    # spelling; only x / k * k (same divisor) is intentional truncation.
    expression = "SELECT w / NULLIF(w + l, 0) * 100 AS x FROM sales.batting"
    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [
        "SELECT 1.0 * w / NULLIF(w + l, 0) * 100 AS x FROM sales.batting"
    ]
    # Literal on the left, and a ratio wrapping an aggregate: MIN/MAX
    # arguments are never entered, but MAX(h) / ab still promotes.
    assert _run_expressions(
        monkeypatch,
        [
            "SELECT 100 * (h / ab) AS x FROM sales.batting",
            "SELECT MAX(h) / ab AS x FROM sales.batting",
        ],
        dialect="postgres",
    ) == [
        "SELECT 100 * (1.0 * h / ab) AS x FROM sales.batting",
        "SELECT 1.0 * (MAX(h)) / ab AS x FROM sales.batting",
    ]


@pytest.mark.parametrize(
    "expression",
    [
        "SELECT ABS(h / ab), w FROM sales.batting ORDER BY abs, w LIMIT 1",
        "SELECT ROUND(h / ab, 2), COUNT(*) AS n FROM sales.batting GROUP BY round",
    ],
    ids=["implicit-abs-order-by", "implicit-round-group-by"],
)
def test_unaliased_projections_are_left_as_written(
    monkeypatch: MonkeyPatch, expression: str
) -> None:
    # An unaliased output gets an engine-chosen name (abs, round,
    # ?column?, or the expression text on SQLite) that ORDER BY and
    # GROUP BY can reference, so promoting it can change which row a
    # LIMIT keeps; modelling those names is not worth it.
    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [
        expression
    ]


def test_unaliased_ratio_without_sort_or_group_still_rewrites(
    monkeypatch: MonkeyPatch,
) -> None:
    # The prompt does not require an alias (the metric name is its
    # own field), so an unaliased ratio with no clause that could
    # reference its implicit output name is the #1111 shape itself
    # and must still rewrite.
    assert _run_expressions(
        monkeypatch, ["SELECT h / ab FROM sales.batting"], dialect="postgres"
    ) == ["SELECT 1.0 * h / ab FROM sales.batting"]


def test_bare_ratio_expression_still_rewrites(monkeypatch: MonkeyPatch) -> None:
    # A bare expression is not a SELECT projection, so it has no
    # output name another clause could reference.
    assert _run_expressions(monkeypatch, ["h / NULLIF(ab, 0)"], dialect="postgres") == [
        "1.0 * h / NULLIF(ab, 0)"
    ]


@pytest.mark.parametrize("dialect", ["postgres", "sqlite"])
def test_explicit_whole_unit_quotient_is_left_as_written(
    monkeypatch: MonkeyPatch, dialect: str
) -> None:
    # A bare integer ratio is treated as fractional (that is #1111);
    # whole-unit intent is spelled FLOOR or an integer CAST, and both
    # spellings are kept exactly as written.
    expressions = [
        'SELECT FLOOR(h / NULLIF(ab, 0)) AS "Complete Packs" FROM sales.batting',
        'SELECT CAST(h / ab AS INTEGER) AS "Complete Packs" FROM sales.batting',
    ]

    assert _run_expressions(monkeypatch, expressions, dialect=dialect) == expressions


def test_nested_coalesce_classification_is_linear(
    monkeypatch: MonkeyPatch,
) -> None:
    # any()+all() over COALESCE operands rechecked the nested first
    # operand at every level: exponential in the nesting depth. Each
    # operand is classified once now.
    original = extractor._is_integer_expression
    calls = 0

    def counting(*args: Any, **kwargs: Any) -> bool:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(extractor, "_is_integer_expression", counting)

    counts = []
    for depth in (25, 50):
        inner = "ab"
        for _ in range(depth):
            inner = f"COALESCE({inner}, 1)"
        expression = f"SELECT h / {inner} AS x FROM sales.batting"
        calls = 0
        assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [
            f"SELECT 1.0 * h / {inner} AS x FROM sales.batting"
        ]
        counts.append(calls)

    # Linear in the depth, not exponential: doubling the depth must
    # not much more than double the classification calls.
    assert counts[1] < 2.5 * counts[0]

    # A COALESCE of only NULLs is not an integer numerator.
    nulls = "SELECT COALESCE(NULL, NULL) / ab AS x FROM sales.batting"
    assert _run_expressions(monkeypatch, [nulls], dialect="postgres") == [nulls]


def test_predicate_division_in_case_blocks_product_known_gap(
    monkeypatch: MonkeyPatch,
) -> None:
    # Known coverage gap, not intentional truncation: the product
    # guard scans every division, including one in a CASE condition
    # it would never rewrite, so a literal divisor there matching the
    # multiplier blocks the whole product. That only loses a rewrite
    # (the SQL stays as written); fixing it needs the guard's scan to
    # share the walker's scope, which is a follow-up.
    expression = (
        "SELECT (CASE WHEN w / 100 > l THEN h / ab ELSE 0 END) * 100 "
        "AS x FROM sales.batting"
    )
    assert _run_expressions(monkeypatch, [expression], dialect="postgres") == [
        expression
    ]


def _run_proposals(
    monkeypatch: MonkeyPatch,
    expressions: list[str],
    columns: list[dict[str, Any]] = _INT_COLUMNS,
    dialect: str | None = "postgres",
) -> list[SqlAttributeProposal]:
    _stub_llm(
        monkeypatch,
        [_proposal(f"metric {i}", sql) for i, sql in enumerate(expressions)],
    )
    return extractor.extract_sql_attributes(
        {"id": "t1", "name": "batting"}, columns, "sales", TERM, dialect=dialect
    )


@pytest.mark.parametrize(
    "expression",
    [
        "SELECT h / NULLIF(ab, 0) AS x FROM sales.batting",
        "SELECT 1.0 * h / NULLIF(ab, 0) AS x FROM sales.batting",
    ],
    ids=["extractor-promoted", "model-promoted"],
)
def test_promotion_carries_truncating_form_whoever_wrote_it(
    monkeypatch: MonkeyPatch, expression: str
) -> None:
    # Legacy duplicate suppression must not depend on who typed the 1.0:
    # the prompt asks the model to emit the fractional form itself, and a
    # stored legacy h / ab must block that spelling too.
    proposals = _run_proposals(monkeypatch, [expression])

    assert proposals[0].expression == (
        "SELECT 1.0 * h / NULLIF(ab, 0) AS x FROM sales.batting"
    )
    assert proposals[0]._truncating_forms == [
        "SELECT h / NULLIF(ab, 0) AS x FROM sales.batting"
    ]


@pytest.mark.parametrize(
    ("expression", "dialect"),
    [
        ("SELECT 1.0 * h / ab AS x FROM sales.batting", None),
        ("SELECT 1.0 * h / ab AS x FROM sales.batting", "trino"),
        ("SELECT 1.0 * price / ab AS x FROM sales.batting", "postgres"),
        ("SELECT h * 1.0 / ab AS x FROM sales.batting", "postgres"),
        ("SELECT 1.00 * h / ab AS x FROM sales.batting", "postgres"),
        ("SELECT CAST(h AS FLOAT) / ab AS x FROM sales.batting", "postgres"),
        ("SELECT h + ab AS x FROM sales.batting", "postgres"),
    ],
    ids=[
        "no-dialect",
        "non-truncating-dialect",
        "fractional-numerator",
        "trailing-factor",
        "other-literal",
        "cast",
        "no-division",
    ],
)
def test_no_truncating_form_where_rewrite_would_not_apply(
    monkeypatch: MonkeyPatch, expression: str, dialect: str | None
) -> None:
    proposals = _run_proposals(monkeypatch, [expression], dialect=dialect)

    assert proposals[0]._truncating_forms == []


def test_mixed_promotion_truncating_form(monkeypatch: MonkeyPatch) -> None:
    proposals = _run_proposals(
        monkeypatch, ["SELECT 1.0 * h / ab + w / l AS x FROM sales.batting"]
    )

    assert proposals[0].expression == (
        "SELECT 1.0 * h / ab + 1.0 * w / l AS x FROM sales.batting"
    )
    assert proposals[0]._truncating_forms == [
        "SELECT h / ab + w / l AS x FROM sales.batting",
        "SELECT 1.0 * h / ab + w / l AS x FROM sales.batting",
    ]


@pytest.mark.parametrize(
    "expression",
    [
        "SELECT SUM(h) / SUM(ab) AS x FROM sales.batting GROUP BY w",
        "SELECT 1.0 * SUM(h) / SUM(ab) AS x FROM sales.batting GROUP BY w",
        "SELECT 1.0 * (SUM(h)) / SUM(ab) AS x FROM sales.batting GROUP BY w",
    ],
    ids=["extractor-promoted", "model-promoted", "model-promoted-paren"],
)
def test_function_numerator_truncating_form(
    monkeypatch: MonkeyPatch, expression: str
) -> None:
    # The rewrite parenthesizes a function numerator; the legacy lookup
    # must still match the stored SUM(h) / SUM(ab) spelling.
    proposals = _run_proposals(monkeypatch, [expression])

    assert "SELECT SUM(h) / SUM(ab) AS x FROM sales.batting GROUP BY w" in (
        proposals[0]._truncating_forms
    )


@pytest.mark.parametrize(
    "expression",
    [
        "SELECT h * w / ab AS x FROM sales.batting",
        "SELECT 1.0 * (h * w) / ab AS x FROM sales.batting",
        "SELECT 1.0 * h * w / ab AS x FROM sales.batting",
        "SELECT (1.0 * h) / ab AS x FROM sales.batting",
    ],
    ids=["extractor-promoted", "model-paren", "model-chain", "model-wrapped"],
)
def test_product_numerator_truncating_form(
    monkeypatch: MonkeyPatch, expression: str
) -> None:
    proposals = _run_proposals(monkeypatch, [expression])

    expected = (
        "SELECT h / ab AS x FROM sales.batting"
        if "wrapped" in expression or expression.startswith("SELECT (")
        else "SELECT h * w / ab AS x FROM sales.batting"
    )
    assert expected in proposals[0]._truncating_forms


def test_scaled_ratio_truncating_form(monkeypatch: MonkeyPatch) -> None:
    # Parentheses around a quotient on the right of a product are not
    # redundant under integer division: 100 * (h / ab) truncates first.
    proposals = _run_proposals(
        monkeypatch,
        ["SELECT 100 * (1.0 * h / NULLIF(ab, 0)) AS x FROM sales.batting"],
    )

    assert "SELECT 100 * (h / NULLIF(ab, 0)) AS x FROM sales.batting" in (
        proposals[0]._truncating_forms
    )
