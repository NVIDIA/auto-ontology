# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from typing import Any

import pytest
import sqlglot

from auto_ontology.retrieval.text_to_sql import chat_sql
from auto_ontology.retrieval.text_to_sql.react import loop, requirements
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.requirements import (
    QuestionRequirements,
    Requirement,
    extract_requirements,
    unmet,
)
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    FakeCatalog,
    SQLiteConnector,
)

SCRIPT = """
CREATE TABLE sites (site_id INTEGER, code TEXT);
CREATE TABLE sales_orders (order_id INTEGER, site_id INTEGER, status TEXT,
  amount REAL, ordered_on TEXT);
INSERT INTO sites VALUES (1, 'S0001'), (2, 'S0002');
INSERT INTO sales_orders VALUES
  (10, 1, 'SHIPPED', 20, '2016-01-05'), (11, 1, 'SHIPPED', 50, '2016-02-01'),
  (12, 2, 'OPEN', 100, '2017-03-01'), (13, 2, 'SHIPPED', 5, '2016-01-20');
"""
CATALOG = {
    "sites": ["site_id", "code"],
    "sales_orders": ["order_id", "site_id", "status", "amount", "ordered_on"],
}
EVERY_SHIPPED = "What is the total amount of sites whose every order shipped?"
UNCHECKED = "SELECT SUM(amount) AS total FROM sales_orders WHERE status = 'SHIPPED'"
CHECKED = (
    "SELECT SUM(o.amount) AS total FROM sales_orders o WHERE NOT EXISTS ("
    "SELECT 1 FROM sales_orders x WHERE x.site_id = o.site_id "
    "AND x.status <> 'SHIPPED')"
)


class _Model:
    def with_structured_output(self, *_a: Any, **_k: Any) -> None:
        raise AssertionError("extraction is patched in these tests")


@pytest.fixture(autouse=True)
def enable_requirements_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_REQUIREMENTS_CHECK", "true")


@pytest.fixture
def extracted(monkeypatch: pytest.MonkeyPatch) -> list[list[Requirement]]:
    """Set ``extracted[0]`` to what the model reads from the question."""
    calls: list[list[Requirement]] = [[]]

    def fake(_llm: Any, _messages: Any, _schema: Any) -> QuestionRequirements:
        calls.append(calls[0])
        return QuestionRequirements(requirements=calls[0])

    monkeypatch.setattr(requirements, "invoke_with_structured_output", fake)
    return calls


def _ctx(monkeypatch: pytest.MonkeyPatch, question: str) -> ToolContext:
    catalog = FakeCatalog(CATALOG)
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    context = ToolContext(
        connectors=[SQLiteConnector(SCRIPT)],
        question=question,
        prediction_llm=_Model(),
    )
    for name in CATALOG:
        context.show_table(None, name)
    return context


def _every_shipped() -> Requirement:
    return Requirement(
        kind="population", phrase="whose every order shipped", quantifier="every"
    )


def test_an_unchecked_every_condition_is_held_back_once(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[Requirement]]
) -> None:
    extracted[0] = [_every_shipped()]
    ctx = _ctx(monkeypatch, EVERY_SHIPPED)

    observation, submission = loop.submit(ctx, UNCHECKED)

    assert submission is None
    assert observation.startswith(
        "Not accepted yet. The question states requirements this query does not "
        'show:\n- "whose every order shipped": nothing in it checks the '
        "condition across each entity's rows"
    )
    assert "submit this version again" in observation
    assert ctx.connectors[0].executed == []
    assert loop.submit(ctx, UNCHECKED)[0] == "Accepted."


def test_a_query_that_checks_the_condition_is_accepted(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[Requirement]]
) -> None:
    extracted[0] = [_every_shipped()]
    ctx = _ctx(monkeypatch, EVERY_SHIPPED)

    observation, submission = loop.submit(ctx, CHECKED)

    assert observation == "Accepted."
    assert submission.db_response.result == ['[{"total":70.0}]']


def test_a_dropped_value_filter_is_named(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[Requirement]]
) -> None:
    question = "What did site S0002 order in 2016?"
    extracted[0] = [
        Requirement(kind="value", phrase="site S0002", value="S0002"),
        Requirement(kind="time", phrase="in 2016", value="2016"),
    ]
    ctx = _ctx(monkeypatch, question)

    observation, _ = loop.submit(
        ctx, "SELECT SUM(amount) FROM sales_orders WHERE ordered_on LIKE '2016-%'"
    )

    assert "\"site S0002\": no literal in the query holds 'S0002'." in observation
    assert "in 2016" not in observation
    assert (
        loop.submit(
            ctx,
            "SELECT SUM(o.amount) FROM sales_orders o JOIN sites s "
            "ON s.site_id = o.site_id WHERE s.code = 'S0002' "
            "AND o.ordered_on >= '2016-01-01' AND o.ordered_on < '2017-01-01'",
        )[0]
        == "Accepted."
    )


def test_requirements_are_read_once_per_episode(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[Requirement]]
) -> None:
    extracted[0] = [_every_shipped()]
    ctx = _ctx(monkeypatch, EVERY_SHIPPED)

    loop.submit(ctx, UNCHECKED)
    loop.submit(ctx, CHECKED)

    assert len(extracted) == 2


def test_disabled_check_reads_nothing(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[Requirement]]
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_REQUIREMENTS_CHECK", "false")
    extracted[0] = [_every_shipped()]
    ctx = _ctx(monkeypatch, EVERY_SHIPPED)

    assert loop.submit(ctx, UNCHECKED)[0] == "Accepted."
    assert len(extracted) == 1
    assert ctx.requirements is None


def test_the_last_answer_attempt_is_not_held_back(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[Requirement]]
) -> None:
    extracted[0] = [_every_shipped()]
    ctx = _ctx(monkeypatch, EVERY_SHIPPED)
    ctx.last_answer_attempt = True

    assert loop.submit(ctx, UNCHECKED)[0] == "Accepted."


def test_requirements_the_question_does_not_state_are_dropped(
    extracted: list[list[Requirement]],
) -> None:
    question = "List the top five orders of site S0001 in 2016."
    extracted[0] = [
        Requirement(kind="value", phrase="site S0001", value="S0001"),
        Requirement(kind="value", phrase="site S0001", value="S0003"),
        Requirement(kind="value", phrase="status OPEN", value="OPEN"),
        Requirement(kind="time", phrase="in 2016", value="2017"),
        Requirement(kind="top_n", phrase="top five", value="5"),
        Requirement(kind="top_n", phrase="top five", value="6"),
        Requirement(kind="population", phrase="orders", quantifier="every", value="3"),
    ]

    kept = extract_requirements(_Model(), question)

    assert [(r.kind, r.value) for r in kept] == [("value", "S0001"), ("top_n", "5")]


def test_without_structured_output_nothing_is_read() -> None:
    assert extract_requirements(object(), EVERY_SHIPPED) == []


def _unmet(requirement: Requirement, sql: str) -> str | None:
    return unmet(requirement, sqlglot.parse_one(sql))


@pytest.mark.parametrize(
    ("requirement", "sql", "met"),
    [
        (
            Requirement(kind="value", phrase="Kestrel Components Ltd", value="Kestrel Components Ltd"),
            "SELECT * FROM s WHERE name LIKE '%kestrel%'",
            True,
        ),
        (Requirement(kind="value", phrase="site 7", value="7"), "SELECT * FROM s WHERE id = 7", True),
        (Requirement(kind="value", phrase="site 7", value="7"), "SELECT * FROM s WHERE id = 8", False),
        (Requirement(kind="time", phrase="in 2016", value="2016"), "SELECT * FROM o WHERE y = 2016", True),
        (Requirement(kind="time", phrase="in 2016", value="2016"), "SELECT * FROM o WHERE d >= 20160101", True),
        (Requirement(kind="time", phrase="in 2016", value="2016"), "SELECT * FROM o", False),
        (Requirement(kind="top_n", phrase="top 3", value="3"), "SELECT * FROM o ORDER BY a DESC LIMIT 3", True),
        (Requirement(kind="top_n", phrase="top 3", value="3"), "SELECT * FROM o ORDER BY a DESC", False),
        (Requirement(kind="top_n", phrase="the highest", value="1"), "SELECT MAX(a) FROM o", True),
        (Requirement(kind="distinct", phrase="distinct customers"), "SELECT COUNT(DISTINCT c) FROM o", True),
        (Requirement(kind="distinct", phrase="distinct customers"), "SELECT c FROM o GROUP BY c", True),
        (Requirement(kind="distinct", phrase="distinct customers"), "SELECT COUNT(c) FROM o", False),
        (
            Requirement(kind="population", phrase="groups with no orders", quantifier="none"),
            "SELECT g.id FROM g LEFT JOIN o ON o.g = g.id WHERE o.id IS NULL",
            True,
        ),
        (
            Requirement(kind="population", phrase="groups with no orders", quantifier="none"),
            "SELECT g.id FROM g WHERE g.id NOT IN (SELECT g FROM o)",
            True,
        ),
        (
            Requirement(kind="population", phrase="measured at least 3 times", quantifier="at_least", value="3"),
            "SELECT i FROM m GROUP BY i HAVING COUNT(*) > 2",
            True,
        ),
        (
            Requirement(kind="population", phrase="every item measured 3 times", quantifier="every", value="3"),
            "SELECT AVG(v) FROM m",
            False,
        ),
    ],
)  # fmt: skip
def test_each_kind_is_met_by_what_can_express_it(
    requirement: Requirement, sql: str, met: bool
) -> None:
    assert (_unmet(requirement, sql) is None) is met


@pytest.mark.parametrize(
    ("requirement", "sql", "met"),
    [
        (Requirement(kind="order", phrase="sorted by revenue"), "SELECT c, SUM(r) FROM o GROUP BY c ORDER BY 2 DESC", True),
        (Requirement(kind="order", phrase="sorted by revenue"), "SELECT c, SUM(r) FROM o GROUP BY c", False),
        (Requirement(kind="relative_time", phrase="in the last 3 months"), "SELECT * FROM o WHERE d >= DATE('now', '-3 months')", True),
        (Requirement(kind="relative_time", phrase="in the last 3 months"), "SELECT * FROM o WHERE d >= CURRENT_DATE - INTERVAL '3' MONTH", True),
        (Requirement(kind="relative_time", phrase="in the last 3 months"), "SELECT * FROM o WHERE d >= CAST('now' AS TIMESTAMP) - INTERVAL '3' MONTH", True),
        (Requirement(kind="relative_time", phrase="in the last 3 months"), "SELECT * FROM o WHERE d >= '2026-09-01'", True),
        (Requirement(kind="relative_time", phrase="in the last 3 months"), "SELECT * FROM o", False),
        (Requirement(kind="columns", phrase="name, email and city", items=["name", "email", "city"]), "SELECT name, email, city FROM c", True),
        (Requirement(kind="columns", phrase="name, email and city", items=["name", "email", "city"]), "SELECT * FROM c", True),
        (Requirement(kind="columns", phrase="name, email and city", items=["name", "email", "city"]), "SELECT name, COUNT(*) FROM c GROUP BY name", False),
        (Requirement(kind="ratio", phrase="what share of orders"), "SELECT SUM(x) * 1.0 / COUNT(*) FROM o", True),
        (Requirement(kind="ratio", phrase="what share of orders"), "SELECT AVG(CASE WHEN s = 'late' THEN 1 ELSE 0 END) FROM o", True),
        (Requirement(kind="ratio", phrase="the proportion of orders"), "SELECT amount, CUME_DIST() OVER (ORDER BY amount) FROM o", True),
        (Requirement(kind="ratio", phrase="the proportion of orders"), "SELECT amount, PERCENT_RANK() OVER (ORDER BY amount) FROM o", True),
        (Requirement(kind="ratio", phrase="the proportion of orders"), "SELECT c, RATIO_TO_REPORT(amount) OVER () FROM o", True),
        (Requirement(kind="ratio", phrase="what share of orders"), "SELECT COUNT(*) FROM o WHERE s = 'late'", False),
        (Requirement(kind="scale", phrase="in thousands", value="thousand"), "SELECT SUM(r) / 1000 FROM o", True),
        (Requirement(kind="scale", phrase="in thousands", value="thousand"), "SELECT SUM(r) FROM o", False),
    ],
)  # fmt: skip
def test_each_newer_kind_is_met_by_what_can_express_it(
    requirement: Requirement, sql: str, met: bool
) -> None:
    assert (_unmet(requirement, sql) is None) is met


def test_named_outputs_and_scales_must_be_in_the_question(
    extracted: list[list[Requirement]],
) -> None:
    question = "List the name, email and city of customers, revenue in thousands."
    extracted[0] = [
        Requirement(kind="columns", phrase="name, email and city", items=["name", "email", "city"]),
        Requirement(kind="columns", phrase="name, email and city", items=["name", "phone"]),
        Requirement(kind="columns", phrase="name, email and city", items=["name"]),
        Requirement(kind="scale", phrase="in thousands", value="thousand"),
        Requirement(kind="scale", phrase="in thousands", value="million"),
    ]  # fmt: skip

    kept = extract_requirements(_Model(), question)

    assert [(r.kind, r.value, r.items) for r in kept] == [
        ("columns", None, ["name", "email", "city"]),
        ("scale", "thousand", []),
    ]


@pytest.mark.parametrize(
    ("phrase", "value", "kept"),
    [
        ("the highest", "1", True),
        ("the top customer", "1", True),
        ("top one", "1", True),
        ("top five orders", "1", False),
        ("top 10 orders", "1", False),
        ("top twenty-five orders", "25", True),
        ("top twenty-five orders", "5", False),
        ("top twenty five orders", "25", True),
        ("top one hundred and twenty orders", "120", True),
        ("top fifteen orders", "15", True),
        ("the highest revenue in 2024", "1", True),
        ("the highest revenue on 2024-03-01", "1", True),
        ("top 1,000 customers", "1000", True),
        ("top 1,000 customers", "1", False),
        ("top 1,2 customers", "12", False),
    ],
)
def test_a_top_n_is_kept_only_for_the_count_its_phrase_states(
    phrase: str, value: str, kept: bool, extracted: list[list[Requirement]]
) -> None:
    extracted[0] = [Requirement(kind="top_n", phrase=phrase, value=value)]

    assert bool(extract_requirements(_Model(), f"List {phrase}.")) is kept


def test_a_written_population_count_is_read_whole(
    extracted: list[list[Requirement]],
) -> None:
    phrase = "at least fifteen orders"
    extracted[0] = [
        Requirement(
            kind="population", phrase=phrase, value="15", quantifier="at_least"
        ),
        Requirement(kind="population", phrase=phrase, value="5", quantifier="at_least"),
    ]

    kept = extract_requirements(_Model(), f"Customers with {phrase}.")

    assert [r.value for r in kept] == ["15"]


def test_a_negative_constant_keeps_its_sign() -> None:
    sql = "SELECT * FROM s WHERE site_id = -7"

    assert _unmet(Requirement(kind="value", phrase="site -7", value="-7"), sql) is None
    assert _unmet(Requirement(kind="value", phrase="site 7", value="7"), sql) == (
        "\"site 7\": no literal in the query holds '7'."
    )


def test_a_count_and_a_quantifier_are_both_named() -> None:
    line = _unmet(
        Requirement(
            kind="population",
            phrase="every item measured 3 times",
            quantifier="every",
            value="3",
        ),
        "SELECT AVG(v) FROM m",
    )

    assert line.startswith('"every item measured 3 times": the query has no 3; ')


@pytest.fixture
def sales(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    ctx = _ctx(monkeypatch, "Return total sales and order count.")
    ctx.connectors[0] = SQLiteConnector(
        "CREATE TABLE sales_orders (amount REAL);"
        "INSERT INTO sales_orders VALUES (1.0), (2.0), (3.7035);"
    )
    return ctx


def test_a_repeated_sum_is_not_the_requested_count(
    sales: ToolContext, extracted: list[list[Requirement]]
) -> None:
    extracted[0] = [
        Requirement(
            kind="columns",
            phrase="total sales and order count",
            items=["total sales", "order count"],
        )
    ]
    sql = "SELECT SUM(amount) AS total, SUM(amount) AS order_count FROM sales_orders"
    observation, submission = loop.submit(sales, sql)
    assert submission is None
    assert "order count" in observation and "SUM" in observation
    assert not sales.connectors[0].executed
    # The existing one-retry escape hatch still shows what this SQL computes.
    _, retry = loop.submit(sales, sql)
    assert json.loads(retry.db_response.result[0]) == [
        {"total": 6.7035, "order_count": 6.7035}
    ]
    for valid in (
        "SELECT SUM(amount) AS total, COUNT(*) AS n FROM sales_orders",
        "WITH t AS (SELECT COUNT(*) AS n, SUM(amount) AS total FROM sales_orders) "
        "SELECT n, total FROM t",
    ):
        observation, submission = loop.submit(sales, valid)
        assert observation == "Accepted."
        assert json.loads(submission.db_response.result[0]) == [
            {"total": 6.7035, "n": 3}
        ]


def test_precision_accepts_singular_decimal(
    sales: ToolContext, extracted: list[list[Requirement]]
) -> None:
    sales.question = "Return total sales rounded to one decimal."
    extracted[0] = [
        Requirement(kind="precision", phrase="rounded to one decimal", value="1")
    ]
    observation, submission = loop.submit(sales, "SELECT SUM(amount) FROM sales_orders")
    assert submission is None
    assert "one decimal" in observation


def test_precision_retry_prefers_a_newer_run_on_the_same_database(
    sales: ToolContext, extracted: list[list[Requirement]]
) -> None:
    sales.question = "Return total sales rounded to two decimals."
    extracted[0] = [Requirement(kind="precision", phrase="two decimals", value="2")]
    sql = "SELECT SUM(amount) AS total FROM sales_orders"
    _, submission = loop.submit(sales, sql)
    assert submission is None
    connector = sales.connectors[0]
    connector._conn.execute("UPDATE sales_orders SET amount = 2.5")
    run_sql_module.run_sql(sales, sql)
    _, retry = loop.submit(sales, sql)
    assert json.loads(retry.db_response.result[0]) == [{"total": 7.5}]
    assert connector.executed == [sql, sql]


def test_a_newer_precision_hold_supersedes_an_earlier_run(
    sales: ToolContext, extracted: list[list[Requirement]]
) -> None:
    sales.question = "Return total sales rounded to two decimals."
    extracted[0] = [Requirement(kind="precision", phrase="two decimals", value="2")]
    sql = "SELECT SUM(amount) AS total FROM sales_orders"
    connector = sales.connectors[0]
    connector._conn.execute("UPDATE sales_orders SET amount = 2.5")
    run_sql_module.run_sql(sales, sql)
    connector._conn.execute("INSERT INTO sales_orders VALUES (0.125)")
    _, submission = loop.submit(sales, sql.replace("FROM", "  FROM"))
    assert submission is None
    _, retry = loop.submit(sales, sql)
    assert json.loads(retry.db_response.result[0]) == [{"total": 7.625}]
    assert len(connector.executed) == 2
    assert retry.sql == retry.db_response.statement == connector.executed[-1]


def test_precision_hold_does_not_suppress_empty_result_diagnostic(
    sales: ToolContext,
    extracted: list[list[Requirement]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "true")
    sales.question = "Return sales rounded to two decimals."
    sales.can_run_queries = lambda: True
    extracted[0] = [Requirement(kind="precision", phrase="two decimals", value="2")]
    sql = "SELECT amount FROM sales_orders WHERE amount > 3"
    observation, submission = loop.submit(sales, sql)
    assert submission is None and "two decimals" in observation
    sales.connectors[0]._conn.execute("DELETE FROM sales_orders")
    run_sql_module.run_sql(sales, sql)
    observation, submission = loop.submit(sales, sql)
    assert submission is None and "0 rows" in observation
    _, retry = loop.submit(sales, sql)
    assert json.loads(retry.db_response.result[0]) == []
    assert sales.connectors[0].executed == [sql, sql]


@pytest.mark.parametrize(
    "question, expected",
    [
        (
            "Do not round intermediate values. Return total sales rounded to two decimals.",
            True,
        ),
        (
            "Return total sales rounded to two decimals, without rounding intermediate values.",
            True,
        ),
        (
            "Round intermediate values to three decimals and the final total to two decimals.",
            True,
        ),
        (
            "Round the final total to two decimals and intermediate values to three decimals.",
            True,
        ),
        (
            "Do not round intermediate results and round the total to two decimals.",
            True,
        ),
        (
            "Round intermediate values to two decimals and the final total to three decimals.",
            False,
        ),
        ("Do not round intermediate values and final totals to two decimals.", False),
        (
            "Do not round intermediate values and return total sales rounded to two decimals.",
            True,
        ),
        ("Do not round intermediate values or final totals to two decimals.", False),
        ("Round intermediate values to two decimals. Return the sales total.", False),
        (
            "Round each sale to two decimals before computing the average. "
            "Return the final average without rounding.",
            False,
        ),
        (
            "Do not round the final average. "
            "Round each sale to two decimals before computing the average.",
            False,
        ),
        (
            "Round each sale to two decimals before computing the average. "
            "Report the final average to three decimals.",
            False,
        ),
        (
            "Round each sale to three decimals before computing the average. "
            "Report the final average to two decimals.",
            True,
        ),
        (
            "Round each sale to two decimals. Do not round the final answer.",
            False,
        ),
        (
            "Do not round the input amounts. Give the final average to two decimals.",
            True,
        ),
        (
            "Report the final average to two decimals even if the inputs were rounded before aggregation.",
            True,
        ),
        (
            "Report the final average even if the inputs were rounded to two decimals before aggregation.",
            False,
        ),
        (
            "Report the final total to two decimals when the inputs were rounded before aggregation.",
            True,
        ),
        (
            "Show the final average to two decimals regardless of whether inputs were rounded before aggregation.",
            True,
        ),
        ("Round sales to two decimals or three decimals before aggregation.", False),
        ("Do not return the total even if rounded to two decimals.", False),
        (
            "Report the final average to two decimals even if inputs are unrounded.",
            True,
        ),
        (
            "The final total is not rounded. Round each sale to two decimals.",
            False,
        ),
        (
            "Do not report a result if inputs are missing or the final total "
            "is rounded to two decimals.",
            False,
        ),
        (
            "Never show a result when input values are missing and the final "
            "average is rounded to two decimals.",
            False,
        ),
        (
            "Do not report a result if inputs are missing. "
            "Report the final total to two decimals.",
            True,
        ),
        (
            "Do not round the source amounts used for the final total. "
            "Return the final total to two decimals.",
            True,
        ),
        (
            "Do not round individual sales used in the final average. "
            "Give the final average to two decimals.",
            True,
        ),
        (
            "Never round line items included in the final total. "
            "Report the result to two decimals.",
            True,
        ),
        (
            "Do not round individual sales or the final total. "
            "Return the final total to two decimals.",
            False,
        ),
        (
            "Return the final total without rounding. Round each sale to two decimals.",
            False,
        ),
        (
            "Do not round the input amounts used for the final total. "
            "Return the final total to two decimals.",
            True,
        ),
        (
            "Do not round the final total computed from the inputs. "
            "Round each sale to two decimals.",
            False,
        ),
        (
            "Do not round the inputs or the final total. Round each sale to two decimals.",
            False,
        ),
        ("Round each sale to two decimals. Do not round off the final average.", False),
        ("Round each sale to two decimals. Never round off the final sum.", False),
        (
            "The final average is not rounded off. Round each sale to two decimals.",
            False,
        ),
        (
            "Return the final total without rounding off. Round each sale to two decimals.",
            False,
        ),
        (
            "Do not round off the source amounts used for the final total. "
            "Return the final total to two decimals.",
            True,
        ),
        (
            "Do not round off individual sales or the final total. "
            "Return the final total to two decimals.",
            False,
        ),
        (
            "The final average must not be rounded off. Round each sale to two decimals.",
            False,
        ),
        (
            "Round each sale to two decimals. The final average cannot be rounded.",
            False,
        ),
        (
            "Round each sale to two decimals. The final total is not to be rounded.",
            False,
        ),
        (
            "Round each sale to two decimals. The final answer mustn't be rounded at all.",
            False,
        ),
        (
            "Round each sale to two decimals. The final total can’t be rounded off.",
            False,
        ),
        (
            "Round each sale to two decimals. The final total should never be rounded.",
            False,
        ),
        (
            "The source amounts used for the final total must not be rounded. "
            "Return the final total to two decimals.",
            True,
        ),
        (
            "Individual sales cannot be rounded off. Return the final average to two decimals.",
            True,
        ),
        (
            "Ensure the final total is not rounded. Round each sale to two decimals.",
            False,
        ),
        (
            "Make sure the final average cannot be rounded. Round each sale to two decimals.",
            False,
        ),
        (
            "Report the total to two decimals and source amounts must not be rounded.",
            True,
        ),
        (
            "Report the final average to two decimals and individual sales "
            "must not be rounded.",
            True,
        ),
        (
            "Individual sales that feed the final total must not be rounded. "
            "Return the final total to two decimals.",
            True,
        ),
        (
            "The inputs and the final total must not be rounded. "
            "Round each sale to two decimals.",
            False,
        ),
        (
            "Report the total to two decimals and the inputs and the final total "
            "must not be rounded.",
            False,
        ),
        (
            "The final average of individual sales must not be rounded. "
            "Round each sale to two decimals.",
            False,
        ),
        (
            "Round each sale to two decimals. Also the final average must not be rounded.",
            False,
        ),
        ("Round each sale to two decimals. Do not round this final average.", False),
        (
            "Round each sale to two decimals. Do not round the total in the final answer.",
            False,
        ),
        (
            "Source amounts must not be rounded and the final total should have two decimals.",
            True,
        ),
        (
            "Report the total to two decimals while source amounts must not be rounded.",
            True,
        ),
        (
            "Source amounts must not be rounded while the final total needs two decimals.",
            True,
        ),
        (
            "The final total must not be rounded and inputs should have two decimals.",
            False,
        ),
        (
            "Do not round sales used in the final answer. Return the total to two decimals.",
            True,
        ),
        (
            "Do not round source amounts contributing to the total in the final answer. "
            "Return the total to two decimals.",
            True,
        ),
        (
            "Source amounts contributing to the total in the final answer must not be rounded. "
            "Return the total to two decimals.",
            True,
        ),
        (
            "Do not round individual sales feeding the average in the final output. "
            "Return the average to two decimals.",
            True,
        ),
        (
            "Do not round source amounts for the total in the final answer. "
            "Return the total to two decimals.",
            True,
        ),
        (
            "Do not round the input value for the total in the final answer. "
            "Return the total to two decimals.",
            True,
        ),
        (
            "Do not round source amounts contributing to the total in the final answer "
            "and shown in the final answer. Return the total to two decimals.",
            True,
        ),
        (
            "Return source amounts contributing to the total in the final answer "
            "without rounding. Return the total to two decimals.",
            True,
        ),
        (
            "Do not round the total of sales in the final answer.",
            False,
        ),
        (
            "Do not round the unrounded total in the final answer.",
            False,
        ),
        (
            "Do not round the total shown in the final answer.",
            False,
        ),
        (
            "Return the total in the final answer without rounding. "
            "Round each sale to two decimals.",
            False,
        ),
        (
            "Round each sale to two decimals and compute the average. "
            "Return that average in the final answer without rounding.",
            False,
        ),
        (
            "Round each sale to two decimals. "
            "Return the average calculated from those sales "
            "in the final answer without rounding.",
            False,
        ),
        (
            "Round each sale to two decimals. "
            "Return the result derived from those sales "
            "in the final answer without rounding.",
            False,
        ),
        (
            "Ensure that the total in the final answer is not rounded. "
            "Round each sale to two decimals.",
            False,
        ),
        (
            "Round each sale to two decimals. "
            "Do not round the tax rates or that total in the final answer.",
            False,
        ),
        (
            "Do not round a value added to the total in the final answer. "
            "Return the total to two decimals.",
            True,
        ),
        (
            "Do not round a value subtracted from the total in the final answer. "
            "Return the total to two decimals.",
            True,
        ),
        (
            "Do not round a value deducted from the total in the final answer. "
            "Return the total to two decimals.",
            True,
        ),
        (
            "Do not round the value of each sale added to the total in the final answer. "
            "Return the total to two decimals.",
            True,
        ),
        (
            "Do not round the rate of tax applied to the total in the final answer. "
            "Return the total to two decimals.",
            True,
        ),
        (
            "Do not round the discount value computed for each item before you "
            "subtract it from the total in the final answer. "
            "Return the total to two decimals.",
            True,
        ),
        (
            "Do not round source amounts feeding the average of sales in the final output. "
            "Return the average to two decimals.",
            True,
        ),
        (
            "Individual sales that feed this final total must not be rounded. "
            "Report the total to two decimals.",
            True,
        ),
        (
            "Source amounts must not be rounded to two decimals and the final "
            "total should have three decimals.",
            False,
        ),
        (
            "Round each sale to two decimals. Source amounts must not be rounded "
            "and the final average must not be rounded either.",
            False,
        ),
        (
            "The total in the final answer must not be rounded. "
            "Round each sale to two decimals.",
            False,
        ),
        ("Do not round to two decimals. Return the sales total.", False),
        (
            "Do not return the unrounded value. Return total sales rounded to two decimals.",
            True,
        ),
        ("Don't show unrounded totals. Round sales to two decimals.", True),
        ("Never report an unrounded value. Give sales to two decimals.", True),
        ("Return two decimals, not the unrounded value.", True),
        ("Return unrounded sales instead of rounding to two decimals.", False),
        ("Do not return the unrounded value. Do not round to two decimals.", False),
        ("Round to two decimals but keep the unrounded total.", False),
        (
            "Return total sales. Do not return the unrounded value or a value rounded to two decimals.",
            False,
        ),
        (
            "Do not show sales rounded to two decimals or the unrounded total.",
            False,
        ),
        ("Never report an unrounded value or sales to two decimals.", False),
        (
            "Do not return the unrounded value or sales to three decimals. "
            "Report sales to two decimals.",
            True,
        ),
        ("Report sales to two decimals not the unrounded value.", True),
        ("Do not return total sales unless rounded to two decimals.", True),
        ("Do not return total sales unless it is rounded to two decimals.", True),
        ("Do not return total sales unless it is not rounded to two decimals.", False),
        ("Never show totals until they are not rounded to two decimals.", False),
        (
            "Source amounts are not rounded before aggregation. "
            "Return the total rounded to two decimals.",
            True,
        ),
        (
            "Return the total rounded to two decimals. "
            "Source amounts are not rounded before aggregation.",
            True,
        ),
        ("Never show totals until they are rounded to two decimals.", True),
        ("Don't report total sales without rounding to two decimals.", True),
        (
            "Do not return results rounded to two decimals unless rounded to three decimals.",
            False,
        ),
        (
            "Do not return total sales unless intermediate values use two decimals.",
            False,
        ),
        ("Do not return total sales if rounded to two decimals.", False),
        (
            "Do not show unrounded totals unless asked. Report sales to two decimals.",
            True,
        ),
        (
            "Do not return the unrounded value and give total sales to two decimals.",
            True,
        ),
    ],
)
def test_ground_precision_in_the_final_answer(
    sales: ToolContext,
    extracted: list[list[Requirement]],
    question: str,
    expected: bool,
) -> None:
    sales.question = question
    extracted[0] = [Requirement(kind="precision", phrase="two decimals", value="2")]
    _, submission = loop.submit(sales, "SELECT SUM(amount) FROM sales_orders")
    assert (submission is None) is expected


def test_submit_preserves_average_of_rounded_inputs(
    sales: ToolContext, extracted: list[list[Requirement]]
) -> None:
    sales.question = (
        "Round each sale to two decimals before computing the average. "
        "Return the final average without rounding."
    )
    extracted[0] = [Requirement(kind="precision", phrase="two decimals", value="2")]
    sql = "SELECT AVG(ROUND(amount, 2)) AS mean_sale FROM sales_orders"
    _, submission = loop.submit(sales, sql)
    assert submission is not None
    rows = json.loads(submission.db_response.result[0])
    assert rows[0]["mean_sale"] == pytest.approx(6.70 / 3)
    assert sales.connectors[0].executed == [sql]


def test_precision_retry_checks_the_submitted_text(
    sales: ToolContext,
    extracted: list[list[Requirement]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sales.question = "Return total sales rounded to two decimals."
    extracted[0] = [Requirement(kind="precision", phrase="two decimals", value="2")]
    sql = "SELECT SUM(amount) AS total FROM sales_orders"
    assert loop.submit(sales, sql)[1] is None
    retry = sql.replace("FROM", "  FROM")

    def reject(text: str, dialect: str | None = None) -> None:
        assert text == retry and dialect == "sqlite"
        raise chat_sql.ReadOnlyViolation("declined by the guard")

    monkeypatch.setattr(chat_sql, "assert_read_only_sql", reject)
    observation, submission = loop.submit(sales, retry)
    assert submission is None and "declined by the guard" in observation
    assert sales.connectors[0].executed == [sql]


def test_refreshing_a_precision_hold_only_renders_a_preview(
    sales: ToolContext,
    extracted: list[list[Requirement]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.retrieval.text_to_sql.agents import sql_execution

    sales.question = "Return total sales rounded to two decimals."
    extracted[0] = [Requirement(kind="precision", phrase="two decimals", value="2")]
    sql = "SELECT SUM(amount) AS total FROM sales_orders"
    assert loop.submit(sales, sql)[1] is None
    sales.connectors[0]._conn.execute("UPDATE sales_orders SET amount = 2.5")
    with monkeypatch.context() as patch:
        patch.setattr(
            sql_execution,
            "_records_json",
            lambda *_: pytest.fail("serialized a preview"),
        )
        assert "7.5" in run_sql_module.run_sql(sales, sql)
    _, retry = loop.submit(sales, sql)
    assert json.loads(retry.db_response.result[0]) == [{"total": 7.5}]
    assert sales.connectors[0].executed == [sql, sql]


def test_precision_reread_survives_whitespace_and_an_exhausted_budget(
    sales: ToolContext, extracted: list[list[Requirement]]
) -> None:
    sales.question = "Return total sales rounded to two decimals."
    extracted[0] = [Requirement(kind="precision", phrase="two decimals", value="2")]
    sql = "SELECT SUM(amount) AS total FROM sales_orders"
    spaced = sql.replace("FROM", "  FROM")
    assert loop.submit(sales, sql)[1] is None
    sales.connectors[0]._conn.execute("UPDATE sales_orders SET amount = 2.5")
    run_sql_module.run_sql(sales, spaced)
    sales.can_run_queries = lambda: False
    _, retry = loop.submit(sales, sql)
    assert json.loads(retry.db_response.result[0]) == [{"total": 7.5}]
    assert sales.connectors[0].executed == [sql, spaced]
    assert retry.sql == retry.db_response.statement == spaced


def test_precision_cache_does_not_extend_the_lifetime_of_a_reread(
    sales: ToolContext, extracted: list[list[Requirement]]
) -> None:
    import gc
    import weakref

    sales.question = "Return sales rounded to two decimals."
    extracted[0] = [Requirement(kind="precision", phrase="two decimals", value="2")]
    sql = "SELECT amount FROM sales_orders WHERE amount > 3"
    assert loop.submit(sales, sql)[1] is None
    sales.connectors[0]._conn.execute("INSERT INTO sales_orders VALUES (4)")
    run_sql_module.run_sql(sales, sql)
    previous = weakref.ref(sales.last_run)
    run_sql_module.run_sql(sales, "SELECT COUNT(*) FROM sales_orders")
    gc.collect()
    assert previous() is None
    _, retry = loop.submit(sales, sql)
    assert len(json.loads(retry.db_response.result[0])) == 2


def test_precision_skips_large_results_before_json_decoding(
    sales: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    sales.requirements = [
        Requirement(kind="precision", phrase="two decimals", value="2")
    ]
    statement = sqlglot.parse_one("SELECT amount FROM sales_orders")
    rows = json.dumps([{"amount": 3.7035}] * 500)
    with monkeypatch.context() as patch:
        patch.setattr(
            json, "loads", lambda *_a, **_kw: pytest.fail("decoded a large result")
        )
        assert (
            requirements.precision_rejection(sales, statement, [rows], "resubmit")
            is None
        )


def test_explicit_precision_checks_the_returned_scalar_once(
    sales: ToolContext, extracted: list[list[Requirement]]
) -> None:
    sales.question = "Return total sales rounded to two decimals."
    extracted[0] = [
        Requirement(kind="precision", phrase="rounded to two decimals", value="2")
    ]
    raw = "SELECT SUM(amount) AS total FROM sales_orders"
    observation, submission = loop.submit(sales, raw)
    assert submission is None
    assert "two decimals" in observation
    _, retry = loop.submit(sales, raw)
    assert json.loads(retry.db_response.result[0]) == [{"total": 6.7035}]
    assert sales.connectors[0].executed == [raw]
    for valid in (
        "SELECT ROUND(SUM(amount), 2) AS total FROM sales_orders",
        "WITH t AS (SELECT SUM(amount) AS v FROM sales_orders) "
        "SELECT ROUND(v * 100) / 100.0 AS total FROM t",
    ):
        observation, submission = loop.submit(sales, valid)
        assert observation == "Accepted."
        assert json.loads(submission.db_response.result[0]) == [{"total": 6.7}]


@pytest.mark.parametrize(
    "words",
    ["", " unrounded", " for the last 2 months", " and do not round to two decimals"],
)
def test_no_inferred_precision(
    sales: ToolContext, extracted: list[list[Requirement]], words: str
) -> None:
    sales.question = f"Return total sales{words}."
    extracted[0] = [Requirement(kind="precision", phrase=sales.question, value="2")]
    observation, submission = loop.submit(
        sales, "SELECT SUM(amount) AS total FROM sales_orders"
    )
    assert observation == "Accepted."
    assert json.loads(submission.db_response.result[0]) == [{"total": 6.7035}]


@pytest.mark.parametrize(
    ("projection", "missing"),
    [
        ("COUNT(*) AS revenue, COUNT(*) AS n", True),
        ("SUM(amount) AS revenue, SUM(units) AS n", False),
        ("SUM(amount) AS revenue, SUM(CASE WHEN paid THEN 1 ELSE 0 END) AS n", False),
    ],
)
def test_separate_calculations_for_total_and_count(
    projection: str, missing: bool
) -> None:
    req = Requirement(
        kind="columns",
        phrase="total sales and number of orders",
        items=["total sales", "number of orders"],
    )
    assert (
        bool(unmet(req, sqlglot.parse_one(f"SELECT {projection} FROM sales")))
        is missing
    )


@pytest.mark.parametrize("mode", ["last", "disabled", "multiple"])
def test_precision_only_checks_an_unambiguous_scalar(
    sales: ToolContext,
    extracted: list[list[Requirement]],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    sales.question = "Return sales rounded to 2 decimal places."
    extracted[0] = [Requirement(kind="precision", phrase="2 decimal places", value="2")]
    if mode == "disabled":
        monkeypatch.delenv("TEXT_TO_SQL_REACT_REQUIREMENTS_CHECK")
    sales.last_answer_attempt = mode == "last"
    output = "SUM(amount), COUNT(*)" if mode == "multiple" else "SUM(amount)"
    assert loop.submit(sales, f"SELECT {output} FROM sales_orders")[0] == "Accepted."


def test_a_short_quote_cannot_drop_a_negation(
    sales: ToolContext, extracted: list[list[Requirement]]
) -> None:
    sales.question = "Return total sales. Do not round to two decimals."
    extracted[0] = [Requirement(kind="precision", phrase="two decimals", value="2")]
    assert extract_requirements(_Model(), sales.question) == []


@pytest.mark.parametrize("number", ["1e1000000", "6.7000", "0.000"])
def test_precision_ignores_insignificant_zeroes(
    sales: ToolContext, number: str
) -> None:
    sales.requirements = [
        Requirement(kind="precision", phrase="two decimals", value="2")
    ]
    statement = sqlglot.parse_one("SELECT SUM(amount) FROM sales_orders")
    assert (
        requirements.precision_rejection(
            sales, statement, ['[{"total":' + number + "}]"], "resubmit"
        )
        is None
    )
