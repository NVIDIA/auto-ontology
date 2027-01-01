from __future__ import annotations

import pytest
import sqlglot
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.text_to_sql.react import loop
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.median import median_submission_problem
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    FakeCatalog,
    ScriptedModel,
    SQLiteConnector,
    call,
)


QUESTION = "What is the median close per sector on 2026-08-31?"
RANKED = (
    "WITH ranked AS (SELECT a.sector, p.close, "
    "ROW_NUMBER() OVER (PARTITION BY a.sector ORDER BY p.close) AS rn, "
    "COUNT(*) OVER (PARTITION BY a.sector) AS cnt "
    "FROM daily_prices p JOIN assets a ON p.asset_id = a.asset_id "
    "WHERE p.trading_date = '2026-08-31') "
    "SELECT sector, AVG(close) AS median_close FROM ranked "
    "WHERE rn IN ((cnt + 1) / 2, (cnt + 2) / 2) GROUP BY sector"
)
AVERAGE = (
    "WITH ranked AS (SELECT a.sector, p.close, "
    "ROW_NUMBER() OVER (PARTITION BY a.sector ORDER BY p.close) AS rn "
    "FROM daily_prices p JOIN assets a ON p.asset_id = a.asset_id "
    "WHERE p.trading_date = '2026-08-31') "
    "SELECT a.sector, AVG(p.close) FROM daily_prices p "
    "JOIN assets a ON p.asset_id = a.asset_id "
    "WHERE p.trading_date = '2026-08-31' GROUP BY a.sector"
)
SCALAR = (
    "SELECT a.sector, (SELECT p.close FROM daily_prices p "
    "JOIN assets a ON p.asset_id = a.asset_id "
    "WHERE a.sector = a.sector AND p.trading_date = '2026-08-31' "
    "ORDER BY p.close LIMIT 1) FROM assets a"
)
SCRIPT = """
CREATE TABLE assets (asset_id INTEGER, sector TEXT);
CREATE TABLE daily_prices (asset_id INTEGER, trading_date TEXT, close REAL);
INSERT INTO assets VALUES (1, 'A'), (2, 'A'), (3, 'B'), (4, 'B');
INSERT INTO daily_prices VALUES
  (1, '2026-08-31', 10), (2, '2026-08-31', 20),
  (3, '2026-08-31', 30), (4, '2026-08-31', 50);
"""


@pytest.mark.parametrize(
    ("sql", "accepted"),
    [
        (RANKED, True),
        (AVERAGE, False),
        (SCALAR, False),
        (RANKED.replace("2026-08-31", "2026-08-24"), False),
        (
            RANKED.replace(
                "WHERE rn IN ((cnt + 1) / 2, (cnt + 2) / 2)", "WHERE rn = 1"
            ),
            False,
        ),
        (
            RANKED.replace(
                "WHERE rn IN ((cnt + 1) / 2, (cnt + 2) / 2)",
                "WHERE rn IN (cnt / 2, cnt / 2)",
            ),
            False,
        ),
        (
            RANKED.replace(
                "ROW_NUMBER() OVER (PARTITION BY a.sector ORDER BY p.close)",
                "ROW_NUMBER() OVER (ORDER BY p.close)",
            ),
            False,
        ),
        (
            RANKED.replace("COUNT(*) OVER (PARTITION BY a.sector)", "COUNT(*) OVER ()"),
            False,
        ),
        (
            "SELECT sector, MEDIAN(close) FROM prices WHERE trading_date = '2026-08-31' GROUP BY sector",
            True,
        ),
        (
            "SELECT sector, PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY close) FROM prices WHERE trading_date = '2026-08-31' GROUP BY sector",
            True,
        ),
        (
            "SELECT sector, PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY close) FROM prices WHERE trading_date = '2026-08-31' GROUP BY sector",
            False,
        ),
        (
            "SELECT sector, MEDIAN(close) FROM prices WHERE trading_date = '2026-08-31'",
            False,
        ),
    ],
)
def test_median_sql_shape(sql: str, accepted: bool) -> None:
    statement = sqlglot.parse_one(sql, read="sqlite")
    assert (
        median_submission_problem(QUESTION, statement, "sqlite") is None
    ) is accepted


def test_non_median_question_is_unchanged() -> None:
    statement = sqlglot.parse_one(AVERAGE, read="sqlite")
    assert (
        median_submission_problem("What is the average close per sector?", statement)
        is None
    )


def test_rank_count_division_is_not_assumed_for_other_dialects() -> None:
    statement = sqlglot.parse_one(RANKED, read="sqlite")
    assert median_submission_problem(QUESTION, statement, "bigquery") is not None


@pytest.fixture
def context(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    catalog = FakeCatalog(
        {
            "assets": ["asset_id", "sector"],
            "daily_prices": ["asset_id", "trading_date", "close"],
        }
    )
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    ctx = ToolContext(connectors=[SQLiteConnector(SCRIPT)], question=QUESTION)
    ctx.show_table(None, "assets")
    ctx.show_table(None, "daily_prices")
    return ctx


def test_submit_refuses_average_before_running(context: ToolContext) -> None:
    observation, submission = loop.submit(context, AVERAGE)
    assert submission is None
    assert "median calculation" in observation
    assert context.connectors[0].executed == []


def test_dated_median_cannot_be_answered_without_sql(context: ToolContext) -> None:
    context.information_answers = True
    context.information_retrieved = True
    observation, submission = loop.submit(context, response="The median is 10")
    assert submission is None
    assert "requires a SQL calculation" in observation


def test_last_attempt_cannot_bypass_median_check(context: ToolContext) -> None:
    context.last_answer_attempt = True
    observation, submission = loop.submit(context, AVERAGE)
    assert submission is None
    assert "median calculation" in observation


def test_submit_accepts_ranked_center_rows(context: ToolContext) -> None:
    observation, submission = loop.submit(context, RANKED)
    assert observation == "Accepted."
    assert submission is not None
    assert submission.db_response.result == [
        '[{"sector":"A","median_close":15.0},{"sector":"B","median_close":40.0}]'
    ]


def test_model_can_repair_a_rejected_average(context: ToolContext) -> None:
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[call("submit", "1", sql=AVERAGE)]),
            AIMessage(content="", tool_calls=[call("submit", "2", sql=RANKED)]),
        ]
    )
    result = loop.run_episode(model, context, QUESTION)
    observations = [
        step["content"] for step in result.trajectory if step["role"] == "tool"
    ]
    assert "median calculation" in observations[0]
    assert observations[1] == "Accepted."
    assert result.submission is not None
    assert result.submission.sql == RANKED
