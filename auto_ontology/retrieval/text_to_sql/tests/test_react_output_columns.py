# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from typing import Any

import pytest
import sqlglot
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.text_to_sql.react import loop, output_columns
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import (
    SubmitOutcome,
    SubmitStatus,
    ToolContext,
)
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    FakeCatalog,
    SQLiteConnector,
)

QUESTION = "Show the account code and amount for the active account."
MATCH = "SELECT code, amount FROM accounts"
EXTRA = "SELECT code, amount, state FROM accounts"
MISSING = "SELECT code FROM accounts"
EpisodeFixture = tuple[ToolContext, list[str], list[dict[str, Any]]]


def _extracted(*outputs: str) -> str:
    return json.dumps(
        {
            "status": "explicit",
            "phrases": [{"phrase": phrase, "role": "output"} for phrase in outputs],
        }
    )


@pytest.fixture
def episode(monkeypatch: pytest.MonkeyPatch) -> EpisodeFixture:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_OUTPUT_COLUMN_COUNT_CHECK", "true")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "false")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_REQUIREMENTS_CHECK", "false")
    connector = SQLiteConnector(
        "CREATE TABLE accounts(code TEXT, amount INTEGER, state TEXT); "
        "INSERT INTO accounts VALUES ('abc', 5, 'active');"
    )
    catalog = FakeCatalog({"accounts": ["code", "amount", "state"]})
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    model = object()
    ctx = ToolContext(
        connectors=[connector],
        question=QUESTION,
        evidence="private documentation",
        prediction_llm=model,
    )
    ctx.show_table(None, "accounts")
    outputs = ["account code", "amount"]
    calls = []

    def extract(llm: Any, messages: Any, *, max_attempts: int) -> AIMessage:
        assert llm is model
        assert max_attempts == 1
        payload = json.loads(messages[-1].content)
        calls.append(payload)
        if "projections" in payload:
            return AIMessage(content='{"keep":[1,2]}')
        return AIMessage(content=_extracted(*outputs))

    monkeypatch.setattr(output_columns, "invoke_with_retry", extract)
    return ctx, outputs, calls


def test_submit_requests_one_repair_for_a_missing_output(
    episode: EpisodeFixture,
) -> None:
    ctx, _, calls = episode
    observation, submission = loop.submit(ctx, MISSING)
    assert submission is None
    assert (
        "2 output column(s) (account code; amount), but the query returns 1"
        in observation
    )
    assert "add the calculation or join it needs" in observation
    assert calls == [{"question": QUESTION}]
    observation, submission = loop.submit(ctx, MATCH)
    assert observation == "Accepted."
    assert submission.sql == MATCH
    assert len(calls) == 1
    assert ctx.connectors[0].executed == [MISSING, MATCH]


def test_submit_removes_only_extra_projections_and_discards_stale_draft(
    episode: EpisodeFixture,
) -> None:
    ctx, _, calls = episode
    sql = "SELECT code, amount, state FROM accounts WHERE state = 'active' ORDER BY amount DESC"
    expected = (
        "SELECT code, amount FROM accounts WHERE state = 'active' ORDER BY amount DESC"
    )
    observation, submission = loop.submit(
        ctx, sql, response="Here are the three fields."
    )
    assert observation == "Accepted."
    assert submission.sql == expected
    assert submission.response == ""
    assert submission.db_response.column_count == 2
    assert ctx.connectors[0].executed == [sql, expected]
    assert calls == [
        {"question": QUESTION},
        {
            "outputs": ["account code", "amount"],
            "projections": [
                {"position": 1, "expression": "code"},
                {"position": 2, "expression": "amount"},
                {"position": 3, "expression": "state"},
            ],
        },
    ]


@pytest.mark.parametrize("can_run_again", [True, False])
def test_resubmitting_same_sql_keeps_result_without_running_again(
    episode: EpisodeFixture, can_run_again: bool
) -> None:
    ctx, _, calls = episode
    assert loop.submit(ctx, MISSING)[1] is None
    ctx.can_run_queries = lambda: can_run_again

    observation, submission = loop.submit(ctx, MISSING)

    assert observation == "Accepted."
    assert submission is not None
    assert submission.db_response is not None
    assert json.loads(submission.db_response.result[0]) == [{"code": "abc"}]
    assert ctx.connectors[0].executed == [MISSING]
    assert calls == [{"question": QUESTION}]


def test_only_one_repair_even_if_the_next_sql_is_also_wrong(
    episode: EpisodeFixture,
) -> None:
    ctx, _, _ = episode
    assert loop.submit(ctx, MISSING)[1] is None
    assert loop.submit(ctx, MISSING)[0] == "Accepted."


def test_counts_wildcard_columns_on_an_empty_result(episode: EpisodeFixture) -> None:
    ctx, _, calls = episode
    observation, submission = loop.submit(
        ctx, "SELECT accounts.* FROM accounts WHERE 1 = 0"
    )
    assert observation == "Accepted."
    assert submission.db_response.column_count == 3
    assert submission.db_response.result == ["[]"]
    assert len(calls) == 1


def test_graded_path_checks_explicit_count_without_running_queries(
    episode: EpisodeFixture,
) -> None:
    ctx, _, calls = episode
    ctx.submit_sql = lambda _: SubmitOutcome(SubmitStatus.PASSED)
    observation, submission = loop.submit(ctx, EXTRA)
    assert observation == "Accepted for grading."
    assert submission.sql == MATCH
    assert not ctx.connectors[0].executed
    assert len(calls) == 2


def test_failed_revised_query_keeps_original_result(
    episode: EpisodeFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, _, calls = episode
    run = loop._run_sql

    def execute(sql: str, connector: Any) -> loop.QueryResponse:
        if sql == MATCH:
            return loop.QueryResponse(result=[], sliced=False, error="unavailable")
        return run(sql, connector)

    monkeypatch.setattr(loop, "_run_sql", execute)
    observation, submission = loop.submit(ctx, EXTRA, response="Original answer.")
    assert observation == "Accepted."
    assert submission.sql == EXTRA
    assert submission.response == "Original answer."
    assert submission.db_response.column_count == 3
    assert len(calls) == 2


def test_cached_result_without_budget_does_not_start_a_trim(
    episode: EpisodeFixture,
) -> None:
    ctx, _, calls = episode
    run_sql_module.run_sql(ctx, EXTRA)
    ctx.can_run_queries = lambda: False

    _, submission = loop.submit(ctx, EXTRA)

    assert submission.sql == EXTRA
    assert submission.db_response.column_count == 3
    assert ctx.connectors[0].executed == [EXTRA]
    assert calls == [{"question": QUESTION}]


def test_unrun_wildcard_does_not_guess_or_execute(episode: EpisodeFixture) -> None:
    ctx, _, calls = episode
    ctx.can_run_queries = lambda: False
    assert loop.submit(ctx, "SELECT accounts.* FROM accounts")[1] is not None
    assert calls == []
    assert not ctx.connectors[0].executed


@pytest.mark.parametrize(
    "outputs", [[], ["account code", "unknown"], ["amount", "amount"], ["mount"]]
)
def test_no_exact_grounded_list_does_not_trigger_repair(
    episode: EpisodeFixture, outputs: list[str]
) -> None:
    ctx, extracted, calls = episode
    extracted[:] = outputs
    assert loop.submit(ctx, EXTRA)[0] == "Accepted."
    assert ctx.requested_output_columns == ()
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("question", "phrases", "expected"),
    [
        (
            "Report `account_code`, NET‑REVENUE and “Café name.”",
            ["account code", "net revenue", "Cafe\u0301 name"],
            ("account code", "net revenue", "Cafe\u0301 name"),
        ),
        (
            "Show gross and net revenue.",
            ["gross", "net revenue"],
            ("gross", "net revenue"),
        ),
        ("Show the net revenue.", ["revenue", "net revenue"], ()),
        (
            "Show revenue and net revenue.",
            ["revenue", "net revenue"],
            ("revenue", "net revenue"),
        ),
        ("Show NET‑REVENUE.", ["net revenue", "net_revenue"], ()),
        ("Show net revenue.", ["gross revenue"], ()),
        ("List amount / unit.", ["amount unit"], ()),
    ],
)
def test_grounding_tolerates_typography_but_requires_distinct_spans(
    question: str, phrases: list[str], expected: tuple[str, ...]
) -> None:
    assert output_columns._grounded_columns(question, phrases) == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (_extracted("amount"), ("amount",)),
        (f"```json\n{_extracted('amount')}\n```", ("amount",)),
        ([{"type": "text", "text": _extracted("amount")}], ("amount",)),
        (f"Here is the result: {_extracted('amount')}", ()),
        ('{"status":"explicit","phrases":[1]}', ()),
        ('{"status":"explicit","phrases":[],"unexpected":true}', ()),
        ('{"status":"ambiguous","phrases":[]}', ()),
        ("", ()),
    ],
)
def test_extraction_validates_text_without_requiring_tool_calls(
    monkeypatch: pytest.MonkeyPatch, content: Any, expected: tuple[str, ...]
) -> None:
    monkeypatch.setattr(
        output_columns,
        "invoke_with_retry",
        lambda *_a, **_kw: AIMessage(content=content),
    )
    assert output_columns.extract_columns(object(), QUESTION) == expected


def test_only_output_and_row_label_roles_count(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    question = (
        "Show branch name and adjusted sales regardless of channel or tier, "
        "weighted by population, sorted by margin."
    )
    phrases = {
        "branch name": "row_label",
        "adjusted sales": "output",
        "channel": "filter",
        "tier": "filter",
        "population": "formula_input",
        "margin": "sort_key",
    }
    content = json.dumps(
        {
            "status": "explicit",
            "phrases": [
                {"phrase": phrase, "role": role} for phrase, role in phrases.items()
            ],
        }
    )
    monkeypatch.setattr(
        output_columns,
        "invoke_with_retry",
        lambda *_a, **_kw: AIMessage(content=content),
    )
    with caplog.at_level(logging.INFO, logger=output_columns.__name__):
        assert output_columns.extract_columns(object(), question) == (
            "branch name",
            "adjusted sales",
        )
    assert "output_column_extraction outcome=accepted" in caplog.text
    assert question not in caplog.text


@pytest.mark.parametrize(
    ("content", "outcome"),
    [
        ("", "empty_response"),
        ("not JSON", "invalid_json"),
        ('{"status":"explicit","phrases":[1]}', "invalid_schema"),
        ('{"status":"ambiguous","phrases":[]}', "ambiguous"),
        (_extracted("not in the question"), "ungrounded"),
    ],
)
def test_extraction_logs_separate_outcomes(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    content: str,
    outcome: str,
) -> None:
    monkeypatch.setattr(
        output_columns,
        "invoke_with_retry",
        lambda *_a, **_kw: AIMessage(content=content),
    )
    with caplog.at_level(logging.INFO, logger=output_columns.__name__):
        assert not output_columns.extract_columns(object(), QUESTION)
    assert f"output_column_extraction outcome={outcome}" in caplog.text


def test_lightning_thinking_setting_is_bound_to_this_call_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding = object()

    class Lightning:
        model = "nvidia/nvidia/nemotron-3.5-lightning"

        def bind(self, **kwargs: Any) -> object:
            assert kwargs == {"chat_template_kwargs": {"enable_thinking": False}}
            return binding

    def invoke(llm: Any, messages: Any, *, max_attempts: int) -> AIMessage:
        assert llm is binding
        assert max_attempts == 1
        return AIMessage(content=_extracted("amount"))

    monkeypatch.setattr(output_columns, "invoke_with_retry", invoke)
    client = Lightning()
    assert output_columns.extract_columns(client, QUESTION) == ("amount",)
    assert not vars(client)


@pytest.mark.parametrize(
    ("sql", "dialect"),
    [
        ("SELECT DISTINCT code, amount, state FROM accounts", "sqlite"),
        ("SELECT DISTINCT ON (code) code, amount, state FROM accounts", "postgres"),
        ("SELECT code, amount, state FROM accounts ORDER BY (3)", "postgres"),
        ("SELECT code, amount, state FROM accounts GROUP BY 1, 2, 3", "postgres"),
        ("SELECT code, amount, state FROM accounts GROUP BY ALL", "duckdb"),
        ("SELECT code, amount, state FROM accounts ORDER BY ALL", "duckdb"),
        ("SELECT AS STRUCT code, amount, state FROM accounts", "bigquery"),
        ("SELECT *, amount, state FROM accounts", "sqlite"),
    ],
)
def test_unsafe_query_shapes_do_not_ask_for_a_trim(
    monkeypatch: pytest.MonkeyPatch, sql: str, dialect: str
) -> None:
    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Unsafe SQL must not be sent to the selector")

    monkeypatch.setattr(output_columns, "invoke_with_retry", unexpected)
    statement = sqlglot.parse_one(sql, read=dialect)
    review = output_columns.ColumnMismatch(("code", "amount"), 3)
    assert output_columns.trim_projection(object(), statement, review, dialect) is None


@pytest.mark.parametrize(
    ("sql", "keep"),
    [
        ("SELECT code, amount, state FROM accounts", [2, 1]),
        ("SELECT code, amount, state FROM accounts", [1, 1]),
        ("SELECT code, amount, state FROM accounts", [1, 4]),
        ("SELECT code, amount, state FROM accounts", [True, 2]),
        ("SELECT code, amount, state FROM accounts", ["1", 2]),
        ("SELECT code, amount, state FROM accounts", []),
        ("SELECT code, amount, state AS s FROM accounts ORDER BY s", [1, 2]),
        (
            "SELECT a.code, a.amount, a.state FROM accounts AS a "
            "JOIN other AS b ON a.code = b.code ORDER BY state",
            [1, 2],
        ),
        ("SELECT 1, 2, COUNT(*) FROM accounts", [1, 2]),
        ("SELECT code, amount, GENERATE_SERIES(1, 2) FROM accounts", [1, 2]),
    ],
)
def test_unsafe_selections_are_not_applied(
    monkeypatch: pytest.MonkeyPatch, sql: str, keep: list
) -> None:
    monkeypatch.setattr(
        output_columns,
        "invoke_with_retry",
        lambda *_a, **_kw: AIMessage(content=json.dumps({"keep": keep})),
    )
    review = output_columns.ColumnMismatch(("code", "amount"), 3)
    statement = sqlglot.parse_one(sql, read="postgres")
    assert (
        output_columns.trim_projection(object(), statement, review, "postgres") is None
    )


def test_trim_preserves_cte_join_filters_grouping_and_formulas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sql = """
        WITH s AS (SELECT code, amount, state FROM accounts)
        SELECT s.code, SUM(s.amount * r.weight) AS total, COUNT(*) AS n
        FROM s JOIN rates AS r ON s.code = r.code
        WHERE s.state = 'active' GROUP BY s.code HAVING SUM(s.amount) > 0
        ORDER BY total DESC LIMIT 10
    """
    monkeypatch.setattr(
        output_columns,
        "invoke_with_retry",
        lambda *_a, **_kw: AIMessage(content='{"keep":[1,2]}'),
    )
    statement = sqlglot.parse_one(sql, read="postgres")
    review = output_columns.ColumnMismatch(("code", "total"), 3)
    result = output_columns.trim_projection(object(), statement, review, "postgres")
    assert result is not None
    assert len(statement.expressions) == 3
    expected = statement.copy()
    expected.set("expressions", expected.expressions[:2])
    assert sqlglot.parse_one(result, read="postgres") == expected


def test_failed_extraction_leaves_sql_unchanged_without_a_second_call(
    episode: EpisodeFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx, _, calls = episode

    def failed(_llm: Any, messages: Any, **_kwargs: Any) -> None:
        calls.append(json.loads(messages[-1].content))
        raise TimeoutError

    monkeypatch.setattr(output_columns, "invoke_with_retry", failed)
    assert loop.submit(ctx, EXTRA)[0] == "Accepted."
    assert loop.submit(ctx, MISSING)[0] == "Accepted."
    assert calls == [{"question": QUESTION}]


def test_one_column_and_follow_up_reset(episode: EpisodeFixture) -> None:
    ctx, outputs, calls = episode
    assert loop.submit(ctx, MISSING)[1] is None
    loop._start_follow_up(ctx, "Show only the amount.")
    outputs[:] = ["amount"]
    observation, submission = loop.submit(ctx, MISSING)
    assert observation == "Accepted."
    assert submission is not None
    assert ctx.connectors[0].executed == [MISSING, MISSING]
    assert len(calls) == 2


@pytest.mark.parametrize("reason", ["last_attempt", "unset", "false"])
def test_skipped_checks_do_not_call_the_model(
    episode: EpisodeFixture, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    ctx, _, calls = episode
    if reason == "last_attempt":
        ctx.last_answer_attempt = True
    elif reason == "false":
        monkeypatch.setenv("TEXT_TO_SQL_REACT_OUTPUT_COLUMN_COUNT_CHECK", "false")
    else:
        monkeypatch.delenv("TEXT_TO_SQL_REACT_OUTPUT_COLUMN_COUNT_CHECK")
    assert loop.submit(ctx, EXTRA)[0] == "Accepted."
    assert not calls


@pytest.mark.parametrize(
    ("sql", "count"),
    [
        ("SELECT COUNT(*) FROM accounts", 1),
        ("WITH s AS (SELECT * FROM accounts) SELECT code, amount FROM s", 2),
        ("SELECT accounts.* FROM accounts", None),
        ("SELECT (record_function()).* FROM accounts", None),
        ("SELECT 1 UNION SELECT 2", None),
    ],
)
def test_conservative_static_projection_count(sql: str, count: int | None) -> None:
    assert output_columns.explicit_projection_count(sqlglot.parse_one(sql)) == count
