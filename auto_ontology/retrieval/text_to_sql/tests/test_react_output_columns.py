# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from typing import Any

import pytest
import sqlglot
from langchain_core.messages import AIMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA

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
EpisodeFixture = tuple[ToolContext, list[str], list[dict[str, str]]]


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
        calls.append(json.loads(messages[-1].content))
        return AIMessage(content=json.dumps({"columns": outputs}))

    monkeypatch.setattr(output_columns, "invoke_with_retry", extract)
    return ctx, outputs, calls


@pytest.mark.parametrize(("sql", "actual"), [(EXTRA, 3), (MISSING, 1)])
def test_submit_requests_one_repair_for_wrong_count(
    episode: EpisodeFixture, sql: str, actual: int
) -> None:
    ctx, _, calls = episode
    observation, submission = loop.submit(ctx, sql)
    assert submission is None
    assert (
        f"2 output column(s) (account code; amount), but the query returns {actual}"
        in observation
    )
    assert calls == [{"question": QUESTION}]
    observation, submission = loop.submit(ctx, MATCH)
    assert observation == "Accepted."
    assert submission.sql == MATCH
    assert len(calls) == 1
    assert ctx.connectors[0].executed == [sql, MATCH]


@pytest.mark.parametrize("can_run_again", [True, False])
def test_resubmitting_same_sql_keeps_result_without_running_again(
    episode: EpisodeFixture, can_run_again: bool
) -> None:
    ctx, _, calls = episode
    assert loop.submit(ctx, EXTRA)[1] is None
    ctx.can_run_queries = lambda: can_run_again

    observation, submission = loop.submit(ctx, EXTRA)

    assert observation == "Accepted."
    assert submission is not None
    assert submission.db_response is not None
    assert json.loads(submission.db_response.result[0]) == [
        {"code": "abc", "amount": 5, "state": "active"}
    ]
    assert ctx.connectors[0].executed == [EXTRA]
    assert calls == [{"question": QUESTION}]


def test_only_one_repair_even_if_the_next_sql_is_also_wrong(
    episode: EpisodeFixture,
) -> None:
    ctx, _, _ = episode
    assert loop.submit(ctx, EXTRA)[1] is None
    assert loop.submit(ctx, MISSING)[0] == "Accepted."


def test_counts_wildcard_columns_on_an_empty_result(episode: EpisodeFixture) -> None:
    ctx, _, calls = episode
    observation, submission = loop.submit(
        ctx, "SELECT accounts.* FROM accounts WHERE 1 = 0"
    )
    assert submission is None
    assert "query returns 3" in observation
    assert len(calls) == 1


def test_graded_path_checks_explicit_count_without_running_queries(
    episode: EpisodeFixture,
) -> None:
    ctx, _, calls = episode
    ctx.submit_sql = lambda _: SubmitOutcome(SubmitStatus.PASSED)
    assert loop.submit(ctx, EXTRA)[1] is None
    assert loop.submit(ctx, MATCH)[0] == "Accepted for grading."
    assert not ctx.connectors[0].executed
    assert len(calls) == 1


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
    ("content", "expected", "outcome"),
    [
        ('{"columns": ["amount"]}', ("amount",), "accepted"),
        ('```json\n{"columns": ["amount"]}\n```', ("amount",), "accepted"),
        (
            '<think>working</think>\n{"columns": ["amount"]}',
            ("amount",),
            "accepted",
        ),
        (
            [{"type": "text", "text": '{"columns": ["amount"]}'}],
            ("amount",),
            "accepted",
        ),
        ('Here is the result: {"columns": ["amount"]}', (), "invalid_json"),
        ('{"columns": ["amount", 1]}', (), "invalid_schema"),
        ('{"columns": ["amount"], "unexpected": true}', (), "invalid_schema"),
        ('{"columns": ["not in the question"]}', (), "ungrounded"),
        ('{"columns": []}', (), "abstained"),
        ("", (), "empty_response"),
        ("<think>working</think>", (), "empty_response"),
    ],
)
def test_extraction_validates_text_without_requiring_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    content: Any,
    expected: tuple[str, ...],
    outcome: str,
) -> None:
    caplog.set_level(logging.INFO, logger=output_columns.__name__)
    monkeypatch.setattr(
        output_columns,
        "invoke_with_retry",
        lambda *_a, **_kw: AIMessage(content=content),
    )
    assert output_columns.extract_columns(object(), QUESTION) == expected
    (entry,) = caplog.records
    assert entry.output_columns_outcome == outcome
    assert entry.output_columns_count == (len(expected) if expected else None)
    assert QUESTION not in entry.getMessage()


@pytest.mark.parametrize(
    ("model", "bind_extraction"),
    [
        ("nvidia/nvidia/nemotron-3.5-lightning", True),
        ("nvidia/nemotron-3.5-super", False),
        ("other/lightning", False),
    ],
)
def test_only_lightning_extraction_changes_thinking(
    monkeypatch: pytest.MonkeyPatch, model: str, bind_extraction: bool
) -> None:
    llm = ChatNVIDIA.model_construct(model=model, temperature=0.7, max_tokens=32000)
    calls = []

    def invoke(extractor, messages, *, max_attempts):
        assert max_attempts == 1
        assert json.loads(messages[-1].content) == {"question": QUESTION}
        calls.append(extractor)
        return AIMessage(content='{"columns": ["amount"]}')

    monkeypatch.setattr(output_columns, "invoke_with_retry", invoke)
    assert output_columns.extract_columns(llm, QUESTION) == ("amount",)
    (extractor,) = calls
    if bind_extraction:
        assert extractor.bound is llm
        assert extractor.kwargs == {
            "temperature": 0,
            "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    else:
        assert extractor is llm
    assert llm.max_tokens == 32000
    assert llm.temperature == 0.7


def test_failed_extraction_leaves_sql_unchanged_without_a_second_call(
    episode: EpisodeFixture,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ctx, _, calls = episode
    caplog.set_level(logging.INFO, logger=output_columns.__name__)

    def failed(_llm: Any, messages: Any, **_kwargs: Any) -> None:
        calls.append(json.loads(messages[-1].content))
        raise TimeoutError

    monkeypatch.setattr(output_columns, "invoke_with_retry", failed)
    assert loop.submit(ctx, EXTRA)[0] == "Accepted."
    assert loop.submit(ctx, MISSING)[0] == "Accepted."
    assert calls == [{"question": QUESTION}]
    outcomes = [
        record for record in caplog.records if record.name == output_columns.__name__
    ]
    (entry,) = outcomes
    assert entry.output_columns_outcome == "unavailable"
    assert entry.output_columns_detail == "TimeoutError"


def test_one_column_and_follow_up_reset(episode: EpisodeFixture) -> None:
    ctx, outputs, calls = episode
    assert loop.submit(ctx, EXTRA)[1] is None
    loop._start_follow_up(ctx, "Show only the amount.")
    outputs[:] = ["amount"]
    observation, submission = loop.submit(ctx, EXTRA)
    assert submission is None
    assert "1 output column(s)" in observation
    assert ctx.connectors[0].executed == [EXTRA, EXTRA]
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
