# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import date

import pytest
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.text_to_sql import main
from auto_ontology.retrieval.text_to_sql.react import loop
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.version_selection import VersionSelection
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    FakeCatalog,
    ScriptedModel,
    SQLiteConnector,
    call,
)

COLUMNS = ("id", "number", "corrects_id", "recorded_at", "seq", "amount", "issued_date")
FINAL = (
    "WITH preview AS (SELECT ao_original_label, amount FROM ao_locked_versions)"
    " SELECT * FROM preview ORDER BY ao_original_label"
)
Episode = tuple[ToolContext, SQLiteConnector]


@pytest.fixture
def episode(monkeypatch: pytest.MonkeyPatch) -> Episode:
    rule = VersionSelection(
        "invoices",
        "id",
        "number",
        "corrects_id",
        "recorded_at",
        "seq",
        date(2025, 2, 1),
        COLUMNS,
    )
    connector = SQLiteConnector("""
        CREATE TABLE invoices(
            id INTEGER PRIMARY KEY, number TEXT, corrects_id INTEGER,
            recorded_at TEXT, seq INTEGER, amount INTEGER, issued_date TEXT
        );
        INSERT INTO invoices VALUES
            (1, 'INV-1', NULL, '2025-01-31', 0, 50, '2025-01-20'),
            (2, 'correction', 1, '2025-02-01T23:58:00', 1, 42, '2025-01-20'),
            (3, 'later sequence', 1, '2025-02-01T23:58:00', 2, 40, '2025-01-20'),
            (4, 'future correction', 1, '2025-02-02', 3, 90, '2025-01-20'),
            (5, 'INV-2', NULL, '2025-02-01', 0, 70, '2025-01-10'),
            (6, 'INV-3', NULL, '2025-02-02', 0, 80, '2025-01-20')
    """)
    catalog = FakeCatalog({"invoices": list(COLUMNS)})
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    monkeypatch.setenv("TEXT_TO_SQL_REACT_OUTPUT_COLUMN_COUNT_CHECK", "false")
    ctx = ToolContext(connectors=[connector], version_selection=rule)
    ctx.show_table(None, "invoices")
    return ctx, connector


def test_react_expands_probe_and_submit_and_reuses_the_sql_result(
    episode: Episode,
) -> None:
    ctx, connector = episode
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[call("run_sql", "1", sql=FINAL)]),
            AIMessage(content="", tool_calls=[call("submit", "2", sql=FINAL)]),
        ]
    )
    output = loop.run_episode(
        model, ctx, question="Show amounts at the close.", dialect="sqlite"
    )
    assert "ao_locked_versions" in model.seen[0][0].content
    assert output.submission is not None
    submitted = output.submission.sql
    assert connector.executed == [submitted]
    assert list(connector.execute(submitted).itertuples(index=False, name=None)) == [
        ("INV-1", 40),
        ("INV-2", 70),
    ]


def test_business_dates_filter_selected_versions_without_reapplying_cutoff(
    episode: Episode,
) -> None:
    ctx, connector = episode
    sql = (
        "SELECT ao_original_label, ROUND(amount, 2) AS amount FROM ao_locked_versions "
        "WHERE issued_date >= '2025-01-15' AND issued_date < '2025-02-01'"
    )
    model = ScriptedModel(
        [AIMessage(content="", tool_calls=[call("submit", "1", sql=sql)])]
    )
    output = loop.run_episode(
        model,
        ctx,
        question="Show rounded amounts for issues from January 15 through January 31.",
        dialect="sqlite",
    )
    prompt = model.seen[0][0].content
    assert "Do not repeat that cutoff or rank versions again." in prompt
    assert "keeping their exact bounds and inclusivity." in prompt
    assert "Keep any requested aggregation and rounding." in prompt
    assert output.submission is not None
    assert list(
        connector.execute(output.submission.sql).itertuples(index=False, name=None)
    ) == [("INV-1", 40)]


@pytest.mark.parametrize(
    ("operator", "expected"),
    [("UNION ALL", [(40,), (70,)]), ("INTERSECT", [(40,)]), ("EXCEPT", [(70,)])],
)
def test_managed_set_operation_with_all_branches_using_the_relation(
    episode: Episode,
    operator: str,
    expected: list[tuple[int]],
) -> None:
    ctx, connector = episode
    right_filter = {"UNION ALL": "< 0", "INTERSECT": "< 50", "EXCEPT": "< 50"}[operator]
    sql = (
        f"SELECT amount FROM ao_locked_versions {operator} "
        f"SELECT amount FROM ao_locked_versions WHERE amount {right_filter} "
        "ORDER BY amount"
    )
    _, submission = loop.submit(ctx, sql)
    assert submission is not None
    assert (
        list(connector.execute(submission.sql).itertuples(index=False, name=None))
        == expected
    )


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT amount FROM invoices",
        "WITH unused AS (SELECT amount FROM ao_locked_versions) SELECT 1",
        "WITH ao_locked_versions AS (SELECT 1 AS amount) SELECT * FROM ao_locked_versions",
        "SELECT amount FROM main.ao_locked_versions",
        "SELECT amount FROM ao_locked_versions UNION ALL SELECT 1",
        "SELECT amount FROM ao_locked_versions INTERSECT SELECT 40",
        "SELECT amount FROM ao_locked_versions EXCEPT SELECT 40",
    ],
)
def test_unmanaged_final_query_is_rejected_without_running(
    episode: Episode, sql: str
) -> None:
    ctx, connector = episode
    observation, submission = loop.submit(ctx, sql)
    assert submission is None
    assert "ao_locked_versions" in observation
    assert not connector.executed


def test_raw_probe_allowed_and_prose_submission_rejected(episode: Episode) -> None:
    ctx, connector = episode
    sql = "SELECT amount FROM invoices"
    assert "6 rows" in run_sql_module.run_sql(ctx, sql)
    assert loop.submit(ctx, response="A value I computed")[1] is None
    assert connector.executed == [sql]


def test_request_routes_version_selection_to_sql_only_on_sqlite(
    episode: Episode,
) -> None:
    ctx, connector = episode
    state = main._build_state(
        {
            "question": "Review the close",
            "connectors": [connector],
            "version_selection": ctx.version_selection,
        }
    )
    assert state["version_selection"] is ctx.version_selection
    assert state["prediction_override"] is False
    with pytest.raises(ValueError, match="single SQLite connector"):
        main._build_state(
            {
                "question": "Review the close",
                "connectors": [connector],
                "version_selection": ctx.version_selection,
                "prediction": True,
            }
        )
