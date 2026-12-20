# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator

import pytest
from sqlglot import parse_one

from auto_ontology.connectors.duckdb import DuckDBDatabase
from auto_ontology.retrieval.text_to_sql.agents.sql_execution import QueryResponse
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.ranked_evidence import submit_rejection


@pytest.fixture
def database() -> Iterator[DuckDBDatabase]:
    with DuckDBDatabase(":memory:", read_only=False) as db:
        db.execute("""
            CREATE TABLE observations(observation_id INT, score DOUBLE);
            INSERT INTO observations VALUES (1, -4.123), (2, -3.0), (3, -3.0), (4, NULL), (5, NULL);
            CREATE TABLE comparison(observation_id INT, comparison_id INT);
            INSERT INTO comparison VALUES (1, 101), (2, 102), (3, 103), (4, 104), (5, 105);
        """)
        yield db


def _check(
    db: DuckDBDatabase,
    sql: str,
    ctx: ToolContext | None = None,
    *,
    sliced: bool = False,
) -> str | None:
    frame = db.execute(sql)
    response = QueryResponse(result=[frame.to_json(orient="records")], sliced=sliced)
    return submit_rejection(
        ctx
        or ToolContext(
            connectors=[db], question="Show the three lowest measured outcomes."
        ),
        parse_one(sql, dialect="duckdb"),
        response,
        "submit",
    )


def test_sparse_rank_does_not_silently_pad_with_missing_measurements(
    database: DuckDBDatabase,
) -> None:
    database.execute("UPDATE observations SET score=NULL WHERE observation_id <> 1")
    before = "SELECT observation_id, round(score, 2) AS display_score FROM observations ORDER BY score LIMIT 3"
    context = ToolContext(
        connectors=[database], question="Show the three lowest measurements."
    )
    assert "includes NULL" in (_check(database, before, context) or "")
    # Give one repair opportunity without taking control of the answer.
    assert _check(database, before, context) is None
    assert (
        _check(database, before.replace("ORDER BY", "WHERE score IS NOT NULL ORDER BY"))
        is None
    )


def test_repeated_join_output_is_flagged_without_merging_distinct_ties(
    database: DuckDBDatabase,
) -> None:
    database.execute("INSERT INTO comparison VALUES (1,101)")
    before = """
        SELECT o.observation_id, c.comparison_id, o.score FROM observations o
        JOIN comparison c USING (observation_id) WHERE o.score IS NOT NULL
        ORDER BY o.score, o.observation_id LIMIT 3
    """
    assert "repeats identical rows" in (_check(database, before) or "")
    repaired = before.replace("SELECT", "SELECT DISTINCT")
    assert _check(database, repaired) is None
    assert list(database.execute(repaired)["observation_id"]) == [1, 2, 3]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT score FROM observations ORDER BY score LIMIT 3",  # same value is not the same item
        "SELECT observation_id FROM observations ORDER BY score NULLS FIRST LIMIT 2",  # rank key not visible
        "SELECT observation_id, score FROM observations ORDER BY score NULLS FIRST",  # no top-N
    ],
)
def test_does_not_claim_a_problem_without_visible_rank_evidence(
    database: DuckDBDatabase, sql: str
) -> None:
    assert _check(database, sql) is None


def test_can_explicitly_include_missing_ranking_values(
    database: DuckDBDatabase,
) -> None:
    ctx = ToolContext(
        connectors=[database],
        question="Show the lowest scores and include rows with missing scores.",
    )
    sql = "SELECT observation_id, score FROM observations ORDER BY score NULLS FIRST LIMIT 2"
    assert _check(database, sql, ctx) is None


def test_truncated_or_last_attempt_does_not_get_another_check(
    database: DuckDBDatabase,
) -> None:
    sql = "SELECT observation_id, score FROM observations ORDER BY score NULLS FIRST LIMIT 2"
    assert _check(database, sql, sliced=True) is None
    ctx = ToolContext(
        connectors=[database],
        question="Show the lowest two scores.",
        last_answer_attempt=True,
    )
    assert _check(database, sql, ctx) is None
