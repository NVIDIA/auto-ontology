# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import pytest
import sqlglot
from auto_ontology.retrieval.text_to_sql import chat_sql
from auto_ontology.retrieval.text_to_sql.react import (
    empty_result,
    fanout,
    loop,
    run_sql,
)
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.join_roles import (
    UnmappedPair,
    anonymous_slots,
    missing_binding,
)
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    FakeCatalog,
    SQLiteConnector,
)

SAFE = "Which station column means the arrival station: stop_1 or stop_2?"
PAIR = UnmappedPair(
    "main", "rides", "main", "stations", "id", ("stop_1", "stop_2"), SAFE
)
PICK = "SELECT DISTINCT s.id FROM rides r JOIN stations s ON {condition} ORDER BY s.id"
DATA = "CREATE TABLE stations(id INTEGER PRIMARY KEY); CREATE TABLE rides(id INTEGER PRIMARY KEY,stop_1 INTEGER REFERENCES stations(id),stop_2 INTEGER REFERENCES stations(id)); INSERT INTO stations VALUES(1),(2),(3); INSERT INTO rides VALUES(1,1,2),(2,2,3),(3,1,3);"


@pytest.fixture
def ctx(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    c = ToolContext(
        connectors=[SQLiteConnector(DATA)],
        question="Which stations were used for departures on these rides?",
        information_answers=True,
    )
    cat = FakeCatalog({"rides": ["id", "stop_1", "stop_2"], "stations": ["id"]})
    monkeypatch.setattr(run_sql, "catalog_for", lambda *_: cat)
    monkeypatch.setattr(empty_result, "catalog_for", lambda *_: cat)
    monkeypatch.setattr(chat_sql, "get_sql_query_timeout_seconds", lambda: 3)
    monkeypatch.setattr(fanout, "key_profiles", lambda *_: lambda *_: None)
    c.show_table(None, "stations")
    c.show_table(None, "rides")
    c.unmapped_join_pairs[("rides", "stations", "id")] = PAIR
    return c


@pytest.mark.parametrize(
    ("names", "opaque"),
    [
        (("stop_1", "stop_2"), True),
        (("f_a_id", "f_b_id"), True),
        (("payer_id", "payee_id"), False),
        (("origin", "destination"), False),
        (("manager_a_id", "team_b_id"), False),
        (("a", "b"), False),
    ],
)
def test_only_ordinal_slots_get_an_execution_hold(
    names: tuple[str, str], opaque: bool
) -> None:
    assert anonymous_slots(list(names)) is opaque


@pytest.mark.parametrize(
    "condition",
    [
        "r.stop_1 = s.id",
        "s.id = r.stop_2",
        "s.id = (r.stop_1)",
        "(s.id) = r.stop_1",
        "((s.id)) = ((r.stop_1))",
        "r.stop_1 = s.id OR s.id=r.stop_2",
        "s.id IN (r.stop_2,r.stop_1)",
    ],
)
def test_no_rows_or_sql_from_guessed_role_even_on_final(
    ctx: ToolContext, condition: str
) -> None:
    sql = PICK.format(condition=condition)
    assert SAFE in run_sql.run_sql(ctx, sql)
    assert not ctx.connectors[0].executed
    for final in [False, True]:
        ctx.last_answer_attempt = final
        _, answer = loop.submit(ctx, sql, "Guessed.")
        assert (
            answer
            and not answer.sql
            and answer.db_response is None
            and answer.response == SAFE
        )
    _, prose = loop.submit(ctx, response="Try SELECT * FROM rides.")
    assert prose and prose.response == SAFE
    assert not ctx.connectors[0].executed


@pytest.mark.parametrize(
    ("question", "condition", "ids"),
    [
        (
            "List stations used in either of the two station roles.",
            "s.id IN (r.stop_1,r.stop_2)",
            [1, 2, 3],
        ),
        (
            "List stations used in either of the two station roles.",
            "(s.id) IN (r.stop_1,(r.stop_2))",
            [1, 2, 3],
        ),
        (
            "Which stations were associated with rides regardless of their role?",
            "s.id=r.stop_1 OR s.id=r.stop_2",
            [1, 2, 3],
        ),
        (
            "Use stop_2 as the arrival reference. Which stations are arrivals?",
            "s.id=r.stop_2",
            [2, 3],
        ),
        (
            "Use stop_2 as the arrival reference. Which stations are arrivals?",
            "s.id=(r.stop_2)",
            [2, 3],
        ),
    ],
)
def test_legitimate_inclusion_and_named_key_are_retained(
    ctx: ToolContext, question: str, condition: str, ids: list[int]
) -> None:
    ctx.question = question
    _, ans = loop.submit(ctx, PICK.format(condition=condition), "Results.")
    assert ans and ans.db_response
    assert [r["id"] for r in json.loads(ans.db_response.result[0])] == ids


@pytest.mark.parametrize(
    "sql",
    [
        PICK.format(condition="s.id=stop_1 OR s.id=stop_2"),
        "SELECT s.id FROM rides r JOIN stations s ON r.stop_1=s.id UNION SELECT s.id FROM rides r JOIN stations s ON r.stop_2=s.id",
        "SELECT s.id FROM stations s WHERE s.id IN (SELECT stop_1 FROM rides UNION SELECT stop_2 FROM rides)",
        "SELECT s.id FROM stations s WHERE EXISTS (SELECT 1 FROM rides r WHERE r.stop_1=s.id OR r.stop_2=s.id)",
    ],
)
def test_role_decision_is_independent_of_equivalent_join_spelling(
    ctx: ToolContext, sql: str
) -> None:
    assert SAFE in run_sql.run_sql(ctx, sql)
    _, answer = loop.submit(ctx, sql, "Something")
    assert answer and answer.response == SAFE and answer.db_response is None
    assert not ctx.connectors[0].executed
    ctx.question = "List the stations in either role."
    _, answer = loop.submit(ctx, sql, "Stations")
    assert answer and answer.db_response
    assert sorted(r["id"] for r in json.loads(answer.db_response.result[0])) == [
        1,
        2,
        3,
    ]


def test_derived_alias_does_not_inherit_an_unrelated_key(ctx: ToolContext) -> None:
    stmt = sqlglot.parse_one(
        "WITH rides AS (SELECT 1 AS stop_1) SELECT s.id FROM rides r JOIN stations s ON r.stop_1=s.id"
    )
    assert missing_binding(ctx, stmt) is None


def test_either_market_is_not_either_relationship(ctx: ToolContext) -> None:
    ctx.question = "List the arrival stations for rides in either Brazil or Canada."
    assert (
        missing_binding(ctx, sqlglot.parse_one(PICK.format(condition="s.id=r.stop_1")))
        == SAFE
    )


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM rides",
        "SELECT r.id FROM rides r JOIN stations s ON r.id=s.id",
        "SELECT r.id FROM rides r JOIN stations s ON (r.stop_1 + 1)=s.id",
        "SELECT s.id FROM other.rides r JOIN stations s ON r.stop_1=s.id",
    ],
)
def test_unrelated_reads_are_not_held(ctx: ToolContext, sql: str) -> None:
    assert not missing_binding(ctx, sqlglot.parse_one(sql))


def test_other_evidence_and_grader_are_outside_the_guard(ctx: ToolContext) -> None:
    stmt = sqlglot.parse_one(PICK.format(condition="s.id=r.stop_2"))
    ctx.evidence = "Arrivals use stop_2."
    assert not missing_binding(ctx, stmt)
    ctx.evidence = ""
    ctx.join_definition_seen = True
    assert not missing_binding(ctx, stmt)
    ctx.join_definition_seen = False
    ctx.information_answers = False
    assert not missing_binding(ctx, stmt)
