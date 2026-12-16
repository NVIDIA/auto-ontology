# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
from typing import Any

import pytest
import sqlglot
from langchain_core.messages import AIMessage, ToolMessage

from auto_ontology.retrieval.text_to_sql.react import (
    agent as agent_module,
)
from auto_ontology.retrieval.text_to_sql.react import (
    config,
    evidence_conflict,
    loop,
)
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.evidence_conflict import (
    EvidenceConflict,
    EvidenceConflicts,
    extract_conflicts,
)
from auto_ontology.retrieval.text_to_sql.react.loop import EpisodeResult, Submission
from auto_ontology.retrieval.text_to_sql.agents.sql_execution import QueryResponse
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    FakeCatalog,
    ScriptedModel,
    SQLiteConnector,
    call,
)

SCRIPT = """
CREATE TABLE budget (event TEXT, category TEXT, amount REAL);
INSERT INTO budget VALUES
  ('gala', 'Parking', 5), ('gala', 'Other', 125),
  ('fair', 'Parking', 50), ('fair', 'Other', 50);
"""
CODE_SCRIPT = """
CREATE TABLE budget (event TEXT, category TEXT, amount REAL);
INSERT INTO budget VALUES ('gala', 'PKG', 5), ('gala', 'OTH', 125);
"""
CATALOG = {"budget": ["event", "category", "amount"]}

# The issue's fixture: Parking 5 of a 130 total is 3.846...%, while the
# evidence's formula — the same numerator over a count of rows — gives 250.
QUESTION_DEN = "What share of the gala event's total budget went to Parking?"
EVIDENCE_DEN = (
    "Compute the share as 100 * the Parking amount / the number of budget "
    "rows for the event."
)
SQL_EVIDENCE_DEN = (
    "SELECT 100 * (SELECT SUM(amount) FROM budget "
    "WHERE event = 'gala' AND category = 'Parking') / "
    "(SELECT COUNT(*) FROM budget WHERE event = 'gala') AS share"
)
SQL_QUESTION_DEN = (
    "SELECT 100 * SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 END) "
    "/ SUM(amount) AS share FROM budget WHERE event = 'gala'"
)

QUESTION_POP = "What share of the total budget across all events went to Parking?"
EVIDENCE_POP = (
    "Compute budget shares within the gala event only: use only the gala event's rows."
)
SQL_EVIDENCE_POP = (
    "SELECT 100 * SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 END) "
    "/ SUM(amount) AS share FROM budget WHERE event = 'gala'"
)
SQL_QUESTION_POP = (
    "SELECT 100 * SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 END) "
    "/ SUM(amount) AS share FROM budget"
)

QUESTION_CODE = "What share of the gala event's total budget went to Parking?"
EVIDENCE_CODE = "Parking is stored under the category code 'PKG'."
SQL_CODE = (
    "SELECT 100 * SUM(CASE WHEN category = 'PKG' THEN amount ELSE 0 END) "
    "/ SUM(amount) AS share FROM budget WHERE event = 'gala'"
)

# The same count denominator, reached through shapes a per-query text
# search over the submitted SQL alone would miss or misread.
SQL_CTE_DEN = (
    "WITH t AS (SELECT SUM(CASE WHEN category = 'Parking' THEN amount "
    "ELSE 0 END) AS p, COUNT(*) AS n FROM budget WHERE event = 'gala') "
    "SELECT 100.0 * p / n AS share FROM t"
)
SQL_DERIVED_DEN = (
    "SELECT 100.0 * p / n AS share FROM "
    "(SELECT SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 END) "
    "AS p, COUNT(*) AS n FROM budget WHERE event = 'gala') AS t"
)
SQL_AVG_DEN = (
    "SELECT 100 * AVG(CASE WHEN category = 'Parking' THEN amount ELSE 0 "
    "END) AS share FROM budget WHERE event = 'gala'"
)
SQL_FAITHFUL_EXTRA = (
    "SELECT 100 * SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 "
    "END) / SUM(amount) AS share, SUM(amount) / COUNT(*) AS per_row "
    "FROM budget WHERE event = 'gala'"
)
SQL_NESTED_DEN = (
    "SELECT 100 * SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 "
    "END) / (SELECT SUM(amount) FROM budget WHERE event = 'gala' AND "
    "event IN (SELECT event FROM budget GROUP BY event HAVING "
    "COUNT(*) > 1)) AS share FROM budget WHERE event = 'gala'"
)
SQL_COUNT_IDIOM = (
    "SELECT SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 END) "
    "/ SUM(CASE WHEN category = 'Parking' THEN 1 ELSE 0 END) AS per_row "
    "FROM budget WHERE event = 'gala'"
)
SQL_NULLIF_DEN = (
    "SELECT 100 * SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 "
    "END) / NULLIF(COUNT(*), 0) AS share FROM budget WHERE event = 'gala'"
)
# The evidence's count denominator, plus a second ratio the check cannot
# classify (a maximum states no basis): the unreadable ratio must not
# hide the readable one.
SQL_MIXED_DEN = (
    "SELECT 100 * SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 "
    "END) / COUNT(*) AS share, SUM(amount) / MAX(amount) AS per_peak "
    "FROM budget WHERE event = 'gala'"
)
# The finding's mixed shape: the share divides by the count and an extra
# column by the total — one ratio on the evidence's basis, one on the
# question's.
SQL_MIXED_SUM_DEN = (
    "SELECT 100 * SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 "
    "END) / COUNT(*) AS share, SUM(amount) / SUM(amount) AS whole "
    "FROM budget WHERE event = 'gala'"
)
SQL_IIF_IDIOM = (
    "SELECT SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 END) "
    "/ SUM(IIF(category = 'Parking', 1, 0)) AS per_row "
    "FROM budget WHERE event = 'gala'"
)
SQL_BOOLEAN_SUM_IDIOM = (
    "SELECT SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 END) "
    "/ SUM(category = 'Parking') AS per_row "
    "FROM budget WHERE event = 'gala'"
)
# A faithful share; the average sits in a WHERE subquery, a scope of its
# own, and is not one of this statement's ratios.
SQL_AVG_IN_SUBQUERY = (
    "SELECT 100 * SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 "
    "END) / SUM(amount) AS share FROM budget WHERE event = 'gala' "
    "AND amount > (SELECT AVG(amount) FROM budget)"
)
# The issue's division, computed inside a CTE body or a derived table's
# body: the outer query only reads the projected column, so the ratio is
# the body's — and it returns the issue's 250 all the same.
SQL_CTE_BODY_DEN = (
    "WITH t AS (SELECT 100.0 * SUM(CASE WHEN category = 'Parking' THEN "
    "amount ELSE 0 END) / COUNT(*) AS share FROM budget "
    "WHERE event = 'gala') SELECT share FROM t"
)
SQL_DERIVED_BODY_DEN = (
    "SELECT share FROM (SELECT 100.0 * SUM(CASE WHEN category = 'Parking' "
    "THEN amount ELSE 0 END) / COUNT(*) AS share FROM budget "
    "WHERE event = 'gala') AS t"
)
# Two rewrites of SQL_FAITHFUL_EXTRA's shape: the share follows the
# question, and the extra column divides by a count in a different way
# each time.
SQL_FAITHFUL_REWRITE_1 = (
    "SELECT 100 * SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 "
    "END) / SUM(amount) AS share, SUM(amount) / COUNT(event) AS per_row "
    "FROM budget WHERE event = 'gala'"
)
SQL_FAITHFUL_REWRITE_2 = (
    "SELECT 100 * SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 "
    "END) / SUM(amount) AS share, AVG(amount) AS per_row "
    "FROM budget WHERE event = 'gala'"
)
SQL_AND_IDIOM = (
    "SELECT SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 END) "
    "/ SUM(event = 'gala' AND category = 'Parking') AS per_row "
    "FROM budget WHERE event = 'gala'"
)


class _Model:
    def with_structured_output(self, *_a: Any, **_k: Any) -> None:
        raise AssertionError("extraction is patched in these tests")


@pytest.fixture(autouse=True)
def enable_conflict_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EVIDENCE_CONFLICT_CHECK", "true")


@pytest.fixture
def extracted(monkeypatch: pytest.MonkeyPatch) -> list[list[EvidenceConflict]]:
    """Set ``extracted[0]`` to what the model reads from the two texts."""
    calls: list[list[EvidenceConflict]] = [[]]

    def fake(_llm: Any, _messages: Any, _schema: Any) -> EvidenceConflicts:
        calls.append(calls[0])
        return EvidenceConflicts(conflicts=calls[0])

    monkeypatch.setattr(evidence_conflict, "invoke_with_structured_output", fake)
    return calls


def _ctx(
    monkeypatch: pytest.MonkeyPatch,
    question: str,
    evidence: str,
    script: str = SCRIPT,
) -> ToolContext:
    catalog = FakeCatalog(CATALOG)
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    context = ToolContext(
        connectors=[SQLiteConnector(script)],
        question=question,
        evidence=evidence,
        prediction_llm=_Model(),
    )
    for name in CATALOG:
        context.show_table(None, name)
    return context


def _denominator_conflict() -> EvidenceConflict:
    return EvidenceConflict(
        kind="denominator",
        question_phrase="share of the gala event's total budget",
        evidence_phrase="the number of budget rows for the event",
        question_basis="sum",
        evidence_basis="count",
    )


def _population_conflict() -> EvidenceConflict:
    return EvidenceConflict(
        kind="population",
        question_phrase="across all events",
        evidence_phrase="within the gala event only",
    )


def _share(submission: Any) -> float:
    return json.loads(submission.db_response.result[0])[0]["share"]


def test_the_check_is_on_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEXT_TO_SQL_REACT_EVIDENCE_CONFLICT_CHECK", raising=False)
    assert config.evidence_conflict_check_enabled()
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EVIDENCE_CONFLICT_CHECK", "false")
    assert not config.evidence_conflict_check_enabled()


def test_a_count_denominator_is_held_back_once(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_EVIDENCE_DEN)

    assert submission is None
    assert observation.startswith(
        "Not accepted yet. The supplied evidence conflicts with the question:"
    )
    assert "share of the gala event's total budget" in observation
    assert "the number of budget rows for the event" in observation
    assert ctx.connectors[0].executed == []

    observation, submission = loop.submit(ctx, SQL_EVIDENCE_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    # The accepted query still applies the conflicting formula, so the
    # episode records it for the answer's note.
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_a_unanimous_hold_back_fires_once_per_conflict_not_per_query(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # One hold-back per conflict per episode: a resubmission that only
    # changes the output alias is the same conflict, so it is accepted
    # at once and recorded for the answer's note, not bounced again.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_EVIDENCE_DEN)

    assert submission is None
    assert "conflicts with the question" in observation

    observation, submission = loop.submit(
        ctx, SQL_EVIDENCE_DEN.replace(" AS share", " AS pct")
    )

    assert observation == "Accepted."
    assert submission is not None
    pct = json.loads(submission.db_response.result[0])[0]["pct"]
    assert pct == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_a_mixed_hold_back_covers_the_unanimous_rewrite(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # A hold-back earned on one ratio's say-so covers the conflict: a
    # rewrite that drops the faithful share and keeps only the
    # evidence's ratio is accepted at once, not bounced again.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_FAITHFUL_EXTRA)

    assert submission is None
    assert "conflicts with the question" in observation

    observation, submission = loop.submit(ctx, SQL_EVIDENCE_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_a_question_denominator_is_accepted_at_once(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_QUESTION_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(100 * 5 / 130)
    assert ctx.evidence_conflicts_applied == []


def test_a_population_conflict_is_held_back_once(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_population_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_POP, EVIDENCE_POP)

    observation, submission = loop.submit(ctx, SQL_EVIDENCE_POP)

    assert submission is None
    assert "across all events" in observation
    assert "within the gala event only" in observation
    assert "the answer will say the two conflict" in observation
    assert ctx.connectors[0].executed == []

    observation, submission = loop.submit(ctx, SQL_EVIDENCE_POP)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(100 * 5 / 130)
    # A population conflict is never recorded as applied: no deterministic
    # check can tell which population an accepted query used.
    assert ctx.evidence_conflicts_applied == []


def test_a_population_conflict_lets_a_rewritten_query_through(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_population_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_POP, EVIDENCE_POP)

    assert loop.submit(ctx, SQL_EVIDENCE_POP)[1] is None
    # The hold-back is once per conflict, not once per query text: a model
    # that complied is not bounced again for its rewrite, which is accepted
    # at once and answers the question as asked.
    observation, submission = loop.submit(ctx, SQL_QUESTION_POP)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(100 * 55 / 230)
    assert ctx.evidence_conflicts_applied == []


def test_a_compatible_formula_is_honored(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The extraction reads the evidence's formula as dividing by the total,
    # as the question does: the bases agree, so grounding drops it and the
    # query the evidence describes is accepted at once.
    extracted[0] = [
        EvidenceConflict(
            kind="denominator",
            question_phrase="share of the gala event's total budget",
            evidence_phrase="the Parking amount over the total budget amount",
            question_basis="sum",
            evidence_basis="sum",
        )
    ]
    evidence = (
        "Compute the share as the Parking amount over the total budget "
        "amount, times 100."
    )
    ctx = _ctx(monkeypatch, QUESTION_DEN, evidence)

    observation, submission = loop.submit(ctx, SQL_QUESTION_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(100 * 5 / 130)
    assert ctx.evidence_conflicts_applied == []


def test_a_stored_code_mapping_is_honored(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = []
    ctx = _ctx(monkeypatch, QUESTION_CODE, EVIDENCE_CODE, script=CODE_SCRIPT)

    observation, submission = loop.submit(ctx, SQL_CODE)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(100 * 5 / 130)
    assert ctx.evidence_conflicts_applied == []


def test_no_evidence_means_no_extraction_and_no_hold_back(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, "")

    observation, submission = loop.submit(ctx, SQL_EVIDENCE_DEN)

    assert observation == "Accepted."
    assert submission is not None
    # The patched call appends once per invocation; only the fixture's
    # initial entry is present, so extraction never ran.
    assert len(extracted) == 1


def test_extraction_keeps_only_grounded_conflicts(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    ungrounded_question = EvidenceConflict(
        kind="denominator",
        question_phrase="share of the whole company's budget",
        evidence_phrase="the number of budget rows for the event",
        question_basis="sum",
        evidence_basis="count",
    )
    ungrounded_evidence = EvidenceConflict(
        kind="denominator",
        question_phrase="share of the gala event's total budget",
        evidence_phrase="the number of events held",
        question_basis="sum",
        evidence_basis="count",
    )
    extracted[0] = [ungrounded_question, ungrounded_evidence, _denominator_conflict()]

    assert extract_conflicts(_Model(), QUESTION_DEN, EVIDENCE_DEN) == [
        _denominator_conflict()
    ]


def test_extraction_drops_a_population_conflict_with_one_phrase(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    same = EvidenceConflict(
        kind="population",
        question_phrase="total budget",
        evidence_phrase="total budget",
    )
    extracted[0] = [same]

    assert extract_conflicts(_Model(), QUESTION_DEN, EVIDENCE_DEN) == []


def _reply(*calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


def _episode_ctx(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    monkeypatch.setattr(
        loop,
        "retrieve",
        lambda _ctx, query, kinds=None: "TABLE budget (for query)",
    )
    monkeypatch.setattr(
        loop, "information", lambda _ctx, query, kinds=None: f"TERM {query}"
    )
    return ctx


def test_an_episode_fixes_the_query_after_the_hold_back(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_denominator_conflict()]
    ctx = _episode_ctx(monkeypatch)
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=SQL_EVIDENCE_DEN, response="250%.")),
            _reply(call("submit", "2", sql=SQL_QUESTION_DEN, response="3.846%.")),
        ]
    )

    result = loop.run_episode(model, ctx, QUESTION_DEN, EVIDENCE_DEN)

    assert result.reason == "submitted"
    assert result.submission is not None
    assert _share(result.submission) == pytest.approx(100 * 5 / 130)
    observations = [m.content for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert any("conflicts with the question" in text for text in observations)
    assert ctx.evidence_conflicts_applied == []


def test_an_episode_that_insists_records_the_conflict(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_denominator_conflict()]
    ctx = _episode_ctx(monkeypatch)
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=SQL_EVIDENCE_DEN, response="250%.")),
            _reply(call("submit", "2", sql=SQL_EVIDENCE_DEN, response="250%.")),
        ]
    )

    result = loop.run_episode(model, ctx, QUESTION_DEN, EVIDENCE_DEN)

    assert result.reason == "submitted"
    assert result.submission is not None
    assert _share(result.submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_the_answer_names_the_conflict_it_follows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_response = QueryResponse(result=['[{"share": 250.0}]'], sliced=False)
    submission = Submission(
        SQL_EVIDENCE_DEN, "Parking's share is 250%.", "", db_response
    )

    def episode(
        _llm: object, ctx: ToolContext, *a: object, **k: object
    ) -> EpisodeResult:
        ctx.evidence_conflicts_applied = [_denominator_conflict()]
        return EpisodeResult(submission, "submitted", 1, [])

    monkeypatch.setattr(agent_module, "run_episode", episode)
    state = {
        "initial_question": QUESTION_DEN,
        "evidence": EVIDENCE_DEN,
        "llm": SimpleNamespace(),
        "connectors": [SimpleNamespace(database_name="shop", dialect="sqlite")],
        "semantic_retriever": object(),
        "path_state": {"target_db": "shop"},
    }

    result = agent_module.ReactSQLAgent().execute(state)

    generation = result["path_state"]["sql_generation_result"]
    assert "Note: the supplied evidence conflicts with the question" in (
        generation.response
    )
    assert "the number of budget rows for the event" in generation.response
    assert "This answer follows the evidence" in generation.response
    assert "Note: the supplied evidence conflicts" in generation.thought


def _agent_state(
    monkeypatch: pytest.MonkeyPatch, model: ScriptedModel
) -> dict[str, Any]:
    """State for a full agent run over the gala fixture.

    The model retrieves the budget table first — a submit before any
    retrieve is refused for the table not being in view — and the
    retrieve shows the table, as the real one does. The episode model
    is also the prediction llm: extraction is patched in these tests,
    but the attribute must exist for the extraction to run at all.
    """
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: FakeCatalog(CATALOG))

    def _retrieve(ctx: ToolContext, query: str, kinds: Any = None) -> str:
        ctx.show_table(None, "budget")
        return "TABLE budget (for query)"

    monkeypatch.setattr(loop, "retrieve", _retrieve)
    monkeypatch.setattr(
        loop, "information", lambda _ctx, query, kinds=None: f"TERM {query}"
    )
    model.with_structured_output = lambda *_a: None
    return {
        "initial_question": QUESTION_DEN,
        "evidence": EVIDENCE_DEN,
        "llm": model,
        "connectors": [SQLiteConnector(SCRIPT)],
        "semantic_retriever": object(),
        "path_state": {},
    }


def _agent_share(result: dict[str, Any]) -> float:
    return json.loads(result["path_state"]["sql_response_from_db"][0])[0]["share"]


def test_a_conflict_is_held_back_and_answered_through_the_agent(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The caller-level path: the gala Parking question and its
    # row-count evidence go through the agent — the entry point the
    # chat worker runs — not a direct submit. The first query is held
    # back with the conflict message, the rewrite answers the question
    # as asked, and the final result is the share on the question's
    # basis, with no conflict note on a faithful answer.
    extracted[0] = [_denominator_conflict()]
    model = ScriptedModel(
        [
            _reply(call("retrieve", "0", query="budget")),
            _reply(call("submit", "1", sql=SQL_EVIDENCE_DEN, response="250%.")),
            _reply(call("submit", "2", sql=SQL_QUESTION_DEN, response="3.846%.")),
        ]
    )

    result = agent_module.ReactSQLAgent().execute(_agent_state(monkeypatch, model))

    assert result["decision"] == "valid_sql"
    generation = result["path_state"]["sql_generation_result"]
    assert generation.sql_code == SQL_QUESTION_DEN
    assert _agent_share(result) == pytest.approx(100 * 5 / 130)
    observations = [m.content for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert any("conflicts with the question" in text for text in observations)
    assert generation.response == "3.846%."
    assert "conflicts with the question" not in generation.response


def test_an_insistent_answer_names_the_conflict_through_the_agent(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The same caller-level path, with the model insisting on the
    # evidence's formula: the final result is the evidence's 250, and
    # the answer names the conflict it follows.
    extracted[0] = [_denominator_conflict()]
    model = ScriptedModel(
        [
            _reply(call("retrieve", "0", query="budget")),
            _reply(call("submit", "1", sql=SQL_EVIDENCE_DEN, response="250%.")),
            _reply(call("submit", "2", sql=SQL_EVIDENCE_DEN, response="250%.")),
        ]
    )

    result = agent_module.ReactSQLAgent().execute(_agent_state(monkeypatch, model))

    assert result["decision"] == "valid_sql"
    generation = result["path_state"]["sql_generation_result"]
    assert generation.sql_code == SQL_EVIDENCE_DEN
    assert _agent_share(result) == pytest.approx(250.0)
    assert "Note: the supplied evidence conflicts with the question" in (
        generation.response
    )
    assert "This answer follows the evidence" in generation.response


def test_a_mixed_answer_carries_a_neutral_note_through_the_agent(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # And the mixed case through the same path: the share divides by
    # the count and an extra column by the total, so the answer names
    # the conflict neutrally — it must not claim the answer follows
    # the evidence.
    extracted[0] = [_denominator_conflict()]
    model = ScriptedModel(
        [
            _reply(call("retrieve", "0", query="budget")),
            _reply(call("submit", "1", sql=SQL_MIXED_SUM_DEN, response="250%.")),
            _reply(call("submit", "2", sql=SQL_MIXED_SUM_DEN, response="250%.")),
        ]
    )

    result = agent_module.ReactSQLAgent().execute(_agent_state(monkeypatch, model))

    assert result["decision"] == "valid_sql"
    generation = result["path_state"]["sql_generation_result"]
    assert generation.sql_code == SQL_MIXED_SUM_DEN
    assert _agent_share(result) == pytest.approx(250.0)
    assert "Check which basis this answer uses" in generation.response
    assert "This answer follows the evidence" not in generation.response


def test_a_stub_draft_falls_back_to_answer_prose_before_the_mixed_note(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # With synthesis off, a mixed-query submission that supplies only
    # "..." must not reach the user as an ellipsis with a caveat: the
    # stub falls back to the result prose, and the mixed note is
    # appended to that as usual. The flag is pinned off here so an
    # exported TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS=true does not flip
    # this test into the synthesis path it is not testing.
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS", "false")
    extracted[0] = [_denominator_conflict()]
    model = ScriptedModel(
        [
            _reply(call("retrieve", "0", query="budget")),
            _reply(call("submit", "1", sql=SQL_MIXED_SUM_DEN, response="...")),
            _reply(call("submit", "2", sql=SQL_MIXED_SUM_DEN, response="...")),
        ]
    )

    result = agent_module.ReactSQLAgent().execute(_agent_state(monkeypatch, model))

    assert result["decision"] == "valid_sql"
    generation = result["path_state"]["sql_generation_result"]
    assert generation.response.startswith("Here is the result of the query.")
    assert "Check which basis this answer uses" in generation.response
    assert "This answer follows the evidence" not in generation.response


def test_a_stub_draft_falls_back_to_answer_prose_with_synthesis_on(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The same stub draft, but synthesis is on and the result exceeds
    # its preview: the draft is normalised before synthesis, so the
    # answer is the rows-only fallback prose, not an ellipsis with a
    # caveat, and the mixed note is still appended to it. The query
    # returns 5000 rows through a recursive CTE — no join, so no
    # fan-out refusal stands between the submits — and mixes a count
    # ratio with a sum ratio, so the first submit is held back and the
    # second is accepted with the note.
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS", "true")
    extracted[0] = [_denominator_conflict()]
    sql = (
        "WITH RECURSIVE n(x) AS "
        "(SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 5000) "
        "SELECT 100.0 * x / (SELECT COUNT(*) FROM budget) AS share, "
        "x / (SELECT SUM(amount) FROM budget) AS whole, x FROM n"
    )
    model = ScriptedModel(
        [
            _reply(call("retrieve", "0", query="budget")),
            _reply(call("submit", "1", sql=sql, response="...")),
            _reply(call("submit", "2", sql=sql, response="...")),
        ]
    )

    result = agent_module.ReactSQLAgent().execute(_agent_state(monkeypatch, model))

    assert result["decision"] == "valid_sql"
    generation = result["path_state"]["sql_generation_result"]
    assert generation.response.startswith("Only part of the result is available.")
    assert "Check which basis this answer uses" in generation.response
    assert "This answer follows the evidence" not in generation.response


def test_evidence_passed_as_an_argument_reaches_the_conflict_check(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # A caller that passes evidence only as run_episode's argument —
    # the context's evidence and question both left unset — still gets
    # its conflicts read: the argument is the episode's evidence, so
    # it is stored on the context at entry, and the episode question
    # stands as the context's question, so the submit-time check reads
    # it. The first submit of the count-based query is held back, and
    # the resubmitted question-based query is accepted.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, "", "")
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=SQL_EVIDENCE_DEN, response="x")),
            _reply(call("submit", "2", sql=SQL_QUESTION_DEN, response="x")),
        ]
    )

    result = loop.run_episode(model, ctx, QUESTION_DEN, evidence=EVIDENCE_DEN)

    assert "EVIDENCE\n" + EVIDENCE_DEN in model.seen[0][1].content
    assert ctx.evidence == EVIDENCE_DEN
    assert ctx.question == QUESTION_DEN
    assert result.reason == "submitted"
    assert result.submission.sql == SQL_QUESTION_DEN


def test_the_episode_model_reads_conflicts_when_no_client_is_supplied(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # A direct caller that supplies the episode model but leaves the
    # context's extraction client unset still gets its conflicts read:
    # the episode model stands as that client at entry, so the first
    # submit of the count-based query is held back instead of the
    # check reading nothing and caching the empty result.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, "", "")
    ctx.prediction_llm = None
    model = ScriptedModel(
        [
            _reply(call("submit", "1", sql=SQL_EVIDENCE_DEN, response="x")),
            _reply(call("submit", "2", sql=SQL_QUESTION_DEN, response="x")),
        ]
    )
    monkeypatch.setattr(
        model, "with_structured_output", lambda *_a, **_k: None, raising=False
    )

    result = loop.run_episode(model, ctx, QUESTION_DEN, evidence=EVIDENCE_DEN)

    assert ctx.prediction_llm is model
    assert result.reason == "submitted"
    assert result.submission.sql == SQL_QUESTION_DEN


def test_a_cte_denominator_is_held_back_once(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The denominator is a bare column here; its basis is the COUNT its
    # CTE projects, so the query applies the evidence's formula all the
    # same and the wrong number is the issue's 250.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_CTE_DEN)

    assert submission is None
    assert "conflicts with the question" in observation
    assert ctx.connectors[0].executed == []

    observation, submission = loop.submit(ctx, SQL_CTE_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_a_derived_table_denominator_is_held_back_once(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_DERIVED_DEN)

    assert submission is None
    assert "conflicts with the question" in observation

    observation, submission = loop.submit(ctx, SQL_DERIVED_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_an_average_form_is_held_back_once(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # No division at all: the average over the event's rows is the
    # numerator over a count of rows, and returns the issue's 250.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_AVG_DEN)

    assert submission is None
    assert "conflicts with the question" in observation
    assert ctx.connectors[0].executed == []

    observation, submission = loop.submit(ctx, SQL_AVG_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_a_faithful_query_with_an_average_column_is_noted_neutrally(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The share itself divides by the total, as the question asks; the
    # extra per-row column divides by a count, which earns the query one
    # hold-back — a classified ratio on the evidence's basis is enough
    # for that, and a hold-back is cheap. But the query is not recorded
    # as following the evidence: not every ratio agrees. Its answer
    # still carries the neutral note — one ratio follows the evidence's
    # basis, so the conflict must be disclosed without claiming a side
    # was followed. A false note is worse than none; no note is worse
    # than a neutral one.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_FAITHFUL_EXTRA)

    assert submission is None
    assert "conflicts with the question" in observation
    assert ctx.connectors[0].executed == []

    observation, submission = loop.submit(ctx, SQL_FAITHFUL_EXTRA)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(100 * 5 / 130)
    assert ctx.evidence_conflicts_applied == []
    assert ctx.evidence_conflicts_mixed == [_denominator_conflict()]


def test_a_nested_count_in_the_denominator_subquery_is_not_its_basis(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The denominator's subquery projects a SUM; the COUNT inside its
    # HAVING belongs to a different scope and does not make the
    # denominator a count, so this faithful query is accepted at once.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_NESTED_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(100 * 5 / 130)
    assert ctx.evidence_conflicts_applied == []


def test_a_count_idiom_denominator_is_not_the_sum_basis(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # SUM(CASE ... THEN 1 ELSE 0 END) counts rows; it is not a total.
    # With the evidence's basis the sum and the question's the count, a
    # query over the idiom follows the question and is accepted at once.
    conflict = EvidenceConflict(
        kind="denominator",
        question_phrase="share of the gala event's total budget",
        evidence_phrase="the number of budget rows for the event",
        question_basis="count",
        evidence_basis="sum",
    )
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [conflict]

    observation, submission = loop.submit(ctx, SQL_COUNT_IDIOM)

    assert observation == "Accepted."
    assert submission is not None
    per_row = json.loads(submission.db_response.result[0])[0]["per_row"]
    assert per_row == pytest.approx(5.0)
    assert ctx.evidence_conflicts_applied == []


def test_reciprocal_and_function_divisions_apply_their_denominator(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # Shapes SQLite cannot run are read off the parsed statement alone:
    # a reciprocal power, integer division and SAFE_DIVIDE all divide by
    # the count their denominator states.
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [_denominator_conflict()]
    for sql, dialect in (
        (
            "SELECT 100 * SUM(amount) * POWER(COUNT(*), -1) AS share "
            "FROM budget WHERE event = 'gala'",
            None,
        ),
        ("SELECT SUM(amount) DIV COUNT(*) AS share FROM budget", "mysql"),
        (
            "SELECT SAFE_DIVIDE(SUM(amount), COUNT(*)) AS share FROM budget",
            "bigquery",
        ),
    ):
        statement = sqlglot.parse_one(sql, read=dialect)
        assert evidence_conflict.applied_conflicts(ctx, statement) == [
            _denominator_conflict()
        ], sql


def test_the_last_attempt_still_records_an_applied_conflict(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The last attempt is never held back, but the conflicts are still
    # read so the accepted query's conflict reaches the answer's note.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.last_answer_attempt = True

    observation, submission = loop.submit(ctx, SQL_EVIDENCE_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_extraction_drops_a_conflict_stated_in_a_word_or_two(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # "total budget" is verbatim in the question, but a word or two
    # states no side of a conflict; grounding requires a real phrase.
    extracted[0] = [
        EvidenceConflict(
            kind="denominator",
            question_phrase="total budget",
            evidence_phrase="the number of budget rows for the event",
            question_basis="sum",
            evidence_basis="count",
        )
    ]

    assert extract_conflicts(_Model(), QUESTION_DEN, EVIDENCE_DEN) == []


def test_extraction_drops_a_basis_either_side_wording_denies(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The phrases ground, but the evidence's words state a total while
    # the extraction labels its basis a count, and the question's words
    # state a total while the extraction labels its basis a count: a
    # label is the model's own, so a denominator conflict survives only
    # when each side's wording states the basis it is labelled with.
    # A genuine total-versus-count conflict, where each side states its
    # own basis, is still retained.
    evidence = (
        "Compute the share as the Parking amount over the total budget "
        "amount for the event, out of the number of budget rows for the event."
    )
    phrases = {
        "question_phrase": "share of the gala event's total budget",
        "evidence_phrase": "the total budget amount for the event",
    }
    evidence_mislabelled = EvidenceConflict(
        kind="denominator", question_basis="sum", evidence_basis="count", **phrases
    )
    question_mislabelled = EvidenceConflict(
        kind="denominator", question_basis="count", evidence_basis="sum", **phrases
    )
    genuine = EvidenceConflict(
        kind="denominator",
        question_phrase="share of the gala event's total budget",
        evidence_phrase="the number of budget rows for the event",
        question_basis="sum",
        evidence_basis="count",
    )
    extracted[0] = [evidence_mislabelled, question_mislabelled, genuine]

    assert extract_conflicts(_Model(), QUESTION_DEN, evidence) == [genuine]


def test_a_nullif_guarded_count_denominator_is_held_back_once(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # NULLIF(COUNT(*), 0) is the standard divide-by-zero guard: it states
    # its first argument's basis, so the guarded query applies the
    # evidence's formula all the same and returns the issue's 250.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_NULLIF_DEN)

    assert submission is None
    assert "conflicts with the question" in observation
    assert ctx.connectors[0].executed == []

    observation, submission = loop.submit(ctx, SQL_NULLIF_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_wrapper_denominators_apply_their_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Shapes SQLite cannot run are read off the parsed statement alone:
    # a GREATEST guard and a windowed count used as a denominator state
    # the count basis, as an IFNULL guard (a COALESCE to sqlglot) does;
    # a guarded total still states the total.
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [_denominator_conflict()]
    for sql in (
        "SELECT SUM(amount) / GREATEST(COUNT(*), 1) AS share FROM budget",
        "SELECT SUM(amount) / (COUNT(*) OVER ()) AS share FROM budget",
        "SELECT SUM(amount) / IFNULL(COUNT(*), 1) AS share FROM budget",
    ):
        statement = sqlglot.parse_one(sql, read="sqlite")
        assert evidence_conflict.applied_conflicts(ctx, statement) == [
            _denominator_conflict()
        ], sql
    statement = sqlglot.parse_one(
        "SELECT SUM(amount) / NULLIF(SUM(amount), 0) AS share FROM budget",
        read="sqlite",
    )
    assert evidence_conflict.applied_conflicts(ctx, statement) == []


def test_a_filtered_count_denominator_is_held_back_and_noted(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_denominator_conflict()]
    sql = SQL_NULLIF_DEN.replace(
        "COUNT(*)", "COUNT(*) FILTER (WHERE amount IS NOT NULL)"
    )
    model = ScriptedModel(
        [
            _reply(call("retrieve", "0", query="budget")),
            _reply(call("submit", "1", sql=sql, response="Calculated the share.")),
            _reply(call("submit", "2", sql=sql, response="Calculated the share.")),
        ]
    )

    result = agent_module.ReactSQLAgent().execute(_agent_state(monkeypatch, model))

    assert _agent_share(result) == pytest.approx(250.0)
    assert any(
        "Not accepted yet" in m.content
        for m in model.seen[-1]
        if isinstance(m, ToolMessage)
    )
    assert "This answer follows the evidence" in (
        result["path_state"]["sql_generation_result"].response
    )


@pytest.mark.parametrize(
    ("denominator", "basis"),
    [
        ("SUM(amount) FILTER (WHERE amount > 0)", "sum"),
        ("COUNT(*) FILTER (WHERE amount > 0) OVER ()", "count"),
        ("SUM(amount) FILTER (WHERE amount > 0) OVER ()", "sum"),
    ],
)
def test_filtered_aggregate_denominators_keep_their_basis(
    denominator: str, basis: str
) -> None:
    statement = sqlglot.parse_one(
        f"SELECT amount / ({denominator}) FROM budget", read="sqlite"
    )
    assert evidence_conflict._ratio_bases(statement) == [basis]


@pytest.mark.parametrize(
    ("phrase", "basis"),
    [
        (
            "sum(amount) / count(*) filter "
            "(where amount > (select sum(amount) from budget))",
            "count",
        ),
        (
            "divide(sum(amount), count(*) filter "
            "(where amount > (select sum(amount) from budget))) * 100",
            "count",
        ),
        (
            "divide(sum(amount), sum(amount) filter "
            "(where amount > (select count(*) from budget))) * 100",
            "sum",
        ),
        (
            "divide(sum(amount), sum(amount) + count(*) filter "
            "(where amount > (select sum(amount) from budget))) * 100",
            None,
        ),
        (
            "divide(sum(amount), max(amount) filter "
            "(where amount > (select count(*) from budget))) * 100",
            None,
        ),
    ],
)
def test_a_filter_predicate_cannot_change_the_evidence_formulas_basis(
    phrase: str, basis: str | None
) -> None:
    assert evidence_conflict._phrase_states_basis(phrase, "count") == (basis == "count")
    assert evidence_conflict._phrase_states_basis(phrase, "sum") == (basis == "sum")


def test_a_text_denominator_is_still_read_when_it_is_not_sql() -> None:
    assert evidence_conflict._phrase_states_basis(
        "divide(sum(amount), number of budget rows) * 100", "count"
    )
    assert evidence_conflict._phrase_states_basis(
        "divide(sum(amount), count(eligible budget rows)) * 100", "count"
    )


def test_an_unreadable_ratio_does_not_hide_an_evidence_denominator(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # One ratio divides by the evidence's count; the other, over a
    # maximum, states no basis the check can read. The query is still
    # held back once — a hold-back is cheap and states its own reason —
    # but it is not recorded as following the evidence, since not every
    # ratio agrees: a false note is worse than none.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_MIXED_DEN)

    assert submission is None
    assert "conflicts with the question" in observation
    # The resubmission is recorded for the neutral mixed note — one
    # ratio agrees, not all — so the closing promises the answer will
    # say the two conflict.
    assert "the answer will say the two conflict" in observation
    assert "say in your answer that the two conflict" not in observation
    assert ctx.connectors[0].executed == []

    observation, submission = loop.submit(ctx, SQL_MIXED_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == []
    assert ctx.evidence_conflicts_mixed == [_denominator_conflict()]


def test_an_iif_count_idiom_denominator_is_not_the_sum_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # sqlglot reads IIF as an If, not a Case; its 1/0 branches count rows
    # all the same. With the evidence's basis the sum and the question's
    # the count, a query over the idiom follows the question.
    conflict = EvidenceConflict(
        kind="denominator",
        question_phrase="share of the gala event's total budget",
        evidence_phrase="the number of budget rows for the event",
        question_basis="count",
        evidence_basis="sum",
    )
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [conflict]

    observation, submission = loop.submit(ctx, SQL_IIF_IDIOM)

    assert observation == "Accepted."
    assert submission is not None
    per_row = json.loads(submission.db_response.result[0])[0]["per_row"]
    assert per_row == pytest.approx(5.0)
    assert ctx.evidence_conflicts_applied == []


def test_a_boolean_sum_denominator_is_not_the_sum_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # SUM over a bare comparison sums 1s and 0s: a count of the rows the
    # comparison holds for, not a total of a quantity.
    conflict = EvidenceConflict(
        kind="denominator",
        question_phrase="share of the gala event's total budget",
        evidence_phrase="the number of budget rows for the event",
        question_basis="count",
        evidence_basis="sum",
    )
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [conflict]

    observation, submission = loop.submit(ctx, SQL_BOOLEAN_SUM_IDIOM)

    assert observation == "Accepted."
    assert submission is not None
    per_row = json.loads(submission.db_response.result[0])[0]["per_row"]
    assert per_row == pytest.approx(5.0)
    assert ctx.evidence_conflicts_applied == []


def test_a_ratio_inside_a_subquery_is_not_the_statements_ratio(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The average in the WHERE subquery is that subquery's ratio, not
    # this statement's: it neither makes the faithful share an evidence
    # ratio nor stands in its way.
    statement = sqlglot.parse_one(SQL_AVG_IN_SUBQUERY, read="sqlite")
    assert evidence_conflict._ratio_bases(statement) == ["sum"]

    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_AVG_IN_SUBQUERY)

    assert observation == "Accepted."
    assert submission is not None
    assert ctx.evidence_conflicts_applied == []


def test_extraction_keeps_a_formula_shaped_evidence_phrase(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The issue's hint is formula-shaped, as BIRD evidence is: the
    # phrase is a single token, but a formula states a side exactly, so
    # grounding keeps it where a bare word or two would be dropped.
    evidence = "Compute the share as DIVIDE(SUM(amount), COUNT(event))."
    conflict = EvidenceConflict(
        kind="denominator",
        question_phrase="share of the gala event's total budget",
        evidence_phrase="DIVIDE(SUM(amount), COUNT(event))",
        question_basis="sum",
        evidence_basis="count",
    )

    assert evidence_conflict._grounded(conflict, QUESTION_DEN, evidence)
    extracted[0] = [conflict]
    assert extract_conflicts(_Model(), QUESTION_DEN, evidence) == [conflict]


def test_a_table_alias_shadows_an_inherited_cte(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Inside the subquery, t is the aliased budget table, not the outer
    # CTE: t.n is that table's column, which states no basis the check
    # can follow, so the denominator is not read as the CTE's count.
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [_denominator_conflict()]
    statement = sqlglot.parse_one(
        "WITH t AS (SELECT COUNT(*) AS n FROM budget) "
        "SELECT SUM(amount) / (SELECT t.n FROM budget AS t LIMIT 1) "
        "AS share FROM budget",
        read="sqlite",
    )

    assert evidence_conflict.applied_conflicts(ctx, statement) == []


def test_a_chained_cte_denominator_still_resolves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A denominator column followed through one CTE into another keeps
    # its basis: the outer query reads only the last CTE, and the chain
    # still resolves.
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [_denominator_conflict()]
    statement = sqlglot.parse_one(
        "WITH u AS (SELECT COUNT(*) AS n FROM budget), "
        "t AS (SELECT n AS m FROM u) "
        "SELECT SUM(amount) / m AS share FROM t",
        read="sqlite",
    )

    assert evidence_conflict.applied_conflicts(ctx, statement) == [
        _denominator_conflict()
    ]


@pytest.mark.parametrize(
    ("aggregate", "expected_share", "warns"),
    [("COUNT(*)", 250.0, True), ("SUM(amount)", 100 * 5 / 130, False)],
)
def test_a_star_forwarded_denominator_keeps_its_basis_through_the_agent(
    monkeypatch: pytest.MonkeyPatch,
    extracted: list[list[EvidenceConflict]],
    aggregate: str,
    expected_share: float,
    warns: bool,
) -> None:
    extracted[0] = [_denominator_conflict()]
    sql = (
        "WITH totals AS (SELECT "
        "SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 END) AS parking, "
        f"{aggregate} AS denominator FROM budget WHERE event = 'gala'), "
        "forwarded AS (SELECT * FROM totals) "
        "SELECT 100.0 * parking / denominator AS share FROM forwarded"
    )
    replies = [
        _reply(call("retrieve", "0", query="budget")),
        _reply(call("submit", "1", sql=sql, response="Calculated the share.")),
    ]
    if warns:
        replies.append(
            _reply(call("submit", "2", sql=sql, response="Calculated the share."))
        )
    model = ScriptedModel(replies)

    result = agent_module.ReactSQLAgent().execute(_agent_state(monkeypatch, model))

    assert _agent_share(result) == pytest.approx(expected_share)
    assert (
        any(
            "Not accepted yet" in m.content
            for m in model.seen[-1]
            if isinstance(m, ToolMessage)
        )
        is warns
    )
    assert (
        "This answer follows the evidence"
        in result["path_state"]["sql_generation_result"].response
    ) is warns


@pytest.mark.parametrize(
    ("query", "basis"),
    [
        ("SELECT 5.0 / d.n FROM (SELECT * FROM totals) AS d", "count"),
        ("SELECT 5.0 / n FROM (SELECT * FROM (SELECT * FROM totals))", "count"),
        ("SELECT 5.0 / n FROM (SELECT t.* FROM totals t CROSS JOIN budget) d", "count"),
        ("SELECT 5.0 / n FROM (SELECT * FROM totals CROSS JOIN budget) d", None),
        ("SELECT 5.0 / n FROM (SELECT * FROM main.totals) d", None),
        (
            "SELECT 5.0 / n FROM (SELECT * FROM totals) d CROSS JOIN (SELECT 1 AS n) x",
            None,
        ),
    ],
)
def test_star_denominator_lineage_uses_only_unambiguous_sources(
    query: str, basis: str | None
) -> None:
    statement = sqlglot.parse_one(
        "WITH totals AS (SELECT COUNT(*) AS n FROM budget) " + query,
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == [basis]


def test_a_renamed_cte_alias_still_resolves_its_denominator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # FROM totals AS t reads the CTE under its new name: t.n is the
    # CTE's count, so the query applies the evidence's formula.
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [_denominator_conflict()]
    statement = sqlglot.parse_one(
        "WITH totals AS (SELECT SUM(amount) AS p, COUNT(*) AS n FROM budget) "
        "SELECT 100.0 * p / t.n AS share FROM totals AS t",
        read="sqlite",
    )
    assert evidence_conflict.applied_conflicts(ctx, statement) == [
        _denominator_conflict()
    ]


def test_a_cte_column_list_resolves_by_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # WITH totals(p, n) AS (SELECT SUM(amount), COUNT(*)) names its
    # outputs by position: n is the count, although no name inside the
    # body carries it. A derived table's column list reads the same way.
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [_denominator_conflict()]
    for sql in (
        "WITH totals(p, n) AS (SELECT SUM(amount), COUNT(*) FROM budget) "
        "SELECT p / n AS r FROM totals",
        "SELECT p / n AS r FROM (SELECT SUM(amount), COUNT(*) FROM budget) AS t(p, n)",
    ):
        statement = sqlglot.parse_one(sql, read="sqlite")
        assert evidence_conflict.applied_conflicts(ctx, statement) == [
            _denominator_conflict()
        ], sql


def test_a_derived_table_alias_is_not_a_cte_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Only a CTE's own name can name it in a FROM clause: a derived
    # table's alias reused as a table name reads a physical table, not
    # the derived table, and an alias copy made earlier in the same
    # FROM is not a table name either. Both stay unreadable instead of
    # resolving to the CTE's count.
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [_denominator_conflict()]
    for sql in (
        "SELECT SUM(amount) / t.n AS r FROM "
        "(SELECT COUNT(*) AS n FROM budget) AS totals "
        "JOIN totals AS t ON 1 = 1",
        "WITH totals AS (SELECT COUNT(*) AS n FROM budget) "
        "SELECT SUM(amount) / y.n AS r FROM totals AS x JOIN x AS y ON 1 = 1",
    ):
        statement = sqlglot.parse_one(sql, read="sqlite")
        assert evidence_conflict._ratio_bases(statement) == [None], sql


def test_an_alias_that_reuses_a_cte_name_reads_the_aliased_cte(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A table alias can shadow a CTE name: FROM a AS b reads CTE a
    # under the name b, so b.n is a's count, not the count-or-sum CTE b
    # projects under its own name.
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [_denominator_conflict()]
    statement = sqlglot.parse_one(
        "WITH a AS (SELECT COUNT(*) AS n FROM budget), "
        "b AS (SELECT SUM(amount) AS n FROM budget) "
        "SELECT SUM(amount) / b.n AS r FROM a AS b",
        read="sqlite",
    )
    assert evidence_conflict.applied_conflicts(ctx, statement) == [
        _denominator_conflict()
    ]


def test_a_derived_table_alias_does_not_hide_the_cte_as_a_table_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Table-name resolution never sees aliases: a derived table's
    # alias does not hide a same-named CTE from a later table
    # reference, so JOIN t AS u reads the CTE, even though the alias
    # shadows the name for column qualifiers.
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [_denominator_conflict()]
    statement = sqlglot.parse_one(
        "WITH t AS (SELECT COUNT(*) AS n FROM budget) "
        "SELECT SUM(amount) / u.n AS r FROM (SELECT 2 AS n) AS t "
        "JOIN t AS u ON 1 = 1",
        read="sqlite",
    )
    assert evidence_conflict.applied_conflicts(ctx, statement) == [
        _denominator_conflict()
    ]


def test_a_schema_qualified_table_is_not_the_cte(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A CTE cannot be schema-qualified: FROM other_schema.totals AS t
    # reads a physical table, not the CTE, so t.n states no basis the
    # check can follow.
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [_denominator_conflict()]
    statement = sqlglot.parse_one(
        "WITH totals AS (SELECT COUNT(*) AS n FROM budget) "
        "SELECT SUM(amount) / t.n AS r FROM other_schema.totals AS t",
        read="sqlite",
    )
    assert evidence_conflict.applied_conflicts(ctx, statement) == []


def test_a_star_voids_a_positional_column_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A star expands to columns the check cannot count: a name that
    # lands on it states no basis the check can name, so the ratio
    # stays unreadable instead of dropping out, and a star ahead of a
    # real projection does not shift the positions onto it.
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [_denominator_conflict()]
    for sql in (
        "WITH t(a) AS (SELECT * FROM budget) SELECT 100.0 * 5 / a AS r FROM t",
        "WITH t(a, b) AS (SELECT budget.*, COUNT(*) FROM budget) "
        "SELECT 100.0 * 5 / b AS r FROM t",
    ):
        statement = sqlglot.parse_one(sql, read="sqlite")
        assert evidence_conflict._ratio_bases(statement) == [None], sql


def test_a_follow_up_starts_with_no_conflict_memory(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # An episode that ended under a conflict leaves its fields set; the
    # follow-up is a new question, and none of that memory may reach its
    # answer — no stale refusal, no stale note.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    assert loop.submit(ctx, SQL_EVIDENCE_DEN)[1] is None
    assert loop.submit(ctx, SQL_EVIDENCE_DEN)[0] == "Accepted."
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]
    ctx.evidence_population_refused.add(0)
    ctx.evidence_denominator_refused.add(0)

    loop._start_follow_up(ctx, "What share of the fair budget went to Parking?")

    assert ctx.evidence_conflicts is None
    assert ctx.evidence_population_refused == set()
    assert ctx.evidence_denominator_refused == set()
    assert ctx.evidence_conflicts_applied == []

    extracted[0] = []
    observation, submission = loop.submit(ctx, SQL_EVIDENCE_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert ctx.evidence_conflicts_applied == []


def test_the_answer_notes_a_population_conflict_without_taking_a_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_response = QueryResponse(result=['[{"share": 3.846}]'], sliced=False)
    submission = Submission(
        SQL_QUESTION_POP, "Parking's share is 3.846%.", "", db_response
    )

    def episode(
        _llm: object, ctx: ToolContext, *a: object, **k: object
    ) -> EpisodeResult:
        ctx.evidence_conflicts = [_population_conflict()]
        return EpisodeResult(submission, "submitted", 1, [])

    monkeypatch.setattr(agent_module, "run_episode", episode)
    state = {
        "initial_question": QUESTION_POP,
        "evidence": EVIDENCE_POP,
        "llm": SimpleNamespace(),
        "connectors": [SimpleNamespace(database_name="shop", dialect="sqlite")],
        "semantic_retriever": object(),
        "path_state": {"target_db": "shop"},
    }

    result = agent_module.ReactSQLAgent().execute(state)

    generation = result["path_state"]["sql_generation_result"]
    assert "Note: the supplied evidence conflicts with the question" in (
        generation.response
    )
    assert "across all events" in generation.response
    assert "within the gala event only" in generation.response
    assert "check which population this answer uses" in generation.response
    # The note is neutral: no deterministic check can tell which
    # population the query used, so it never claims a side was followed.
    assert "follows the evidence" not in generation.response


def test_a_ratio_inside_a_cte_body_is_held_back_once(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The division sits in the CTE's body and the outer query only reads
    # the projected column: the ratio is the statement's all the same,
    # and it returns the issue's 250.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_CTE_BODY_DEN)

    assert submission is None
    assert "conflicts with the question" in observation
    assert ctx.connectors[0].executed == []

    observation, submission = loop.submit(ctx, SQL_CTE_BODY_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_an_unused_cte_projection_does_not_warn_on_a_faithful_answer(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_denominator_conflict()]
    sql = (
        "WITH totals AS (SELECT "
        "SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 END) AS parking, "
        "SUM(amount) AS total, AVG(amount) AS unused_average "
        "FROM budget WHERE event = 'gala') "
        "SELECT parking * 100.0 / total AS share FROM totals"
    )
    model = ScriptedModel(
        [
            _reply(call("retrieve", "0", query="budget")),
            _reply(call("submit", "1", sql=sql, response="3.846%.")),
        ]
    )

    result = agent_module.ReactSQLAgent().execute(_agent_state(monkeypatch, model))

    assert _agent_share(result) == pytest.approx(100 * 5 / 130)
    assert result["path_state"]["sql_generation_result"].response == "3.846%."


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT total FROM totals", []),
        ("SELECT total FROM (SELECT * FROM totals) d", []),
        ("SELECT total FROM (SELECT t.* FROM totals t) d", []),
        ("SELECT total FROM (SELECT total, average FROM totals) d", []),
        ("SELECT (SELECT * FROM (SELECT 1 AS one) t) FROM totals", []),
        ("SELECT total FROM totals WHERE average > 1", ["count"]),
        ("SELECT total FROM totals ORDER BY average", ["count"]),
        (
            "SELECT total FROM totals WHERE EXISTS (SELECT 1 WHERE totals.average > 1)",
            ["count"],
        ),
        (
            "SELECT t.total FROM totals AS t JOIN other AS o ON t.average = o.amount",
            ["count"],
        ),
        ("SELECT t.total FROM totals AS t JOIN other AS o USING (average)", ["count"]),
        ("SELECT t.* FROM totals AS t", ["count"]),
        ("SELECT total FROM (SELECT DISTINCT total, average FROM totals) d", ["count"]),
        (
            "SELECT total FROM (SELECT total, average FROM totals ORDER BY 2 LIMIT 1) d",
            ["count"],
        ),
        (
            "SELECT total FROM (SELECT total, average FROM totals GROUP BY 1, 2) d",
            ["count"],
        ),
    ],
)
def test_cte_projection_dependencies_include_row_shaping_clauses(
    query: str, expected: list[str]
) -> None:
    statement = sqlglot.parse_one(
        "WITH totals(total, average) AS "
        "(SELECT SUM(amount) AS s, AVG(amount) AS a FROM budget) " + query,
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == expected


@pytest.mark.parametrize(
    ("clause", "expected"),
    [
        ("ORDER BY share", ["sum"]),
        ("ORDER BY share DESC NULLS LAST", ["sum"]),
        ('ORDER BY ("SHARE") COLLATE NOCASE', ["sum"]),
        ("ORDER BY totals.share", ["count", "sum"]),
        ("ORDER BY share + 0", ["count", "sum"]),
        ("GROUP BY share", ["count", "sum"]),
    ],
)
def test_bare_order_by_alias_takes_precedence_over_an_input_name(
    clause: str, expected: list[str]
) -> None:
    statement = sqlglot.parse_one(
        "WITH totals AS (SELECT SUM(amount) AS total, AVG(amount) AS share FROM budget) "
        f"SELECT 5.0 / total AS share FROM totals {clause}",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement, dialect="sqlite") == expected


def test_order_by_output_alias_does_not_report_a_false_conflict(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    sql = (
        "WITH totals AS (SELECT SUM(amount) AS total, AVG(amount) AS share "
        "FROM budget WHERE event = 'gala') "
        "SELECT 5.0 / total AS share FROM totals ORDER BY share"
    )

    observation, submission = loop.submit(ctx, sql)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(5.0 / 130)
    assert ctx.evidence_conflicts_applied == []
    assert ctx.evidence_conflicts_mixed == []


def test_sqlite_order_by_retains_the_first_alias_even_if_not_read_by_the_caller() -> (
    None
):
    statement = sqlglot.parse_one(
        "SELECT d.share FROM ("
        "SELECT 0 AS share, 5.0 / COUNT(*) AS ordering, 5.0 / SUM(amount) AS ordering "
        "FROM budget ORDER BY ordering LIMIT 1) d",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement, dialect="sqlite") == ["count"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT s.total FROM s JOIN s AS t ON s.total = t.average", ["count"]),
        ("SELECT s.total FROM s JOIN s AS t ON s.total = t.total", []),
        (
            "SELECT total FROM (SELECT total, average FROM s UNION ALL SELECT 1 AS x, 2 AS y) d",
            [],
        ),
        (
            "SELECT x FROM (SELECT 1 AS x, 2 AS y UNION ALL SELECT total, average FROM s) d",
            [],
        ),
        (
            "SELECT y FROM (SELECT 1 AS x, 2 AS y UNION ALL SELECT total, average FROM s) d",
            ["count"],
        ),
        (
            "SELECT total FROM (SELECT total, average FROM s UNION SELECT 1, 2) d",
            ["count"],
        ),
    ],
)
def test_shared_cte_projects_columns_required_by_any_consumer(
    query: str, expected: list[str]
) -> None:
    statement = sqlglot.parse_one(
        "WITH s AS (SELECT SUM(amount) AS total, AVG(amount) AS average FROM budget) "
        + query,
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == expected


def _compound_query_with_duplicate_aliases(set_operator: str) -> str:
    return (
        "SELECT d.share FROM ("
        "SELECT 5.0 / SUM(amount) AS share, 0 AS extra FROM budget "
        f"{set_operator} "
        "SELECT 5.0 / SUM(amount) AS v, 5.0 / COUNT(*) AS v FROM budget"
        ") AS d"
    )


@pytest.mark.parametrize("set_operator", ["UNION ALL", "UNION"])
def test_compound_query_keeps_the_requested_positions(
    set_operator: str,
) -> None:
    statement = sqlglot.parse_one(
        _compound_query_with_duplicate_aliases(set_operator), read="sqlite"
    )
    expected = (
        ["sum", "sum"] if set_operator == "UNION ALL" else ["sum", "sum", "count"]
    )
    assert evidence_conflict._ratio_bases(statement) == expected


def test_union_all_ignores_an_unused_ratio_with_a_duplicate_alias(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    sql = _compound_query_with_duplicate_aliases("UNION ALL")

    observation, submission = loop.submit(ctx, sql)

    assert observation == "Accepted."
    assert submission is not None
    assert ctx.connectors[0].executed == [sql]
    assert ctx.evidence_conflicts_applied == []
    assert ctx.evidence_conflicts_mixed == []


def test_nested_union_all_preserves_positions_through_different_aliases() -> None:
    statement = sqlglot.parse_one(
        "WITH d(extra, share) AS ("
        "SELECT 0, 5.0 / SUM(amount) FROM budget "
        "UNION ALL SELECT 5.0 / COUNT(*) AS v, 5.0 / SUM(amount) AS v FROM budget "
        "UNION ALL SELECT 5.0 / COUNT(*) AS w, 5.0 / SUM(amount) AS w FROM budget"
        ") SELECT share FROM d",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["sum", "sum", "sum"]


def test_a_sqlite_generated_column_name_discloses_the_conflict(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    sql = (
        'SELECT d."share:1" AS share FROM ('
        "SELECT 0 AS share, 500.0 / COUNT(*) AS share "
        "FROM budget WHERE event = 'gala') AS d"
    )

    observation, submission = loop.submit(ctx, sql)
    assert submission is None
    assert "conflicts with the question" in observation

    observation, submission = loop.submit(ctx, sql)
    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


@pytest.mark.parametrize(
    ("dialect", "query", "expected"),
    [
        (
            "sqlite",
            "SELECT d.share FROM (SELECT 5.0 / SUM(amount) AS share, "
            "5.0 / COUNT(*) AS share FROM budget) d",
            ["sum"],
        ),
        (
            "sqlite",
            'SELECT d."share:2" FROM (SELECT 0 AS share, 5.0 / COUNT(*) AS SHARE, '
            '5.0 / SUM(amount) AS "share:1" FROM budget) d',
            ["sum"],
        ),
        (
            "sqlite",
            'SELECT d."share:1" FROM (SELECT 0 AS share, 5.0 / COUNT(*) AS SHARE, '
            '5.0 / SUM(amount) AS "share:1" FROM budget) d',
            ["count"],
        ),
        (
            "sqlite",
            'SELECT d."share:1" FROM (SELECT 0 AS "share:", '
            '5.0 / COUNT(*) AS "share:" FROM budget) d',
            ["count"],
        ),
        (
            "postgres",
            'SELECT d."share:1" FROM (SELECT 0 AS share, 5.0 / COUNT(*) AS share, '
            '5.0 / SUM(amount) AS "share:1" FROM budget) d',
            ["sum"],
        ),
        (
            "sqlite",
            "WITH d(n, n) AS (SELECT SUM(amount), COUNT(*) FROM budget) "
            'SELECT 5.0 / d."n:1" FROM d',
            ["count"],
        ),
        (
            "sqlite",
            "WITH d AS (SELECT 0 AS share, 5.0 / COUNT(*) AS share FROM budget "
            "UNION ALL SELECT 0 AS v, 5.0 / COUNT(*) AS v FROM budget) "
            'SELECT d."share:1" FROM d',
            ["count", "count"],
        ),
    ],
)
def test_sqlite_generated_names_resolve_to_their_own_projection(
    dialect: str, query: str, expected: list[str]
) -> None:
    statement = sqlglot.parse_one(query, read=dialect)
    assert evidence_conflict._ratio_bases(statement, dialect=dialect) == expected


def test_a_ratio_inside_a_derived_table_body_is_held_back_once(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_DERIVED_BODY_DEN)

    assert submission is None
    assert "conflicts with the question" in observation
    assert ctx.connectors[0].executed == []

    observation, submission = loop.submit(ctx, SQL_DERIVED_BODY_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_a_ratio_inside_a_scalar_subquery_cte_is_held_back_once(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The division sits in a CTE's body and the outer query only reads
    # it through a scalar subquery in the projection list: the subquery
    # computes (part of) the answer, so the CTE it reads is read by the
    # statement, and the ratio is held back once like a FROM read.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    sql = (
        "WITH c AS (SELECT 100.0 * SUM(CASE WHEN category = 'Parking' THEN "
        "amount ELSE 0 END) / COUNT(*) AS share FROM budget "
        "WHERE event = 'gala') SELECT (SELECT share FROM c) AS share"
    )

    observation, submission = loop.submit(ctx, sql)

    assert submission is None
    assert "conflicts with the question" in observation
    assert ctx.connectors[0].executed == []

    observation, submission = loop.submit(ctx, sql)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_a_cte_read_only_in_a_where_subquery_contributes_nothing() -> None:
    # A subquery in a WHERE only filters: the CTE it reads contributes
    # no ratio, so the statement's one ratio is the outer query's own.
    # (If the CTE were wrongly read, the ratios would be two counts.)
    statement = sqlglot.parse_one(
        "WITH c AS (SELECT 100.0 * SUM(CASE WHEN category = 'Parking' THEN "
        "amount ELSE 0 END) / COUNT(*) AS share FROM budget "
        "WHERE event = 'gala') "
        "SELECT 100.0 * SUM(CASE WHEN category = 'Parking' THEN "
        "amount ELSE 0 END) / COUNT(*) AS share FROM budget "
        "WHERE event = 'gala' AND EXISTS (SELECT share FROM c)",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]


def test_a_cte_read_only_as_a_projection_predicate_contributes_nothing() -> None:
    # A subquery used as a predicate in the projection list only
    # filters, as one in a WHERE does: an EXISTS, an IN, or a CASE
    # condition reading the CTE contributes no ratio, so the
    # statement's one ratio is the outer query's own. (If the CTE
    # were wrongly read, the ratios would be two counts.)
    share = (
        "100.0 * SUM(CASE WHEN category = 'Parking' THEN amount ELSE 0 END) / COUNT(*)"
    )
    cte = "WITH c AS (SELECT " + share + " AS share FROM budget WHERE event = 'gala') "
    outer = (
        "SELECT CASE WHEN {condition} THEN " + share + " ELSE 0 END AS share "
        "FROM budget WHERE event = 'gala'"
    )
    for condition in (
        "EXISTS (SELECT 1 FROM c)",
        "250 IN (SELECT share FROM c)",
        "(SELECT share FROM c) > 0",
    ):
        statement = sqlglot.parse_one(
            cte + outer.format(condition=condition), read="sqlite"
        )
        assert evidence_conflict._ratio_bases(statement) == ["count"], condition
    # And the same predicates standing alone in the projection list,
    # where no CASE condition skips them: each skip below is what
    # keeps the CTE out, so each shape pins its own skip.
    for projection in (
        "EXISTS (SELECT 1 FROM c) AS hit",
        "250 IN (SELECT share FROM c) AS hit",
        "250 = ANY (SELECT share FROM c) AS hit",
        "250 > ALL (SELECT share FROM c) AS hit",
        "(SELECT share FROM c) > 0 AS flag",
        "CASE (SELECT share FROM c) WHEN 250 THEN 1 ELSE 0 END AS hit",
        "SUM(amount) FILTER (WHERE amount > (SELECT share FROM c)) AS total",
    ):
        statement = sqlglot.parse_one(
            cte + "SELECT " + projection + ", " + share + " AS share "
            "FROM budget WHERE event = 'gala'",
            read="sqlite",
        )
        assert evidence_conflict._ratio_bases(statement) == ["count"], projection


def test_a_shadowed_cte_name_does_not_hide_the_outer_cte() -> None:
    # Two projection subqueries read two different CTEs both named c:
    # the second defines an inner WITH c that shadows the outer one.
    # Reachability is tracked per CTE body, not per name, so the
    # outer c's ratio is still collected. (Keyed by name, whichever
    # subquery the walk popped first would take "c" and the other's
    # ratio would be lost.)
    statement = sqlglot.parse_one(
        "WITH c AS (SELECT 100.0 * SUM(CASE WHEN category = 'Parking' THEN "
        "amount ELSE 0 END) / COUNT(*) AS share FROM budget "
        "WHERE event = 'gala') "
        "SELECT (SELECT share FROM c) AS s2, "
        "(SELECT share FROM (WITH c AS (SELECT 1 AS share) "
        "SELECT share FROM c) d) AS s1",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]


def test_a_ratio_inside_a_cte_read_through_a_derived_table_is_held_back_once(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The division sits in a CTE's body and the outer query reads it
    # through a derived table's body: the CTE is read all the same, so
    # the ratio is held back once and recorded as following the
    # evidence.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    sql = (
        "WITH c AS (SELECT 100.0 * SUM(CASE WHEN category = 'Parking' THEN "
        "amount ELSE 0 END) / COUNT(*) AS share FROM budget "
        "WHERE event = 'gala') SELECT share FROM (SELECT share FROM c) AS d"
    )

    observation, submission = loop.submit(ctx, sql)

    assert submission is None
    assert "conflicts with the question" in observation
    assert ctx.connectors[0].executed == []

    observation, submission = loop.submit(ctx, sql)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_set_operation_branches_contribute_their_ratios() -> None:
    # EXCEPT and INTERSECT are set operations alongside UNION: both
    # branches are this submission's ratios.
    for operator in ("EXCEPT", "INTERSECT"):
        statement = sqlglot.parse_one(
            "SELECT SUM(amount) / COUNT(*) AS share FROM budget "
            f"{operator} "
            "SELECT SUM(amount) / SUM(amount) FROM budget",
            read="sqlite",
        )
        assert evidence_conflict._ratio_bases(statement) == ["count", "sum"], operator


def test_a_set_operation_branch_reading_a_cte_contributes_its_ratio() -> None:
    # sqlglot puts the WITH on the set-operation node: a branch that
    # selects a sum-based share from the CTE contributes it, so the two
    # branches are read as mixed, not as a unanimous count. A ratio
    # inside the CTE's own body counts the same way.
    statement = sqlglot.parse_one(
        "WITH t AS (SELECT SUM(amount) AS s FROM budget) "
        "SELECT SUM(amount) / COUNT(*) AS share FROM budget "
        "UNION ALL SELECT 100.0 * 5 / t.s AS share FROM t",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count", "sum"]
    statement = sqlglot.parse_one(
        "WITH t AS (SELECT SUM(amount) / COUNT(*) AS share FROM budget) "
        "SELECT share FROM t "
        "UNION ALL SELECT SUM(amount) / SUM(amount) FROM budget",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count", "sum"]


def test_an_unused_cte_does_not_contribute_its_ratio(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # A UNION ALL of two count-based shares stays unanimous when its
    # WITH declares a sum-based share no branch reads: the unused CTE
    # contributes nothing, so the query is held back once and then
    # recorded as following the evidence. The same holds for a plain
    # select with an unused CTE.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    sql = (
        "WITH extra AS (SELECT SUM(amount) / SUM(amount) AS s FROM budget) "
        "SELECT 100.0 * 5 / COUNT(*) AS share FROM budget WHERE event = 'gala' "
        "UNION ALL SELECT 100.0 * 3 / COUNT(*) AS share FROM budget "
        "WHERE event = 'gala'"
    )
    assert evidence_conflict._ratio_bases(sqlglot.parse_one(sql, read="sqlite")) == [
        "count",
        "count",
    ]

    observation, submission = loop.submit(ctx, sql)

    assert submission is None
    assert "conflicts with the question" in observation

    observation, submission = loop.submit(ctx, sql)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]

    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    sql = (
        "WITH extra AS (SELECT SUM(amount) / SUM(amount) AS s FROM budget) "
        "SELECT 100.0 * 5 / COUNT(*) AS share FROM budget WHERE event = 'gala'"
    )
    assert evidence_conflict._ratio_bases(sqlglot.parse_one(sql, read="sqlite")) == [
        "count"
    ]

    observation, submission = loop.submit(ctx, sql)

    assert submission is None
    assert "conflicts with the question" in observation

    observation, submission = loop.submit(ctx, sql)

    assert observation == "Accepted."
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_a_cte_read_through_another_cte_contributes_its_ratio(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # A branch that reads a CTE whose body reads another reads both:
    # the sum inside the second CTE makes the query mixed, so the
    # resubmission is recorded for the neutral note, not as following
    # the evidence.
    sql = (
        "WITH c2 AS (SELECT SUM(amount) / SUM(amount) AS s FROM budget), "
        "c1 AS (SELECT s FROM c2) "
        "SELECT 100.0 * 5 / COUNT(*) AS share FROM budget WHERE event = 'gala' "
        "UNION ALL SELECT s FROM c1"
    )
    assert evidence_conflict._ratio_bases(sqlglot.parse_one(sql, read="sqlite")) == [
        "sum",
        "count",
    ]
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, sql)

    assert submission is None
    assert "conflicts with the question" in observation

    observation, submission = loop.submit(ctx, sql)

    assert observation == "Accepted."
    assert submission is not None
    assert ctx.evidence_conflicts_applied == []
    assert ctx.evidence_conflicts_mixed == [_denominator_conflict()]


def test_a_qualified_table_does_not_read_the_cte() -> None:
    # "FROM main.totals" is the physical table, never the CTE: the
    # qualifier reads no basis the check can name, whether the table
    # is written bare, "AS totals", or "AS t". An unqualified
    # "FROM totals" still reads the CTE.
    cases = (
        (
            "WITH totals AS (SELECT COUNT(*) AS n FROM budget) "
            "SELECT 5.0 / totals.n FROM main.totals",
            [None],
        ),
        (
            "WITH totals AS (SELECT COUNT(*) AS n FROM budget) "
            "SELECT 5.0 / totals.n FROM main.totals AS totals",
            [None],
        ),
        (
            "WITH totals AS (SELECT COUNT(*) AS n FROM budget) "
            "SELECT 5.0 / t.n FROM main.totals AS t",
            [None],
        ),
        (
            "WITH totals AS (SELECT COUNT(*) AS n FROM budget) "
            "SELECT 5.0 / totals.n FROM totals",
            ["count"],
        ),
    )
    for sql, expected in cases:
        statement = sqlglot.parse_one(sql, read="sqlite")
        assert evidence_conflict._ratio_bases(statement) == expected, sql


def test_a_derived_tables_definition_scope_is_used_in_cte_discovery() -> None:
    # The scalar subquery reads sums AS t and a derived table d whose
    # WITH defines c over t.n. SQLite resolves t.n in c to the outer
    # count — renaming sums AS t leaves the result unchanged — so the
    # query divides by the count: the discovery walk must use d's
    # definition scope, not the scalar query's full alias map, or c
    # captures the sibling sum alias and the conflict is suppressed.
    statement = sqlglot.parse_one(
        "WITH sums AS (SELECT SUM(amount) AS n FROM budget) "
        "SELECT (SELECT share FROM sums AS t, "
        "(WITH c AS (SELECT 5.0 / t.n AS share) SELECT share FROM c) AS d) "
        "FROM (SELECT COUNT(*) AS n FROM budget) AS t",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]
    # The same leak without the derived table's alias: SQLite accepts
    # the unaliased derived table and still reads the outer count, so
    # the discovery walk must rebuild the definition scope from the
    # enclosing scope plus the select's CTEs, not fall back to the
    # reading scope.
    statement = sqlglot.parse_one(
        "WITH sums AS (SELECT SUM(amount) AS n FROM budget) "
        "SELECT (SELECT share FROM sums AS t, "
        "(WITH c AS (SELECT 5.0 / t.n AS share) SELECT share FROM c)) "
        "FROM (SELECT COUNT(*) AS n FROM budget) AS t",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]


def test_a_bare_derived_table_ratio_uses_its_definition_scope() -> None:
    # The ratio is written in the bare derived table itself, not inside
    # a CTE it reads: SQLite still binds t.n to the outer count, so the
    # collector must use the same definition scope as CTE discovery —
    # the enclosing scope plus the select's CTEs — not the reading
    # scope, where the sibling sums AS t rebinds t to the sum.
    statement = sqlglot.parse_one(
        "WITH sums AS (SELECT SUM(amount) AS n FROM budget) "
        "SELECT (SELECT share FROM sums AS t, (SELECT 5.0 / t.n AS share)) "
        "FROM (SELECT COUNT(*) AS n FROM budget) AS t",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]


def test_an_unaliased_derived_table_is_a_row_source() -> None:
    # SQLite accepts an unaliased derived table in FROM and its columns
    # are readable unqualified, so the check reads them: the share here
    # is a sum, not unknown. The same table aliased reads the same.
    statement = sqlglot.parse_one(
        "SELECT 5.0 / n FROM (SELECT SUM(amount) AS n FROM budget)",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["sum"]
    statement = sqlglot.parse_one(
        "SELECT 5.0 / n FROM (SELECT SUM(amount) AS n FROM budget) AS d",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["sum"]


def test_an_unaliased_local_column_is_not_read_from_the_enclosing_scope() -> None:
    # SQLite binds the scalar subquery's unqualified n to its own
    # unaliased source, the sum (5/60), not to the outer count. The
    # check now reads that source too, so with both naming n the
    # column is unreadable rather than wrongly read as the count:
    # resolving the local source first needs scope-depth tracking,
    # the same work R6/R7 need.
    statement = sqlglot.parse_one(
        "SELECT (SELECT 5.0 / n FROM (SELECT SUM(amount) AS n FROM budget)) "
        "FROM (SELECT COUNT(*) AS n FROM budget) AS t",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == [None]


def test_a_scalar_projection_ratio_is_the_statements() -> None:
    # The share is computed by a scalar subquery in the projection
    # list and the whole by the outer projection: both ratios are the
    # statement's, so a count-based share is not hidden behind the
    # sum the outer projection states. A scalar subquery in a WHERE
    # still only filters, so it contributes nothing.
    statement = sqlglot.parse_one(
        "SELECT (SELECT 500.0 / COUNT(*) FROM budget WHERE event = 'gala') AS share, "
        "500.0 / SUM(amount) AS whole FROM budget WHERE event = 'gala'",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count", "sum"]
    statement = sqlglot.parse_one(
        "SELECT 100.0 * SUM(amount) / SUM(amount) AS share FROM budget "
        "WHERE event = 'gala' "
        "AND amount > (SELECT 500.0 / COUNT(*) FROM budget)",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["sum"]
    # A correlated scalar subquery reads the outer select's own FROM
    # items: its ratios are classified in that scope, qualified or
    # unqualified, not in an enclosing one.
    statement = sqlglot.parse_one(
        "SELECT (SELECT 500.0 / d.n) AS share "
        "FROM (SELECT COUNT(*) AS n FROM budget) d",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]
    statement = sqlglot.parse_one(
        "SELECT (SELECT 500.0 / n) AS share FROM (SELECT COUNT(*) AS n FROM budget) d",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]


def test_a_cte_may_read_a_later_declaration() -> None:
    # SQLite resolves a CTE reference to a later declaration in the
    # same WITH, in either order: d reads later's count, so the query
    # divides by the count. A CTE still never sees itself — a
    # self-reference stays unreadable rather than looping.
    statement = sqlglot.parse_one(
        "WITH d AS (SELECT 5.0 / n AS share FROM later), "
        "later AS (SELECT COUNT(*) AS n FROM budget) SELECT share FROM d",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]
    statement = sqlglot.parse_one(
        "WITH r AS (SELECT 5.0 / n AS share FROM r) SELECT share FROM r",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == [None]
    # A chain of forward references: a reads b, b reads c, and c is
    # the count — every body sees the complete set of siblings, not
    # just the ones declared before it. Mutual references still
    # terminate: the walk's `seen` set and the depth cap, not a stale
    # snapshot, are what stop them, and the ratio stays unreadable.
    statement = sqlglot.parse_one(
        "WITH a AS (SELECT 5.0 / n AS share FROM b), "
        "b AS (SELECT n FROM c), "
        "c AS (SELECT COUNT(*) AS n FROM budget) SELECT share FROM a",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]
    statement = sqlglot.parse_one(
        "WITH a AS (SELECT 5.0 / n AS share FROM b), "
        "b AS (SELECT n FROM a) SELECT share FROM a",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == [None]


def test_an_unread_cte_is_no_candidate_for_an_unqualified_column() -> None:
    # The query reads n only from the derived table d, a count: the
    # CTE u declares the same column over a sum but no branch reads
    # it, so it must not make the denominator unknown. A CTE the
    # query does read — bare, or under an alias — still counts, and
    # two genuine row sources naming the column stay ambiguous.
    statement = sqlglot.parse_one(
        "WITH u AS (SELECT SUM(amount) AS n FROM budget) "
        "SELECT 5.0 / n AS share FROM (SELECT COUNT(*) AS n FROM budget) d",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]
    statement = sqlglot.parse_one(
        "WITH u AS (SELECT SUM(amount) AS n FROM budget) "
        "SELECT 5.0 / n AS share FROM u AS d",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["sum"]
    statement = sqlglot.parse_one(
        "WITH u AS (SELECT SUM(amount) AS n FROM budget) "
        "SELECT 5.0 / n AS share FROM u",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["sum"]
    statement = sqlglot.parse_one(
        "WITH u AS (SELECT SUM(amount) AS n FROM budget) "
        "SELECT 5.0 / n AS share FROM u, (SELECT COUNT(*) AS n FROM budget) d",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == [None]
    # A CTE read only through a JOIN is a row source all the same.
    statement = sqlglot.parse_one(
        "WITH u AS (SELECT SUM(amount) AS n FROM budget) "
        "SELECT 5.0 / n AS share FROM (SELECT COUNT(*) AS m FROM budget) d "
        "JOIN u ON 1 = 1",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["sum"]


def test_a_consumer_alias_does_not_overwrite_a_cte_binding(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # CTE a projects a count and CTE b selects a.n; an outer derived
    # table also named a projects a sum. The consumer's alias must not
    # overwrite the binding b's definition used: the query divides by
    # the count, so it is held back once and recorded as following
    # the evidence. Renaming the derived table changes nothing.
    sql = (
        "WITH a AS (SELECT COUNT(*) AS n FROM budget), "
        "b AS (SELECT a.n AS n FROM a) "
        "SELECT 5.0 / x.n FROM b AS x, "
        "(SELECT SUM(amount) AS n FROM budget) AS a"
    )
    assert evidence_conflict._ratio_bases(sqlglot.parse_one(sql, read="sqlite")) == [
        "count"
    ]
    renamed = sql.replace(") AS a", ") AS z")
    assert evidence_conflict._ratio_bases(
        sqlglot.parse_one(renamed, read="sqlite")
    ) == ["count"]
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, sql)

    assert submission is None
    assert "conflicts with the question" in observation

    observation, submission = loop.submit(ctx, sql)

    assert observation == "Accepted."
    assert submission is not None
    assert ctx.evidence_conflicts_applied == [_denominator_conflict()]


def test_a_derived_table_does_not_see_a_sibling_derived_alias() -> None:
    # A non-LATERAL derived table cannot see the other FROM items: the
    # second derived table reads the CTE a, not a sibling derived
    # table, so the query divides by the count whichever order the
    # FROM lists them in. The sibling is named z, not a, on purpose:
    # with a sibling also named a, the unqualified FROM a inside the
    # second table's body would re-bind a to the CTE, and the test
    # would pass even with the leak it is meant to pin.
    first = (
        "WITH a AS (SELECT COUNT(*) AS n FROM budget) "
        "SELECT 5.0 / x.n FROM (SELECT SUM(amount) AS n FROM budget) AS z, "
        "(SELECT n FROM a) AS x"
    )
    second = (
        "WITH a AS (SELECT COUNT(*) AS n FROM budget) "
        "SELECT 5.0 / x.n FROM (SELECT n FROM a) AS x, "
        "(SELECT SUM(amount) AS n FROM budget) AS z"
    )
    for sql in (first, second):
        statement = sqlglot.parse_one(sql, read="sqlite")
        assert evidence_conflict._ratio_bases(statement) == ["count"], sql


def test_an_unaliased_derived_table_does_not_see_a_sibling() -> None:
    # A derived table without an alias still cannot see its siblings:
    # the unqualified n reads no source the body can name, so the
    # ratio is unreadable rather than the sibling's sum. A body that
    # reads an outer CTE instead still divides by the count.
    statement = sqlglot.parse_one(
        "SELECT share FROM (SELECT SUM(amount) AS n FROM budget) AS z, "
        "(SELECT 100.0 * 5 / n AS share FROM budget)",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == [None]
    statement = sqlglot.parse_one(
        "WITH a AS (SELECT COUNT(*) AS n FROM budget) "
        "SELECT share FROM (SELECT 100.0 * 5 / n AS share FROM a)",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]


def test_a_derived_tables_body_is_read_in_its_own_scope() -> None:
    # The same rule for ratios written inside a derived table's body:
    # the body cannot see its sibling's alias, so the unqualified n
    # reads the CTE a and the query divides by the count. (Without
    # the definition scope, n matches both the sibling and the CTE
    # and the ratio is unreadable.)
    statement = sqlglot.parse_one(
        "WITH a AS (SELECT COUNT(*) AS n FROM budget) "
        "SELECT x.share FROM (SELECT SUM(amount) AS n FROM budget) AS z, "
        "(SELECT 100.0 * 5 / n AS share FROM a) AS x",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]


def test_a_nested_scope_still_reads_a_cte_a_qualified_table_shadows() -> None:
    # The outer query reads the physical table main.totals, so its
    # qualifier states no basis — but the scalar subquery reads the
    # CTE totals by its unqualified name, and that scope binds the CTE
    # again: the query divides by the count.
    statement = sqlglot.parse_one(
        "WITH totals AS (SELECT COUNT(*) AS n FROM budget) "
        "SELECT 5.0 / (SELECT n FROM totals) FROM main.totals",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]


def test_an_unqualified_physical_table_shadows_an_inherited_alias() -> None:
    # A scalar subquery in the denominator reads t.n with its own
    # FROM t: that FROM names a physical table, not the outer derived
    # alias t, so the qualifier states no basis the check can name.
    # Without its own FROM the correlated read is legal and divides
    # by the count, as is a FROM that names the CTE.
    cases = (
        (
            "SELECT 100.0 * 5 / (SELECT t.n FROM t) "
            "FROM (SELECT COUNT(*) AS n FROM budget) AS t",
            [None],
        ),
        (
            "SELECT 100.0 * 5 / (SELECT t.n) "
            "FROM (SELECT COUNT(*) AS n FROM budget) AS t",
            ["count"],
        ),
        (
            "WITH t AS (SELECT COUNT(*) AS n FROM budget) "
            "SELECT 100.0 * 5 / (SELECT t.n FROM t) FROM budget",
            ["count"],
        ),
    )
    for sql, expected in cases:
        statement = sqlglot.parse_one(sql, read="sqlite")
        assert evidence_conflict._ratio_bases(statement) == expected, sql


def test_a_formula_phrase_is_checked_against_its_denominator(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # A formula states both bases somewhere in its text — a SUM over a
    # COUNT names a sum and a count — so the wording check reads the
    # denominator alone: the phrase grounds only under the basis its
    # denominator states, whichever the extraction labels it with.
    evidence = "Compute the share as DIVIDE(SUM(amount), COUNT(event))."
    phrases = {
        "kind": "denominator",
        "question_phrase": "share of the gala event's total budget",
        "evidence_phrase": "DIVIDE(SUM(amount), COUNT(event))",
    }
    mislabelled = EvidenceConflict(
        question_basis="count", evidence_basis="sum", **phrases
    )
    labelled = EvidenceConflict(question_basis="sum", evidence_basis="count", **phrases)

    assert not evidence_conflict._grounded(mislabelled, QUESTION_DEN, evidence)
    assert evidence_conflict._grounded(labelled, QUESTION_DEN, evidence)
    extracted[0] = [mislabelled, labelled]
    assert extract_conflicts(_Model(), QUESTION_DEN, evidence) == [labelled]

    slash = "Compute the share as SUM(amount) / COUNT(event)."
    phrases["evidence_phrase"] = "SUM(amount) / COUNT(event)"
    mislabelled = EvidenceConflict(
        question_basis="count", evidence_basis="sum", **phrases
    )
    labelled = EvidenceConflict(question_basis="sum", evidence_basis="count", **phrases)
    assert not evidence_conflict._grounded(mislabelled, QUESTION_DEN, slash)
    assert evidence_conflict._grounded(labelled, QUESTION_DEN, slash)


def test_a_discount_denominator_is_not_the_count_basis() -> None:
    # A marker inside a longer word states no basis: SUM(discount)
    # ends in "count" but divides by a total, and "discount rate" in
    # prose is not a count either. A formula denominator states its
    # basis through the aggregate it divides by, not a column's name.
    assert not evidence_conflict._phrase_states_basis(
        "sum(amount) / sum(discount)", "count"
    )
    assert evidence_conflict._phrase_states_basis("sum(amount) / sum(discount)", "sum")
    assert not evidence_conflict._phrase_states_basis(
        "the discount rate for the event", "count"
    )
    assert evidence_conflict._phrase_states_basis("sum(amount) / count(event)", "count")
    assert not evidence_conflict._phrase_states_basis(
        "sum(amount) / count(event)", "sum"
    )


def test_a_mixed_formula_denominator_states_neither_basis() -> None:
    # A denominator that mixes both aggregates — SUM(amount) + COUNT(*)
    # — classifies as neither basis, so opposite model labels cannot
    # both pass grounding on it and produce a false conflict. The plain
    # cases still classify.
    phrase = "divide(sum(amount), sum(amount) + count(*))"
    assert not evidence_conflict._phrase_states_basis(phrase, "count")
    assert not evidence_conflict._phrase_states_basis(phrase, "sum")
    # The same denominator with a trailing factor: the root is a
    # multiplication, so the phrase does not parse to a denominator
    # and falls back to text — but the fallback still names both
    # aggregates, so it states neither basis either. The plain cases
    # still classify through the fallback.
    phrase = "divide(sum(amount), sum(amount) + count(*)) * 100"
    assert evidence_conflict._text_denominator_fallback(phrase) == (
        " sum(amount) + count(*)"
    )
    assert not evidence_conflict._phrase_states_basis(phrase, "count")
    assert not evidence_conflict._phrase_states_basis(phrase, "sum")
    assert evidence_conflict._phrase_states_basis(
        "divide(sum(amount), count(*)) * 100", "count"
    )
    assert evidence_conflict._phrase_states_basis(
        "divide(sum(amount), sum(amount)) * 100", "sum"
    )
    # A column called "total" inside a COUNT states no sum: the
    # fallback is read at its aggregate calls, as the parsed one is.
    assert evidence_conflict._phrase_states_basis(
        "divide(x, count(total)) * 100", "count"
    )
    assert not evidence_conflict._phrase_states_basis(
        "divide(x, count(total)) * 100", "sum"
    )
    # A prose denominator the fallback cannot isolate: the whole phrase
    # comes back, numerator included, so a SUM in the numerator must
    # not speak for a denominator written in words — the whole phrase
    # is read as prose, and its words name both bases, so it states
    # neither.
    assert not evidence_conflict._phrase_states_basis(
        "sum(cost) divided by the number of events", "count"
    )
    assert not evidence_conflict._phrase_states_basis(
        "sum(cost) divided by the number of events", "sum"
    )
    # A single-basis whole phrase still grounds: the calls are not
    # read, but the words alone state count.
    assert evidence_conflict._phrase_states_basis("count(event) per user", "count")
    assert not evidence_conflict._phrase_states_basis("count(event) per user", "sum")
    # A column called "total" inside a COUNT reads as a sum word in
    # the whole-phrase prose reading, so the phrase states neither.
    # Conservative: it drops a grounding, never invents one.
    assert not evidence_conflict._phrase_states_basis(
        "count(t.total) per user", "count"
    )
    assert not evidence_conflict._phrase_states_basis("count(t.total) per user", "sum")
    assert evidence_conflict._phrase_states_basis(
        "divide(sum(amount), count(*))", "count"
    )
    assert evidence_conflict._phrase_states_basis(
        "divide(sum(amount), sum(amount))", "sum"
    )


def test_a_quoted_slash_does_not_override_a_divide_call() -> None:
    # A slash inside quotes is data, not a division: the fallback
    # reaches the DIVIDE call's last argument, the count, instead of
    # the text after the quoted slash. A real infix division still
    # reads its denominator, quoted slash in the numerator included.
    phrase = "divide(sum(amount), count(case when name = 'a/b' then 1 end)) * 100"
    assert evidence_conflict._text_denominator_fallback(phrase) == (
        " count(case when name = 'a/b' then 1 end)"
    )
    assert evidence_conflict._phrase_states_basis(phrase, "count")
    assert not evidence_conflict._phrase_states_basis(phrase, "sum")
    assert evidence_conflict._phrase_states_basis(
        "sum(amount) / count(case when name = 'a/b' then 1 end)", "count"
    )


def test_a_divide_call_inside_quotes_is_not_the_formula() -> None:
    # A DIVIDE call named inside a quoted value is data, not the
    # formula's call: the fallback finds the real call after the
    # string, so the denominator is the count. With only a plain
    # string value the same call is found, as before.
    phrase = "case when name = 'divide(x, sum(amount))' then divide(x, count(*)) end"
    assert evidence_conflict._text_denominator_fallback(phrase) == " count(*)"
    assert evidence_conflict._phrase_states_basis(phrase, "count")
    assert not evidence_conflict._phrase_states_basis(phrase, "sum")
    assert (
        evidence_conflict._text_denominator_fallback(
            "case when name = 'plain' then divide(x, count(*)) end"
        )
        == " count(*)"
    )
    # A quoted word between DIVIDE and its parenthesis is prose, not a
    # call: the fallback does not take the false call's last argument,
    # and reads the real division's denominator instead.
    assert (
        evidence_conflict._text_denominator_fallback(
            "divide 'share' (x / count(*), total)"
        )
        == " count(*), total)"
    )


def test_an_aggregate_name_inside_quotes_states_nothing() -> None:
    # A 'sum(' inside a quoted value is data, not a call: the fallback
    # isolates the COUNT argument and reads it alone, so the denominator
    # states the count and a count conflict grounds on it.
    phrase = "divide(x, count(case when name = 'sum(' then 1 end)) * 100"
    assert evidence_conflict._text_denominator_fallback(phrase) == (
        " count(case when name = 'sum(' then 1 end)"
    )
    assert evidence_conflict._phrase_states_basis(phrase, "count")
    assert not evidence_conflict._phrase_states_basis(phrase, "sum")


def test_a_quoted_token_does_not_join_a_call_across_quotes() -> None:
    # Blanking a quoted value must not join a keyword to a parenthesis
    # that was never its own: in ``sum 'subtotal' (amount)`` the sum is
    # a comment's word, not a call, so the denominator states the count
    # alone and a count conflict grounds on it.
    phrase = "divide(x, count(*) /* sum 'subtotal' (amount) */) * 100"
    assert evidence_conflict._text_denominator_fallback(phrase) == (
        " count(*) /* sum 'subtotal' (amount) */"
    )
    assert evidence_conflict._phrase_states_basis(phrase, "count")
    assert not evidence_conflict._phrase_states_basis(phrase, "sum")


def test_a_sum_of_one_states_a_count_in_the_fallback() -> None:
    # SUM(1) counts rows, it does not total a quantity: the fallback
    # reads each SUM call by the parsed count-idiom rules on its
    # argument, so the denominator states a count and a sum label does
    # not ground on it. A plain SUM(amount) still states a sum, and a
    # CASE over 0s and 1s still states a count.
    phrase = "divide(sum(amount), sum(1)) * 100"
    assert evidence_conflict._phrase_states_basis(phrase, "count")
    assert not evidence_conflict._phrase_states_basis(phrase, "sum")
    assert evidence_conflict._phrase_states_basis(
        "divide(sum(amount), sum(amount)) * 100", "sum"
    )
    assert not evidence_conflict._phrase_states_basis(
        "divide(sum(amount), sum(amount)) * 100", "count"
    )
    assert evidence_conflict._phrase_states_basis(
        "divide(sum(amount), sum(case when category = 'Parking' then 1 else 0 end)) * 100",
        "count",
    )


def test_a_slash_inside_a_divide_call_does_not_name_the_denominator() -> None:
    # A slash inside a DIVIDE call's own arguments divides an
    # argument, not the formula: the fallback returns the call's last
    # argument, the sum, instead of the text after that slash. A real
    # infix division outside any call still reads its denominator.
    phrase = "divide(sum(x) / count(y), sum(z)) * 100"
    assert evidence_conflict._text_denominator_fallback(phrase) == " sum(z)"
    assert evidence_conflict._phrase_states_basis(phrase, "sum")
    assert not evidence_conflict._phrase_states_basis(phrase, "count")
    assert evidence_conflict._phrase_states_basis("sum(x) / count(y)", "count")


def test_a_closed_prefixed_literal_is_not_a_possessive() -> None:
    # "n's)'" is the prefixed literal 's)', not the possessive of n:
    # the arguments still split, so the denominator is the count, not
    # the numerator's sum. An ordinary possessive stays prose.
    phrase = "divide(sum(case when name = n's)' then amount end), count(*)) * 100"
    assert evidence_conflict._text_denominator_fallback(phrase) == " count(*)"
    assert evidence_conflict._phrase_states_basis(phrase, "count")
    assert not evidence_conflict._phrase_states_basis(phrase, "sum")
    assert evidence_conflict._split_arguments(
        "sum(the date's cost), count(the members' events))"
    ) == ["sum(the date's cost)", " count(the members' events)"]


def test_a_quoted_delimiter_does_not_end_a_formula_argument() -> None:
    # A ")" inside quotes is data, not structure: the denominator of
    # DIVIDE(SUM("amount)"), COUNT(event)) is the count, so a conflict
    # labelled sum does not ground on the numerator's sum. A doubled
    # quote inside quotes is an escaped quote, not the end of them.
    phrase = 'use this formula: divide(sum("amount)"), count(event))'
    assert evidence_conflict._text_denominator_fallback(phrase) == " count(event)"
    assert evidence_conflict._phrase_states_basis(phrase, "count")
    assert not evidence_conflict._phrase_states_basis(phrase, "sum")
    assert evidence_conflict._split_arguments('sum("a""b"), count(event))') == [
        'sum("a""b")',
        " count(event)",
    ]
    # An apostrophe inside a word is prose, not a quote: the arguments
    # still split, so the denominator is the count, and a doubled quote
    # inside a string is still an escaped quote.
    assert evidence_conflict._split_arguments(
        "sum(the event's cost), count(events))"
    ) == ["sum(the event's cost)", " count(events)"]
    assert not evidence_conflict._phrase_states_basis(
        "divide(sum(the event's cost), count(events))", "sum"
    )
    assert evidence_conflict._split_arguments(
        "sum('Women''s cost'), count(events))"
    ) == ["sum('Women''s cost')", " count(events)"]
    # A plural possessive is not an opening quote: the arguments still
    # split. A prefixed string literal opens a quoted section even
    # after its prefix letter, and a JSON literal keeps its commas.
    assert evidence_conflict._split_arguments(
        "sum(the members' cost), count(events))"
    ) == ["sum(the members' cost)", " count(events)"]
    assert not evidence_conflict._phrase_states_basis(
        "divide(sum(the members' cost), count(events))", "sum"
    )
    assert evidence_conflict._split_arguments("N'a,b', count(events))") == [
        "N'a,b'",
        " count(events)",
    ]
    assert evidence_conflict._split_arguments(
        'sum(x), count(JSON\'{"a":1,"b":2}\'))'
    ) == ["sum(x)", ' count(JSON\'{"a":1,"b":2}\')']
    # A prefix word in prose is a possessive, not a literal: "the
    # date's cost" opens no string, even though "date" is a prefix.
    # A word ending in a prefix letter opens nothing either: "isn"
    # ends in "n" but is not the prefix, so the apostrophe in
    # "isn't" is prose. (The "fox's" case below is a possessive too;
    # it does not test the whole-word rule, since the possessive
    # check fires before the word is read.) The "members'" is what
    # lets a wrongly opened quote close, so it is what makes this
    # case catch a suffix match.
    assert evidence_conflict._split_arguments(
        "sum(the date's cost), count(the members' events))"
    ) == ["sum(the date's cost)", " count(the members' events)"]
    assert not evidence_conflict._phrase_states_basis(
        "divide(sum(the date's cost), count(the members' events))", "sum"
    )
    assert evidence_conflict._split_arguments(
        "sum(the fox's cost), count(the members' events))"
    ) == ["sum(the fox's cost)", " count(the members' events)"]
    assert evidence_conflict._split_arguments(
        "sum(what isn't paid), count(the members' events))"
    ) == ["sum(what isn't paid)", " count(the members' events)"]
    # A one-character payload still opens: the "s" here is the string,
    # not a possessive.
    assert evidence_conflict._split_arguments("DATE's', count(events))") == [
        "DATE's'",
        " count(events)",
    ]
    # A second plural possessive cannot close the section the first
    # one opened: both are apostrophes, so the arguments still split.
    assert evidence_conflict._split_arguments(
        "sum(the members' cost), count(the members' events))"
    ) == ["sum(the members' cost)", " count(the members' events)"]
    assert not evidence_conflict._phrase_states_basis(
        "divide(sum(the members' cost), count(the members' events))", "sum"
    )


def test_an_unexpected_parser_failure_is_logged_not_swallowed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # A phrase that is not SQL fails open silently; an unexpected parser
    # failure fails open too, but is logged so it is not mistaken for
    # unsupported prose. An apostrophe in ordinary prose is a tokeniser
    # rejection, not a parser failure: it fails open silently as well.
    assert evidence_conflict._parsed_denominator("this is not sql at all ((((") is None
    with caplog.at_level(
        "WARNING",
        logger="auto_ontology.retrieval.text_to_sql.react.evidence_conflict",
    ):
        assert (
            evidence_conflict._parsed_denominator(
                "the number of member(s) in the club's events"
            )
            is None
        )
        assert "could not be parsed" not in caplog.text
        # The production path, which question phrases now go through
        # as well: it parses once and stays silent on the apostrophe.
        assert evidence_conflict._phrase_states_basis(
            "the number of member(s) in the club's events", "count"
        )
        assert "could not be parsed" not in caplog.text

        def _boom(*_a: object, **_k: object) -> object:
            raise ValueError("boom")

        monkeypatch.setattr(sqlglot, "parse_one", _boom)
        assert evidence_conflict._parsed_denominator("sum(amount) / count(*)") is None
    assert "could not be parsed" in caplog.text


def test_an_unexpected_sum_argument_parser_failure_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The SUM-argument parse fails open like the denominator parse,
    # but an unexpected failure is logged so it is not mistaken for
    # unsupported syntax — without the argument itself, which is
    # evidence text. A parse rejection stays silent.
    assert not evidence_conflict._sum_argument_is_count_idiom("(((")
    with caplog.at_level(
        "WARNING",
        logger="auto_ontology.retrieval.text_to_sql.react.evidence_conflict",
    ):
        assert not evidence_conflict._sum_argument_is_count_idiom("(((")
        assert "could not be parsed" not in caplog.text

        def _boom(*_a: object, **_k: object) -> object:
            raise ValueError("boom")

        monkeypatch.setattr(sqlglot, "parse_one", _boom)
        assert not evidence_conflict._sum_argument_is_count_idiom("amount + 1")
    assert "could not be parsed" in caplog.text
    assert "amount + 1" not in caplog.text


def test_an_any_ratio_hold_back_fires_once_per_conflict(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # Each query's share follows the question; an extra column divides
    # by a count, which earns one hold-back under the any-ratio rule.
    # That rule fires once per conflict per episode, not once per query
    # text: the rewrites are accepted, and none is recorded as following
    # the evidence, since not every ratio agrees.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_FAITHFUL_EXTRA)

    assert submission is None
    assert "conflicts with the question" in observation
    assert ctx.connectors[0].executed == []

    for sql in (SQL_FAITHFUL_REWRITE_1, SQL_FAITHFUL_REWRITE_2):
        observation, submission = loop.submit(ctx, sql)

        assert observation == "Accepted."
        assert submission is not None
        assert ctx.evidence_conflicts_applied == []


def test_a_mixed_hold_back_promises_the_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The hold-back names a population conflict and a denominator
    # conflict the query does not unanimously apply. The population
    # note is certain, and so is the denominator note now: a resubmitted
    # query that matches at least one ratio is recorded for the neutral
    # mixed note, so the closing promises the answer will say the two
    # conflict. (The conflicts are set on the context directly: no
    # single question states both extractions' phrases.)
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [_denominator_conflict(), _population_conflict()]

    observation, submission = loop.submit(ctx, SQL_MIXED_DEN)

    assert submission is None
    assert "the number of budget rows for the event" in observation
    assert "within the gala event only" in observation
    assert "the answer will say the two conflict" in observation
    assert "say in your answer that the two conflict" not in observation
    assert ctx.connectors[0].executed == []

    observation, submission = loop.submit(ctx, SQL_MIXED_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert ctx.evidence_conflicts_applied == []
    assert ctx.evidence_conflicts_mixed == [_denominator_conflict()]


def test_a_mixed_query_that_insists_is_noted_neutrally(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The share divides by the count and an extra column by the total:
    # the resubmission is accepted, and it is not recorded as following
    # the evidence — not every ratio agrees — but it is recorded for
    # the neutral note, so the user is not handed the conflicting
    # number with no disclosure.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_MIXED_SUM_DEN)

    assert submission is None
    assert "conflicts with the question" in observation

    observation, submission = loop.submit(ctx, SQL_MIXED_SUM_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert _share(submission) == pytest.approx(250.0)
    assert ctx.evidence_conflicts_applied == []
    assert ctx.evidence_conflicts_mixed == [_denominator_conflict()]


def test_a_mixed_query_on_the_last_attempt_is_still_noted(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # The last attempt is never held back, so the model gets no refusal
    # prompt — but the accepted query is still recorded for the
    # neutral note.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.last_answer_attempt = True

    observation, submission = loop.submit(ctx, SQL_MIXED_SUM_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert ctx.evidence_conflicts_applied == []
    assert ctx.evidence_conflicts_mixed == [_denominator_conflict()]


def test_a_faithful_query_records_no_mixed_conflict(
    monkeypatch: pytest.MonkeyPatch, extracted: list[list[EvidenceConflict]]
) -> None:
    # No ratio on the evidence's basis, no note of either kind.
    extracted[0] = [_denominator_conflict()]
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)

    observation, submission = loop.submit(ctx, SQL_QUESTION_DEN)

    assert observation == "Accepted."
    assert submission is not None
    assert ctx.evidence_conflicts_applied == []
    assert ctx.evidence_conflicts_mixed == []


def test_an_and_sum_denominator_is_not_the_sum_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # SUM over a conjunction sums 1s and 0s, as a sum over a bare
    # comparison does: sqlglot reads the conjunction as a Connector,
    # not a Predicate, but it counts rows all the same.
    conflict = EvidenceConflict(
        kind="denominator",
        question_phrase="share of the gala event's total budget",
        evidence_phrase="the number of budget rows for the event",
        question_basis="count",
        evidence_basis="sum",
    )
    ctx = _ctx(monkeypatch, QUESTION_DEN, EVIDENCE_DEN)
    ctx.evidence_conflicts = [conflict]

    observation, submission = loop.submit(ctx, SQL_AND_IDIOM)

    assert observation == "Accepted."
    assert submission is not None
    per_row = json.loads(submission.db_response.result[0])[0]["per_row"]
    assert per_row == pytest.approx(5.0)
    assert ctx.evidence_conflicts_applied == []


def test_a_not_sum_denominator_is_not_the_sum_basis() -> None:
    # SUM over a negation likewise sums 1s and 0s.
    statement = sqlglot.parse_one(
        "SELECT x / SUM(NOT (a = 1)) AS r FROM t", read="sqlite"
    )
    assert evidence_conflict._ratio_bases(statement) == ["count"]


def test_a_window_over_a_non_aggregate_states_no_basis() -> None:
    # A row number is not a count of rows and not a total: the
    # denominator states a basis the check cannot name, so the ratio
    # stays unreadable rather than dropping out as if it stated none.
    statement = sqlglot.parse_one(
        "SELECT amount / ROW_NUMBER() OVER (ORDER BY amount) AS r FROM budget",
        read="sqlite",
    )
    assert evidence_conflict._ratio_bases(statement) == [None]
