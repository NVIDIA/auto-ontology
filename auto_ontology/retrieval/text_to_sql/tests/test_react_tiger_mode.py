# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest

from auto_ontology.retrieval.text_to_sql.agents.sql_execution import QueryResponse
from auto_ontology.retrieval.text_to_sql.react import agent as agent_module
from auto_ontology.retrieval.text_to_sql.react import config, governed_rules, loop
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.loop import EpisodeResult, Submission
from auto_ontology.retrieval.text_to_sql.react.voting import rows_key, run_with_voting
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import ScriptedModel

EVIDENCE = """<!-- schema.yml (dbt) -->
models:
  - name: orders
<!-- metrics.yml (dbt) -->
metrics:
- id: M-1
  name: net_revenue
  label: Net revenue (USD)
  definition: sum(amount - refund), excluding void orders
- id: M-2
  name: order_count
  label: Number of orders
  definition: count of orders
<!-- business_rules.md -->
# Business rules

## BR-1 Counted orders
Void orders never count.

## BR-2 Closed books
Use the newest correction recorded by the closing day.
<!-- question_terminology.md -->
# Question terminology

- "takings", "what we kept": net revenue, see M-1.
- "signed off": the books as BR-2
  reads them.
"""


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEXT_TO_SQL_TIGER_MODE", raising=False)
    monkeypatch.delenv("TEXT_TO_SQL_TIGER_VOTE_ATTEMPTS", raising=False)


def test_tiger_mode_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not config.tiger_mode_enabled()
    assert config.tiger_vote_attempts() == 3
    monkeypatch.setenv("TEXT_TO_SQL_TIGER_VOTE_ATTEMPTS", "0")
    assert config.tiger_vote_attempts() == 1


def test_tiger_mode_skips_the_conflict_check_unless_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TEXT_TO_SQL_REACT_EVIDENCE_CONFLICT_CHECK", raising=False)
    assert config.evidence_conflict_check_enabled()
    monkeypatch.setenv("TEXT_TO_SQL_TIGER_MODE", "true")
    assert not config.evidence_conflict_check_enabled()
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EVIDENCE_CONFLICT_CHECK", "true")
    assert config.evidence_conflict_check_enabled()


def _ranked(question: str, evidence: str = EVIDENCE) -> list[str]:
    sections = governed_rules.split_sections(evidence)
    return [r.id for r in governed_rules.rank_rules(question, sections)]


def test_a_term_ranks_the_rule_it_names_first() -> None:
    assert _ranked("What were the takings in May?")[0] == "M-1"
    # The reference is on the entry's second line.
    assert _ranked("Show it as signed off")[0] == "BR-2"


@pytest.mark.parametrize(
    "terminology",
    [
        "| Word | Maps to | Rule |\n| --- | --- | --- |\n"
        "| takings, kept | money after refunds | M-1 |",
        "- takings, kept: money after refunds, M-1",
    ],
)
def test_terms_in_tables_and_plain_bullets_are_read(terminology: str) -> None:
    head = EVIDENCE.split("# Question terminology")[0]
    assert _ranked("What were the takings?", head + terminology)[0] == "M-1"


@pytest.mark.parametrize("key", ["anchor", "name"])
def test_metrics_listed_by_another_key_are_read(key: str) -> None:
    sections = {"metrics": f'metrics:\n  - {key}: M-7\n    label: "Plot rate"\n'}
    assert [(r.id, r.title) for r in governed_rules.parse_rules(sections)] == [
        ("M-7", "Plot rate")
    ]


def test_the_block_repeats_the_sections_and_not_the_data_dictionary() -> None:
    block = governed_rules.governed_rules_section("What were the takings?", EVIDENCE)
    assert "Void orders never count." in block
    assert "- M-1: Net revenue (USD)" in block
    assert "models:" not in block


def test_no_block_without_sections_or_over_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert governed_rules.governed_rules_section("q", "orders.total is USD") == ""
    assert governed_rules.governed_rules_section("q", None) == ""
    monkeypatch.setattr(governed_rules, "MAX_BLOCK_CHARS", 100)
    assert governed_rules.governed_rules_section("q", EVIDENCE) == ""


@pytest.mark.parametrize("flag", ["true", "false"])
def test_the_flag_decides_whether_the_prompt_has_the_block(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_TIGER_MODE", flag)
    model = ScriptedModel([])
    loop.run_episode(model, ToolContext(connectors=[]), "takings?", evidence=EVIDENCE)
    assert ("GOVERNED RULES" in model.seen[0][0].content) is (flag == "true")


@pytest.mark.parametrize("dialect", ["sqlite", "mysql", "postgres"])
@pytest.mark.parametrize("flag", [None, "false", "true"])
def test_only_sqlite_in_tiger_mode_gets_the_result_type_rules(
    monkeypatch: pytest.MonkeyPatch, flag: str | None, dialect: str
) -> None:
    if flag is not None:
        monkeypatch.setenv("TEXT_TO_SQL_TIGER_MODE", flag)
    model = ScriptedModel([])
    loop.run_episode(model, ToolContext(connectors=[]), "q", dialect=dialect)
    assert ("SQLite result types" in model.seen[0][0].content) is (
        flag == "true" and dialect == "sqlite"
    )


def _submission(rows: list[dict] | None, sql: str = "SELECT 1") -> Submission:
    result = [] if rows is None else [json.dumps(rows)]
    return Submission(sql, "", "", QueryResponse(result=result, sliced=False))


def _run(outcomes: list, attempts: int = 3):
    """The chosen submission, the vote, and the outcomes no episode used."""
    left = list(outcomes)

    def one():
        item = left.pop(0)
        if isinstance(item, Exception):
            raise item
        return EpisodeResult(item, "submitted", 1), ToolContext(connectors=[])

    (result, _), vote = run_with_voting(one, attempts)
    return result.submission, vote, left


def test_rows_compare_by_position_ignoring_names_order_and_repeats() -> None:
    key = rows_key(_submission([{"a": 1, "b": 0.1 + 0.2}, {"a": 2, "b": None}]))
    assert key == rows_key(
        _submission([{"x": 2, "y": None}, {"x": 1, "y": 0.3}, {"x": 1, "y": 0.3}])
    )
    assert key != rows_key(_submission([{"b": 0.3, "a": 1}, {"b": None, "a": 2}]))


def test_nothing_to_compare_has_no_key() -> None:
    assert rows_key(_submission([])) is None
    assert rows_key(_submission(None)) is None
    assert rows_key(None) is None


def test_the_majority_answers() -> None:
    wrong, right, same = (_submission([{"v": v}]) for v in (120, 95, 95))
    chosen, vote, _ = _run([wrong, right, same])
    assert chosen is right
    assert (vote.chosen, vote.support, vote.attempts) == (1, 2, 3)


def test_two_that_agree_make_the_third_unnecessary() -> None:
    _, vote, left = _run([_submission([{"v": 1}])] * 3)
    assert (vote.attempts, len(left)) == (2, 1)


def test_without_a_majority_the_first_query_answers() -> None:
    first = _submission([{"v": 1}])
    others = [_submission([{"v": 2}]), _submission([{"v": 3}])]
    chosen, vote, _ = _run([first, *others])
    assert chosen is first and vote.support == 0
    assert _run([None, first, others[0]])[0] is first


def test_empty_results_do_not_outvote_rows() -> None:
    first = _submission([{"v": 1}])
    assert _run([first, _submission([]), _submission([])])[0] is first


def test_a_later_episode_that_raises_is_skipped_and_a_first_one_is_not() -> None:
    first = _submission([{"v": 1}])
    chosen, vote, _ = _run([first, RuntimeError("x"), _submission([{"v": 1}])])
    assert chosen is first and vote.support == 2
    with pytest.raises(RuntimeError):
        _run([RuntimeError("x"), first])


def test_an_answer_in_words_is_not_put_to_a_vote() -> None:
    words = Submission("", "orders has 3 columns", "", None)
    chosen, _, left = _run([words, _submission([{"v": 1}])])
    assert chosen is words and len(left) == 1


@pytest.mark.parametrize(
    ("flag", "prediction", "episodes"),
    [("false", False, 1), ("true", False, 3), ("true", True, 1)],
)
def test_the_agent_votes_only_on_sql_questions_in_tiger_mode(
    monkeypatch: pytest.MonkeyPatch, flag: str, prediction: bool, episodes: int
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_TIGER_MODE", flag)
    contexts: list[ToolContext] = []

    def episode(_llm: object, ctx: ToolContext, *a: object, **k: object):
        contexts.append(ctx)
        n = len(contexts)
        ctx.submitted_database = f"db{n}"
        # Episodes 2 and 3 agree, so the answer must carry episode 2's context.
        rows = [{"v": 120 if n == 1 else 95}]
        return EpisodeResult(_submission(rows, f"SELECT {n}"), "submitted", 1)

    monkeypatch.setattr(agent_module, "run_episode", episode)
    state = {
        "initial_question": "takings?",
        "llm": SimpleNamespace(),
        "connectors": [SimpleNamespace(database_name="shop", dialect="sqlite")],
        "path_state": {"react_vote": "stale"},
        "prediction_override": prediction,
    }
    path_state = agent_module.ReactSQLAgent().execute(state)["path_state"]

    assert len({id(c) for c in contexts}) == len(contexts) == episodes
    chosen = 2 if episodes == 3 else 1
    assert path_state["sql_code"] == f"SELECT {chosen}"
    assert path_state["target_db"] == f"db{chosen}"
    assert path_state.get("react_vote") == (
        {"chosen": 1, "support": 2, "attempts": 3} if episodes == 3 else None
    )
