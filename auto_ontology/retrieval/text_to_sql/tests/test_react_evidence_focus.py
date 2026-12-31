# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.text_to_sql.react import evidence_focus, loop
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    ScriptedModel,
    SQLiteConnector,
)

QUESTION = "Show the monthly share of resolved cases."
RULE = "Include open cases in the denominator and exclude duplicate entries."
METRIC = "Resolution share is resolved cases divided by cases received."
DOCS = (
    "<!-- schema.yml (dbt) -->\n"
    + "Rows in the case catalog.\n" * 1600
    + f"\n<!-- business_rules.md -->\n{RULE}\n"
    + f"\n<!-- metrics.yml (dbt) -->\n{METRIC}"
)


def test_selects_only_verbatim_quotes_from_the_compact_source(monkeypatch):
    response = Mock(
        return_value=AIMessage(
            content="<think>considered</think>\n```json\n[1, 0, 812, 2, 1]\n```"
        )
    )
    monkeypatch.setattr(evidence_focus, "invoke_with_retry", response)
    model = Mock(spec=[])
    assert evidence_focus.focus_excerpts(model, QUESTION, DOCS) == (RULE, METRIC)
    _, messages = response.call_args.args
    assert response.call_args.kwargs == {"max_attempts": 1}
    feed = json.loads(messages[-1].content)
    assert feed["question"] == QUESTION
    assert feed["passages"] == {"1": RULE, "2": METRIC}


@pytest.mark.parametrize(
    ("evidence", "result", "called"),
    [
        ("", "{}", False),
        ("x" * 20_001, "{}", False),
        (DOCS, "not JSON", True),
        (DOCS, '["1", true]', True),
        (DOCS, RuntimeError("endpoint unavailable"), True),
    ],
)
def test_optional_selection_fails_open(monkeypatch, evidence, result, called):
    helper = Mock()
    if isinstance(result, Exception):
        helper.side_effect = result
    else:
        helper.return_value = AIMessage(content=result)
    monkeypatch.setattr(evidence_focus, "invoke_with_retry", helper)
    assert evidence_focus.focus_excerpts(Mock(spec=[]), QUESTION, evidence) == ()
    assert helper.called is called


@pytest.mark.parametrize("enabled", [False, True])
def test_episode_keeps_full_evidence_and_only_highlights_when_enabled(
    monkeypatch, enabled
):
    if enabled:
        monkeypatch.setenv("TEXT_TO_SQL_REACT_EVIDENCE_FOCUS", "true")
    else:
        monkeypatch.delenv("TEXT_TO_SQL_REACT_EVIDENCE_FOCUS", raising=False)
    extract = Mock(return_value=(RULE,))
    monkeypatch.setattr(evidence_focus, "focus_excerpts", extract)
    model = ScriptedModel([AIMessage(content="No SQL drafted.")])
    ctx = ToolContext(connectors=[SQLiteConnector("CREATE TABLE cases(id INTEGER)")])
    loop.run_episode(model, ctx, question=QUESTION, evidence=DOCS, dialect="sqlite")
    message = model.seen[0][1].content
    assert DOCS in message
    assert ctx.evidence == DOCS
    assert ctx.question == QUESTION
    assert extract.called is enabled
    if enabled:
        assert message.index(
            "POSSIBLY RELEVANT DOCUMENTATION EXCERPTS"
        ) < message.index("EVIDENCE\n")
        assert message.count(RULE) == 2
    else:
        assert message.count(RULE) == 1
