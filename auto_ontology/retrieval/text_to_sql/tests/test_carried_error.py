# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic failed-turn carryover; no LLM, database, or external services."""

import importlib
from collections.abc import Iterator
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def main(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    from auto_ontology.utils import llm_invoke

    monkeypatch.setattr(llm_invoke, "get_llm_client", lambda **kw: None)
    monkeypatch.setattr(llm_invoke, "get_non_reasoning_llm_client", lambda **kw: None)
    return importlib.import_module("auto_ontology.retrieval.text_to_sql.main")


@pytest.mark.parametrize("with_citations", [True, False])
@pytest.mark.parametrize("fresh_error", [False, True])
def test_failed_turn_then_success(
    main: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    with_citations: bool,
    fresh_error: bool,
) -> None:
    citations = {
        "cited": ["synthetic#1"],
        "read": ["synthetic#1"],
        "noted": [],
        "unread": [],
        "unseen": [],
    }
    payload = {
        "question": "Synthetic question",
        "connectors": [SimpleNamespace(dialect="sqlite", database_name="synthetic")],
    }

    def failed_steps(state: dict, _steps: object) -> Iterator[tuple]:
        yield (
            "end",
            "react_sql_agent",
            {
                "decision": "unconstructable",
                "path_state": {"error": "synthetic failure"},
            },
        )

    monkeypatch.setattr(main, "run_steps", failed_steps)
    failed = main.get_agent_response_with_state(payload)
    carried = failed["path_state"]
    assert carried["error"] == "synthetic failure"

    def successful_steps(state: dict, _steps: object) -> Iterator[tuple]:
        response = {"response": "Synthetic answer"}
        if with_citations:
            response["citations"] = citations
        update = {"final_response": response}
        if fresh_error:
            update["error"] = "new synthetic failure"
        yield (
            "end",
            "react_sql_agent",
            {
                "decision": "information_answer",
                "path_state": update,
            },
        )

    monkeypatch.setattr(main, "run_steps", successful_steps)
    result = main.get_agent_response_with_state({**payload, "path_state": carried})
    assert result["response"] == "Synthetic answer"
    assert carried["error"] == "synthetic failure"  # caller input is not mutated
    if with_citations and not fresh_error:
        assert result["citations"] == citations
    else:
        assert "citations" not in result
    if fresh_error:
        assert result["path_state"]["error"] == "new synthetic failure"
    else:
        assert "error" not in result["path_state"]
