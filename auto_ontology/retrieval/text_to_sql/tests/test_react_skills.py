# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.text_to_sql.react import config, loop, prompts
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.mode import EpisodeMode
from auto_ontology.retrieval.text_to_sql.react.skills import INTERPRETATIONS
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    SHOP_CATALOG,
    SHOP_SCRIPT,
    FakeCatalog,
    ScriptedModel,
    SQLiteConnector,
    call,
    show_shop_tables,
)

FINAL = "SELECT SUM(amount) FROM orders"


@pytest.fixture
def ctx(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    monkeypatch.delenv("TEXT_TO_SQL_REACT_SKILLS", raising=False)
    catalog = FakeCatalog(SHOP_CATALOG)
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    return show_shop_tables(
        ToolContext(retriever=None, connectors=[SQLiteConnector(SHOP_SCRIPT)])
    )


def _skill_then_submit() -> list[AIMessage]:
    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "load_skill",
                    "args": {"name": "interpretations"},
                    "id": "1",
                    "type": "tool_call",
                }
            ],
        ),
        AIMessage(
            content="", tool_calls=[call("submit", "2", sql=FINAL, response="x")]
        ),
    ]


def test_skills_are_off_by_default(ctx: ToolContext) -> None:
    assert config.skills() == ()
    assert "load_skill" not in prompts.system_prompt_for(EpisodeMode.SQL, None)
    names = [t["function"]["name"] for t in prompts.tools_for(EpisodeMode.SQL)]
    assert names == ["retrieve", "run_sql", "submit"]


def test_unknown_and_repeated_names_are_ignored(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "TEXT_TO_SQL_REACT_SKILLS", " Interpretations, nope ,interpretations"
    )

    assert config.skills() == ("interpretations",)


def test_an_enabled_skill_is_listed_and_loaded_on_demand(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_SKILLS", "interpretations")
    model = ScriptedModel(_skill_then_submit())

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    assert model.bound_tool_names[0] == ["retrieve", "run_sql", "submit", "load_skill"]
    system = model.seen[0][0].content
    assert f"  - interpretations: {INTERPRETATIONS.when}." in system
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0].startswith(INTERPRETATIONS.body)


def test_the_last_turn_offers_only_the_answer(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_SKILLS", "interpretations")

    names = [
        t["function"]["name"]
        for t in prompts.tools_for(EpisodeMode.SQL, last_turn=True)
    ]

    assert names == ["submit"]


def test_with_skills_off_the_tool_is_refused(ctx: ToolContext) -> None:
    model = ScriptedModel(_skill_then_submit())

    result = loop.run_episode(model, ctx, "q")

    assert model.seen[0][0].content == prompts.system_prompt_for(EpisodeMode.SQL, None)
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0].startswith("Unknown tool 'load_skill'")
