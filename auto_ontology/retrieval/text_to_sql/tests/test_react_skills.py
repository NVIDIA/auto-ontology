# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from importlib.resources import files

import pytest
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.text_to_sql.react import skills as skills_package

from auto_ontology.retrieval.text_to_sql.react import config, loop, prompts
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.mode import EpisodeMode
from auto_ontology.retrieval.text_to_sql.react.skills import SKILLS, Skill, parse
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
    catalog = FakeCatalog(SHOP_CATALOG)
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    return show_shop_tables(ToolContext(connectors=[SQLiteConnector(SHOP_SCRIPT)]))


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


def test_every_skill_file_is_read() -> None:
    names = sorted(
        entry.name.removesuffix(".md")
        for entry in files(skills_package.__name__).iterdir()
        if entry.name.endswith(".md")
    )

    assert sorted(SKILLS) == names
    assert "interpretations" in SKILLS
    for skill in SKILLS.values():
        assert "\n" not in skill.when
        assert skill.body.strip() == skill.body


def test_a_skill_file_is_a_when_line_a_blank_line_and_the_body() -> None:
    text = "when: the question is ambiguous\n\nFIRST LINE\nsecond line\n"

    assert parse("demo", text) == Skill(
        name="demo",
        when="the question is ambiguous",
        body="FIRST LINE\nsecond line",
    )


def test_the_license_header_is_not_part_of_the_skill() -> None:
    text = (
        "<!--\nSPDX-License-Identifier: Apache-2.0\n-->\n\n"
        "when: the question is ambiguous\n\nFIRST LINE\n"
    )

    skill = parse("demo", text)

    assert skill == Skill(
        name="demo", when="the question is ambiguous", body="FIRST LINE"
    )
    for loaded in SKILLS.values():
        assert "SPDX" not in loaded.when + loaded.body


@pytest.mark.parametrize(
    "text",
    [
        "<!--\nSPDX-License-Identifier: Apache-2.0\nwhen: ambiguous\n\nbody\n",
        "FIRST LINE\n\nbody\n",
        "when: ambiguous\nbody\n",
        "when: ambiguous\nmore\n\nbody\n",
        "when: \n\nbody\n",
        "when: ambiguous\n\n\n",
    ],
    ids=[
        "unclosed-header",
        "no-when",
        "no-blank-line",
        "two-line-when",
        "empty-when",
        "empty-body",
    ],
)
def test_a_malformed_skill_file_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="'demo'"):
        parse("demo", text)


def test_interpretations_is_on_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEXT_TO_SQL_REACT_SKILLS")

    assert config.skills() == ("interpretations",)
    names = [t["function"]["name"] for t in prompts.tools_for(EpisodeMode.SQL)]
    assert names == ["retrieve", "run_sql", "submit", "load_skill"]


def test_an_empty_setting_turns_skills_off(ctx: ToolContext) -> None:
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
    skill = SKILLS["interpretations"]
    system = model.seen[0][0].content
    assert f"  - interpretations: {skill.when}." in system
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert observations[0].startswith(skill.body)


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
