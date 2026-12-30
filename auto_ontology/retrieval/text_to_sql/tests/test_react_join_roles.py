# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Role evidence must not turn parallel references into one arbitrary join."""

from copy import deepcopy

from langchain_core.messages import AIMessage
import pytest

from auto_ontology.dal import join_roles
from auto_ontology.retrieval.text_to_sql.react import catalog, loop
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import ScriptedModel, call


def row(name: str, **kw: object) -> dict:
    return {
        "src": "flights",
        "dst": "ports",
        "col": name,
        "key": "id",
        "pk": ["id"],
        "hide_col": False,
        "hide_key": False,
        **kw,
    }


def table(name: str, columns: list[tuple[str, str]]) -> dict:
    return {
        "id": name,
        "name": name,
        "database_name": "scheduled",
        "schema_name": "main",
        "pk": ["id"],
        "columns": [
            {
                "id": f"{name}-{k}",
                "name": k,
                "data_type": "INTEGER",
                "own_description": v,
                "description": v,
            }
            for k, v in columns
        ],
    }


@pytest.mark.parametrize(
    "members",
    [
        [row("arr")],
        [row("arr"), row("dep", hide_col=True)],
        [row("arr"), row("dep", hide_key=True)],
        [row("arr"), row("dep", key="tenant")],
        [row("arr", pk=["id", "tenant"]), row("dep", pk=["id", "tenant"])],
        [row(str(i)) for i in range(5)],
    ],
)
def test_not_a_complete_alternative_group(members: list[dict]) -> None:
    assert join_roles._groups(members) == []


def catalog_ctx(monkeypatch: pytest.MonkeyPatch, known: bool) -> ToolContext:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_JOIN_ROLES", "true")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_SIBLINGS", "false")
    a = "Landing airport" if known else "Airport"
    b = "Takeoff airport" if known else "Airport"
    tables = {
        "flights": table("flights", [("id", "Flight"), ("port_a", a), ("port_b", b)]),
        "ports": table("ports", [("id", "Airport ID")]),
    }
    ctx = ToolContext(
        connectors=[], database_name="scheduled", information_answers=True
    )
    for name in ("_meaning_hits", "_uncovered_physical_hits", "_name_hits"):
        monkeypatch.setattr(catalog, name, lambda *_: [])
    monkeypatch.setattr(catalog, "_resolve_tables", lambda *a: (["ports"], {}))
    monkeypatch.setattr(
        catalog,
        "parallel_references",
        lambda db, ids: join_roles._groups([row("port_a"), row("port_b")]),
    )
    monkeypatch.setattr(
        catalog, "fetch_tables_by_ids", lambda ids: [deepcopy(tables[i]) for i in ids]
    )
    monkeypatch.setattr(catalog, "fetch_composite_foreign_keys", lambda _: [])
    monkeypatch.setattr(catalog, "fetch_notes_for_tables", lambda _: {})
    monkeypatch.setattr(catalog, "find_join_path", lambda *_: [])
    return ctx


@pytest.mark.parametrize("known", [True, False])
def test_retrieving_target_keeps_both_source_bindings(
    monkeypatch: pytest.MonkeyPatch, known: bool
) -> None:
    ctx = catalog_ctx(monkeypatch, known)
    text = catalog.retrieve(ctx, "airports")
    assert (
        "main.flights.port_a = main.ports.id" in text
        and "main.flights.port_b = main.ports.id" in text
    )
    if known:
        assert (
            "port_a = main.ports.id — Landing airport" in text
            and "port_b = main.ports.id — Takeoff airport" in text
        )
        assert not ctx.join_role_questions
    else:
        assert len(ctx.join_role_questions) == 1


def test_truncated_group_does_not_license_a_clarification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = catalog_ctx(monkeypatch, False)
    monkeypatch.setattr(catalog.config, "max_observation_chars", lambda: 95)
    assert "ALTERNATIVE RELATIONSHIPS" not in catalog.retrieve(ctx, "airports")
    assert not ctx.join_role_questions


def test_disabled_does_not_fetch_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = catalog_ctx(monkeypatch, False)
    monkeypatch.setenv("TEXT_TO_SQL_REACT_JOIN_ROLES", "false")
    monkeypatch.setattr(
        catalog, "parallel_references", lambda *_: pytest.fail("role query")
    )
    assert "ALTERNATIVE RELATIONSHIPS" not in catalog.retrieve(ctx, "airports")
    assert not ctx.join_role_questions


def test_first_turn_receives_actual_binding_evidence_and_validates_both_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = catalog_ctx(monkeypatch, True)

    def named(db: str, ids: list[str], *, named_tables: set[str]) -> list[dict]:
        assert db == "scheduled" and not ids
        return (
            join_roles._groups([row("port_a"), row("port_b")])
            if {"flights", "ports"} <= named_tables
            else []
        )

    monkeypatch.setattr(catalog, "parallel_references", named)
    assert not catalog.initial_role_evidence(ctx, "How many flights?")
    assert not ctx.seen_tables
    text = catalog.initial_role_evidence(ctx, "List the arrival port for the flights.")
    assert "main.flights.port_a = main.ports.id — Landing airport" in text
    assert set(ctx.seen_tables) == {"ports", "flights"}
    assert ctx.was_shown("main", "ports") and ctx.was_shown("main", "flights")
    assert not ctx.join_role_questions


def test_initial_context_does_not_choose_between_databases_or_multiple_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = catalog_ctx(monkeypatch, False)
    monkeypatch.setattr(catalog, "parallel_references", lambda *args, **kw: [{}, {}])
    assert not catalog.initial_role_evidence(ctx, "flights and ports")
    ctx.database_name = None
    monkeypatch.setattr(
        catalog, "parallel_references", lambda *args, **kw: pytest.fail("not scoped")
    )
    assert not catalog.initial_role_evidence(ctx, "flights and ports")
    assert not ctx.seen_tables


def test_grounded_clarification_is_terminal_and_has_no_sql(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = catalog_ctx(monkeypatch, False)
    ctx.max_tool_calls = 3
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[call("retrieve", "1", query="airport", purpose="sql")],
            ),
            AIMessage(content="", tool_calls=[call("clarify_join_role", "2")]),
        ]
    )
    result = loop.run_episode(model, ctx, "Which airports received flights?")
    assert (
        "clarify_join_role" not in model.bound_tool_names[0]
        and "clarify_join_role" in model.bound_tool_names[1]
    )
    assert (
        result.reason == "submitted"
        and result.submission
        and result.submission.sql == ""
        and result.submission.db_response is None
    )
    assert all(
        s in result.submission.response for s in ("port_a", "port_b", "main.ports.id")
    )
