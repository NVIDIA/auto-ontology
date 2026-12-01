# SPDX-FileCopyrightText: Copyright (c) 2026, souljoy
# SPDX-License-Identifier: Apache-2.0

"""Relationship screening without changing inference and taxonomy behavior."""

from __future__ import annotations

import json
import os
import sys
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import pytest
from sqlalchemy import Table, func
from sqlalchemy.exc import OperationalError

from auto_ontology.dal import schema
from auto_ontology.dal.fk_candidates import fetch_fk_screening_decisions
from auto_ontology.dal.session import store
from auto_ontology.semantic import fk_suggester, visit_enter
from auto_ontology.semantic.models import (
    FkAndPkResult,
    PotentialFkSuggestion,
    TableTermsResult,
)


def _model_response() -> FkAndPkResult:
    return FkAndPkResult(
        fk_suggestions=[
            PotentialFkSuggestion(column_name="parent_id", rationale="  parent row  ")
        ],
    )


def _stub_model(
    monkeypatch: pytest.MonkeyPatch, response: FkAndPkResult | None
) -> Mock:
    invoke = Mock(return_value=response)
    monkeypatch.setattr(fk_suggester, "get_llm_client", lambda **_kwargs: None)
    monkeypatch.setattr(fk_suggester, "invoke_with_structured_output", invoke)
    return invoke


def test_screening_records_all_column_dispositions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_model(monkeypatch, _model_response())
    table = {"name": "items", "pk": ["id"]}
    columns = [
        {"id": "pk", "name": "id"},
        {"id": "fk", "name": "order_id"},
        {"id": "target", "name": "external_id", "is_foreign_key_target": True},
        {"id": "proposed", "name": "parent_id"},
        {"id": "heuristic", "name": "uuid_ref", "data_type": "uuid"},
        {"id": "plain", "name": "description"},
    ]
    ctx = {"columns": columns, "fks": [{"source_column": "order_id"}]}
    result = fk_suggester.suggest_potential_foreign_keys(
        table,
        ctx,
        {"uuid_ref": {"is_unique": False}},
    )
    decisions = {
        item.column_id: (item.outcome, item.reason)
        for item in result.screening_decisions
    }
    assert decisions == {
        "pk": ("not_considered", "declared_pk"),
        "fk": ("flagged", "declared_fk"),
        "target": ("not_considered", "declared_fk_target"),
        "proposed": ("flagged", "model_suggested"),
        "heuristic": ("flagged", "uuid_heuristic"),
        "plain": ("rejected", "not_suggested"),
    }
    assert result.screening_decisions[3].rationale == "parent row"
    assert {item.column_name for item in result.suggestions} == {
        "parent_id",
        "uuid_ref",
    }


def test_screening_distinguishes_missing_model_output_from_no_suggestions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invoke = _stub_model(monkeypatch, None)
    table = {"name": "items"}
    ctx = {"columns": [{"id": "a", "name": "parent_id"}], "fks": []}
    unavailable = fk_suggester.suggest_potential_foreign_keys(table, ctx)
    assert [
        (item.outcome, item.reason) for item in unavailable.screening_decisions
    ] == [
        ("not_considered", "screening_unavailable"),
    ]
    invoke.return_value = FkAndPkResult()
    rejected = fk_suggester.suggest_potential_foreign_keys(table, ctx)
    assert [(item.outcome, item.reason) for item in rejected.screening_decisions] == [
        ("rejected", "not_suggested"),
    ]


def _insert(table: Table, **values: Any) -> Any:
    return store().query_write(table.insert().values(**values).returning(table.c.id))[
        0
    ]["id"]


def test_process_table_persists_and_replaces_screening_decisions(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1")
    except OperationalError as exc:
        pytest.skip(f"PostgreSQL unavailable: {exc}")

    invoke = _stub_model(monkeypatch, _model_response())
    monkeypatch.setattr(visit_enter, "_resolve_connector", lambda _name: None)
    monkeypatch.setattr(visit_enter, "pii_column_names", lambda _columns: set())
    monkeypatch.setattr(
        visit_enter,
        "extract_term",
        lambda *_args, **_kwargs: TableTermsResult(terms=[]),
    )

    database = _insert(schema.catalog_database, name=f"fk-screening-{uuid4()}")
    runs = []
    try:
        namespace = _insert(schema.catalog_schema, database_id=database, name="public")
        table_id = _insert(schema.catalog_table, schema_id=namespace, name="items")
        column_id = _insert(
            schema.catalog_column,
            table_id=table_id,
            name="parent_id",
            ordinal_position=1,
        )
        columns = [
            {"id": column_id, "name": "parent_id", "description": "Parent identifier"}
        ]
        table = {"id": table_id, "name": "items"}
        ctx = {"columns": columns, "fks": []}
        runs.append(_insert(schema.semantic_compilation_history, started_at=func.now()))
        visit_enter.process_table(
            table, ctx, domain_summary=None, compile_run_id=runs[0]
        )
        assert fetch_fk_screening_decisions(table_id) == [
            {
                "column_id": column_id,
                "column_name": "parent_id",
                "run_id": runs[0],
                "stage": "screening",
                "outcome": "flagged",
                "reason": "model_suggested",
                "measurements": {"rationale": "parent row"},
            }
        ]

        runs.append(_insert(schema.semantic_compilation_history, started_at=func.now()))
        invoke.return_value = FkAndPkResult()
        visit_enter.process_table(
            table, ctx, domain_summary=None, compile_run_id=runs[1]
        )
        (latest,) = fetch_fk_screening_decisions(table_id)
        assert (
            latest["run_id"],
            latest["outcome"],
            latest["reason"],
            latest["measurements"],
        ) == (
            runs[1],
            "rejected",
            "not_suggested",
            {},
        )

        invoke.return_value = _model_response()
        visit_enter.process_table(
            table, ctx, domain_summary=None, compile_run_id=runs[0]
        )
        assert fetch_fk_screening_decisions(table_id) == [latest]
        assert fetch_fk_screening_decisions("missing-table") == []

        from auto_ontology.semantic.__main__ import main

        monkeypatch.setattr(sys, "argv", ["semantic", "--show-fk-screening", table_id])
        main()
        assert json.loads(capsys.readouterr().out) == [latest]
    finally:
        store().query_write(
            schema.catalog_database.delete().where(
                schema.catalog_database.c.id == database
            )
        )
        store().query_write(
            schema.semantic_compilation_history.delete().where(
                schema.semantic_compilation_history.c.id.in_(runs)
            )
        )
