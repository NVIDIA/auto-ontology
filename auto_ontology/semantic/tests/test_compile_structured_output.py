# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A compilation that lost model replies says so, and counts only its own."""

from __future__ import annotations

from typing import Any

import pytest

from auto_ontology.semantic import compile as compile_module
from auto_ontology.utils import llm_invoke
from auto_ontology.utils.llm_invoke import StructuredOutputError


@pytest.fixture
def stages(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace every stage with a stub; the tables stage can lose replies."""
    state: dict[str, Any] = {"lose": 0, "cancelled": False}

    def tables(*_a: Any, **_kw: Any) -> int:
        run = llm_invoke.current_structured_output_run()
        for _ in range(state["lose"]):
            assert run is not None
            run.record()
        return 3

    monkeypatch.setattr(compile_module, "load_domain_summary", lambda _db: object())
    monkeypatch.setattr(
        compile_module, "build_semantic_embedder", lambda *_a, **_k: None
    )
    monkeypatch.setattr(compile_module, "compile_semantic_layer", tables)
    monkeypatch.setattr(compile_module, "is_cancelled", lambda: state["cancelled"])
    for name in (
        "resolve_term_families",
        "resolve_semantic_fks",
        "attach_unmatched_fk_columns",
        "build_bridge_tables_sql_attributes",
        "describe_column_attributes",
    ):
        monkeypatch.setattr(compile_module, name, lambda *_a, **_k: 0)
    monkeypatch.setattr(
        "auto_ontology.semantic.sql_attribute_suggester.suggest_sql_attributes",
        lambda *_a, **_k: 0,
    )
    return state


def test_a_clean_run_returns_its_table_count(stages: dict[str, Any]) -> None:
    assert compile_module.run_semantic_compilation("db") == 3


def test_a_run_that_lost_a_reply_fails(stages: dict[str, Any]) -> None:
    stages["lose"] = 2

    with pytest.raises(StructuredOutputError, match="lost 2"):
        compile_module.run_semantic_compilation("db")


def test_a_cancelled_run_that_lost_a_reply_still_fails(stages: dict[str, Any]) -> None:
    stages["lose"] = 1
    stages["cancelled"] = True

    with pytest.raises(StructuredOutputError):
        compile_module.run_semantic_compilation("db")


def test_a_failure_in_one_run_does_not_fail_the_next(stages: dict[str, Any]) -> None:
    stages["lose"] = 1
    with pytest.raises(StructuredOutputError):
        compile_module.run_semantic_compilation("db")

    stages["lose"] = 0

    assert compile_module.run_semantic_compilation("db") == 3


def test_a_loss_elsewhere_in_the_process_is_not_this_runs(
    stages: dict[str, Any],
) -> None:
    # An ingest's PII classification, say, runs outside any compilation run.
    llm_invoke._lost_reply(StructuredOutputError("elsewhere"), "Pii")

    assert compile_module.run_semantic_compilation("db") == 3


# --- a table stops before it is written with missing descriptions -----------


def test_a_lost_description_reply_stops_the_table_instead_of_returning_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.semantic import deterministic

    def lost(*_a: Any, **_k: Any) -> Any:
        raise StructuredOutputError("did not validate")

    monkeypatch.setenv("REASONING_ENDPOINT", "http://models.internal:8000/v1")
    monkeypatch.setenv("REASONING_MODEL", "local-model")
    monkeypatch.setattr(deterministic, "invoke_with_structured_output", lost)

    with pytest.raises(StructuredOutputError):
        deterministic.describe_columns("system", "prompt", ["id"])


def test_any_other_description_failure_still_returns_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.semantic import deterministic

    def down(*_a: Any, **_k: Any) -> Any:
        raise ConnectionError("down")

    monkeypatch.setenv("REASONING_ENDPOINT", "http://models.internal:8000/v1")
    monkeypatch.setenv("REASONING_MODEL", "local-model")
    monkeypatch.setattr(deterministic, "invoke_with_structured_output", down)

    assert deterministic.describe_columns("system", "prompt", ["id"]) == {}
