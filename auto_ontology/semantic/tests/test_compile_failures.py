# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""run_semantic_compilation when some tables fail.

The stages after the table loop build on whatever did compile, so a failed
table must not skip them; but the pass must still end in an error, or the
scheduler records it as a success.
"""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import MagicMock

import pytest

import auto_ontology.semantic.compile as compile_mod
from auto_ontology.semantic.attribute_descriptions import DescriptionRun
from auto_ontology.semantic.pipeline import TableCompilationError
from auto_ontology.semantic.sql_attribute_suggester import SqlAttributeSuggestionRun

_STAGES = (
    "resolve_term_families",
    "resolve_extension_tables",
    "resolve_semantic_fks",
    "attach_unmatched_fk_columns",
    "build_bridge_tables_sql_attributes",
    "describe_column_attributes",
)


@pytest.fixture
def stages(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    """Stub every stage and the embedder; return the stage mocks by name."""
    import auto_ontology.semantic.sql_attribute_suggester as suggester

    mocks = {name: MagicMock(return_value=0) for name in _STAGES}
    mocks["describe_column_attributes"].return_value = DescriptionRun(0, 0, 0, ())
    for name, mock in mocks.items():
        monkeypatch.setattr(compile_mod, name, mock)
    mocks["suggest_sql_attributes"] = MagicMock(
        return_value=SqlAttributeSuggestionRun(0, 0, ())
    )
    monkeypatch.setattr(
        suggester, "suggest_sql_attributes", mocks["suggest_sql_attributes"]
    )
    monkeypatch.setattr(compile_mod, "load_domain_summary", lambda db: None)
    monkeypatch.setattr(compile_mod, "build_semantic_embedder", MagicMock())
    monkeypatch.setattr(
        compile_mod, "fetch_fallback_term_names_for_database", lambda *_a, **_k: []
    )
    monkeypatch.setattr(compile_mod, "is_cancelled", lambda: False)
    return mocks


def _raise_failed(*_a: Any, **_k: Any) -> int:
    raise TableCompilationError(["sales.orders"], compiled=4, total=5)


def test_later_stages_still_run_then_the_failure_is_raised(
    monkeypatch: pytest.MonkeyPatch,
    stages: dict[str, MagicMock],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(compile_mod, "compile_semantic_layer", _raise_failed)

    with caplog.at_level(logging.INFO, logger="auto_ontology.semantic.compile"):
        with pytest.raises(TableCompilationError) as excinfo:
            compile_mod.run_semantic_compilation("wwi")

    assert excinfo.value.failed_tables == ["sales.orders"]
    for name, mock in stages.items():
        assert mock.call_count == 1, f"{name} was skipped"
    assert "finished successfully" not in caplog.text
    assert "finished with 1 failed table(s)" in caplog.text


def test_later_stage_failure_preserves_the_table_failure(
    monkeypatch: pytest.MonkeyPatch,
    stages: dict[str, MagicMock],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(compile_mod, "compile_semantic_layer", _raise_failed)
    later_error = RuntimeError("term family failure")
    stages["resolve_term_families"].side_effect = later_error

    with caplog.at_level(logging.ERROR, logger="auto_ontology.semantic.compile"):
        with pytest.raises(TableCompilationError) as excinfo:
            compile_mod.run_semantic_compilation("wwi")

    assert excinfo.value.compiled == 4
    assert excinfo.value.__cause__ is later_error
    assert (
        "Semantic post-processing failed during term family resolution after "
        "1 table compilation failure(s); remaining stages were skipped"
    ) in caplog.text


def test_a_clean_pass_still_reports_success(
    monkeypatch: pytest.MonkeyPatch,
    stages: dict[str, MagicMock],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(compile_mod, "compile_semantic_layer", lambda *a, **k: 5)

    with caplog.at_level(logging.INFO, logger="auto_ontology.semantic.compile"):
        result = compile_mod.run_semantic_compilation("wwi")
    assert result.tables_compiled == 5
    assert result.complete

    assert "Semantic calculation finished successfully" in caplog.text


def test_a_cancelled_pass_with_failures_still_raises(
    monkeypatch: pytest.MonkeyPatch, stages: dict[str, MagicMock]
) -> None:
    """A stop after a real failure must not hide the failure (as in the scheduler)."""
    monkeypatch.setattr(compile_mod, "compile_semantic_layer", _raise_failed)
    monkeypatch.setattr(compile_mod, "is_cancelled", lambda: True)

    with pytest.raises(TableCompilationError):
        compile_mod.run_semantic_compilation("wwi")

    assert stages["resolve_semantic_fks"].call_count == 0


def test_exhausted_description_batches_make_the_result_partial(
    monkeypatch: pytest.MonkeyPatch,
    stages: dict[str, MagicMock],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(compile_mod, "compile_semantic_layer", lambda *a, **k: 0)
    stages["describe_column_attributes"].return_value = DescriptionRun(
        written=12,
        failed_batches=2,
        failed_attributes=25,
        failed_names=("account_id", "owner_id"),
    )

    with caplog.at_level(logging.WARNING, logger="auto_ontology.semantic.compile"):
        result = compile_mod.run_semantic_compilation("wwi")

    assert result.partial_failures == 25
    assert not result.complete
    assert (
        "Semantic calculation finished partially: 25 unfinished model item(s)"
        in caplog.text
    )
    assert "Semantic calculation finished successfully" not in caplog.text
    assert "account_id, owner_id" in caplog.text


def test_exhausted_sql_attribute_terms_make_the_result_partial(
    monkeypatch: pytest.MonkeyPatch,
    stages: dict[str, MagicMock],
) -> None:
    monkeypatch.setattr(compile_mod, "compile_semantic_layer", lambda *a, **k: 0)
    stages["suggest_sql_attributes"].return_value = SqlAttributeSuggestionRun(
        written=3,
        failed_terms=2,
        failed_term_names=("Alert", "Process Event"),
    )

    result = compile_mod.run_semantic_compilation("wwi")

    assert result.partial_failures == 2
    assert "2 SqlAttribute term(s) failed" in result.failure_detail
