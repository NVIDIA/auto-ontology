# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the unified semantic compilation entry point."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from auto_ontology.semantic import compile as semantic_compile


@pytest.fixture(autouse=True)
def _every_stage_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every stage unless a test says otherwise, without reading Postgres."""
    monkeypatch.setattr(semantic_compile, "is_flag_enabled", lambda key: True)


def test_fallback_report_runs_after_unmatched_fk_can_create_a_term(
    caplog: pytest.LogCaptureFixture,
) -> None:
    events: list[str] = []

    def attach_unmatched(*_args: object, **_kwargs: object) -> int:
        events.append("unmatched")
        return 1

    def fetch_fallbacks(_database_name: str) -> list[str]:
        events.append("report")
        return ["Order Customer Map"]

    with (
        patch.object(semantic_compile, "load_domain_summary", return_value=MagicMock()),
        patch.object(
            semantic_compile, "build_semantic_embedder", return_value=MagicMock()
        ),
        patch.object(semantic_compile, "compile_semantic_layer", return_value=1),
        patch.object(semantic_compile, "is_cancelled", return_value=False),
        patch.object(semantic_compile, "resolve_term_families", return_value=0),
        patch.object(semantic_compile, "resolve_extension_tables", return_value=0),
        patch.object(semantic_compile, "resolve_semantic_fks", return_value=0),
        patch.object(
            semantic_compile,
            "attach_unmatched_fk_columns",
            side_effect=attach_unmatched,
        ),
        patch(
            "auto_ontology.semantic.sql_attribute_suggester.suggest_sql_attributes",
            return_value=0,
        ),
        patch.object(
            semantic_compile, "build_bridge_tables_sql_attributes", return_value=0
        ),
        patch.object(semantic_compile, "describe_column_attributes", return_value=0),
        patch.object(
            semantic_compile,
            "fetch_fallback_term_names_for_database",
            side_effect=fetch_fallbacks,
        ),
        caplog.at_level("WARNING", logger="auto_ontology.semantic.compile"),
    ):
        assert semantic_compile._run_semantic_compilation("dbx") == 1

    assert events == ["unmatched", "report"]
    assert "1 placeholder Term(s)" in caplog.text
    assert "Order Customer Map" in caplog.text


def test_a_failed_fallback_count_does_not_fail_reporting(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        patch.object(
            semantic_compile,
            "fetch_fallback_term_names_for_database",
            side_effect=RuntimeError("store down"),
        ),
        caplog.at_level("WARNING", logger="auto_ontology.semantic.compile"),
    ):
        semantic_compile._report_fallback_terms("dbx")

    assert "Could not count placeholder Terms" in caplog.text


def test_fallback_report_limits_the_names_on_one_log_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fallback_terms = [f"Term {index:02d}" for index in range(25)]
    with (
        patch.object(
            semantic_compile,
            "fetch_fallback_term_names_for_database",
            return_value=fallback_terms,
        ),
        caplog.at_level("WARNING", logger="auto_ontology.semantic.compile"),
    ):
        semantic_compile._report_fallback_terms("dbx")

    assert "25 placeholder Term(s)" in caplog.text
    assert "Term 19" in caplog.text
    assert "and 5 more" in caplog.text
    assert "Term 20" not in caplog.text


_STAGE_FLAGS = {
    "families": {"term_families_enabled"},
    "history": {"sql_attributes_from_history_enabled"},
    "bridge": {"bridge_tables_enabled"},
    "describe": {"description_generation_enabled"},
}


def _run_with_flags(
    monkeypatch: pytest.MonkeyPatch, enabled: set[str]
) -> dict[str, MagicMock]:
    """Run a compilation with only the *enabled* flags on; report stage calls."""
    stages = {name: MagicMock(return_value=0) for name in _STAGE_FLAGS}
    monkeypatch.setattr(semantic_compile, "is_flag_enabled", lambda key: key in enabled)
    with (
        patch.object(semantic_compile, "load_domain_summary", return_value=MagicMock()),
        patch.object(
            semantic_compile, "build_semantic_embedder", return_value=MagicMock()
        ),
        patch.object(semantic_compile, "compile_semantic_layer", return_value=1),
        patch.object(semantic_compile, "is_cancelled", return_value=False),
        patch.object(semantic_compile, "resolve_term_families", stages["families"]),
        patch.object(semantic_compile, "resolve_extension_tables", return_value=0),
        patch.object(
            semantic_compile, "resolve_semantic_fks", MagicMock(return_value=0)
        ),
        patch.object(
            semantic_compile, "attach_unmatched_fk_columns", MagicMock(return_value=0)
        ),
        patch(
            "auto_ontology.semantic.sql_attribute_suggester.suggest_sql_attributes",
            stages["history"],
        ),
        patch.object(
            semantic_compile, "build_bridge_tables_sql_attributes", stages["bridge"]
        ),
        patch.object(
            semantic_compile, "describe_column_attributes", stages["describe"]
        ),
        patch.object(
            semantic_compile, "fetch_fallback_term_names_for_database", return_value=[]
        ),
    ):
        semantic_compile._run_semantic_compilation("db")
    return stages


def test_every_stage_runs_when_all_flags_are_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    everything = set().union(*_STAGE_FLAGS.values())
    stages = _run_with_flags(monkeypatch, everything)
    assert all(stage.called for stage in stages.values())


def test_no_gated_stage_runs_when_all_flags_are_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stages = _run_with_flags(monkeypatch, set())
    assert not any(stages[name].called for name in _STAGE_FLAGS)


def test_sql_attributes_from_history_run_when_their_flag_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stages = _run_with_flags(monkeypatch, {"sql_attributes_from_history_enabled"})
    stages["history"].assert_called_once_with("db")


def test_sql_attributes_from_history_are_skipped_when_their_flag_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stages = _run_with_flags(monkeypatch, set())
    stages["history"].assert_not_called()


@pytest.mark.parametrize(
    "flag",
    sorted(set().union(*_STAGE_FLAGS.values())),
)
def test_each_flag_turns_on_only_its_own_stages(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
    stages = _run_with_flags(monkeypatch, {flag})
    ran = {name for name in _STAGE_FLAGS if stages[name].called}
    assert ran == {name for name, flags in _STAGE_FLAGS.items() if flag in flags}


def test_the_stage_flags_are_registered() -> None:
    from auto_ontology.infra.feature_flags import FEATURE_FLAGS

    for flags in _STAGE_FLAGS.values():
        assert flags <= set(FEATURE_FLAGS)


def test_the_table_aggregation_flag_does_not_turn_on_the_history_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two SQL-attribute flags are independent: that one is per table."""
    stages = _run_with_flags(monkeypatch, {"table_sql_attributes_enabled"})

    assert not stages["history"].called


def test_the_history_flag_alone_runs_only_the_history_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stages = _run_with_flags(monkeypatch, {"sql_attributes_from_history_enabled"})

    assert {name for name, stage in stages.items() if stage.called} == {"history"}


@pytest.mark.parametrize("cancelled", [False, True])
def test_the_embedder_is_closed_when_compilation_finishes(cancelled: bool) -> None:
    """One store per database compiled; a multi-database build closes each (#553)."""
    embedder = MagicMock()
    with (
        patch.object(semantic_compile, "load_domain_summary", return_value=MagicMock()),
        patch.object(
            semantic_compile, "build_semantic_embedder", return_value=embedder
        ),
        patch.object(semantic_compile, "compile_semantic_layer", return_value=1),
        patch.object(semantic_compile, "is_cancelled", return_value=cancelled),
        patch.object(semantic_compile, "resolve_term_families", return_value=0),
        patch.object(semantic_compile, "resolve_extension_tables", return_value=0),
        patch.object(semantic_compile, "resolve_semantic_fks", return_value=0),
        patch.object(semantic_compile, "attach_unmatched_fk_columns", return_value=0),
        patch(
            "auto_ontology.semantic.sql_attribute_suggester.suggest_sql_attributes",
            return_value=0,
        ),
        patch.object(
            semantic_compile, "build_bridge_tables_sql_attributes", return_value=0
        ),
        patch.object(semantic_compile, "describe_column_attributes", return_value=0),
        patch.object(
            semantic_compile, "fetch_fallback_term_names_for_database", return_value=[]
        ),
    ):
        semantic_compile.run_semantic_compilation("dbx")

    embedder.close.assert_called_once_with()


def test_the_embedder_is_closed_when_compilation_raises() -> None:
    embedder = MagicMock()
    with (
        patch.object(semantic_compile, "load_domain_summary", return_value=MagicMock()),
        patch.object(
            semantic_compile, "build_semantic_embedder", return_value=embedder
        ),
        patch.object(
            semantic_compile,
            "compile_semantic_layer",
            side_effect=RuntimeError("table visit failed"),
        ),
        pytest.raises(RuntimeError),
    ):
        semantic_compile.run_semantic_compilation("dbx")

    embedder.close.assert_called_once_with()


def test_a_compilation_without_embeddings_still_returns_its_count() -> None:
    """With no embedding key there is no embedder, and nothing to close."""
    with (
        patch.object(semantic_compile, "load_domain_summary", return_value=MagicMock()),
        patch.object(semantic_compile, "build_semantic_embedder", return_value=None),
        patch.object(semantic_compile, "compile_semantic_layer", return_value=1),
        patch.object(semantic_compile, "is_cancelled", return_value=True),
        patch.object(
            semantic_compile, "fetch_fallback_term_names_for_database", return_value=[]
        ),
    ):
        assert semantic_compile.run_semantic_compilation("dbx") == 1


def test_a_compilation_without_embeddings_keeps_its_own_error() -> None:
    with (
        patch.object(semantic_compile, "load_domain_summary", return_value=MagicMock()),
        patch.object(semantic_compile, "build_semantic_embedder", return_value=None),
        patch.object(
            semantic_compile,
            "compile_semantic_layer",
            side_effect=RuntimeError("table visit failed"),
        ),
        pytest.raises(RuntimeError, match="table visit failed"),
    ):
        semantic_compile.run_semantic_compilation("dbx")
