# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the flat table-by-table compile_semantic_layer loop."""

from __future__ import annotations

import logging
import threading
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from auto_ontology.semantic.models import ProcessTableResult
from auto_ontology.semantic.pipeline import (
    TableCompilationError,
    compile_semantic_layer,
)


@pytest.fixture(autouse=True)
def _no_table_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """compile_semantic_layer reads every table's key; these tests stub the store."""
    monkeypatch.setattr(
        "auto_ontology.semantic.pipeline.fetch_table_keys", lambda _db: []
    )
    monkeypatch.setattr(
        "auto_ontology.semantic.pipeline.fetch_table_column_names", lambda _db: []
    )


def test_table_failure_message_caps_names_but_retains_the_full_list() -> None:
    failed_tables = [f"sales.table_{index:02d}" for index in range(25)]

    error = TableCompilationError(failed_tables, compiled=1, total=26)

    assert error.failed_tables == failed_tables
    assert "sales.table_19" in str(error)
    assert "sales.table_20" not in str(error)
    assert "and 5 more" in str(error)


@patch("auto_ontology.semantic.pipeline.process_table")
@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_compile_processes_all_tables(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    mock_process: MagicMock,
) -> None:
    """Two tables → two process_table calls → count == 2."""
    mock_fetch_tables.return_value = [
        {"id": "t1", "name": "orders", "description": ""},
        {"id": "t2", "name": "customers", "description": ""},
    ]
    mock_fetch_ctx.side_effect = [
        {"columns": [{"name": "amount"}], "fks": []},
        {"columns": [{"name": "name"}], "fks": []},
    ]

    count = compile_semantic_layer("dbx")

    assert count == 2
    assert mock_process.call_count == 2


@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_term_commits_follow_canonical_order_when_llm_completion_is_reversed(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
) -> None:
    mock_fetch_tables.return_value = [
        {"id": "z-id", "name": "zeta", "schema_name": "sales"},
        {"id": "a-id", "name": "alpha", "schema_name": "sales"},
    ]
    mock_fetch_ctx.return_value = {"columns": [{"name": "id"}], "fks": []}
    zeta_ready = threading.Event()
    commits: list[str] = []

    def fake_process(
        table: dict[str, Any], _ctx: dict[str, Any], **kwargs: Any
    ) -> ProcessTableResult:
        if table["name"] == "alpha":
            assert zeta_ready.wait(timeout=2)
        else:
            zeta_ready.set()
        with kwargs["commit_slot"]:
            commits.append(table["name"])
        return ProcessTableResult()

    with patch(
        "auto_ontology.semantic.pipeline.process_table", side_effect=fake_process
    ):
        count = compile_semantic_layer("dbx")

    assert count == 2
    assert commits == ["alpha", "zeta"]


@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_semantic_table_workers_sets_how_many_tables_run_at_once(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four workers let four tables be in ``process_table`` at the same time."""
    monkeypatch.setenv("SEMANTIC_TABLE_WORKERS", "4")
    mock_fetch_tables.return_value = [
        {"id": f"t{i}", "name": f"table_{i}", "schema_name": "sales"} for i in range(4)
    ]
    mock_fetch_ctx.return_value = {"columns": [{"name": "id"}], "fks": []}
    all_running = threading.Barrier(4, timeout=2)

    def fake_process(
        _table: dict[str, Any], _ctx: dict[str, Any], **_kwargs: Any
    ) -> ProcessTableResult:
        all_running.wait()
        return ProcessTableResult()

    with patch(
        "auto_ontology.semantic.pipeline.process_table", side_effect=fake_process
    ):
        assert compile_semantic_layer("dbx") == 4


@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_semantic_table_workers_rejects_a_value_that_is_not_a_positive_number(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("SEMANTIC_TABLE_WORKERS", value)

    with pytest.raises(ValueError, match="SEMANTIC_TABLE_WORKERS"):
        compile_semantic_layer("dbx")


@patch("auto_ontology.semantic.pipeline.process_table")
@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_compile_skips_columnless_table(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    mock_process: MagicMock,
) -> None:
    """Table with no columns is skipped without calling process_table."""
    mock_fetch_tables.return_value = [
        {"id": "t1", "name": "empty_table", "description": ""}
    ]
    mock_fetch_ctx.return_value = {"columns": [], "fks": []}

    count = compile_semantic_layer("dbx")

    assert count == 0
    mock_process.assert_not_called()


@patch("auto_ontology.semantic.pipeline.process_table")
@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_compile_continues_after_error(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    mock_process: MagicMock,
) -> None:
    """A table that raises does not stop the others from compiling."""
    mock_fetch_tables.return_value = [
        {"id": "t1", "name": "orders", "schema_name": "sales"},
        {"id": "t2", "name": "customers", "schema_name": "sales"},
    ]
    mock_fetch_ctx.return_value = {"columns": [{"name": "x"}], "fks": []}

    def fake_process(table: dict[str, Any], _ctx: Any, **_k: Any) -> ProcessTableResult:
        if table["name"] == "orders":
            raise RuntimeError("boom")
        return ProcessTableResult()

    mock_process.side_effect = fake_process

    with pytest.raises(TableCompilationError):
        compile_semantic_layer("dbx")

    assert mock_process.call_count == 2


@patch("auto_ontology.semantic.pipeline.process_table")
@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_failed_tables_fail_the_run_and_are_named(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    mock_process: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A run where tables raised must not end on "Compilation complete".

    Before, a raising table was counted like a skipped one, so a pass that lost
    tables to a network drop still logged success and was recorded as
    succeeded. The error names each failed table and keeps the compiled count.
    """
    mock_fetch_tables.return_value = [
        {"id": "t1", "name": "orders", "schema_name": "sales"},
        {"id": "t2", "name": "orders", "schema_name": "archive"},
        {"id": "t3", "name": "customers", "schema_name": "sales"},
    ]
    mock_fetch_ctx.return_value = {"columns": [{"name": "x"}], "fks": []}

    def fake_process(table: dict[str, Any], _ctx: Any, **_k: Any) -> ProcessTableResult:
        if table["name"] == "orders":
            raise ConnectionError("network drop")
        return ProcessTableResult()

    mock_process.side_effect = fake_process

    with caplog.at_level(logging.INFO, logger="auto_ontology.semantic.pipeline"):
        with pytest.raises(TableCompilationError) as excinfo:
            compile_semantic_layer("dbx")

    assert excinfo.value.failed_tables == ["archive.orders", "sales.orders"]
    assert excinfo.value.compiled == 1
    assert excinfo.value.total == 3
    assert "2 of 3 table(s) failed to compile" in str(excinfo.value)
    text = caplog.text
    assert "Compilation complete — " not in text
    assert "1 table(s) processed, 2 failed: archive.orders, sales.orders" in text


@patch("auto_ontology.semantic.pipeline.process_table")
@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_failed_tables_are_logged_when_the_pass_is_cancelled(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    mock_process: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_fetch_tables.return_value = [
        {"id": "t1", "name": "orders", "schema_name": "sales"}
    ]
    mock_fetch_ctx.return_value = {"columns": [{"name": "x"}], "fks": []}
    mock_process.side_effect = RuntimeError("boom")

    with (
        patch(
            "auto_ontology.semantic.pipeline.is_cancelled",
            side_effect=[False, True],
        ),
        caplog.at_level(logging.INFO, logger="auto_ontology.semantic.pipeline"),
        pytest.raises(TableCompilationError),
    ):
        compile_semantic_layer("dbx")

    assert "Compilation cancelled with failures" in caplog.text
    assert "1 failed: sales.orders" in caplog.text


@patch("auto_ontology.semantic.pipeline.process_table")
@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_skipped_tables_are_not_failures(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    mock_process: MagicMock,
) -> None:
    """A columnless table is skipped on purpose and must not fail the run."""
    mock_fetch_tables.return_value = [
        {"id": "t1", "name": "empty_table"},
        {"id": "t2", "name": "orders"},
    ]
    mock_fetch_ctx.side_effect = lambda table_id: (
        {"columns": [], "fks": []}
        if table_id == "t1"
        else {"columns": [{"name": "x"}], "fks": []}
    )
    mock_process.return_value = ProcessTableResult()

    assert compile_semantic_layer("dbx") == 1


@patch("auto_ontology.semantic.pipeline.process_table")
@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_sql_attribute_failures_are_summarised(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    mock_process: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Tables that will not be retried are named once at the end of the run."""
    mock_fetch_tables.return_value = [
        {"id": "t1", "name": "orders", "schema_name": "sales"},
        {"id": "t2", "name": "orders", "schema_name": "archive"},
        {"id": "t3", "name": "customers", "schema_name": "sales"},
    ]
    mock_fetch_ctx.return_value = {"columns": [{"name": "x"}], "fks": []}
    failed = {"t1": ["Order"], "t2": ["Old Order"]}
    mock_process.side_effect = lambda table, _ctx, **_k: ProcessTableResult(
        term_names=["T"],
        sql_attr_failed_terms=failed.get(table["id"], []),
    )

    with caplog.at_level(logging.ERROR, logger="auto_ontology.semantic.pipeline"):
        count = compile_semantic_layer("dbx")

    assert count == 3
    errors = [
        r.getMessage()
        for r in caplog.records
        if r.name == "auto_ontology.semantic.pipeline" and r.levelno == logging.ERROR
    ]
    assert len(errors) == 1
    assert (
        "failed for 2 table(s): archive.orders (Old Order); sales.orders (Order)"
        in errors[0]
    )


@patch("auto_ontology.semantic.pipeline.process_table")
@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_unlabelled_columns_are_summarised(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    mock_process: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Columns left under their names are named once, per table, at the end."""
    mock_fetch_tables.return_value = [
        {"id": "t1", "name": "vbap", "schema_name": "sap"},
        {"id": "t2", "name": "vbak", "schema_name": "sap"},
    ]
    mock_fetch_ctx.return_value = {"columns": [{"name": "x"}], "fks": []}
    wide = [f"c{i}" for i in range(1, 13)]
    unlabelled = {"t1": wide, "t2": []}
    mock_process.side_effect = lambda table, _ctx, **_k: ProcessTableResult(
        term_names=["T"], unlabelled_columns=unlabelled[table["id"]]
    )

    with caplog.at_level(logging.WARNING, logger="auto_ontology.semantic.pipeline"):
        assert compile_semantic_layer("dbx") == 2

    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.name == "auto_ontology.semantic.pipeline"
        and r.levelno == logging.WARNING
        and "Term labelling" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "12 column(s) of 1 table(s)" in warnings[0]
    assert (
        "sap.vbap (c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, and 2 more)" in warnings[0]
    )
    assert "sap.vbak" not in warnings[0]


@patch("auto_ontology.semantic.pipeline.process_table")
@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_junction_and_description_flags_are_read_once_and_passed_to_every_table(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    mock_process: MagicMock,
) -> None:
    mock_fetch_tables.return_value = [
        {"id": "t1", "name": "orders", "description": ""},
        {"id": "t2", "name": "customers", "description": ""},
    ]
    mock_fetch_ctx.return_value = {"columns": [{"name": "amount"}], "fks": []}
    reads: list[str] = []

    def flag(key: str) -> bool:
        reads.append(key)
        return key == "description_generation_enabled"

    with patch("auto_ontology.semantic.pipeline.is_flag_enabled", side_effect=flag):
        compile_semantic_layer("dbx")

    # One read per run, however many tables are compiled.
    assert reads.count("junction_tables_enabled") == 1
    assert reads.count("description_generation_enabled") == 1
    for call in mock_process.call_args_list:
        assert call.kwargs["mark_junction_tables"] is False
        assert call.kwargs["generate_descriptions"] is True


@patch("auto_ontology.semantic.pipeline.process_table")
@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_sampling_flags_are_read_once_and_passed_to_every_table(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    mock_process: MagicMock,
) -> None:
    mock_fetch_tables.return_value = [
        {"id": "t1", "name": "orders", "description": ""},
        {"id": "t2", "name": "customers", "description": ""},
    ]
    mock_fetch_ctx.return_value = {"columns": [{"name": "amount"}], "fks": []}
    reads: list[str] = []

    def flag(key: str) -> bool:
        reads.append(key)
        return key in {"data_profiling_enabled", "date_time_format_detection_enabled"}

    with patch("auto_ontology.semantic.pipeline.is_flag_enabled", side_effect=flag):
        compile_semantic_layer("dbx")

    for key in (
        "data_profiling_enabled",
        "columns_sample_values_enabled",
        "date_time_format_detection_enabled",
    ):
        assert reads.count(key) == 1
    for call in mock_process.call_args_list:
        assert call.kwargs["profile_uniqueness"] is True
        assert call.kwargs["capture_sample_values"] is False
        assert call.kwargs["detect_date_formats"] is True


@pytest.mark.parametrize(
    ("enabled", "expected"),
    [
        ({"table_sql_attributes_enabled"}, True),
        ({"sql_attributes_from_history_enabled"}, False),
        (set(), False),
    ],
)
@patch("auto_ontology.semantic.pipeline.process_table")
@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_table_aggregations_follow_their_own_flag_only(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    mock_process: MagicMock,
    enabled: set[str],
    expected: bool,
) -> None:
    mock_fetch_tables.return_value = [{"id": "t1", "name": "orders", "description": ""}]
    mock_fetch_ctx.return_value = {"columns": [{"name": "amount"}], "fks": []}
    reads: list[str] = []

    def flag(key: str) -> bool:
        reads.append(key)
        return key in enabled

    with patch("auto_ontology.semantic.pipeline.is_flag_enabled", side_effect=flag):
        compile_semantic_layer("dbx")

    assert mock_process.call_args.kwargs["extract_table_sql_attributes"] is expected
    # The history flag belongs to the cross-table pass, not to the per-table one.
    assert "sql_attributes_from_history_enabled" not in reads


@patch("auto_ontology.semantic.pipeline.process_table")
@patch("auto_ontology.semantic.pipeline.fetch_table_context")
@patch("auto_ontology.semantic.pipeline.load_domain_summary", return_value=None)
@patch("auto_ontology.semantic.pipeline.fetch_all_tables_without_term")
def test_every_tables_key_reaches_fk_detection(
    mock_fetch_tables: MagicMock,
    _mock_summary: MagicMock,
    mock_fetch_ctx: MagicMock,
    mock_process: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tables that already have a Term are still targets of the name rule (#1114)."""
    read: list[str] = []

    def _keys(database_name: str) -> list[dict[str, Any]]:
        read.append(database_name)
        return [
            {"name": "account", "schema_name": "main", "pk": ["account_id"]},
            {"name": "loan", "schema_name": "main", "pk": ["loan_id"]},
        ]

    monkeypatch.setattr("auto_ontology.semantic.pipeline.fetch_table_keys", _keys)
    # Only loan still needs a Term; account was compiled earlier.
    mock_fetch_tables.return_value = [{"id": "t1", "name": "loan"}]
    mock_fetch_ctx.return_value = {"columns": [{"name": "x"}], "fks": []}
    mock_process.return_value = ProcessTableResult(term_names=["Loan"])

    compile_semantic_layer("dbx")

    assert read == ["dbx"]
    key_tables = mock_process.call_args.kwargs["key_tables"]
    assert key_tables["account"] == [("main", "account")]
