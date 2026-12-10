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
import os
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any
from unittest.mock import MagicMock, call
from uuid import uuid4

import psycopg
import pytest

import auto_ontology.semantic.compile as compile_mod
from auto_ontology.dal.attributes import SemanticFkEvidence
from auto_ontology.dal.catalog_refreshes import RefreshLockLost
from auto_ontology.semantic import pipeline, semantic_fk, unmatched_fks
from auto_ontology.semantic.models import ProcessTableResult
from auto_ontology.semantic.pipeline import TableCompilationError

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
    for name, mock in mocks.items():
        monkeypatch.setattr(compile_mod, name, mock)
    mocks["suggest_sql_attributes"] = MagicMock(return_value=0)
    monkeypatch.setattr(
        suggester, "suggest_sql_attributes", mocks["suggest_sql_attributes"]
    )
    monkeypatch.setattr(compile_mod, "load_domain_summary", lambda db: None)
    monkeypatch.setattr(compile_mod, "build_semantic_embedder", MagicMock())
    monkeypatch.setattr(
        compile_mod, "fetch_fallback_term_names_for_database", lambda *_a, **_k: []
    )
    monkeypatch.setattr(compile_mod, "is_cancelled", lambda: False)
    monkeypatch.setattr(compile_mod, "lock_refresh", lambda _db: nullcontext())
    monkeypatch.setattr(compile_mod, "ensure_lock_held", lambda *_: None)
    monkeypatch.setattr(compile_mod, "key_checkpoint", lambda _db: None)
    monkeypatch.setattr(compile_mod, "pending_semantic_refreshes", lambda _db: [])
    monkeypatch.setattr(compile_mod, "pending_semantic_report", lambda _db: None)
    return mocks


def _raise_failed(*_a: Any, **_k: Any) -> int:
    raise TableCompilationError(["sales.orders"], compiled=4, total=5)


def test_later_stages_still_run_then_the_failure_is_raised(
    monkeypatch: pytest.MonkeyPatch,
    stages: dict[str, MagicMock],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(compile_mod, "compile_semantic_layer", _raise_failed)
    monkeypatch.setattr(
        compile_mod,
        "pending_semantic_refreshes",
        lambda _db: [
            {"table_id": "changed", "name": "changed", "previous_term_ids": ["term"]},
            {"table_id": "new", "name": "new", "previous_term_ids": []},
            {"table_id": "dropped", "name": None, "previous_term_ids": ["term"]},
        ],
    )

    with caplog.at_level(logging.INFO, logger="auto_ontology.semantic.compile"):
        with pytest.raises(TableCompilationError) as excinfo:
            compile_mod.run_semantic_compilation("wwi")

    assert excinfo.value.failed_tables == ["sales.orders"]
    for name, mock in stages.items():
        assert mock.call_count == 1, f"{name} was skipped"
    stages["resolve_semantic_fks"].assert_called_once_with(
        "wwi",
        reconciled_table_ids=frozenset({"changed"}),
        excluded_table_ids=frozenset(),
        infer=True,
    )
    assert "finished successfully" not in caplog.text
    assert "finished with 1 failed table(s)" in caplog.text


def test_a_failed_refresh_defers_fk_inference_and_attachment(
    monkeypatch: pytest.MonkeyPatch, stages: dict[str, MagicMock]
) -> None:
    error = TableCompilationError(
        ["sales.orders"], compiled=4, total=5, failed_table_ids=frozenset({"orders"})
    )
    monkeypatch.setattr(
        compile_mod, "compile_semantic_layer", MagicMock(side_effect=error)
    )
    monkeypatch.setattr(compile_mod, "is_flag_enabled", lambda _key: True)
    monkeypatch.setattr(
        compile_mod,
        "pending_semantic_refreshes",
        lambda _db: [
            {"table_id": "orders", "name": "orders", "previous_term_ids": ["term"]},
        ],
    )

    with pytest.raises(TableCompilationError) as excinfo:
        compile_mod.run_semantic_compilation("wwi")

    assert excinfo.value is error
    stages["resolve_semantic_fks"].assert_called_once_with(
        "wwi",
        reconciled_table_ids=frozenset({"orders"}),
        excluded_table_ids=frozenset({"orders"}),
        infer=False,
    )
    stages["attach_unmatched_fk_columns"].assert_not_called()
    stages["build_bridge_tables_sql_attributes"].assert_not_called()


def test_fk_stages_skip_tables_that_failed_compilation(
    monkeypatch: pytest.MonkeyPatch, stages: dict[str, MagicMock]
) -> None:
    tables = [
        {"id": "failed", "name": "orders", "schema_name": "sales"},
        {"id": "healthy", "name": "orders", "schema_name": "archive"},
    ]

    def compile_table(
        table: dict[str, str], _context: dict, **_kwargs: Any
    ) -> ProcessTableResult:
        if table["id"] == "failed":
            raise RuntimeError("column write failed")
        return ProcessTableResult()

    candidates = [
        {
            "id": "healthy",
            "table_id": "healthy",
            "fk_target_col_id": "target",
            "name": "key",
        }
    ]
    resolve_candidates = MagicMock(side_effect=[candidates, []])
    attach_candidates = MagicMock(return_value=candidates)
    attached: list[str] = []

    def attach_table(table_id: str, *_args: Any, **_kwargs: Any) -> int:
        attached.append(table_id)
        return 1

    monkeypatch.setattr(compile_mod, "is_flag_enabled", lambda _key: False)
    monkeypatch.setattr(pipeline, "is_flag_enabled", lambda _key: False)
    monkeypatch.setattr(pipeline, "is_cancelled", lambda: False)
    monkeypatch.setattr(pipeline, "load_domain_summary", lambda _db: None)
    monkeypatch.setattr(pipeline, "fetch_all_tables_without_term", lambda _db: tables)
    monkeypatch.setattr(
        pipeline, "fetch_table_context", lambda _id: {"columns": [{"name": "key"}]}
    )
    monkeypatch.setattr(pipeline, "process_table", compile_table)
    resolve_fks = MagicMock(wraps=semantic_fk.resolve_semantic_fks)
    monkeypatch.setattr(compile_mod, "resolve_semantic_fks", resolve_fks)
    monkeypatch.setattr(semantic_fk, "find_unlinked_fk_columns", resolve_candidates)
    monkeypatch.setattr(semantic_fk, "pii_tagged_column_ids", lambda _ids: set())
    monkeypatch.setattr(semantic_fk, "not_useful_column_ids", lambda _ids: set())
    monkeypatch.setattr(
        semantic_fk, "find_column_attribute_by_column_id", lambda _id: "attr"
    )
    monkeypatch.setattr(semantic_fk, "select_semantic_fk_join_defaults", lambda _db: 0)
    write_edge = MagicMock(return_value=True)
    monkeypatch.setattr(semantic_fk, "merge_semantic_fk", write_edge)
    monkeypatch.setattr(
        compile_mod,
        "attach_unmatched_fk_columns",
        unmatched_fks.attach_unmatched_fk_columns,
    )
    monkeypatch.setattr(unmatched_fks, "is_flag_enabled", lambda _key: False)
    monkeypatch.setattr(unmatched_fks, "is_cancelled", lambda: False)
    monkeypatch.setattr(unmatched_fks, "find_unlinked_fk_columns", attach_candidates)
    monkeypatch.setattr(unmatched_fks, "_attach_table", attach_table)

    with pytest.raises(TableCompilationError, match=r"sales\.orders"):
        compile_mod.run_semantic_compilation("wwi")

    excluded = frozenset({"failed"})
    resolve_scope = {
        "reconciled_table_ids": frozenset(),
        "excluded_table_ids": excluded,
    }
    assert resolve_fks.call_args_list == [
        call("wwi", **resolve_scope, infer=True),
        call("wwi", **resolve_scope, infer=False),
    ]
    assert (
        resolve_candidates.call_args_list
        == [call("wwi", **resolve_scope, include_missing_declared=True)] * 2
    )
    attach_candidates.assert_called_once_with("wwi", excluded_table_ids=excluded)
    write_edge.assert_called_once_with(
        "healthy", "attr", SemanticFkEvidence(method="declared")
    )
    assert attached == ["healthy"]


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
        assert compile_mod.run_semantic_compilation("wwi") == 5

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


def test_a_cancelled_pass_does_not_consume_the_reconciliation_receipt(
    monkeypatch: pytest.MonkeyPatch, stages: dict[str, MagicMock]
) -> None:
    receipt = {"id": 7}
    monkeypatch.setattr(compile_mod, "pending_semantic_report", lambda _db: receipt)
    monkeypatch.setattr(compile_mod, "compile_semantic_layer", lambda *a, **k: 1)
    monkeypatch.setattr(compile_mod, "is_cancelled", lambda: True)
    report = MagicMock()
    complete = MagicMock()
    monkeypatch.setattr(compile_mod, "write_semantic_report", report)
    monkeypatch.setattr(compile_mod, "complete_semantic_refreshes", complete)

    assert compile_mod.run_semantic_compilation("wwi") == 1

    report.assert_called_once_with(receipt, {"status": "cancelled"})
    complete.assert_not_called()


def test_a_lost_refresh_lock_leaves_the_receipt_and_queue_alone(
    monkeypatch: pytest.MonkeyPatch, stages: dict[str, MagicMock]
) -> None:
    receipt = {"id": 7}
    monkeypatch.setattr(compile_mod, "pending_semantic_report", lambda _db: receipt)
    monkeypatch.setattr(compile_mod, "compile_semantic_layer", lambda *a, **k: 1)

    def lost(_lock: object, name: str) -> None:
        raise RefreshLockLost(f"Lost the catalog refresh lock for {name}")

    monkeypatch.setattr(compile_mod, "ensure_lock_held", lost)
    report = MagicMock()
    complete = MagicMock()
    monkeypatch.setattr(compile_mod, "write_semantic_report", report)
    monkeypatch.setattr(compile_mod, "complete_semantic_refreshes", complete)

    with pytest.raises(RefreshLockLost):
        compile_mod.run_semantic_compilation("wwi")

    report.assert_not_called()
    complete.assert_not_called()


def test_table_worker_cannot_write_after_losing_the_refresh_lock(
    monkeypatch: pytest.MonkeyPatch, stages: dict[str, MagicMock]
) -> None:
    from auto_ontology.dal.catalog_refreshes import lock_refresh
    from auto_ontology.dal.session import store

    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    source = f"semantic_fence_{uuid4().hex}"
    pid: int

    @contextmanager
    def record_lock(name: str) -> Iterator[psycopg.Connection]:
        nonlocal pid
        with lock_refresh(name) as lock:
            pid = lock.info.backend_pid
            yield lock

    def compile_table(*_args: Any, **_kwargs: Any) -> ProcessTableResult:
        [terminated] = store().query_read(
            "SELECT pg_terminate_backend(:pid, 5000) AS terminated", {"pid": pid}
        )
        assert terminated["terminated"]
        with lock_refresh(source):
            store().query_write("SELECT 1")
        # The table worker resumes with its original fence, not the new owner's.
        store().query_write("SELECT 1")
        pytest.fail("the old table worker reached the write")

    report = MagicMock()
    monkeypatch.setattr(compile_mod, "lock_refresh", record_lock)
    monkeypatch.setattr(compile_mod, "pending_semantic_report", lambda _db: {"id": 7})
    monkeypatch.setattr(compile_mod, "write_semantic_report", report)
    monkeypatch.setattr(pipeline, "is_flag_enabled", lambda _key: False)
    monkeypatch.setattr(pipeline, "is_cancelled", lambda: False)
    monkeypatch.setattr(pipeline, "load_domain_summary", lambda _db: None)
    monkeypatch.setattr(
        pipeline,
        "fetch_all_tables_without_term",
        lambda _db: [{"id": "t", "name": "t"}],
    )
    monkeypatch.setattr(
        pipeline, "fetch_table_context", lambda _id: {"columns": ["id"]}
    )
    monkeypatch.setattr(pipeline, "process_table", compile_table)

    with pytest.raises(RefreshLockLost):
        compile_mod.run_semantic_compilation(source)

    report.assert_not_called()
    stages["resolve_semantic_fks"].assert_not_called()
