# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The statements behind ``store_empty_column_marks``.

``test_column_properties.py`` checks what lands in the database and needs one.
These check the statements themselves, so the two properties that matter are
covered without a database: a mark is the literal ``'[]'``, and clearing
touches no column that holds anything else.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy.dialects import postgresql  # noqa: E402

from auto_ontology.dal import datasources as d  # noqa: E402


class _RecordingStore:
    def __init__(self) -> None:
        self.statements: list[Any] = []

    def query_write(self, statement: Any) -> list[dict]:
        self.statements.append(statement)
        return []


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> _RecordingStore:
    recorder = _RecordingStore()
    monkeypatch.setattr(d, "store", lambda: recorder)
    # The real transaction opens a connection; the PostgreSQL tests keep it.
    monkeypatch.setattr(d, "write_transaction", nullcontext)
    return recorder


def _sql(statement: Any) -> str:
    compiled = statement.compile(
        dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
    )
    return " ".join(str(compiled).split())


def test_a_mark_is_written_as_the_literal_empty_list(written: _RecordingStore) -> None:
    d.store_empty_column_marks("t1", ["spare", "bin_label"], [])

    (statement,) = written.statements
    sql = _sql(statement)
    assert sql.startswith("UPDATE catalog_column SET sample_values=CASE")
    assert "WHEN 'spare' THEN '[]'" in sql
    assert "WHEN 'bin_label' THEN '[]'" in sql
    assert "catalog_column.table_id = 't1'" in sql
    assert "catalog_column.name IN ('spare', 'bin_label')" in sql


def test_no_names_write_nothing(written: _RecordingStore) -> None:
    d.store_empty_column_marks("t1", [], [])

    assert written.statements == []


def test_nothing_to_mark_or_clear_opens_no_transaction(
    written: _RecordingStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _opened() -> None:
        raise AssertionError("a transaction was opened for nothing")

    monkeypatch.setattr(d, "write_transaction", _opened)

    d.store_empty_column_marks("t1", [], [])

    assert written.statements == []


def test_unproven_columns_alone_still_clear_their_marks(
    written: _RecordingStore,
) -> None:
    d.store_empty_column_marks("t1", [], ["spare"])

    assert len(written.statements) == 1


def test_clearing_sets_null_only_where_the_empty_list_is_stored(
    written: _RecordingStore,
) -> None:
    d.store_empty_column_marks("t1", [], ["spare", "status"])

    (statement,) = written.statements
    assert _sql(statement) == (
        "UPDATE catalog_column SET sample_values=NULL "
        "WHERE catalog_column.table_id = 't1' "
        "AND catalog_column.name IN ('spare', 'status') "
        "AND catalog_column.sample_values IN ('[]', '[null]')"
    )


def test_a_call_with_both_lists_writes_the_marks_then_clears(
    written: _RecordingStore,
) -> None:
    d.store_empty_column_marks("t1", ["spare"], ["status"])

    marks, clearing = (_sql(s) for s in written.statements)
    assert "THEN '[]'" in marks
    assert "SET sample_values=NULL" in clearing


class _ColumnStore:
    """A store holding one column row, so ``patch_catalog_node`` finds it."""

    def __init__(self) -> None:
        self.statements: list[Any] = []

    def query_read(self, statement: Any) -> list[dict]:
        if "catalog_column" not in str(statement):
            return []
        return [{"id": "c1", "sample_values": None}]

    def query_write(self, statement: Any) -> list[dict]:
        self.statements.append(statement)
        return []


def test_an_edit_that_empties_the_samples_stores_null_not_the_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only profiling writes ``'[]'``: a client emptying the list clears it."""
    recorder = _ColumnStore()
    monkeypatch.setattr(d, "store", lambda: recorder)

    d.patch_catalog_node("c1", {"sample_values": []})

    (statement,) = recorder.statements
    assert statement.compile().params["sample_values"] is None
