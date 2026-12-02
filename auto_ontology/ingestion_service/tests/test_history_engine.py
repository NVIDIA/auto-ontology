# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for history using the shared SQLAlchemy engine.

These tests use a fake engine/connection, so they need neither Postgres nor
network access. They pin the important properties of the refactor:

- writes use ``engine.begin()`` and bind parameters;
- reads use ``engine.connect()`` and bind parameters;
- no method opens its own psycopg connection;
- best-effort methods still swallow database errors.
"""

from __future__ import annotations

import contextlib
import inspect
from datetime import datetime, timezone
from typing import Any

import pytest

from auto_ontology.ingestion_service import history


class _Result:
    def __init__(self, row: tuple[Any, ...] | None) -> None:
        self._row = row

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._row


class _Connection:
    def __init__(
        self,
        row: tuple[Any, ...] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.row = row
        self.error = error
        self.executed: list[tuple[str, dict[str, Any] | None]] = []

    def execute(
        self,
        statement: Any,
        params: dict[str, Any] | None = None,
    ) -> _Result:
        if self.error is not None:
            raise self.error
        self.executed.append((str(statement), params))
        return _Result(self.row)


class _Engine:
    def __init__(
        self,
        row: tuple[Any, ...] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.connection = _Connection(row=row, error=error)
        self.begin_calls = 0
        self.connect_calls = 0

    @contextlib.contextmanager
    def begin(self):
        self.begin_calls += 1
        yield self.connection

    @contextlib.contextmanager
    def connect(self):
        self.connect_calls += 1
        yield self.connection


class _FailingEngine:
    def begin(self) -> None:
        raise RuntimeError("database unavailable")

    def connect(self) -> None:
        raise RuntimeError("database unavailable")


def _use_engine(monkeypatch: pytest.MonkeyPatch, engine: Any) -> None:
    monkeypatch.setattr(history, "get_engine", lambda: engine)


def test_record_run_start_uses_begin_and_returns_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _Engine(row=(7,))
    _use_engine(monkeypatch, engine)

    assert history.record_run_start() == 7
    assert engine.begin_calls == 1
    assert engine.connect_calls == 0

    statement, params = engine.connection.executed[0]
    assert "INSERT INTO semantic_compilation_history" in statement
    assert "RETURNING id" in statement
    assert params is None


def test_record_run_start_returns_none_when_returning_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _Engine(row=None)
    _use_engine(monkeypatch, engine)

    assert history.record_run_start() is None


def test_record_run_finish_uses_begin_and_bind_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _Engine()
    _use_engine(monkeypatch, engine)

    history.record_run_finish(7, history.RUN_SUCCEEDED)
    assert engine.begin_calls == 1
    assert engine.connect_calls == 0

    statement, params = engine.connection.executed[0]
    assert "UPDATE semantic_compilation_history" in statement
    assert ":outcome" in statement
    assert ":run_id" in statement
    assert params == {"outcome": history.RUN_SUCCEEDED, "run_id": 7}


def test_record_run_finish_noops_before_touching_the_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_engine():
        raise AssertionError("engine should not be used for a no-op")

    monkeypatch.setattr(history, "get_engine", unexpected_engine)
    history.record_run_finish(None, history.RUN_SUCCEEDED)
    history.record_run_finish(1, None)


def test_record_run_finish_rejects_invalid_outcome_before_touching_the_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_engine():
        raise AssertionError("engine should not be used for invalid input")

    monkeypatch.setattr(history, "get_engine", unexpected_engine)
    with pytest.raises(ValueError):
        history.record_run_finish(1, "not-a-real-outcome")


def test_get_last_successful_run_uses_connect_and_binds_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timestamp = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    engine = _Engine(row=(timestamp,))
    _use_engine(monkeypatch, engine)

    assert history.get_last_successful_run() == timestamp.isoformat()
    assert engine.begin_calls == 0
    assert engine.connect_calls == 1

    statement, params = engine.connection.executed[0]
    assert "WHERE status = :status" in statement
    assert params == {"status": history.RUN_SUCCEEDED}


@pytest.mark.parametrize("row", [None, (None,)])
def test_get_last_successful_run_returns_none_for_no_timestamp(
    monkeypatch: pytest.MonkeyPatch,
    row: tuple[Any, ...] | None,
) -> None:
    _use_engine(monkeypatch, _Engine(row=row))
    assert history.get_last_successful_run() is None


def test_get_last_failure_binds_both_statuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timestamp = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    engine = _Engine(row=(timestamp,))
    _use_engine(monkeypatch, engine)

    assert history.get_last_failure_if_most_recent() == timestamp.isoformat()
    assert engine.begin_calls == 0
    assert engine.connect_calls == 1

    statement, params = engine.connection.executed[0]
    assert "WHERE status = :failed" in statement
    assert "WHERE status = :succeeded" in statement
    assert params == {
        "failed": history.RUN_FAILED,
        "succeeded": history.RUN_SUCCEEDED,
    }


def test_history_uses_the_shared_engine_without_direct_psycopg_connections() -> None:
    source = inspect.getsource(history)
    assert "psycopg.connect" not in source
    assert "with get_engine().begin()" in source
    assert "with get_engine().connect()" in source


def test_record_methods_are_best_effort_on_database_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_engine(monkeypatch, _FailingEngine())
    assert history.record_run_start() is None
    history.record_run_finish(1, history.RUN_SUCCEEDED)


def test_read_methods_are_best_effort_on_database_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_engine(monkeypatch, _FailingEngine())
    assert history.get_last_successful_run() is None
    assert history.get_last_failure_if_most_recent() is None

