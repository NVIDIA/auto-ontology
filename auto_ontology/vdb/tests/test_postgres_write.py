# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Default-run tests for the COPY write path.

These use fake COPY targets so they run in every test environment. The
database-backed round trip remains in ``test_records.py``, and the benchmark
remains opt-in.
"""

from __future__ import annotations

import contextlib
import math
import uuid
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from psycopg import sql

from auto_ontology.vdb import postgres
from auto_ontology.vdb.postgres import (
    _COPY_COLUMN_NAMES,
    PostgresVDB,
    _build_copy_rows,
    _copy_rows,
    _metadata_json,
    _UPSERT_SQL,
)


def _record(
    record_id: str | None = "r1",
    *,
    text: str = "row",
    embedding: Any = (1.0,),
) -> dict[str, Any]:
    metadata: dict[str, Any] = {"embedding": embedding}
    if record_id is not None:
        metadata["id"] = record_id
    return {"document_type": "text", "content": text, "metadata": metadata}


def _unexpected(*args: Any, **kwargs: Any) -> Any:
    pytest.fail("the COPY write path must not touch the database")


class _RecordingCursor:
    def __init__(self) -> None:
        self.rows: list[tuple[Any, ...]] = []
        self.statements: list[str] = []

    def __enter__(self) -> "_RecordingCursor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def copy(self, statement: Any) -> "_RecordingCursor":
        self.statements.append(str(statement))
        return self

    def write_row(self, row: tuple[Any, ...]) -> None:
        self.rows.append(row)

    def execute(self, statement: Any, params: Any = None) -> None:
        self.statements.append(str(statement))


class _DriverConnection:
    def __init__(self) -> None:
        self.recording = _RecordingCursor()

    def cursor(self) -> _RecordingCursor:
        return self.recording


class _DriverHandle:
    def __init__(self, driver: _DriverConnection) -> None:
        self.driver_connection = driver


class _SQLAlchemyConnection:
    def __init__(self, driver: _DriverConnection) -> None:
        self.connection = _DriverHandle(driver)


class _FakeEngine:
    def __init__(self) -> None:
        self.driver = _DriverConnection()
        self.begin_calls = 0
        self.disposed = False

    def begin(self) -> contextlib.AbstractContextManager[Any]:
        self.begin_calls += 1
        return contextlib.nullcontext(_SQLAlchemyConnection(self.driver))

    def dispose(self) -> None:
        self.disposed = True


@pytest.fixture
def copy_target(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[PostgresVDB, list[tuple[Any, ...]]]:
    vdb = PostgresVDB(connection_string="postgresql://unused")
    copied: list[tuple[Any, ...]] = []
    monkeypatch.setattr(vdb, "_get_store", lambda: object())
    monkeypatch.setattr(
        vdb, "_direct_copy", lambda rows, batch_size: copied.extend(rows)
    )
    monkeypatch.setattr(
        vdb, "_upsert_copy", lambda rows, batch_size: copied.extend(rows)
    )
    return vdb, copied


def test_records_without_embeddings_are_skipped(
    copy_target: tuple[PostgresVDB, list[tuple[Any, ...]]],
) -> None:
    vdb, copied = copy_target

    written = vdb.write_to_index(
        [
            _record("kept", text="kept"),
            _record("missing", text="missing", embedding=None),
            _record("empty", text="empty", embedding=[]),
            {
                "document_type": "text",
                "content": "absent",
                "metadata": {"id": "absent"},
            },
        ]
    )

    assert written == 1
    assert [row[1] for row in copied] == ["kept"]


def test_duplicate_upsert_ids_keep_the_last_row(
    copy_target: tuple[PostgresVDB, list[tuple[Any, ...]]],
) -> None:
    vdb, copied = copy_target

    written = vdb.write_to_index(
        [
            _record("same", text="first"),
            _record("other", text="other"),
            _record("same", text="last"),
        ],
        upsert=True,
    )

    assert written == 2
    assert {row[1] for row in copied} == {"other", "last"}


def test_missing_metadata_ids_get_distinct_random_uuids(
    copy_target: tuple[PostgresVDB, list[tuple[Any, ...]]],
) -> None:
    vdb, copied = copy_target
    records = [
        _record(None, text="first"),
        _record(None, text="second"),
    ]

    written = vdb.write_to_index(records, upsert=True)

    assert written == 2
    row_ids = [row[0] for row in copied]
    assert len(set(row_ids)) == 2
    assert all(uuid.UUID(row_id) for row_id in row_ids)


@pytest.mark.parametrize("upsert", [False, True])
def test_empty_input_returns_zero_without_touching_database(
    monkeypatch: pytest.MonkeyPatch,
    upsert: bool,
) -> None:
    vdb = PostgresVDB(connection_string="postgresql://unused")
    monkeypatch.setattr(vdb, "_get_store", _unexpected)
    monkeypatch.setattr(vdb, "_direct_copy", _unexpected)
    monkeypatch.setattr(vdb, "_upsert_copy", _unexpected)

    assert vdb.write_to_index([], upsert=upsert) == 0


@pytest.mark.parametrize("batch_size", [0, -1])
@pytest.mark.parametrize("upsert", [False, True])
def test_invalid_batch_size_fails_before_building_rows(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
    upsert: bool,
) -> None:
    vdb = PostgresVDB(connection_string="postgresql://unused")
    monkeypatch.setattr(postgres, "_build_copy_rows", _unexpected)
    monkeypatch.setattr(vdb, "_get_store", _unexpected)

    with pytest.raises(ValueError, match="positive integer"):
        vdb.write_to_index([_record()], batch_size=batch_size, upsert=upsert)


def test_embeddings_are_serialized_when_rows_are_copied() -> None:
    rows, _, _ = _build_copy_rows(
        [_record("r1", text="content", embedding=[1, 2.5])],
        upsert=False,
    )
    assert rows[0][2] == [1, 2.5]

    cursor = MagicMock()
    copy = cursor.copy.return_value.__enter__.return_value

    _copy_rows(cursor, sql.Identifier("probe"), rows, batch_size=1)

    copy.write_row.assert_called_once()
    copied_row = copy.write_row.call_args.args[0]
    assert copied_row[1] == "content"
    assert copied_row[2] == "[1.0,2.5]"


def test_upsert_merge_orders_rows_by_id() -> None:
    assert "ORDER BY langchain_id" in str(_UPSERT_SQL)


def test_empty_numpy_embedding_is_skipped(
    copy_target: tuple[PostgresVDB, list[tuple[Any, ...]]],
) -> None:
    vdb, copied = copy_target

    written = vdb.write_to_index(
        [
            _record("empty", embedding=np.array([])),
            _record("kept", text="kept"),
        ]
    )

    assert written == 1
    assert [row[1] for row in copied] == ["kept"]


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_embedding_fails_before_copy(
    monkeypatch: pytest.MonkeyPatch,
    value: float,
) -> None:
    vdb = PostgresVDB(connection_string="postgresql://unused")
    monkeypatch.setattr(vdb, "_get_store", _unexpected)

    with pytest.raises(ValueError, match="non-finite embedding"):
        vdb.write_to_index([_record("bad", embedding=[1.0, value])])


def test_overlong_promoted_metadata_fails_before_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vdb = PostgresVDB(connection_string="postgresql://unused")
    monkeypatch.setattr(vdb, "_get_store", _unexpected)
    record = _record("bad")
    record["metadata"]["database_name"] = "x" * 101

    with pytest.raises(ValueError, match="database_name longer than 100"):
        vdb.write_to_index([record])


def test_non_finite_metadata_fails_before_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vdb = PostgresVDB(connection_string="postgresql://unused")
    monkeypatch.setattr(vdb, "_get_store", _unexpected)
    record = _record("bad")
    record["metadata"]["score"] = math.nan

    with pytest.raises(ValueError, match="not JSON-safe"):
        vdb.write_to_index([record])


def test_nul_in_text_fails_before_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vdb = PostgresVDB(connection_string="postgresql://unused")
    monkeypatch.setattr(vdb, "_get_store", _unexpected)

    with pytest.raises(ValueError, match="NUL in text"):
        vdb.write_to_index([_record("bad", text="bad\x00text")])


def test_nul_in_metadata_fails_before_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vdb = PostgresVDB(connection_string="postgresql://unused")
    monkeypatch.setattr(vdb, "_get_store", _unexpected)
    record = _record("bad")
    record["metadata"]["description"] = "bad\x00value"

    with pytest.raises(ValueError, match="NUL in metadata"):
        vdb.write_to_index([record])


def test_literal_unicode_escape_in_metadata_is_not_a_nul() -> None:
    assert _metadata_json({"description": r"\u0000"}, "r1")


def test_copy_column_names_include_promoted_metadata_columns() -> None:
    assert _COPY_COLUMN_NAMES == (
        "langchain_id",
        "content",
        "embedding",
        "database_name",
        "label",
        "langchain_metadata",
    )


@pytest.mark.parametrize("upsert", [False, True])
def test_write_path_uses_dedicated_sqlalchemy_engine(
    monkeypatch: pytest.MonkeyPatch,
    upsert: bool,
) -> None:
    engine = _FakeEngine()
    monkeypatch.setattr(postgres, "_write_engine_for", lambda connection_string: engine)
    monkeypatch.setattr(postgres.psycopg, "connect", _unexpected)

    vdb = PostgresVDB(connection_string="postgresql://unused")
    monkeypatch.setattr(vdb, "_get_store", lambda: object())

    written = vdb.write_to_index([_record("r1", text="row")], upsert=upsert)

    assert written == 1
    assert engine.begin_calls == 1
    assert engine.driver.recording.rows[0][1] == "row"
    if upsert:
        assert any(
            "CREATE TEMP TABLE" in sql for sql in engine.driver.recording.statements
        )
        assert any("INSERT INTO" in sql for sql in engine.driver.recording.statements)


def test_write_engine_is_cached_per_normalized_connection_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    postgres.dispose_write_engines()
    monkeypatch.delenv("AUTO_ONTOLOGY_VDB_WRITE_POOL_SIZE", raising=False)
    monkeypatch.delenv("AUTO_ONTOLOGY_VDB_WRITE_MAX_OVERFLOW", raising=False)
    monkeypatch.delenv("AUTO_ONTOLOGY_VDB_WRITE_POOL_TIMEOUT", raising=False)
    monkeypatch.delenv("AUTO_ONTOLOGY_VDB_WRITE_CONNECT_TIMEOUT", raising=False)
    created: list[tuple[str, dict[str, Any]]] = []

    def create(url: str, **kwargs: Any) -> _FakeEngine:
        created.append((url, kwargs))
        return _FakeEngine()

    monkeypatch.setattr(postgres, "create_engine", create)
    try:
        first = postgres._write_engine_for("postgresql://db-a/ontology")
        same = postgres._write_engine_for("postgresql+psycopg://db-a/ontology")
        other = postgres._write_engine_for("postgresql://db-b/ontology")

        assert first is same
        assert first is not other
        assert [url for url, _ in created] == [
            "postgresql+psycopg://db-a/ontology",
            "postgresql+psycopg://db-b/ontology",
        ]
        assert created[0][1]["pool_size"] == 5
        assert created[0][1]["max_overflow"] == 0
        assert created[0][1]["pool_timeout"] == 30
        assert created[0][1]["connect_args"] == {"connect_timeout": 3}
    finally:
        postgres.dispose_write_engines()


def test_dispose_write_engines_disposes_cached_engines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeEngine] = []

    def create(url: str, **kwargs: Any) -> _FakeEngine:
        engine = _FakeEngine()
        created.append(engine)
        return engine

    monkeypatch.setattr(postgres, "create_engine", create)
    postgres.dispose_write_engines()
    try:
        postgres._write_engine_for("postgresql://db-a/ontology")
        postgres.dispose_write_engines()

        assert all(engine.disposed for engine in created)
        assert not postgres._WRITE_ENGINES
    finally:
        postgres.dispose_write_engines()
