# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Default-run tests for the COPY write path.

These use fake COPY targets so they run in every test environment. The
database-backed round trip remains in ``test_records.py``, and the benchmark
remains opt-in.
"""

from __future__ import annotations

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


@pytest.fixture
def copy_target(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[PostgresVDB, list[tuple[Any, ...]]]:
    vdb = PostgresVDB(connection_string="postgresql://unused")
    copied: list[tuple[Any, ...]] = []
    monkeypatch.setattr(vdb, "_get_store", lambda: object())
    monkeypatch.setattr(
        vdb,
        "_direct_copy",
        lambda rows, batch_size, reset_conversation=None: copied.extend(rows),
    )
    monkeypatch.setattr(
        vdb,
        "_upsert_copy",
        lambda rows, batch_size, reset_conversation=None: copied.extend(rows),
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


@pytest.mark.parametrize("upsert", [False, True])
def test_all_skipped_replacement_batch_still_resets_conversation(
    monkeypatch: pytest.MonkeyPatch,
    upsert: bool,
) -> None:
    vdb = PostgresVDB(connection_string="postgresql://unused")
    monkeypatch.setattr(vdb, "_table_exists", lambda: True)
    get_store = MagicMock(return_value=object())
    monkeypatch.setattr(vdb, "_get_store", get_store)
    direct_copy = MagicMock()
    upsert_copy = MagicMock()
    monkeypatch.setattr(vdb, "_direct_copy", direct_copy)
    monkeypatch.setattr(vdb, "_upsert_copy", upsert_copy)
    reset_conversation = ("database", "conversation")

    written = vdb.write_to_index(
        [_record("skipped", embedding=None)],
        upsert=upsert,
        reset_conversation=reset_conversation,
    )

    assert written == 0
    get_store.assert_called_once_with(create_if_missing=False)
    if upsert:
        upsert_copy.assert_called_once_with([], 500, reset_conversation)
        direct_copy.assert_not_called()
    else:
        direct_copy.assert_called_once_with([], 500, reset_conversation)
        upsert_copy.assert_not_called()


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
