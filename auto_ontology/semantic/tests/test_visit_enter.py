# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for process_table taxonomy compilation."""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import date, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import pytest

from auto_ontology.semantic.cancellation import clear_cancel, request_cancel
from auto_ontology.semantic.visit_enter import (
    _EMPTY_COLUMN_COUNT_BATCH,
    _MAX_CONSECUTIVE_SAMPLE_FAILURES,
    _MAX_PROBE_TIMEOUTS,
    _distinct_values_if_low_cardinality,
    _PROFILING_QUERY_TIMEOUT_SECONDS,
    _PROFILING_SAMPLE_LIMIT,
    _json_ready_sample,
    _keep_persisted_sample,
    _random_sample,
    _random_sample_sql,
    _read_count,
    _sample_key,
    _sampling_breaker,
    calculate_columns_profiling,
    probe_ascending_distinct_values,
    process_table,
    reset_sampling_breaker,
)
from auto_ontology.utils.sql_identifiers import qualified_name


@pytest.fixture(autouse=True)
def mock_write_transaction() -> Iterator[None]:
    with patch("auto_ontology.semantic.visit_enter.write_transaction", new=nullcontext):
        yield


@pytest.fixture(autouse=True)
def key_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "auto_ontology.semantic.visit_enter.begin_profiled_key_refresh",
        lambda table_id: "refresh",
    )


@pytest.fixture(autouse=True)
def store_distinct_ratios():
    with patch(
        "auto_ontology.semantic.visit_enter.store_column_distinct_ratios"
    ) as store:
        yield store


@pytest.fixture(autouse=True)
def store_key_values():
    with patch(
        "auto_ontology.semantic.visit_enter.store_column_distinct_values"
    ) as store:
        yield store


@pytest.fixture(autouse=True)
def store_empty_marks():
    with patch("auto_ontology.semantic.visit_enter.store_empty_column_marks") as store:
        yield store


@pytest.fixture(autouse=True)
def store_samples_complete() -> Iterator[MagicMock]:
    with patch(
        "auto_ontology.semantic.visit_enter.store_column_sample_values_complete"
    ) as store:
        yield store


@pytest.fixture(autouse=True)
def first_rows_sampling() -> Iterator[MagicMock]:
    """Profile from the first rows, so a test scripts only the LIMIT sample.

    The tests of the random sample call it directly, or patch it back in.
    """
    with patch(
        "auto_ontology.semantic.visit_enter._random_sample",
        return_value=(None, False),
    ) as sample:
        yield sample


@pytest.fixture(autouse=True)
def no_database_transaction():
    """The writes are patched out, so there is no transaction to open."""
    with patch(
        "auto_ontology.semantic.visit_enter.write_transaction",
        side_effect=lambda: nullcontext(),
    ) as transaction:
        yield transaction


_PROFILE_ALL = {
    "profile_uniqueness": True,
    "capture_sample_values": True,
    "detect_date_formats": True,
}
_PROFILE_NONE = {key: False for key in _PROFILE_ALL}


def _profile(table: Any, columns: Any, connector: Any, **kwargs: Any) -> Any:
    """``calculate_columns_profiling`` with every sampling switch on unless a
    test says otherwise."""
    return calculate_columns_profiling(
        table, columns, connector, **{**_PROFILE_ALL, **kwargs}
    )


def _mock_connector(dialect: str = "postgres") -> MagicMock:
    """A mock connector that qualifies names the way a real one would.

    ``calculate_columns_profiling`` delegates qualification to the connector,
    so a bare MagicMock would interpolate a repr into the SQL and every
    assertion on the generated statement would pass vacuously.
    """
    connector = MagicMock()
    connector.dialect = dialect
    connector.qualify.side_effect = lambda schema, table: qualified_name(
        schema, table, dialect=dialect
    )
    return connector


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (np.int64(7), 7),
        (np.float64(1.5), 1.5),
        (np.bool_(True), True),
        (Decimal("10"), 10),
        (Decimal("10.5"), 10.5),
        (datetime(2020, 1, 2, 3, 4, 5), "2020-01-02T03:04:05"),
        (date(2020, 1, 2), "2020-01-02"),
        (b"bytes", "bytes"),
        (["a", np.int64(1)], ["a", 1]),
        ({"k": Decimal("2")}, {"k": 2}),
        ("plain", "plain"),
        (None, None),
    ],
)
def test_json_ready_sample_converts_driver_types(raw: object, expected: object) -> None:
    converted = _json_ready_sample(raw)
    assert converted == expected
    # numpy scalars compare equal to their Python counterparts, so identity of
    # the type is the only thing that shows the unwrap actually happened.
    assert type(converted) is type(expected)


def test_sample_key_separates_values_a_str_key_would_merge() -> None:
    # str() would render all three as "1"/"True" collisions across types.
    assert len({_sample_key(1), _sample_key("1"), _sample_key(True)}) == 3
    # Unhashable values still get a key, and equal ones share it.
    assert _sample_key(["a", "b"]) == _sample_key(["a", "b"])
    assert _sample_key({"k": 1}) != _sample_key({"k": 2})


def test_keep_persisted_sample_caps_text_only() -> None:
    assert _keep_persisted_sample("short") is True
    assert _keep_persisted_sample("x" * 31) is False
    assert _keep_persisted_sample(10**40) is True
    assert _keep_persisted_sample(1.5) is True
    assert _keep_persisted_sample(False) is True
    # Non-scalars are judged by how long they render.
    assert _keep_persisted_sample(["a", "b"]) is True
    assert _keep_persisted_sample(["x" * 40]) is False


def test_keep_persisted_sample_keeps_long_values_of_a_repeating_column() -> None:
    pool = "NPA-us-west-2-gb40-reserved-pool"
    assert _keep_persisted_sample(pool) is False
    assert _keep_persisted_sample(pool, repeats=True) is True
    # Still a cap, so a blob never reaches a prompt.
    assert _keep_persisted_sample("x" * 200, repeats=True) is True
    assert _keep_persisted_sample("x" * 201, repeats=True) is False


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_long_values_kept_for_repeating_columns_dropped_for_prose(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    pools = [
        "GS-gl40g_4.br20_small",
        "GS-gl40g_4.br20_small_premium_eu",
        "NPA-us-west-2-gb40-reserved-pool",
    ]
    comments = [f"Customer called about refund number {i}" for i in range(30)]
    sample_df = pd.DataFrame(
        {"pool_name": [pools[i % 3] for i in range(30)], "comment": comments}
    )
    connector = _mock_connector()
    connector.execute.side_effect = [sample_df]

    table = {"id": "t1", "name": "sessions", "schema_name": "public"}
    columns = [
        {"name": "pool_name", "data_type": "text"},
        {"name": "comment", "data_type": "text"},
    ]

    _profile(table, columns, connector)

    stored = mock_store_samples.call_args[0][1]
    assert sorted(stored["pool_name"]) == sorted(pools)
    assert not stored.get("comment")


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_column_is_unique_when_95_percent_of_its_values_are_distinct(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
    store_distinct_ratios: MagicMock,
) -> None:
    connector = _mock_connector()
    connector.execute.return_value = pd.DataFrame(
        {
            "mostly_distinct": [*range(19), 0],
            "repeated": [*range(18), 0, 0],
            "small_enum": [*"ABCDE", *[None] * 15],
            "small_repeat": [*"ABCDA", *[None] * 15],
            "empty": [None] * 20,
        }
    )
    columns = [
        {"name": "mostly_distinct", "data_type": "integer"},
        {"name": "repeated", "data_type": "integer"},
        {"name": "small_enum", "data_type": "integer"},
        {"name": "small_repeat", "data_type": "integer"},
        {"name": "empty", "data_type": "integer"},
    ]

    result = _profile(
        {"id": "t1", "name": "t", "schema_name": "public"}, columns, connector
    )

    assert {name: profile["is_unique"] for name, profile in result.items()} == {
        "mostly_distinct": True,
        "repeated": False,
        "small_enum": True,
        "small_repeat": False,
        "empty": False,
    }
    store_distinct_ratios.assert_called_once_with(
        "t1",
        {
            "mostly_distinct": 0.95,
            "repeated": 0.9,
            "small_enum": 1.0,
            "small_repeat": 0.8,
        },
    )


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_calculate_columns_profiling_quotes_name_with_space(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    # Unquoted "main.Sales Orders" parses as table main.Sales, so the probe
    # raised "no such table" and every column of the table was dropped.
    df = pd.DataFrame({"OrderDate": ["5/31/18", "6/1/18", "12/4/18"]})
    connector = _mock_connector("sqlite")
    connector.execute.return_value = df

    table = {"id": "t1", "name": "Sales Orders", "schema_name": "main"}
    columns = [{"name": "OrderDate", "data_type": "TEXT"}]

    result = _profile(table, columns, connector)

    sql = connector.execute.call_args_list[0][0][0]
    assert '"main"."Sales Orders"' in sql
    assert result["OrderDate"]["format"] == "M/D/YY"


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_profiling_probe_uses_the_connectors_qualification(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    # Three-level engines (Kyuubi/Trino/Databricks) prepend their bound catalog.
    # Building schema.table here instead sent the probe to the default catalog,
    # where the tables do not exist -- 197/197 tables failed, silently.
    connector = MagicMock()
    connector.dialect = "spark"
    connector.qualify.side_effect = lambda schema, table: qualified_name(
        "nvapp", schema, table, dialect="spark"
    )
    connector.execute.return_value = pd.DataFrame({"id": [1, 2, 3]})

    table = {"id": "t1", "name": "tbl_Click", "schema_name": "nvapp_client"}
    columns = [{"name": "id", "data_type": "BIGINT"}]

    _profile(table, columns, connector)

    connector.qualify.assert_called_once_with("nvapp_client", "tbl_Click")
    sql = connector.execute.call_args_list[0][0][0]
    assert "`nvapp`.`nvapp_client`.`tbl_Click`" in sql


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_calculate_columns_profiling_unhashable_values(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    # Postgres array / JSON columns come back as Python lists/dicts, which are
    # unhashable — profiling must not crash on them.
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "tags": [["a", "b"], ["a", "b"]],
            "meta": [{"k": 1}, {"k": 2}],
        }
    )
    connector = _mock_connector()
    connector.execute.return_value = df

    table = {"id": "t1", "name": "orders", "schema_name": "public"}
    columns = [
        {"name": "id", "data_type": "integer"},
        {"name": "tags", "data_type": "ARRAY"},
        {"name": "meta", "data_type": "jsonb"},
    ]

    result = _profile(table, columns, connector)

    assert set(result) == {"id", "tags", "meta"}
    assert result["tags"]["is_unique"] is False  # ["a","b"] repeated
    assert result["meta"]["is_unique"] is True
    assert result["id"]["is_unique"] is True

    # Containers stay containers rather than being flattened to their repr.
    assert result["tags"]["sample_values"] == [["a", "b"]]
    assert result["meta"]["sample_values"] == [{"k": 1}, {"k": 2}]

    stored = mock_store_samples.call_args[0][1]
    assert stored["id"] == [1, 2]
    assert stored["tags"] == [["a", "b"]]


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_calculate_columns_profiling_text_typed_array_column(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    """A ClickHouse ``Array(String)`` column must not abort the table.

    The declared-type gate matches on substrings, so ``Array(String)`` counts
    as text and its values reach the date-shape scan — but they are lists, not
    strings. That used to raise TypeError out of ``re.match``, which the caller
    caught as "column profiling failed" and dropped the samples, uniqueness and
    date formats for *every* column in the table, not just this one.
    """
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "labels": [["a", "b"], ["c"]],
            "created": ["2012-08-24", "2014/07/09"],
        }
    )
    connector = _mock_connector()
    connector.execute.return_value = df

    table = {"id": "t1", "name": "events", "schema_name": "default"}
    columns = [
        {"name": "id", "data_type": "Int64"},
        {"name": "labels", "data_type": "Array(String)"},
        {"name": "created", "data_type": "String"},
    ]

    result = _profile(table, columns, connector)

    assert set(result) == {"id", "labels", "created"}
    assert result["labels"]["sample_values"] == [["a", "b"], ["c"]]

    # The genuinely-text column is still scanned, so the mixed-format warning
    # survives the fix rather than being lost with the crash.
    stored = mock_store_samples.call_args[0][1]
    assert any(
        isinstance(v, str) and "mixed date formats observed" in v
        for v in stored["created"]
    )


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_calculate_columns_profiling(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "status": ["open", "open", "closed", "open"],
            "created_at": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
            "token": ["a" * 40, "b" * 40, "a" * 40, "c" * 40],
        }
    )

    def _fake_execute(sql: str) -> pd.DataFrame:
        # The main profiling query (SELECT *) gets the full table. A
        # per-column DISTINCT probe (see _distinct_values_if_low_cardinality)
        # fires for non-unique text columns ("status", "token" here) — a
        # real connector would return only that column, so the mock must
        # too, or df.iloc[:, 0] silently reads whichever column comes first
        # instead of the one actually queried.
        match = re.search(r'SELECT DISTINCT "([^"]+)"', sql)
        if not match:
            return df
        col = match.group(1)
        return pd.DataFrame({col: df[col].dropna().unique().tolist()})

    connector = _mock_connector()
    connector.execute.side_effect = _fake_execute

    table = {"id": "t1", "name": "orders", "schema_name": "public"}
    columns = [
        {"name": "id", "data_type": "integer"},
        {"name": "status", "data_type": "text"},
        {"name": "created_at", "data_type": "timestamp"},
        {"name": "token", "data_type": "text"},
    ]

    result = _profile(table, columns, connector, probe_distinct_values=True)

    # The main profiling query is the first connector.execute call — later
    # calls (e.g. a per-column DISTINCT check for long-string columns like
    # "token") would otherwise shadow it if we looked at call_args (last call).
    sql = connector.execute.call_args_list[0][0][0]
    assert '"public"."orders"' in sql
    assert "LIMIT 1000" in sql
    assert connector.execute.call_count == 3

    # Returned dict includes every column (dates, long strings included),
    # each with its top-5 sample values and is_unique flag.
    assert set(result) == {"id", "status", "created_at", "token"}
    assert result["status"]["sample_values"][0] == "open"
    assert len(result["created_at"]["sample_values"]) == 4
    assert result["id"]["is_unique"] is True
    assert result["status"]["is_unique"] is False
    assert result["created_at"]["is_unique"] is True
    assert result["token"]["is_unique"] is False
    assert result["created_at"]["format"] == "YYYY-MM-DD"
    mock_store_dates.assert_called_once()
    assert mock_store_dates.call_args[0][1] == {"created_at": "YYYY-MM-DD"}

    # Uniqueness persisted for every column.
    uniqueness = mock_store_unique.call_args[0][1]
    assert uniqueness == {
        "id": True,
        "status": False,
        "created_at": True,
        "token": False,
    }

    # Stored sample values exclude the date column; the >30-char token values
    # are kept because they repeat, so they are categories, not prose.
    stored = mock_store_samples.call_args[0][1]
    assert "created_at" not in stored
    assert stored["token"] == ["a" * 40, "b" * 40, "c" * 40]
    assert stored["status"][0] == "open"
    assert stored["id"] == [1, 2, 3, 4]
    assert all(type(v) is int for v in stored["id"])


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_calculate_columns_profiling_preserves_scalar_types(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    """Numbers and booleans profile as themselves, not as their str() form."""
    df = pd.DataFrame(
        {
            "amount": [10, 20, 10, 30],
            "ratio": [1.5, 2.5, 1.5, 3.5],
            "active": [True, False, True, True],
            # Wider than the 30-char cap once rendered — the cap is about prose,
            # so a number is kept however many digits it has.
            "big": [10**40, 10**41, 10**40, 10**42],
            # Every value distinct, so the long ones count as prose.
            "label": ["a" * 40, "b", "d" * 40, "c"],
        }
    )
    connector = _mock_connector()
    connector.execute.side_effect = [df]

    table = {"id": "t1", "name": "orders", "schema_name": "public"}
    columns = [
        {"name": "amount", "data_type": "integer"},
        {"name": "ratio", "data_type": "numeric"},
        {"name": "active", "data_type": "boolean"},
        {"name": "big", "data_type": "numeric"},
        {"name": "label", "data_type": "text"},
    ]

    result = _profile(table, columns, connector)

    assert result["amount"]["sample_values"] == [10, 20, 30]
    assert result["ratio"]["sample_values"] == [1.5, 2.5, 3.5]
    assert result["active"]["sample_values"] == [True, False]
    assert all(isinstance(v, int) for v in result["amount"]["sample_values"])
    assert all(isinstance(v, float) for v in result["ratio"]["sample_values"])
    assert all(isinstance(v, bool) for v in result["active"]["sample_values"])

    stored = mock_store_samples.call_args[0][1]
    assert stored["amount"] == [10, 20, 30]
    assert stored["ratio"] == [1.5, 2.5, 3.5]
    assert stored["active"] == [True, False]
    # The length cap applies to text only: the huge numbers survive, the
    # 40-char strings of a mostly-distinct column do not.
    assert stored["big"] == [10**40, 10**41, 10**42]
    assert stored["label"] == ["b", "c"]


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_calculate_columns_profiling_infers_date_format(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    # Every column here is unique, so no DISTINCT-cardinality probe fires —
    # kept simple/isolated from test_calculate_columns_profiling, which
    # exercises that probe (via non-unique "status"/"token" columns) instead.
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "created_at": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
        }
    )
    connector = MagicMock()
    connector.execute.return_value = df

    table = {"id": "t1", "name": "orders", "schema_name": "public"}
    columns = [
        {"name": "id", "data_type": "integer"},
        {"name": "created_at", "data_type": "timestamp"},
    ]

    result = _profile(table, columns, connector)

    assert result["created_at"]["format"] == "YYYY-MM-DD"
    mock_store_dates.assert_called_once()
    assert mock_store_dates.call_args[0][1] == {"created_at": "YYYY-MM-DD"}
    # Declared date/timestamp type: sample_values stay excluded regardless of
    # the format inference (pre-existing _is_excluded_sample_type behavior).
    stored = mock_store_samples.call_args[0][1]
    assert "created_at" not in stored


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_text_column_with_date_format_keeps_sample_values(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    """A TEXT-typed date column, unlike a declared date/timestamp type, keeps
    its persisted sample_values alongside the inferred format — samples stay
    available to semantic_fk.py's SQL-probe fallback (which reads persisted
    Column.sample_values, not this call's in-memory profiling dict), and date
    values are short enough that keeping them costs little.
    """
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "signup_date": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
        }
    )
    connector = MagicMock()
    connector.execute.return_value = df

    table = {"id": "t1", "name": "users", "schema_name": "public"}
    columns = [
        {"name": "id", "data_type": "integer"},
        {"name": "signup_date", "data_type": "text"},
    ]

    result = _profile(table, columns, connector)

    assert result["signup_date"]["format"] == "YYYY-MM-DD"
    stored = mock_store_samples.call_args[0][1]
    assert "signup_date" in stored
    assert set(stored["signup_date"]) == {
        "2020-01-01",
        "2020-01-02",
        "2020-01-03",
        "2020-01-04",
    }


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_calculate_columns_profiling_distinct_only_when_under_top_n(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    """DISTINCT probes run for text columns with at most 25 sampled values."""
    cities = [f"city{i}" for i in range(26)]
    sample_df = pd.DataFrame(
        {
            # 26 distinct values in the sample: the table holds at least as
            # many, so it is no category and gets no DISTINCT probe.
            "city": cities * 2,
            # Few values: the probe finds the rare one the sample missed.
            "status": ["open"] * 50 + ["closed"] * 2,
        }
    )
    status_distinct_df = pd.DataFrame({"status": ["open", "closed", "banned"]})

    connector = _mock_connector()
    connector.execute.side_effect = [sample_df, status_distinct_df]

    table = {"id": "t1", "name": "orders", "schema_name": "public"}
    columns = [
        {"name": "city", "data_type": "string"},
        {"name": "status", "data_type": "text"},
    ]

    result = _profile(table, columns, connector, probe_distinct_values=True)

    assert connector.execute.call_count == 2
    distinct_sql = connector.execute.call_args_list[1][0][0]
    assert "SELECT DISTINCT" in distinct_sql
    assert '"status"' in distinct_sql
    assert '"city"' not in distinct_sql

    assert result["city"]["sample_values"] == cities[:5]
    assert "banned" in result["status"]["sample_values"]
    assert "open" in result["status"]["sample_values"]
    assert "closed" in result["status"]["sample_values"]


@patch("auto_ontology.semantic.visit_enter.merge_column_attribute")
@patch("auto_ontology.semantic.visit_enter.upsert_table_term")
@patch("auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys")
@patch("auto_ontology.semantic.visit_enter.extract_term")
def test_process_table_writes_term_and_attributes(
    mock_term: MagicMock,
    mock_fk_suggest: MagicMock,
    mock_upsert_term: MagicMock,
    mock_merge_col_attr: MagicMock,
) -> None:
    from auto_ontology.semantic.models import (
        PotentialFkResult,
        TableTermsResult,
        TermAttributeAssignment,
        TermProposal,
    )

    mock_fk_suggest.return_value = PotentialFkResult()
    mock_term.return_value = TableTermsResult(
        terms=[
            TermProposal(
                name="Order",
                description="Order entity",
                attributes=[
                    TermAttributeAssignment(
                        source_column="amount",
                        display_name="Total Amount",
                    )
                ],
            )
        ]
    )

    table = {"id": "t1", "name": "orders", "description": "", "schema_name": "public"}
    ctx = {
        "columns": [{"name": "amount", "data_type": "numeric"}],
        "fks": [],
    }
    mock_upsert_term.return_value = ("term-id", "Order (db.public.orders)")

    process_table(table, ctx, domain_summary=None)

    mock_upsert_term.assert_called_once_with(
        "Order", "Order entity", "t1", synonyms=[], fallback_reason=None
    )
    assert (
        mock_merge_col_attr.call_args.kwargs["term_name"] == "Order (db.public.orders)"
    )


@patch("auto_ontology.semantic.visit_enter.merge_column_attribute")
@patch("auto_ontology.semantic.visit_enter.upsert_table_term")
@patch("auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys")
@patch("auto_ontology.semantic.visit_enter.extract_term")
def test_process_table_stores_a_placeholder_term_with_its_reason(
    mock_term: MagicMock,
    mock_fk_suggest: MagicMock,
    mock_upsert_term: MagicMock,
    mock_merge_col_attr: MagicMock,
) -> None:
    """#533: a placeholder from term extraction is stored with its reason."""
    from auto_ontology.semantic.models import (
        PotentialFkResult,
        TableTermsResult,
        TermAttributeAssignment,
        TermProposal,
    )

    mock_fk_suggest.return_value = PotentialFkResult()
    mock_term.return_value = TableTermsResult(
        terms=[
            TermProposal(
                name="Orders",
                description="Business entity represented by table orders",
                attributes=[
                    TermAttributeAssignment(
                        source_column="amount", display_name="amount"
                    )
                ],
            )
        ],
        fallback_reason="the model returned no structured result",
    )
    table = {"id": "t1", "name": "orders", "description": "", "schema_name": "public"}
    ctx = {"columns": [{"name": "amount", "data_type": "numeric"}], "fks": []}
    mock_upsert_term.return_value = ("term-id", "Orders")

    process_table(table, ctx, domain_summary=None)

    assert (
        mock_upsert_term.call_args.kwargs["fallback_reason"]
        == "the model returned no structured result"
    )


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_distinct_probe_is_gated_but_the_row_sample_is_not(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    """The setting governs the DISTINCT probes only.

    ``SELECT * ... LIMIT`` is bounded and always runs. The DISTINCT probe is
    the unbounded one -- a full-column scan per column where DISTINCT + LIMIT
    does not early-stop -- so it is the one worth turning off.
    """
    # `status` is non-unique text with fewer than _PROFILING_TOP_N distinct
    # sampled values, which is exactly the shape that triggers a DISTINCT probe.
    df = pd.DataFrame({"status": ["open", "open", "closed"]})
    columns = [{"name": "status", "data_type": "text"}]
    table = {"id": "t1", "name": "orders", "schema_name": "public"}

    off = _mock_connector()
    off.execute.return_value = df
    _profile(table, columns, off, probe_distinct_values=False)
    off_sql = [c[0][0] for c in off.execute.call_args_list]

    on = _mock_connector()
    on.execute.side_effect = [df, pd.DataFrame({"status": ["banned"]})]
    _profile(table, columns, on, probe_distinct_values=True)
    on_sql = [c[0][0] for c in on.execute.call_args_list]

    # Both sample the rows; only the enabled one issues the DISTINCT probe.
    assert sum("SELECT * FROM" in s for s in off_sql) == 1
    assert sum("SELECT * FROM" in s for s in on_sql) == 1
    assert not any("SELECT DISTINCT" in s for s in off_sql)
    assert sum("SELECT DISTINCT" in s for s in on_sql) == 1


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_pii_columns_are_left_out_of_the_row_sample(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    connector = _mock_connector()
    connector.execute.return_value = pd.DataFrame(
        {"status": ["open", "open", "closed"], "Order Id": [1, 2, 3]}
    )
    columns = [
        {"name": "email", "data_type": "text"},
        {"name": "status", "data_type": "text"},
        {"name": "Order Id", "data_type": "integer"},
    ]
    table = {"id": "t1", "name": "orders", "schema_name": "public"}

    result = _profile(
        table, columns, connector, probe_distinct_values=False, pii_columns={"email"}
    )

    sql = connector.execute.call_args_list[0][0][0]
    assert sql == 'SELECT "status", "Order Id" FROM "public"."orders" LIMIT 1000'
    assert set(result) == {"status", "Order Id"}
    assert "email" not in mock_store_samples.call_args[0][1]


def test_a_table_of_only_pii_columns_is_not_sampled() -> None:
    connector = _mock_connector()
    columns = [{"name": "email", "data_type": "text"}]
    table = {"id": "t1", "name": "users", "schema_name": "public"}

    assert _profile(table, columns, connector, pii_columns={"email"}) == {}
    connector.execute.assert_not_called()


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
@patch("auto_ontology.semantic.visit_enter.pii_tagged_column_ids")
def test_profiling_looks_up_pii_tags_when_not_given(
    mock_pii_ids: MagicMock,
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    mock_pii_ids.return_value = {"c-email"}
    connector = _mock_connector()
    connector.execute.return_value = pd.DataFrame({"status": ["open"]})
    columns = [
        {"id": "c-email", "name": "email", "data_type": "text"},
        {"id": "c-status", "name": "status", "data_type": "text"},
    ]
    table = {"id": "t1", "name": "orders", "schema_name": "public"}

    _profile(table, columns, connector, probe_distinct_values=False)

    mock_pii_ids.assert_called_once_with(["c-email", "c-status"])
    assert connector.execute.call_args_list[0][0][0].startswith('SELECT "status" FROM')


@patch("auto_ontology.semantic.visit_enter._store_key_distinct_values")
@patch("auto_ontology.semantic.visit_enter.clear_column_values")
@patch("auto_ontology.semantic.visit_enter.pii_tagged_column_ids")
@patch("auto_ontology.semantic.visit_enter.calculate_columns_profiling")
@patch("auto_ontology.semantic.visit_enter._resolve_connector")
@patch("auto_ontology.semantic.visit_enter.merge_column_attribute")
@patch("auto_ontology.semantic.visit_enter.upsert_table_term")
@patch("auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys")
@patch("auto_ontology.semantic.visit_enter.extract_term")
def test_process_table_withholds_pii_columns(
    mock_term: MagicMock,
    mock_fk_suggest: MagicMock,
    mock_upsert_term: MagicMock,
    mock_merge_col_attr: MagicMock,
    mock_resolve: MagicMock,
    mock_profiling: MagicMock,
    mock_pii_ids: MagicMock,
    mock_clear: MagicMock,
    mock_key_probe: MagicMock,
) -> None:
    from auto_ontology.semantic.models import PotentialFkResult, TableTermsResult

    mock_term.return_value = TableTermsResult(terms=[])
    mock_profiling.return_value = {}
    mock_pii_ids.return_value = {"c-email"}
    seen_by_fk_prompt: list[object] = []

    def _suggest(
        table: object, ctx: dict, samples: object, **_: object
    ) -> PotentialFkResult:
        seen_by_fk_prompt.extend(c.get("sample_values") for c in ctx["columns"])
        return PotentialFkResult(pk_column_names=["email", "account_id"])

    mock_fk_suggest.side_effect = _suggest

    table = {"id": "t1", "name": "users", "description": "", "schema_name": "public"}
    ctx = {
        "columns": [
            {
                "id": "c-email",
                "name": "email",
                "data_type": "text",
                "sample_values": '["a@b.c"]',
            },
            {
                "id": "c-acct",
                "name": "account_id",
                "data_type": "integer",
                "sample_values": "[1, 2]",
            },
        ],
        "fks": [],
    }

    process_table(
        table,
        ctx,
        domain_summary=None,
        database_name="db",
        probe_distinct_values=True,
        probe_key_values=True,
        **_PROFILE_ALL,
    )

    assert mock_profiling.call_args.kwargs["pii_columns"] == {"email"}
    mock_clear.assert_called_once_with("t1", ["email"])
    assert seen_by_fk_prompt == [None, "[1, 2]"]
    assert mock_key_probe.call_args[0][2] == {"account_id"}


@patch("auto_ontology.semantic.visit_enter._store_key_distinct_values")
@patch("auto_ontology.semantic.visit_enter.clear_column_values")
@patch("auto_ontology.semantic.visit_enter.pii_tagged_column_ids")
@patch("auto_ontology.semantic.visit_enter.calculate_columns_profiling")
@patch("auto_ontology.semantic.visit_enter._resolve_connector")
@patch("auto_ontology.semantic.visit_enter.merge_column_attribute")
@patch("auto_ontology.semantic.visit_enter.upsert_table_term")
@patch("auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys")
@patch("auto_ontology.semantic.visit_enter.extract_term")
def test_process_table_samples_nothing_when_pii_tags_are_unreadable(
    mock_term: MagicMock,
    mock_fk_suggest: MagicMock,
    mock_upsert_term: MagicMock,
    mock_merge_col_attr: MagicMock,
    mock_resolve: MagicMock,
    mock_profiling: MagicMock,
    mock_pii_ids: MagicMock,
    mock_clear: MagicMock,
    mock_key_probe: MagicMock,
) -> None:
    from auto_ontology.semantic.models import PotentialFkResult, TableTermsResult

    mock_term.return_value = TableTermsResult(terms=[])
    mock_fk_suggest.return_value = PotentialFkResult(pk_column_names=["account_id"])
    mock_pii_ids.side_effect = RuntimeError("store down")

    table = {"id": "t1", "name": "users", "description": "", "schema_name": "public"}
    ctx = {
        "columns": [
            {
                "id": "c-acct",
                "name": "account_id",
                "data_type": "integer",
                "sample_values": "[1, 2]",
            },
        ],
        "fks": [],
    }

    process_table(table, ctx, domain_summary=None, database_name="db")

    mock_profiling.assert_not_called()
    mock_key_probe.assert_not_called()
    assert ctx["columns"][0]["sample_values"] is None
    mock_clear.assert_called_once_with("t1", ["account_id"])


@patch("auto_ontology.semantic.visit_enter.get_connectors")
@patch("auto_ontology.semantic.visit_enter.merge_column_attribute")
@patch("auto_ontology.semantic.visit_enter.upsert_table_term")
@patch("auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys")
@patch("auto_ontology.semantic.visit_enter.extract_term")
def test_row_sample_runs_even_with_the_setting_off(
    mock_term: MagicMock,
    mock_fk_suggest: MagicMock,
    mock_upsert_term: MagicMock,
    mock_merge_col_attr: MagicMock,
    mock_get_connectors: MagicMock,
) -> None:
    """``SELECT * ... LIMIT 1000`` is unconditional, end to end.

    Asserted against the real connector-resolution path (``get_connectors``)
    rather than a patched ``_resolve_connector``, and by recording every SQL
    string the connector is asked to run.
    """
    from auto_ontology.semantic.models import PotentialFkResult, TableTermsResult

    mock_fk_suggest.return_value = PotentialFkResult()
    mock_term.return_value = TableTermsResult(terms=[])

    executed: list[str] = []
    spy = MagicMock()
    spy.database_name = "db"
    spy.dialect = "spark"
    spy.qualify.side_effect = lambda s, t: f"`nvapp`.`{s}`.`{t}`"

    def _record(sql: str, *args: object, **kwargs: object) -> pd.DataFrame:
        executed.append(sql)
        return pd.DataFrame({"amount": [1, 2, 3]})

    spy.execute.side_effect = _record
    mock_get_connectors.return_value = [spy]

    table = {"id": "t1", "name": "orders", "description": "", "schema_name": "public"}
    ctx = {"columns": [{"name": "amount", "data_type": "numeric"}], "fks": []}

    process_table(
        table,
        ctx,
        domain_summary=None,
        database_name="db",
        probe_distinct_values=False,
        **_PROFILE_ALL,
    )

    assert executed == ["SELECT * FROM `nvapp`.`public`.`orders` LIMIT 1000"]


@patch("auto_ontology.semantic.visit_enter.calculate_columns_profiling")
@patch("auto_ontology.semantic.visit_enter._resolve_connector")
@patch("auto_ontology.semantic.visit_enter.merge_column_attribute")
@patch("auto_ontology.semantic.visit_enter.upsert_table_term")
@patch("auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys")
@patch("auto_ontology.semantic.visit_enter.extract_term")
def test_process_table_profiles_when_a_sampling_flag_is_on(
    mock_term: MagicMock,
    mock_fk_suggest: MagicMock,
    mock_upsert_term: MagicMock,
    mock_merge_col_attr: MagicMock,
    mock_resolve: MagicMock,
    mock_profiling: MagicMock,
) -> None:
    from auto_ontology.semantic.models import PotentialFkResult, TableTermsResult

    mock_fk_suggest.return_value = PotentialFkResult()
    mock_term.return_value = TableTermsResult(terms=[])
    mock_profiling.return_value = {}

    table = {"id": "t1", "name": "orders", "description": "", "schema_name": "public"}
    ctx = {"columns": [{"name": "amount", "data_type": "numeric"}], "fks": []}

    process_table(table, ctx, domain_summary=None, database_name="db", **_PROFILE_ALL)

    mock_profiling.assert_called_once()


@patch("auto_ontology.semantic.visit_enter.merge_column_attribute")
@patch("auto_ontology.semantic.visit_enter.upsert_table_term")
@patch("auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys")
@patch("auto_ontology.semantic.visit_enter.extract_term")
def test_process_table_skips_fk_columns(
    mock_term: MagicMock,
    mock_fk_suggest: MagicMock,
    mock_upsert_term: MagicMock,
    mock_merge_col_attr: MagicMock,
) -> None:
    from auto_ontology.semantic.models import (
        PotentialFkResult,
        TableTermsResult,
        TermProposal,
    )

    mock_fk_suggest.return_value = PotentialFkResult()
    mock_term.return_value = TableTermsResult(
        terms=[TermProposal(name="Order", description="", attributes=[])]
    )

    table = {"id": "t1", "name": "orders", "description": "", "schema_name": ""}
    ctx = {
        "columns": [{"name": "customer_id", "data_type": "integer"}],
        "fks": [
            {
                "source_column": "customer_id",
                "target_table": "customers",
                "target_table_id": "t2",
            }
        ],
    }

    process_table(table, ctx, domain_summary=None)

    mock_upsert_term.assert_not_called()


def test_process_table_marks_a_wide_llm_junction() -> None:
    from auto_ontology.semantic.models import PotentialFkResult

    table = {"id": "line", "name": "order_product", "schema_name": "public"}
    ctx = {
        "columns": [
            {"name": "order_id", "data_type": "integer"},
            {"name": "product_id", "data_type": "integer"},
            {"name": "quantity", "data_type": "integer"},
        ],
        "fks": [
            {"source_column": "order_id", "target_table": "orders"},
            {"source_column": "product_id", "target_table": "products"},
        ],
    }
    decision = PotentialFkResult(
        is_junction_table=True,
        junction_table_rationale="Relationship payload between orders and products.",
    )

    with (
        patch(
            "auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys",
            return_value=decision,
        ),
        patch(
            "auto_ontology.semantic.visit_enter.column_attribute_specs", return_value=[]
        ),
        patch("auto_ontology.semantic.visit_enter.mark_table_as_junction") as mock_mark,
    ):
        process_table(table, ctx, domain_summary=None, mark_junction_tables=True)

    mock_mark.assert_called_once_with("line")


@pytest.mark.parametrize("role", ["name", "declared", "model", "uuid"])
def test_name_hint_is_not_a_second_junction_role(role: str) -> None:
    from auto_ontology.semantic import fk_suggester, visit_enter
    from auto_ontology.semantic.models import FkAndPkResult, PotentialFkSuggestion

    table = {"id": "line", "name": "order_product", "schema_name": "public"}
    fks = [{"source_column": "order_id", "target_table": "orders"}]
    if role == "declared":
        fks.append({"source_column": "product_id", "target_table": "products"})
    ctx = {
        "columns": [
            {"name": "order_id", "data_type": "integer"},
            {
                "name": "product_id",
                "data_type": "uuid" if role == "uuid" else "integer",
            },
            {"name": "quantity", "data_type": "integer"},
        ],
        "fks": fks,
    }
    keyed = fk_suggester.build_key_table_index(
        [{"name": "product", "schema_name": "public", "pk": ["id"]}]
    )
    decision = FkAndPkResult(
        is_junction_table=True,
        fk_suggestions=[PotentialFkSuggestion(column_name="product_id")]
        if role == "model"
        else [],
    )
    with (
        patch.object(fk_suggester, "get_llm_client"),
        patch.object(
            fk_suggester, "invoke_with_structured_output", return_value=decision
        ),
        patch.object(visit_enter, "_resolve_connector", return_value=MagicMock()),
        patch.object(
            visit_enter,
            "calculate_columns_profiling",
            return_value={"product_id": {"is_unique": False}},
        ),
        patch.object(visit_enter, "set_not_useful_columns"),
        patch.object(visit_enter, "column_attribute_specs", return_value=[]) as specs,
        patch.object(visit_enter, "mark_table_as_junction") as mark,
    ):
        process_table(
            table,
            ctx,
            domain_summary=None,
            key_tables=keyed,
            probe_key_values=False,
            generate_descriptions=False,
        )

    assert specs.call_args.kwargs["suggested_fk_columns"] == {"order_id", "product_id"}
    assert mark.called is (role != "name")


def test_process_table_does_not_mark_a_junction_when_the_flag_is_off() -> None:
    from auto_ontology.semantic.models import PotentialFkResult

    table = {"id": "line", "name": "order_product", "schema_name": "public"}
    ctx = {
        "columns": [
            {"name": "order_id", "data_type": "integer"},
            {"name": "product_id", "data_type": "integer"},
            {"name": "quantity", "data_type": "integer"},
        ],
        "fks": [
            {"source_column": "order_id", "target_table": "orders"},
            {"source_column": "product_id", "target_table": "products"},
        ],
    }
    decision = PotentialFkResult(
        is_junction_table=True,
        junction_table_rationale="Relationship payload between orders and products.",
    )

    with (
        patch(
            "auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys",
            return_value=decision,
        ),
        patch(
            "auto_ontology.semantic.visit_enter.column_attribute_specs", return_value=[]
        ),
        patch("auto_ontology.semantic.visit_enter.mark_table_as_junction") as mock_mark,
    ):
        process_table(table, ctx, domain_summary=None, mark_junction_tables=False)

    mock_mark.assert_not_called()


@pytest.mark.parametrize("validation", [True, False])
def test_same_name_nomination_needs_fk_validation(validation: bool) -> None:
    from auto_ontology.semantic.models import PotentialFkResult

    table = {"id": "t1", "name": "sessions_v", "schema_name": "main"}
    ctx = {"columns": [{"name": "ZoneName", "data_type": "VARCHAR"}], "fks": []}

    with (
        patch(
            "auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys",
            return_value=PotentialFkResult(),
        ) as suggest,
        patch(
            "auto_ontology.semantic.visit_enter._resolve_connector",
            return_value=MagicMock(),
        ),
        patch(
            "auto_ontology.semantic.visit_enter.calculate_columns_profiling",
            return_value={},
        ),
        patch("auto_ontology.semantic.visit_enter.set_not_useful_columns"),
        patch(
            "auto_ontology.semantic.visit_enter.column_attribute_specs", return_value=[]
        ),
    ):
        process_table(
            table,
            ctx,
            domain_summary=None,
            probe_key_values=validation,
            generate_descriptions=False,
            same_name_keys={},
        )

    is_key = suggest.call_args.kwargs["is_same_name_key"]
    assert (is_key is not None) is validation


@pytest.mark.parametrize(("generate", "expected_calls"), [(True, 1), (False, 0)])
def test_process_table_writes_descriptions_only_when_the_flag_is_on(
    generate: bool, expected_calls: int
) -> None:
    from auto_ontology.semantic.models import PotentialFkResult

    table = {"id": "t1", "name": "orders", "schema_name": "public"}
    ctx = {"columns": [{"name": "amount", "data_type": "numeric"}], "fks": []}

    with (
        patch(
            "auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys",
            return_value=PotentialFkResult(),
        ),
        patch(
            "auto_ontology.semantic.visit_enter.column_attribute_specs", return_value=[]
        ),
        patch(
            "auto_ontology.semantic.visit_enter.fill_missing_column_descriptions"
        ) as mock_describe,
    ):
        process_table(table, ctx, domain_summary=None, generate_descriptions=generate)

    assert mock_describe.call_count == expected_calls


def test_process_table_describes_foreign_key_columns_with_their_reference() -> None:
    from auto_ontology.semantic.models import PotentialFkResult

    table = {"id": "t1", "name": "orders", "schema_name": "public"}
    ctx = {
        "columns": [
            {"name": "amount", "data_type": "numeric"},
            {"name": "ship_to_id", "data_type": "integer"},
        ],
        "fks": [
            {
                "source_column": "ship_to_id",
                "target_table": "customers",
                "target_column": "id",
            }
        ],
    }

    with (
        patch(
            "auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys",
            return_value=PotentialFkResult(),
        ),
        patch(
            "auto_ontology.semantic.visit_enter.column_attribute_specs", return_value=[]
        ),
        patch(
            "auto_ontology.semantic.visit_enter.fill_missing_column_descriptions"
        ) as mock_describe,
    ):
        process_table(table, ctx, domain_summary=None, generate_descriptions=True)

    described = [c["name"] for c in mock_describe.call_args.args[1]]
    assert described == ["amount", "ship_to_id"]
    assert mock_describe.call_args.kwargs["references"] == {
        "ship_to_id": "customers.id"
    }


@pytest.mark.parametrize(
    ("columns", "declared_fks"),
    [
        (
            [
                {"name": "left_id", "data_type": "integer"},
                {"name": "right_id", "data_type": "integer"},
            ],
            [
                {"source_column": "left_id", "target_table": "entities"},
                {"source_column": "right_id", "target_table": "entities"},
            ],
        ),
        (
            [
                {"name": "customer_id", "data_type": "integer"},
                {"name": "preference", "data_type": "text"},
                {"name": "updated_at", "data_type": "timestamp"},
            ],
            [{"source_column": "customer_id", "target_table": "customers"}],
        ),
    ],
)
def test_process_table_rejects_insufficient_structural_junction_evidence(
    columns: list[dict[str, str]],
    declared_fks: list[dict[str, str]],
) -> None:
    from auto_ontology.semantic.models import PotentialFkResult

    decision = PotentialFkResult(
        is_junction_table=True,
        junction_table_rationale="Intentionally over-positive LLM fixture.",
    )
    table = {"id": "candidate", "name": "candidate", "schema_name": "public"}
    ctx = {"columns": columns, "fks": declared_fks}

    with (
        patch(
            "auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys",
            return_value=decision,
        ),
        patch(
            "auto_ontology.semantic.visit_enter.column_attribute_specs", return_value=[]
        ),
        patch("auto_ontology.semantic.visit_enter.mark_table_as_junction") as mock_mark,
    ):
        process_table(table, ctx, domain_summary=None)

    mock_mark.assert_not_called()


def test_process_table_gives_not_useful_columns_no_attribute() -> None:
    from auto_ontology.semantic.models import PotentialFkResult

    table = {"id": "t1", "name": "orders", "schema_name": "public"}
    ctx = {
        "columns": [
            {"name": "amount", "data_type": "numeric", "description": "Total."},
            {"name": "junk", "data_type": "text", "description": "Not useful."},
        ],
        "fks": [],
    }
    decision = PotentialFkResult(not_useful_column_names=["junk"])

    with (
        patch(
            "auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys",
            return_value=decision,
        ),
        patch(
            "auto_ontology.semantic.visit_enter.column_attribute_specs", return_value=[]
        ) as mock_specs,
        patch("auto_ontology.semantic.visit_enter.set_not_useful_columns") as mock_set,
    ):
        process_table(table, ctx, domain_summary=None)

    mock_set.assert_called_once_with("t1", {"junk"})
    passed = [col["name"] for col in mock_specs.call_args.args[0]]
    assert passed == ["amount"]


def test_process_table_keeps_stored_flags_when_the_model_gave_no_answer() -> None:
    from auto_ontology.semantic.models import PotentialFkResult

    table = {"id": "t1", "name": "orders", "schema_name": "public"}
    ctx = {"columns": [{"name": "amount", "data_type": "numeric"}], "fks": []}

    with (
        patch(
            "auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys",
            return_value=PotentialFkResult(),
        ),
        patch(
            "auto_ontology.semantic.visit_enter.column_attribute_specs", return_value=[]
        ),
        patch("auto_ontology.semantic.visit_enter.set_not_useful_columns") as mock_set,
    ):
        process_table(table, ctx, domain_summary=None)

    mock_set.assert_not_called()


@patch("auto_ontology.semantic.visit_enter.merge_column_attribute")
@patch("auto_ontology.semantic.visit_enter.upsert_table_term")
@patch("auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys")
@patch("auto_ontology.semantic.visit_enter.extract_term")
def test_process_table_multiple_terms(
    mock_term: MagicMock,
    mock_fk_suggest: MagicMock,
    mock_upsert_term: MagicMock,
    mock_merge_col_attr: MagicMock,
) -> None:
    from auto_ontology.semantic.models import (
        PotentialFkResult,
        TableTermsResult,
        TermAttributeAssignment,
        TermProposal,
    )

    mock_fk_suggest.return_value = PotentialFkResult()
    mock_term.return_value = TableTermsResult(
        terms=[
            TermProposal(
                name="Order",
                description="Core order",
                attributes=[
                    TermAttributeAssignment(
                        source_column="amount", display_name="Total Amount"
                    )
                ],
            ),
            TermProposal(
                name="Audit Metadata",
                description="Audit fields",
                attributes=[
                    TermAttributeAssignment(
                        source_column="created_at", display_name="Created At"
                    )
                ],
            ),
        ]
    )

    table = {"id": "t1", "name": "orders", "description": "", "schema_name": "public"}
    ctx = {
        "columns": [
            {"name": "amount", "data_type": "numeric"},
            {"name": "created_at", "data_type": "timestamp"},
        ],
        "fks": [],
    }
    mock_upsert_term.side_effect = [
        ("term-1", "Order"),
        ("term-2", "Audit Metadata"),
    ]

    process_table(table, ctx, domain_summary=None)

    assert mock_upsert_term.call_count == 2
    assert mock_merge_col_attr.call_count == 2


# ----------------------------------------------------------------------
# Sample query cap and circuit breaker
# ----------------------------------------------------------------------


class _CappedConnector:
    """A connector whose execute() accepts a timeout, like Kyuubi's."""

    dialect = "spark"
    database_name = "nvdp"
    supports_statement_timeout = True

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, int | None]] = []

    def qualify(self, schema: str, table: str) -> str:
        return f"`{schema}`.`{table}`"

    def execute(self, sql: str, parameters=None, *, timeout_s: int | None = None):
        self.calls.append((sql, timeout_s))
        if self.error is not None:
            raise self.error
        return pd.DataFrame({"id": [1, 2]})


TABLE = {"id": "t1", "name": "elk_log", "schema_name": "raw"}
COLUMNS = [{"name": "id", "data_type": "bigint"}]


@pytest.fixture(autouse=True)
def _reset_breaker():
    reset_sampling_breaker(_CappedConnector.database_name)
    yield
    reset_sampling_breaker(_CappedConnector.database_name)


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_sample_query_is_capped_where_the_connector_supports_it(*_mocks) -> None:
    """A bounded sample is seconds on a healthy engine; 900s means it is not."""
    connector = _CappedConnector()

    _profile(TABLE, COLUMNS, connector)

    assert connector.calls[0][1] == _PROFILING_QUERY_TIMEOUT_SECONDS


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_connector_without_a_cap_is_called_unchanged(*_mocks) -> None:
    """Passing timeout_s to a connector that has no such parameter would fail."""
    connector = _mock_connector()
    connector.execute.return_value = pd.DataFrame({"id": [1, 2]})

    _profile(TABLE, COLUMNS, connector)

    assert connector.execute.call_args_list[0].kwargs == {}


def test_repeated_sample_timeouts_disable_sampling_for_the_run() -> None:
    """86 tables x a 120s timeout is three hours that produce nothing."""
    connector = _CappedConnector(TimeoutError("cancelled after 120s"))

    for _ in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES):
        assert _profile(TABLE, COLUMNS, connector) == {}

    assert _sampling_breaker.is_open(connector)


def test_a_sql_error_on_one_table_does_not_disable_sampling() -> None:
    """A table the engine refuses says nothing about the other 85."""
    connector = _CappedConnector(ValueError("Table or view not found: nope"))

    for _ in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES + 2):
        _profile(TABLE, COLUMNS, connector)

    assert not _sampling_breaker.is_open(connector)


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_one_success_clears_the_failure_streak(*_mocks) -> None:
    """Only *consecutive* failures mean the warehouse itself is gone."""
    failing = _CappedConnector(TimeoutError("cancelled"))
    healthy = _CappedConnector()

    _profile(TABLE, COLUMNS, failing)
    _profile(TABLE, COLUMNS, healthy)
    _profile(TABLE, COLUMNS, failing)
    _profile(TABLE, COLUMNS, failing)

    # Both connectors share a key (the database name), so the success in the
    # middle is what keeps the breaker closed here.
    assert not _sampling_breaker.is_open(failing)


@pytest.mark.parametrize(
    ("probe", "skipped"),
    [
        (lambda c: _profile(TABLE, COLUMNS, c), {}),
        (lambda c: probe_ascending_distinct_values(c, "raw", "elk_log", "id"), None),
        (lambda c: _distinct_values_if_low_cardinality(c, "t", "id", 5), None),
    ],
    ids=["profiling", "ascending", "low-cardinality"],
)
def test_a_row_limit_that_cannot_be_written_skips_without_the_breaker(
    probe: Any, skipped: Any
) -> None:
    """A query sqlglot cannot rewrite says nothing about the warehouse.

    The message quotes the SQL, so it can carry a connectivity phrase; the
    breaker must not see it either way.
    """
    connector = _CappedConnector()
    error = ValueError("Cannot add a oracle row limit: near 'connection refused'")
    with (
        patch("auto_ontology.semantic.visit_enter.with_row_limit", side_effect=error),
        patch.object(_sampling_breaker, "record_failure") as record_failure,
    ):
        assert probe(connector) == skipped

    record_failure.assert_not_called()
    assert connector.calls == []


class _LobConnector(_CappedConnector):
    unsampled_column_types = frozenset({"BLOB", "LONG RAW"})


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_large_object_columns_stay_out_of_the_sample(*_mocks: MagicMock) -> None:
    connector = _LobConnector()
    columns = [
        {"name": "id", "data_type": "NUMBER"},
        {"name": "photo", "data_type": "BLOB"},
        {"name": "scan", "data_type": "long raw"},
        {"name": "at", "data_type": "TIMESTAMP(6)"},
    ]

    _profile(TABLE, columns, connector)

    sql = connector.calls[0][0]
    assert sql.startswith("SELECT `id`, `at` FROM")
    assert "photo" not in sql and "scan" not in sql


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_an_opted_in_connector_never_samples_with_a_wildcard(
    *_mocks: MagicMock,
) -> None:
    # No catalog column is a LOB, but one added since ingestion would come
    # back with SELECT *, so the projection lists the catalog columns.
    connector = _LobConnector()

    _profile(TABLE, [{"name": "id", "data_type": "NUMBER"}], connector)

    assert connector.calls[0][0].startswith("SELECT `id` FROM")


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_table_of_only_large_objects_is_not_sampled(*_mocks: MagicMock) -> None:
    connector = _LobConnector()

    assert _profile(TABLE, [{"name": "photo", "data_type": "BLOB"}], connector) == {}
    assert connector.calls == []


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_connectors_without_unsampled_types_sample_every_column(
    *_mocks: MagicMock,
) -> None:
    connector = _CappedConnector()

    _profile(TABLE, [{"name": "photo", "data_type": "BLOB"}], connector)

    assert connector.calls[0][0].startswith("SELECT * FROM")


def test_resetting_one_database_leaves_another_run_alone() -> None:
    """Compilations for two datasources overlap; one must not re-arm the other."""
    dead = _CappedConnector(TimeoutError("cancelled"))

    for _ in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES):
        _profile(TABLE, COLUMNS, dead)
    assert _sampling_breaker.is_open(dead)

    reset_sampling_breaker("some_other_database")

    assert _sampling_breaker.is_open(dead), (
        "a run starting elsewhere must not hand this run back a dead warehouse"
    )


def test_distinct_probe_timeouts_preserve_row_sampling() -> None:
    """The probe is a full column scan; silent timeouts burn the cap per column."""
    connector = _CappedConnector(TimeoutError("cancelled"))
    for index in range(_MAX_PROBE_TIMEOUTS):
        assert (
            _distinct_values_if_low_cardinality(
                connector, "raw.elk_log", f"status{index}", 25
            )
            is None
        )
    assert not _sampling_breaker.is_open(connector)
    assert len(connector.calls) == _MAX_PROBE_TIMEOUTS


@patch("auto_ontology.semantic.visit_enter.calculate_columns_profiling")
@patch("auto_ontology.semantic.visit_enter._resolve_connector")
@patch("auto_ontology.semantic.visit_enter.merge_column_attribute")
@patch("auto_ontology.semantic.visit_enter.upsert_table_term")
@patch("auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys")
@patch("auto_ontology.semantic.visit_enter.extract_term")
def test_a_tripped_breaker_stops_process_table_sampling(
    mock_term: MagicMock,
    mock_fk_suggest: MagicMock,
    mock_upsert_term: MagicMock,
    mock_merge_col_attr: MagicMock,
    mock_resolve: MagicMock,
    mock_profiling: MagicMock,
) -> None:
    """Tripping the breaker is only worth anything if it saves the 120s."""
    from auto_ontology.semantic.models import PotentialFkResult, TableTermsResult

    mock_fk_suggest.return_value = PotentialFkResult()
    mock_term.return_value = TableTermsResult(terms=[])
    connector = _CappedConnector(TimeoutError("cancelled"))
    mock_resolve.return_value = connector

    for _ in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES):
        _sampling_breaker.record_failure(connector, TimeoutError("cancelled"))
    assert _sampling_breaker.is_open(connector)

    table = {"id": "t1", "name": "orders", "description": "", "schema_name": "public"}
    ctx = {"columns": [{"name": "amount", "data_type": "numeric"}], "fks": []}
    process_table(table, ctx, domain_summary=None, database_name="nvdp")

    mock_profiling.assert_not_called()


def test_the_breaker_key_matches_however_the_database_is_spelled() -> None:
    """_resolve_connector matches case-insensitively, so the key must too.

    A connector loaded from CONNECTION_STRINGS can spell its database
    differently from the catalog name the run compiles under; a key that
    disagreed with the reset would leave sampling off for every later run.
    """

    class _Shouty(_CappedConnector):
        database_name = "NVDP"

    dead = _Shouty(TimeoutError("cancelled"))
    for _ in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES):
        _sampling_breaker.record_failure(dead, TimeoutError("cancelled"))
    assert _sampling_breaker.is_open(dead)

    reset_sampling_breaker("nvdp")

    assert not _sampling_breaker.is_open(dead)


def test_key_value_probe_reads_the_lowest_distinct_values() -> None:
    connector = _mock_connector()
    connector.supports_statement_timeout = False
    connector.execute.return_value = pd.DataFrame({"id": [np.int64(3), np.int64(7)]})

    values = probe_ascending_distinct_values(connector, "raw", "orders", "Order Id")

    assert values == [3, 7]
    assert connector.execute.call_args.args[0] == (
        'SELECT DISTINCT "Order Id" FROM "raw"."orders" WHERE "Order Id" IS NOT NULL '
        'ORDER BY "Order Id" LIMIT 20'
    )


def test_row_sample_uses_the_dialect_row_limit() -> None:
    # Oracle has no LIMIT. Hard-coding it failed the sample, which the caller
    # treats as "no profile", so every table compiled without sample values.
    connector = _mock_connector("oracle")
    connector.supports_statement_timeout = False
    connector.execute.return_value = pd.DataFrame()
    table = {"id": "t1", "name": "ORDERS", "schema_name": "SALES"}

    calculate_columns_profiling(
        table,
        [{"name": "STATUS", "data_type": "VARCHAR2"}],
        connector,
        probe_distinct_values=False,
    )

    assert connector.execute.call_args_list[0][0][0] == (
        'SELECT * FROM "SALES"."ORDERS" FETCH FIRST 1000 ROWS ONLY'
    )


def test_distinct_probe_uses_the_dialect_row_limit() -> None:
    connector = _mock_connector("oracle")
    connector.supports_statement_timeout = False
    connector.execute.return_value = pd.DataFrame({"STATUS": ["open"]})

    _distinct_values_if_low_cardinality(connector, '"SALES"."ORDERS"', "STATUS", 25)

    assert connector.execute.call_args.args[0].endswith("FETCH FIRST 26 ROWS ONLY")


def test_key_value_probe_uses_the_dialect_row_limit() -> None:
    connector = _mock_connector("oracle")
    connector.supports_statement_timeout = False
    connector.execute.return_value = pd.DataFrame({"ID": [1]})

    probe_ascending_distinct_values(connector, "SALES", "ORDERS", "ID")

    assert connector.execute.call_args.args[0].endswith(
        'ORDER BY "ID" FETCH FIRST 20 ROWS ONLY'
    )


@pytest.mark.parametrize("empty", [pd.DataFrame(), pd.DataFrame({"id": []})])
def test_key_value_probe_of_a_column_with_no_values_returns_none_of_them(
    empty: pd.DataFrame,
) -> None:
    connector = _mock_connector()
    connector.supports_statement_timeout = False
    connector.execute.return_value = empty

    assert probe_ascending_distinct_values(connector, "raw", "orders", "id") == []
    assert not _sampling_breaker.is_open(connector)


def test_key_probe_timeouts_stop_only_optional_probes() -> None:
    connector = _CappedConnector(TimeoutError("cancelled"))

    for index in range(_MAX_PROBE_TIMEOUTS):
        assert (
            probe_ascending_distinct_values(connector, "raw", "t", f"id{index}") is None
        )

    assert not _sampling_breaker.is_open(connector)
    calls = len(connector.calls)
    assert probe_ascending_distinct_values(connector, "raw", "t", "id") is None
    assert len(connector.calls) == calls


def _process_keys_table(
    *, probe_key_values: bool = True
) -> tuple[MagicMock, MagicMock]:
    from auto_ontology.semantic.models import (
        PotentialFkResult,
        PotentialFkSuggestion,
        TableTermsResult,
    )

    table = {
        "id": "t1",
        "name": "orders",
        "description": "",
        "schema_name": "public",
        "pk": ["order_no"],
    }
    ctx = {
        "columns": [
            {"name": name, "data_type": "integer"}
            for name in ("order_no", "alt_id", "customer_id", "store_ref", "amount")
        ],
        "fks": [{"source_column": "customer_id", "target_table": "customers"}],
    }
    suggestions = PotentialFkResult(
        suggestions=[
            PotentialFkSuggestion(column_name="store_ref", rationale="store key")
        ],
        pk_column_names=["alt_id"],
    )
    with (
        patch(
            "auto_ontology.semantic.visit_enter._resolve_connector",
            return_value=_mock_connector(),
        ),
        patch(
            "auto_ontology.semantic.visit_enter.calculate_columns_profiling",
            return_value={},
        ),
        patch(
            "auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys",
            return_value=suggestions,
        ),
        patch(
            "auto_ontology.semantic.visit_enter.extract_term",
            return_value=TableTermsResult(terms=[]),
        ),
        patch("auto_ontology.semantic.visit_enter.upsert_table_term"),
        patch("auto_ontology.semantic.visit_enter.merge_column_attribute"),
        patch(
            "auto_ontology.semantic.visit_enter.probe_ascending_distinct_values",
            side_effect=lambda _c, _s, _t, column: [f"{column}-1"],
        ) as probe,
        patch(
            "auto_ontology.semantic.visit_enter.store_column_distinct_values"
        ) as store,
    ):
        process_table(
            table,
            ctx,
            domain_summary=None,
            database_name="db",
            probe_key_values=probe_key_values,
        )
    return probe, store


def test_process_table_probes_suspected_key_columns() -> None:
    probe, store = _process_keys_table()

    assert [c.args[3] for c in probe.call_args_list] == [
        "alt_id",
        "customer_id",
        "order_no",
        "store_ref",
    ]
    store.assert_called_once_with(
        "t1",
        {
            "alt_id": ["alt_id-1"],
            "customer_id": ["customer_id-1"],
            "order_no": ["order_no-1"],
            "store_ref": ["store_ref-1"],
        },
    )


def test_process_table_skips_key_probes_when_prevented() -> None:
    probe, store = _process_keys_table(probe_key_values=False)

    probe.assert_not_called()
    store.assert_not_called()


_PROFILE_STORES = (
    "store_column_sample_values",
    "store_column_uniqueness",
    "store_column_distinct_ratios",
    "store_column_date_formats",
)


def _profile_with(**switches: bool) -> tuple[Any, dict[str, MagicMock], MagicMock]:
    """Run the profiling over a small table with only the given switches on."""
    from contextlib import ExitStack

    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "status": ["open", "open", "closed", "open"],
            "created_at": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
        }
    )

    def _execute(sql: str) -> pd.DataFrame:
        match = re.search(r'SELECT DISTINCT "([^"]+)"', sql)
        if not match:
            return df
        col = match.group(1)
        return pd.DataFrame({col: df[col].dropna().unique().tolist()})

    connector = _mock_connector()
    connector.execute.side_effect = _execute
    table = {"id": "t1", "name": "orders", "schema_name": "public"}
    columns = [
        {"name": "id", "data_type": "integer"},
        {"name": "status", "data_type": "text"},
        {"name": "created_at", "data_type": "timestamp"},
    ]
    with ExitStack() as stack:
        stores = {
            name: stack.enter_context(
                patch(f"auto_ontology.semantic.visit_enter.{name}")
            )
            for name in _PROFILE_STORES
        }
        result = calculate_columns_profiling(
            table,
            columns,
            connector,
            **{"probe_distinct_values": False, **_PROFILE_NONE, **switches},
        )
    return result, stores, connector


def test_profiling_queries_nothing_when_every_switch_is_off() -> None:
    result, stores, connector = _profile_with()

    assert result == {}
    connector.execute.assert_not_called()
    assert not any(store.called for store in stores.values())


def test_data_profiling_alone_saves_uniqueness_only() -> None:
    result, stores, _ = _profile_with(profile_uniqueness=True)

    assert set(result["id"]) == {"is_unique"}
    assert result["id"]["is_unique"] is True
    assert stores["store_column_uniqueness"].called
    assert stores["store_column_distinct_ratios"].called
    assert not stores["store_column_sample_values"].called
    assert not stores["store_column_date_formats"].called


def test_sample_values_alone_save_sample_values_only() -> None:
    result, stores, _ = _profile_with(capture_sample_values=True)

    assert set(result["status"]) == {"sample_values"}
    assert "open" in result["status"]["sample_values"]
    assert stores["store_column_sample_values"].called
    assert not stores["store_column_uniqueness"].called
    assert not stores["store_column_distinct_ratios"].called
    assert not stores["store_column_date_formats"].called


def test_date_format_detection_alone_saves_formats_only() -> None:
    result, stores, _ = _profile_with(detect_date_formats=True)

    assert set(result["created_at"]) == {"format"}
    assert result["created_at"]["format"]
    stores["store_column_date_formats"].assert_called_once()
    assert not stores["store_column_sample_values"].called
    assert not stores["store_column_uniqueness"].called
    assert not stores["store_column_distinct_ratios"].called


def test_a_column_that_is_not_a_date_gets_no_format() -> None:
    result, _, _ = _profile_with(detect_date_formats=True)

    assert result["id"]["format"] is None


def test_the_distinct_probe_needs_sample_values_to_be_on() -> None:
    _, _, without = _profile_with(profile_uniqueness=True, probe_distinct_values=True)
    _, _, with_values = _profile_with(
        capture_sample_values=True, probe_distinct_values=True
    )

    def probes(connector: MagicMock) -> int:
        return sum(
            "SELECT DISTINCT" in call.args[0]
            for call in connector.execute.call_args_list
        )

    assert probes(without) == 0
    assert probes(with_values) >= 1


@patch("auto_ontology.semantic.visit_enter.calculate_columns_profiling")
@patch("auto_ontology.semantic.visit_enter._resolve_connector")
@patch("auto_ontology.semantic.visit_enter.merge_column_attribute")
@patch("auto_ontology.semantic.visit_enter.upsert_table_term")
@patch("auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys")
@patch("auto_ontology.semantic.visit_enter.extract_term")
def test_process_table_skips_the_sample_when_every_sampling_flag_is_off(
    mock_term: MagicMock,
    mock_fk_suggest: MagicMock,
    mock_upsert_term: MagicMock,
    mock_merge_col_attr: MagicMock,
    mock_resolve: MagicMock,
    mock_profiling: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from auto_ontology.semantic.models import PotentialFkResult, TableTermsResult

    mock_fk_suggest.return_value = PotentialFkResult()
    mock_term.return_value = TableTermsResult(terms=[])
    table = {"id": "t1", "name": "orders", "description": "", "schema_name": "public"}
    ctx = {"columns": [{"name": "amount", "data_type": "numeric"}], "fks": []}

    with caplog.at_level(logging.INFO, logger="auto_ontology.semantic.visit_enter"):
        process_table(
            table, ctx, domain_summary=None, database_name="db", **_PROFILE_NONE
        )

    mock_profiling.assert_not_called()
    assert "Skipping value sampling — data_profiling" in caplog.text


@pytest.mark.parametrize(
    "switch", ["profile_uniqueness", "capture_sample_values", "detect_date_formats"]
)
@patch("auto_ontology.semantic.visit_enter.calculate_columns_profiling")
@patch("auto_ontology.semantic.visit_enter._resolve_connector")
@patch("auto_ontology.semantic.visit_enter.merge_column_attribute")
@patch("auto_ontology.semantic.visit_enter.upsert_table_term")
@patch("auto_ontology.semantic.visit_enter.suggest_potential_foreign_keys")
@patch("auto_ontology.semantic.visit_enter.extract_term")
def test_any_one_sampling_flag_is_enough_to_run_the_sample(
    mock_term: MagicMock,
    mock_fk_suggest: MagicMock,
    mock_upsert_term: MagicMock,
    mock_merge_col_attr: MagicMock,
    mock_resolve: MagicMock,
    mock_profiling: MagicMock,
    switch: str,
) -> None:
    from auto_ontology.semantic.models import PotentialFkResult, TableTermsResult

    mock_fk_suggest.return_value = PotentialFkResult()
    mock_term.return_value = TableTermsResult(terms=[])
    mock_profiling.return_value = {}
    table = {"id": "t1", "name": "orders", "description": "", "schema_name": "public"}
    ctx = {"columns": [{"name": "amount", "data_type": "numeric"}], "fks": []}

    process_table(
        table,
        ctx,
        domain_summary=None,
        database_name="db",
        **{**_PROFILE_NONE, switch: True},
    )

    kwargs = mock_profiling.call_args.kwargs
    assert kwargs[switch] is True
    assert [k for k in _PROFILE_ALL if kwargs[k]] == [switch]


# ----------------------------------------------------------------------
# Sample-frame labels are mapped to catalog column names
# ----------------------------------------------------------------------

_VISIT_ENTER_LOGGER = "auto_ontology.semantic.visit_enter"


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _VISIT_ENTER_LOGGER and record.levelname == "WARNING"
    ]


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_lower_cased_labels_are_profiled_under_the_catalog_names(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
    store_distinct_ratios: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A driver that lower-cases result labels must not hide mixed-case columns.

    Everything profiling stores is matched on the catalog name, and the
    declared type is looked up by it, so a label in another case used to leave
    the column without a type, a DISTINCT probe, a date format or any stored
    value.
    """
    df = pd.DataFrame(
        {
            "orderid": [1, 2, 3, 4],
            "orderstatus": ["open", "open", "closed", "open"],
            "placedon": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
            "plain": [10, 10, 20, 20],
        }
    )

    def _fake_execute(sql: str) -> pd.DataFrame:
        match = re.search(r'SELECT DISTINCT "([^"]+)"', sql)
        if not match:
            return df
        # The probe's own result label is lower-cased too; it is read by
        # position, so that must not matter.
        return pd.DataFrame({match.group(1).lower(): ["open", "closed", "held"]})

    connector = _mock_connector()
    connector.execute.side_effect = _fake_execute

    table = {"id": "t1", "name": "Orders", "schema_name": "public"}
    columns = [
        {"name": "OrderId", "data_type": "integer"},
        {"name": "OrderStatus", "data_type": "text"},
        {"name": "PlacedOn", "data_type": "text"},
        {"name": "plain", "data_type": "integer"},
    ]

    with caplog.at_level("WARNING", logger=_VISIT_ENTER_LOGGER):
        result = _profile(table, columns, connector)

    assert _warnings(caplog) == []
    assert set(result) == {"OrderId", "OrderStatus", "PlacedOn", "plain"}
    assert result["OrderStatus"]["sample_values"] == ["open", "closed", "held"]
    assert result["PlacedOn"]["format"] == "YYYY-MM-DD"

    # The one probe names the column as the catalog does, not as the label.
    statements = [call.args[0] for call in connector.execute.call_args_list]
    assert statements[1:] == [
        'SELECT DISTINCT "OrderStatus" FROM "public"."Orders" '
        'WHERE "OrderStatus" IS NOT NULL LIMIT 26'
    ]

    mock_store_unique.assert_called_once_with(
        "t1",
        {"OrderId": True, "OrderStatus": False, "PlacedOn": True, "plain": False},
    )
    store_distinct_ratios.assert_called_once_with(
        "t1",
        {"OrderId": 1.0, "OrderStatus": 0.5, "PlacedOn": 1.0, "plain": 0.5},
    )
    mock_store_dates.assert_called_once_with("t1", {"PlacedOn": "YYYY-MM-DD"})
    mock_store_samples.assert_called_once_with(
        "t1",
        {
            "OrderId": [1, 2, 3, 4],
            "OrderStatus": ["open", "closed", "held"],
            "PlacedOn": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
            "plain": [10, 20],
        },
    )


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_json_keys_are_stored_under_the_catalog_name(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
) -> None:
    connector = _mock_connector()
    connector.execute.return_value = pd.DataFrame(
        {"payload": [{"Kind": "a"}, {"Kind": "b"}]}
    )
    table = {"id": "t1", "name": "events", "schema_name": "public"}
    columns = [{"name": "PayLoad", "data_type": "jsonb"}]

    result = _profile(table, columns, connector)

    assert result["PayLoad"]["sample_values"] == [{"Kind": "a"}, {"Kind": "b"}]
    mock_store_samples.assert_called_once_with(
        "t1", {"PayLoad": ["Kind [e.g. 'a', 'b']"]}
    )


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_an_exact_label_wins_over_a_case_folded_match(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Where the driver keeps case, each label is its own catalog column."""
    connector = _mock_connector()
    connector.execute.return_value = pd.DataFrame({"Region": [7, 7], "region": [1, 2]})
    table = {"id": "t1", "name": "sites", "schema_name": "public"}
    columns = [
        {"name": "Region", "data_type": "integer"},
        {"name": "region", "data_type": "integer"},
    ]

    with caplog.at_level("WARNING", logger=_VISIT_ENTER_LOGGER):
        result = _profile(table, columns, connector)

    assert _warnings(caplog) == []
    assert result["Region"]["sample_values"] == [7]
    assert result["region"]["sample_values"] == [1, 2]
    mock_store_unique.assert_called_once_with("t1", {"Region": False, "region": True})


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_an_exact_label_keeps_its_column_against_a_folded_rival(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    connector = _mock_connector()
    connector.execute.return_value = pd.DataFrame({"REGION": [7, 7], "region": [1, 2]})
    table = {"id": "t1", "name": "sites", "schema_name": "public"}
    columns = [{"name": "region", "data_type": "integer"}]

    with caplog.at_level("WARNING", logger=_VISIT_ENTER_LOGGER):
        result = _profile(table, columns, connector)

    assert set(result) == {"region"}
    assert result["region"]["sample_values"] == [1, 2]
    assert len(_warnings(caplog)) == 1
    assert "1 of 2" in _warnings(caplog)[0]


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_one_label_that_folds_to_two_catalog_columns_is_skipped(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
    store_distinct_ratios: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One label, two catalog columns it could be: nothing says which.

    Guessing would write one column's values onto the other, so neither is
    profiled; the rest of the table still is.
    """
    connector = _mock_connector()
    connector.execute.return_value = pd.DataFrame({"code": [1, 2], "other": [3, 4]})
    table = {"id": "t1", "name": "parts", "schema_name": "public"}
    columns = [
        {"name": "Code", "data_type": "integer"},
        {"name": "CODE", "data_type": "integer"},
        {"name": "Other", "data_type": "integer"},
    ]

    with caplog.at_level("WARNING", logger=_VISIT_ENTER_LOGGER):
        result = _profile(table, columns, connector)

    assert set(result) == {"Other"}
    assert len(_warnings(caplog)) == 1
    assert "[parts] 1 of 2" in _warnings(caplog)[0]
    mock_store_unique.assert_called_once_with("t1", {"Other": True})
    store_distinct_ratios.assert_called_once_with("t1", {"Other": 1.0})
    mock_store_samples.assert_called_once_with("t1", {"Other": [3, 4]})


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_label_without_a_catalog_column_is_skipped(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    connector = _mock_connector()
    connector.execute.return_value = pd.DataFrame({"known": [1, 2], "extra": [3, 4]})
    table = {"id": "t1", "name": "parts", "schema_name": "public"}
    columns = [{"name": "Known", "data_type": "integer"}]

    with caplog.at_level("WARNING", logger=_VISIT_ENTER_LOGGER):
        result = _profile(table, columns, connector)

    assert set(result) == {"Known"}
    assert len(_warnings(caplog)) == 1
    assert "[parts] 1 of 2" in _warnings(caplog)[0]
    mock_store_unique.assert_called_once_with("t1", {"Known": True})
    mock_store_samples.assert_called_once_with("t1", {"Known": [1, 2]})


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_two_labels_for_one_catalog_column_are_both_skipped(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    connector = _mock_connector()
    connector.execute.return_value = pd.DataFrame({"AMOUNT": [1, 2], "Amount": [3, 4]})
    table = {"id": "t1", "name": "parts", "schema_name": "public"}
    columns = [{"name": "amount", "data_type": "integer"}]

    with caplog.at_level("WARNING", logger=_VISIT_ENTER_LOGGER):
        result = _profile(table, columns, connector)

    assert result == {}
    assert len(_warnings(caplog)) == 1
    assert "[parts] 2 of 2" in _warnings(caplog)[0]
    mock_store_unique.assert_called_once_with("t1", {})
    mock_store_samples.assert_called_once_with("t1", {})


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_label_is_never_mapped_to_a_pii_column(
    mock_store_samples: MagicMock,
    mock_store_unique: MagicMock,
    mock_store_dates: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A shortened label must not reach a withheld PII column.

    A driver may keep only the text after the last dot, so the label of
    ``contact.email`` arrives as ``email``. That label folds to the PII column
    ``Email``, which the sample left out. It must stay unmapped: no DISTINCT
    probe on the PII column and nothing stored under it.
    """
    connector = _mock_connector()
    connector.execute.return_value = pd.DataFrame({"email": ["x", "x", "y", "x"]})
    table = {"id": "t1", "name": "contacts", "schema_name": "public"}
    columns = [
        {"name": "contact.email", "data_type": "text"},
        {"name": "Email", "data_type": "text"},
    ]

    with caplog.at_level("WARNING", logger=_VISIT_ENTER_LOGGER):
        result = _profile(table, columns, connector, pii_columns={"Email"})

    assert result == {}
    statements = [call.args[0] for call in connector.execute.call_args_list]
    assert len(statements) == 1
    assert "DISTINCT" not in statements[0]
    assert len(_warnings(caplog)) == 1
    assert "1 of 1" in _warnings(caplog)[0]
    mock_store_samples.assert_called_once_with("t1", {})


# ----------------------------------------------------------------------
# Columns that hold no value
# ----------------------------------------------------------------------

STOCK = {"id": "t1", "name": "stock", "schema_name": "raw"}


class _CountingConnector(_CappedConnector):
    """A capped connector that answers the row sample and the count statement.

    *non_null* gives the count of a column (0 when absent) and *n_rows* the row
    count; *count_error* is raised by the count statements. The result labels
    are not the aliases the statement asked for, as with a driver that renames
    them: the counts are read by position.
    """

    def __init__(
        self,
        sample: pd.DataFrame,
        *,
        non_null: dict[str, object] | None = None,
        n_rows: object = 5_000_000,
        count_error: Exception | None = None,
    ) -> None:
        super().__init__()
        self.sample = sample
        self.non_null = non_null or {}
        self.n_rows = n_rows
        self.count_error = count_error

    @property
    def counts(self) -> list[str]:
        return [sql for sql, _ in self.calls if sql.startswith("SELECT COUNT(*)")]

    def execute(self, sql: str, parameters=None, *, timeout_s: int | None = None):
        self.calls.append((sql, timeout_s))
        if sql.startswith("SELECT COUNT(*)"):
            if self.count_error is not None:
                raise self.count_error
            names = re.findall(r"COUNT\(`((?:[^`]|``)+)`\) AS ao_c\d+", sql)
            row = [self.n_rows, *[self.non_null.get(name, 0) for name in names]]
            labels = [f"_col{i}" for i in range(len(row))]
            return pd.DataFrame([row], columns=labels, dtype=object)
        if sql.startswith("SELECT DISTINCT"):
            return pd.DataFrame({"value": ["x", "y"]})
        return self.sample


def _typed(*names: str, data_type: str = "integer") -> list[dict[str, str]]:
    return [{"name": name, "data_type": data_type} for name in names]


def _full_sample(**columns: object) -> pd.DataFrame:
    """A sample of as many rows as its limit; each column repeats one value."""
    return pd.DataFrame(
        {name: [value] * _PROFILING_SAMPLE_LIMIT for name, value in columns.items()}
    )


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_only_columns_that_are_null_in_the_sample_are_counted(
    mock_store_samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    sample = pd.DataFrame(
        {
            "filled": [1] * 20,
            "rare": [None] * 19 + [7],
            "blank_a": [None] * 20,
            "empty_text": [""] * 20,
            "blank_b": [None] * 20,
        }
    )
    connector = _CountingConnector(sample, non_null={"blank_b": 3})
    columns = _typed("filled", "rare", "blank_a", "empty_text", "blank_b")

    result = _profile(STOCK, columns, connector)

    # One value in the sample is enough to leave a column out, and an empty
    # string is a value. The statement reads the table the sample read, quotes
    # the names like the probes do and runs under the same cap.
    assert connector.calls[1:] == [
        (
            "SELECT COUNT(*) AS ao_n_rows, COUNT(`blank_a`) AS ao_c0, "
            "COUNT(`blank_b`) AS ao_c1 FROM `raw`.`stock`",
            _PROFILING_QUERY_TIMEOUT_SECONDS,
        )
    ]
    # A column with a value somewhere in the table is not marked, and it is among
    # those that lose a mark left by an earlier compilation.
    store_empty_marks.assert_called_once_with(
        "t1", ["blank_a"], ["filled", "rare", "empty_text", "blank_b"]
    )
    # The mark is not a sample value, and the column still has its profile.
    assert "blank_a" not in mock_store_samples.call_args.args[1]
    assert set(result["blank_a"]) == {"sample_values", "is_unique", "format"}


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_lower_cased_labels_are_counted_and_marked_under_the_catalog_names(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    """A Databricks driver returns lower-cased labels for mixed-case columns.

    The count names the catalog column, and the mark is written to, and cleared
    from, the catalog name: a label would match no catalog row.
    """
    sample = pd.DataFrame(
        {
            "orderid": [1] * 20,
            "shippedat": [None] * 20,
            "returnedat": [None] * 20,
        }
    )
    connector = _CountingConnector(sample, non_null={"ReturnedAt": 2})
    connector.dialect = "databricks"
    columns = _typed("OrderId", "ShippedAt", "ReturnedAt")

    _profile(STOCK, columns, connector)

    assert connector.counts == [
        "SELECT COUNT(*) AS ao_n_rows, COUNT(`ShippedAt`) AS ao_c0, "
        "COUNT(`ReturnedAt`) AS ao_c1 FROM `raw`.`stock`"
    ]
    store_empty_marks.assert_called_once_with(
        "t1", ["ShippedAt"], ["OrderId", "ReturnedAt"]
    )


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_samples_and_marks_are_written_in_one_transaction(
    mock_store_samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
    no_database_transaction: MagicMock,
) -> None:
    """A failed marks write must roll the samples of the same compilation back.

    The two functions share the transaction only when both run inside one
    ``write_transaction`` block, which is what this records: the order of
    events, and the exception reaching the block so that it rolls back. The
    rollback itself is covered in ``dal/tests/test_column_properties.py``.
    """
    events: list[str] = []

    @contextmanager
    def recording_transaction():
        events.append("begin")
        try:
            yield
        except BaseException:
            events.append("rollback")
            raise
        events.append("commit")

    no_database_transaction.side_effect = recording_transaction
    mock_store_samples.side_effect = lambda *_: events.append("samples")

    def failing_marks(*_: Any) -> None:
        events.append("marks")
        raise RuntimeError("catalog write failed")

    store_empty_marks.side_effect = failing_marks
    sample = pd.DataFrame({"filled": [1] * 20, "blank": [None] * 20})
    connector = _CountingConnector(sample, non_null={})

    with pytest.raises(RuntimeError, match="catalog write failed"):
        _profile(STOCK, _typed("filled", "blank"), connector)

    assert events == ["begin", "samples", "marks", "rollback"]


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_confirmed_empty_column_is_not_probed_for_distinct_values(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    sample = pd.DataFrame(
        {"label": ["a", "a", "b"] * 20, "blank": [None] * 60, "rare": [None] * 60}
    )
    connector = _CountingConnector(sample, non_null={"rare": 2})
    columns = _typed("label", "blank", "rare", data_type="text")

    result = _profile(STOCK, columns, connector)

    # "blank" is settled by the count. "rare" holds values the sample missed,
    # which is the case the probe exists to catch.
    assert [sql for sql, _ in connector.calls[2:]] == [
        "SELECT DISTINCT `label` FROM `raw`.`stock` WHERE `label` IS NOT NULL LIMIT 26",
        "SELECT DISTINCT `rare` FROM `raw`.`stock` WHERE `rare` IS NOT NULL LIMIT 26",
    ]
    assert result["blank"]["sample_values"] == []
    assert result["rare"]["sample_values"] == ["x", "y"]
    store_empty_marks.assert_called_once_with("t1", ["blank"], ["label", "rare"])


@pytest.mark.parametrize("data_type", ["integer", "date", "text"])
@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_the_mark_does_not_depend_on_the_type_of_the_column(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    data_type: str,
    store_empty_marks: MagicMock,
) -> None:
    connector = _CountingConnector(_full_sample(filled=1, blank=None))

    _profile(STOCK, _typed("filled", "blank", data_type=data_type), connector)

    store_empty_marks.assert_called_once_with("t1", ["blank"], ["filled"])


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_short_sample_is_counted_too(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    """A sample that ends early shows nothing: a row cap can cut it."""
    sample = pd.DataFrame({"filled": [1, 2], "blank": [None, None], "cut": [None] * 2})
    connector = _CountingConnector(sample, n_rows=5_000, non_null={"cut": 2_000})

    _profile(STOCK, _typed("filled", "blank", "cut"), connector)

    assert len(connector.counts) == 1
    store_empty_marks.assert_called_once_with("t1", ["blank"], ["filled", "cut"])


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_column_of_nan_is_counted_and_the_count_decides(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    """NaN in the frame can be a value in the source, which NULL is not."""
    sample = pd.DataFrame({"filled": [1.5] * 5, "nan_only": [float("nan")] * 5})
    columns = _typed("filled", "nan_only", data_type="double")

    connector = _CountingConnector(sample, non_null={"nan_only": 5})
    _profile(STOCK, columns, connector)
    store_empty_marks.assert_called_once_with("t1", [], ["filled", "nan_only"])

    store_empty_marks.reset_mock()
    _profile(STOCK, columns, _CountingConnector(sample))
    store_empty_marks.assert_called_once_with("t1", ["nan_only"], ["filled"])


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_candidates_are_counted_in_batches(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    assert _EMPTY_COLUMN_COUNT_BATCH == 500
    names = [f"blank_{i:04d}" for i in range(2 * _EMPTY_COLUMN_COUNT_BATCH + 1)]
    sample = pd.DataFrame({"filled": [1] * 5, **dict.fromkeys(names)})
    connector = _CountingConnector(sample)

    _profile(STOCK, _typed("filled", *names), connector)

    counted = [re.findall(r"COUNT\(`([^`]+)`\)", sql) for sql in connector.counts]
    assert [len(batch) for batch in counted] == [500, 500, 1]
    # Every batch takes the next columns in sample order.
    assert [name for batch in counted for name in batch] == names
    store_empty_marks.assert_called_once_with("t1", names, ["filled"])


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_failed_count_marks_nothing_and_keeps_the_profile(
    _samples: MagicMock,
    mock_store_unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sample = pd.DataFrame({"filled": [1] * 5, "blank": [None] * 5})
    connector = _CountingConnector(sample, count_error=ValueError("no such column"))

    with caplog.at_level("WARNING", logger="auto_ontology.semantic.visit_enter"):
        result = _profile(STOCK, _typed("filled", "blank"), connector)

    assert set(result) == {"filled", "blank"}
    mock_store_unique.assert_called_once()
    # Not proven, so a mark from an earlier compilation does not survive.
    store_empty_marks.assert_called_once_with("t1", [], ["filled", "blank"])
    assert "counting the values of 1 all-null column(s) failed" in caplog.text
    # A SQL error says nothing about the warehouse.
    assert not _sampling_breaker.is_open(connector)


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_failed_batch_ends_the_counting_for_the_table(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    names = [f"blank_{i:04d}" for i in range(_EMPTY_COLUMN_COUNT_BATCH + 1)]
    sample = pd.DataFrame({"filled": [1] * 5, **dict.fromkeys(names)})
    connector = _CountingConnector(sample, count_error=TimeoutError("cancelled"))

    _profile(STOCK, _typed("filled", *names), connector)

    assert len(connector.counts) == 1
    store_empty_marks.assert_called_once_with("t1", [], ["filled", *names])


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_nothing_is_counted_while_the_sampling_breaker_is_open(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    connector = _CountingConnector(_full_sample(filled=1, blank=None))
    # The sample itself succeeds, then the breaker opens, as it does when
    # another table of the run gives out.
    original = connector.execute

    def _execute(sql: str, parameters=None, *, timeout_s: int | None = None):
        result = original(sql, parameters, timeout_s=timeout_s)
        for _ in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES):
            _sampling_breaker.record_failure(connector, TimeoutError("cancelled"))
        return result

    connector.execute = _execute  # type: ignore[method-assign]

    _profile(STOCK, _typed("filled", "blank"), connector)

    assert connector.counts == []
    # What was not proven is not kept from last time.
    store_empty_marks.assert_called_once_with("t1", [], ["filled", "blank"])


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_timed_out_count_counts_against_the_count_streak(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    connector = _CountingConnector(
        _full_sample(filled=1, blank=None), count_error=TimeoutError("cancelled")
    )
    with patch.object(_sampling_breaker, "record_failure") as record_failure:
        _profile(STOCK, _typed("filled", "blank"), connector)

    record_failure.assert_called_once()
    assert isinstance(record_failure.call_args.args[1], TimeoutError)
    assert record_failure.call_args.kwargs == {"counting": True}


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_counts_that_time_out_table_after_table_stop_the_counting_only(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    """Each table's bounded sample succeeds, which resets the sampling streak."""
    connector = _CountingConnector(
        _full_sample(filled=1, blank=None), count_error=TimeoutError("cancelled")
    )
    tables = _MAX_CONSECUTIVE_SAMPLE_FAILURES + 2

    for position in range(tables):
        _profile(
            {"id": f"t{position}", "name": f"stock_{position}", "schema_name": "raw"},
            _typed("filled", "blank"),
            connector,
        )

    assert len(connector.counts) == _MAX_CONSECUTIVE_SAMPLE_FAILURES
    assert _sampling_breaker.count_is_open(connector)
    assert not _sampling_breaker.is_open(connector)
    samples = [sql for sql, _ in connector.calls if sql.startswith("SELECT *")]
    assert len(samples) == tables
    # What was not counted is not kept from last time.
    store_empty_marks.assert_called_with(f"t{tables - 1}", [], ["filled", "blank"])


def test_failed_counts_never_open_the_sampling_breaker() -> None:
    """A count is an unbounded read; it must not shut off the bounded sample."""
    connector = _CountingConnector(_full_sample(blank=None))

    for _ in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES * 2):
        _sampling_breaker.record_failure(
            connector, TimeoutError("cancelled"), counting=True
        )

    assert _sampling_breaker.count_is_open(connector)
    assert not _sampling_breaker.is_open(connector)
    # The sampling streak did not move either: one more sample failure is the
    # first of its own.
    _sampling_breaker.record_failure(connector, TimeoutError("cancelled"))
    assert not _sampling_breaker.is_open(connector)


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_the_count_result_is_logged_only_when_the_counting_finished(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sample = _full_sample(filled=1, blank=None)
    done = _CountingConnector(sample, n_rows=10)
    failed = _CountingConnector(sample, count_error=TimeoutError("cancelled"))

    with caplog.at_level("INFO", logger="auto_ontology.semantic.visit_enter"):
        _profile(STOCK, _typed("filled", "blank"), failed)
        assert "confirmed empty" not in caplog.text
        _profile(STOCK, _typed("filled", "blank"), done)

    assert "[stock] 1 of 1 all-null column(s) confirmed empty" in caplog.text


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_count_that_succeeds_resets_the_count_streak(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    connector = _CountingConnector(_full_sample(filled=1, blank=None))
    outcomes = [TimeoutError("cancelled")] * (_MAX_CONSECUTIVE_SAMPLE_FAILURES - 1)
    outcomes += [None] + outcomes

    for position, error in enumerate(outcomes):
        connector.count_error = error
        _profile(
            {"id": f"t{position}", "name": f"stock_{position}", "schema_name": "raw"},
            _typed("filled", "blank"),
            connector,
        )

    assert len(connector.counts) == len(outcomes)
    assert not _sampling_breaker.count_is_open(connector)
    assert store_empty_marks.call_count == len(outcomes)


class _SecondBatchFailsConnector(_CountingConnector):
    """Answers the first count statement of every table and fails the next."""

    def execute(self, sql: str, parameters=None, *, timeout_s: int | None = None):
        if sql.startswith("SELECT COUNT(*)") and "blank_0000" not in sql:
            self.calls.append((sql, timeout_s))
            raise TimeoutError("cancelled")
        return super().execute(sql, parameters, timeout_s=timeout_s)


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_table_whose_later_batch_fails_counts_against_the_streak(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    """A first batch that succeeds does not undo the failure of the second."""
    names = [f"blank_{i:04d}" for i in range(_EMPTY_COLUMN_COUNT_BATCH + 1)]
    connector = _SecondBatchFailsConnector(
        pd.DataFrame({"filled": [1] * 5, **dict.fromkeys(names)})
    )

    for position in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES):
        _profile(
            {"id": f"t{position}", "name": f"stock_{position}", "schema_name": "raw"},
            _typed("filled", *names),
            connector,
        )

    assert len(connector.counts) == 2 * _MAX_CONSECUTIVE_SAMPLE_FAILURES
    assert _sampling_breaker.count_is_open(connector)
    assert not _sampling_breaker.is_open(connector)


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_stop_request_ends_the_counting_between_batches(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    names = [f"blank_{i:04d}" for i in range(2 * _EMPTY_COLUMN_COUNT_BATCH + 1)]
    connector = _CountingConnector(
        pd.DataFrame({"filled": [1] * 5, **dict.fromkeys(names)})
    )
    original = connector.execute

    def _execute(sql: str, parameters=None, *, timeout_s: int | None = None):
        result = original(sql, parameters, timeout_s=timeout_s)
        if sql.startswith("SELECT COUNT(*)"):
            request_cancel()
        return result

    connector.execute = _execute  # type: ignore[method-assign]
    try:
        _profile(STOCK, _typed("filled", *names), connector)
    finally:
        clear_cancel()

    assert len(connector.counts) == 1
    # The first batch was counted; the columns after it stay unproven.
    first = names[:_EMPTY_COLUMN_COUNT_BATCH]
    store_empty_marks.assert_called_once_with(
        "t1", first, ["filled", *names[_EMPTY_COLUMN_COUNT_BATCH:]]
    )
    # A stop is not a failure of the warehouse.
    assert not _sampling_breaker.count_is_open(connector)


@pytest.mark.parametrize(
    ("n_rows", "count"),
    [
        # No row was counted, so nothing was shown to be empty.
        (0, 0),
        (None, 0),
        ("n/a", 0),
        (float("nan"), 0),
        # A count that does not read as a whole number proves nothing.
        (5_000_000, None),
        (5_000_000, "n/a"),
        (5_000_000, float("nan")),
        (5_000_000, 0.5),
        (5_000_000, True),
        (5_000_000, -1),
    ],
)
@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_zero_row_count_or_an_unreadable_number_gives_no_mark(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    n_rows: object,
    count: object,
    store_empty_marks: MagicMock,
) -> None:
    connector = _CountingConnector(
        _full_sample(filled=1, blank=None), n_rows=n_rows, non_null={"blank": count}
    )

    _profile(STOCK, _typed("filled", "blank"), connector)

    assert len(connector.counts) == 1
    store_empty_marks.assert_called_once_with("t1", [], ["filled", "blank"])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (0, 0),
        (12, 12),
        (np.int64(12), 12),
        (Decimal("12"), 12),
        (12.0, 12),
        (None, None),
        (True, None),
        (-1, None),
        (0.5, None),
        (float("nan"), None),
        (float("inf"), None),
        ("12", None),
        (pd.NA, None),
    ],
)
def test_read_count_accepts_only_whole_non_negative_numbers(
    raw: object, expected: int | None
) -> None:
    assert _read_count(raw) == expected


@pytest.mark.parametrize("zero", [0, np.int64(0), Decimal("0"), 0.0])
@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_zero_count_is_read_in_whatever_type_the_driver_returns(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    zero: object,
    store_empty_marks: MagicMock,
) -> None:
    connector = _CountingConnector(
        _full_sample(filled=1, blank=None),
        n_rows=Decimal("5000000"),
        non_null={"blank": zero},
    )

    _profile(STOCK, _typed("filled", "blank"), connector)

    store_empty_marks.assert_called_once_with("t1", ["blank"], ["filled"])


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_the_count_is_part_of_the_distinct_value_probing_switch(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    connector = _CountingConnector(_full_sample(filled=1, blank=None))

    _profile(STOCK, _typed("filled", "blank"), connector, probe_distinct_values=False)

    # No unbounded read, and what was not proven is not kept from last time.
    assert connector.counts == []
    store_empty_marks.assert_called_once_with("t1", [], ["filled", "blank"])


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_nothing_is_counted_or_marked_when_sample_values_are_off(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    connector = _CountingConnector(_full_sample(filled=1, blank=None))

    _profile(STOCK, _typed("filled", "blank"), connector, capture_sample_values=False)

    assert connector.counts == []
    store_empty_marks.assert_not_called()


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_table_without_an_all_null_column_issues_no_count(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    connector = _CountingConnector(_full_sample(filled=1, other=2))

    _profile(STOCK, _typed("filled", "other"), connector)

    assert [sql for sql, _ in connector.calls] == [
        "SELECT * FROM `raw`.`stock` LIMIT 1000"
    ]
    # Still the clean-up: a column that has values now drops an old mark.
    store_empty_marks.assert_called_once_with("t1", [], ["filled", "other"])


@pytest.mark.parametrize("error", [None, TimeoutError("cancelled"), ValueError("x")])
def test_a_table_that_was_not_sampled_keeps_its_marks(
    error: Exception | None, store_empty_marks: MagicMock
) -> None:
    """A failed sample, or one without a row, says nothing about any column."""
    if error is None:
        connector = _CountingConnector(pd.DataFrame({"filled": [], "blank": []}))
    else:
        connector = _CappedConnector(error)

    assert _profile(STOCK, _typed("filled", "blank"), connector) == {}

    assert len(connector.calls) == 1
    store_empty_marks.assert_not_called()


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_the_count_quotes_names_the_way_the_dialect_does(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_empty_marks: MagicMock,
) -> None:
    sample = _full_sample(**{"partno": 1, "binlabel": None, 'shelf "a" code': None})
    statements: list[str] = []

    def _fake_execute(sql: str) -> pd.DataFrame:
        statements.append(sql)
        if sql.startswith("SELECT COUNT(*)"):
            return pd.DataFrame([[42_000, 0, 0]])
        return sample

    connector = _mock_connector()
    connector.execute.side_effect = _fake_execute
    table = {"id": "t1", "name": "Parts", "schema_name": "public"}

    _profile(table, _typed("partno", "binlabel", 'shelf "a" code'), connector)

    assert statements[1:] == [
        'SELECT COUNT(*) AS ao_n_rows, COUNT("binlabel") AS ao_c0, '
        'COUNT("shelf ""a"" code") AS ao_c1 FROM "public"."Parts"'
    ]
    store_empty_marks.assert_called_once_with(
        "t1", ["binlabel", 'shelf "a" code'], ["partno"]
    )


# ----------------------------------------------------------------------
# Uniqueness checked over the whole table
# ----------------------------------------------------------------------


class _UniquenessConnector(_CappedConnector):
    """A capped connector that answers the row sample and the uniqueness check.

    *table_counts* maps a column to its ``(non_null, distinct)`` counts over the
    whole table; *check_error* is raised by the check. The result labels are not
    the aliases the statement asked for, as with a driver that renames them.
    """

    def __init__(
        self,
        sample: pd.DataFrame,
        *,
        table_counts: dict[str, tuple[object, object]] | None = None,
        check_error: Exception | None = None,
    ) -> None:
        super().__init__()
        self.sample = sample
        self.table_counts = table_counts or {}
        self.check_error = check_error

    @property
    def checks(self) -> list[str]:
        return [sql for sql, _ in self.calls if "COUNT(DISTINCT" in sql]

    def execute(
        self,
        sql: str,
        parameters: dict[str, Any] | None = None,
        *,
        timeout_s: int | None = None,
    ) -> pd.DataFrame:
        self.calls.append((sql, timeout_s))
        if "COUNT(DISTINCT" in sql:
            if self.check_error is not None:
                raise self.check_error
            names = re.findall(r"COUNT\(DISTINCT `((?:[^`]|``)+)`\)", sql)
            row = [count for name in names for count in self.table_counts[name]]
            row.append(max((n for n in row[::2] if isinstance(n, int)), default=0))
            labels = [f"_col{i}" for i in range(len(row))]
            return pd.DataFrame([row], columns=labels, dtype=object)
        return self.sample


@pytest.mark.parametrize(
    ("non_null", "distinct", "expected"),
    [(4, 4, True), (3, 3, True), (3, 2, False), (0, 0, None)],
)
def test_same_name_key_checks_uniqueness_among_non_null_values(
    non_null: int, distinct: int, expected: bool | None
) -> None:
    from auto_ontology.semantic.visit_enter import _holds_each_value_once

    connector = _mock_connector()
    connector.execute.return_value = pd.DataFrame([[non_null, distinct, 4]])
    assert _holds_each_value_once(connector, "public", "stock", "item") is expected


def _ids_then(**columns: list[object]) -> pd.DataFrame:
    """A full sample: ``product_id`` distinct in every row, plus *columns*."""
    return pd.DataFrame({"product_id": list(range(_PROFILING_SAMPLE_LIMIT)), **columns})


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_column_unique_in_the_first_rows_but_repeated_later_is_not_unique(
    _samples: MagicMock,
    mock_store_unique: MagicMock,
    _dates: MagicMock,
    store_distinct_ratios: MagicMock,
) -> None:
    # The OntologyBench case: 5,298 rows hold only 1,862 product ids, but the
    # first 1,000 rows repeat none of them.
    connector = _UniquenessConnector(
        _ids_then(), table_counts={"product_id": (5298, 1862)}
    )

    result = _profile(TABLE, _typed("product_id"), connector)

    assert result["product_id"]["is_unique"] is False
    mock_store_unique.assert_called_once_with("t1", {"product_id": False})
    store_distinct_ratios.assert_called_once_with(
        "t1", {"product_id": pytest.approx(1862 / 5298)}
    )


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_column_unique_over_the_whole_table_stays_unique(
    _samples: MagicMock,
    mock_store_unique: MagicMock,
    _dates: MagicMock,
    store_distinct_ratios: MagicMock,
) -> None:
    connector = _UniquenessConnector(
        _ids_then(), table_counts={"product_id": (5298, 5298)}
    )

    result = _profile(TABLE, _typed("product_id"), connector)

    assert result["product_id"]["is_unique"] is True
    mock_store_unique.assert_called_once_with("t1", {"product_id": True})
    store_distinct_ratios.assert_called_once_with("t1", {"product_id": 1.0})


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_only_the_sample_unique_candidates_are_checked_in_one_statement(
    *_mocks: MagicMock,
) -> None:
    sample = _ids_then(
        order_id=[i + 10_000 for i in range(_PROFILING_SAMPLE_LIMIT)],
        status=["open", "closed"] * (_PROFILING_SAMPLE_LIMIT // 2),
        payload=[f"p{i}" for i in range(_PROFILING_SAMPLE_LIMIT)],
    )
    connector = _UniquenessConnector(
        sample,
        table_counts={"product_id": (5298, 1862), "order_id": (5298, 5298)},
    )
    columns = [
        *_typed("product_id", "order_id"),
        {"name": "status", "data_type": "text"},
        {"name": "payload", "data_type": "jsonb"},
    ]

    result = _profile(TABLE, columns, connector)

    assert connector.checks == [
        "SELECT COUNT(`product_id`) AS ao_n0, COUNT(DISTINCT `product_id`) AS ao_d0, "
        "COUNT(`order_id`) AS ao_n1, COUNT(DISTINCT `order_id`) AS ao_d1, COUNT(*) AS ao_rows "
        "FROM `raw`.`elk_log`"
    ]
    assert {name: profile["is_unique"] for name, profile in result.items()} == {
        "product_id": False,
        "order_id": True,
        "status": False,
        # Not checked: one json column would fail the whole statement.
        "payload": True,
    }


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_sample_shorter_than_the_limit_is_the_whole_table_and_is_not_rechecked(
    *_mocks: MagicMock,
) -> None:
    connector = _UniquenessConnector(pd.DataFrame({"product_id": list(range(40))}))

    result = _profile(TABLE, _typed("product_id"), connector)

    assert connector.checks == []
    assert result["product_id"]["is_unique"] is True


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_failed_check_keeps_the_sample_verdict(
    _samples: MagicMock,
    mock_store_unique: MagicMock,
    _dates: MagicMock,
    store_distinct_ratios: MagicMock,
) -> None:
    connector = _UniquenessConnector(
        _ids_then(), check_error=TimeoutError("statement timed out")
    )

    result = _profile(TABLE, _typed("product_id"), connector)

    assert len(connector.checks) == 1
    assert result["product_id"]["is_unique"] is True
    mock_store_unique.assert_called_once_with("t1", {"product_id": True})
    store_distinct_ratios.assert_called_once_with("t1", {"product_id": 1.0})


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_the_distinct_probing_switch_turns_the_check_off(
    *_mocks: MagicMock,
) -> None:
    connector = _UniquenessConnector(
        _ids_then(), table_counts={"product_id": (5298, 1862)}
    )

    result = _profile(
        TABLE, _typed("product_id"), connector, probe_distinct_values=False
    )

    assert connector.checks == []
    assert result["product_id"]["is_unique"] is True


def test_check_timeouts_trip_their_own_streak_whatever_else_succeeds() -> None:
    connector = _CappedConnector()
    timeout = TimeoutError("statement timed out")

    for _ in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES):
        _sampling_breaker.record_failure(connector, timeout, uniqueness=True)
        # A sample and an empty-column count that succeed in between must not
        # clear the check's streak.
        _sampling_breaker.record_success(connector)
        _sampling_breaker.record_count_success(connector)

    assert _sampling_breaker.uniqueness_is_open(connector)
    assert not _sampling_breaker.is_open(connector)
    assert not _sampling_breaker.count_is_open(connector)


_TIERS = ["Low", "Medium", "Medium2", "High", "Highest", "Highest2", "Highest3"]


@pytest.mark.parametrize(
    "skip", ["declared", "single", "disabled", "pii", "decimal", "timestamp", "prose"]
)
@patch("auto_ontology.semantic.visit_enter.store_profiled_key")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
def test_no_composite_probe_without_an_eligible_pair(
    _unique: MagicMock, store_key: MagicMock, skip: str
) -> None:
    table = {**TABLE, "pk": ["item"] if skip == "declared" else []}
    columns = _typed("item", "site")
    if skip in ("decimal", "timestamp"):
        columns[1]["data_type"] = skip
    sample = pd.DataFrame(
        {
            "item": [1, 2, 3, 4] if skip == "single" else [1, 1, 2, 2],
            "site": ["x" * 50, "y" * 50] * 2 if skip == "prose" else [1, 2, 1, 2],
        }
    )
    connector = _mock_connector()
    connector.execute.return_value = sample
    _profile(
        table,
        columns,
        connector,
        probe_distinct_values=skip != "disabled",
        pii_columns={"site"} if skip == "pii" else set(),
        capture_sample_values=False,
        detect_date_formats=False,
    )
    assert connector.execute.call_count == 1
    store_key.assert_not_called()


@pytest.mark.parametrize(
    ("data_type", "checks", "expect_pair"),
    [
        ("jsonb", [], True),
        ("decimal", [TimeoutError("statement timed out")], True),
        ("decimal", [pd.DataFrame([[5, 5, 5]])], False),
    ],
    ids=["not-countable", "timeout", "confirmed-single"],
)
@patch("auto_ontology.semantic.visit_enter.store_profiled_key")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
def test_only_a_verified_single_key_suppresses_pairs_on_a_partial_sample(
    _unique: MagicMock,
    store_key: MagicMock,
    data_type: str,
    checks: list[Any],
    expect_pair: bool,
) -> None:
    sample = pd.DataFrame(
        {"item": [1, 1, 2, 2], "site": [1, 2, 1, 2], "value": [1.5, 2.5, 3.5, 4.5]}
    )
    connector = _mock_connector()
    connector.result_row_cap = len(sample)
    connector.execute.side_effect = [sample, *checks, pd.DataFrame([[5, 5]])]
    result = _profile(
        STOCK,
        _typed("item", "site") + _typed("value", data_type=data_type),
        connector,
        pii_columns=set(),
        capture_sample_values=False,
        detect_date_formats=False,
    )
    assert result["value"]["is_unique"] is True
    if expect_pair:
        store_key.assert_called_once_with("t1", ["item", "site"], refresh_id="refresh")
    else:
        store_key.assert_not_called()
        assert connector.execute.call_count == 2


@patch("auto_ontology.semantic.visit_enter.store_profiled_key")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
def test_three_columns_are_needed_to_identify_a_row(
    _unique: MagicMock, store_key: MagicMock
) -> None:
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as db:
        db.execute(
            "CREATE TABLE stock AS SELECT a.i AS item, b.i AS site, c.i AS bin "
            "FROM range(3) a(i), range(2) b(i), range(2) c(i)"
        )
        connector = _mock_connector("duckdb")
        connector.execute.side_effect = lambda sql: db.execute(sql).df()
        _profile(
            {"name": "stock", "id": "s"},
            _typed("item", "site", "bin"),
            connector,
            pii_columns=set(),
            capture_sample_values=False,
            detect_date_formats=False,
        )
    store_key.assert_called_once_with(
        "s", ["item", "site", "bin"], refresh_id="refresh"
    )
    assert connector.execute.call_count == 2


def test_sample_unique_pairs_can_still_need_a_third_column() -> None:
    from auto_ontology.semantic.visit_enter import _confirmed_composite_key

    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as db:
        db.execute(
            "CREATE TABLE stock AS SELECT a.i AS item, b.i AS site, c.i AS bin "
            "FROM range(2) a(i), range(2) b(i), range(2) c(i)"
        )
        connector = _mock_connector("duckdb")
        connector.execute.side_effect = lambda sql: db.execute(sql).df()
        # The four even-parity rows make every pair look unique.
        sample = {"item": list("0011"), "site": list("0101"), "bin": list("0110")}
        assert _confirmed_composite_key(connector, "stock", sample) == [
            "item",
            "site",
            "bin",
        ]
        assert connector.execute.call_count == 3


@patch("auto_ontology.semantic.visit_enter.store_profiled_key")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
def test_a_null_beyond_the_sample_disqualifies_a_single_key_and_anchor(
    unique: MagicMock, store_key: MagicMock
) -> None:
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as db:
        db.execute(
            "CREATE TABLE stock AS SELECT i AS serial_no, i AS item, i % 2 AS site "
            "FROM range(1000) t(i) UNION ALL SELECT NULL, 0, 1"
        )
        connector = _mock_connector("duckdb")
        connector.execute.side_effect = lambda sql: db.execute(sql).df()
        _profile(
            {"name": "stock", "id": "s"},
            _typed("serial_no", "item", "site"),
            connector,
            pii_columns=set(),
            capture_sample_values=False,
            detect_date_formats=False,
        )
    assert unique.call_args.args[1]["serial_no"] is True
    store_key.assert_called_once_with("s", ["item", "site"], refresh_id="refresh")
    assert connector.execute.call_count == 3


def test_oracle_key_probe_keeps_each_count_in_its_own_select() -> None:
    from auto_ontology.semantic.visit_enter import _confirmed_composite_key

    connector = _mock_connector("oracle")
    connector.execute.return_value = pd.DataFrame([[4, 4]])
    sample = {"item": list("aabb"), "site": list("xyxy")}
    assert _confirmed_composite_key(connector, "stock", sample) == ["item", "site"]
    sql = connector.execute.call_args.args[0]
    assert "CROSS JOIN" in sql
    assert "COUNT(*) AS ao_n FROM stock" in sql
    assert "COUNT(*) AS ao_d FROM (SELECT DISTINCT" in sql


def test_a_sample_only_pair_gives_way_to_the_next_verified_pair() -> None:
    from auto_ontology.semantic.visit_enter import _confirmed_composite_key

    connector = _mock_connector()
    connector.execute.side_effect = [pd.DataFrame([[8, 6]]), pd.DataFrame([[8, 8]])]
    sample = {
        "item": ["a", "a", "b", "b"],
        "zone": ["1", "2", "1", "2"],
        "region": ["w", "e", "w", "e"],
    }
    assert _confirmed_composite_key(connector, "stock", sample) == ["item", "region"]
    assert connector.execute.call_count == 2


def test_a_composite_probe_timeout_uses_the_uniqueness_breaker() -> None:
    from auto_ontology.semantic.visit_enter import _confirmed_composite_key

    connector = _CappedConnector(TimeoutError("statement timed out"))
    sample = {"item": ["a", "a", "b", "b"], "site": ["1", "2", "1", "2"]}
    for _ in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES + 1):
        assert _confirmed_composite_key(connector, "stock", sample) is None
    assert len(connector.calls) == _MAX_CONSECUTIVE_SAMPLE_FAILURES
    assert all(
        timeout == _PROFILING_QUERY_TIMEOUT_SECONDS for _, timeout in connector.calls
    )
    assert _sampling_breaker.uniqueness_is_open(connector)
    assert not _sampling_breaker.is_open(connector)


def _tier_connector(sample: pd.DataFrame, table_values: list[str] | None) -> MagicMock:
    """Answers the row sample, and the DISTINCT probe with *table_values*.

    ``None`` stands for a column past the probe's cap.
    """
    connector = _mock_connector()

    def _execute(sql: str) -> pd.DataFrame:
        if sql.startswith("SELECT DISTINCT"):
            values = table_values if table_values is not None else _TIERS * 4
            return pd.DataFrame({"tier": values[:26]})
        return sample

    connector.execute.side_effect = _execute
    return connector


_TIER_TABLE = {"id": "t1", "name": "queue", "schema_name": "public"}
_TIER_COLUMNS = [{"name": "tier", "data_type": "text"}]


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_category_the_sample_holds_no_row_of_gets_every_value(
    mock_store_samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_samples_complete: MagicMock,
) -> None:
    # A full sample of one day: 6 tiers, no 'Medium'. Before, 5 or more
    # sampled values skipped the probe and the top 5 were all that was stored.
    seen = [t for t in _TIERS if t != "Medium"]
    sample = pd.DataFrame({"tier": (seen * 200)[:_PROFILING_SAMPLE_LIMIT]})
    connector = _tier_connector(sample, _TIERS)

    _profile(_TIER_TABLE, _TIER_COLUMNS, connector)

    stored = mock_store_samples.call_args[0][1]
    assert sorted(stored["tier"]) == sorted(_TIERS)
    store_samples_complete.assert_called_once_with("t1", {"tier": True})


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_column_past_the_probe_cap_is_stored_as_examples(
    mock_store_samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_samples_complete: MagicMock,
) -> None:
    sample = pd.DataFrame({"tier": (_TIERS * 200)[:_PROFILING_SAMPLE_LIMIT]})
    connector = _tier_connector(sample, None)

    _profile(_TIER_TABLE, _TIER_COLUMNS, connector)

    assert len(mock_store_samples.call_args[0][1]["tier"]) == 5
    store_samples_complete.assert_called_once_with("t1", {"tier": False})


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_sample_of_the_whole_table_holds_every_value_without_a_probe(
    mock_store_samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_samples_complete: MagicMock,
) -> None:
    # 21 rows is the whole table, so with the probe off its 7 values are all.
    sample = pd.DataFrame({"tier": _TIERS * 3})
    connector = _tier_connector(sample, _TIERS)

    _profile(_TIER_TABLE, _TIER_COLUMNS, connector, probe_distinct_values=False)

    assert connector.execute.call_count == 1
    assert sorted(mock_store_samples.call_args[0][1]["tier"]) == sorted(_TIERS)
    store_samples_complete.assert_called_once_with("t1", {"tier": True})


def _sql_connector(dialect: str, answer: pd.DataFrame | None = None) -> MagicMock:
    connector = _mock_connector(dialect)
    connector.execute.return_value = answer
    return connector


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        ("snowflake", 'SELECT * FROM "public"."events" SAMPLE (1000 ROWS)'),
        (
            "duckdb",
            'SELECT * FROM "public"."events" USING SAMPLE reservoir(1000 ROWS) '
            "REPEATABLE (7)",
        ),
    ],
)
def test_engines_that_sample_a_number_of_rows_need_no_row_count(
    dialect: str, sql: str
) -> None:
    connector = _sql_connector(dialect)

    assert _random_sample_sql(connector, "*", '"public"."events"') == (sql, False)
    connector.execute.assert_not_called()


@pytest.mark.parametrize(
    ("dialect", "clause"),
    [
        ("databricks", "TABLESAMPLE (0.2 PERCENT) REPEATABLE (7) ORDER BY rand(7)"),
        ("spark", "TABLESAMPLE (0.2 PERCENT) REPEATABLE (7) ORDER BY rand(7)"),
        ("trino", "TABLESAMPLE BERNOULLI (0.2) ORDER BY random()"),
    ],
)
def test_engines_that_sample_a_share_size_it_from_the_row_count(
    dialect: str, clause: str
) -> None:
    connector = _sql_connector(dialect, pd.DataFrame({"n": [1_000_000]}))

    sql, share = _random_sample_sql(connector, "*", "t")

    assert sql == f"SELECT * FROM t {clause} LIMIT 1000"
    assert share is True
    assert connector.execute.call_args[0][0] == "SELECT COUNT(*) AS ao_rows FROM t"


def test_postgres_sizes_the_share_from_the_planner_estimate() -> None:
    connector = _sql_connector("postgres", pd.DataFrame({"n": [500_000]}))

    sql, _ = _random_sample_sql(connector, "*", '"public"."events"')

    assert sql == (
        'SELECT * FROM "public"."events" TABLESAMPLE SYSTEM (4) REPEATABLE (7) '
        "ORDER BY md5(tableoid::text || ctid::text) LIMIT 1000"
    )
    (estimate,) = [c[0][0] for c in connector.execute.call_args_list]
    assert "pg_class" in estimate
    # A partitioned parent adds up its leaves' estimates instead of counting.
    assert "pg_partition_tree" in estimate
    assert 'to_regclass(\'"public"."events"\')' in estimate


def test_a_postgres_view_is_not_counted_and_samples_the_first_rows() -> None:
    # pg_class holds no table row for a view, and TABLESAMPLE refuses one.
    connector = _sql_connector("postgres", pd.DataFrame({"n": []}))

    assert _random_sample_sql(connector, "*", '"public"."v"') == (None, False)
    assert connector.execute.call_count == 1


@pytest.mark.parametrize("dialect", ["databricks", "postgres"])
def test_a_table_no_larger_than_the_cap_samples_the_first_rows(dialect: str) -> None:
    connector = _sql_connector(dialect, pd.DataFrame({"n": [800]}))

    assert _random_sample_sql(connector, "*", "t") == (None, False)


def test_an_engine_without_a_sampling_clause_samples_the_first_rows() -> None:
    connector = _sql_connector("sqlite")

    assert _random_sample_sql(connector, "*", "t") == (None, False)
    connector.execute.assert_not_called()


def test_a_random_sample_spreads_over_a_table_loaded_by_date() -> None:
    duckdb = pytest.importorskip("duckdb")
    db = duckdb.connect()
    db.execute(
        "CREATE TABLE events AS SELECT i, 'day' || (i // 1000) AS day "
        "FROM range(100000) t(i) ORDER BY i"
    )
    connector = _mock_connector("duckdb")
    connector.execute.side_effect = lambda sql, **_: db.execute(sql).df()

    first_rows = db.execute("SELECT day FROM events LIMIT 1000").df()
    sampled, share = _random_sample(connector, "events", "day", "events")

    assert first_rows["day"].nunique() == 1
    assert sampled is not None and len(sampled) == 1000
    assert sampled["day"].nunique() > 50
    assert share is False


def test_a_random_sample_that_fails_falls_back_and_has_its_own_streak() -> None:
    reset_sampling_breaker("dbx")
    connector = _sql_connector("snowflake")
    connector.database_name = "dbx"
    connector.execute.side_effect = TimeoutError("slow")

    for _ in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES):
        assert _random_sample(connector, "t", "*", "t") == (None, False)

    assert _sampling_breaker.random_is_open(connector)
    assert not _sampling_breaker.is_open(connector)
    connector.execute.reset_mock()
    assert _random_sample(connector, "t", "*", "t") == (None, False)
    connector.execute.assert_not_called()
    reset_sampling_breaker("dbx")


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_column_none_of_whose_values_can_be_stored_is_not_complete(
    mock_store_samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_samples_complete: MagicMock,
) -> None:
    # A list stored as complete before must not keep that claim once no
    # current value can be stored to replace it.
    sample = pd.DataFrame({"tier": ["x" * 300, "y" * 300] * 5})
    connector = _tier_connector(sample, ["x" * 300, "y" * 300])

    _profile(_TIER_TABLE, _TIER_COLUMNS, connector)

    assert "tier" not in mock_store_samples.call_args[0][1]
    store_samples_complete.assert_called_once_with("t1", {"tier": False})


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_list_holding_the_mixed_date_warning_is_not_complete(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_samples_complete: MagicMock,
) -> None:
    sample = pd.DataFrame({"tier": ["2020-01-01", "2020/01/02"] * 5})
    connector = _tier_connector(sample, ["2020-01-01", "2020/01/02"])

    _profile(_TIER_TABLE, _TIER_COLUMNS, connector)

    store_samples_complete.assert_called_once_with("t1", {"tier": False})


# --------------------------------------------------------------------------
# Acceptance: a category absent from the first rows of a date-loaded table
# --------------------------------------------------------------------------


def _date_loaded_orders(tiers: int) -> Any:
    """100,000 orders loaded by day; ``enterprise`` exists only in the last
    five rows, so the first 1,000 rows never hold it. *tiers* is how many other
    tier values the earlier rows cycle through."""
    duckdb = pytest.importorskip("duckdb")
    db = duckdb.connect()
    db.execute(
        "CREATE TABLE orders AS SELECT i AS order_id, i // 1000 AS day, "
        f"CASE WHEN i >= 99995 THEN 'enterprise' ELSE 'tier' || (i % {tiers}) END "
        "AS tier FROM range(100000) t(i) ORDER BY i"
    )
    return db


_ORDERS = {"id": "t-orders", "name": "orders", "schema_name": None}
_ORDER_COLUMNS = [
    {"name": "order_id", "data_type": "BIGINT"},
    {"name": "day", "data_type": "BIGINT"},
    {"name": "tier", "data_type": "VARCHAR"},
]


@pytest.mark.parametrize(
    ("case", "tiers", "check_on", "check_fails"),
    [
        ("verified", 2, True, False),
        ("check disabled", 2, False, False),
        ("over the cap", 40, True, False),
        ("check timed out", 2, True, True),
    ],
)
@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_category_missing_from_the_first_rows(
    store_samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_samples_complete: MagicMock,
    first_rows_sampling: MagicMock,
    case: str,
    tiers: int,
    check_on: bool,
    check_fails: bool,
) -> None:
    """The model gets ``enterprise`` when the list is verified complete, and is
    told the list holds only examples whenever it is not, so it looks the value
    up rather than concluding it does not exist."""
    from auto_ontology.retrieval.text_to_sql.react.catalog import _sample_values
    from auto_ontology.semantic.visit_enter import ProfilingCost

    first_rows_sampling.side_effect = _random_sample
    db = _date_loaded_orders(tiers)
    reset_sampling_breaker("acceptance")
    connector = _mock_connector("duckdb")
    connector.database_name = "acceptance"
    connector.qualify.side_effect = lambda _schema, name: name

    def execute(sql: str, **_: Any) -> pd.DataFrame:
        if check_fails and "SELECT DISTINCT" in sql.upper():
            raise TimeoutError("statement timeout")
        return db.execute(sql).df()

    connector.execute.side_effect = execute
    cost = ProfilingCost()

    _profile(
        _ORDERS, _ORDER_COLUMNS, connector, probe_distinct_values=check_on, cost=cost
    )

    values = store_samples.call_args.args[1]["tier"]
    complete = store_samples_complete.call_args.args[1]["tier"]
    shown = _sample_values(values, complete)
    if case == "verified":
        assert complete is True
        assert "enterprise" in values
        assert shown.startswith("values (all when profiled): ")
    else:
        assert complete is False
        assert shown.startswith("values (examples, not all): ")
    if case == "check disabled":
        # The first rows are all that is read, and they hold no enterprise row.
        assert "enterprise" not in values
    # Sampling and the category check are counted apart.
    assert cost.reads["sampling"] >= 1
    assert (cost.reads["category"] > 0) == (check_on and tiers <= 25)
    reset_sampling_breaker("acceptance")


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_result_cut_at_the_connectors_row_cap_is_not_complete(
    store_samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_samples_complete: MagicMock,
    first_rows_sampling: MagicMock,
) -> None:
    """ClickHouse with ``max_rows`` of 20 cuts every result there without an
    error: the sample is not the whole table, and a 26-row category check
    could come back short, so it is not run."""
    first_rows_sampling.side_effect = _random_sample
    db = _date_loaded_orders(2)
    reset_sampling_breaker("capped")
    connector = _mock_connector("clickhouse")
    connector.database_name = "capped"
    connector.result_row_cap = 20
    connector.qualify.side_effect = lambda _schema, name: name
    connector.execute.side_effect = lambda sql, **_: db.execute(sql).df().head(20)

    _profile(_ORDERS, _ORDER_COLUMNS, connector)

    assert store_samples_complete.call_args.args[1]["tier"] is False
    assert not any(
        "SELECT DISTINCT" in c.args[0].upper() for c in connector.execute.call_args_list
    )
    reset_sampling_breaker("capped")


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_a_json_columns_key_names_are_not_complete(
    store_samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    store_samples_complete: MagicMock,
) -> None:
    # The key names are capped at 20, so they are never the whole list.
    sample = pd.DataFrame({"tier": [{"plan": "pro"}, {"seats": 3}] * 5})
    connector = _tier_connector(sample, [])

    _profile(_TIER_TABLE, [{"name": "tier", "data_type": "jsonb"}], connector)

    assert "tier" in store_samples.call_args[0][1]
    store_samples_complete.assert_called_once_with("t1", {"tier": False})


def test_a_never_analyzed_partitioned_table_is_counted_not_read_as_empty() -> None:
    # Its leaves' estimates are -1, which must not add up to an empty table.
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    import sqlalchemy as sa

    from auto_ontology.connectors.postgres import PostgresDatabase
    from auto_ontology.infra.postgres import get_postgres_connection_string
    from auto_ontology.semantic.visit_enter import _row_count

    url = get_postgres_connection_string()
    table = f"ao_unanalyzed_{uuid.uuid4().hex[:8]}"
    engine = sa.create_engine(url.replace("postgresql://", "postgresql+psycopg://"))
    try:
        engine.connect().close()
    except sa.exc.OperationalError as exc:
        pytest.skip(f"postgres not reachable: {exc}")
    with engine.begin() as conn:
        conn.execute(
            sa.text(f"CREATE TABLE {table} (day int) PARTITION BY RANGE (day)")
        )
        for low in (0, 1000, 2000):
            conn.execute(
                sa.text(
                    f"CREATE TABLE {table}_{low} PARTITION OF {table} "
                    f"FOR VALUES FROM ({low}) TO ({low + 1000})"
                )
            )
        conn.execute(sa.text(f"INSERT INTO {table} SELECT generate_series(0, 2999)"))
    try:
        assert _row_count(PostgresDatabase(url), table) == 3000
    finally:
        with engine.begin() as conn:
            conn.execute(sa.text(f"DROP TABLE {table}"))


@pytest.mark.parametrize(
    "error",
    [ConnectionError("Connection refused"), TimeoutError("connection timed out")],
)
def test_optional_probe_connection_failure_stops_source_sampling(
    error: Exception,
) -> None:
    connector = _CappedConnector(error)
    for index in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES):
        assert (
            probe_ascending_distinct_values(connector, "raw", "t", f"id{index}") is None
        )
    assert _sampling_breaker.is_open(connector)


def test_a_source_that_answers_quickly_is_probed_in_full() -> None:
    connector = _CappedConnector()
    for i in range(40):
        assert _distinct_values_if_low_cardinality(connector, "raw.t", f"c{i}", 25)
        assert probe_ascending_distinct_values(connector, "raw", "t", f"c{i}")
    assert len(connector.calls) == 80


def test_slow_probes_that_succeed_spend_the_runs_time_budget(
    caplog: pytest.LogCaptureFixture,
) -> None:
    connector = _CappedConnector()
    clock = iter(range(0, 1_000_000, 100))
    with (
        patch("auto_ontology.semantic.visit_enter._MAX_PROBE_SECONDS", 1800),
        patch("auto_ontology.semantic.visit_enter.time.monotonic", lambda: next(clock)),
    ):
        for i in range(100):
            _distinct_values_if_low_cardinality(connector, f"raw.t{i}", "status", 25)
            probe_ascending_distinct_values(connector, "raw", f"t{i}", "id")
    assert 0 < len(connector.calls) < 20
    assert not _sampling_breaker.is_open(connector)
    _sampling_breaker.report_probes("nvdp")
    lines = [r.getMessage() for r in caplog.records if "summary" in r.getMessage()]
    assert len(lines) == 2  # one per kind and reason, however many columns
    assert "incomplete ascending check on `raw`.`t" in lines[0]
    assert "incomplete distinct check on raw.t" in lines[1]
    for line in lines:
        names, _, rest = line.partition(" and ")
        assert names.count(", ") == 4
        assert "more (probe time budget exhausted)" in rest
    assert "sampled values only" in caplog.text and "are kept" in caplog.text
    reset_sampling_breaker("nvdp")
    assert probe_ascending_distinct_values(connector, "raw", "t99", "id") == [1, 2]


@pytest.mark.parametrize("error", [None, TimeoutError("cancelled")])
def test_concurrent_requests_share_one_probe(error: Exception | None) -> None:
    connector = _CappedConnector(error)

    def read(_: int) -> list[Any] | None:
        return probe_ascending_distinct_values(connector, "raw", "t", "id")

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(read, range(16)))
    assert results == [None if error else [1, 2]] * 16
    assert len(connector.calls) == 1
    connector.error = None
    assert probe_ascending_distinct_values(connector, "raw", "t", "id2") == [1, 2]
    reset_sampling_breaker("nvdp")
    assert read(0) == [1, 2]
    assert len(connector.calls) == 3


def test_cheap_category_probes_do_not_clear_the_key_probes_timeouts() -> None:
    """Two slow keys and a quick status column per table: the keys still stop."""
    connector = _CappedConnector()
    for i in range(_MAX_PROBE_TIMEOUTS):
        connector.error = TimeoutError("cancelled")
        for key in ("k1", "k2"):
            assert (
                probe_ascending_distinct_values(connector, "raw", f"t{i}", key) is None
            )
        connector.error = None
        assert _distinct_values_if_low_cardinality(connector, f"raw.t{i}", "s", 25)
    assert len(connector.calls) == _MAX_PROBE_TIMEOUTS + _MAX_PROBE_TIMEOUTS
    assert not _sampling_breaker.is_open(connector)


def test_one_large_table_with_several_keys_does_not_stop_the_probes() -> None:
    connector = _CappedConnector(TimeoutError("cancelled"))
    for i in range(5):
        assert probe_ascending_distinct_values(connector, "raw", "big", f"k{i}") is None
    connector.error = None
    assert probe_ascending_distinct_values(connector, "raw", "small", "id") == [1, 2]


def test_a_few_large_tables_do_not_stop_the_probes_of_the_others() -> None:
    connector = _CappedConnector()
    for i in range(6):
        connector.error = TimeoutError("cancelled")
        assert (
            probe_ascending_distinct_values(connector, "raw", f"big{i}", "id") is None
        )
        connector.error = None
        assert probe_ascending_distinct_values(connector, "raw", f"t{i}", "id")
        assert _distinct_values_if_low_cardinality(connector, f"raw.t{i}", "s", 25)


def test_a_query_cut_off_while_running_does_not_stop_source_sampling() -> None:
    """A proxy may drop long queries while the server takes new connections."""
    lost = Exception("2013 (HY000): Lost connection to MySQL server during query")
    connector = _CappedConnector(lost)
    for i in range(_MAX_PROBE_TIMEOUTS + 1):
        assert probe_ascending_distinct_values(connector, "raw", "t", f"id{i}") is None
    assert len(connector.calls) == _MAX_PROBE_TIMEOUTS
    assert not _sampling_breaker.is_open(connector)


def test_row_samples_cut_off_while_running_do_not_stop_source_sampling() -> None:
    lost = Exception("2013 (HY000): Lost connection to MySQL server during query")
    connector = _CappedConnector(lost)
    for _ in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES + 1):
        assert _profile(TABLE, COLUMNS, connector) == {}
        assert not _sampling_breaker.is_open(connector)
        _sampling_breaker.record_failure(connector, lost, counting=True)
    assert _sampling_breaker.count_is_open(connector)  # a streak of its own
    down = Exception("2003 (HY000): Can't connect to MySQL server on 'db:3306'")
    for _ in range(_MAX_CONSECUTIVE_SAMPLE_FAILURES):
        _sampling_breaker.record_failure(connector, down)
    assert _sampling_breaker.is_open(connector)


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_every_category_of_a_wide_table_gets_its_full_list(
    *_mocks: MagicMock,
) -> None:
    names = list("abcdefgh")
    connector = _CountingConnector(_full_sample(**{n: "common" for n in names}))
    result = _profile(TABLE, _typed(*names, data_type="text"), connector)
    assert all("y" in result[n]["sample_values"] for n in names)


def test_the_summary_names_a_table_whose_sample_was_lost(
    caplog: pytest.LogCaptureFixture,
) -> None:
    connector = _CappedConnector(TimeoutError("cancelled"))
    _profile(TABLE, COLUMNS, connector)
    _sampling_breaker.report_probes("nvdp")
    assert "row sample check on `raw`.`elk_log` (TimeoutError)" in caplog.text
    caplog.clear()
    _sampling_breaker.report_probes("nvdp")
    assert "Compilation summary" not in caplog.text


def test_skipped_key_probe_cannot_disprove_a_rare_fk_value() -> None:
    from auto_ontology.semantic.fk_values import containment

    connector = _CappedConnector(TimeoutError("cancelled"))
    for i in range(_MAX_PROBE_TIMEOUTS):
        probe_ascending_distinct_values(connector, "raw", "keys", f"c{i}")
    connector.error = None
    values = probe_ascending_distinct_values(connector, "raw", "keys", "id")
    assert len(connector.calls) == _MAX_PROBE_TIMEOUTS
    assert values is None
    assert containment([999], values, limit=20) is None


def test_profiling_leaves_no_values_in_the_runs_probe_results() -> None:
    """A column tagged PII later in the run is cleared from the catalog only."""
    from auto_ontology.semantic.visit_enter import _store_key_distinct_values

    connector = _CappedConnector()
    table = {"id": "t1", "schema_name": "raw", "name": "t"}
    with patch(
        "auto_ontology.semantic.visit_enter.store_column_distinct_values"
    ) as store:
        _store_key_distinct_values(table, connector, {"id"})
    assert _distinct_values_if_low_cardinality(connector, "raw.t", "status", 25)

    store.assert_called_once_with("t1", {"id": [1, 2]})
    probes = _sampling_breaker._probes["nvdp"]
    assert len(probes) == 2
    assert all(probe.result() is None for probe in probes.values())
    # The attempts still count: neither column is read a second time.
    assert probe_ascending_distinct_values(connector, "raw", "t", "id") is None
    assert len(connector.calls) == 2
