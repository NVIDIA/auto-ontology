# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from heavydb.common.ttypes import TDatumType
from pytest import MonkeyPatch

from auto_ontology.connectors import heavydb as heavydb_module
from auto_ontology.connectors.heavydb import HeavyDBDatabase


def _execute_with(
    monkeypatch: MonkeyPatch,
    description: list[tuple[Any, ...]],
    rows: list[tuple[Any, ...]],
) -> pd.DataFrame:
    """Run one statement on a fake cursor that reports *description* and *rows*."""

    class FakeCursor:
        def __init__(self) -> None:
            self.description = description

        def __enter__(self) -> "FakeCursor":
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

        def execute(self, _sql: str, _parameters: Any = None) -> None:
            return None

        def fetchall(self) -> list[tuple[Any, ...]]:
            return rows

    class FakeConnection:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        heavydb_module, "_connect_with_timeout", lambda *_args: FakeConnection()
    )
    database = HeavyDBDatabase("heavydb://admin:pw@h.example.com:6274/heavyai")
    return database.execute("SELECT id FROM t")


def _column(name: str, type_code: int) -> tuple[Any, ...]:
    # pyheavydb: (name, type_code, display_size, internal_size, precision, scale,
    # null_ok), with type_code a TDatumType value.
    return (name, type_code, None, None, None, None, True)


@pytest.mark.parametrize(
    ("type_code", "value"),
    [
        (TDatumType.BIGINT, 2**53 + 1),
        (TDatumType.BIGINT, 2**63 - 1),
        (TDatumType.INT, 2**31 - 1),
        (TDatumType.SMALLINT, 32767),
        (TDatumType.TINYINT, 127),
    ],
)
def test_an_integer_column_with_a_null_keeps_exact_values(
    monkeypatch: MonkeyPatch, type_code: int, value: int
) -> None:
    """pandas would read the column as float64, rounding ids above 2**53."""
    frame = _execute_with(monkeypatch, [_column("id", type_code)], [(value,), (None,)])

    assert frame["id"].dtype == "object"
    assert frame["id"].tolist() == [value, None]
    assert type(frame["id"].iloc[0]) is int


@pytest.mark.parametrize(
    ("rows", "dtype", "values"),
    [
        ([(1,), (2,)], "int64", [1, 2]),
        ([(None,), (None,)], "object", [None, None]),
        ([], "object", []),
    ],
    ids=["no-null", "all-null", "no-rows"],
)
def test_an_integer_column_without_a_mixed_null_keeps_its_dtype(
    monkeypatch: MonkeyPatch,
    rows: list[tuple[Any, ...]],
    dtype: str,
    values: list[Any],
) -> None:
    frame = _execute_with(monkeypatch, [_column("id", TDatumType.BIGINT)], rows)

    assert frame["id"].dtype == dtype
    assert frame["id"].tolist() == values


def test_only_the_integer_columns_are_rebuilt(monkeypatch: MonkeyPatch) -> None:
    big = 2**53 + 1
    description = [
        _column("ratio", TDatumType.DOUBLE),
        _column("id", TDatumType.BIGINT),
        _column("id", TDatumType.INT),
    ]
    rows = [(0.5, big, 5), (None, None, None)]

    frame = _execute_with(monkeypatch, description, rows)

    assert frame.dtypes.tolist() == ["float64", "object", "object"]
    assert frame.iloc[:, 1].tolist() == [big, None]
    assert frame.iloc[:, 2].tolist() == [5, None]


def test_rows_decoded_by_pyheavydb_keep_exact_values(
    monkeypatch: MonkeyPatch,
) -> None:
    """Build the rows and description with the driver's own result parsing."""
    import heavydb.common.ttypes as C
    import heavydb.thrift.ttypes as T
    from heavydb._parsers import _extract_description
    from heavydb.cursor import make_row_results_set

    def column(name: str, type_code: int) -> Any:
        return T.TColumnType(
            col_name=name, col_type=C.TTypeInfo(type=type_code, nullable=True)
        )

    big = 2**53 + 1
    row_desc = [column("id", TDatumType.BIGINT), column("ratio", TDatumType.DOUBLE)]
    row_set = SimpleNamespace(
        row_desc=row_desc,
        columns=[
            T.TColumn(data=T.TColumnData(int_col=[big, 0]), nulls=[False, True]),
            T.TColumn(data=T.TColumnData(real_col=[0.5, 0.0]), nulls=[False, True]),
        ],
    )
    rows = list(make_row_results_set(SimpleNamespace(row_set=row_set)))

    frame = _execute_with(monkeypatch, _extract_description(row_desc), rows)

    assert frame["id"].tolist() == [big, None]
    assert frame["ratio"].dtype == "float64"


def test_an_integer_array_column_is_left_as_lists(monkeypatch: MonkeyPatch) -> None:
    """An INT[] column reports the element type but holds lists, not ints."""
    values = [[2**53 + 1, 2], None]
    frame = _execute_with(
        monkeypatch, [_column("ids", TDatumType.INT)], [(v,) for v in values]
    )

    assert frame["ids"].tolist() == values
