# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for collecting a small table's complete value lists during profiling."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from auto_ontology.semantic import visit_enter
from auto_ontology.semantic.visit_enter import (
    _LOOKUP_VALUE_CAP,
    _MAX_INDEXED_VALUE_LEN,
    _PROFILING_SAMPLE_LIMIT,
    _lookup_values,
    _probed_lookup_values,
    calculate_columns_profiling,
    refresh_lookup_values,
)
from auto_ontology.utils.sql_identifiers import qualified_name

_NATION_TYPES: dict[str, str | None] = {
    "N_NATIONKEY": "NUMBER(38,0)",
    "N_NAME": "VARCHAR(25)",
    "N_COMMENT": "TEXT",
}


def _nation(rows: int = 3) -> pd.DataFrame:
    names = ["ALGERIA", "FRANCE", "GERMANY"]
    return pd.DataFrame(
        {
            "N_NATIONKEY": list(range(rows)),
            "N_NAME": [names[i % 3] for i in range(rows)],
            "N_COMMENT": ["x" * (_MAX_INDEXED_VALUE_LEN + 1)] * rows,
        }
    )


def _connector(df: pd.DataFrame) -> MagicMock:
    connector = MagicMock()
    connector.dialect = "snowflake"
    connector.supports_statement_timeout = False
    connector.qualify.side_effect = lambda schema, table: qualified_name(
        schema, table, dialect="snowflake"
    )
    connector.execute.return_value = df
    return connector


@pytest.fixture(autouse=True)
def _stored_distinct_ratios(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep profiling's distinct-ratio write out of the database."""
    monkeypatch.setattr(visit_enter, "store_column_distinct_ratios", MagicMock())


@pytest.fixture(autouse=True)
def pii_tags(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """The ids of the PII-tagged columns, read from the catalog in production.

    Empty by default; a test tags a column by adding its id.
    """
    tagged: set[str] = set()
    monkeypatch.setattr(
        visit_enter,
        "pii_tagged_column_ids",
        lambda ids: {column_id for column_id in ids if column_id in tagged},
    )
    return tagged


def test_table_read_in_full_yields_every_text_value() -> None:
    values = _lookup_values(_nation(), _NATION_TYPES)

    # The name column is unique here, as it is in any reference table, and is
    # the one a question names. Numbers and prose are left out.
    assert values == {"N_NAME": ["ALGERIA", "FRANCE", "GERMANY"]}


def test_repeated_values_are_kept_once_in_first_seen_order() -> None:
    values = _lookup_values(_nation(rows=7), _NATION_TYPES)

    assert values == {"N_NAME": ["ALGERIA", "FRANCE", "GERMANY"]}


def test_table_that_filled_the_row_cap_yields_nothing() -> None:
    # At the cap the frame is a prefix of the table, not the table.
    assert _lookup_values(_nation(rows=_PROFILING_SAMPLE_LIMIT), _NATION_TYPES) == {}
    assert _lookup_values(_nation(rows=_PROFILING_SAMPLE_LIMIT - 1), _NATION_TYPES)


@pytest.mark.parametrize("value", [None, "", "   ", 7, ["a"], {"k": "v"}])
def test_blank_and_non_text_values_are_skipped(value: object) -> None:
    df = pd.DataFrame({"C": [value, "kept"]})

    assert _lookup_values(df, {"C": "TEXT"}) == {"C": ["kept"]}


def test_column_without_a_text_type_is_skipped() -> None:
    df = pd.DataFrame({"D": ["2026-01-01"], "U": ["u"], "T": ["t"]})

    assert _lookup_values(df, {"D": "DATE", "U": None, "T": "TEXT"}) == {"T": ["t"]}


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_profiling_stores_the_values_of_a_small_table(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    stored_lookup_values: MagicMock,
) -> None:
    table = {"id": "t-nation", "name": "NATION", "schema_name": "TPCH_SF1"}
    columns = [{"name": n, "data_type": t} for n, t in _NATION_TYPES.items()]

    calculate_columns_profiling(table, columns, _connector(_nation()))

    stored_lookup_values.assert_called_once_with(
        "t-nation", {"N_NAME": ["ALGERIA", "FRANCE", "GERMANY"]}
    )


def _orders(rows: int = _PROFILING_SAMPLE_LIMIT) -> pd.DataFrame:
    """A table too large to read whole: a status, a clerk, a comment, a key."""
    return pd.DataFrame(
        {
            "O_ORDERKEY": list(range(rows)),
            "O_STATUS": ["O" if i % 2 else "F" for i in range(rows)],
            "O_CLERK": [f"Clerk#{i:09d}" for i in range(rows)],
            "O_COMMENT": ["x" * (_MAX_INDEXED_VALUE_LEN + 1)] * rows,
        }
    )


_ORDER_TYPES: dict[str, str | None] = {
    "O_ORDERKEY": "NUMBER(38,0)",
    "O_STATUS": "VARCHAR(1)",
    "O_CLERK": "VARCHAR(15)",
    "O_COMMENT": "VARCHAR(200)",
}


def _warehouse(sample: pd.DataFrame, distinct: dict[str, list[object]]) -> MagicMock:
    """A connector answering the row sample and each column's DISTINCT probe.

    ``distinct`` maps a column to every value the full table holds; a probe
    returns them up to its own LIMIT, as a warehouse would.
    """
    connector = _connector(sample)

    def execute(sql: str, **_: object) -> pd.DataFrame:
        if not sql.startswith("SELECT DISTINCT"):
            return sample
        column = sql.split('"')[1]
        limit = int(sql.rsplit("LIMIT", 1)[1])
        return pd.DataFrame({column: distinct[column][:limit]})

    connector.execute.side_effect = execute
    return connector


def _probes(connector: MagicMock) -> list[str]:
    return [
        call.args[0].split('"')[1]
        for call in connector.execute.call_args_list
        if call.args[0].startswith("SELECT DISTINCT")
    ]


def test_large_table_stores_the_columns_within_the_value_cap() -> None:
    clerks = [f"Clerk#{i:09d}" for i in range(_LOOKUP_VALUE_CAP)]
    connector = _warehouse(_orders(), {"O_STATUS": ["O", "F", "P"], "O_CLERK": clerks})

    values = _probed_lookup_values(_orders(), _ORDER_TYPES, connector, '"S"."ORDERS"')

    # 'P' never appeared in the first rows; the probe is what finds it.
    assert values == {"O_STATUS": ["O", "F", "P"], "O_CLERK": clerks}
    probe = connector.execute.call_args_list[0].args[0]
    assert probe == (
        'SELECT DISTINCT "O_STATUS" FROM "S"."ORDERS" '
        f'WHERE "O_STATUS" IS NOT NULL LIMIT {_LOOKUP_VALUE_CAP + 1}'
    )


def test_column_over_the_value_cap_stores_nothing_rather_than_a_part() -> None:
    clerks = [f"Clerk#{i:09d}" for i in range(_LOOKUP_VALUE_CAP + 1)]
    connector = _warehouse(_orders(), {"O_STATUS": ["O", "F"], "O_CLERK": clerks})

    values = _probed_lookup_values(_orders(), _ORDER_TYPES, connector, '"S"."ORDERS"')

    assert values == {"O_STATUS": ["O", "F"]}


def test_only_columns_that_could_store_something_are_probed() -> None:
    connector = _warehouse(_orders(), {"O_STATUS": ["O", "F"], "O_CLERK": ["c"]})

    _probed_lookup_values(_orders(), _ORDER_TYPES, connector, '"S"."ORDERS"')

    # Not the number, and not the column whose every sampled value is prose.
    assert _probes(connector) == ["O_STATUS", "O_CLERK"]


def test_a_column_null_in_every_sampled_row_is_still_probed() -> None:
    """The first rows say nothing of the rest. Skipped, the column would lose
    the values it stored when an earlier sample did show some."""
    sample = _orders()
    sample["O_STATUS"] = None
    connector = _warehouse(sample, {"O_STATUS": ["O", "F"], "O_CLERK": ["c"]})

    values = _probed_lookup_values(sample, _ORDER_TYPES, connector, '"S"."ORDERS"')

    assert _probes(connector) == ["O_STATUS", "O_CLERK"]
    assert values["O_STATUS"] == ["O", "F"]


def test_probed_values_are_filtered_like_sampled_ones() -> None:
    connector = _warehouse(
        _orders(),
        {"O_STATUS": ["O", "", "  ", "y" * (_MAX_INDEXED_VALUE_LEN + 1), "F", "O"]},
    )
    types: dict[str, str | None] = {"O_STATUS": "VARCHAR(1)"}

    values = _probed_lookup_values(_orders(), types, connector, '"S"."ORDERS"')

    assert values == {"O_STATUS": ["O", "F"]}


def test_probing_stops_once_the_warehouse_stops_answering() -> None:
    connector = _connector(_orders())
    connector.database_name = "lookup-values-stalled"
    connector.execute.side_effect = TimeoutError("statement timed out")
    breaker = visit_enter._sampling_breaker

    try:
        values = _probed_lookup_values(
            _orders(), _ORDER_TYPES, connector, '"S"."ORDERS"'
        )
        probes_before_it_opened = connector.execute.call_count
        assert breaker.is_open(connector) is False

        for _ in range(visit_enter._MAX_CONSECUTIVE_SAMPLE_FAILURES):
            breaker.record_failure(connector, TimeoutError("statement timed out"))
        again = _probed_lookup_values(
            _orders(), _ORDER_TYPES, connector, '"S"."ORDERS"'
        )
    finally:
        breaker.reset("lookup-values-stalled")

    assert values == {} and again == {}
    # Both text columns were tried while the warehouse might still answer,
    # and neither once it was known not to.
    assert probes_before_it_opened == 2
    assert connector.execute.call_count == probes_before_it_opened


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_profiling_stores_the_probed_values_of_a_large_table(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    stored_lookup_values: MagicMock,
) -> None:
    table = {"id": "t-orders", "name": "ORDERS", "schema_name": "S"}
    columns = [{"name": n, "data_type": t} for n, t in _ORDER_TYPES.items()]
    clerks = [f"Clerk#{i:09d}" for i in range(_LOOKUP_VALUE_CAP + 1)]
    connector = _warehouse(_orders(), {"O_STATUS": ["O", "F", "P"], "O_CLERK": clerks})

    calculate_columns_profiling(table, columns, connector)

    stored_lookup_values.assert_called_once_with(
        "t-orders", {"O_STATUS": ["O", "F", "P"]}
    )


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_profiling_without_sample_capture_runs_no_distinct_probe(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    stored_lookup_values: MagicMock,
) -> None:
    """Uniqueness alone still reads the sample; it must not bring a full scan
    of every text column with it."""
    table = {"id": "t-orders", "name": "ORDERS", "schema_name": "S"}
    columns = [{"name": n, "data_type": t} for n, t in _ORDER_TYPES.items()]
    connector = _warehouse(_orders(), {"O_STATUS": ["O", "F"], "O_CLERK": ["c"]})

    calculate_columns_profiling(table, columns, connector, capture_sample_values=False)

    assert _probes(connector) == []
    stored_lookup_values.assert_called_once_with("t-orders", {})


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_profiling_with_distinct_scanning_off_clears_a_large_table(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    stored_lookup_values: MagicMock,
) -> None:
    table = {"id": "t-orders", "name": "ORDERS", "schema_name": "S"}
    columns = [{"name": n, "data_type": t} for n, t in _ORDER_TYPES.items()]
    connector = _warehouse(_orders(), {})

    calculate_columns_profiling(table, columns, connector, probe_distinct_values=False)

    # A table that outgrew a full read keeps nothing from when it was small.
    stored_lookup_values.assert_called_once_with("t-orders", {})
    assert _probes(connector) == []


def test_refresh_reads_one_table_and_stores_only_its_lookup_values(
    stored_lookup_values: MagicMock,
) -> None:
    stored_lookup_values.return_value = 3
    table = {"id": "t-orders", "name": "ORDERS", "schema_name": "S"}
    columns = [{"name": n, "data_type": t} for n, t in _ORDER_TYPES.items()]
    connector = _warehouse(_orders(), {"O_STATUS": ["O", "F", "P"], "O_CLERK": []})

    assert refresh_lookup_values(table, columns, connector) == 3

    stored_lookup_values.assert_called_once_with(
        "t-orders", {"O_STATUS": ["O", "F", "P"]}
    )


def test_refresh_leaves_an_unreadable_table_alone(
    stored_lookup_values: MagicMock,
) -> None:
    connector = _connector(_orders())
    connector.execute.side_effect = RuntimeError("warehouse suspended")
    table = {"id": "t-orders", "name": "ORDERS", "schema_name": "S"}

    assert refresh_lookup_values(table, [], connector) is None

    stored_lookup_values.assert_not_called()


def test_refresh_leaves_pii_columns_out_of_the_sample(
    stored_lookup_values: MagicMock, pii_tags: set[str]
) -> None:
    pii_tags.add("c-clerk")
    table = {"id": "t-orders", "name": "ORDERS", "schema_name": "S"}
    columns = [
        {"id": f"c-{n.split('_')[1].lower()}", "name": n, "data_type": t}
        for n, t in _ORDER_TYPES.items()
    ]
    sample = _orders().drop(columns=["O_CLERK"])
    connector = _warehouse(sample, {"O_STATUS": ["O", "F", "P"]})

    refresh_lookup_values(table, columns, connector)

    sql = connector.execute.call_args_list[0].args[0]
    assert "O_CLERK" not in sql and "*" not in sql
    stored = stored_lookup_values.call_args.args[1]
    assert "O_CLERK" not in stored
    assert stored["O_STATUS"] == ["O", "F", "P"]


def test_refresh_stores_nothing_when_every_column_is_pii(
    stored_lookup_values: MagicMock, pii_tags: set[str]
) -> None:
    pii_tags.update({"c-1", "c-2"})
    table = {"id": "t-people", "name": "PEOPLE", "schema_name": "S"}
    columns = [
        {"id": "c-1", "name": "NAME", "data_type": "TEXT"},
        {"id": "c-2", "name": "EMAIL", "data_type": "TEXT"},
    ]
    connector = _connector(pd.DataFrame())

    refresh_lookup_values(table, columns, connector)

    connector.execute.assert_not_called()
    stored_lookup_values.assert_called_once_with("t-people", {})


def test_refresh_clears_a_table_whose_pii_tags_cannot_be_read(
    stored_lookup_values: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(ids: list[str]) -> set[str]:
        raise RuntimeError("catalog unavailable")

    monkeypatch.setattr(visit_enter, "pii_tagged_column_ids", unreadable)
    table = {"id": "t-orders", "name": "ORDERS", "schema_name": "S"}
    columns = [{"id": "c-1", "name": "O_STATUS", "data_type": "TEXT"}]
    connector = _connector(_orders())

    assert refresh_lookup_values(table, columns, connector) is None

    connector.execute.assert_not_called()
    stored_lookup_values.assert_called_once_with("t-orders", {})


def test_profiling_clears_the_values_of_an_emptied_table(
    stored_lookup_values: MagicMock,
) -> None:
    table = {"id": "t-empty", "name": "EMPTY", "schema_name": "S"}

    result = calculate_columns_profiling(table, [], _connector(pd.DataFrame()))

    assert result == {}
    stored_lookup_values.assert_called_once_with("t-empty", {})


def test_failed_sample_leaves_stored_values_alone(
    stored_lookup_values: MagicMock,
) -> None:
    connector = _connector(pd.DataFrame())
    connector.execute.side_effect = RuntimeError("warehouse suspended")
    table = {"id": "t-down", "name": "DOWN", "schema_name": "S"}

    try:
        assert calculate_columns_profiling(table, [], connector) == {}
    finally:
        visit_enter._sampling_breaker.record_success(connector)

    stored_lookup_values.assert_not_called()


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_failure_to_store_values_does_not_fail_profiling(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    stored_lookup_values: MagicMock,
) -> None:
    stored_lookup_values.side_effect = RuntimeError("database unavailable")
    table = {"id": "t-nation", "name": "NATION", "schema_name": "TPCH_SF1"}
    columns = [{"name": n, "data_type": t} for n, t in _NATION_TYPES.items()]

    result = calculate_columns_profiling(table, columns, _connector(_nation()))

    assert result["N_NAME"]["sample_values"] == ["ALGERIA", "FRANCE", "GERMANY"]


def test_refresh_keeps_probing_when_timeouts_are_spread_across_tables(
    stored_lookup_values: MagicMock,
) -> None:
    """A slow column on each of several huge tables is not a stalled warehouse."""
    sample = _orders()

    def execute(sql: str, **_: object) -> pd.DataFrame:
        if sql.startswith("SELECT DISTINCT"):
            raise TimeoutError("statement timed out")
        return sample

    connector = _connector(sample)
    connector.database_name = "lookup-values-slow-columns"
    connector.execute.side_effect = execute
    columns = [{"name": "O_STATUS", "data_type": "VARCHAR(1)"}]
    breaker = visit_enter._sampling_breaker

    try:
        for index in range(visit_enter._MAX_CONSECUTIVE_SAMPLE_FAILURES + 2):
            table = {"id": f"t{index}", "name": f"T{index}", "schema_name": "S"}
            refresh_lookup_values(table, columns, connector)
        still_probing = not breaker.is_open(connector)
    finally:
        breaker.reset("lookup-values-slow-columns")

    assert still_probing
    assert len(_probes(connector)) == visit_enter._MAX_CONSECUTIVE_SAMPLE_FAILURES + 2
