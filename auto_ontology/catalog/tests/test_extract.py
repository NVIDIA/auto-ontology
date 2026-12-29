# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed catalog extraction coverage tests."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pandas as pd
import pytest

from auto_ontology.catalog.extract import (
    IncompleteCatalogExtractionError,
    _relation_keys,
    create_dataframe,
    data_for_populate_tabular,
)
from auto_ontology.catalog.table_filter import TableFilter


def _connector(tables: list[dict], columns: list[dict]) -> SimpleNamespace:
    return SimpleNamespace(
        get_tables=lambda: pd.DataFrame(tables),
        get_columns=lambda: pd.DataFrame(columns),
        get_views=lambda: pd.DataFrame(),
        get_queries=lambda: pd.DataFrame(),
        get_pks=lambda: pd.DataFrame(),
        get_fks=lambda: pd.DataFrame(),
    )


def test_empty_catalog_is_valid() -> None:
    tables, columns, *_rest = create_dataframe(_connector([], []))

    assert tables.empty
    assert columns.empty


def test_nullable_relation_identifiers_are_normalized_without_boolean_coercion() -> (
    None
):
    frame = pd.DataFrame(
        [
            {"table_schema": pd.NA, "table_name": "orders"},
            {"table_schema": "sales", "table_name": pd.NA},
        ]
    )

    assert _relation_keys(frame) == {("", "orders")}


def test_relation_keys_distinguish_schemas_across_repeated_columns() -> None:
    frame = pd.DataFrame(
        [
            ("sales", "orders", "id"),
            ("sales", "orders", "amount"),
            ("archive", "orders", "id"),
        ],
        columns=["table_schema", "table_name", "column_name"],
    )

    assert _relation_keys(frame) == {("sales", "orders"), ("archive", "orders")}
    assert _relation_keys(frame.drop(columns="table_schema")) == {("", "orders")}
    assert _relation_keys(frame.drop(columns="table_name")) == set()


def test_every_listed_relation_with_columns_is_valid() -> None:
    connector = _connector(
        [
            {"table_schema": "sales", "table_name": "orders"},
            {"table_schema": "sales", "table_name": "customers"},
        ],
        [
            {
                "table_schema": "sales",
                "table_name": "orders",
                "column_name": "id",
            },
            {
                "table_schema": "sales",
                "table_name": "customers",
                "column_name": "id",
            },
        ],
    )

    tables, columns, *_rest = create_dataframe(connector)

    assert len(tables) == 2
    assert len(columns) == 2


def test_listed_relation_without_columns_fails_before_catalog_write() -> None:
    connector = _connector(
        [
            {"table_schema": "sales", "table_name": "orders"},
            {"table_schema": "private", "table_name": "customers"},
        ],
        [
            {
                "table_schema": "sales",
                "table_name": "orders",
                "column_name": "id",
            }
        ],
    )

    with pytest.raises(IncompleteCatalogExtractionError) as exc_info:
        create_dataframe(connector)

    message = str(exc_info.value)
    assert "2 relation(s)" in message
    assert "1 had no described columns" in message
    assert "private.customers" in message


def _reporting(partitions: pd.DataFrame | None) -> SimpleNamespace:
    connector = _connector(
        [{"table_schema": "sales", "table_name": "orders"}],
        [
            {
                "table_schema": "sales",
                "table_name": "orders",
                "column_name": "order_day",
                "ordinal_position": 1,
            }
        ],
    )
    connector.database_name = "lake"
    connector.get_partition_columns = lambda: partitions
    return connector


def test_reported_partitions_reach_the_catalog_write() -> None:
    partitions = pd.DataFrame(
        [("sales", "orders", ["order_day"])],
        columns=["table_schema", "table_name", "partition_columns"],
    )

    data = data_for_populate_tabular(_reporting(partitions))

    pd.testing.assert_frame_equal(data["partitions"], partitions)


def test_partitions_of_tables_the_filter_left_out_do_not_reach_the_write() -> None:
    """A row for an excluded table goes; an included table's empty list stays."""
    connector = _reporting(
        pd.DataFrame(
            [("sales", "orders", []), ("sales", "hidden", ["day"])],
            columns=["table_schema", "table_name", "partition_columns"],
        )
    )
    listed = [
        {"table_schema": "sales", "table_name": name} for name in ("orders", "hidden")
    ]
    connector.get_tables = lambda: pd.DataFrame(listed)
    connector.get_columns = lambda: pd.DataFrame(
        [{**row, "column_name": "day", "ordinal_position": 1} for row in listed]
    )
    connector.table_filter = TableFilter(deny=re.compile("^hidden$"))

    data = data_for_populate_tabular(connector)

    assert list(data["tables"]["table_name"]) == ["orders"]
    assert data["partitions"].to_dict("records") == [
        {"table_schema": "sales", "table_name": "orders", "partition_columns": []}
    ]


def test_partitions_of_only_excluded_tables_leave_an_empty_frame() -> None:
    """The store then changes nothing, so included tables keep their lists."""
    connector = _reporting(
        pd.DataFrame(
            [("sales", "hidden", ["day"])],
            columns=["table_schema", "table_name", "partition_columns"],
        )
    )

    data = data_for_populate_tabular(connector)

    assert data["partitions"].empty


def test_a_connector_that_reports_no_partitions_leaves_them_out() -> None:
    """No key, so the write leaves the stored partition columns as they are."""
    assert "partitions" not in data_for_populate_tabular(_reporting(None))


def test_a_connector_that_fails_to_report_partitions_does_not_stop_the_ingest(
    caplog: pytest.LogCaptureFixture,
) -> None:
    connector = _reporting(None)

    def fail() -> None:
        raise RuntimeError("the warehouse went away")

    connector.get_partition_columns = fail

    data = data_for_populate_tabular(connector)

    assert "partitions" not in data
    assert list(data["tables"]["table_name"]) == ["orders"]
    assert any("Partition columns not read" in r.getMessage() for r in caplog.records)


def test_malformed_partition_frame_is_rejected_not_stored() -> None:
    import pandas as pd
    import pytest

    from auto_ontology.catalog.extract import _of_listed_relations

    tables = pd.DataFrame({"table_schema": ["s"], "table_name": ["t"]})
    with pytest.raises(ValueError):
        _of_listed_relations(pd.DataFrame({"table_name": ["t"]}), tables)
