# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed catalog extraction coverage tests."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from auto_ontology.catalog.extract import (
    IncompleteCatalogExtractionError,
    _relation_keys,
    create_dataframe,
    data_for_populate_tabular,
)
from auto_ontology.catalog.table_filter import from_connection


def _connector(tables: list[dict], columns: list[dict]) -> SimpleNamespace:
    return SimpleNamespace(
        database_name="source",
        get_tables=lambda: pd.DataFrame(tables),
        get_columns=lambda: pd.DataFrame(columns),
        get_views=lambda: pd.DataFrame(),
        get_queries=lambda: pd.DataFrame(),
        get_pks=lambda: pd.DataFrame(),
        get_fks=lambda: pd.DataFrame(),
        get_unreadable_relations=frozenset,
    )


def test_empty_catalog_is_valid() -> None:
    tables, columns, *_rest = create_dataframe(_connector([], []))

    assert tables.empty
    assert columns.empty


@pytest.mark.parametrize("missing", [None, "get_tables", "get_columns", "get_views"])
def test_empty_catalog_requires_complete_relation_frames(missing: str | None) -> None:
    connector = _connector([], [])
    if missing is not None:
        setattr(connector, missing, lambda: None)

    assert data_for_populate_tabular(connector)["confirmed_empty"] is (missing is None)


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


@pytest.mark.parametrize(
    ("schema", "table", "unreadable"),
    [
        ("sales", " ", frozenset()),
        (pd.NA, "orders", frozenset()),
        ("sales", "orders", frozenset({("", "customers")})),
        ("sales", "orders", frozenset({("sales", " ")})),
    ],
    ids=[
        "blank-table",
        "table-without-schema",
        "unreadable-without-schema",
        "blank-unreadable-table",
    ],
)
def test_unnamed_relation_fails_before_catalog_write(
    schema: object, table: str, unreadable: frozenset[tuple[str, str]]
) -> None:
    connector = _connector(
        [{"table_schema": schema, "table_name": table}],
        [{"table_schema": schema, "table_name": table, "column_name": "id"}],
    )
    connector.get_unreadable_relations = lambda: unreadable

    with pytest.raises(IncompleteCatalogExtractionError, match="without a schema"):
        create_dataframe(connector)


def test_unnamed_relation_fails_even_when_the_filter_would_drop_it() -> None:
    connector = _connector(
        [{"table_schema": "sales", "table_name": pd.NA}],
        [{"table_schema": "sales", "table_name": pd.NA, "column_name": "id"}],
    )
    connector.table_filter = from_connection({"table_allow_regex": "^orders$"})

    with pytest.raises(IncompleteCatalogExtractionError, match="without a schema"):
        data_for_populate_tabular(connector)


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
