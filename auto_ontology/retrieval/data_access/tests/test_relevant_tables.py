# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest
from auto_ontology.catalog.constants import Labels

from auto_ontology.retrieval.data_access import relevant_tables
from auto_ontology.utils.embedding_rows import build_table_text


def test_get_relevant_tables_uses_default_limit_when_k_is_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_search(
        _retriever: object,
        question: str,
        *,
        label_filter: list[str],
        per_label_k: int,
        database_name: str | None,
        schema_name: str | None,
    ) -> list[dict]:
        captured.update(
            {
                "question": question,
                "label_filter": label_filter,
                "per_label_k": per_label_k,
                "database_name": database_name,
                "schema_name": schema_name,
            }
        )
        return [
            {
                "id": "table-1",
                "name": "orders",
                "label": Labels.TABLE,
                "text": "orders",
                "database_name": "retail",
            }
        ]

    monkeypatch.setattr(relevant_tables, "search_semantic_index", fake_search)

    result = relevant_tables.get_relevant_tables(
        object(),
        "show orders",
        database_name="retail",
    )

    assert captured["per_label_k"] == 1
    assert captured["label_filter"] == [Labels.TABLE]
    assert result[0]["name"] == "orders"


def test_normalize_keeps_the_key_when_applied_twice() -> None:
    """The candidate path normalizes once per module, so the shape must be stable.

    A rename here (``pk`` -> something else) silently loses the key on the second
    pass, which costs the prediction graph its entity and every edge with it.
    """
    table = {
        "id": "table-1",
        "name": "Store Locations",
        "label": Labels.TABLE,
        "text": "table_name: Store Locations",
        "pk": ["StoreID"],
    }

    once = relevant_tables._normalize_table_to_relevant_shape(table)
    twice = relevant_tables._normalize_table_to_relevant_shape(once)

    assert once["pk"] == ["StoreID"]
    assert twice["pk"] == ["StoreID"]


def test_get_relevant_tables_from_candidates_keeps_an_already_normalized_key() -> None:
    """``_get_candidates_information`` normalizes before this function sees the dict."""
    normalized = relevant_tables._normalize_table_to_relevant_shape(
        {
            "id": "table-1",
            "name": "Store Locations",
            "label": Labels.TABLE,
            "pk": ["StoreID"],
        }
    )

    result = relevant_tables.get_relevant_tables_from_candidates(
        [{"id": "col-1", "relevant_tables": [normalized]}]
    )

    assert result[0]["pk"] == ["StoreID"]


def test_dedupe_merge_keeps_the_key_of_an_already_normalized_table() -> None:
    """``dedupe_merge_relevant_tables`` normalizes again after merging."""
    normalized = relevant_tables._normalize_table_to_relevant_shape(
        {
            "id": "table-1",
            "name": "Store Locations",
            "label": Labels.TABLE,
            "pk": ["StoreID"],
        }
    )

    merged = relevant_tables.dedupe_merge_relevant_tables([normalized, normalized])

    assert merged[0]["pk"] == ["StoreID"]


def test_normalize_merges_rich_nullability_into_parsed_columns() -> None:
    table = {
        "id": "table-1",
        "name": "orders",
        "label": Labels.TABLE,
        "text": "table_name: orders, columns: {name: status, data_type: text}",
        "columns": [
            {
                "name": "status",
                "data_type": "text",
                "sample_values": ["open"],
                "is_nullable": True,
            }
        ],
    }

    normalized = relevant_tables._normalize_table_to_relevant_shape(table)

    assert normalized["columns"] == [
        {
            "name": "status",
            "data_type": "text",
            "sample_values": ["open"],
            "is_nullable": True,
        }
    ]


@pytest.mark.parametrize(
    "data_type",
    [
        "NUMBER(38,0)",
        "decimal(12,2)",
        "Nullable(Decimal(12, 2))",
        "Tuple(Decimal(12,2), String)",
        "map<string,int>",
        "struct<a:int,b:string>",
        "struct<a:int,description:string>",
        "text",
    ],
)
def test_a_type_with_a_comma_in_brackets_is_read_whole(data_type: str) -> None:
    text = (
        "table_name: orders, columns: "
        f"{{name: total, data_type: {data_type}, description: Order total}},"
        "{name: status, data_type: text}"
    )

    normalized = relevant_tables._normalize_table_to_relevant_shape(
        {"id": "table-1", "label": Labels.TABLE, "text": text}
    )

    assert normalized["columns"] == [
        {"name": "total", "data_type": data_type, "description": "Order total"},
        {"name": "status", "data_type": "text"},
    ]


def test_a_column_without_a_type_is_kept() -> None:
    text = (
        "table_name: orders, columns: "
        "{name: total, data_type: },{name: status, data_type: text}"
    )

    normalized = relevant_tables._normalize_table_to_relevant_shape(
        {"id": "table-1", "label": Labels.TABLE, "text": text}
    )

    assert normalized["columns"] == [
        {"name": "total"},
        {"name": "status", "data_type": "text"},
    ]


def test_a_table_description_with_a_comma_is_read_whole() -> None:
    description = "Orders placed by customers, including returns"
    text = build_table_text(
        table_name="orders",
        table_description=description,
        columns=[{"column_name": "id", "data_type": "int"}],
        schema_name="s",
        database_name="db",
    )

    normalized = relevant_tables._normalize_table_to_relevant_shape(
        {"id": "table-1", "label": Labels.TABLE, "text": text}
    )

    assert normalized["description"] == description
    assert normalized["columns"] == [{"name": "id", "data_type": "int"}]


def test_a_description_without_columns_is_read_to_the_end() -> None:
    text = "table_name: orders, table_description: Orders, including returns"

    normalized = relevant_tables._normalize_table_to_relevant_shape(
        {"id": "table-1", "label": Labels.TABLE, "text": text}
    )

    assert normalized["description"] == "Orders, including returns"


def test_a_multiline_description_keeps_every_column() -> None:
    text = build_table_text(
        table_name="orders",
        table_description="Orders.\nOne row per order.",
        columns=[
            {
                "column_name": "id",
                "data_type": "int",
                "description": "Primary key.\nAssigned by the app.",
            },
            {"column_name": "status", "data_type": "text"},
        ],
        schema_name="s",
        database_name="db",
    )

    normalized = relevant_tables._normalize_table_to_relevant_shape(
        {"id": "table-1", "label": Labels.TABLE, "text": text}
    )

    assert normalized["description"] == "Orders.\nOne row per order."
    assert normalized["columns"] == [
        {
            "name": "id",
            "data_type": "int",
            "description": "Primary key.\nAssigned by the app.",
        },
        {"name": "status", "data_type": "text"},
    ]


@pytest.mark.parametrize(
    "description",
    [
        "Historical columns:\n{name: legacy_id, data_type: int}\nNo longer present.",
        "Historical, columns:\n{name: legacy_id, data_type: int}\nNo longer present.",
    ],
)
def test_columns_in_the_description_are_not_read_as_the_table_columns(
    description: str,
) -> None:
    text = build_table_text(
        table_name="orders",
        table_description=description,
        columns=[{"column_name": "id", "data_type": "int"}],
        schema_name="s",
        database_name="db",
    )

    normalized = relevant_tables._normalize_table_to_relevant_shape(
        {"id": "table-1", "label": Labels.TABLE, "text": text}
    )

    assert normalized["description"] == description
    assert normalized["columns"] == [{"name": "id", "data_type": "int"}]


def test_every_column_the_table_text_writes_is_read_back() -> None:
    columns = [
        {"column_name": "order_id", "data_type": "NUMBER(38,0)", "description": "Key"},
        {"column_name": "attrs", "data_type": "map<string,int>"},
        {
            "column_name": "line",
            "data_type": "struct<sku:string,qty:int>",
            "description": "Item, quantity",
        },
        {"column_name": "price", "data_type": "Tuple(Decimal(12,2), String)"},
        {
            "column_name": "meta",
            "data_type": "struct<a:int,description:string>",
            "description": "Extra",
        },
        {"column_name": "note", "data_type": None},
    ]
    text = build_table_text(
        table_name="orders",
        table_description="",
        columns=columns,
        schema_name="s",
        database_name="db",
    )

    normalized = relevant_tables._normalize_table_to_relevant_shape(
        {"id": "table-1", "label": Labels.TABLE, "text": text}
    )

    assert normalized["columns"] == [
        {"name": "order_id", "data_type": "NUMBER(38,0)", "description": "Key"},
        {"name": "attrs", "data_type": "map<string,int>"},
        {
            "name": "line",
            "data_type": "struct<sku:string,qty:int>",
            "description": "Item, quantity",
        },
        {"name": "price", "data_type": "Tuple(Decimal(12,2), String)"},
        {
            "name": "meta",
            "data_type": "struct<a:int,description:string>",
            "description": "Extra",
        },
        {"name": "note"},
    ]


def test_non_object_json_metadata_does_not_drop_valid_hits() -> None:
    from auto_ontology.retrieval.data_access.semantic_search import (
        _hits_to_semantic_rows,
    )

    hits = [{"metadata": value} for value in ("null", "[]", '"text"', '{"id":"keep"}')]
    assert [row["id"] for row in _hits_to_semantic_rows(hits)] == ["keep"]
