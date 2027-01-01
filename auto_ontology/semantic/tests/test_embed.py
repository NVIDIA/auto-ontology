# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the pure helpers in auto_ontology.semantic.embed."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest

from auto_ontology.semantic import embed
from auto_ontology.semantic.embed import (
    SemanticEmbedder,
    _build_rows,
    _format_sample_values,
    _Notes,
)
from auto_ontology.semantic.supplement_notes import NOTES_HEADER


def test_format_sample_values_handles_legacy_json_string_and_native_list() -> None:
    # Legacy Column nodes still store sample_values as a JSON string.
    assert _format_sample_values('["a", "b"]') == " Sample values: a, b."
    # Current writers store a native list.
    assert _format_sample_values(["a", "b"]) == " Sample values: a, b."


def test_format_sample_values_filters_long_values_and_handles_empty() -> None:
    long_value = "x" * 201
    assert _format_sample_values([long_value, "ok"]) == " Sample values: ok."
    pool = "NPA-us-west-2-gb40-reserved-pool"
    assert _format_sample_values([pool]) == f" Sample values: {pool}."
    assert _format_sample_values(None) == ""
    assert _format_sample_values([]) == ""
    assert _format_sample_values(["a", None, "b"]) == " Sample values: a, b."
    assert _format_sample_values('["a", null, "b"]') == " Sample values: a, b."


def _attr_text(**attr: object) -> str:
    base = {"id": "a1", "name": "Total", "term_name": "Order", "source_column": "t"}
    (row,) = _build_rows("shop", {}, [{**base, **attr}])
    return row["text"]


def test_the_columns_description_is_embedded_not_the_attributes() -> None:
    text = _attr_text(
        description="The long attribute description",
        column_description="Order total",
        sample_values="[10, 20]",
    )

    assert (
        text
        == "ColumnAttribute: Total of Term Order. Order total Sample values: 10, 20."
    )


def test_the_family_is_named_after_the_term() -> None:
    (row,) = _build_rows(
        "shop",
        {"synonyms": ["Purchase"]},
        [
            {
                "id": "a1",
                "name": "Total",
                "term_name": "Order",
                "column_description": "Order total",
                "family_prefix": "NEW_",
            }
        ],
    )

    assert row["text"] == (
        "ColumnAttribute: Total of Term Order (Purchase), family NEW_. Order total"
    )


def test_an_undocumented_column_embeds_its_name_and_samples() -> None:
    assert _attr_text(sample_values='["a"]') == (
        "ColumnAttribute: Total of Term Order.  Sample values: a."
    )


def test_embed_term_rows_stamps_embed_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_models: list[str | None] = []

    def fake_batch_embed(rows: list[dict[str, Any]], params: Any) -> pd.DataFrame:
        seen_models.extend(r["metadata"].get("embed_model") for r in rows)
        return pd.DataFrame(
            [
                {**r, "metadata": {**r["metadata"], "embedding": [0.1, 0.2]}}
                for r in rows
            ]
        )

    monkeypatch.setattr(embed, "_fetch_notes", lambda terms, attrs: _Notes())
    monkeypatch.setattr(embed, "batch_embed", fake_batch_embed)
    embedder = SemanticEmbedder(
        database_name="shop",
        embed_params=SimpleNamespace(model_name="embed-v2"),
        vdb=MagicMock(),
    )

    out = embedder.embed_term_rows(
        {"id": "t1", "name": "Order", "description": "An order"},
        [
            {
                "id": "a1",
                "name": "Total",
                "term_name": "Order",
                "source_column": "total",
            }
        ],
    )

    assert seen_models == ["embed-v2", "embed-v2"]
    assert [r["metadata"].get("embed_model") for r in out] == ["embed-v2", "embed-v2"]


def test_embed_all_semantic_nodes_stamps_embed_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import auto_ontology.dal.terms as terms_dal

    seen_models: list[str | None] = []
    written_rows: list[dict[str, Any]] = []

    monkeypatch.setattr(
        terms_dal,
        "fetch_all_terms_and_attributes",
        lambda: (
            [{"id": "t1", "name": "Order", "description": "An order", "synonyms": []}],
            [
                {
                    "id": "a1",
                    "name": "Total",
                    "term_name": "Order",
                    "source_column": "total",
                }
            ],
        ),
    )

    def fake_batch_embed(rows: list[dict[str, Any]], params: Any) -> pd.DataFrame:
        seen_models.extend(r["metadata"].get("embed_model") for r in rows)
        return pd.DataFrame(
            [
                {**r, "metadata": {**r["metadata"], "embedding": [0.1, 0.2]}}
                for r in rows
            ]
        )

    monkeypatch.setattr(embed, "_fetch_notes", lambda terms, attrs: _Notes())
    monkeypatch.setattr(embed, "batch_embed", fake_batch_embed)
    monkeypatch.setattr(
        embed,
        "write_embedded_rows",
        lambda vdb, rows: written_rows.extend(rows) or len(rows),
    )
    embedder = SemanticEmbedder(
        database_name="shop",
        embed_params=SimpleNamespace(model_name="embed-v2"),
        vdb=MagicMock(),
    )

    count = embed.embed_all_semantic_nodes(embedder)

    assert count == 2
    assert seen_models == ["embed-v2", "embed-v2"]
    assert [r["metadata"].get("embed_model") for r in written_rows] == [
        "embed-v2",
        "embed-v2",
    ]


def test_build_column_attribute_semantic_rows_matches_build_rows() -> None:
    from auto_ontology.server.model_interchange.embed import (
        build_column_attribute_semantic_rows,
    )

    sample = ["x" * 100]
    expected = _build_rows(
        "shop",
        {"synonyms": ["Purchase", "Buy"]},
        [
            {
                "id": "a1",
                "name": "Payload",
                "description": "Attr desc",
                "column_description": "Raw JSON payload",
                "term_name": "Order",
                "source_column": "payload",
                "table_id": "tbl-1",
                "table_name": "orders",
                "is_unique": False,
                "sample_values": sample,
                "schema_name": "public",
                "family_prefix": "ORD_",
                "datatype": "jsonb",
            }
        ],
    )
    actual = build_column_attribute_semantic_rows(
        database_name="shop",
        live_id="a1",
        name="Payload",
        description="Attr desc",
        column_description="Raw JSON payload",
        term_name="Order",
        term_synonyms=["Purchase", "Buy"],
        family_prefix="ORD_",
        datatype="jsonb",
        source_column="payload",
        table_id="tbl-1",
        table_name="orders",
        is_unique=False,
        sample_values=sample,
        schema_name="public",
    )

    assert actual == expected
    assert actual[0]["metadata"]["data_type"] == "jsonb"
    assert "(Purchase, Buy), family ORD_" in actual[0]["text"]
    assert "Sample values:" not in actual[0]["text"]


def test_supplement_notes_are_embedded_after_the_descriptions() -> None:
    notes = _Notes(
        by_term={"t1": [{"column_name": None, "text": "One row per order."}]},
        by_column={("tab1", "total"): [{"column_name": "Total", "text": "In USD."}]},
    )
    term_row, attr_row, other_row = _build_rows(
        "shop",
        {"id": "t1", "name": "Order", "description": "A purchase."},
        [
            {
                "id": "a1",
                "name": "Total",
                "term_name": "Order",
                "source_column": "Total",
                "table_id": "tab1",
                "column_description": "Order total",
            },
            {
                "id": "a2",
                "name": "Tax",
                "term_name": "Order",
                "source_column": "tax",
                "table_id": "tab1",
            },
        ],
        notes,
    )

    assert term_row["text"] == (
        f"Term: Order. A purchase.\n{NOTES_HEADER}\n- One row per order."
    )
    assert attr_row["text"] == (
        f"ColumnAttribute: Total of Term Order. Order total\n{NOTES_HEADER}\n"
        "- Total: In USD."
    )
    assert NOTES_HEADER not in other_row["text"]


def test_the_notes_are_read_once_for_all_terms_and_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    by_tables = MagicMock(
        return_value={
            "tab1": [
                {"column_id": None, "column_name": None, "text": "Table note."},
                {"column_id": "c1", "column_name": "Total", "text": "In USD."},
            ]
        }
    )
    by_terms = MagicMock(return_value={})
    monkeypatch.setattr(embed, "fetch_notes_for_tables", by_tables)
    monkeypatch.setattr(embed, "fetch_notes_for_terms", by_terms)

    notes = embed._fetch_notes(
        [{"id": "t1", "name": "Order"}, {"id": "t2", "name": ""}],
        [{"table_id": "tab1"}, {"table_id": "tab1"}, {}],
    )

    by_tables.assert_called_once_with({"tab1"})
    assert list(by_terms.call_args.args[0]) == ["t1"]
    assert notes.by_column == {
        ("tab1", "total"): [
            {"column_id": "c1", "column_name": "Total", "text": "In USD."}
        ]
    }
