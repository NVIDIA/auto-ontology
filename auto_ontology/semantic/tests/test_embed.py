# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the pure helpers in auto_ontology.semantic.embed."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from auto_ontology.semantic.embed import (
    _build_rows,
    _format_sample_values,
    build_semantic_embedder,
    embed_semantic_database,
)


def test_format_sample_values_handles_legacy_json_string_and_native_list() -> None:
    # Legacy Column nodes still store sample_values as a JSON string.
    assert _format_sample_values('["a", "b"]') == " Sample values: a, b."
    # Current writers store a native list.
    assert _format_sample_values(["a", "b"]) == " Sample values: a, b."


def test_low_cardinality_values_keep_long_members() -> None:
    long_value = "x" * 31
    assert (
        _format_sample_values([long_value, "ok"], "LowCardinality(String)")
        == f" Sample values: {long_value}, ok."
    )


def test_format_sample_values_filters_long_values_and_handles_empty() -> None:
    long_value = "x" * 31
    assert _format_sample_values([long_value, "ok"]) == " Sample values: ok."
    assert _format_sample_values(None) == ""
    assert _format_sample_values([]) == ""
    assert _format_sample_values(["a", None, "b"]) == " Sample values: a, b."
    assert _format_sample_values('["a", null, "b"]') == " Sample values: a, b."


def _attr_text(**attr: object) -> str:
    base = {"id": "a1", "name": "Total", "term_name": "Order", "source_column": "t"}
    (row,) = _build_rows("shop", {}, [{**base, **attr}])
    return row["text"]


def test_embed_semantic_database_groups_attributes_under_their_terms() -> None:
    term = {"id": "term-1", "name": "Alert", "description": ""}
    attr = {"id": "attr-1", "name": "Severity", "term_name": "Alert"}
    embedder = MagicMock()
    embedder.embed_term.return_value = 2

    with (
        patch(
            "auto_ontology.dal.terms._fetch_terms_and_attributes_for_database",
            return_value=([term], [attr]),
        ),
        patch(
            "auto_ontology.dal.terms._embedding_input_from_table_attrs",
            side_effect=lambda rows: rows,
        ),
        patch(
            "auto_ontology.semantic.embed.build_semantic_embedder",
            return_value=embedder,
        ),
    ):
        assert embed_semantic_database("events") == 2

    embedder.embed_term.assert_called_once_with(term, [attr])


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


def test_bedrock_semantic_embedding_does_not_require_an_nvidia_key(
    monkeypatch,
) -> None:
    embedder = MagicMock()
    monkeypatch.setattr("auto_ontology.semantic.embed.resolve", lambda *_: "")
    monkeypatch.setattr(
        "auto_ontology.semantic.embed.model_provider", lambda _: "bedrock"
    )
    monkeypatch.setattr(
        "auto_ontology.semantic.embed.SemanticEmbedder", lambda **_: embedder
    )
    monkeypatch.setattr(
        "auto_ontology.semantic.embed.get_semantic_vdb", lambda **_: MagicMock()
    )

    assert build_semantic_embedder("events", reset=False) is embedder
