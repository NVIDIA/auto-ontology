# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the pure helpers in auto_ontology.semantic.embed."""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import Mock

import pandas as pd
import pytest

from auto_ontology.semantic import embed
from auto_ontology.semantic.embed import _build_rows, _format_sample_values
from auto_ontology.semantic.embed_transport import EmbeddingDeadlineExceeded
from auto_ontology.utils.embedding import EmbedParams


def test_format_sample_values_handles_legacy_json_string_and_native_list() -> None:
    # Legacy Column nodes still store sample_values as a JSON string.
    assert _format_sample_values('["a", "b"]') == " Sample values: a, b."
    # Current writers store a native list.
    assert _format_sample_values(["a", "b"]) == " Sample values: a, b."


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


def test_retry_only_outstanding_nodes_and_read_current_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outstanding: dict[str, str] = {}
    vdb = Mock()
    vdb.replace_node_vectors.side_effect = lambda _database, records: len(records[0])
    embedder = embed.CompilerSemanticEmbedder(
        "shop",
        EmbedParams("model", "https://embedding.invalid", inference_batch_size=1),
        vdb,
    )
    terms = [{"id": "a", "name": "Order"}]
    attr = {
        "id": "b",
        "name": "Total",
        "term_name": "Order",
        "column_id": "column",
        "sample_values": ["old sample"],
    }

    def queue(_table_id: str, nodes: list[str]) -> dict[str, str]:
        outstanding.update(dict.fromkeys(nodes, "revision"))
        return outstanding.copy()

    def finish(_table_id: str, revisions: dict[str, str]) -> None:
        for node in revisions:
            outstanding.pop(node)

    monkeypatch.setattr(
        embed,
        "fetch_terms_and_attributes_for_table",
        lambda _, *, include_column_id: (terms, [attr]),
    )
    monkeypatch.setattr(embed, "pii_tagged_column_ids", lambda ids: set())
    monkeypatch.setattr(embed, "queue_embeddings", queue)
    monkeypatch.setattr(
        embed, "pending_embeddings", lambda _: {"table": outstanding.copy()}
    )
    monkeypatch.setattr(embed, "lock_embeddings", lambda _table, revisions: revisions)
    monkeypatch.setattr(embed, "finish_embeddings", finish)
    monkeypatch.setattr(embed, "write_transaction", nullcontext)
    request = Mock(side_effect=[[[1.0]], EmbeddingDeadlineExceeded(), [[2.0]]])
    monkeypatch.setattr(embed, "embed_compiler_batch", request)

    assert embedder.embed_table("table") == 1
    assert outstanding == {"b": "revision"}
    assert vdb.replace_node_vectors.call_count == 1

    attr["column_description"] = "updated"
    monkeypatch.setattr(embed, "pii_tagged_column_ids", lambda ids: set(ids))
    embedder.retry_pending()
    assert outstanding == {}
    assert vdb.replace_node_vectors.call_count == 2
    (text,) = request.call_args.args[0]
    assert "updated" in text
    assert "old sample" not in text
    assert "ColumnAttribute" in text


def test_catalog_retry_only_writes_its_database_and_does_not_send_pii(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_vdb, semantic_vdb = Mock(), Mock()
    data_vdb.replace_node_vectors.return_value = 1
    embedder = embed.CompilerSemanticEmbedder(
        "shop", EmbedParams("model", "https://embedding.invalid"), semantic_vdb
    )
    tables = pd.DataFrame(
        [{"id": "table", "table_schema": "public", "table_name": "orders"}]
    )
    columns = pd.DataFrame(
        [
            {
                "id": "column",
                "table_schema": "public",
                "table_name": "orders",
                "column_name": "contact",
                "sample_values": ["private data"],
            }
        ]
    )
    monkeypatch.setattr(embed, "get_data_vdb", lambda: data_vdb)
    monkeypatch.setattr(
        embed,
        "fetch_terms_and_attributes_for_table",
        lambda _, *, include_column_id: ([], []),
    )
    monkeypatch.setattr(
        embed,
        "fetch_tables_and_columns_by_node_ids",
        lambda _: (tables, columns, "shop"),
    )
    monkeypatch.setattr(embed, "pii_tagged_column_ids", lambda ids: set(ids))
    monkeypatch.setattr(
        embed, "pending_embeddings", lambda _: {"table": {"column": "r"}}
    )
    monkeypatch.setattr(embed, "lock_embeddings", lambda _table, revisions: revisions)
    finish = Mock()
    monkeypatch.setattr(embed, "finish_embeddings", finish)
    monkeypatch.setattr(embed, "write_transaction", nullcontext)
    request = Mock(return_value=[[1.0]])
    monkeypatch.setattr(embed, "embed_compiler_batch", request)

    embedder.retry_pending()

    (text,) = request.call_args.args[0]
    assert "contact" in text
    assert "private data" not in text
    database, [[record]] = data_vdb.replace_node_vectors.call_args.args
    assert database == "shop"
    assert record["metadata"]["id"] == "column"
    finish.assert_called_with("table", {"column": "r"})
    semantic_vdb.replace_node_vectors.assert_not_called()
