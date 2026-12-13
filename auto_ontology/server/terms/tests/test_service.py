# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Term service orchestration."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from unittest.mock import MagicMock, call, patch

import pytest

from auto_ontology.server.terms import service


@pytest.fixture(autouse=True)
def _no_store_transaction() -> Iterator[None]:
    """The DAL is mocked, so the write transaction must not open a connection."""
    with patch.object(service, "write_transaction", nullcontext):
        yield


@patch("auto_ontology.dal.attributes.update_column_attribute")
@patch("auto_ontology.dal.attributes.fetch_column_attribute_column")
def test_sample_values_are_refused_before_any_metadata_is_written(
    mock_fetch_column: MagicMock,
    mock_update: MagicMock,
) -> None:
    """A refused sample value must not leave a renamed attribute behind.

    The name is written by a different Neo4j statement than the samples, so
    checking the Column's type only at the sample write would commit the
    rename and then answer 422.
    """
    mock_fetch_column.return_value = {"id": "col-1", "data_type": "integer"}

    with pytest.raises(ValueError, match="integer"):
        service.update_column_attribute(
            "term-1",
            "attr-1",
            name="Renamed",
            sample_values=["abc"],
        )

    mock_update.assert_not_called()


@patch("auto_ontology.dal.attributes.update_column_attribute")
@patch("auto_ontology.dal.attributes.fetch_column_attribute_column")
def test_a_missing_attribute_still_answers_not_found(
    mock_fetch_column: MagicMock,
    mock_update: MagicMock,
) -> None:
    """With no Column to read a type from, the write decides — a 404, not a 422."""
    mock_fetch_column.return_value = None
    mock_update.return_value = None

    assert (
        service.update_column_attribute("term-1", "attr-1", sample_values=["abc"])
        is None
    )


def _updated_row(**extra: object) -> dict[str, object]:
    return {
        "id": "attr-1",
        "name": "Total",
        "description": "Long attribute description",
        "column_description": "Order total",
        "family_prefix": "NEW_",
        "term_name": "Order",
        "source_column": "total",
        "sample_values": "[10]",
        "database_name": "shop",
        **extra,
    }


@patch.object(service, "build_semantic_embedder")
@patch("auto_ontology.dal.attributes.update_column_attribute")
def test_a_description_edit_does_not_re_embed_the_attribute(
    mock_update: MagicMock,
    mock_embedder: MagicMock,
) -> None:
    mock_update.return_value = _updated_row()

    row = service.update_column_attribute("term-1", "attr-1", description="New text")

    assert row["sample_values"] == ["10"]
    mock_embedder.assert_not_called()


@patch.object(service, "build_semantic_embedder")
@patch("auto_ontology.dal.attributes.update_column_attribute")
def test_a_rename_re_embeds_from_the_column_description(
    mock_update: MagicMock,
    mock_embedder: MagicMock,
) -> None:
    mock_update.return_value = _updated_row(name="Order Total")
    embedder = mock_embedder.return_value

    service.update_column_attribute("term-1", "attr-1", name="Order Total")

    embedder.vdb.delete_by_id.assert_called_once_with("attr-1")
    (_, (attr,)) = embedder.embed_term.call_args.args
    assert attr["column_description"] == "Order total"
    assert attr["family_prefix"] == "NEW_"
    assert "description" not in attr


@patch.object(service, "get_embed_params")
@patch.object(service.sql_attr_dal, "fetch_sql_attributes_by_term_id", return_value=[])
@patch.object(service, "build_semantic_embedder")
@patch.object(service.terms_dal, "fetch_term_and_column_attributes_for_embedding")
def test_a_rename_retries_dependent_vectors_after_a_concurrent_description_edit(
    mock_fetch: MagicMock,
    mock_embedder: MagicMock,
    _mock_sql_attrs: MagicMock,
    _mock_params: MagicMock,
) -> None:
    term = {"id": "term-1", "name": "Renamed", "description": "Old description"}
    current = {**term, "description": "New description"}
    attrs = [{"id": "attr-1", "term_name": "Renamed"}]
    mock_fetch.side_effect = [(term, attrs), (current, attrs)]
    replace = mock_embedder.return_value.replace_term
    replace.side_effect = [service.TermEmbeddingChanged(), None]

    service.refresh_term_embeddings("term-1", refresh_dependent_attrs=True)

    assert replace.call_args_list == [
        call(term, attrs, all_sources=True),
        call(current, attrs, all_sources=True),
    ]
