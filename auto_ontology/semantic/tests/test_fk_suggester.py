# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for deterministic fallbacks in FK suggestion."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from auto_ontology.semantic.fk_suggester import (
    _format_sample_values,
    suggest_potential_foreign_keys,
)
from auto_ontology.semantic.models import FkAndPkResult, PotentialFkSuggestion


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(
        fk_suggestions=[],
        pk_column_names=[],
        is_junction_table=True,
        junction_table_rationale="One row associates an order and a product.",
    ),
)
def test_wide_declared_fk_table_is_classified_without_suggestion_candidates(
    mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    table = {
        "id": "line",
        "name": "order_product",
        "schema_name": "public",
        "pk": ["id"],
    }
    ctx = {
        "columns": [
            {"name": "id", "data_type": "integer"},
            {"name": "order_id", "data_type": "integer"},
            {"name": "product_id", "data_type": "integer"},
        ],
        "fks": [
            {"source_column": "order_id", "target_table": "orders"},
            {"source_column": "product_id", "target_table": "products"},
        ],
    }

    result = suggest_potential_foreign_keys(table, ctx)

    assert result.is_junction_table is True
    assert result.junction_table_rationale.startswith("One row associates")
    prompt = mock_invoke.call_args.args[1][1].content
    assert "order_id -> orders" in prompt
    assert "product_id -> products" in prompt
    assert "Candidate columns:\n  (none)" in prompt


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(
        fk_suggestions=[],
        pk_column_names=[],
        is_junction_table=False,
        junction_table_rationale="A one-parent descriptive extension.",
    ),
)
def test_satellite_classification_stays_false_and_prompt_is_conservative(
    mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    table = {"id": "profile", "name": "customer_profile", "schema_name": "public"}
    ctx = {
        "columns": [
            {"name": "customer_id", "data_type": "integer"},
            {"name": "preference", "data_type": "text"},
            {"name": "updated_at", "data_type": "timestamp"},
        ],
        "fks": [{"source_column": "customer_id", "target_table": "customers"}],
    }

    result = suggest_potential_foreign_keys(table, ctx)

    assert result.is_junction_table is False
    system_prompt = mock_invoke.call_args.args[1][0].content
    assert "satellite, extension, or detail table with one parent FK" in system_prompt
    assert "Multiple foreign keys alone do not make a table a junction" in system_prompt


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(fk_suggestions=[], pk_column_names=[]),
)
def test_non_unique_uuid_columns_suggested(
    _mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    table = {"id": "t1", "name": "events", "schema_name": "public"}
    ctx = {
        "columns": [
            {"name": "owner_uuid", "data_type": "uuid"},
            {"name": "external_uuid", "data_type": "uuid"},
            {"name": "vendor_code", "data_type": "varchar"},
        ],
        "fks": [],
    }
    profiling = {
        "owner_uuid": {"sample_values": ["u1", "u1", "u2"], "is_unique": False},
        "external_uuid": {"sample_values": ["u1", "u2"], "is_unique": True},
        "vendor_code": {"sample_values": ["A", "A", "B"], "is_unique": False},
    }

    result = suggest_potential_foreign_keys(table, ctx, profiling)
    suggested = {s.column_name for s in result.suggestions}

    # Non-unique uuid column is suggested by the fallback.
    assert "owner_uuid" in suggested
    # Unique uuid column is not (likely a key, not a many-to-one FK).
    assert "external_uuid" not in suggested
    # Non-uuid types are left to the LLM, not the deterministic fallback.
    assert "vendor_code" not in suggested

    messages = _mock_invoke.call_args.args[1]
    prompt = messages[1].content
    assert "owner_uuid (uuid) [is_unique: false]" in prompt
    assert "external_uuid (uuid) [is_unique: true]" in prompt
    assert "vendor_code (varchar) [is_unique: false]" in prompt


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(fk_suggestions=[], pk_column_names=["owner_uuid"]),
)
def test_non_unique_uuid_cannot_be_inferred_as_primary_key(
    _mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    table = {"id": "t1", "name": "events", "schema_name": "public"}
    ctx = {
        "columns": [{"name": "owner_uuid", "data_type": "uuid"}],
        "fks": [],
    }
    profiling = {
        "owner_uuid": {"sample_values": ["u1", "u1"], "is_unique": False},
    }

    result = suggest_potential_foreign_keys(table, ctx, profiling)

    assert [suggestion.column_name for suggestion in result.suggestions] == [
        "owner_uuid"
    ]
    assert result.pk_column_names == []


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(
        fk_suggestions=[], pk_column_names=["event_key", "invented"]
    ),
)
def test_inferred_primary_key_names_are_returned(
    _mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    table = {"id": "t1", "name": "events", "schema_name": "public"}
    ctx = {
        "columns": [
            {"name": "event_key", "data_type": "uuid"},
            {"name": "owner_uuid", "data_type": "uuid"},
        ],
        "fks": [],
    }
    profiling = {"event_key": {"sample_values": ["e1", "e2"], "is_unique": True}}

    result = suggest_potential_foreign_keys(table, ctx, profiling)

    assert result.pk_column_names == ["event_key"]


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(fk_suggestions=[], pk_column_names=[]),
)
def test_uuid_without_profiling_not_suggested(
    _mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    table = {"id": "t1", "name": "events", "schema_name": "public"}
    ctx = {
        "columns": [{"name": "owner_uuid", "data_type": "uuid"}],
        "fks": [],
    }

    # No profiling -> is_unique unknown -> not suggested by the fallback.
    result = suggest_potential_foreign_keys(table, ctx, None)
    assert result.suggestions == []

    messages = _mock_invoke.call_args.args[1]
    assert "is_unique:" not in messages[1].content


@pytest.mark.parametrize(
    "nominated", [[], ["tenant_uuid"], ["tenant_uuid", "item_uuid"]]
)
def test_declared_uuid_parts_require_explicit_nomination(nominated: list[str]) -> None:
    """Repeated composite parts stay candidates, but cannot trigger UUID fallback."""
    table = {"name": "synthetic_items", "pk": ["tenant_uuid", "item_uuid"]}
    columns = [
        {"name": name, "data_type": dtype}
        for name, dtype in [
            ("tenant_uuid", "uuid"),
            ("item_uuid", "UUID"),
            ("owner_uuid", "uuid"),
            ("unique_uuid", "uuid"),
            ("unknown_uuid", "uuid"),
            ("code", "text"),
            ("known_uuid", "uuid"),
            ("target_uuid", "uuid"),
        ]
    ]
    columns[-1]["is_foreign_key_target"] = True
    ctx = {"columns": columns, "fks": [{"source_column": "known_uuid"}]}
    profiling = {
        col["name"]: {"is_unique": False}
        for col in columns
        if col["name"] not in {"unique_uuid", "unknown_uuid"}
    }
    profiling["unique_uuid"] = {"is_unique": True}
    response = FkAndPkResult(
        fk_suggestions=[
            PotentialFkSuggestion(column_name=name, rationale="explicit role")
            for name in nominated
        ],
        pk_column_names=[],
    )
    with (
        patch("auto_ontology.semantic.fk_suggester.get_llm_client"),
        patch(
            "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
            return_value=response,
        ) as invoke,
    ):
        result = suggest_potential_foreign_keys(table, ctx, profiling)

    assert [s.column_name for s in result.suggestions] == nominated + ["owner_uuid"]
    assert all(
        s.rationale == "explicit role" for s in result.suggestions[: len(nominated)]
    )
    candidates = invoke.call_args.args[1][1].content.split("Candidate columns:\n", 1)[1]
    assert "tenant_uuid" in candidates and "item_uuid" in candidates
    assert "  - known_uuid (" not in candidates
    assert "  - target_uuid (" not in candidates


def test_format_sample_values_handles_legacy_json_string_and_native_list() -> None:
    # Legacy Column nodes still store sample_values as a JSON string.
    assert _format_sample_values('["a", "b", "b"]') == "samples: a, b, b"
    # Current writers store a native list.
    assert _format_sample_values(["a", "b", "b"]) == "samples: a, b, b"
    assert _format_sample_values(None) == ""
    assert _format_sample_values([]) == ""
    assert _format_sample_values(["a", None, "b"]) == "samples: a, b"
    assert _format_sample_values('["a", null, "b"]') == "samples: a, b"


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(fk_suggestions=[], pk_column_names=[]),
)
def test_candidate_column_samples_included_regardless_of_stored_shape(
    _mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    table = {"id": "t1", "name": "events", "schema_name": "public"}
    ctx = {
        "columns": [
            # Legacy JSON-string shape.
            {
                "name": "legacy_col",
                "data_type": "varchar",
                "sample_values": '["x", "y"]',
            },
            # Current native-list shape.
            {
                "name": "current_col",
                "data_type": "varchar",
                "sample_values": ["x", "y"],
            },
        ],
        "fks": [],
    }

    suggest_potential_foreign_keys(table, ctx)

    prompt = _mock_invoke.call_args.args[1][1].content
    assert "legacy_col (varchar) [samples: x, y]" in prompt
    assert "current_col (varchar) [samples: x, y]" in prompt


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(fk_suggestions=[], pk_column_names=[]),
)
def test_declared_fk_target_is_not_suggested(
    mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    table = {"id": "players", "name": "players", "schema_name": "public"}
    ctx = {
        "columns": [
            {
                "name": "playerID",
                "data_type": "varchar",
                "is_foreign_key_target": True,
            },
            {"name": "team_id", "data_type": "integer"},
        ],
        "fks": [],
    }

    result = suggest_potential_foreign_keys(table, ctx)

    assert result.suggestions == []
    prompt = mock_invoke.call_args.args[1][1].content
    all_columns, candidates = prompt.split("Candidate columns:\n", 1)
    assert "playerID" in all_columns
    assert "playerID" not in candidates
    assert "team_id" in candidates


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(
        fk_suggestions=[
            PotentialFkSuggestion(column_name="legacy_ref"),
            PotentialFkSuggestion(column_name="customer_id"),
        ],
        pk_column_names=["row_key"],
        not_useful_column_names=[" legacy_ref ", "row_key", "no_such_column"],
    ),
)
def test_not_useful_columns_are_kept_to_real_columns_and_never_keys(
    mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    table = {"id": "t1", "name": "orders", "schema_name": "public"}
    ctx = {
        "columns": [
            {"name": "row_key", "data_type": "integer"},
            {"name": "customer_id", "data_type": "integer"},
            {
                "name": "legacy_ref",
                "data_type": "integer",
                "description": "Not useful.",
            },
        ],
        "fks": [],
    }

    result = suggest_potential_foreign_keys(table, ctx)

    assert result.not_useful_column_names == ["legacy_ref", "row_key"]
    assert [s.column_name for s in result.suggestions] == ["customer_id"]
    assert result.pk_column_names == []
    system_prompt = mock_invoke.call_args.args[1][0].content
    assert "not_useful_column_names" in system_prompt


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=None,
)
def test_a_failed_call_leaves_not_useful_unknown(
    _mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    table = {"id": "t1", "name": "orders", "schema_name": "public"}
    ctx = {
        "columns": [
            {"name": "a", "data_type": "integer"},
            {"name": "b", "data_type": "integer"},
            {"name": "c", "data_type": "integer"},
        ],
        "fks": [],
    }

    assert suggest_potential_foreign_keys(table, ctx).not_useful_column_names is None


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=None,
)
def test_failed_model_call_marks_detection_failed(
    _mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    """A failed call is unknown, not a table without foreign keys (#1112)."""
    table = {"id": "b", "name": "batting", "schema_name": "main", "pk": []}
    ctx = {
        "columns": [
            {"name": "player_id", "data_type": "text"},
            {"name": "team_id", "data_type": "text"},
        ],
        "fks": [],
    }

    result = suggest_potential_foreign_keys(table, ctx)

    assert result.detection_failed is True
    assert result.suggestions == []


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(
        not_useful_column_names=["id", "uuid", "set_code", "scryfall_id"],
    ),
)
def test_declared_keys_are_never_flagged_not_useful(
    _mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    table = {"id": "t1", "name": "cards", "schema_name": "public", "pk": ["id"]}
    ctx = {
        "columns": [
            {"name": "id", "data_type": "integer"},
            {"name": "uuid", "data_type": "text", "is_foreign_key_target": True},
            {"name": "set_code", "data_type": "text"},
            {"name": "scryfall_id", "data_type": "text"},
        ],
        "fks": [{"source_column": "set_code", "target_table": "sets"}],
    }

    result = suggest_potential_foreign_keys(table, ctx)

    assert result.not_useful_column_names == ["scryfall_id"]


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(
        fk_suggestions=[
            PotentialFkSuggestion(column_name="raceId", rationale="names races"),
            PotentialFkSuggestion(column_name="driverId", rationale="names drivers"),
        ],
        pk_column_names=[],
        is_junction_table=False,
        junction_table_rationale="One row per lap of a driver in a race.",
    ),
)
def test_composite_primary_key_parts_can_be_suggested(
    mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    """Each part of a composite key may reference another table (#1114)."""
    table = {
        "id": "lt",
        "name": "lapTimes",
        "schema_name": "main",
        "pk": ["raceId", "driverId", "lap"],
    }
    ctx = {
        "columns": [
            {"name": "raceId", "data_type": "integer"},
            {"name": "driverId", "data_type": "integer"},
            {"name": "lap", "data_type": "integer"},
            {"name": "milliseconds", "data_type": "integer"},
        ],
        "fks": [],
    }

    result = suggest_potential_foreign_keys(table, ctx)

    assert [s.column_name for s in result.suggestions] == ["raceId", "driverId"]
    prompt = mock_invoke.call_args.args[1][1].content
    assert (
        "Primary key columns (composite; a part may still be a foreign key): "
        "driverId, lap, raceId" in prompt
    )
    candidates = prompt.split("Candidate columns:\n", 1)[1]
    assert "raceId" in candidates and "lap" in candidates


@patch(
    "auto_ontology.semantic.fk_suggester.get_llm_client",
    return_value=MagicMock(),
)
@patch(
    "auto_ontology.semantic.fk_suggester.invoke_with_structured_output",
    return_value=FkAndPkResult(
        fk_suggestions=[
            PotentialFkSuggestion(column_name="customer_id", rationale="own key"),
            PotentialFkSuggestion(column_name="region_id", rationale="names region"),
        ],
        pk_column_names=[],
        is_junction_table=False,
        junction_table_rationale="",
    ),
)
def test_single_column_primary_key_is_still_not_a_candidate(
    mock_invoke: MagicMock,
    _mock_client: MagicMock,
) -> None:
    table = {
        "id": "c",
        "name": "customer",
        "schema_name": "main",
        "pk": ["customer_id"],
    }
    ctx = {
        "columns": [
            {"name": "customer_id", "data_type": "integer"},
            {"name": "region_id", "data_type": "integer"},
            {"name": "name", "data_type": "text"},
        ],
        "fks": [],
    }

    result = suggest_potential_foreign_keys(table, ctx)

    assert [s.column_name for s in result.suggestions] == ["region_id"]
    prompt = mock_invoke.call_args.args[1][1].content
    assert "Primary key columns (exclude from suggestions): customer_id" in prompt
    candidates = prompt.split("Candidate columns:\n", 1)[1]
    assert "customer_id" not in candidates
