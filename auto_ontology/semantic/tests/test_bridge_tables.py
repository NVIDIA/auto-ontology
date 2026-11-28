# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for bridge-table semantic orchestration."""

from unittest.mock import patch

from auto_ontology.semantic.bridge_tables import build_bridge_tables_sql_attributes


def test_structural_bridge_is_marked_before_downstream_skip() -> None:
    candidate = {
        "table_id": "bridge-id",
        "table_name": "order_product",
        "schema_name": "public",
        "fk_pairs": [],
    }

    with (
        patch(
            "auto_ontology.semantic.bridge_tables.fetch_bridge_table_candidates",
            return_value=[candidate],
        ),
        patch(
            "auto_ontology.semantic.bridge_tables.mark_table_as_junction"
        ) as mock_mark,
        patch(
            "auto_ontology.semantic.bridge_tables._target_terms_for_bridge",
            return_value=[],
        ),
        patch(
            "auto_ontology.semantic.bridge_tables._generate_bridge_sql_attribute"
        ) as generate,
    ):
        created = build_bridge_tables_sql_attributes("warehouse")

    assert created == 0
    mock_mark.assert_called_once_with("bridge-id")
    generate.assert_not_called()


def test_one_lost_reply_does_not_end_the_step_for_the_other_bridge_tables() -> None:
    from types import SimpleNamespace

    from auto_ontology.utils.llm_invoke import StructuredOutputError

    candidates = [
        {"table_id": f"id-{n}", "table_name": f"bridge_{n}", "fk_pairs": []}
        for n in range(3)
    ]
    proposal = SimpleNamespace(name="n", description="d", expression="SELECT 1")
    answers = [StructuredOutputError("did not validate"), proposal, proposal]
    asked: list[str] = []

    def generate(candidate: dict) -> object:
        asked.append(candidate["table_id"])
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    with (
        patch(
            "auto_ontology.semantic.bridge_tables.fetch_bridge_table_candidates",
            return_value=candidates,
        ),
        patch("auto_ontology.semantic.bridge_tables.mark_table_as_junction"),
        patch(
            "auto_ontology.semantic.bridge_tables._target_terms_for_bridge",
            return_value=[{"term_id": "t"}],
        ),
        patch(
            "auto_ontology.semantic.bridge_tables._generate_bridge_sql_attribute",
            side_effect=generate,
        ),
        patch(
            "auto_ontology.semantic.bridge_tables._pick_owner_term_id",
            return_value="t",
        ),
        patch("auto_ontology.semantic.bridge_tables.create_sql_attribute"),
    ):
        created = build_bridge_tables_sql_attributes("warehouse")

    assert asked == ["id-0", "id-1", "id-2"]
    assert created == 2
