# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression for mapping a generated description onto both storage IDs."""

import pytest

from auto_ontology.semantic import attribute_descriptions, deterministic
from auto_ontology.semantic.models import ColumnDescriptionResult


@pytest.mark.parametrize(
    ("extra", "reply", "expected"),
    [
        ({}, [("amount_display", "Display format")], {}),
        ({}, [("amount (derived)", "Derived amount")], {}),
        (
            {},
            [("amount_display", "Display format"), ("amount", "Billed amount")],
            {"amount": "Billed amount"},
        ),
        (
            {},
            [("amount (DECIMAL(8,2))", "Alias text"), ("amount", "Exact text")],
            {"amount": "Exact text"},
        ),
        (
            {},
            [("amount (decimal(8,2))", "Billed amount")],
            {"amount": "Billed amount"},
        ),
        ({}, [("Amount (DECIMAL(8,2))", "Non-exact column name")], {}),
        (
            {"rate (tax)": "TIMESTAMP (6) WITH TIME ZONE"},
            [("rate (tax) (timestamp (6) with time zone)", "Effective time")],
            {"rate (tax)": "Effective time"},
        ),
        (
            {"amount (DECIMAL(8,2))": "TEXT"},
            [("amount (DECIMAL(8,2))", "Physical column")],
            {"amount (DECIMAL(8,2))": "Physical column"},
        ),
        (
            {"amount (DECIMAL(8,2))": "TEXT"},
            [("amount (decimal(8,2))", "Ambiguous label")],
            {},
        ),
        (
            {"amount_display": "TEXT"},
            [("amount_display", "Formatted amount"), ("amount", "Billed amount")],
            {"amount_display": "Formatted amount", "amount": "Billed amount"},
        ),
    ],
    ids=[
        "unknown-prefix",
        "invented-type",
        "unknown-before-exact",
        "alias-before-exact",
        "type-casing",
        "physical-name-casing",
        "parenthesized-name-and-type",
        "physical-name-over-alias",
        "ambiguous-casefold-alias",
        "requested-prefix-neighbor",
    ],
)
def test_generated_descriptions_bind_both_writers(
    monkeypatch: pytest.MonkeyPatch,
    extra: dict[str, str],
    reply: list[tuple[str, str]],
    expected: dict[str, str],
) -> None:
    types = {"amount": "DECIMAL(8,2)", **extra}
    ids = {name: i for i, name in enumerate(types)}
    result = ColumnDescriptionResult.model_validate(
        {
            "descriptions": [
                {"column_name": name, "description": description}
                for name, description in reply
            ]
        }
    )
    catalog_writes: dict[str, str] = {}
    attribute_writes: dict[str, str] = {}

    def catalog_store(table_id: str, descriptions: dict[str, str]) -> list[str]:
        assert table_id == "billing-table"
        catalog_writes.update(descriptions)
        return [f"column-{ids[name]}" for name in descriptions]

    def attr_store(descriptions: dict[str, str]) -> int:
        attribute_writes.update(descriptions)
        return len(descriptions)

    monkeypatch.setattr(deterministic, "get_llm_client", lambda **_: object())
    monkeypatch.setattr(
        deterministic, "invoke_with_structured_output", lambda *_: result
    )
    monkeypatch.setattr(deterministic, "store_column_descriptions", catalog_store)
    monkeypatch.setattr(deterministic, "refresh_catalog_embeddings", lambda *_: None)
    monkeypatch.setattr(
        attribute_descriptions, "store_attribute_descriptions", attr_store
    )

    physical = [
        {"id": f"column-{ids[name]}", "name": name, "data_type": dtype}
        for name, dtype in types.items()
    ]
    semantic = [
        {
            "attribute_id": f"attribute-{ids[name]}",
            "column_id": f"column-{ids[name]}",
            "column_name": name,
            "table_name": "billing",
            "term_name": "Billing",
            "data_type": dtype,
        }
        for name, dtype in types.items()
    ]
    assert set(
        deterministic.fill_missing_column_descriptions("billing-table", physical)
    ) == set(expected)
    assert attribute_descriptions._describe_batch(semantic, {}, {}) == len(expected)
    assert catalog_writes == expected
    assert attribute_writes == {
        f"attribute-{ids[name]}": text for name, text in expected.items()
    }
