# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Extension-table detection, on hand-built candidate rows with the LLM mocked."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from auto_ontology.semantic.extension_tables import (
    _describe_table,
    accept_extensions,
    resolve_extension_tables,
    shortlist_parents,
)
from auto_ontology.semantic.models import ExtensionParentSelection

_MODULE = "auto_ontology.semantic.extension_tables"


def _row(
    name: str,
    *,
    pk_column: str = "id",
    values: str | None = None,
    attribute_ids: list[str] | None = None,
    protected: bool = False,
) -> dict[str, Any]:
    return {
        "table_id": f"t:{name}",
        "table_name": name,
        "schema_id": "dw",
        "schema_name": "dw",
        "description": None,
        "pk_column_id": f"c:{name}.{pk_column}",
        "pk_column": pk_column,
        "data_type": "text",
        "distinct_values": values,
        "attribute_ids": attribute_ids
        if attribute_ids is not None
        else [f"a:{name}.{pk_column}"],
        "protected": protected,
        "key_attribute_id": f"a:{name}.{pk_column}",
    }


def _names(rows: list[dict[str, Any]]) -> list[str]:
    return [row["table_name"] for row in rows]


def test_shortlist_matches_names_without_derivation_affixes() -> None:
    table = _row("dim_customer")
    candidates = [table, _row("customers"), _row("orders"), _row("customer_notes")]

    assert _names(shortlist_parents(table, candidates, {})) == ["customers"]


def test_shortlist_offers_a_parent_whose_name_the_table_adds_to() -> None:
    table = _row("customer_profile")
    candidates = [table, _row("customers"), _row("profile_customer_history")]

    assert _names(shortlist_parents(table, candidates, {})) == ["customers"]


def test_shortlist_refuses_an_added_name_whose_key_names_its_own_entity() -> None:
    table = _row("driverStandings", pk_column="driverStandingsId", values="[1, 2, 3]")
    parent = _row("drivers", pk_column="driverId", values="[1, 2, 3, 4]")

    assert shortlist_parents(table, [table, parent], {}) == []


def test_shortlist_keeps_an_added_name_whose_key_names_the_parent_entity() -> None:
    table = _row("customer_profile", pk_column="customer_id")
    candidates = [table, _row("customers")]

    assert _names(shortlist_parents(table, candidates, {})) == ["customers"]


def test_shortlist_value_evidence_overrides_a_key_naming_its_own_entity() -> None:
    table = _row(
        "customer_profile", pk_column="profile_id", values='["C-100", "C-200"]'
    )
    parent = _row("customers", values='["C-100", "C-200", "C-300"]')

    (picked,) = shortlist_parents(table, [table, parent], {})

    assert picked["table_name"] == "customers"
    assert picked["values_contained"] is True


def test_shortlist_same_entity_names_ignore_key_name_differences() -> None:
    table = _row("dim_customer", pk_column="profile_id")
    candidates = [table, _row("customers")]

    assert _names(shortlist_parents(table, candidates, {})) == ["customers"]


def test_shortlist_offers_a_parent_whose_key_values_hold_the_tables() -> None:
    table = _row("crm_accounts", values='["ACC-001", "ACC-002"]')
    holder = _row("clients", values='["ACC-001", "ACC-002", "ACC-003"]')
    stranger = _row("vendors", values='["VEN-001", "VEN-002"]')

    (picked,) = shortlist_parents(table, [table, holder, stranger], {})

    assert picked["table_name"] == "clients"
    assert picked["values_contained"] is True


def test_shortlist_ignores_values_too_short_to_tell_apart() -> None:
    table = _row("crm_accounts", values="[1, 2, 3]")
    holder = _row("clients", values="[1, 2, 3, 4]")

    assert shortlist_parents(table, [table, holder], {}) == []


def test_shortlist_ranks_exact_names_before_added_names_and_values() -> None:
    table = _row("customer_clean", values='["C-100", "C-200"]')
    candidates = [
        _row("people", values='["C-100", "C-200"]'),
        _row("customer"),
    ]

    assert _names(shortlist_parents(table, candidates, {})) == ["customer", "people"]


def test_shortlist_excludes_twins_in_other_term_families() -> None:
    table = _row("NEW_ROOMS", values='["R-101", "R-102"]')
    twin = _row("OLD_ROOMS", values='["R-101", "R-102", "R-103"]')
    families = {
        "t:NEW_ROOMS": {("f:new", "ROOMS")},
        "t:OLD_ROOMS": {("f:old", "ROOMS")},
    }
    rooms = _row("ROOMS")

    assert _names(shortlist_parents(table, [table, twin, rooms], families)) == ["ROOMS"]


def test_accept_refuses_mutual_picks_and_chains() -> None:
    decisions = {"a": "b", "b": "a", "c": "d", "d": "e", "f": "g"}

    assert accept_extensions(decisions) == {"d": "e", "f": "g"}


def _resolve(
    rows: list[dict[str, Any]], selection: ExtensionParentSelection | None
) -> tuple[int, MagicMock, MagicMock]:
    embedder = MagicMock()
    with (
        patch(f"{_MODULE}.fetch_extension_candidates", return_value=rows),
        patch(f"{_MODULE}.fetch_table_families", return_value=[]),
        patch(f"{_MODULE}.fetch_family_candidates", return_value=[]),
        patch(f"{_MODULE}.get_llm_client"),
        patch(f"{_MODULE}.invoke_with_structured_output", return_value=selection),
        patch(
            f"{_MODULE}.demote_extension_key",
            side_effect=lambda column_id, ids, parent_id, **_: list(ids),
        ) as delete,
    ):
        count = resolve_extension_tables("warehouse", embedder)
    return count, delete, embedder


def test_resolve_points_a_confirmed_extension_at_its_parent() -> None:
    rows = [_row("customers", protected=True), _row("dim_customer")]
    selection = ExtensionParentSelection(
        parent_table_id="t:customers", rationale="dimension over customers"
    )

    count, delete, embedder = _resolve(rows, selection)

    assert count == 1
    delete.assert_called_once_with(
        "c:dim_customer.id",
        ["a:dim_customer.id"],
        "a:customers.id",
        rationale="dimension over customers",
    )
    embedder.vdb.delete_by_id.assert_called_once_with("a:dim_customer.id")


def test_resolve_never_demotes_a_key_that_names_its_own_entity() -> None:
    rows = [
        _row("results", pk_column="resultId", values="[1, 2, 3, 4]", protected=True),
        _row(
            "constructorResults",
            pk_column="constructorResultsId",
            values="[1, 2, 3]",
        ),
    ]
    selection = ExtensionParentSelection(
        parent_table_id="t:results", rationale="results of constructors"
    )

    count, delete, embedder = _resolve(rows, selection)

    assert count == 0
    delete.assert_not_called()
    embedder.vdb.delete_by_id.assert_not_called()


def test_resolve_skips_an_extension_whose_edge_is_refused() -> None:
    rows = [_row("customers", protected=True), _row("dim_customer")]
    embedder = MagicMock()
    with (
        patch(f"{_MODULE}.fetch_extension_candidates", return_value=rows),
        patch(f"{_MODULE}.fetch_table_families", return_value=[]),
        patch(f"{_MODULE}.fetch_family_candidates", return_value=[]),
        patch(f"{_MODULE}.get_llm_client"),
        patch(
            f"{_MODULE}.invoke_with_structured_output",
            return_value=ExtensionParentSelection(parent_table_id="t:customers"),
        ),
        patch(f"{_MODULE}.demote_extension_key", side_effect=ValueError("refused")),
    ):
        count = resolve_extension_tables("warehouse", embedder)

    assert count == 0
    embedder.vdb.delete_by_id.assert_not_called()


def test_resolve_deletes_nothing_when_the_llm_declines() -> None:
    rows = [_row("customers", protected=True), _row("dim_customer")]

    count, delete, embedder = _resolve(
        rows, ExtensionParentSelection(parent_table_id=None)
    )

    assert count == 0
    delete.assert_not_called()
    embedder.vdb.delete_by_id.assert_not_called()


def test_resolve_discards_a_parent_outside_the_shortlist() -> None:
    rows = [_row("customers", protected=True), _row("dim_customer"), _row("orders")]

    count, delete, _ = _resolve(
        rows, ExtensionParentSelection(parent_table_id="t:orders")
    )

    assert count == 0
    delete.assert_not_called()


def test_resolve_never_demotes_a_protected_table() -> None:
    rows = [_row("customers"), _row("dim_customer", protected=True)]

    count, delete, _ = _resolve(
        rows, ExtensionParentSelection(parent_table_id="t:customers")
    )

    assert count == 0
    delete.assert_not_called()


@pytest.mark.parametrize("stale", ["crm_accounts", "clients"])
def test_shortlist_claims_no_containment_on_stale_values(stale: str) -> None:
    table = _row("crm_accounts", values='["ACC-001", "ACC-002"]')
    holder = _row("clients", values='["ACC-001", "ACC-002", "ACC-003"]')
    for row in (table, holder):
        row["distinct_values_stale"] = row["table_name"] == stale

    (picked,) = shortlist_parents(table, [table, holder], {})

    assert picked["table_name"] == "clients"
    assert picked["values_contained"] is False


def test_stale_key_values_are_not_shown_to_the_model() -> None:
    row = _row("clients", values='["ACC-001"]')
    assert "ACC-001" in _describe_table(row, [])
    assert "ACC-001" not in _describe_table({**row, "distinct_values_stale": True}, [])
