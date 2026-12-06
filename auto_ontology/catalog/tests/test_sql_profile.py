# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structural SQL categories used by the Exploration details panel."""

from __future__ import annotations

from auto_ontology.catalog.parsers.sql_profile import classify_sql


def test_classifies_direct_join() -> None:
    profile = classify_sql(
        "SELECT * FROM orders o JOIN customers c ON o.customer_id = c.id"
    )
    assert profile is not None
    assert profile.operation == "SELECT"
    assert profile.patterns == ("DIRECT_JOIN",)
    assert profile.join_count == 1
    assert profile.source_tables == ("customers", "orders")


def test_classifies_membership_without_calling_it_a_join() -> None:
    profile = classify_sql(
        "SELECT * FROM orders WHERE customer_id IN (SELECT id FROM customers)"
    )
    assert profile is not None
    assert profile.patterns == ("MEMBERSHIP",)
    assert profile.join_count == 0
    assert profile.membership_count == 1


def test_classifies_union_and_cte_pipeline() -> None:
    profile = classify_sql(
        "WITH recent AS (SELECT id FROM orders) "
        "SELECT id FROM recent UNION ALL SELECT id FROM archived"
    )
    assert profile is not None
    assert profile.operation == "SET_OPERATION"
    assert "CTE_PIPELINE" in profile.patterns
    assert "UNION_COMPATIBLE" in profile.patterns
    assert profile.cte_count == 1
    assert profile.union_count == 1


def test_classifies_insert_select_lineage_and_separates_target() -> None:
    profile = classify_sql("INSERT INTO summary SELECT * FROM events")
    assert profile is not None
    assert profile.operation == "INSERT_SELECT"
    assert profile.source_tables == ("events",)
    assert profile.target_tables == ("summary",)
    assert profile.patterns == ("LINEAGE_OR_MUTATION",)


def test_unparseable_sql_has_no_profile() -> None:
    assert classify_sql("SELECT FROM WHERE", ["postgres"]) is None


def test_profile_dialects_are_tried_in_order() -> None:
    profile = classify_sql("SELECT 1", ["not-a-dialect", "postgres"])
    assert profile is not None
    assert profile.operation == "SELECT"
    assert profile.patterns == ("TABLE_REFERENCE",)
