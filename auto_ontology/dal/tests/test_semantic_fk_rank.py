# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How a SEMANTIC_FK edge's stored evidence ranks it."""

from __future__ import annotations

import pytest

from auto_ontology.dal.attributes import semantic_fk_is_data_backed, semantic_fk_rank


def test_methods_rank_from_reviewed_to_unknown() -> None:
    ranked = [
        ("reviewed", None, None, None),
        ("declared", None, None, None),
        ("extension_key", None, None, None),
        ("value_confirmed", 0.95, 0.4, True),
        ("value_confirmed", 0.95, 0.4, None),
        ("value_match", 1.0, None, True),
        ("meaning_judged", 1.0, 0.3, True),
        ("llm_pick", None, 0.2, True),
        (None, None, None, None),
    ]

    assert sorted(ranked[::-1], key=lambda e: semantic_fk_rank(*e)) == ranked


def test_within_a_method_containment_then_distance_decide() -> None:
    ranked = [
        ("value_confirmed", 1.0, 0.5, True),
        ("value_confirmed", 0.9, 0.2, True),
        ("value_confirmed", 0.9, 0.4, True),
        ("value_confirmed", 0.9, None, True),
        ("value_confirmed", None, 0.1, True),
    ]

    assert sorted(ranked[::-1], key=lambda e: semantic_fk_rank(*e)) == ranked


def test_an_unknown_method_ranks_with_no_method() -> None:
    assert semantic_fk_rank("something_new") == semantic_fk_rank(None)


@pytest.mark.parametrize(
    ("method", "data_backed"),
    [
        ("reviewed", True),
        ("declared", True),
        ("extension_key", True),
        ("value_confirmed", True),
        ("value_match", True),
        ("meaning_judged", False),
        ("llm_pick", False),
        (None, False),
        ("something_new", False),
    ],
)
def test_only_edges_found_by_a_data_backed_method_count(method, data_backed) -> None:
    assert semantic_fk_is_data_backed(method) is data_backed
