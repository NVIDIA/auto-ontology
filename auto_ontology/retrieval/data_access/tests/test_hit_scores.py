# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A hybrid hit is gated and compared by its own rules, a cosine hit by the old ones.

The cosine cases pin that nothing changed for ``VDB_SEARCH_MODE=semantic``;
the hybrid cases pin that the gate and the cosine-tuned cutoffs read a hybrid
hit's vector distance rather than its fused ordering -- a hit only BM25 found
must never look "close".
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from auto_ontology.retrieval.data_access.hit_scores import (
    cosine_distance,
    passes_relevance_gate,
    rank_score,
)
from auto_ontology.retrieval.entity_coverage.agents.coverage import (
    _filter_by_distance,
    _rank_candidates,
)
from auto_ontology.retrieval.text_to_sql.agents.candidates_retrieval import (
    _dedupe_best_score,
)


def _cosine(score: float, **extra: Any) -> dict:
    return {"score": score, **extra}


def _hybrid(
    fused: float,
    lexical: float | None = None,
    semantic: float | None = None,
    **extra: Any,
) -> dict:
    return {
        "score": 1 - fused,
        "fused_score": fused,
        "lexical_score": lexical,
        "semantic_score": semantic,
        "semantic_distance": None if semantic is None else 2 * (1 - semantic),
        **extra,
    }


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("score, passes", [(0.64, True), (0.65, True), (0.66, False)])
def test_a_cosine_hit_is_gated_on_max_distance(score: float, passes: bool) -> None:
    assert passes_relevance_gate(_cosine(score), 0.65) is passes


@pytest.mark.parametrize(
    "semantic, passes",
    [(0.70, True), (0.675, True), (0.65, False)],  # distances 0.6, 0.65, 0.7
)
def test_a_hybrid_hit_is_gated_on_its_vector_distance(
    semantic: float, passes: bool
) -> None:
    hit = _hybrid(0.9, lexical=3.0, semantic=semantic)

    assert passes_relevance_gate(hit, max_distance=0.65) is passes


def test_a_hybrid_hits_fused_score_does_not_get_it_past_the_gate() -> None:
    # First in both searches (fused 1.0, score 0.0), but semantically far: the
    # catalog has no answer, and a fused rank cannot say so.
    hit = _hybrid(1.0, lexical=5.0, semantic=0.5)

    assert hit["score"] == 0.0
    assert not passes_relevance_gate(hit, max_distance=0.65)


def test_a_hit_only_bm25_found_does_not_pass_the_gate_on_distance() -> None:
    assert not passes_relevance_gate(_hybrid(0.5, lexical=9.0), max_distance=10.0)


def test_a_name_matching_the_entity_does_not_get_a_hit_past_the_gate() -> None:
    named = {"name": "rental_rate", "query_entity": "rental_rate"}

    assert not passes_relevance_gate(_cosine(0.9, **named), 0.65)
    assert not passes_relevance_gate(_hybrid(0.9, 8.0, 0.5, **named), 0.65)


def test_coverage_filters_hybrid_hits_on_vector_distance() -> None:
    hits = [
        _hybrid(0.6, None, 0.9, id="near"),
        _hybrid(1.0, 5.0, 0.5, id="far"),
    ]

    assert [h["id"] for h in _filter_by_distance(hits, max_distance=0.65)] == ["near"]


# ---------------------------------------------------------------------------
# Cosine distance for the cosine-tuned cutoffs
# ---------------------------------------------------------------------------


def test_a_cosine_hit_is_its_own_distance() -> None:
    assert cosine_distance(_cosine(0.3)) == 0.3


def test_a_hybrid_hit_reports_its_vector_distance_not_its_fused_score() -> None:
    hit = _hybrid(0.95, lexical=2.0, semantic=0.8)

    assert cosine_distance(hit) == pytest.approx(0.4)


def test_a_hit_only_bm25_found_is_never_close() -> None:
    hit = _hybrid(0.5, lexical=9.0, semantic=None)

    assert cosine_distance(hit) == math.inf
    assert cosine_distance(hit, missing=1.0) == 1.0


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


def test_a_perfect_score_ranks_first_and_only_a_missing_one_last() -> None:
    # A hybrid hit both searches rank first has score exactly 0.0.
    assert rank_score(_hybrid(1.0)) == 0.0
    assert rank_score({"score": None}) == math.inf
    assert rank_score({}) == math.inf


def test_dedupe_keeps_the_perfect_hit_over_a_weaker_duplicate() -> None:
    perfect = _hybrid(1.0, id="c_rate", query_entity="rental rate")
    weaker = _hybrid(0.4, id="c_rate", query_entity="rate")

    for hits in ([perfect, weaker], [weaker, perfect]):
        (kept,) = _dedupe_best_score(hits)
        assert kept["score"] == 0.0


def test_a_perfect_candidate_sorts_first() -> None:
    ranked = _rank_candidates(
        [_hybrid(0.5, id="b"), {"id": "none", "score": None}, _hybrid(1.0, id="a")]
    )

    assert [h["id"] for h in ranked] == ["a", "b", "none"]
