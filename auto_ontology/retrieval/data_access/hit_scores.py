# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""How to read a search hit's score, whichever kind of search produced it.

A **semantic** hit's ``score`` is its cosine distance (``1 - cos``, lower is
better), and the ``max_distance`` thresholds callers gate on were tuned on
that scale.

A **hybrid** hit (``VDB_SEARCH_MODE=hybrid``) was ranked by a weighted sum of
a BM25 and a vector search's scores, each min-max-normalised over that
search's candidates. Its ``score`` is ``1 - fused_score`` -- still
lower-is-better, so sorting by it is right -- but it is relative to the other
candidates, not a distance, and two hits' scores say nothing about how far
apart they are. A hybrid hit also carries the fields in :data:`HYBRID_SCORE_FIELDS`.

Each use of a score therefore has its own rule:

* **Is this hit a match at all?** :func:`passes_relevance_gate`: its cosine
  distance is within ``max_distance``, in both modes. For a hybrid hit that is
  the vector branch's distance.
* **Which hit is best?** :func:`rank_score`, lower first, in both modes.
* **How far is it?** :func:`cosine_distance`. On a hybrid hit that is its
  vector branch's cosine distance; a hit only BM25 found has none and counts
  as infinitely far, so it never passes the gate.

Why the hybrid gate is not on ``fused_score``: min-max normalisation gives
each search's best candidate full marks whether or not it is any good, so no
fused threshold can turn away an entity the catalog has no answer for. (A
reciprocal-rank-fusion gate, measured on the seeded fixture, accepted all 15
such entities.) The vector distance, the one absolute relevance signal a
hybrid hit has, accepted none of them at today's 0.65. The fused score still
decides the order.
"""

from __future__ import annotations

import math
from typing import Any

#: Fields a hybrid hit carries besides ``score``, as search rows name them.
HYBRID_SCORE_FIELDS = (
    "fused_score",
    "lexical_score",
    "semantic_score",
    "semantic_distance",
)


def is_hybrid_hit(hit: dict[str, Any]) -> bool:
    return hit.get("fused_score") is not None


def _float(value: Any, missing: float) -> float:
    try:
        return float(value) if value is not None else missing
    except (TypeError, ValueError):
        return missing


def passes_relevance_gate(hit: dict[str, Any], max_distance: float) -> bool:
    """Whether *hit* is a match at all: its cosine distance is within *max_distance*.

    For a hybrid hit that is the vector branch's distance; the fused score
    only orders hits.
    """
    return cosine_distance(hit) <= max_distance


def rank_score(hit: dict[str, Any]) -> float:
    """*hit*'s ``score`` for ordering, lower first; ``inf`` only when it has none.

    Not ``score or inf``: a hybrid hit both searches rank first scores exactly
    ``0.0``, the best possible, and ``or`` would sort it last.
    """
    return _float(hit.get("score"), math.inf)


def cosine_distance(hit: dict[str, Any], missing: float = math.inf) -> float:
    """*hit*'s cosine distance, for comparisons tuned in cosine units.

    *missing* when there is none: no score, or a hybrid hit only BM25 found.
    """
    if is_hybrid_hit(hit):
        return _float(hit.get("semantic_distance"), missing)
    return _float(hit.get("score"), missing)
