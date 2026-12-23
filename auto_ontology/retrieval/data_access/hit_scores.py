# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a search hit's score means, whichever kind of search produced it.

A **semantic** hit's ``score`` is its cosine distance (``1 - cos``, lower is
better), on pgvector and Elasticsearch alike.

A **hybrid** hit (``VDB_SEARCH_MODE=hybrid``) was ranked by a weighted sum of
a BM25 and a vector search's scores, each min-max-normalised over that
search's candidates. Its ``score`` is ``1 - fused_score``: still
lower-is-better, so sorting by it is right, but it is relative to the other
candidates rather than a distance. A hybrid hit also carries the fields in
:data:`HYBRID_SCORE_FIELDS`; ``semantic_distance`` among them is the vector
search's cosine distance, ``None`` for a hit only BM25 found.

So sorting by ``score`` works in both modes, and anything that compares a hit
with a distance threshold must read ``semantic_distance`` on a hybrid hit.
Nothing in the app does that today: every caller sorts and caps. The fused
score is no substitute -- min-max normalisation gives each search's best
candidate full marks whether or not it is any good, so no fused threshold can
turn away a query the catalog has no answer for.
"""

from __future__ import annotations

#: Fields a hybrid hit carries besides ``score``, as search rows name them.
HYBRID_SCORE_FIELDS = (
    "fused_score",
    "lexical_score",
    "semantic_score",
    "semantic_distance",
)
