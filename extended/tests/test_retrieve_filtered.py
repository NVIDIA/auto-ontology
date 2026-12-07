# ABOUTME: Live check of map_standards.retrieve on the :3011 clone: a query whose nearest neighbours are all filtered-out
# ABOUTME: proposals must still return Verum attributes and terms (the HNSW scan must keep going past filtered rows).
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import map_standards as ms

pytestmark = pytest.mark.skipif(not os.environ.get("POSTGRES_PASSWORD"), reason="POSTGRES_PASSWORD not set (run with --env-file .env)")


def _proposal_vector() -> list[float]:
    """The stored embedding of one PROVISIONAL ReportingMeasure proposal: its neighbours are other proposals."""
    with ms._pg("auto_ontology_verum") as conn:
        row = conn.execute(
            "select embedding::text from vdb.semantic_layer where label = 'ColumnAttribute' "
            "and langchain_metadata->>'name' like 'PROVISIONAL ReportingMeasure EIOPA_DPM %' limit 1").fetchone()
    if row is None:
        pytest.skip("no EIOPA_DPM proposal on the clone")
    return [float(x) for x in row[0].strip("[]").split(",")]


def test_attribute_retrieval_returns_k_verum_attributes_when_the_nearest_rows_are_proposals() -> None:
    hits = ms.retrieve([_proposal_vector()], k=12)[0]

    assert len(hits) == 12
    assert not any(h.attribute.startswith(("PROVISIONAL", "EIOPA_DPM")) for h in hits)
    scores = [h.score for h in hits]   # nearest first; halfvec scores can differ in the sixth decimal
    assert all(a >= b - 1e-5 for a, b in zip(scores, scores[1:]))


def test_term_retrieval_returns_k_terms_when_the_nearest_rows_are_proposals() -> None:
    hits = ms.retrieve([_proposal_vector()], k=6, label="Term")[0]

    assert len(hits) == 6


def test_the_plain_index_scan_is_still_available_for_audits_and_shows_the_old_gap() -> None:
    assert ms.retrieve([_proposal_vector()], k=12, iterative=False)[0] == []
