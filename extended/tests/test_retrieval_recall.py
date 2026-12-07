# ABOUTME: Tests for retrieval_recall: the hard set (baseline pass-B rows rescued from the full target list) and recall@k
# ABOUTME: of a ranker against those accepted targets.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import retrieval_recall as rr


def test_hard_set_is_rescued_rows_only() -> None:
    rows = [
        {"subject_label": "t.a", "predicate_id": "skos:exactMatch", "object_label": "Policy.policyNumber", "evidence": "name,targets.csv"},
        {"subject_label": "t.b", "predicate_id": "skos:relatedMatch", "object_label": "Policy.status", "evidence": "shortlist"},
        {"subject_label": "t.c", "predicate_id": "NONE", "object_label": "", "evidence": "targets.csv"},
    ]
    assert rr.hard_set(rows) == {"t.a": "Policy.policyNumber"}


def test_recall_at_k() -> None:
    hard = {"t.a": "Policy.policyNumber", "t.b": "Claim.claimNumber", "t.c": "X.y"}
    shortlists = {"t.a": ["Policy.policyNumber", "Policy.status"], "t.b": ["Other.x", "Claim.claimNumber"], "t.c": ["Z.z"]}
    assert rr.recall_at(hard, shortlists, 1) == (1, 3)
    assert rr.recall_at(hard, shortlists, 2) == (2, 3)
