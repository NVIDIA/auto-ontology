# ABOUTME: Tests for the pass-B retrieval changes: BM25 ranking over enriched text, enrichment text assembly,
# ABOUTME: packets for unmatched tables, second-chance pools, shortlist rank in assemble, and the predicate guard.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import map_schema as mp
from map_standards import Candidate


def test_bm25_prefers_rare_shared_words_and_normalises() -> None:
    docs = ["policy number identifier of the policy", "policy effective date start", "customer legal name", "claim number"]
    index = mp.BM25(docs)
    ranked = index.rank("policy number", 3)
    assert ranked[0][0] == 0 and ranked[0][1] == 1.0
    assert {i for i, _ in ranked} >= {0, 1}
    assert index.rank("zzz", 3) == []


def test_enriched_text_adds_synonyms_and_definition() -> None:
    enriched = {"Policy.policyNumber": {"expanded": "policy number", "synonyms": ["contract number", "policy id"],
                                        "definition": "The identifier of the contract."}}
    text = mp.enriched_text("Policy.policyNumber", "Policy policyNumber the number", enriched)
    assert "contract number" in text and "identifier of the contract" in text and "Policy policyNumber" in text
    assert mp.enriched_text("X.y", "X y", {}) == "X y"


def test_unmatched_tables_get_packets_with_column_pool() -> None:
    attrs = [Candidate("Policy", "policyNumber", "the number", 0), Candidate("Customer", "legalName", "name", 0),
             Candidate("Claim", "claimNumber", "claim id", 0), Candidate("Invoice", "invoiceNumber", "invoice number", 0)]
    index = mp.BM25([f"{a.term} {a.attribute} {a.description}" for a in attrs])
    t = mp.Table("x_policy", "XPolicy", "a policy", [mp.Column("x_policy.num", "x_policy", "num", "XPolicy.num", "text", "text", "", "policy number")])
    pool = mp.stage2_candidates(t, [], "b", attrs, index, {}, per_column=2)
    labels = [a.label for a in pool]
    assert "Policy.policyNumber" in labels and "Customer.legalName" not in labels   # top 2 by BM25, no term match needed
    second = mp.second_chance_pool(t, attrs, index, per_column=3, exclude={a.label for a in pool})
    assert "x_policy.num" in second and all(lbl not in {a.label for a in pool} for lbl in second["x_policy.num"])


def test_predicate_guard() -> None:
    a = {"predicate_id": "skos:exactMatch", "object_label": "Policy.policyNumber"}
    b_same = {"predicate_id": "skos:exactMatch", "object_label": "Policy.policyNumber"}
    b_narrow = {"predicate_id": "skos:narrowMatch", "object_label": "Policy.policyNumber"}
    b_none = {"predicate_id": "NONE", "object_label": ""}
    assert mp.guard_predicate(a, b_same) == ("skos:exactMatch", "kept")
    assert mp.guard_predicate(a, b_narrow) == ("skos:narrowMatch", "downgraded-direction")
    assert mp.guard_predicate(a, b_none) == ("skos:relatedMatch", "downgraded-related")
    assert mp.guard_predicate(b_narrow, a) == ("skos:narrowMatch", "kept")
