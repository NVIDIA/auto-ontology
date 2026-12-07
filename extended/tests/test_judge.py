# ABOUTME: Tests for judge: packet chunking, candidate shuffling with index mapping back, decision validation,
# ABOUTME: and the exact jsonl shapes that map_schema.assemble and read_decisions expect. No live calls.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import judge

PACKET = {
    "table": "pc_policy",
    "context": "PolicyCenter table pc_policy (entity Policy).\nMatched Verum terms: Policy",
    "candidates": ["[0] Policy.policyNumber: the number", "[1] Policy.effectiveDate: start", "[2] Customer.legalName: name"],
    "columns": [{"key": f"pc_policy.c{i}", "element": f"c{i}: column {i}"} for i in range(7)],
}


def test_chunks_keep_candidates_and_split_columns() -> None:
    chunks = judge.chunk_packet(PACKET, 3)
    assert [len(c["columns"]) for c in chunks] == [3, 3, 1]
    assert all(c["candidates"] == PACKET["candidates"] for c in chunks)


def test_shuffle_maps_indices_back() -> None:
    shown, order = judge.shuffle_candidates(PACKET["candidates"], seed=7)
    assert sorted(order) == [0, 1, 2] and len(shown) == 3
    assert all(shown[i].startswith(f"[{i}] ") for i in range(3))   # re-numbered for the judge
    assert judge.original_index(order, 0) == order[0]


def test_stage2_decision_rows_have_assemble_shape() -> None:
    reply = {"decisions": [
        {"key": "pc_policy.c0", "predicate": "skos:exactMatch", "target": 1, "confidence": 0.9, "construct_class": "C1",
         "not_observed": False, "justification": "same number", "evidence": "name,definition"},
        {"key": "pc_policy.c1", "predicate": "NONE", "target": None, "confidence": 0.2, "construct_class": "C5",
         "not_observed": True, "justification": "too thin", "evidence": "name"},
        {"key": "pc_policy.c2", "predicate": "skos:relatedMatch", "target": 9, "confidence": 0.5, "construct_class": "C1",
         "not_observed": False, "justification": "out of range index", "evidence": "name"},
    ]}
    order = [2, 0, 1]   # judge saw candidate 2 as [0], 0 as [1], 1 as [2]
    rows, bad = judge.stage2_rows(reply, PACKET, order)
    by = {r["key"]: r for r in rows}
    assert by["pc_policy.c0"]["target"] == 0 and by["pc_policy.c0"]["target_label"] == "Policy.policyNumber"
    assert by["pc_policy.c0"]["shortlist_rank"] == 1
    assert by["pc_policy.c1"]["target"] is None and by["pc_policy.c1"]["not_observed"] is True
    assert bad == ["pc_policy.c2"]
    assert set(by["pc_policy.c0"]) >= {"key", "predicate", "target", "target_label", "cardinality", "confidence",
                                        "construct_class", "not_observed", "evidence", "justification", "shortlist_rank"}


def test_stage1_decision_rows_have_read_decisions_shape() -> None:
    packet = {"key": "pc_account", "element": "table", "candidates": ["[0] Customer (party): a", "[1] Policy (contract): b"]}
    reply = {"bucket": "account-and-party", "matches": [{"target": 1, "predicate": "skos:relatedMatch", "confidence": 0.6}],
             "evidence": "name", "justification": "why"}
    row = judge.stage1_row(reply, packet, order=[1, 0])
    assert row["key"] == "pc_account" and row["matches"][0]["target"] == 0 and row["matches"][0]["term"] == "Customer"


def test_missing_keys_are_reported(tmp_path: Path) -> None:
    done = {"pc_policy.c0"}
    todo = judge.pending_columns(PACKET, done)
    assert [c["key"] for c in todo] == [f"pc_policy.c{i}" for i in range(1, 7)]


def test_second_chance_row_has_no_pool_index() -> None:
    import judge as j
    r = j.Runner.__new__(j.Runner)
    r.client = type("C", (), {"json": staticmethod(lambda s, u, purpose="": {"decisions": [
        {"key": "pc_policy.c0", "predicate": "skos:exactMatch", "target": 0, "confidence": 0.9, "construct_class": "C1",
         "not_observed": False, "justification": "wider list hit", "evidence": "name"}]})})()
    r.seed, r.chunk, r.rules = 1, 40, "rules"
    chunk = {**PACKET, "columns": PACKET["columns"][:1]}
    row = {"key": "pc_policy.c0", "predicate": "NONE", "confidence": 0.2}
    better = r._second_chance(chunk, row, ["[0] Invoice.invoiceNumber: id"])
    assert better["target"] is None and better["target_label"] == "Invoice.invoiceNumber" and "second-chance" in better["evidence"]


def test_value_decision_row_shape() -> None:
    import judge as j
    packet = {"key": "mDomain.LB", "kind": "code list", "element": "Lines of businesses: 302 members ...",
              "candidates": ["[0] Policy.lineOfBusiness (primary/contract): the line", "[1] InsuranceProduct (primary/product): a product"]}
    reply = {"role": "value-domain", "predicate": "skos:relatedMatch", "target": 1, "confidence": 0.7, "evidence": "name,values",
             "justification": "the list is the allowed values of the line of business"}
    row = j.value_row(reply, packet, order=[1, 0])
    assert row["key"] == "mDomain.LB" and row["target"] == 0 and row["target_label"] == "Policy.lineOfBusiness"
    assert row["role"] == "value-domain" and row["predicate"] == "skos:relatedMatch" and row["confidence"] == 0.7
    none = j.value_row({"role": "NONE", "predicate": "NONE", "target": None, "confidence": 0.1, "justification": "plumbing"}, packet, [0, 1])
    assert none["target"] is None and none["target_label"] is None and none["role"] == "NONE"
    bad = j.value_row({"role": "instance", "predicate": "skos:broadMatch", "target": 9, "confidence": 0.5, "justification": "x"}, packet, [0, 1])
    assert bad["predicate"] == "NONE" and bad["target"] is None
