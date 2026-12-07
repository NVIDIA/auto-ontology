# ABOUTME: Tests for draft_extension: grouping gap columns per Verum term across sources, parsing the model's drafts,
# ABOUTME: and the provisional term and attribute records that go to the :3011 clone and the proposal pack.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import draft_extension as de


def test_gap_columns_group_by_term_and_keep_source() -> None:
    rows = {"omg-pc": [{"column": "person.middle_name", "on_term": "Customer", "attribute": "Middle Name", "definition": "x", "gap_in": "both"},
                       {"column": "person.foo", "on_term": "Customer", "attribute": "Foo", "definition": "y", "gap_in": "framework pass only"}],
            "contactmanager": [{"column": "abcontact.middlename", "on_term": "Customer", "attribute": "Middle Name", "definition": "z", "gap_in": "both"}]}
    groups = de.group_attribute_gaps(rows)
    assert list(groups) == ["Customer"] and len(groups["Customer"]) == 2
    assert groups["Customer"][0]["source"] == "omg-pc"


def test_parse_attribute_drafts_keeps_adds_with_evidence() -> None:
    reply = {"attributes": [
        {"name": "middleName", "definition": "The middle name of the customer.", "decision": "add", "evidence": ["omg-pc:person.middle_name", "contactmanager:abcontact.middlename"]},
        {"name": "archiveState", "definition": "", "decision": "skip", "reason": "system column", "evidence": ["omg-pc:x.y"]},
        {"name": "legalName", "definition": "dup", "decision": "duplicate", "existing": "Customer.legalName", "evidence": []},
    ]}
    adds, skipped = de.parse_attribute_drafts("Customer", reply)
    assert [a["name"] for a in adds] == ["middleName"] and adds[0]["term"] == "Customer" and adds[0]["sources"] == 2
    assert {s["decision"] for s in skipped} == {"skip", "duplicate"}


def test_provisional_records() -> None:
    term = {"name": "Party", "definition": "A person or organisation that takes part in an insurance relationship.", "parent": "",
            "domain": "primary/party", "evidence": ["omg-pc:party", "contactmanager:abcontact"], "attributes": [{"name": "partyType", "definition": "Person or organisation."}]}
    rec = de.provisional_term(term)
    assert rec["name"] == "PROVISIONAL Party" and "omg-pc:party" in rec["description"] and rec["represents"] == [] and rec["columns_attributes"] == []
    attr = {"term": "Customer", "name": "middleName", "definition": "The middle name.", "evidence": ["omg-pc:person.middle_name"], "sources": 1}
    a = de.provisional_attribute(attr, column_id="c-1")
    assert a["name"] == "PROVISIONAL Customer.middleName" and a["column_id"] == "c-1" and a["id"] == de.provisional_attribute(attr, "c-9")["id"]


def test_merge_by_name_unions_evidence_and_attributes() -> None:
    a = {"name": "Address", "definition": "short", "parent": "", "domain": "primary/party", "evidence": ["omg-pc:address"],
         "attributes": [{"name": "city", "definition": "c"}], "sources": 1, "decision": "add", "reason": ""}
    b = {"name": "address", "definition": "A postal address of a party.", "parent": "Customer", "domain": "primary/party",
         "evidence": ["contactmanager:abaddress"], "attributes": [{"name": "City", "definition": "c"}, {"name": "postcode", "definition": "p"}],
         "sources": 1, "decision": "add", "reason": ""}
    m = de.merge_by_name([a, b])
    assert len(m) == 1 and m[0]["sources"] == 2 and m[0]["parent"] == "Customer"
    assert [x["name"] for x in m[0]["attributes"]] == ["city", "postcode"] and m[0]["definition"].startswith("A postal")


def test_load_terms_and_attributes_apply_curation_and_skip_lists(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(de, "OUT", tmp_path)
    import yaml
    (tmp_path / "new-terms.yaml").write_text(yaml.safe_dump({"terms": [
        {"name": "Fee", "sources": 3, "definition": "d", "parent": "", "domain": "x", "attributes": [], "evidence": ["a:t", "b:t", "c:t"]},
        {"name": "UserRole", "sources": 2, "definition": "d", "parent": "", "domain": "x", "attributes": [], "evidence": ["a:u", "b:u"]},
        {"name": "Lonely", "sources": 1, "definition": "d", "parent": "", "domain": "x", "attributes": [], "evidence": ["a:l"]}]}))
    (tmp_path / "curated-terms.yaml").write_text(yaml.safe_dump({"terms": [
        {"name": "Party", "sources": 5, "definition": "d", "parent": "", "domain": "x", "attributes": [], "evidence": ["a:p"]}]}))
    (tmp_path / "skip-terms.txt").write_text("# admin\nUserRole\n")
    assert [t["name"] for t in de.load_terms()] == ["Party", "Fee"]
    (tmp_path / "new-attributes.tsv").write_text("term\tattribute\tdefinition\tsources\tevidence\n"
                                                "Customer\temailAddress1\td\t2\ta:x; b:y\nClaimActivity\tcustomType\td\t3\ta:x; b:y\nCustomer\tfoo\td\t1\ta:x\n")
    (tmp_path / "skip-attributes.txt").write_text("ClaimActivity.customType\n")
    assert [f"{r['term']}.{r['attribute']}" for r in de.load_attributes()] == ["Customer.emailAddress1"]


def test_has_attribute_matches_by_name_because_the_clone_reassigns_ids() -> None:
    term = {"columns_attributes": [{"id": "clone-id", "name": "PROVISIONAL ClaimActivity.priority"}]}
    assert de.has_attribute(term, "PROVISIONAL ClaimActivity.priority")
    assert not de.has_attribute(term, "PROVISIONAL ClaimActivity.dueDate")
