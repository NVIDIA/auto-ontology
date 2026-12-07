# ABOUTME: Tests for map_schema's pure parts: column filter, word-overlap ranking, stage-1 match parsing, stage-2 pools.
# ABOUTME: The live export/assemble commands are exercised against the running stacks.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import map_schema as mp
from map_standards import Candidate


def lineage_row(column: str, kind: str = "varchar", platform: str = "", target: str = "") -> dict[str, str]:
    return {
        "table": "pc_policy", "column": column.lower(), "source_id": f"Policy.{column}", "entity": "Policy",
        "kind": kind, "type": "text", "target": target, "platform": platform, "description": f"The {column}",
        "entity_description": "A policy",
    }


def test_only_business_columns_are_judged_and_typelists_show_codes() -> None:
    rows = [
        lineage_row("ID", "key"),
        lineage_row("CreateTime", "datetime", platform="yes"),
        lineage_row("Account", "foreign key", target="Account"),
        lineage_row("ProductCode"),
        lineage_row("Status", "type key", target="PolicyStatus"),
    ]

    [t] = mp.load_tables(rows, {"PolicyStatus": ["bound", "quoted"]})

    assert [c.field for c in t.columns] == ["Policy.ProductCode", "Policy.Status"]
    assert t.columns[1].description.startswith("Typelist PolicyStatus: bound, quoted.")


def test_word_overlap_prefers_rare_shared_words() -> None:
    index = mp.BM25(["Policy premium amount", "Policy number", "Claim reserve amount"])

    ranked = index.rank("written premium of the policy", 3)

    assert ranked[0][0] == 0
    assert ranked[0][1] == 1.0


def test_matched_terms_ignore_none_and_bad_indexes() -> None:
    decision = {"matches": [{"target": 1, "predicate": "skos:broadMatch"}, {"target": 9, "predicate": "skos:exactMatch"},
                            {"target": 0, "predicate": "NONE"}]}

    assert mp.matched_terms(decision, ["Account", "Policy"]) == ["Policy"]


def test_stage2_pool_puts_matched_term_attributes_first() -> None:
    attrs = [Candidate("Policy", "policyNumber", "number", 0), Candidate("Claim", "claimNumber", "number", 0),
             Candidate("Policy", "status", "status", 0)]
    t = mp.Table("pc_policy", "Policy", "A policy", [mp.Column("pc_policy.x", "pc_policy", "x", "Policy.ClaimNumber",
                                                               "varchar", "text", "", "claim number")])
    index = mp.BM25([f"{a.term} {a.attribute} {a.description}" for a in attrs])

    pool = mp.stage2_candidates(t, ["Policy"], "b", attrs, index, {})

    assert [a.label for a in pool] == ["Policy.policyNumber", "Policy.status", "Claim.claimNumber"]


def test_pass_b_matches_may_name_a_term_outside_the_shortlist() -> None:
    decision = {"matches": [{"target": None, "term": "Customer", "predicate": "skos:broadMatch"},
                            {"target": None, "term": "NotATerm", "predicate": "skos:relatedMatch"}]}

    assert mp.matched_terms(decision, ["Policy"], {"Customer", "Policy"}) == ["Customer"]


def test_agreement_labels() -> None:
    def r(target: str) -> dict[str, str]:
        return {"predicate_id": "NONE" if not target else "skos:relatedMatch", "object_label": target}

    assert mp.agreement(r("Policy.status"), r("Policy.status")) == "agree-target"
    assert mp.agreement(r("Policy.status"), r("Policy.state")) == "agree-entity"
    assert mp.agreement(r("Policy.status"), r("Claim.status")) == "disagree"
    assert mp.agreement(r("Policy.status"), r("")) == "a-only"
    assert mp.agreement(None, r("Claim.status")) == "b-only"
    assert mp.agreement(r(""), None) == "agree-none"


def test_omg_tables_take_their_bucket_from_the_subject_area_and_show_it_to_judges() -> None:
    row = {**lineage_row("Policy_Number", "attribute"), "subject_area": "A3 - Policy"}

    [t] = mp.load_tables([row], {})

    assert t.bucket == "A3 - Policy"
    assert "Subject area: A3 - Policy" in mp.table_text(t, mp.SOURCES["omg-pc"])
    assert mp.table_text(t, mp.SOURCES["policycenter"]).startswith("Guidewire PolicyCenter 10 table pc_policy")


def test_rules_follow_the_source() -> None:
    pc, omg = mp.SOURCES["policycenter"], mp.SOURCES["omg-pc"]

    assert "holds no claims" in mp.stage1_rules(pc) and "bucket" in mp.stage1_rules(pc)
    assert "holds no claims" not in mp.stage1_rules(omg) and "bucket" not in mp.stage1_rules(omg)
    assert "no target share" in mp.stage2_rules(pc) and "10%" not in mp.stage2_rules(pc)
    assert "no target share" in mp.stage2_rules(omg) and "Begin Date" in mp.stage2_rules(omg)
    assert "Begin Date" not in mp.stage2_rules(pc)
    assert omg.standard == "omg_pc" and omg.app_db == "auto_ontology_omgpc" and str(omg.out) == "out/omg-pc"


def test_cdm_source_points_at_the_cdm_database_and_its_output_folder() -> None:
    cdm = mp.SOURCES["cdm"]

    assert cdm.standard == "cdm_pc" and cdm.app_db == "auto_ontology_cdm" and str(cdm.out) == "out/cdm"
    assert cdm.buckets == () and "no target share" in mp.stage2_rules(cdm) and "Dynamics" in mp.stage2_rules(cdm)


def test_opin_source_points_at_the_opin_database_and_names_brazilian_structures_as_unmodelled() -> None:
    opin = mp.SOURCES["opin"]

    assert opin.standard == "opin" and opin.app_db == "auto_ontology_opin" and str(opin.out) == "out/opin"
    assert opin.buckets == () and "no target share" in mp.stage2_rules(opin)
    assert "SUSEP" in opin.unmodelled and "CNPJ" in opin.unmodelled and "consent" in opin.unmodelled


def test_oasis_source_has_its_exposure_and_results_buckets() -> None:
    oasis = mp.SOURCES["oasis"]
    assert oasis.standard == "oasis" and oasis.app_db == "auto_ontology_oasis" and str(oasis.out) == "out/oasis"
    assert oasis.buckets == ("OED exposure", "OED reinsurance", "ORD results")
    assert "OED exposure, OED reinsurance, ORD results" in mp.stage1_rules(oasis)
    assert "bitmask" in oasis.unmodelled


def test_proposal_filter_hides_every_imported_source_from_verum_targets() -> None:
    import re

    from map_standards import PROPOSAL_FILTER

    pattern = PROPOSAL_FILTER.split("!~ '")[1].rstrip("'")
    for name in ("WCIO 1.2 x", "IAIABC DN0001 x", "GUIDEWIRE_PC Policy.X pc_policy.x", "OMG_PC Policy.Policy Number policy.policy_number", "GUIDEWIRE_CC Claim.lossCause cc_claim.loss_cause", "GUIDEWIRE_BC Invoice.amount bc_invoice.amount_amount", "GUIDEWIRE_AB ABContact.name ab_abcontact.name", "CDM_PC Policy.policyId cdm_policy.policy_id", "OPIN Product.name opin_product.name"):
        assert re.match(pattern, name)
    assert not re.match(pattern, "policyNumber")


def test_currency_halves_of_money_columns_are_not_judged_separately() -> None:
    rows = [lineage_row("TotalIncurred_amount", "money"), lineage_row("TotalIncurred_currency", "money currency")]

    [t] = mp.load_tables(rows, {})

    assert [c.field for c in t.columns] == ["Policy.TotalIncurred_amount"]


def test_wide_tables_split_into_packets_that_share_the_table_and_its_candidates() -> None:
    packet = {"table": "gwin_coverage", "context": "c", "candidates": ["[0] X.y: d"],
              "columns": [{"key": f"gwin_coverage.c{i}", "element": ""} for i in range(350)]}
    small = {"table": "gwin_claim", "context": "c", "candidates": [], "columns": [{"key": "gwin_claim.a", "element": ""}]}

    parts = mp.split_wide([packet, small], 160)

    assert [len(p["columns"]) for p in parts] == [160, 160, 30, 1]
    assert all(p["table"] == "gwin_coverage" and p["candidates"] == ["[0] X.y: d"] for p in parts[:3])
    assert "part 2 of 3" in parts[1]["context"]
    assert [c["key"] for p in parts[:3] for c in p["columns"]] == [c["key"] for c in packet["columns"]]


def test_sampled_tables_keep_every_kth_column_and_others_are_untouched() -> None:
    wide = {"table": "gwin_coverage", "context": "c", "candidates": [],
            "columns": [{"key": f"gwin_coverage.c{i}", "element": ""} for i in range(12)]}
    other = {"table": "gwin_claim", "context": "c", "candidates": [], "columns": [{"key": "gwin_claim.a", "element": ""}]}

    out = mp.sample_columns([wide, other], {"gwin_coverage"}, 5)

    assert [c["key"] for c in out[0]["columns"]] == ["gwin_coverage.c0", "gwin_coverage.c5", "gwin_coverage.c10"]
    assert "sampled: every 5th column" in out[0]["context"]
    assert out[1] == other
