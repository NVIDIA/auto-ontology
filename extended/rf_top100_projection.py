# ABOUTME: Builds the RF-solvency top-100 inputs: a group projection and overlay derived from the solo projection, the
# ABOUTME: reverse-feed overlay and the FF group projection, plus the before/after run files for solo and group reports.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 rf_top100_projection.py ../../ff-top100/rf

Solo reports use sfcr_projection.yaml with the reverse-feed overlay unchanged. Group reports print the shared templates
(S.02.01.02, S.05.01.02) and the group templates (S.23.01.22, S.25.0x.22, S.22.01.22); S.12.01, S.17.01 and S.28 are
solo only. The group projection keeps the shared instances of the solo projection, takes the group own-funds and SCR
instances of ff-top100/fixes/group_projection.yaml, and maps each solo identity to its group row by the DPM label.
Before = the pinned commit; after = the copy with the reverse-feed, FF and RF-top100 patches.
"""

from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SHA = "53d0e939e"
PATCHED = "out/rf100-patched/ontology-patched.json"   # sfcr_fix.py ../../ff-top100/rf/rf-top100-patch.yaml ... --skip-pending (all three patches)
# Cells for the attributes that rf-top100-patch.yaml adds; merged into both overlays and used by BOTH runs, so the
# before and after runs differ only in the ontology (the old model's rules do not read the new attributes).
RT_SHARED = [
    {"label": "S.05.01 non-life line {col}", "attributes": {"reinsurersShare": {"rows": ["R0140"]},
                                                           "premiumType": {"value": None, "source": "an S.05.01 line total has no premium type"}}},
    {"label": "S.05.01 life line {col}", "attributes": {"reinsurersShare": {"rows": ["R1420"]},
                                                       "premiumType": {"value": None, "source": "an S.05.01 line total has no premium type"}}},
]
RT_SOLO = [
    {"label": "S.17.01 line {col}", "attributes": {"bestEstimatePremiumProvision": {"rows": ["R0060"]},
                                                   "bestEstimateClaimsProvision": {"rows": ["R0160"]}}},
]
TP_BLOCKS = ("S.02.01 non-life (excluding health)", "S.02.01 health similar to non-life", "S.02.01 health similar to life",
             "S.02.01 life (excluding health, index-linked and unit-linked)", "S.02.01 index-linked and unit-linked")
TP_LINES = ("S.17.01 line {col}", "S.12.01 line {col}")
PREMIUM_LINES = ("S.05.01 non-life line {col}", "S.05.01 life line {col}")
NULL_LINE_TOTAL = "an S.05.01 line total has none"
NULL_SII_ROW = "a Solvency II provision row holds best estimate, risk margin and TP as a whole together"
# Linkage fixes from the cannot-run analysis (both runs): figures the report prints and keys it is known not to have.
LINK_SHARED = (
    [{"label": lab, "attributes": {a: {"value": None, "source": NULL_LINE_TOTAL} for a in ("tax", "segment", "interfacePublishedAt")}}
     for lab in PREMIUM_LINES]
    + [{"label": lab, "attributes": {"provisionType": {"value": None, "source": NULL_SII_ROW}}} for lab in TP_BLOCKS + TP_LINES])
LINK_SOLO = [
    {"label": "QRT annex of the SFCR", "attributes": {
        "scr": {"cells": ["S.23.01.01/R0580/C0010"]}, "mcr": {"cells": ["S.23.01.01/R0600/C0010"]},
        "ownFunds": {"cells": ["S.23.01.01/R0540/C0010"]}, "scrCoverageRatio": {"cells": ["S.23.01.01/R0620/C0010"]},
        **{a: {"value": None, "source": "a solo report has no group figures"} for a in ("groupScr", "groupMcr", "groupOwnFunds")}}},
    *[{"label": lab, "attributes": {"consolidationLevel": {"value": "solo", "source": "solo SFCR"},
                                    "jurisdiction": {"value": ["EU"], "source": "Solvency II"}}}
      for lab in ("available to meet the SCR (tiers = available amounts)", "eligible to meet the SCR (tiers = eligible amounts)")],
    {"label": "undertaking", "attributes": {"minimumConsolidatedGroupScr": {"value": None, "source": "a solo undertaking has no group minimum"}}},
]
EU = {"value": ["EU"], "source": "Solvency II"}
NO_GROUP_MCR = "a group has no MCR; its floor is the minimum consolidated group SCR (Art.230(2))"
LINK_GROUP = [
    {"label": "group total", "attributes": {"jurisdiction": EU, "minimumCR": {"value": None, "source": NO_GROUP_MCR},
                                            "combinedMcr": {"value": None, "source": NO_GROUP_MCR}}},
    {"label": "group own funds", "attributes": {"jurisdiction": EU}},
    {"label": "QRT annex of the group SFCR", "attributes": {
        "scr": {"cells": ["S.23.01.22/R0680/C0010"]}, "ownFunds": {"cells": ["S.23.01.22/R0660/C0010"]},
        "scrCoverageRatio": {"cells": ["S.23.01.22/R0690/C0010"]},
        "mcr": {"value": None, "source": "a group has no MCR; its floor is the minimum consolidated group SCR (Art.230(2))"}}},
]
# National supervisors of the roster's countries (the authority the SFCR names), for SolvencyIIReport.supervisoryAuthority.
SUPERVISOR = {"AT": "FMA", "BE": "National Bank of Belgium", "DE": "BaFin", "DK": "Finanstilsynet", "ES": "DGSFP",
              "FI": "FIN-FSA", "FR": "ACPR", "IE": "Central Bank of Ireland", "IT": "IVASS",
              "LU": "Commissariat aux Assurances", "NL": "De Nederlandsche Bank", "PL": "KNF", "PT": "ASF",
              "SE": "Finansinspektionen", "SI": "Insurance Supervision Agency (AZN)"}


def with_level(level: str, labels: tuple[str, ...]) -> list[dict]:
    return [{"label": lab, "attributes": {"consolidationLevel": {"value": level, "source": f"{level} SFCR"}}} for lab in labels]


def merge_overlay_attributes(base: list[dict], extra: list[dict]) -> list[dict]:
    """Overlay attribute entries by label; a label already present gets the extra attributes added."""
    out = {a["label"]: {"label": a["label"], "attributes": dict(a["attributes"])} for a in base}
    for a in extra:
        out.setdefault(a["label"], {"label": a["label"], "attributes": {}})["attributes"].update(a["attributes"])
    return list(out.values())
SHARED_LABEL_PREFIXES = ("S.02.01 ", "S.05.01 ")
# solo S.23.01.01 row -> group S.23.01.22 row with the same DPM meaning
OWN_FUNDS_ROW = {"R0500": "R0520", "R0510": "R0530", "R0540": "R0560", "R0550": "R0570", "R0700": "R0700",
                 "R0760": "R0760", "R0640": "R0650", "R0600": "R0610"}


def group_identities(group_base: dict) -> list[dict]:
    ids = list(group_base.get("identities", []))
    g = "S.23.01.22"
    ids += [
        {"id": "balance-sheet-adds-up", "relationship": "SolvencyIIReport (balance sheet)", "kind": "sum",
         "lhs": ["S.02.01.02/R1000/C0010"], "rhs": ["S.02.01.02/R0500/C0010"], "minus": ["S.02.01.02/R0900/C0010"],
         "plain": "Excess of assets over liabilities = total assets - total liabilities.",
         "ontology": "no entity holds a Solvency II balance sheet total"},
        {"id": "excess-of-assets-balance-sheet-vs-group-own-funds", "relationship": "OwnFunds DISCLOSES_CAPITAL_POSITION SolvencyIIReport",
         "kind": "sum", "lhs": ["S.02.01.02/R1000/C0010"], "rhs": [f"{g}/R0700/C0060"],
         "plain": "The excess of assets over liabilities on the balance sheet is the start of the group reconciliation reserve.",
         "ontology": "OwnFunds.excessOfAssetsOverLiabilities (reverse-feed patch)"},
        {"id": "tp-non-life-equals-whole-plus-be-plus-rm", "relationship": "TechnicalProvision identity", "kind": "sum",
         "lhs": ["S.02.01.02/R0520/C0010"], "rhs": ["S.02.01.02/R0530/C0010", "S.02.01.02/R0540/C0010", "S.02.01.02/R0550/C0010"],
         "plain": "Non-life TP = TP calculated as a whole + best estimate + risk margin.",
         "ontology": "dq-technical-provision-identity reads BE + RM only before the reverse-feed patch"},
        {"id": "tp-unit-linked-equals-whole-plus-be-plus-rm", "relationship": "TechnicalProvision identity", "kind": "sum",
         "lhs": ["S.02.01.02/R0690/C0010"], "rhs": ["S.02.01.02/R0700/C0010", "S.02.01.02/R0710/C0010", "S.02.01.02/R0720/C0010"],
         "plain": "Index-linked and unit-linked TP = TP calculated as a whole + best estimate + risk margin.", "ontology": "as above"},
        {"id": "group-eligible-ratio-to-total-group-scr", "relationship": "OwnFunds COVERS CapitalRequirement (group)",
         "kind": "ratio", "lhs": [f"{g}/R0690/C0010"], "numerator": [f"{g}/R0660/C0010"], "denominator": [f"{g}/R0680/C0010"],
         "plain": "Group ratio = eligible own funds for the total group SCR / total group SCR.",
         "ontology": "CapitalRequirement.solvencyRatio on the group total row"},
        {"id": "group-eligible-ratio-to-minimum", "relationship": "OwnFunds COVERS CapitalRequirement (group)",
         "kind": "ratio", "lhs": [f"{g}/R0650/C0010"], "numerator": [f"{g}/R0570/C0010"], "denominator": [f"{g}/R0610/C0010"],
         "plain": "Ratio to the minimum = eligible own funds for the minimum consolidated group SCR / that minimum.",
         "ontology": "no attribute holds this ratio on the group row"},
        {"id": "group-available-own-funds-tiers-add-up", "relationship": "OwnFunds tier reconciliation (group)", "kind": "sum",
         "lhs": [f"{g}/R0520/C0010"], "rhs": [f"{g}/R0520/C0020", f"{g}/R0520/C0030", f"{g}/R0520/C0040", f"{g}/R0520/C0050"],
         "plain": "Total available group own funds = Tier 1 unrestricted + Tier 1 restricted + Tier 2 + Tier 3.",
         "ontology": "tier1Funds has no restricted / unrestricted split"},
        {"id": "group-lgt-technical-provisions", "relationship": "SolvencyIIReport INCLUDES TechnicalProvision (S.22.01.22)",
         "kind": "sum", "lhs": ["S.22.01.22/R0010/C0010"],
         "rhs": ["S.02.01.02/R0510/C0010", "S.02.01.02/R0600/C0010", "S.02.01.02/R0690/C0010"],
         "requires_template": "S.22.01.22",
         "plain": "Technical provisions in S.22.01 equal the balance-sheet total of technical provisions.",
         "ontology": "no amounts for the LTG impact"},
        {"id": "non-life-net-premium", "relationship": "WrittenPremium (dq-written-premium-net-not-exceed-gross)", "kind": "sum",
         "lhs": ["S.05.01.02/R0200/C0200"],
         "rhs": ["S.05.01.02/R0110/C0200", "S.05.01.02/R0120/C0200", "S.05.01.02/R0130/C0200"], "minus": ["S.05.01.02/R0140/C0200"],
         "plain": "Net written premium = gross direct + accepted proportional + accepted non-proportional - reinsurers' share.",
         "ontology": "WrittenPremium has gross and net but no reinsurers' share"},
    ]
    return ids


def report_text_facts(slug: str, country: str, kind: str, text: dict, scope: dict, issued: dict) -> dict:
    """SFCRReport facts from the report text (agent reading, page and quote) and from national law:
    - publicationDate: the printed date, else a known null (a published SFCR with no printed date);
    - approvalDate: the printed approval date of the board (day precision only);
    - auditRequiredScope: the national audit scope of the country and kind, "none" where the law requires none;
    - auditOpinionStatus: NotRequired where the law requires none, Issued where the report shows the opinion exists."""
    facts: dict = {}
    pub = text.get("publication_date_printed")
    facts["publicationDate"] = ({"value": pub["date"], "page": pub.get("page")} if pub else
                                {"value": None, "page": "not printed in the report"})
    approval = text.get("approval") or {}
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", approval.get("date") or ""):
        facts["approvalDate"] = {"value": approval["date"], "page": approval.get("page")}
    law = (scope.get(country) or {}).get(kind)
    if law == "none":
        facts["auditRequiredScope"] = {"value": "none", "page": f"national law of {country}"}
        facts["auditOpinionStatus"] = {"value": "NotRequired", "page": f"national law of {country}"}
    elif law:
        facts["auditRequiredScope"] = {"value": law, "page": f"national law of {country}"}
        if slug in issued:
            facts["auditOpinionStatus"] = {"value": "Issued", "page": issued[slug]["page"]}
    return facts


# Entities that only the patched copy has (accepted proposals): their projected rows go to the after run only, because
# the pinned model cannot hold them and the harness stops on an entity it does not know.
AFTER_ONLY_ENTITIES = {"GroupOwnFunds"}
# Identities that test a definition of the pinned model that an accepted proposal replaces (SII-01: both coverage
# ratios use eligible own funds). The after runs drop them; eligible-ratio-to-scr and eligible-ratio-to-mcr test the
# accepted definitions in both runs.
PINNED_DEFINITION_IDENTITIES = ["ontology-ratio-definition-total-over-mcr", "ontology-ratio-definition-total-over-scr"]


def write_facts(folder: Path) -> None:
    """Report facts per report, the same for both runs: the narrative facts of the reverse-feed reference run, the
    reporting entity (report title), the supervisor (country), the currency (country, where the cells carry no unit)
    and the SFCRReport facts from the report text and national law (report_text_facts)."""
    import csv
    import json

    import sfcr_fetch
    import sfcr_top100

    reading = HERE / "../../ff-top100/rf/narrative"
    texts = {r["slug"]: r for r in json.loads((reading / "sfcr-text.json").read_text())}
    scope = yaml.safe_load((reading / "audit-scope.yaml").read_text())
    issued = yaml.safe_load((reading / "audit-status.yaml").read_text())

    folder.mkdir(parents=True, exist_ok=True)
    narrative = HERE / "../../reverse-feed/fixes/facts"
    for row in csv.DictReader((HERE / "../../ff-top100/roster.tsv").open(), delimiter="\t"):
        if not (HERE / "out" / "sfcr" / row["slug"] / "cells.json").exists():
            continue
        facts = json.loads((narrative / f"{row['slug']}.json").read_text()) if (narrative / f"{row['slug']}.json").exists() else {}
        currency = {"value": sfcr_fetch.local_currency("", row["country"]), "page": f"currency of {row['country']}", "fill_only": True}
        report = facts.setdefault("SolvencyIIReport", {})
        report.setdefault("reportingEntity", {"value": row["insurer"], "page": "report title"})
        if row["country"] in SUPERVISOR:
            report.setdefault("supervisoryAuthority", {"value": SUPERVISOR[row["country"]], "page": f"national supervisor of {row['country']}"})
        report.setdefault("currency", currency)
        for entity in ("WrittenPremium", "TechnicalProvision", "OwnFunds", "SCRComponent"):
            facts.setdefault(entity, {}).setdefault("currency", currency)
        if row["slug"] in texts:
            sfcr = facts.setdefault("SFCRReport", {})
            for attr, fact in report_text_facts(row["slug"], row["country"], sfcr_top100.report_kind(row["scope"]),
                                                texts[row["slug"]], scope, issued).items():
                sfcr.setdefault(attr, fact)
        (folder / f"{row['slug']}.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1))


def build(out: Path) -> None:
    solo = yaml.safe_load((HERE / "sfcr_projection.yaml").read_text())
    group_base = yaml.safe_load((HERE / "../../ff-top100/fixes/group_projection.yaml").read_text())
    overlay = yaml.safe_load((HERE / "../../reverse-feed/fixes/projection-overlay.yaml").read_text())
    by_label = {i["label"]: i for i in solo["instances"]}

    report = copy.deepcopy(by_label["QRT annex of the SFCR"])
    report["label"] = "QRT annex of the group SFCR"
    report["attributes"]["reportScope"] = {"value": "group", "source": "group SFCR"}
    group_report = next(i for i in group_base["instances"] if i["entity"] == "SolvencyIIReport")
    report["attributes"].update({k: v for k, v in group_report["attributes"].items() if k.startswith("group")})
    sfcr = copy.deepcopy(by_label["the published SFCR"])
    sfcr["attributes"]["entityScope"] = {"value": "Group", "source": "group SFCR"}
    sfcr["attributes"]["filingDeadline"] = {"value": "2026-05-20", "source": "20 weeks after 31 Dec 2025: the Art.300 "
                                            "deadline extended by 6 weeks for the group SFCR (Delegated Regulation (EU) 2015/35 Art.362)"}
    shared = [copy.deepcopy(i) for i in solo["instances"] if i["label"].startswith(SHARED_LABEL_PREFIXES)]
    figures = [i for i in group_base["instances"] if i["entity"] != "SolvencyIIReport"]
    projection = {"model": {"sha": SHA, "path": solo["model"]["path"]},
                  "instances": [report, sfcr, *figures, *shared], "identities": group_identities(group_base)}

    shared_labels = {i["label"] for i in shared}
    group_overlay = {
        "attributes": merge_overlay_attributes([a for a in overlay["attributes"] if a["label"] in shared_labels] + [
            {"label": "group total", "attributes": {"segment": {"value": None, "source": "the group total has no segment"}}},
            {"label": "group own funds", "attributes": {
                "availableOwnFundsMcr": {"cells": ["S.23.01.22/R0530/C0010"]},
                "minimumCoverageRatio": {"cells": ["S.23.01.22/R0650/C0010"]}}}],
            RT_SHARED + with_level("group", TP_BLOCKS)),
        "instances": [],
    }
    group_overlay["attributes"] = merge_overlay_attributes(
        group_overlay["attributes"], [a for a in LINK_SHARED if a["label"] in shared_labels] + LINK_GROUP)  # no S.12/S.17 lines
    solo_overlay = {**overlay, "attributes": merge_overlay_attributes(
        overlay["attributes"], RT_SHARED + RT_SOLO + with_level("solo", TP_BLOCKS + TP_LINES) + LINK_SHARED + LINK_SOLO),
        "instances": []}
    for inst in overlay.get("instances", []):  # SCR components: the group template has the same rows
        s = copy.deepcopy(inst)
        s["attributes"].update({"consolidationLevel": {"value": "solo", "source": "solo SFCR"},
                                "jurisdiction": {"value": ["EU"], "source": "Solvency II undertaking"}})
        solo_overlay["instances"].append(s)
        g = yaml.safe_load(yaml.safe_dump(inst).replace("S.25.05.21", "S.25.05.22"))
        g["label"] = g["label"].replace("S.25.05 ", "S.25.05 group ")
        g["attributes"].update({"consolidationLevel": {"value": "group", "source": "group SFCR"},
                                "jurisdiction": {"value": ["EU"], "source": "Solvency II group"}})
        group_overlay["instances"].append(g)

    def as_components(ov: dict) -> dict:
        """RT-10: in the patched model the SCR module rows are SCRComponent rows, not CapitalRequirement rows."""
        after = copy.deepcopy(ov)
        for inst in after["instances"]:
            if inst["entity"] == "CapitalRequirement" and inst["label"].startswith("S.25.05"):
                inst["entity"] = "SCRComponent"
                inst["attributes"].pop("segment", None)
                inst["attributes"].pop("jurisdiction", None)
        return after

    out.mkdir(parents=True, exist_ok=True)
    head = "# Generated by scripts/nvidia-verum/rf_top100_projection.py; edit the generator, not this file.\n"
    pinned_projection = {**projection, "instances": [i for i in projection["instances"] if i["entity"] not in AFTER_ONLY_ENTITIES]}
    (out / "projection-group.yaml").write_text(head + yaml.safe_dump(pinned_projection, sort_keys=False, allow_unicode=True))
    (out / "projection-group-after.yaml").write_text(head + yaml.safe_dump(projection, sort_keys=False, allow_unicode=True))
    (out / "overlay-group.yaml").write_text(head + yaml.safe_dump(group_overlay, sort_keys=False, allow_unicode=True))
    (out / "overlay-solo.yaml").write_text(head + yaml.safe_dump(solo_overlay, sort_keys=False, allow_unicode=True))
    (out / "overlay-group-after.yaml").write_text(head + yaml.safe_dump(as_components(group_overlay), sort_keys=False, allow_unicode=True))
    (out / "overlay-solo-after.yaml").write_text(head + yaml.safe_dump(as_components(solo_overlay), sort_keys=False, allow_unicode=True))
    write_facts(out / "facts")
    rel = "../../ff-top100/rf"
    runs = {
        "run-solo-before.yaml": {"base": "sfcr_projection.yaml", "model": {"sha": SHA, "label": f"{SHA} (pinned)",
                                 "overlay": f"{rel}/overlay-solo.yaml",
                                 "facts": f"{rel}/facts", "out": "out/rf100-solo-before"}},
        "run-solo-after.yaml": {"base": "sfcr_projection.yaml", "model": {"sha": SHA, "file": PATCHED,
                                "skip_identities": PINNED_DEFINITION_IDENTITIES,
                                "label": f"{SHA} + sii-fix-patch + ff-fix-patch + rf-top100-patch",
                                "overlay": f"{rel}/overlay-solo-after.yaml",
                                "facts": f"{rel}/facts", "out": "out/rf100-solo-after"}},
        "run-group-before.yaml": {"base": f"{rel}/projection-group.yaml", "model": {"label": f"{SHA} (pinned)",
                                  "overlay": f"{rel}/overlay-group.yaml", "facts": f"{rel}/facts", "out": "out/rf100-group-before"}},
        "run-group-after.yaml": {"base": f"{rel}/projection-group-after.yaml", "model": {"file": PATCHED,
                                 "skip_identities": PINNED_DEFINITION_IDENTITIES,
                                 "label": f"{SHA} + sii-fix-patch + ff-fix-patch + rf-top100-patch",
                                 "overlay": f"{rel}/overlay-group-after.yaml", "facts": f"{rel}/facts", "out": "out/rf100-group-after"}},
    }
    for name, run in runs.items():
        (out / name).write_text(head + "# Paths are relative to scripts/nvidia-verum/.\n"
                                + yaml.safe_dump(run, sort_keys=False, allow_unicode=True))
    print("written", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
