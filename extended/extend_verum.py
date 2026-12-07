# ABOUTME: Channel A of the Verum extension: selects the high-confidence mappings, writes the SSSOM-style proposal pack,
# ABOUTME: and certifies the matching proposal attributes on the :3011 clone through its API (nothing touches Verum's source).
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env python extend_verum.py pack              # out/extension/mappings.sssom.tsv
    uv run --project .. --env-file .env python extend_verum.py certify           # PATCH certified=true on :3011

Rule (Serge, 19 Nov 2026): a mapping is high-confidence when it is tier T1, or judge-confirmed with all three checklist
answers true; exactMatch needs the checklist in both cases; construct classes C3 and C4 are left out.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

# The IRI prefix of Verum terms in the SSSOM file; set VERUM_NAMESPACE to your published namespace.
VERUM_NAMESPACE = os.environ.get("VERUM_NAMESPACE", "urn:verum:term:")


SOURCES = ["policycenter", "omg-pc", "claimcenter", "billingcenter", "contactmanager", "explore", "insurancenow", "socotra", "britecore", "cdm", "oasis", "opin", "eiopa"]
PROPOSAL_PREFIX = "^(GUIDEWIRE_PC|OMG_PC|GUIDEWIRE_CC|GUIDEWIRE_BC|GUIDEWIRE_AB|GUIDEWIRE_EX|GUIDEWIRE_IN|SOCOTRA|BRITECORE|CDM_PC|OASIS|OPIN|EIOPA_DPM) "
COLUMNS = ["subject_id", "subject_label", "predicate_id", "object_id", "object_label", "mapping_justification", "confidence",
           "mapping_tool", "mapping_source", "reviewer_id", "curation_status", "tier", "comment"]


def select(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for r in rows:
        if r["predicate_id"] == "NONE" or not r["object_label"] or r.get("construct_class") in ("C3", "C4"):
            continue
        ok = r.get("checklist_ok") == "yes"
        t1 = r.get("tier") == "T1" and r.get("status") == "machine-agreed"
        confirmed = r.get("status") == "judge-confirmed" and ok
        if r["predicate_id"] == "skos:exactMatch" and not ok:
            continue
        if t1 or confirmed:
            out.append(r)
    return out


def proposal_rows(rows: list[dict[str, str]], source: str) -> list[dict[str, str]]:
    out = []
    for r in rows:
        out.append({
            "subject_id": f"{r['standard']}:{r['subject_id']}", "subject_label": r["subject_label"],
            "predicate_id": r["predicate_id"], "object_id": f"verum:{r['object_label']}", "object_label": r["object_label"],
            "mapping_justification": "semapv:LexicalAndSemanticMatching" if r.get("tier") == "T1" else "semapv:ManualMappingCuration",
            "confidence": r["confidence"], "mapping_tool": "nvidia-verum passes A+B (DeepSeek judge) + Sonnet second judge",
            "mapping_source": source, "reviewer_id": "" if r.get("tier") == "T1" else "claude-sonnet-second-judge",
            "curation_status": r.get("status", ""), "tier": r.get("tier", ""), "comment": r["justification"][:300],
        })
    return out


def proposal_name(row: dict[str, str]) -> str:
    """The attribute name import_mappings gives a proposal: '<STANDARD> <subject_id> <subject_label>'."""
    return f"{row['standard'].upper()} {row['subject_id']} {row['subject_label']}"


def read_rows(source: str) -> list[dict[str, str]]:
    with open(Path("out") / source / "mapping.tsv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def pack() -> None:
    out = Path("out/extension")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in SOURCES:
        if (Path("out") / s / "mapping.tsv").exists():
            rows += proposal_rows(select(read_rows(s)), s)
    with open(out / "mappings.sssom.tsv", "w", newline="", encoding="utf-8") as fh:
        fh.write(f"# curie_map: verum: {VERUM_NAMESPACE} ; semapv: https://w3id.org/semapv/vocab/\n")
        fh.write("# mapping_set_id: nvidia-verum-high-confidence-2026-11\n")
        w = csv.DictWriter(fh, COLUMNS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(f"{len(rows)} high-confidence mappings -> {out / 'mappings.sssom.tsv'}; "
          f"{Counter(r['mapping_source'] for r in rows)}; predicates {Counter(r['predicate_id'] for r in rows)}")


def certify() -> None:
    import requests
    import yaml

    base = "http://localhost:3011"
    session = requests.Session()
    session.headers["Origin"] = base
    session.post(f"{base}/api/auth/sign-in/email", json={"email": os.environ["AUTO_ONTOLOGY_ADMIN_EMAIL"],
                 "password": os.environ["AUTO_ONTOLOGY_ADMIN_PASSWORD"]}, timeout=30).raise_for_status()
    exported = session.post(f"{base}/api/model/export", json={"databases": [], "format": "auto_ontology"}, timeout=600)
    exported.raise_for_status()
    doc = yaml.safe_load(exported.text)
    # The clone assigns its own attribute ids on import, so proposals are found by their name (one per column occurrence).
    by_name: dict[str, list[tuple[str, str]]] = {}
    for t in doc["semantic_layer"]["terms"]:
        for a in t["columns_attributes"]:
            by_name.setdefault(a["name"], []).append((t["id"], a["id"]))
    wanted = set()
    missing = 0
    for s in SOURCES:
        if not (Path("out") / s / "mapping.tsv").exists():
            continue
        for r in select(read_rows(s)):
            name = proposal_name(r)
            if name in by_name:
                wanted.add(name)
            else:
                missing += 1
    from map_standards import _pg

    with _pg("auto_ontology_verum") as conn:
        certified = {n for (n,) in conn.execute("select name from column_attribute where certified and name ~ %s",
                                                 (PROPOSAL_PREFIX,)).fetchall()}
    done, undone, failed = 0, 0, 0
    for name, flag in [(n, True) for n in wanted - certified] + [(n, False) for n in certified - wanted]:
        for tid, aid in by_name.get(name, []):
            resp = session.patch(f"{base}/api/terms/{tid}/column-attributes/{aid}", json={"certified": flag}, timeout=60)
            if resp.status_code < 300:
                done += flag
                undone += not flag
            else:
                failed += 1
                if failed <= 5:
                    print("  !", aid, resp.status_code, resp.text[:200])
    print(f"certified {done} and uncertified {undone} proposal attributes on :3011; now {len(wanted)} wanted; "
          f"{missing} not found in the model; {failed} failed")


if __name__ == "__main__":
    {"pack": pack, "certify": certify}[sys.argv[1]]()
