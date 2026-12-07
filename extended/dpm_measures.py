# ABOUTME: Loads the judged EIOPA DPM value units onto the :3011 clone: metrics, measure groups and templates become instances
# ABOUTME: of PROVISIONAL ReportingMeasure; code lists become value-set proposals on the Verum term they map to.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/, after second_judge.py eiopa merge and checklist.py eiopa):

    uv run --project .. --env-file .env python dpm_measures.py load

The clone must have the eiopa_dpm database ingested (stacks/verum.env). Every proposal attaches to the source_id column of
the unit's DPM table, the same way clause patterns attach to pc_etlclausepattern.codeidentifier.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import uuid
from pathlib import Path

import yaml

from import_mappings import _NAMESPACE, attach_mappings

DATABASE = "eiopa_dpm"
MEASURE_KINDS = ("metric", "measure group", "template")
MAPPING = Path("out/eiopa/mapping.tsv")
UNITS = Path("out/eiopa/units.json")


def live(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [r for r in rows if r["predicate_id"] != "NONE" and r["object_label"]]


def split_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """(measure units, code-list units) among the rows that still propose a target."""
    kept = live(rows)
    return [r for r in kept if r["kind"] in MEASURE_KINDS], [r for r in kept if r["kind"] not in MEASURE_KINDS]


def role_of(target: str) -> str:
    return "value-domain" if "." in target else "instance"


def measure_record(row: dict[str, str], unit_name: str, column_id: str) -> dict:
    checklist = {"yes": "checklist passed", "no": "checklist failed"}.get(row.get("checklist_ok", ""), "no checklist")
    return {"id": str(uuid.uuid5(_NAMESPACE, f"provisional-measure:{row['standard']}:{row['subject_id']}")),
            "name": f"PROVISIONAL ReportingMeasure {row['standard'].upper()} {row['subject_id']} {row['subject_label']}",
            "description": (f"Provisional instance of ReportingMeasure: EIOPA DPM {row['kind']} \"{unit_name}\" has base "
                            f"{row['object_label']} ({row['predicate_id']}, role {role_of(row['object_label'])}, confidence "
                            f"{row['confidence']}, tier {row.get('tier', '')}, {row.get('status', '')}, {checklist}). {row['justification']}"),
            "column_id": column_id}


def lineage(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [{"database": DATABASE, "table": r["table"].lower(), "column": "source_id", "source_id": r["subject_id"]} for r in rows]


def load() -> None:
    import requests

    from draft_extension import has_attribute, provisional_term
    from import_mappings import _import_via_backend, upload_route

    base = "http://localhost:3011"
    session = requests.Session()
    session.headers["Origin"] = base
    session.post(f"{base}/api/auth/sign-in/email", json={"email": os.environ["AUTO_ONTOLOGY_ADMIN_EMAIL"],
                 "password": os.environ["AUTO_ONTOLOGY_ADMIN_PASSWORD"]}, timeout=30).raise_for_status()
    exported = session.post(f"{base}/api/model/export", json={"databases": [], "format": "auto_ontology"}, timeout=600)
    exported.raise_for_status()
    doc = yaml.safe_load(exported.text)
    Path("out/extension/verum-3011-before-dpm.yaml").write_text(exported.text)
    columns = {}
    for db in doc["data_layer"]["databases"]:
        for schema in db["schemas"]:
            if (schema.get("database_name") or "") != DATABASE:
                continue
            for table in schema["tables"]:
                for column in table["columns"]:
                    columns[(table["name"], column["name"])] = column["id"]
    with open(MAPPING, encoding="utf-8") as fh:
        measures, code_lists = split_rows(list(csv.DictReader(fh, delimiter="\t")))
    names = {u["source_id"]: u["name"] for u in json.loads(UNITS.read_text())}
    by_name = {t["name"]: t for t in doc["semantic_layer"]["terms"]}
    term_def = next(t for t in yaml.safe_load(Path("out/extension/curated-terms.yaml").read_text())["terms"] if t["name"] == "ReportingMeasure")
    rec = provisional_term(term_def)
    term = by_name.get(rec["name"])
    if term is None:
        doc["semantic_layer"]["terms"].append(rec)
        term = rec
    added, unresolved = 0, 0
    for r in measures:
        cid = columns.get((r["table"].lower(), "source_id"))
        if cid is None:
            unresolved += 1
            continue
        a = measure_record(r, names.get(r["subject_id"], r["subject_id"]), cid)
        if not has_attribute(term, a["name"]):
            term["columns_attributes"].append(a)
            added += 1
    doc, stats = attach_mappings(doc, code_lists, lineage(code_lists))
    out = Path("out/extension/verum-with-dpm.yaml")
    out.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    if upload_route(out.stat().st_size) == "backend":
        status, text = _import_via_backend(out)
    else:
        with open(out, "rb") as fh:
            resp = session.post(f"{base}/api/model/import", params={"replace": "false", "embed": "true"},
                                files={"file": (out.name, fh, "application/x-yaml")}, timeout=3000)
            status, text = resp.status_code, resp.text
    print(f"ReportingMeasure instances added {added}, unresolved {unresolved}; code-list proposals {stats}; import {status} {text[:200]}")
    if status >= 400:
        raise RuntimeError("import failed")


if __name__ == "__main__":
    {"load": load}[sys.argv[1]]()
