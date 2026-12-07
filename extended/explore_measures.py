# ABOUTME: Maps Guidewire Explore measures (period aggregates) onto the provisional ReportingMeasure term: the API model names
# ABOUTME: the record-level Verum attribute each measure aggregates, its grain, basis and aggregation; results load onto :3011.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env python explore_measures.py classify   # out/explore/measures.tsv
    uv run --project .. --env-file .env python explore_measures.py load       # provisional attributes on :3011

A measure is an Explore column whose description starts with 'Measure "<label>"'. Each becomes an instance of
PROVISIONAL ReportingMeasure on the clone, carrying base attribute, grain (MTD, QTD, YTD, ITD, point-in-time, none),
basis (current, prior, none) and aggregation (sum, count, average, ratio, min, max, none).
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import uuid
from pathlib import Path

import yaml

from import_mappings import _NAMESPACE

MEASURE = re.compile(r'^\s*Measure\s+"([^"]+)"')
GRAINS = {"MTD", "QTD", "YTD", "ITD", "point-in-time", "none"}
BASES = {"current", "prior", "none"}
AGGREGATIONS = {"sum", "count", "average", "ratio", "min", "max", "none"}
OUT = Path("out/explore/measures.tsv")

SYSTEM = """You classify analytics measures of an insurance reporting model against an insurance ontology (Verum).
For each measure: "base_attribute" = the record-level Verum attribute that the measure aggregates, chosen ONLY from the
candidates given, or null when none fits; "grain" = MTD, QTD, YTD, ITD, point-in-time or none; "basis" = current, prior
or none; "aggregation" = sum, count, average, ratio, min, max or none; "confidence" 0 to 1; "note" one short sentence.
Answer with JSON only: {"measures": [{"key": "...", "base_attribute": "...", "grain": "...", "basis": "...", "aggregation": "...", "confidence": 0.0, "note": "..."}]}"""


def measures(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    out = []
    for r in rows:
        m = MEASURE.match(r["description"] or "")
        if m:
            out.append({**r, "label": m.group(1), "key": f"{r['table']}.{r['column']}"})
    return out


def candidates(key: str, mapping: dict[str, dict[str, str]], retrieved: list[str]) -> list[str]:
    out = []
    m = mapping.get(key, {})
    for t in (m.get("a_target", ""), m.get("b_target", ""), *retrieved):
        if t and t not in out:
            out.append(t)
    return out


def parse_classification(reply: dict, allowed: dict[str, list[str]]) -> dict[str, dict]:
    out = {}
    for m in reply.get("measures", []) or []:
        key = m.get("key")
        if key not in allowed:
            continue
        base = m.get("base_attribute") or ""
        try:
            conf = min(1.0, max(0.0, float(m.get("confidence", 0))))
        except (TypeError, ValueError):
            conf = 0.0
        out[key] = {"base_attribute": base if base in allowed[key] else "",
                    "grain": m.get("grain") if m.get("grain") in GRAINS else "none",
                    "basis": m.get("basis") if m.get("basis") in BASES else "none",
                    "aggregation": m.get("aggregation") if m.get("aggregation") in AGGREGATIONS else "none",
                    "confidence": conf, "note": str(m.get("note", ""))}
    return out


def measure_attribute(m: dict, column_id: str) -> dict:
    return {"id": str(uuid.uuid5(_NAMESPACE, f"provisional-measure:{m['key']}")),
            "name": f"PROVISIONAL ReportingMeasure {m['key']}",
            "description": (f"Provisional instance of ReportingMeasure: \"{m['label']}\" aggregates {m['base_attribute'] or 'no Verum attribute'} "
                            f"with grain {m['grain']}, basis {m['basis']}, aggregation {m['aggregation']} (confidence {m['confidence']}). {m['note']}"),
            "column_id": column_id}


def classify() -> None:
    from llm_client import Client, UsageLog
    from map_schema import BM25, VERUM_ENRICHED, enriched_text, load_enriched, verum_targets

    with open("out/explore/columns.csv", encoding="utf-8") as fh:
        ms = measures(list(csv.DictReader(fh)))
    with open("out/explore/mapping.tsv", encoding="utf-8") as fh:
        mapping = {r["subject_label"]: r for r in csv.DictReader(fh, delimiter="\t")}
    _, attrs = verum_targets()
    verum = load_enriched(VERUM_ENRICHED)
    index = BM25([enriched_text(a.label, f"{a.term} {a.attribute} {a.description[:200]}", verum) for a in attrs])
    definitions = {a.label: a.description for a in attrs}
    allowed = {}
    for m in ms:
        hits = [attrs[i].label for i, _ in index.rank(f"{m['label']} {m['description']}", 6)]
        allowed[m["key"]] = candidates(m["key"], mapping, hits)
    client = Client(usage=UsageLog(Path("out/explore/llm-usage.jsonl")))
    batches = [ms[i:i + 25] for i in range(0, len(ms), 25)]

    def one(batch: list[dict]) -> dict[str, dict]:
        lines = []
        for m in batch:
            cands = "; ".join(f"{c}: {definitions.get(c, '')[:90]}" for c in allowed[m["key"]])
            lines.append(f"key={m['key']} | {m['description'][:300]}\n  candidates: {cands}")
        try:
            return parse_classification(client.json(SYSTEM, "\n".join(lines), purpose="measures"), allowed)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! {batch[0]['key']}: {exc}")
            return {}
    result: dict[str, dict] = {}
    for part in client.map(one, batches, workers=8):
        result.update(part)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["key", "label", "base_attribute", "grain", "basis", "aggregation", "confidence", "note"])
        for m in ms:
            c = result.get(m["key"], {"base_attribute": "", "grain": "none", "basis": "none", "aggregation": "none", "confidence": 0.0, "note": "no answer"})
            w.writerow([m["key"], m["label"], c["base_attribute"], c["grain"], c["basis"], c["aggregation"], c["confidence"], c["note"]])
    from collections import Counter
    print(f"{len(ms)} measures classified; with base attribute {sum(bool(c['base_attribute']) for c in result.values())}; "
          f"grains {Counter(c['grain'] for c in result.values())}; usage {client.usage.totals()}")


def load() -> None:
    import requests

    from draft_extension import provisional_term
    from import_mappings import _import_via_backend, upload_route

    base = "http://localhost:3011"
    session = requests.Session()
    session.headers["Origin"] = base
    session.post(f"{base}/api/auth/sign-in/email", json={"email": os.environ["AUTO_ONTOLOGY_ADMIN_EMAIL"],
                 "password": os.environ["AUTO_ONTOLOGY_ADMIN_PASSWORD"]}, timeout=30).raise_for_status()
    exported = session.post(f"{base}/api/model/export", json={"databases": [], "format": "auto_ontology"}, timeout=600)
    exported.raise_for_status()
    doc = yaml.safe_load(exported.text)
    Path("out/extension/verum-3011-before-measures.yaml").write_text(exported.text)
    columns = {}
    for db in doc["data_layer"]["databases"]:
        for schema in db["schemas"]:
            if (schema.get("database_name") or "") != "guidewire_ex":
                continue
            for table in schema["tables"]:
                for column in table["columns"]:
                    columns[(table["name"], column["name"])] = column["id"]
    by_name = {t["name"]: t for t in doc["semantic_layer"]["terms"]}
    term_def = next(t for t in yaml.safe_load(Path("out/extension/curated-terms.yaml").read_text())["terms"] if t["name"] == "ReportingMeasure")
    rec = provisional_term(term_def)
    term = by_name.get(rec["name"])
    if term is None:
        doc["semantic_layer"]["terms"].append(rec)
        term = rec
    existing = {a["id"] for a in term["columns_attributes"]}
    added, unresolved = 0, 0
    with open(OUT, encoding="utf-8") as fh:
        for m in csv.DictReader(fh, delimiter="\t"):
            table, column = m["key"].split(".", 1)
            cid = columns.get((table, column))
            if cid is None:
                unresolved += 1
                continue
            a = measure_attribute(m, cid)
            if a["id"] not in existing:
                term["columns_attributes"].append(a)
                added += 1
    out = Path("out/extension/verum-with-measures.yaml")
    out.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    if upload_route(out.stat().st_size) == "backend":
        status, text = _import_via_backend(out)
    else:
        with open(out, "rb") as fh:
            r = session.post(f"{base}/api/model/import", params={"replace": "false", "embed": "true"},
                             files={"file": (out.name, fh, "application/x-yaml")}, timeout=3000)
            status, text = r.status_code, r.text
    print(f"ReportingMeasure instances added {added}, unresolved {unresolved}; import {status} {text[:200]}")
    if status >= 400:
        raise RuntimeError("import failed")


if __name__ == "__main__":
    {"classify": classify, "load": load}[sys.argv[1]]()
