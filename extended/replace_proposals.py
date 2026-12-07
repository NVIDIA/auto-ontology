# ABOUTME: Replaces the pending mapping proposals of the schema sources on the :3011 clone: backs up the model, deletes the
# ABOUTME: old proposal attributes (and their vectors) by name prefix, then imports the current mapping.tsv of every source.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env python replace_proposals.py [source ...]

Without arguments all twelve schema sources are replaced. The backup is gated on HTTP 200.
"""
from __future__ import annotations

import csv
import os
import re
import sys
import time
from pathlib import Path

import yaml

from import_mappings import _import_via_backend, attach_mappings, upload_route
from map_schema import SOURCES
from map_standards import _pg

ALL = ["policycenter", "omg-pc", "claimcenter", "billingcenter", "contactmanager", "explore", "insurancenow", "socotra", "britecore", "cdm", "oasis", "opin"]


def prefix_pattern(standards: list[str]) -> str:
    return "^(" + "|".join(re.escape(s.upper()) for s in standards) + ") "


def proposal_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Rows that still propose a target after every gate; flagged and gap rows stay out."""
    return [r for r in rows if r["predicate_id"] != "NONE" and r["object_label"]]


def delete_old(standards: list[str]) -> tuple[int, int]:
    pattern = prefix_pattern(standards)
    with _pg("auto_ontology_verum") as conn:
        n_attr = conn.execute("delete from column_attribute where name ~ %s", (pattern,)).rowcount
        n_vec = conn.execute(
            "delete from vdb.semantic_layer where label = 'ColumnAttribute' and coalesce(langchain_metadata->>'name', '') ~ %s",
            (pattern,),
        ).rowcount
        conn.commit()
    return n_attr, n_vec


def main(names: list[str]) -> None:
    import requests

    base = "http://localhost:3011"
    session = requests.Session()
    session.headers["Origin"] = base
    session.post(f"{base}/api/auth/sign-in/email", json={"email": os.environ["AUTO_ONTOLOGY_ADMIN_EMAIL"],
                 "password": os.environ["AUTO_ONTOLOGY_ADMIN_PASSWORD"]}, timeout=30).raise_for_status()
    exported = session.post(f"{base}/api/model/export", json={"databases": [], "format": "auto_ontology"}, timeout=600)
    if exported.status_code != 200:
        raise RuntimeError(f"backup export failed: {exported.status_code}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = Path("out/import") / f"verum-3011-before-replace-{stamp}.yaml"
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_text(exported.text)
    print(f"backup {backup} ({backup.stat().st_size // 1024} KB)")
    standards = [SOURCES[n].standard for n in names]
    n_attr, n_vec = delete_old(standards)
    print(f"deleted {n_attr} old proposal attributes and {n_vec} vectors for {standards}")
    exported = session.post(f"{base}/api/model/export", json={"databases": [], "format": "auto_ontology"}, timeout=600)
    exported.raise_for_status()
    doc = yaml.safe_load(exported.text)
    total = {"mapped_elements": 0, "attributes_added": 0, "gaps": 0, "unresolved": 0}
    for name in names:
        src = SOURCES[name]
        with open(src.out / "mapping.tsv", encoding="utf-8") as fh:
            rows = proposal_rows(list(csv.DictReader(fh, delimiter="\t")))
        with open(src.out / "columns.csv", encoding="utf-8") as fh:
            lineage = list(csv.DictReader(fh))
        doc, stats = attach_mappings(doc, rows, lineage)
        print(f"{name}: {stats}")
        for k in total:
            total[k] += stats[k]
    out = Path("out/import/verum-with-mappings.yaml")
    out.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    if upload_route(out.stat().st_size) == "backend":
        status, text = _import_via_backend(out)
    else:
        with open(out, "rb") as fh:
            r = session.post(f"{base}/api/model/import", params={"replace": "false", "embed": "true"},
                             files={"file": (out.name, fh, "application/x-yaml")}, timeout=3000)
            status, text = r.status_code, r.text
    print(f"import {status}: {text[:400]}")
    print(f"total {total}")
    if status >= 400:
        raise RuntimeError("import failed")


if __name__ == "__main__":
    main(sys.argv[1:] or ALL)
