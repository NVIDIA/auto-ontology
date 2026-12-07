# ABOUTME: Channels B and C of the Verum extension: drafts new attributes on existing terms and new terms from the gap
# ABOUTME: columns that both passes left unmapped, with the API model as drafter, and loads them as provisional on :3011.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/, after extension_candidates.py for every source):

    uv run --project .. --env-file .env python draft_extension.py attributes   # out/extension/new-attributes.tsv
    uv run --project .. --env-file .env python draft_extension.py terms        # out/extension/new-terms.yaml
    uv run --project .. --env-file .env python draft_extension.py load         # provisional terms/attributes on :3011

Only gaps found by both passes are used. Every draft keeps its evidence (source:table.column). Names carry the prefix
PROVISIONAL on the clone so they are never confused with certified Verum content.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import uuid
from collections import defaultdict
from pathlib import Path

import yaml

from import_mappings import _NAMESPACE

SOURCES = ["policycenter", "omg-pc", "claimcenter", "billingcenter", "contactmanager", "explore", "insurancenow", "socotra", "britecore", "cdm", "oasis", "opin"]
OUT = Path("out/extension")
MIN_SOURCES = 2   # a provisional term or attribute needs support from two independent sources

ATTR_SYSTEM = """You curate an insurance ontology (Verum). One Verum term is given with its existing attributes, and a list of
source columns that mapped to this term's table but found no attribute. Propose new attributes for the term.
For each distinct business concept answer: "name" (camelCase, Verum style), "definition" (one sentence, at most 25 words,
in the form "The <what> of the <term>"), "decision": "add" when it is a business concept the term should carry;
"duplicate" when an existing attribute already means this (give "existing"); "skip" when it is configuration, workflow,
system bookkeeping, an API artefact, a foreign key, or specific to one vendor (give "reason").
Group columns that mean the same thing into one proposal and list all of them in "evidence" exactly as given (source:column).
Answer with JSON only: {"attributes": [{"name": "...", "definition": "...", "decision": "add|duplicate|skip", "existing": "...", "reason": "...", "evidence": ["source:column", ...]}]}"""

TERM_SYSTEM = """You curate an insurance ontology (Verum). Below are source tables that no Verum term covers (found by two
independent mapping passes), each with its definition, source and business columns, plus the list of existing Verum terms
with their domains. Propose new Verum terms. Group tables from different sources that mean the same concept into one term.
For each term answer: "name" (PascalCase, Verum style), "definition" (one sentence, at most 30 words, of the form
"A <parent concept> that <difference>"), "parent" (the closest existing Verum term, or empty), "domain" (one of the Verum
domains given), "attributes" (3 to 10 business attributes with camelCase name and one-sentence definition, drawn from the
columns), "evidence" (the source:table entries exactly as given), "decision": "add" for a business concept Verum should
model, "skip" for configuration, workflow, API plumbing, user administration or vendor-specific structure (give "reason").
Answer with JSON only: {"terms": [{"name": "...", "definition": "...", "parent": "...", "domain": "...", "attributes": [{"name": "...", "definition": "..."}], "evidence": [...], "decision": "add|skip", "reason": "..."}]}"""


def read_tsv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def group_attribute_gaps(per_source: dict[str, list[dict[str, str]]]) -> dict[str, list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for source, rows in per_source.items():
        for r in rows:
            if r["gap_in"] == "both" and r["on_term"]:
                groups[r["on_term"]].append({**r, "source": source})
    return dict(groups)


def parse_attribute_drafts(term: str, reply: dict) -> tuple[list[dict], list[dict]]:
    adds, skipped = [], []
    for a in reply.get("attributes", []) or []:
        ev = [e for e in a.get("evidence", []) or [] if isinstance(e, str)]
        rec = {"term": term, "name": str(a.get("name", "")).strip(), "definition": str(a.get("definition", "")).strip(),
               "decision": a.get("decision"), "existing": a.get("existing", ""), "reason": a.get("reason", ""),
               "evidence": ev, "sources": len({e.split(":")[0] for e in ev})}
        (adds if rec["decision"] == "add" and rec["name"] else skipped).append(rec)
    return adds, skipped


def parse_term_drafts(reply: dict) -> tuple[list[dict], list[dict]]:
    adds, skipped = [], []
    for t in reply.get("terms", []) or []:
        ev = [e for e in t.get("evidence", []) or [] if isinstance(e, str)]
        rec = {"name": str(t.get("name", "")).strip(), "definition": str(t.get("definition", "")).strip(), "parent": t.get("parent", "") or "",
               "domain": t.get("domain", "") or "", "attributes": [x for x in (t.get("attributes") or []) if isinstance(x, dict) and x.get("name")],
               "evidence": ev, "sources": len({e.split(":")[0] for e in ev}), "decision": t.get("decision"), "reason": t.get("reason", "")}
        (adds if rec["decision"] == "add" and rec["name"] else skipped).append(rec)
    return adds, skipped


def merge_by_name(drafts: list[dict]) -> list[dict]:
    """Drafts with the same name (case and spaces ignored) become one draft with the union of evidence and attributes."""
    merged: dict[str, dict] = {}
    for t in drafts:
        key = "".join(ch for ch in t["name"].lower() if ch.isalnum())
        if key not in merged:
            merged[key] = {**t, "evidence": list(t["evidence"]), "attributes": list(t["attributes"])}
            continue
        m = merged[key]
        m["evidence"] += [e for e in t["evidence"] if e not in m["evidence"]]
        names = {a["name"].lower() for a in m["attributes"]}
        m["attributes"] += [a for a in t["attributes"] if a["name"].lower() not in names]
        if len(t["definition"]) > len(m["definition"]):
            m["definition"] = t["definition"]
        m["parent"] = m["parent"] or t["parent"]
    for m in merged.values():
        m["sources"] = len({e.split(":")[0] for e in m["evidence"]})
    return list(merged.values())


def _skip_list(name: str) -> set[str]:
    p = OUT / name
    return {line.strip() for line in p.read_text().splitlines() if line.strip() and not line.startswith("#")} if p.exists() else set()


def load_terms() -> list[dict]:
    """Drafted terms with two or more sources, plus the curated terms file, minus the skip list."""
    skip = _skip_list("skip-terms.txt")
    drafted = yaml.safe_load((OUT / "new-terms.yaml").read_text())["terms"] if (OUT / "new-terms.yaml").exists() else []
    curated = yaml.safe_load((OUT / "curated-terms.yaml").read_text())["terms"] if (OUT / "curated-terms.yaml").exists() else []
    names = {t["name"] for t in curated}
    out = list(curated) + [t for t in drafted if t["sources"] >= MIN_SOURCES and t["name"] not in names]
    return [t for t in out if t["name"] not in skip]


def load_attributes() -> list[dict[str, str]]:
    skip = _skip_list("skip-attributes.txt")
    return [r for r in read_tsv(OUT / "new-attributes.tsv")
            if int(r["sources"]) >= MIN_SOURCES and f"{r['term']}.{r['attribute']}" not in skip]


def provisional_term(term: dict) -> dict:
    return {"id": str(uuid.uuid5(_NAMESPACE, f"provisional-term:{term['name']}")), "name": f"PROVISIONAL {term['name']}",
            "description": (f"Provisional term, not certified. {term['definition']} Parent: {term.get('parent') or 'none'}. "
                            f"Domain: {term.get('domain', '')}. Evidence: {', '.join(term['evidence'])}."),
            "represents": [], "columns_attributes": []}


def has_attribute(term: dict, name: str) -> bool:
    """The clone gives imported attributes its own ids, so a re-run must look for the attribute by name."""
    return any(a["name"] == name for a in term["columns_attributes"])


def provisional_attribute(attr: dict, column_id: str) -> dict:
    return {"id": str(uuid.uuid5(_NAMESPACE, f"provisional-attribute:{attr['term']}.{attr['name']}")),
            "name": f"PROVISIONAL {attr['term']}.{attr['name']}",
            "description": (f"Provisional attribute, not certified. {attr['definition']} "
                            f"Proposed from {attr['sources']} source(s): {', '.join(attr['evidence'][:8])}."),
            "column_id": column_id}


def _client():
    from llm_client import Client, UsageLog

    return Client(usage=UsageLog(Path("out/llm-usage.jsonl")))


def attributes() -> None:
    from map_schema import verum_targets

    terms, attrs = verum_targets()
    existing: dict[str, list[str]] = defaultdict(list)
    for a in attrs:
        existing[a.term].append(a.attribute)
    per_source = {s: read_tsv(Path("out") / s / "extension-attributes.tsv") for s in SOURCES
                  if (Path("out") / s / "extension-attributes.tsv").exists()}
    groups = group_attribute_gaps(per_source)
    client = _client()

    def one(item: tuple[str, list[dict[str, str]]]) -> tuple[list[dict], list[dict]]:
        term, rows = item
        rows = rows[:120]
        user = (f"TERM {term}: {terms.get(term, '')[:300]}\nEXISTING ATTRIBUTES: {', '.join(sorted(existing.get(term, []))[:150])}\n\n"
                f"GAP COLUMNS ({len(rows)})\n" + "\n".join(f"{r['source']}:{r['column']} | {r['attribute']} | {r['definition'][:200]}" for r in rows))
        try:
            return parse_attribute_drafts(term, client.json(ATTR_SYSTEM, user, purpose="draft-attributes"))
        except Exception as exc:  # noqa: BLE001
            print(f"  ! {term}: {exc}")
            return [], []
    adds, skipped = [], []
    for a, s in client.map(one, list(groups.items()), workers=8):
        adds += a
        skipped += s
    OUT.mkdir(parents=True, exist_ok=True)
    adds.sort(key=lambda a: (-a["sources"], a["term"], a["name"]))
    with open(OUT / "new-attributes.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["term", "attribute", "definition", "sources", "evidence"])
        for a in adds:
            w.writerow([a["term"], a["name"], a["definition"], a["sources"], "; ".join(a["evidence"])])
    with open(OUT / "skipped-attributes.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["term", "attribute", "decision", "existing", "reason", "evidence"])
        for a in skipped:
            w.writerow([a["term"], a["name"], a["decision"], a["existing"], a["reason"], "; ".join(a["evidence"])])
    multi = sum(a["sources"] >= 2 for a in adds)
    print(f"{len(groups)} terms with gaps; {len(adds)} new attributes drafted ({multi} from 2+ sources); {len(skipped)} skipped or duplicate; usage {client.usage.totals()}")


def terms() -> None:
    from map_schema import DOMAINS, verum_targets

    verum_terms, _ = verum_targets()
    domains = json.loads(DOMAINS.read_text())
    domain_names = sorted({f"{c}/{d.removeprefix('domain-')}" for c, d in domains.values()})
    term_lines = "\n".join(f"{n} ({'/'.join(domains.get(n, ['', '']))}): {verum_terms[n][:90]}" for n in sorted(verum_terms))
    rows = []
    for s in SOURCES:
        p = Path("out") / s / "extension-terms.tsv"
        if p.exists():
            rows += [{**r, "source": s} for r in read_tsv(p) if r["gap_in"] == "both"]
    client = _client()
    batches = [rows[i:i + 40] for i in range(0, len(rows), 40)]

    def one(batch: list[dict[str, str]]) -> tuple[list[dict], list[dict]]:
        user = (f"VERUM DOMAINS: {', '.join(domain_names)}\n\nEXISTING VERUM TERMS\n{term_lines}\n\nUNCOVERED TABLES ({len(batch)})\n"
                + "\n".join(f"{r['source']}:{r['tables']} | {r['term']} | {r['definition'][:200]} | columns: {r['attributes'][:300]}" for r in batch))
        try:
            return parse_term_drafts(client.json(TERM_SYSTEM, user, purpose="draft-terms"))
        except Exception as exc:  # noqa: BLE001
            print(f"  ! batch {batch[0]['tables']}: {exc}")
            return [], []
    adds, skipped = [], []
    for a, s in client.map(one, batches, workers=8):
        adds += a
        skipped += s
    adds = merge_by_name(adds)
    # Second pass, per domain: merge drafts that mean the same concept under different names.
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for t in adds:
        by_domain[t["domain"]].append(t)

    def merge_one(group: list[dict]) -> list[dict]:
        if len(group) < 2:
            return group
        slim = [{k: t[k] for k in ("name", "definition", "parent", "domain", "evidence")} | {"attributes": t["attributes"][:6]} for t in group]
        user = ("Merge these draft terms where two or more mean the same concept (synonyms, singular/plural, vendor names for one thing); "
                "keep the union of evidence and attributes; keep distinct concepts unchanged; decision add for all. Same JSON shape.\n"
                + json.dumps({"terms": slim}))
        try:
            merged, _ = parse_term_drafts(client.json(TERM_SYSTEM, user, purpose="merge-terms"))
            return merged or group
        except Exception as exc:  # noqa: BLE001
            print(f"  ! merge {group[0]['domain']}: {exc}")
            return group
    chunks = [g[i:i + 35] for g in by_domain.values() for i in range(0, len(g), 35)]
    adds = merge_by_name([t for part in client.map(merge_one, chunks, workers=8) for t in part])
    adds.sort(key=lambda t: (-t["sources"], t["name"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "new-terms.yaml").write_text(yaml.safe_dump({"terms": adds, "skipped": skipped}, sort_keys=False, allow_unicode=True))
    print(f"{len(rows)} uncovered tables -> {len(adds)} draft terms ({sum(t['sources'] >= 2 for t in adds)} from 2+ sources), "
          f"{len(skipped)} skipped; usage {client.usage.totals()}")


def load() -> None:
    import requests

    base = "http://localhost:3011"
    session = requests.Session()
    session.headers["Origin"] = base
    session.post(f"{base}/api/auth/sign-in/email", json={"email": os.environ["AUTO_ONTOLOGY_ADMIN_EMAIL"],
                 "password": os.environ["AUTO_ONTOLOGY_ADMIN_PASSWORD"]}, timeout=30).raise_for_status()
    exported = session.post(f"{base}/api/model/export", json={"databases": [], "format": "auto_ontology"}, timeout=600)
    exported.raise_for_status()
    doc = yaml.safe_load(exported.text)
    backup = Path("out/extension/verum-3011-before-extension.yaml")
    backup.write_text(exported.text)
    columns = {}
    for db in doc["data_layer"]["databases"]:
        for schema in db["schemas"]:
            for table in schema["tables"]:
                for column in table["columns"]:
                    columns[(schema.get("database_name") or "", table["name"], column["name"])] = column["id"]
    by_name = {t["name"]: t for t in doc["semantic_layer"]["terms"]}
    drafts = load_terms()
    new_terms = 0
    for t in drafts:
        rec = provisional_term(t)
        if rec["name"] not in by_name:
            doc["semantic_layer"]["terms"].append(rec)
            by_name[rec["name"]] = rec
            new_terms += 1
    standards = {s: None for s in SOURCES}
    from map_schema import SOURCES as SRC

    new_attrs, unresolved = 0, 0
    for row in load_attributes():
        term = by_name.get(row["term"])
        if term is None:
            unresolved += 1
            continue
        evidence = row["evidence"].split("; ")
        column_id = None
        for e in evidence:
            source, _, col = e.partition(":")
            table, _, column = col.partition(".")
            column_id = columns.get((SRC[source].standard, table, column)) if source in SRC else None
            if column_id:
                break
        if column_id is None:
            unresolved += 1
            continue
        attr = {"term": row["term"], "name": row["attribute"], "definition": row["definition"], "evidence": evidence, "sources": row["sources"]}
        rec = provisional_attribute(attr, column_id)
        if not has_attribute(term, rec["name"]):
            term["columns_attributes"].append(rec)
            new_attrs += 1
    out = Path("out/extension/verum-with-provisional.yaml")
    out.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    from import_mappings import _import_via_backend, upload_route

    if upload_route(out.stat().st_size) == "backend":
        status, text = _import_via_backend(out)
    else:
        with open(out, "rb") as fh:
            r = session.post(f"{base}/api/model/import", params={"replace": "false", "embed": "true"},
                             files={"file": (out.name, fh, "application/x-yaml")}, timeout=3000)
            status, text = r.status_code, r.text
    print(f"provisional terms {new_terms}, attributes {new_attrs}, unresolved {unresolved}; import {status} {text[:300]}")
    if status >= 400:
        raise RuntimeError("import failed")


if __name__ == "__main__":
    {"attributes": attributes, "terms": terms, "load": load}[sys.argv[1]]()
