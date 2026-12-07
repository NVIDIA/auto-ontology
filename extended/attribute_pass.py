# ABOUTME: Lesson L09: for data points whose kept target is only an entity, a judge (DeepSeek on OpenRouter) picks one
# ABOUTME: attribute of that entity, from the accepted copy of the model, or none; the output goes to a second judge.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):
    python3 attribute_pass.py <mapping.tsv> <model.json> <cells-dictionary.json> <out.jsonl> <template prefix>...
Reads the rows of the given templates whose kept target (status machine-agreed or judge-confirmed) is an entity with no
attribute. Asks the judge, one call per entity and batch, to choose an attribute of that entity or NONE. Writes one
decision per data point; a data point that already has a decision in <out.jsonl> is skipped, so a run resumes.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

KEPT = {"machine-agreed", "judge-confirmed"}
PREDICATES = {"skos:exactMatch", "skos:broadMatch", "skos:narrowMatch", "skos:relatedMatch"}
BATCH = 12
SYSTEM = ("You map Solvency II public-disclosure data points (EIOPA DPM 2.8.2) to attributes of the Verum insurance "
          "ontology. The entity is already chosen; you choose the attribute that holds the data point's value, or NONE.")
FORMAT = ('Answer with JSON only: {"decisions": [{"key": "<data point as given>", "target": <attribute index or null>, '
          '"predicate": "skos:exactMatch|skos:broadMatch|skos:narrowMatch|skos:relatedMatch|NONE", "confidence": 0.0-1.0, '
          '"justification": "one sentence for this data point: why this attribute and not the runner-up, or why none"}]}. '
          "One decision per data point, in the order given. Never invent an index.")


def entity_attributes(onto: dict, entity_name: str) -> list[dict]:
    """The entity's attributes (coreAttributes, then objectProperties not already listed) with type and description."""
    entity = next((e for d in onto["entityDomains"] for e in d.get("entities", []) if e["name"] == entity_name), None)
    if entity is None:
        return []
    out = {a["name"]: a for a in entity.get("coreAttributes", []) if isinstance(a, dict)}
    for p in onto.get("objectProperties", {}).get(entity["id"], {}).get("properties", []):
        out.setdefault(p["name"], {"name": p["name"], "dataType": p.get("dataType", ""),
                                    "description": p.get("businessDescription", "")})
    return [{"name": a["name"], "dataType": a.get("dataType", ""), "description": (a.get("description") or "")[:300]}
            for a in out.values()]


def entity_only_rows(mapping: list[dict], prefixes: tuple[str, ...]) -> list[dict]:
    """Rows of the given templates whose kept target is an entity without an attribute."""
    out = []
    for r in mapping:
        code = r["subject_id"].split(".", 1)[1] if r["subject_id"].startswith("aps_cell.") else r["subject_id"]
        target = r["object_label"] if r.get("status") in KEPT else ""
        if code.startswith(prefixes) and target and "." not in target:
            out.append({"code": code, "entity": target, "predicate": r.get("predicate_id", "")})
    return out


def decision_for(raw: dict, candidates: list[dict], row: dict) -> dict:
    """One judge decision mapped back to an attribute name; an index out of range or NONE gives no attribute."""
    index = raw.get("target")
    predicate = raw.get("predicate", "NONE")
    ok = isinstance(index, int) and 0 <= index < len(candidates) and predicate in PREDICATES
    return {"code": row["code"], "entity": row["entity"], "before": row["entity"],
            "attribute": candidates[index]["name"] if ok else None,
            "target": f"{row['entity']}.{candidates[index]['name']}" if ok else row["entity"],
            "predicate": predicate if ok else "NONE", "confidence": raw.get("confidence"),
            "justification": raw.get("justification", "")}


def prompt(rows: list[dict], candidates: list[dict], labels: dict[str, dict]) -> str:
    points = "\n".join(f"- key: {r['code']} | row: {labels.get(r['code'], {}).get('row_label', '')} | column: "
                       f"{labels.get(r['code'], {}).get('col_label', '')}" for r in rows)
    attrs = "\n".join(f"[{i}] {a['name']} ({a['dataType']}): {a['description']}" for i, a in enumerate(candidates))
    return f"Entity: {rows[0]['entity']}\n\nAttributes:\n{attrs}\n\nData points:\n{points}\n\n{FORMAT}"


def main(argv: list[str]) -> None:
    from llm_client import Client, extract_json

    mapping = list(csv.DictReader(open(argv[0], newline=""), delimiter="\t"))
    onto = json.loads(Path(argv[1]).read_text())["ontology"]
    labels = {c["code"]: c for c in json.loads(Path(argv[2]).read_text())}
    out = Path(argv[3])
    done = {json.loads(line)["code"] for line in out.read_text().splitlines()} if out.exists() else set()
    rows = [r for r in entity_only_rows(mapping, tuple(argv[4:])) if r["code"] not in done]
    client = Client()
    by_entity: dict[str, list[dict]] = {}
    for r in rows:
        by_entity.setdefault(r["entity"], []).append(r)
    with out.open("a") as fh:
        for entity, items in by_entity.items():
            candidates = entity_attributes(onto, entity)
            for i in range(0, len(items), BATCH):
                batch = items[i:i + BATCH]
                reply = extract_json(client.chat(SYSTEM, prompt(batch, candidates, labels), purpose="L09 attribute pass"))
                got = {d.get("key"): d for d in (reply or {}).get("decisions", [])}
                for r in batch:
                    fh.write(json.dumps(decision_for(got.get(r["code"], {}), candidates, r), ensure_ascii=False) + "\n")
                fh.flush()
    print(f"{len(rows)} data points judged -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
