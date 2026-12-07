# ABOUTME: Writes the Guidewire-only model (Auto-Ontology's compile of guidewire_pc on :3013) as Apache Ossie documents.
# ABOUTME: Folds tables compiled into several terms into one term, optionally notes the Verum mappings, then runs Auto-Ontology's converter.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. python ossie_export.py <native export yaml> <out dir> [mapping.tsv tables.tsv]

Auto-Ontology's own Ossie export refuses a table that its compile split into several terms
(29 of 564 PolicyCenter tables), because each Ossie dataset is backed by one table. This keeps,
per table, the term with the most attributes and moves the others' attributes onto it.
"""

from __future__ import annotations

import copy
import csv
import io
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from import_mappings import _columns_by_name


def one_term_per_table(doc: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list[str]]]:
    out = copy.deepcopy(doc)
    _, owner = _columns_by_name(out)
    table_names = {
        t["id"]: t["name"]
        for db in out["data_layer"]["databases"]
        for s in db["schemas"]
        for t in s["tables"]
    }
    terms = out["semantic_layer"]["terms"]
    by_table: dict[str, list[dict]] = defaultdict(list)
    for t in terms:
        for table_id in t["represents"]:
            by_table[table_id].append(t)
    folded: dict[str, list[str]] = {}
    for table_id, owners in by_table.items():
        if len(owners) < 2:
            continue
        keep = max(owners, key=lambda t: len(t["columns_attributes"]))
        taken = {a["name"] for a in keep["columns_attributes"]}
        for t in owners:
            if t is keep:
                continue
            moving = [a for a in t["columns_attributes"] if owner.get(a.get("column_id")) == table_id]
            for a in moving:
                a = dict(a)
                if a["name"] in taken:
                    a["name"] = f"{a['name']} ({t['name']})"
                taken.add(a["name"])
                keep["columns_attributes"].append(a)
            t["columns_attributes"] = [a for a in t["columns_attributes"] if a not in moving]
            t["represents"] = [x for x in t["represents"] if x != table_id]
            folded.setdefault(table_names.get(table_id, table_id), []).append(t["name"])
    out["semantic_layer"]["terms"] = [t for t in terms if t["represents"]]
    return out, folded


def annotate(doc: dict[str, Any], mapping: list[dict[str, str]], tables: dict[str, str]) -> dict[str, Any]:
    """Append the proposed Verum target to each term (per table) and attribute (per column) description."""
    out = copy.deepcopy(doc)
    columns, owner = _columns_by_name(out)
    column_key = {cid: f"{table}.{column}" for (_, table, column), cid in columns.items()}
    table_name = {cid: key.split(".")[0] for cid, key in column_key.items()}
    by_key = {r["subject_label"]: r for r in mapping if r["predicate_id"] != "NONE"}
    for t in out["semantic_layer"]["terms"]:
        owned = {table_name.get(a.get("column_id")) for a in t["columns_attributes"]}
        notes = [tables[name] for name in sorted(n for n in owned if n) if tables.get(name)]
        if notes:
            t["description"] = f"{t.get('description') or ''} Verum: {'; '.join(notes)}.".strip()
        for a in t["columns_attributes"]:
            r = by_key.get(column_key.get(a.get("column_id"), ""))
            if r:
                a["description"] = (
                    f"{a.get('description') or ''} Verum: {r['predicate_id']} {r['object_label']} "
                    f"({r['confidence']}, {r.get('agreement', '')})."
                ).strip()
    return out


def to_ossie_zip(doc: dict[str, Any]) -> bytes:
    """Auto-Ontology's converter, as its own export uses it: semantic model, ontology and mapping."""
    from ossie_nvidia_auto_ontology import convert_auto_ontology_to_ossie, convert_auto_ontology_to_ossie_ontology

    source = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
    ontology, mapping = convert_auto_ontology_to_ossie_ontology(
        source, semantic_model_iri="./semantic_model.yaml", ontology_iri="./ontology.yaml"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("semantic_model.yaml", convert_auto_ontology_to_ossie(source))
        archive.writestr("ontology.yaml", ontology)
        archive.writestr("mapping.yaml", mapping)
    return buffer.getvalue()


def main(native: Path, out_dir: Path, mapping_tsv: Path | None = None, tables_tsv: Path | None = None) -> None:
    doc, folded = one_term_per_table(yaml.safe_load(native.read_text()))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "guidewire-pc-ossie.zip").write_bytes(to_ossie_zip(doc))
    print(f"folded {sum(len(v) for v in folded.values())} terms on {len(folded)} tables; "
          f"{len(doc['semantic_layer']['terms'])} terms -> {out_dir / 'guidewire-pc-ossie.zip'}")
    if mapping_tsv and tables_tsv:
        with open(mapping_tsv, encoding="utf-8") as fh:
            mapping = list(csv.DictReader(fh, delimiter="\t"))
        with open(tables_tsv, encoding="utf-8") as fh:
            tables = {
                r["table"]: ", ".join(f"{t} ({p} {c})" for t, p, c in zip(
                    r["terms"].split(";"), r["predicates"].split(";"), r["confidences"].split(";")))
                for r in csv.DictReader(fh, delimiter="\t") if r["terms"]
            }
        (out_dir / "guidewire-pc-ossie-with-verum-mappings.zip").write_bytes(to_ossie_zip(annotate(doc, mapping, tables)))
        print(f"annotated -> {out_dir / 'guidewire-pc-ossie-with-verum-mappings.zip'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), *[Path(a) for a in sys.argv[3:5]])
