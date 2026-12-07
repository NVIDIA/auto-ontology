# ABOUTME: Compares the stages of the public-cell mapping against the reviewed SFCR bindings: pure retrieval of pass A
# ABOUTME: (vectors on the :3011 Auto Ontology stack, as run and re-queried) and pass B (BM25), judged passes, reconcile, second judge.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env --env-file .env.verum python sfcr_methods.py \\
        sfcr_bindings.yaml out/sfcr/<slug>/method-comparison.json

Reads out/eiopa-aps (units, candidate pools, pass mapping files, the final mapping). Retrieval is re-run read-only:
pass A embeds the unit texts with the NVIDIA endpoint and queries the :3011 vector store; pass B ranks with BM25.
A hit is a candidate equal to a bound attribute (Term.attribute); a term hit is a candidate of the bound term.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml

OUT = Path("out/eiopa-aps")
NATIVE_NOTE = (
    "Not produced. Auto Ontology maps a source to Verum terms only through its semantic compile on a stack that holds "
    "the Verum terms. On the shared :3011 clone the compile must stay off, because it rewrites the term layer. A "
    "throwaway copy needs a copy of auto_ontology_verum (1.7 GB) in the shared postgres container and a further "
    "compose stack on an 8.3 GB Docker VM, where several stacks at once crashed :3011 before. The clone stacks that "
    "do compile (one per source) create their own terms, not Verum terms, so their output cannot be scored against the "
    "bindings. The public cells would also have to become a source table of 1,268 columns, and Nemotron fails on wide "
    "tables.")


def _term(label: str) -> str:
    return label.split(".")[0]


def reference(bindings: list[dict], unit_of: dict[str, str]) -> dict[str, set[str]]:
    """Unit key -> every Verum attribute that a reviewed binding gives one of its cells."""
    out: dict[str, set[str]] = {}
    for b in bindings:
        for cell in b["cells"]:
            out.setdefault(unit_of[cell], set()).add(b["attribute"])
    return out


def ranked_hits(ranked: dict[str, list[str]], ref: dict[str, set[str]]) -> dict:
    att1 = att5 = term1 = term5 = 0
    for unit, wanted in ref.items():
        got = ranked.get(unit, [])
        terms = {_term(w) for w in wanted}
        att1 += bool(got[:1] and got[0] in wanted)
        att5 += any(g in wanted for g in got[:5])
        term1 += bool(got[:1] and _term(got[0]) in terms)
        term5 += any(_term(g) in terms for g in got[:5])
    n = len(ref)
    return {"items": n, "attribute_top1": att1, "attribute_top5": att5, "term_top1": term1, "term_top5": term5,
            "attribute_top1_rate": att1 / n, "attribute_top5_rate": att5 / n}


def choice_hits(chosen: dict[str, str], ref: dict[str, set[str]]) -> dict:
    counts = {"attribute": 0, "term_only": 0, "no_target": 0, "other": 0}
    for unit, wanted in ref.items():
        got = chosen.get(unit, "")
        key = ("no_target" if not got else "attribute" if got in wanted
               else "term_only" if _term(got) in {_term(w) for w in wanted} else "other")
        counts[key] += 1
    return {"items": len(ref), **counts, "attribute_rate": counts["attribute"] / len(ref)}


def pass_agreement(a: dict[str, str], b: dict[str, str]) -> dict:
    units = sorted(set(a) | set(b))
    same = sum(1 for u in units if a.get(u, "") == b.get(u, ""))
    term = sum(1 for u in units if _term(a.get(u, "")) == _term(b.get(u, "")))
    none = sum(1 for u in units if not a.get(u) and not b.get(u))
    return {"units": len(units), "same_target": same, "same_term": term, "both_none": none,
            "same_target_rate": same / len(units), "same_term_rate": term / len(units)}


def _tsv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


@dataclass
class _Folder:
    out: Path


def reconciled_before_second_judge() -> dict[str, str]:
    """Re-runs the reconcile step on copies of the two pass files, so the result before the second judge is exact."""
    from map_schema import reconcile

    with tempfile.TemporaryDirectory() as tmp:
        for p in ("a", "b"):
            (Path(tmp) / f"pass-{p}").mkdir()
            shutil.copy(OUT / f"pass-{p}" / "mapping.tsv", Path(tmp) / f"pass-{p}" / "mapping.tsv")
        reconcile(_Folder(Path(tmp)))
        return {r["subject_label"]: r["object_label"] for r in _tsv(Path(tmp) / "mapping.tsv")}


def retrieval_ranks(keys: list[str]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Pure retrieval, read-only: pass A vector search on :3011, pass B BM25 over the Verum attributes (top 12)."""
    from dataclasses import replace

    from auto_ontology.utils.embedding import embed_texts, get_embed_params
    from map_schema import BM25, verum_targets
    from map_values import SOURCES, embed_or_none, load_units

    units = {u.key: u for u in load_units(SOURCES["eiopa-aps"])}
    texts = [units[k].text for k in keys]
    _, attrs = verum_targets()
    index = BM25([f"{a.term} {a.attribute} {a.description[:200]}" for a in attrs])
    b = {k: [attrs[i].label for i, _ in index.rank(t, 12)] for k, t in zip(keys, texts)}
    params = replace(get_embed_params(), inference_batch_size=32, nim_http_max_concurrent=8)
    vectors = embed_or_none(texts, params, embed_texts)
    a = {k: (vector_ranks(v, 12) if v is not None else []) for k, v in zip(keys, vectors)}
    return a, b


def vector_ranks(vector: list[float], k: int) -> list[str]:
    """The k nearest Verum attributes on :3011, read-only. The session turns on the HNSW iterative scan: without it the
    index returns only the nearest neighbours before the proposal filter, and for these units all of them are the
    PROVISIONAL ReportingMeasure / EIOPA_DPM proposals loaded on 24 Nov, so the filtered result is empty."""
    from map_standards import PROPOSAL_FILTER, _pg

    literal = "[" + ",".join(f"{x:.6f}" for x in vector) + "]"
    with _pg("auto_ontology_verum") as conn:
        conn.execute("set hnsw.iterative_scan = relaxed_order")
        rows = conn.execute(
            "select langchain_metadata->>'term_name', langchain_metadata->>'name' from vdb.semantic_layer "
            "where label = 'ColumnAttribute' and " + PROPOSAL_FILTER + " order by embedding <=> %s::halfvec limit %s",
            (literal, k)).fetchall()
    return [f"{t}.{n}" for t, n in rows]


def retrieved_in_run(pool: list[str], hints: list[str]) -> list[str]:
    """The attributes that pass A retrieval actually put into a judged pool (the pool minus the hints and the terms)."""
    return [c for c in pool if "." in c and c not in hints]


def main(argv: list[str]) -> None:
    config = yaml.safe_load(Path(argv[0]).read_text())
    units = json.loads((OUT / "units.json").read_text())
    unit_of = {cell: f"aps_cell.{u['source_id']}" for u in units for cell in u["cells"]}
    ref = reference(config["bindings"], unit_of)
    keys = sorted(ref)
    retrieval_a, retrieval_b = retrieval_ranks(keys)
    pools = {p: json.loads((OUT / f"pass-{p}" / "values" / "candidates.json").read_text()) for p in "ab"}
    hints = {f"aps_cell.{u['source_id']}": u["hints"] for u in units}
    empty_a = sum(1 for k, pool in pools["a"].items() if not retrieved_in_run(pool, hints.get(k, [])))
    judged = {p: {r["subject_label"]: r["object_label"] for r in _tsv(OUT / f"pass-{p}" / "mapping.tsv")} for p in "ab"}
    final = {r["subject_label"]: (r["object_label"] if r["status"] not in ("flagged", "gap") else "")
             for r in _tsv(OUT / "mapping.tsv")}
    reconciled = reconciled_before_second_judge()
    on_ref = lambda d: {k: d.get(k, "") for k in keys}  # noqa: E731
    result = {
        "reference": {"units": len(keys), "bindings": len(config["bindings"]),
                      "note": "The reference is small: 27 reviewed bindings over 27 distinct cells, drafted by the agent "
                              "and not yet confirmed by a person. Rates move by about 4 points per unit."},
        "stages": {
            "pass A retrieval as run (attributes in the judged pool)": ranked_hits(
                {k: retrieved_in_run(pools["a"].get(k, []), hints.get(k, [])) for k in keys}, ref),
            "pass A retrieval (vector, :3011)": ranked_hits(retrieval_a, ref),
            "pass B retrieval (BM25)": ranked_hits(retrieval_b, ref),
            "pass A pool as judged (hints + retrieval)": ranked_hits({k: pools["a"].get(k, []) for k in keys}, ref),
            "pass B pool as judged (hints + retrieval)": ranked_hits({k: pools["b"].get(k, []) for k in keys}, ref),
            "pass A judged": choice_hits(on_ref(judged["a"]), ref),
            "pass B judged": choice_hits(on_ref(judged["b"]), ref),
            "reconciled (before second judge)": choice_hits(on_ref(reconciled), ref),
            "after second judge": choice_hits(on_ref(final), ref),
        },
        "pass_a_retrieval_in_run": {"units": len(pools["a"]), "units_without_any_retrieved_attribute": empty_a,
                                    "cause": "HNSW index scan without iterative scan; the nearest neighbours are all "
                                             "filtered-out proposals (PROVISIONAL ReportingMeasure / EIOPA_DPM)."},
        "pass_agreement": {"all units": pass_agreement(judged["a"], judged["b"]),
                           "reference units": pass_agreement(on_ref(judged["a"]), on_ref(judged["b"]))},
        "native Auto Ontology proposals": NATIVE_NOTE,
        "per_unit": {k: {"reference": sorted(ref[k]), "retrieval_a_top5": retrieval_a.get(k, [])[:5],
                         "retrieval_b_top5": retrieval_b.get(k, [])[:5], "judged_a": judged["a"].get(k, ""),
                         "judged_b": judged["b"].get(k, ""), "reconciled": reconciled.get(k, ""), "final": final.get(k, "")}
                     for k in keys},
    }
    Path(argv[1]).write_text(json.dumps(result, indent=1))
    for name, s in result["stages"].items():
        print(f"{name:45} {json.dumps({k: v for k, v in s.items() if not k.endswith('rate')})}")
    print(json.dumps(result["pass_agreement"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
