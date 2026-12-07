# ABOUTME: Maps WCIO/IAIABC elements onto the Verum ontology with Auto-Ontology's own embedding, vector store and LLM.
# ABOUTME: Retrieval from :3011's pgvector semantic layer, SKOS judging per the mapping spec, SSSOM rows + run comparison.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/, env from .env + .env.verum so embeddings match :3011):

    uv run --project .. --env-file .env --env-file .env.verum \
        python map_standards.py ../../mapping-framework out/mapping

Inputs: out/standards/columns.csv (lineage), the staging instance's compiled semantic layer
(database auto_ontology_wcs) and the Verum clone's vector store (auto_ontology_verum).
Decisions are cached in <out>/decisions.jsonl, so an interrupted run resumes.
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# Mapping proposals imported into :3011 are attributes too; retrieval must not offer a past run's answers.
PROPOSAL_FILTER = "coalesce(langchain_metadata->>'name', '') !~ '^(WCIO|IAIABC|GUIDEWIRE_PC|OMG_PC|GUIDEWIRE_CC|GUIDEWIRE_BC|GUIDEWIRE_AB|GUIDEWIRE_EX|GUIDEWIRE_IN|SOCOTRA|BRITECORE|PROVISIONAL|CDM_PC|OASIS|OPIN|EIOPA_DPM) '"

PREDICATES = (
    "skos:exactMatch",
    "skos:broadMatch",
    "skos:narrowMatch",
    "skos:relatedMatch",
    "NONE",
)

SPEC_RULES = """You map one element of a US workers' compensation data standard onto an insurance ontology.
Pick at most ONE candidate attribute and a SKOS predicate:
- skos:exactMatch: the same concept with the same extension. Use it only when the evidence shows the same concept; there is no target share for any predicate.
- skos:broadMatch: the candidate is broader than the element.
- skos:narrowMatch: the candidate is narrower than the element.
- skos:relatedMatch: associated, partial overlap, not substitutable.
- NONE: no candidate fits. A gap is a result, not a failure.
Construct class: C1 direct attribute; C2 derived value (a calculation over attributes); C3 relational construct
(a query, not an attribute); C4 role-dependent (the same party is employer here, payer there); C5 absent concept.
If the element is too thin to tell what it means, answer NONE with not_observed=true.
Confidence = your honest belief the mapping survives expert review: 0.85-1.00 name, definition and type all agree;
0.60-0.84 right area, some doubt; 0.30-0.59 plausible, mostly on the name; 0.01-0.29 a guess. A confident wrong
answer costs more than an honest gap. Workers' compensation has areas the ontology may not model at all
(injury coding, class codes, experience modification, indemnity benefit types, wages, return-to-work)."""


@dataclass
class Element:
    standard: str
    source_id: str
    name: str
    definition: str | None
    tables: list[str]
    column_type: str
    compiled_term: str | None = None
    compiled_attribute: str | None = None
    compiled_description: str | None = None


@dataclass
class Candidate:
    term: str
    attribute: str
    description: str
    score: float

    @property
    def label(self) -> str:
        return f"{self.term}.{self.attribute}"


class MappingDecision(BaseModel):
    predicate: Literal[PREDICATES]  # type: ignore[valid-type]
    target: int | None = Field(
        description="Index of the chosen candidate, or null for NONE"
    )
    cardinality: Literal["1:1", "1:n", "n:1", "n:n", ""] = ""
    confidence: float = Field(ge=0.0, le=1.0)
    construct_class: Literal["C1", "C2", "C3", "C4", "C5"]
    not_observed: bool = False
    justification: str = Field(
        description="One sentence: why this target and not the runner-up"
    )


def evidence_text(e: Element) -> str:
    parts = [f"{e.standard.upper()} element {e.source_id}: {e.name}"]
    if e.definition:
        parts.append(f"Definition: {e.definition}")
    parts.append(f"Record layouts: {', '.join(e.tables)}. Field type: {e.column_type}.")
    if e.compiled_term:
        parts.append(
            f"Auto-Ontology compiled it as attribute '{e.compiled_attribute}' of term '{e.compiled_term}': "
            f"{e.compiled_description or ''}".rstrip()
        )
    return "\n".join(parts)


def candidate_lines(candidates: list[Candidate]) -> str:
    return "\n".join(
        f"[{i}] {c.label}: {c.description}" for i, c in enumerate(candidates)
    )


def to_row(
    e: Element, candidates: list[Candidate], d: MappingDecision
) -> dict[str, str]:
    chosen = (
        candidates[d.target]
        if d.target is not None and 0 <= d.target < len(candidates)
        else None
    )
    predicate = d.predicate if chosen is not None and d.predicate != "NONE" else "NONE"
    justification = d.justification.replace("\t", " ").replace("\n", " ")
    confidence = d.confidence
    if d.not_observed and predicate == "NONE":
        confidence = 0.0
        justification = f"NOT OBSERVED: {justification}"
    rank = candidates.index(chosen) + 1 if chosen and predicate != "NONE" else None
    return {
        "standard": e.standard,
        "subject_id": e.source_id,
        "subject_label": e.name,
        "predicate_id": predicate,
        "object_label": chosen.label if chosen and predicate != "NONE" else "",
        "mapping_cardinality": d.cardinality if predicate != "NONE" else "",
        "confidence": f"{confidence:.2f}",
        "construct_class": d.construct_class,
        "retrieval_rank": str(rank) if rank else "",
        "retrieval_score": f"{chosen.score:.3f}"
        if chosen and predicate != "NONE"
        else "",
        "compiled_as": f"{e.compiled_term}.{e.compiled_attribute}"
        if e.compiled_term
        else "",
        "tables": ";".join(e.tables),
        "justification": justification,
    }


def judging_packet(e: Element, candidates: list[Candidate]) -> dict[str, object]:
    """What a sub-agent judge needs for one element: key, evidence, numbered candidates."""
    return {
        "key": f"{e.standard}:{e.source_id}",
        "element": evidence_text(e),
        "candidates": candidate_lines(candidates).splitlines(),
    }


def slices(items: list, n: int) -> list[list]:
    """*items* in *n* contiguous slices whose sizes differ by at most one."""
    size, extra = divmod(len(items), n)
    out, start = [], 0
    for i in range(n):
        end = start + size + (1 if i < extra else 0)
        out.append(items[start:end])
        start = end
    return out


def compare(new: list[dict[str, str]], prior: list[dict[str, str]]) -> dict[str, int]:
    old = {r["subject_id"]: r for r in prior}
    c = Counter()
    for r in new:
        p = old.get(r["subject_id"])
        if p is None:
            continue
        c["both"] += 1
        n_mapped, p_mapped = r["predicate_id"] != "NONE", p["predicate_id"] != "NONE"
        c["same_mapped_or_none"] += n_mapped == p_mapped
        if n_mapped and p_mapped:
            c["both_mapped"] += 1
            c["same_target"] += r["object_label"] == p["object_label"]
            c["same_entity"] += (
                r["object_label"].split(".")[0] == p["object_label"].split(".")[0]
            )
        c["new_only_mapped"] += n_mapped and not p_mapped
        c["prior_only_mapped"] += p_mapped and not n_mapped
    return dict(c)


# ---------------------------------------------------------------------------
# Live pipeline
# ---------------------------------------------------------------------------


def _pg(database: str):
    import psycopg

    return psycopg.connect(
        host="localhost",
        port=5432,
        user="postgres",
        password=os.environ["POSTGRES_PASSWORD"],
        dbname=database,
    )


def load_elements(framework: Path, lineage: Path) -> list[Element]:
    with open(framework / "wcio/source/wcio-elements.csv", encoding="utf-8") as fh:
        definitions = {r["den"]: r["definition"] for r in csv.DictReader(fh)}
    with open(lineage, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    compiled = {}
    with _pg("auto_ontology_wcs") as conn:
        for db, tbl, col, attr, desc, term in conn.execute(
            """select d.name, t.name, c.name, a.name, a.description, a.term_name
               from catalog_column c
               join catalog_table t on t.id = c.table_id
               join catalog_schema s on s.id = t.schema_id
               join catalog_database d on d.id = s.database_id
               left join column__has_attribute h on h.column_id = c.id
               left join column_attribute a on a.id = h.attribute_id"""
        ):
            if attr and (db, tbl, col) not in compiled:
                compiled[(db, tbl, col)] = (term, attr, desc)
    elements: dict[tuple[str, str], Element] = {}
    for r in rows:
        key = (r["database"], r["source_id"])
        e = elements.get(key)
        if e is None:
            e = elements[key] = Element(
                r["database"],
                r["source_id"],
                r["source_name"],
                definitions.get(r["source_id"]) if r["database"] == "wcio" else None,
                [],
                r["type"],
            )
        e.tables.append(r["table"])
        hit = compiled.get((r["database"], r["table"], r["column"]))
        if hit and not e.compiled_term:
            e.compiled_term, e.compiled_attribute, e.compiled_description = hit
    return list(elements.values())


def retrieve(
    vectors: list[list[float]], k: int, label: str = "ColumnAttribute", iterative: bool = True
) -> list[list[Candidate]]:
    """iterative=False gives the plain index scan, only to audit runs made before the fix."""
    out = []
    with _pg("auto_ontology_verum") as conn:
        # The HNSW index returns its nearest rows before the WHERE filter; when those are all proposals the filter would
        # leave nothing. The iterative scan keeps reading the index until k rows pass the filter, in exact order.
        conn.execute(f"set hnsw.iterative_scan = {'strict_order' if iterative else 'off'}")
        for v in vectors:
            literal = "[" + ",".join(f"{x:.6f}" for x in v) + "]"
            rows = conn.execute(
                """select langchain_metadata->>'term_name', langchain_metadata->>'name', content,
                          1 - (embedding <=> %s::halfvec) as score
                   from vdb.semantic_layer where label = %s and """
                + PROPOSAL_FILTER
                + """
                   order by embedding <=> %s::halfvec limit %s""",
                (literal, label, literal, k),
            ).fetchall()
            out.append(
                [
                    Candidate(
                        term or name,
                        name if label == "ColumnAttribute" else "",
                        _description(content),
                        score,
                    )
                    for term, name, content, score in rows
                ]
            )
    return out


def merge_pool(knn: list[Candidate], expanded: list[Candidate]) -> list[Candidate]:
    """Nearest attributes plus every attribute of the top entities, best score first, no repeats."""
    seen: dict[str, Candidate] = {}
    for c in knn + expanded:
        seen.setdefault(c.label, c)
    return sorted(seen.values(), key=lambda c: c.score, reverse=True)


def retrieve_pool(
    vectors: list[list[float]], k_attributes: int = 12, k_terms: int = 5
) -> list[list[Candidate]]:
    """Entity-first retrieval: attribute kNN alone finds the right target ~31% of the time,
    adding all attributes of the top-5 entities ~57% (measured on the annotator sample)."""
    knn = retrieve(vectors, k=k_attributes)
    terms = retrieve(vectors, k=k_terms, label="Term")
    out = []
    with _pg("auto_ontology_verum") as conn:
        for v, near, top in zip(vectors, knn, terms):
            literal = "[" + ",".join(f"{x:.6f}" for x in v) + "]"
            rows = conn.execute(
                """select langchain_metadata->>'term_name', langchain_metadata->>'name', content,
                          1 - (embedding <=> %s::halfvec) as score
                   from vdb.semantic_layer
                   where label = 'ColumnAttribute' and langchain_metadata->>'term_name' = any(%s) and """
                + PROPOSAL_FILTER,
                (literal, [t.term for t in top]),
            ).fetchall()
            expanded = [Candidate(t, n, _description(c), s) for t, n, c, s in rows]
            out.append(merge_pool(near, expanded))
    return out


def _description(content: str) -> str:
    """'ColumnAttribute: x of Term Y. Description...' -> 'Description...'."""
    head, _, rest = content.partition(". ")
    return (rest or head)[:300]


def _judge(llm, e: Element, candidates: list[Candidate]) -> MappingDecision | None:
    from auto_ontology.utils.llm_invoke import invoke_with_structured_output
    from langchain_core.messages import HumanMessage, SystemMessage

    messages = [
        SystemMessage(content=SPEC_RULES),
        HumanMessage(
            content=f"ELEMENT\n{evidence_text(e)}\n\nCANDIDATES\n{candidate_lines(candidates)}"
        ),
    ]
    return invoke_with_structured_output(llm, messages, MappingDecision)


def _read_prior(framework: Path, standard: str) -> list[dict[str, str]]:
    rows = []
    for path in sorted(glob.glob(str(framework / standard / "out" / "*.tsv"))):
        with open(path, encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh, delimiter="\t"))
    return rows


def main(framework: Path, out_dir: Path) -> None:
    from dataclasses import replace

    from auto_ontology.utils.embedding import embed_texts, get_embed_params
    from auto_ontology.utils.llm_invoke import get_llm_client

    out_dir.mkdir(parents=True, exist_ok=True)
    elements = load_elements(framework, Path("out/standards/columns.csv"))
    # MAP_ONLY: a TSV whose subject_id column limits the run (e.g. the annotator sample).
    if only := os.environ.get("MAP_ONLY"):
        with open(only, encoding="utf-8") as fh:
            keep = {r["subject_id"] for r in csv.DictReader(fh, delimiter="\t")}
        elements = [e for e in elements if e.source_id in keep]
    print(
        f"elements: {len(elements)}, compiled by Auto-Ontology: {sum(1 for e in elements if e.compiled_term)}"
    )

    params = replace(
        get_embed_params(), inference_batch_size=32, nim_http_max_concurrent=8
    )
    vectors = embed_texts([evidence_text(e) for e in elements], params, "query")
    shortlists = retrieve_pool(vectors)

    # MAP_EXPORT_SLICES=N: write judging packets for N sub-agents instead of calling a model.
    if n_slices := int(os.environ.get("MAP_EXPORT_SLICES") or 0):
        packets = [judging_packet(e, c) for e, c in zip(elements, shortlists)]
        (out_dir / "packets").mkdir(exist_ok=True)
        for i, part in enumerate(slices(packets, n_slices), 1):
            (out_dir / "packets" / f"slice-{i:02d}.json").write_text(
                json.dumps(part, indent=1)
            )
        (out_dir / "spec.txt").write_text(SPEC_RULES)
        print(
            f"exported {len(packets)} packets in {n_slices} slices to {out_dir / 'packets'}"
        )
        return

    cache_path = out_dir / "decisions.jsonl"
    cache: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            item = json.loads(line)
            cache[item["key"]] = item["decision"]
    todo = [
        (e, c)
        for e, c in zip(elements, shortlists)
        if f"{e.standard}:{e.source_id}" not in cache
    ]
    # MAP_NO_LLM=1: decisions come from sub-agents; assemble only, never call a model.
    if os.environ.get("MAP_NO_LLM"):
        print(f"no-LLM mode: {len(todo)} element(s) have no decision and are left out")
        todo = []
    else:
        # MAP_MODEL overrides the reasoning model the deployment would use.
        llm = get_llm_client(model=os.environ.get("MAP_MODEL") or None)
    print(f"judging {len(todo)} (cached {len(cache)})")

    def work(pair):
        e, c = pair
        return e, _judge(llm, e, c)

    with ThreadPoolExecutor(max_workers=8) as pool, open(cache_path, "a") as fh:
        for done, (e, decision) in enumerate(pool.map(work, todo), 1):
            if decision is not None:
                key = f"{e.standard}:{e.source_id}"
                cache[key] = decision.model_dump()
                fh.write(json.dumps({"key": key, "decision": cache[key]}) + "\n")
                fh.flush()
            if done % 100 == 0:
                print(f"  judged {done}/{len(todo)}", flush=True)

    rows = []
    for e, c in zip(elements, shortlists):
        d = cache.get(f"{e.standard}:{e.source_id}")
        if d is not None:
            try:
                rows.append(to_row(e, c, MappingDecision(**d)))
            except ValueError as exc:
                print(f"invalid decision for {e.standard}:{e.source_id}: {exc}")
    columns = list(rows[0])
    with open(out_dir / "mapping.tsv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    comparison = {
        s: compare([r for r in rows if r["standard"] == s], _read_prior(framework, s))
        for s in ("wcio", "iaiabc")
    }
    for name in ("annotator-A", "annotator-B"):
        path = framework / "ontology" / f"{name}.tsv"
        with open(path, encoding="utf-8") as fh:
            comparison[name] = compare(rows, list(csv.DictReader(fh, delimiter="\t")))
    (out_dir / "comparison.json").write_text(json.dumps(comparison, indent=1))
    mapped = [r for r in rows if r["predicate_id"] != "NONE"]
    print(
        f"rows {len(rows)} | mapped {len(mapped)} ({len(mapped) / len(rows):.1%}) | missing decisions {len(elements) - len(rows)}"
    )
    print("predicates", Counter(r["predicate_id"] for r in rows).most_common())
    print("comparison", comparison)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
