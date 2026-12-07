# ABOUTME: Maps value-level content onto Verum: typelists (code lists) and PolicyCenter product-model clause patterns.
# ABOUTME: A third stage after tables and columns, with the same two passes (Auto-Ontology retrieval, mapping framework).
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env --env-file .env.verum \\
        python map_values.py <source> <command> [pass a|b] [slices]

Sources: policycenter-values, claimcenter-values. Commands:
    export N     write unit packets for N judges -> out/<source>/pass-<p>/values/packets/
    assemble     merge decisions into out/<source>/pass-<p>/mapping.tsv
    reconcile    (no pass) compare the passes into out/<source>/mapping.tsv, and write lineage.csv for import

A unit is one typelist (its codes, the typekey columns that use it, and the Verum attributes those columns were
mapped to in the column run) or one clause pattern (coverage, exclusion or condition with its terms, options and
availability). Its target is a Verum attribute (the codes are that attribute's values) or a Verum term (the unit is
one kind of that term). Judges write JSON lines to .../values/decisions/slice-NN.jsonl.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from map_schema import (DOMAINS, PASS_B_EXTRA, BM25, domain_label, read_decisions, reconcile, verum_targets,
                        write_slices, write_targets_csv)
from map_standards import Candidate, _pg, retrieve

CODES_SHOWN = 40


@dataclass(frozen=True)
class ValueSource:
    name: str
    standard: str
    label: str
    column_run: Path | None
    patterns: bool
    units_file: Path | None = None
    about: str = ""

    @property
    def out(self) -> Path:
        return Path("out") / self.name


EIOPA_ABOUT = """You map value-level content of the EIOPA Solvency II Data Point Model (DPM, taxonomy 2.10.0) onto an
insurance ontology (Verum). The DPM is the dictionary behind Solvency II supervisory reporting: code lists (domains and
hierarchies of members such as lines of business, risk types, types of assets, amount types), metrics (the reported
data points of the annual solo templates, each with a data type and, for enumerations, the domain it draws from),
measure groups (the monetary metrics of one basic concept such as premiums written) and the S.* reporting templates
(S.05.01 premiums, claims and expenses by line of business, S.06.02 list of assets, ...). Verum also covers policy, claims,
billing, reinsurance, investment and regulation."""

EIOPA_APS_ABOUT = """You map the data cells of the EIOPA Solvency II public disclosure templates (the solo annex of the
Solvency and Financial Condition Report, DPM taxonomy 2.8.2) onto an insurance ontology (Verum). Each unit is one
reported data point: a metric (for example best estimate, own funds, SCR) with its dimension members (line of business,
tier, valuation basis, gross or reinsurers' share) and the template, row and column cells that report it (S.02.01
balance sheet, S.05.01 premiums claims and expenses, S.12.01 and S.17.01 technical provisions, S.23.01 own funds,
S.25 SCR, S.28 MCR, ...). A reported amount maps to the Verum attribute whose value it is: use role value-domain with
target Term.attribute for that reading; use role instance only when the cell is one kind of a Verum term. A reported
figure is an aggregate for the whole undertaking or one segment, so say broadMatch or relatedMatch when the attribute
holds a narrower or record-level value. The earlier metric-level mapping quoted in the unit text is evidence, not a
verdict. Verum also covers policy, claims, billing, reinsurance, investment and regulation."""

EIOPA_APG_ABOUT = """You map the data cells of the EIOPA Solvency II public disclosure templates for GROUPS (the group annex
of the Solvency and Financial Condition Report, DPM taxonomy 2.8.2, module apg) onto an insurance ontology (Verum). Each
unit is one reported data point that the solo templates do not have: group own funds (S.23.01.22: minority interests,
own funds of other financial sectors, non-available own funds at group level, deductions, the consolidated group SCR
and the eligible own funds to meet it), the group SCR (S.25.01.22 / S.25.05.22: capital requirement of other financial
sectors, non-controlled participations, residual undertakings), the scope of the group (S.32.01.22: undertakings,
their type, legal form, supervisory authority, share and method of inclusion) and premiums, claims and expenses by
country (S.05.02.04). A reported amount maps to the Verum attribute whose value it is: use role value-domain with target
Term.attribute; use role instance only when the cell is one kind of a Verum term. A group figure is a consolidated
aggregate, so say broadMatch or relatedMatch when the attribute holds a solo, narrower or record-level value. Say NONE
when Verum has no home for a group concept; that is a finding, not a failure. The metric-level mapping quoted in the
unit text is evidence, not a verdict."""

SOURCES = {
    "policycenter-values": ValueSource("policycenter-values", "guidewire_pc", "PolicyCenter",
                                       Path("out/policycenter/mapping.tsv"), patterns=True),
    "claimcenter-values": ValueSource("claimcenter-values", "guidewire_cc", "ClaimCenter",
                                      Path("out/claimcenter/mapping.tsv"), patterns=False),
    "eiopa": ValueSource("eiopa", "eiopa_dpm", "EIOPA Solvency II DPM 2.10.0", None, patterns=False,
                         units_file=Path("out/eiopa/units.json"), about=EIOPA_ABOUT),
    "eiopa-aps": ValueSource("eiopa-aps", "eiopa_aps", "EIOPA Solvency II DPM 2.8.2 public disclosure", None,
                             patterns=False, units_file=Path("out/eiopa-aps/units.json"), about=EIOPA_APS_ABOUT),
    "eiopa-apg": ValueSource("eiopa-apg", "eiopa_apg", "EIOPA Solvency II DPM 2.8.2 public disclosure, group", None,
                             patterns=False, units_file=Path("out/eiopa-apg/units.json"), about=EIOPA_APG_ABOUT),
}


@dataclass
class Unit:
    key: str
    subject_id: str
    kind: str
    table: str
    text: str
    hints: list[str] = field(default_factory=list)


def column_hints(rows: list[dict[str, str]]) -> dict[str, tuple[str, str]]:
    """Column -> (Verum attribute it was mapped to in the column run, agreement), mapped columns only."""
    return {r["subject_label"]: (r["object_label"], r["agreement"]) for r in rows if r["object_label"]}


def typelist_unit(t: dict, product: str, hints: dict[str, tuple[str, str]]) -> Unit:
    codes = [c["code"] + (f" = {c['name']}" if c["name"] and c["name"] != c["code"] else "")
             + (" (retired)" if c["retired"] else "") for c in t["codes"]]
    more = f" (+{len(codes) - CODES_SHOWN} more)" if len(codes) > CODES_SHOWN else ""
    lines = [f"{product} typelist {t['name']}: {t['description']}".strip(),
             f"{len(codes)} codes: {'; '.join(codes[:CODES_SHOWN])}{more}"]
    if t["used_by"]:
        lines.append(f"Used by typekey columns: {', '.join(t['used_by'][:12])}"
                     + (f" (+{len(t['used_by']) - 12} more)" if len(t["used_by"]) > 12 else ""))
    mapped = [(col, *hints[col]) for col in t["used_by"] if col in hints]
    if mapped:
        lines.append("Column run mapped those columns to: "
                     + "; ".join(f"{col} -> {target} ({agreement})" for col, target, agreement in mapped[:8]))
    targets = list(dict.fromkeys(target for _, target, _ in mapped))
    return Unit(f"{t['table']}.typecode", f"{t['name']}.typecode", "typelist", t["table"], "\n".join(lines), targets)


def clause_unit(c: dict) -> Unit:
    terms = "; ".join(
        f"{t['name']} ({t['covtermtype']}, {t['modeltype']}"
        + (f"; options {', '.join(t['options'][:8])}" if t["options"] else "") + ")"
        for t in c["terms"][:12])
    lines = [f"PolicyCenter {c['clausetype']} pattern {c['code']} \"{c['name']}\" on {c['owningentitytype']} "
             f"(category {c['coveragecategory']}, subtype {c['coveragesubtype']}, covered party {c['coveredpartytype']})."]
    if terms:
        lines.append(f"Terms: {terms}")
    lines.append(f"Lines: {', '.join(c['lines']) or 'none'}. States with a lookup: {', '.join(c['states']) or 'all'}.")
    return Unit(f"pc_etlclausepattern.{c['code']}", f"ClausePattern.{c['code']}", f"{c['clausetype'].lower()} pattern",
                "pc_etlclausepattern", "\n".join(lines))


def load_clauses(database: str) -> list[dict]:
    with _pg(database) as conn:
        clauses = conn.execute(
            """select id, codeidentifier, coalesce(name, codeidentifier), clausetype, owningentitytype,
                      coalesce(coveragecategory, ''), coalesce(coveragesubtype, ''), coalesce(coveredpartytype, '')
               from pc_etlclausepattern order by id""").fetchall()
        terms = conn.execute(
            """select t.clausepatternid, t.name, t.covtermtype, coalesce(t.modeltype, ''),
                      coalesce(string_agg(o.optioncode, '|' order by o.id), '')
               from pc_etlcovtermpattern t left join pc_etlcovtermoption o on o.coveragetermpatternid = t.id
               group by t.id, t.clausepatternid, t.name, t.covtermtype, t.modeltype order by t.id""").fetchall()
        lookups = conn.execute(
            """select code, policylinepatterncode, state from (
                 select coveragepatterncode code, policylinepatterncode, state from pc_covlookup
                 union all select exclusionpatterncode, policylinepatterncode, state from pc_excllookup
                 union all select conditionpatterncode, policylinepatterncode, state from pc_condlookup) l""").fetchall()
    by_clause: dict[int, list[dict]] = defaultdict(list)
    for cid, name, ttype, model, options in terms:
        by_clause[cid].append({"name": name, "covtermtype": ttype, "modeltype": model,
                               "options": [o for o in options.split("|") if o]})
    lines: dict[str, set[str]] = defaultdict(set)
    states: dict[str, set[str]] = defaultdict(set)
    for code, line, state in lookups:
        lines[code].add(line)
        if state:
            states[code].add(state)
    return [{"code": code, "name": name, "clausetype": ctype, "owningentitytype": owner, "coveragecategory": cat,
             "coveragesubtype": sub, "coveredpartytype": party, "terms": by_clause[cid],
             "lines": sorted(lines[code]), "states": sorted(states[code])}
            for cid, code, name, ctype, owner, cat, sub, party in clauses]


def file_unit(u: dict, label: str) -> Unit:
    """A unit from a units.json entry: its description, then its values with codes when it has any."""
    lines = [f"{label} {u['kind']} {u['name']}: {u['description']}".strip()]
    if u["values"]:
        shown = "; ".join(f"{v['code']} = {v['label']}" if v["label"] != v["code"] else v["code"] for v in u["values"])
        more = f" (+{u['count'] - len(u['values'])} more)" if u["count"] > len(u["values"]) else ""
        lines.append(f"{u['count']} values: {shown}{more}")
    return Unit(f"{u['table']}.{u['source_id']}", u["source_id"], u["kind"], u["table"], "\n".join(lines),
                list(u.get("hints", [])))


def load_units(source: ValueSource) -> list[Unit]:
    if source.units_file:
        return [file_unit(u, source.label) for u in json.loads(source.units_file.read_text())]
    with open(source.column_run, encoding="utf-8") as fh:
        hints = column_hints(list(csv.DictReader(fh, delimiter="\t")))
    lists = json.loads((source.out / "typelists.json").read_text())
    units = [typelist_unit(t, source.label, hints) for t in lists]
    if source.patterns:
        units += [clause_unit(c) for c in load_clauses(source.standard)]
    return units


def unit_texts(source: ValueSource) -> dict[str, str]:
    """Unit key -> the text the judges saw, for the second judge and the checklist."""
    return {u.key: u.text for u in load_units(source)}


def target_name(c: Candidate) -> str:
    return c.label if c.attribute else c.term


def candidate_pool(hints: list[str], hits: list[Candidate], terms: list[Candidate], attrs: list[Candidate]) -> list[Candidate]:
    """Attributes the column run chose first, then the unit's own attribute hits, then its term hits; no repeats."""
    by_label = {a.label: a for a in attrs}
    pool: dict[str, Candidate] = {}
    for h in hints:
        if h in by_label:
            pool.setdefault(h, by_label[h])
    for c in hits + terms:
        pool.setdefault(target_name(c), c)
    return list(pool.values())


def resolve(d: dict, pool: list[str], known: set[str]) -> str | None:
    if d.get("predicate") == "NONE":
        return None
    i = d.get("target")
    if isinstance(i, int) and 0 <= i < len(pool):
        return pool[i]
    label = d.get("target_label")
    return label if label in known else None


def pattern_lineage(units: list[Unit], database: str) -> list[dict[str, str]]:
    """Each clause pattern is a row of pc_etlclausepattern; its proposal attaches to the code column."""
    return [{"database": database, "table": "pc_etlclausepattern", "column": "codeidentifier", "source_id": u.subject_id}
            for u in units if u.table == "pc_etlclausepattern"]


GUIDEWIRE_ABOUT = """You map value-level content of Guidewire {label} onto an insurance ontology (Verum): typelists
(Guidewire's code lists; each code is a permitted value of the typekey columns that use the list){patterns}."""

VALUE_RULES = """
Verum has no code-list or enumeration structure: its attributes hold codes as plain values, and some of its terms
are reference concepts (for example Coverage, Exclusion, PerilCode, Territory, Jurisdiction, RatingFactor).
For each unit pick at most ONE target and a role:
- value-domain: the list's codes are the values of one Verum attribute (the target is Term.attribute). The columns
  that use the list, and the attributes those columns were mapped to in the earlier column run, are evidence: use
  them when they fit, but judge for yourself, and look further when they do not fit.
- instance: the unit is one kind or one instance of a Verum term (the target is a Term), e.g. a coverage pattern is a
  Coverage, an exclusion pattern an Exclusion, a list of perils a PerilCode list.
- NONE: no target fits. A gap is a result. System lists (UI, batch, security, workflow and platform plumbing) are NONE.
Predicate (SKOS) between the unit's concept and the target: skos:exactMatch same concept and extension;
skos:broadMatch the target is broader; skos:narrowMatch the target is narrower; skos:relatedMatch overlap only.
Judge each unit on its own evidence; there is no quota for any predicate.
Confidence = honest belief the mapping survives expert review: 0.85+ name, meaning and values agree; 0.60-0.84 right
area, some doubt; 0.30-0.59 mostly the name; below 0.30 a guess. A confident wrong answer costs more than a gap."""

PATTERNS_NOTE = """, and PolicyCenter product-model clause patterns (each coverage, exclusion or condition the product
model offers, with its terms such as limits and deductibles, their options, and the lines and states it is available in)"""


def value_rules(source: ValueSource) -> str:
    about = source.about or GUIDEWIRE_ABOUT.format(label=source.label, patterns=PATTERNS_NOTE if source.patterns else "")
    return about + VALUE_RULES


class Rejected(Exception):
    """The embedding endpoint refused a text (HTTP 422 content screening)."""


def embed_or_none(texts: list[str], params, embed) -> list[list[float] | None]:
    """Embed all texts at once; when the endpoint refuses the batch, embed one by one and mark the refused texts None
    (they fall back to word retrieval)."""
    try:
        return embed(texts, params, "query")
    except Exception as exc:  # noqa: BLE001
        if "422" not in str(exc) and "rejected" not in str(exc):
            raise
    out: list[list[float] | None] = []
    for t in texts:
        try:
            out.append(embed([t], params, "query")[0])
        except Exception as exc:  # noqa: BLE001
            if "422" not in str(exc) and "rejected" not in str(exc):
                raise
            out.append(None)
    return out


def export(source: ValueSource, pass_: str, n: int) -> None:
    units = load_units(source)
    terms, attrs = verum_targets()
    domains = json.loads(DOMAINS.read_text())
    base = source.out / f"pass-{pass_}"
    if pass_ == "a":
        from dataclasses import replace

        from auto_ontology.utils.embedding import embed_texts, get_embed_params

        params = replace(get_embed_params(), inference_batch_size=32, nim_http_max_concurrent=8)
        vectors = []
        for i in range(0, len(units), 32):
            vectors += embed_or_none([u.text for u in units[i:i + 32]], params, embed_texts)
        got = [v for v in vectors if v is not None]
        attr_got, term_got = iter(retrieve(got, k=12)), iter(retrieve(got, k=6, label="Term"))
        rejected = [i for i, v in enumerate(vectors) if v is None]
        print(f"{len(rejected)} units refused by the embedding endpoint; word retrieval used for them")
    if pass_ == "b" or rejected:
        if pass_ == "b":
            write_targets_csv(terms, attrs, domains, base / "targets.csv")
        names = sorted(terms)
        attr_index = BM25([f"{a.term} {a.attribute} {a.description[:200]}" for a in attrs])
        term_index = BM25([f"{t} {terms[t][:300]}" for t in names])
    if pass_ == "a":
        attr_hits = [next(attr_got) if v is not None else [attrs[i] for i, _ in attr_index.rank(u.text, 12)]
                     for u, v in zip(units, vectors)]
        term_hits = [next(term_got) if v is not None else
                     [Candidate(names[i], "", terms[names[i]][:200], 0.0) for i, _ in term_index.rank(u.text, 6)]
                     for u, v in zip(units, vectors)]
    else:
        attr_hits = [[attrs[i] for i, _ in attr_index.rank(u.text, 12)] for u in units]
        term_hits = [[Candidate(names[i], "", terms[names[i]][:200], 0.0) for i, _ in term_index.rank(u.text, 6)]
                     for u in units]
    packets, pools = [], {}
    for u, ah, th in zip(units, attr_hits, term_hits):
        pool = candidate_pool(u.hints, ah, th, attrs)
        pools[u.key] = [target_name(c) for c in pool]
        packets.append({"key": u.key, "kind": u.kind, "element": u.text,
                        "candidates": [f"[{i}] {target_name(c)} ({domain_label(c.term, domains)}): {c.description[:160]}"
                                       for i, c in enumerate(pool)]})
    folder = base / "values"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "candidates.json").write_text(json.dumps(pools))
    rules = value_rules(source)
    if pass_ == "b":
        rules += "\n\n" + PASS_B_EXTRA.format(targets=(base / "targets.csv").resolve())
    write_slices(packets, n, folder, rules)


def assemble(source: ValueSource, pass_: str) -> None:
    units = load_units(source)
    terms, attrs = verum_targets()
    known = set(terms) | {a.label for a in attrs}
    domains = json.loads(DOMAINS.read_text())
    base = source.out / f"pass-{pass_}"
    pools = json.loads((base / "values" / "candidates.json").read_text())
    decisions = read_decisions(base / "values")
    rows = []
    for u in units:
        d = decisions.get(u.key, {})
        target = resolve(d, pools.get(u.key, []), known) if d else None
        role = d.get("role", "NONE") if target else "NONE"
        rows.append({
            "standard": source.standard, "subject_id": u.subject_id, "subject_label": u.key,
            "predicate_id": d.get("predicate", "NONE") if target else "NONE", "object_label": target or "",
            "confidence": f"{float(d.get('confidence', 0)) if target else 0:.2f}", "construct_class": "",
            "domain": domain_label((target or "").split(".")[0], domains) if target else "", "table": u.table,
            "kind": u.kind, "role": role, "evidence": d.get("evidence", ""),
            "justification": str(d.get("justification", "No decision.")).replace("\t", " ").replace("\n", " "),
        })
    with open(base / "mapping.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"pass {pass_}: {len(decisions)}/{len(units)} decided; mapped {sum(bool(r['object_label']) for r in rows)}")
    print("roles", Counter((r["kind"], r["role"]) for r in rows).most_common())


def write_lineage(source: ValueSource) -> None:
    """Typelist code columns plus one row per clause pattern, in the import's lineage shape."""
    with open(source.out / "typelists-columns.csv", encoding="utf-8") as fh:
        rows = [{k: r[k] for k in ("database", "table", "column", "source_id")} for r in csv.DictReader(fh)]
    if source.patterns:
        rows += pattern_lineage([clause_unit(c) for c in load_clauses(source.standard)], source.standard)
    with open(source.out / "lineage.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["database", "table", "column", "source_id"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    src, command = SOURCES[sys.argv[1]], sys.argv[2]
    if command == "export":
        export(src, sys.argv[3], int(sys.argv[4]))
    elif command == "assemble":
        assemble(src, sys.argv[3])
    elif command == "reconcile":
        reconcile(src)
        if src.column_run is not None:   # lineage of code tables exists only for sources converted from typelists
            write_lineage(src)
