# ABOUTME: Builds the report page for the value-level run: typelists and product-model clause patterns mapped onto Verum.
# ABOUTME: Also compares the earlier PolicyCenter and ClaimCenter compiles with the joint ones that include the new tables.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python report_values.py   ->  out/values-report/index.html

Reads out/policycenter-values/mapping.tsv and out/claimcenter-values/mapping.tsv (from map_values.py reconcile) and
the term and attribute counts of each Auto-Ontology app database named in COMPILES.
"""

from __future__ import annotations

import csv
import html
import json
from collections import Counter
from pathlib import Path

from map_standards import _pg

SOURCES = (("PolicyCenter", Path("out/policycenter-values")), ("ClaimCenter", Path("out/claimcenter-values")))
# (product, earlier compile app DB, joint compile app DB)
COMPILES = (("PolicyCenter", "auto_ontology_gwpc", "auto_ontology_gwpc_joint"),
            ("ClaimCenter", "auto_ontology_gwcc", "auto_ontology_gwcc_joint"))
AGREEMENT = ("agree-target", "agree-entity", "disagree", "a-only", "b-only", "agree-none")


def read(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def compile_counts(app_db: str) -> dict[str, int]:
    with _pg(app_db) as conn:
        return {"tables": conn.execute("select count(*) from catalog_table").fetchone()[0],
                "terms": conn.execute("select count(*) from term").fetchone()[0],
                "attributes": conn.execute("select count(*) from column_attribute").fetchone()[0]}


def summary(rows: list[dict[str, str]]) -> dict:
    """Per unit kind: units, mapped by either pass, agreement counts, roles of the proposals, top targets."""
    out = {}
    for kind in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == kind]
        mapped = [r for r in rs if r["object_label"]]
        out[kind] = {
            "units": len(rs), "mapped": len(mapped),
            "agreement": {a: sum(r["agreement"] == a for r in rs) for a in AGREEMENT},
            "roles": dict(Counter(r["role"] for r in mapped)),
            "targets": Counter(r["object_label"] for r in mapped).most_common(12),
        }
    return out


def _esc(s: object) -> str:
    return html.escape(str(s))


def _table(head: list[str], body: list[list[object]], numeric: set[int] = frozenset()) -> str:
    th = "".join(f"<th>{_esc(h)}</th>" for h in head)
    trs = "".join("<tr>" + "".join(f"<td class=\"{'n' if i in numeric else ''}\">{c}</td>" for i, c in enumerate(r)) + "</tr>"
                  for r in body)
    return f"<div class=\"panel scroll\"><table><tr>{th}</tr>{trs}</table></div>"


def build_page(data: dict, notes: dict[str, list[str]]) -> str:
    css = Path("report/schema.html").read_text().split("<style>", 1)[1].split("</style>", 1)[0]
    pc, cc = data["summary"]["PolicyCenter"], data["summary"]["ClaimCenter"]
    pt, ct = pc.get("typelist", {}), cc.get("typelist", {})
    clauses = {k: v for k, v in pc.items() if k.endswith("pattern")}
    clause_units = sum(v["units"] for v in clauses.values())
    clause_mapped = sum(v["mapped"] for v in clauses.values())
    figs = [(f"{pt['mapped']} / {pt['units']}", "PolicyCenter typelists with a Verum target (either pass)"),
            (f"{pt['agreement']['agree-target']}", "of them where both passes chose the same target"),
            (f"{ct['mapped']} / {ct['units']}", "ClaimCenter typelists with a Verum target"),
            (f"{clause_mapped} / {clause_units}", "product-model clause patterns with a Verum term")]
    fig_html = "".join(f"<div class=\"fig\"><b class=\"num\">{_esc(a)}</b><span>{_esc(b)}</span></div>" for a, b in figs)
    comp = _table(["Product", "Compile", "Tables", "Terms", "Attributes"],
                  [[p, label, f"{c['tables']:,}", f"{c['terms']:,}", f"{c['attributes']:,}"]
                   for p, both in data["compiles"].items() for label, c in both.items()], {2, 3, 4})
    kinds = _table(["Product", "Unit", "Units", "Mapped", "Agree (same target)", "Same term", "Disagree", "A only", "B only",
                    "Neither"],
                   [[p, k, v["units"], v["mapped"], *[v["agreement"][a] for a in AGREEMENT]]
                    for p, s in data["summary"].items() for k, v in s.items()], set(range(2, 10)))
    targets = _table(["Product", "Unit", "Most common Verum targets"],
                     [[p, k, "; ".join(f"<code>{_esc(t)}</code> ({n})" for t, n in v["targets"])]
                      for p, s in data["summary"].items() for k, v in s.items() if v["targets"]])
    rows = "".join(
        f"<tr data-q=\"{_esc((r['subject_label'] + ' ' + r['object_label'] + ' ' + r['a_target'] + ' ' + r['b_target']).lower())}\">"
        f"<td>{_esc(r['product'])}</td><td><code>{_esc(r['subject_label'])}</code><div class=\"why\">{_esc(r['kind'])}</div></td>"
        f"<td><span class=\"chip c-{_esc(r['agreement'])}\">{_esc(r['agreement'])}</span></td>"
        f"<td><code>{_esc(r['a_target'])}</code></td><td><code>{_esc(r['b_target'])}</code></td>"
        f"<td>{_esc(r['role'])} {_esc(r['predicate_id'].removeprefix('skos:'))}</td>"
        f"<td class=\"why\">{_esc(r['justification'][:300])}</td></tr>"
        for r in data["rows"])
    section = lambda title, paras: (f"<section><h2>{_esc(title)}</h2><div class=\"reach-note\">"
                                    + "".join(f"<p>{p}</p>" for p in paras) + "</div>")
    return f"""<title>Values on Verum</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>{css}</style>
<div class="wrap">
  <header class="lede">
    <h1>Typelists and product model on Verum</h1>
    <p>{notes['lede'][0]}</p>
    <p class="muted">{notes['source'][0]}</p>
  </header>
  <div class="figs">{fig_html}</div>
  <section><h2>How it ran</h2><ol class="steps">{''.join(f'<li>{s}</li>' for s in notes['steps'])}</ol></section>
  {section('What the joint compile changed', notes['compile'])}{comp}</section>
  {section('Typelists: which Verum attributes hold their codes?', notes['typelists'])}{kinds}</section>
  {section('Product model: coverages, exclusions and conditions', notes['patterns'])}{targets}</section>
  {section('Can Verum grow from this?', notes['grow'])}</section>
  <section><h2>Every unit, both passes</h2>
    <div class="controls"><input id="q" type="search" placeholder="Filter by typelist, pattern or Verum target" aria-label="Filter"></div>
    <div class="panel scroll"><table id="all"><tr><th>Product</th><th>Unit</th><th>Agreement</th><th>Pass A</th><th>Pass B</th><th>Proposal</th><th>Why</th></tr>{rows}</table></div>
  </section>
  <section><h2>Notes</h2><ul class="notes">{''.join(f'<li>{n}</li>' for n in notes['notes'])}</ul></section>
</div>
<script>
document.getElementById('q').addEventListener('input', e => {{
  const q = e.target.value.trim().toLowerCase();
  for (const tr of document.querySelectorAll('#all tr[data-q]')) tr.hidden = q && !tr.dataset.q.includes(q);
}});
</script>"""


def collect() -> dict:
    rows, summaries = [], {}
    for product, folder in SOURCES:
        rs = read(folder / "mapping.tsv")
        summaries[product] = summary(rs)
        rows += [{**r, "product": product} for r in rs]
    compiles = {p: {"earlier compile": compile_counts(old), "joint compile": compile_counts(new)} for p, old, new in COMPILES}
    return {"summary": summaries, "compiles": compiles, "rows": rows}


def main() -> None:
    data = collect()
    notes = json.loads(Path("report/values-notes.json").read_text())
    out = Path("out/values-report")
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(build_page(data, notes))
    (out / "analysis.json").write_text(json.dumps({k: v for k, v in data.items() if k != "rows"}, indent=1))
    print(json.dumps({k: v for k, v in data.items() if k != "rows"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
