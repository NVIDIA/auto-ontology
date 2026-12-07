# ABOUTME: Builds report.json and one self-contained HTML page (plus PDF and screenshot) per insurer from the extracted
# ABOUTME: SFCR cells, the reviewed bindings, the rule results and the pipeline proposals; every figure carries its trace.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --with playwright==1.58.0 python sfcr_report.py out/sfcr/<slug> sfcr_bindings.yaml

Reads source.json, cells.json, rules.json and measurements.json from the insurer folder, out/sfcr/cells-2.8.2.json,
out/eiopa-aps/units.json and out/eiopa-aps/mapping.tsv. Writes report.json, page.html, page.pdf and page.png there.
The page links to the insurer's own PDF at the page of each figure; it does not host the PDF.
"""

from __future__ import annotations

import csv
from collections import Counter
import hashlib
import html
import json
import re
import subprocess
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import yaml

BANNED = ["certified", "ontology", "ACORD"]
OTHER_INSURERS = ["AXA", "Generali", "Allianz", "Mobiliar", "Munich Re", "Swiss Re", "Hannover Re", "Unipol", "Groupama",
                  "Aviva", "Mapfre", "ERGO", "Talanx", "CNP", "NN Group", "Aegon", "Baloise", "Helvetia", "Vienna Insurance",
                  "Covéa", "Achmea", "Ageas", "Sampo", "Tryg", "Uniqa", "Mutua", "Poste Vita", "Intesa", "Prudential", "Chubb"]
INTERNAL_NOTE = re.compile(r"\s*(F-\d+|TCD-\d+).*$")
RESULT_LABEL = {"pass": "Pass", "fail": "Does not reconcile: a person checks it", "not evaluated": "Not evaluated",
                "fail (rounding only)": "Reconciles within rounding", "ill-formed": "Rule does not fit the model"}


def _money(value: Decimal) -> str:
    return f"{value:,.0f}"


def gap_note(row: dict, check: dict | None) -> str:
    """The person-check note behind a result that is not a pass: what does not add up, and the likely cause."""
    if row["result"] == "not evaluated":
        mismatched = row.get("mismatched") or {}
        note = f"Not evaluated: no value for {', '.join(row.get('missing', []))}."
        if mismatched:
            note += (" " + " ".join(f"{v}." for v in mismatched.values())
                     + " The reviewed link points to another attribute than the rule reads; whether the rule should read"
                       " it is a model question.")
        return note
    if row["result"] == "ill-formed":
        return (f"Not run: {row.get('why', '')}. The rule's SQL and the model or the bindings do not fit; this is a model "
                f"question, not a finding about the report.")
    v = {k: Decimal(x) for k, x in row["inputs"].items() if x is not None}
    kind = (check or {}).get("kind")
    if kind == "sum":
        total, parts = v[check["total"]], sum(v[p] for p in check["parts"])
        gap = abs(total - parts)
        return (f"Printed total {_money(total)} EUR; sum of the parts {_money(parts)} EUR; difference {_money(gap)} EUR "
                f"({_money(gap / 1000)} in the report's EUR thousands). The report rounds each figure to EUR thousands, so "
                f"a difference up to {Decimal(len(check['parts']) + 1) / 2:g} thousand can come from rounding; the rule "
                f"allows 1 EUR. "
                f"Person check: confirm with the unrounded figures before this result is shown as a finding.")
    if kind == "ratio":
        computed = v[check["numerator"]] / v[check["denominator"]]
        return (f"Printed ratio {v[check['ratio']]}; ratio of the printed amounts {computed:.4f}; difference "
                f"{abs(v[check['ratio']] - computed):.4f}. The report prints the ratio rounded to a whole percent, so a "
                f"difference up to 0.005 can come from rounding; the rule allows 0.0001. Person check: confirm with the "
                f"unrounded ratio before this result is shown as a finding.")
    return "Person check: read the inputs and the rule's fit note; confirm the cause before this result is shown."


def share_note(row: dict, check: dict | None) -> str:
    if not check or check.get("kind") != "share" or row["result"] == "not evaluated":
        return ""
    v = {k: Decimal(x) for k, x in row["inputs"].items() if x is not None}
    return f"({check['value']} / {check['of']} = {v[check['value']] / v[check['of']]:.2%})"


def pipeline_view(binding: dict, unit_of: dict[str, str], rows: dict[str, dict]) -> list[dict]:
    """For each cell of a binding: what the pipeline proposed for its data point, and how it compares."""
    out = []
    term = binding["attribute"].split(".")[0]
    for code in binding["cells"]:
        r = rows.get(unit_of.get(code, ""), {})
        target = r.get("object_label", "")
        kept = bool(target) and r.get("status", "") not in ("flagged", "gap")
        agreement = ("no proposal" if not kept else "same attribute" if target == binding["attribute"]
                     else "same term, no attribute" if target == term
                     else "same term, other attribute" if target.split(".")[0] == term else "other target")
        out.append({"cell": code, "target": target if kept else "", "predicate": r.get("predicate_id", ""),
                    "tier": r.get("tier", ""), "status": r.get("status", ""), "agreement": agreement})
    return out


def copy_problems(page: str, insurer: str = "") -> list[str]:
    """Banned words, the name of any insurer other than the page's own, and images (no logos)."""
    problems = [w for w in BANNED if re.search(rf"\b{w}\b", page, re.I)]
    problems += [n for n in OTHER_INSURERS if n.lower() not in insurer.lower() and re.search(rf"\b{re.escape(n)}\b", page)]
    problems += ["<img"] if "<img" in page.lower() else []
    return problems


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _model_meta(path: Path, version: str) -> dict:
    repo = path.parents[3]
    commit = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%H %cs", "--", str(path)],
                            capture_output=True, text=True).stdout.split()
    return {"version": version, "file": str(path.relative_to(repo)), "commit": commit[0] if commit else "",
            "commit_date": commit[1] if len(commit) > 1 else "", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def review_state(bindings: list[dict], value_checks: dict[str, dict] | None) -> dict:
    """The page is a draft until a person has checked every link (in the bindings file) and every value of this report
    (review/value-checks.json in the insurer folder)."""
    values = value_checks or {}
    checked = [b for b in bindings if b.get("reviewed") and values.get(b["id"], {}).get("value_ok") is True]
    return {"draft": len(checked) < len(bindings), "checked": len(checked), "bindings": len(bindings),
            "dates": sorted({values[b["id"]].get("at", "") for b in checked if values[b["id"]].get("at")})}


def carryover(bindings: list[dict], by_code: dict[str, dict], gold_codes: set[str] | None = None) -> dict:
    """Which reviewed bindings get a value from this report, and why the others do not."""
    templates = {c.get("template") or code.split("/")[0] for code, c in by_code.items()}
    missing = []
    for b in bindings:
        reasons = []
        for code in b["cells"]:
            c = by_code.get(code)
            if code.split("/")[0] not in templates:
                reasons.append(f"the report has no {code.split('/')[0]} table")
            elif c is None and code in (gold_codes or set()):
                reasons.append(f"printed at {code} (in the gold set) but not read")
            elif c is None:
                reasons.append(f"no value printed at {code} (blank cell), or not read")
            elif c.get("value") is None:
                reasons.append(f"the two readers did not agree at {code}" if c.get("status") == "disagree"
                               else f"only one reader read {code}")
        if reasons:
            missing.append({"id": b["id"], "attribute": b["attribute"], "cells": b["cells"], "reason": "; ".join(reasons)})
    return {"carried": len(bindings) - len(missing), "not_carried": missing}


def triangle_section(cells: list[dict], labels: dict[str, dict], source: dict, methods: dict) -> dict:
    """The S.19.01 claims-triangle cells that are data cells of the taxonomy, with the method comparison behind them.
    The triangle is read and checked, not linked to Verum attributes."""
    tri = [c for c in cells if c["template"] == "S.19.01.21"]
    data = [c for c in tri if c["code"] in labels and c["status"] == "agreed"]
    best = methods["methods"]["agreed (pdfplumber + pdftotext layout)"]
    return {"sample": {"cells": best["cells"], "exact": best["exact"]},
            "methods": {n: {"exact": m["exact"], "cells": m["cells"], "cells_read": m["cells_read"]} for n, m in methods["methods"].items()},
            "zeros_outside_dictionary": sum(1 for c in tri if c["code"] not in labels and c["value"] == "0"),
            "cells": [{"code": c["code"], "row": c["row"], "col": c["col"], "row_label": labels[c["code"]]["row_label"],
                       "col_label": labels[c["code"]]["col_label"], "printed": c["readers"]["pdftotext"], "value": c["value"],
                       "page": c["page"], "link": f"{source['page_url']}#page={c['page']}"} for c in data]}


def build_report(config: dict, model_meta: dict, source: dict, cells: list[dict], rules: list[dict], dictionary: list[dict],
                 units: list[dict], mapping: list[dict], measurements: dict, model_definitions: dict[str, str],
                 triangle_methods: dict | None = None, gold_codes: set[str] | None = None,
                 value_checks: dict[str, dict] | None = None, proposed_rules: list[dict] | None = None) -> dict:
    by_code = {c["code"]: c for c in cells}
    labels = {c["code"]: c for c in dictionary}
    unit_of = {cell: u["source_id"] for u in units for cell in u["cells"]}
    rows = {r["subject_id"]: r for r in mapping}
    from sfcr_rules import rule_result

    used_by: dict[str, dict[str, list[dict]]] = {}   # binding -> rule id -> the rule rows that read the binding
    for r in rules:
        for row in r["rows"]:
            for b in row.get("bindings", {}).values():
                if b:
                    used_by.setdefault(b, {}).setdefault(r["id"], []).append(row)
    figures = []
    for b in config["bindings"]:
        if b.get("figure") is False:          # a rule input only: the same cells already show as another figure
            continue
        fig_cells = []
        for code in b["cells"]:
            c, d = by_code.get(code, {}), labels.get(code, {})
            fig_cells.append({"code": code, "template": d.get("template", code.split("/")[0]), "row": d.get("row", ""),
                              "col": d.get("col", ""), "row_label": d.get("row_label", ""), "col_label": d.get("col_label", ""),
                              "template_label": d.get("template_label", ""), "printed": (c.get("readers") or {}).get("pdftotext"),
                              "value": c.get("value"), "unit": c.get("unit", ""), "status": c.get("status", "missing"),
                              "page": c.get("page"), "link": f"{source['page_url']}#page={c['page']}" if c.get("page") else ""})
        checks = []
        for code in b.get("also_in", []):
            c = by_code.get(code)
            if c and c["value"] is not None:
                checks.append({"code": code, "printed": c["readers"]["pdftotext"], "page": c["page"],
                               "link": f"{source['page_url']}#page={c['page']}",
                               "equal": len(b["cells"]) == 1 and by_code.get(b["cells"][0], {}).get("value") == c["value"]})
        definition = INTERNAL_NOTE.sub("", model_definitions.get(b["attribute"], "")).strip()
        figures.append({"id": b["id"], "concept": b["concept"], "attribute": b["attribute"], "definition": definition,
                        "reason": b["reason"], "cells": fig_cells, "derived": len(b["cells"]) > 1, "cross_checks": checks,
                        "pipeline": pipeline_view(b, unit_of, rows), "rules": [{"id": rid, "result": rule_result(rrows)} for rid, rrows in used_by.get(b["id"], {}).items()]})
    rule_out = []
    for r in rules:
        out_rows = []
        for row in r["rows"]:
            out_rows.append({**row, "person_check": gap_note(row, r.get("check")) if row["result"] != "pass" else "",
                             "share": share_note(row, r.get("check"))})
        rule_out.append({k: r[k] for k in ("id", "name", "plain", "fit", "result", "evaluation_style", "sql")} | {"rows": out_rows})
    agreed = [c for c in cells if c["status"] == "agreed"]
    shown = {code for b in config["bindings"] for code in b["cells"]}
    proposed = [c for c in agreed if c["code"] not in shown and rows.get(unit_of.get(c["code"], ""), {}).get("object_label")
                and rows[unit_of[c["code"]]].get("status", "") not in ("flagged", "gap")]
    scope = {"only_published_report": True, "cells_read": len(cells) - sum(c["status"] == BLANK for c in cells),
             "cells_blank_as_zero": sum(c["status"] == BLANK for c in cells), "cells_agreed": len(agreed),
             "cells_not_agreed": len(cells) - len(agreed), "cells_shown": len(shown),
             "cells_not_shown_with_pipeline_proposal": len(proposed),
             "cells_not_shown_without_proposal": len(agreed) - len([c for c in agreed if c["code"] in shown]) - len(proposed),
             "cells_outside_dictionary": sorted(c["code"] for c in cells if c["code"] not in labels),
             "outside_dictionary_by_template": dict(sorted(Counter(c["template"] for c in cells if c["code"] not in labels).items())),
             "outside_dictionary_zeros": sum(1 for c in cells if c["code"] not in labels and c["value"] == "0"),
             "templates_read": sorted({c["template"] for c in cells}),
             "rules_not_evaluated": [r["id"] for r in rules if r["result"] == "not evaluated"],
             "text_cells": "Text cells (for example the method of the RFF adjustment) are not read."}
    report_triangle = triangle_section(cells, labels, source, triangle_methods) if triangle_methods else None
    review = review_state(config["bindings"], value_checks)
    proposed = proposed_rules or []
    return {"insurer": source["insurer"], "generated": date.today().isoformat(), "draft": review["draft"],
            "review": review, "source": source,
            "claims_triangle": report_triangle, "carryover": carryover(config["bindings"], by_code, gold_codes),
            "proposed_rules": [{k: r.get(k) for k in ("id", "description", "proposal", "result", "rows", "sql")} for r in proposed],
            "model": model_meta, "taxonomy": source["taxonomy"], "figures": figures, "rules": rule_out, "scope": scope,
            "measurements": measurements.get("numbers", {}) | {"go_no_go": measurements.get("go_no_go", {}).get("decision")}}


def build_from_folder(folder: Path, bindings_path: Path) -> dict:
    from sfcr_rules import incubator_path, load_model

    config = yaml.safe_load(bindings_path.read_text())
    model_path = incubator_path(config["model"]["path"])
    model = load_model(model_path)
    here = bindings_path.parent
    mapping_path = here / "out" / "eiopa-aps" / "mapping.tsv"
    return build_report(config, _model_meta(model_path, model.version), json.loads((folder / "source.json").read_text()),
                        json.loads((folder / "cells.json").read_text()), json.loads((folder / "rules.json").read_text()),
                        json.loads((here / "out" / "sfcr" / "cells-2.8.2.json").read_text()),
                        json.loads((here / "out" / "eiopa-aps" / "units.json").read_text()),
                        _read_tsv(mapping_path) if mapping_path.exists() else [],
                        json.loads((folder / "measurements.json").read_text()), model.attributes,
                        json.loads((folder / "triangle-methods.json").read_text()) if (folder / "triangle-methods.json").exists() else None,
                        {f"{g['template']}/{g['row']}/{g['col']}" for g in _read_tsv(folder / "gold.tsv")} if (folder / "gold.tsv").exists() else None,
                        json.loads((folder / "review" / "value-checks.json").read_text())
                        if (folder / "review" / "value-checks.json").exists() else None,
                        json.loads((folder / "proposed-rules.json").read_text())
                        if (folder / "proposed-rules.json").exists() else None)


# Page

CSS = """
:root { --ink:#14202e; --muted:#5a6878; --rule:#d9e1e8; --tint:#f3f6f9; --navy:#1f3a5c; --pass:#1d6b45; --pass-bg:#e5f3ea;
  --warn:#8a5300; --warn-bg:#fbf0dc; --none:#56606b; --none-bg:#eceff2; }
* { box-sizing:border-box; }
body { margin:0; background:#fff; color:var(--ink); font:15px/1.5 -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }
main { max-width:1080px; margin:0 auto; padding:28px 16px 48px; }
.checked { background:var(--pass-bg); color:var(--pass); border:1px solid #bfe0cb; padding:8px 12px; border-radius:6px; font-size:13px; }
.draft { background:var(--warn-bg); color:var(--warn); border:1px solid #efd5a8; padding:8px 12px; border-radius:6px; font-size:13px; }
h1 { font-size:26px; line-height:1.2; margin:18px 0 4px; color:var(--navy); }
h2 { font-size:18px; margin:34px 0 10px; color:var(--navy); border-bottom:1px solid var(--rule); padding-bottom:6px; }
.lead { color:var(--muted); margin:0 0 18px; max-width:760px; }
.strip { display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:10px; }
.tile { border:1px solid var(--rule); border-radius:8px; padding:10px 12px; background:var(--tint); }
.tile b { display:block; font-size:20px; font-variant-numeric:tabular-nums; }
.tile span { color:var(--muted); font-size:12.5px; }
.badge { display:inline-block; padding:1px 8px; border-radius:10px; font-size:12px; font-weight:600; white-space:nowrap; }
.pass { background:var(--pass-bg); color:var(--pass); } .fail { background:var(--warn-bg); color:var(--warn); }
.not-evaluated { background:var(--none-bg); color:var(--none); }
.rule { border:1px solid var(--rule); border-radius:8px; padding:10px 12px; margin:8px 0; }
.rule p { margin:4px 0; } .rule.proposed { border-style:dashed; } .note { color:var(--warn); } .fit, .small { color:var(--muted); font-size:13px; }
table { width:100%; border-collapse:collapse; font-size:14px; }
th, td { text-align:left; padding:7px 8px; border-bottom:1px solid var(--rule); vertical-align:top; }
th { font-size:12px; color:var(--muted); font-weight:600; text-transform:uppercase; letter-spacing:.03em; }
td.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
td.where { white-space:nowrap; } a.rule-link { text-decoration:none; }
code { font:12.5px ui-monospace, Menlo, monospace; background:var(--tint); padding:1px 4px; border-radius:4px; }
details summary { cursor:pointer; color:var(--navy); font-size:13px; }
details[open] summary { margin-bottom:6px; }
.trace { background:var(--tint); border-radius:6px; padding:8px 10px; font-size:13px; }
.trace dt { font-weight:600; margin-top:6px; } .trace dd { margin:0 0 0 0; }
a { color:#1d5fa8; }
footer { margin-top:36px; color:var(--muted); font-size:12.5px; border-top:1px solid var(--rule); padding-top:10px; }
@media (max-width:720px) { .hide-sm { display:none; } th, td { padding:6px 4px; } }
"""


def _e(text) -> str:
    return html.escape(str(text if text is not None else ""))


def _input(value: str | None) -> str:
    if value is None:
        return "no value"
    v = Decimal(value)
    return f"{_money(v)} EUR" if abs(v) >= 100 else f"{v.normalize()}"


def _badge(result: str) -> str:
    return f'<span class="badge {result.replace(" ", "-")}">{_e(RESULT_LABEL[result])}</span>'


def _rule_link(rule: dict, result: str) -> str:
    """Badge with the result of the rule rows that used this figure (for example one segment), linked to the rule."""
    return f'<a class="rule-link" href="#rule-{_e(rule["id"])}" title="{_e(rule["plain"])}">{_badge(result)}</a>'


BLANK = "blank-as-zero"


def _part(c: dict) -> str:
    return "blank = 0" if c.get("status") == BLANK else (c["printed"] or "blank")


def _printed(f: dict) -> str:
    """The printed value; for a figure of several cells their total, or n/a when any part has no value. A cell the
    report prints blank, in a row it shows, reads as 0 and says so."""
    parts = [_part(c) for c in f["cells"]]
    if not f["derived"]:
        c = f["cells"][0]
        if c.get("status") == BLANK:
            return "0<br><span class='small'>printed blank, read as 0</span>"
        return _e(c["printed"] or "n/a")
    if any(c["value"] is None for c in f["cells"]):
        return f"n/a<br><span class='small'>{_e(' + '.join(parts))}</span>"
    total = sum(Decimal(c["value"]) for c in f["cells"])
    return f"{_e(_money(total))}<br><span class='small'>{_e(' + '.join(parts))}</span>"


def _where(f: dict) -> str:
    return "<br>".join(f'{_e(c["template"])} · {_e(c["row"])} · {_e(c["col"])} · '
                       + (f'<a href="{_e(c["link"])}" target="_blank" rel="noopener">page {_e(c["page"])}</a>' if c["page"]
                          else "no value") for c in f["cells"])


def _cell_note(c: dict) -> str:
    link = f'<a href="{_e(c["link"])}" target="_blank" rel="noopener">page {_e(c["page"])}</a>'
    if c.get("status") == BLANK:
        return f"Printed blank on {link}, in a row the report shows: read as 0."
    if c["value"] is not None:
        return f'Printed {_e(c["printed"])} ({_e(c["unit"])}) on {link}; both text readers read the same value.'
    return "No value was read for this cell (blank in the report, or not read)."


def _trace(f: dict, rules: dict[str, dict]) -> str:
    cells = "".join(f'<dd><code>{_e(c["code"])}</code> {_e(c["template_label"])}: {_e(c["row_label"])}, '
                    f'{_e(c["col_label"])}. '
                    + _cell_note(c) + '</dd>'
                    for c in f["cells"])
    pipe = "".join(f'<dd>{_e(p["cell"])}: {_e(p["target"] or "no target")}'
                   f'{(" (" + _e(p["predicate"]) + ", " + _e(p["tier"] or "no tier") + ", " + _e(p["status"] or "no second judge") + ")") if p["target"] else ""}'
                   f' — {_e(p["agreement"])}.</dd>' for p in f["pipeline"])
    checks = "".join(f'<dd>{_e(c["code"])}: {_e(c["printed"])} on <a href="{_e(c["link"])}" target="_blank" rel="noopener">'
                     f'page {_e(c["page"])}</a> — {"equal" if c["equal"] else "not equal"}.</dd>' for c in f["cross_checks"])
    used = "".join(f'<dd>{_badge(r["result"])} {_e(rules[r["id"]]["plain"])}</dd>' for r in f["rules"]) or "<dd>No rule uses this figure.</dd>"
    return (f'<details><summary>Trace</summary><dl class="trace">'
            f'<dt>Cells in the published report</dt>{cells}'
            f'<dt>Verum attribute</dt><dd><code>{_e(f["attribute"])}</code> {_e(f["definition"])}</dd>'
            f'<dt>Why this link</dt><dd>{_e(f["reason"])}</dd>'
            f'<dt>Automated mapping proposal for the same data point</dt>{pipe}'
            + (f'<dt>Same figure elsewhere in the report</dt>{checks}' if checks else "")
            + f'<dt>Rules that use it</dt>{used}</dl></details>')


def _proposed_section(proposed: list[dict]) -> str:
    """Rules drafted for the model's owner, run with the same figures; shown apart and never counted with the model."""
    if not proposed:
        return ""
    cards = ""
    for r in proposed:
        rows = ""
        for row in r["rows"]:
            inputs = ", ".join(f"{k} = {_input(v)}" for k, v in row["inputs"].items())
            params = ", ".join(f"{k} = {v}" for k, v in (row.get("parameters") or {}).items())
            rows += (f'<p class="small">{_badge(row["result"])} {_e(row["label"])}: {_e(inputs)}'
                     + (f' (tolerance {_e(params)})' if params else "") + "</p>")
            if row["result"] == "not evaluated":
                rows += f'<p class="note small">{_e(gap_note(row, None))}</p>'
        p = r.get("proposal", {})
        cards += (f'<div class="rule proposed"><p>{_badge(r["result"])} <b>{_e(r.get("description", ""))}</b> '
                  f'<span class="small">(<code>{_e(r["id"])}</code>, {_e(p.get("kind", ""))} of '
                  f'<code>{_e(p.get("replacesOrAmends", ""))}</code>)</span></p>{rows}</div>')
    return (f'<h2 id="proposed-rules">Proposed rules: proposed, not in the model yet</h2>'
            f'<p class="small">These rule changes are drafted for the model owner\'s decision. They run on the same figures '
            f'and are not counted in the results above.</p>{cards}')


def _blank_note(n: int) -> str:
    if not n:
        return ""
    return (f"<li>{n} cells that the report prints blank, in rows it shows, are read as 0 (a blank cell of a published "
            f"template means 0). Rows and templates the report leaves out stay without value.</li>")


def _value_count(report: dict) -> str:
    carry = report.get("carryover")
    return f" ({carry['carried']} of them have a value in this report)" if carry and carry["not_carried"] else ""


def _carryover_note(carry: dict | None) -> str:
    if not carry or not carry["not_carried"]:
        return ""
    items = "; ".join(f'{c["id"]} ({c["attribute"]}): {c["reason"]}' for c in carry["not_carried"])
    return (f'<li>{len(carry["not_carried"])} figures have no value from this report, so the rules that need them are not '
            f'evaluated: {_e(items)}.</li>')


def _triangle_note(tri: dict | None) -> str:
    if not tri:
        return ""
    return (f'<li>Claims triangle (S.19.01): {len(tri["cells"])} cells read and checked ({tri["sample"]["exact"]} of '
            f'{tri["sample"]["cells"]} hand-keyed sample cells exact); they are not linked to Verum attributes on this page.</li>')


def render_html(report: dict) -> str:
    figs = {f["id"]: f for f in report["figures"]}
    rules = {r["id"]: r for r in report["rules"]}
    counts = {k: sum(1 for r in report["rules"] if r["result"] == k) for k in ("pass", "fail", "not evaluated")}
    src, scope = report["source"], report["scope"]

    def tile(fid: str, label: str) -> str:
        f = figs.get(fid)
        if f is None:
            return ""
        return f'<div class="tile"><b>{_printed(f)}</b><span>{_e(label)}</span></div>'

    rule_html = ""
    for r in report["rules"]:
        rows = ""
        for row in r["rows"]:
            inputs = ", ".join(f"{k} = {_input(v)}" for k, v in row["inputs"].items())
            rows += (f'<p class="small">{_badge(row["result"])} {_e(row["label"])}: {_e(inputs)}'
                     + (f' {_e(row["share"])}' if row.get("share") else "") + "</p>")
            if row["person_check"]:
                rows += f'<p class="note small">{_e(row["person_check"])}</p>'
        rule_html += (f'<div class="rule" id="rule-{_e(r["id"])}"><p>{_badge(r["result"])} <b>{_e(r["plain"])}</b> '
                      f'<span class="small">(<code>{_e(r["id"])}</code>)</span></p>{rows}'
                      + (f'<p class="fit">Fit: {_e(r["fit"])}</p>' if r["fit"] else "") + "</div>")
    fig_rows = "".join(
        f'<tr id="fig-{_e(f["id"])}"><td>{_e(f["concept"])}{_trace(f, rules)}</td><td class="num">{_printed(f)}</td>'
        f'<td class="small where">{_where(f)}</td><td class="hide-sm"><code>{_e(f["attribute"])}</code></td>'
        f'<td>{" ".join(_rule_link(rules[r["id"]], r["result"]) for r in f["rules"]) or "<span class=small>none</span>"}</td></tr>'
        for f in report["figures"])
    review = report.get("review") or {}
    draft = ('<p class="draft">Draft for internal review. A person has not yet checked these figures, links and results.</p>'
             if report.get("draft") else
             f'<p class="checked">All {review.get("checked", len(report["figures"]))} figures and their links were checked by a '
             f'person on {_e(", ".join(review.get("dates", [])))}. A result that does not reconcile still carries its '
             f'person-check note.</p>')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(report["insurer"])} SFCR trace</title><style>{CSS}</style></head>
<body><main>
{draft}
<h1>{_e(report["insurer"])}: {_e(src["report"])}</h1>
<p class="lead">{len(report["figures"])} figures from the public annex of the report, each linked to the Verum model with
its source page{_value_count(report)}, and the model rules that use them: {counts["pass"] + counts["fail"]} run, {counts["not evaluated"]} not evaluated.
Amounts are in EUR thousands, as printed and rounded by the undertaking.</p>
<div class="strip">{tile("solvency_ratio", "Eligible own funds / SCR (S.23.01 R0620)")}{tile("own_funds_eligible", "Eligible own funds (S.23.01 R0540)")}
{tile("scr", "SCR (S.23.01 R0580)")}{tile("mcr", "MCR (S.23.01 R0600)")}
<div class="tile"><b>{counts["pass"]} · {counts["fail"]} · {counts["not evaluated"]}</b><span>Rules: pass · person check · not evaluated</span></div></div>
<h2>Rules run on the published figures</h2>
<p class="small">Each rule runs its own condition from Verum model {_e(report["model"]["version"])} on the linked figures.
A rule with a missing input is not evaluated; it never counts as a pass. A result that does not reconcile is not a finding
until a person has checked it; the note under it gives the likely cause.</p>
{rule_html}
{_proposed_section(report.get("proposed_rules") or [])}
<h2>Figures and their trace</h2>
<table><thead><tr><th>Figure</th><th>Printed</th><th>Where in the report</th><th class="hide-sm">Verum attribute</th><th>Rules</th></tr></thead>
<tbody>{fig_rows}</tbody></table>
<h2>What this page does not cover</h2>
<ul class="small">
<li>Only the published report was used. No other data about the undertaking was used.</li>
<li>Both text readers agreed on {scope["cells_agreed"]} of the {scope["cells_read"]} cells read from the annex; this page shows
{scope["cells_shown"]} of them, in {len(report["figures"])} figures. For {scope["cells_not_shown_with_pipeline_proposal"]} more cells
the automated mapping proposes a Verum target that a person has not reviewed; {scope["cells_not_shown_without_proposal"]} cells have
no proposal.</li>
<li>{len(scope["cells_outside_dictionary"])} cells read from the annex sit at codes that are not data cells of
{_e(report["taxonomy"]["release"])} ({_e(", ".join(f"{t}: {n}" for t, n in scope.get("outside_dictionary_by_template", {}).items()))});
{scope.get("outside_dictionary_zeros", 0)} of them are zeros. They are not used.</li>
{_blank_note(scope.get("cells_blank_as_zero", 0))}
{_triangle_note(report.get("claims_triangle"))}
{_carryover_note(report.get("carryover"))}
<li>Not evaluated: {_e(", ".join(scope["rules_not_evaluated"]) or "none")}.</li>
<li>{_e(scope["text_cells"])} Templates read: {_e(", ".join(scope["templates_read"]))}.</li>
<li>{_e(src["audit_note"])}</li>
</ul>
<footer>
Source: <a href="{_e(src["page_url"])}" target="_blank" rel="noopener">{_e(src["report"])}</a>, published by the undertaking;
retrieved {_e(src["downloaded"][:10])}; SHA-256 <code>{_e(src["sha256"][:16])}…</code>.
Cell codes: {_e(report["taxonomy"]["release"])}. Rules: Verum model {_e(report["model"]["version"])}
(commit <code>{_e(report["model"]["commit"][:10])}</code>). Generated {_e(report["generated"])}.
</footer>
</main></body></html>"""


def render_outputs(page: Path, png: Path, pdf: Path) -> None:
    """Full-page screenshot, a screenshot of the first figure with its trace open (trace.png), and the PDF twin."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        tab = browser.new_page(viewport={"width": 1200, "height": 900})
        tab.goto(page.resolve().as_uri())
        tab.screenshot(path=str(png), full_page=True)
        tab.pdf(path=str(pdf), format="A4", print_background=True, margin={"top": "12mm", "bottom": "12mm"})
        first = tab.locator("tbody tr").first
        first.locator("summary").click()
        first.screenshot(path=str(png.with_name("trace.png")))
        browser.close()


def main(argv: list[str]) -> None:
    folder, bindings = Path(argv[0]), Path(argv[1])
    report = build_from_folder(folder, bindings)
    page = render_html(report)
    problems = copy_problems(page, report["insurer"])
    if problems:
        raise SystemExit(f"copy guard: {problems}")
    (folder / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    (folder / "page.html").write_text(page)
    render_outputs(folder / "page.html", folder / "page.png", folder / "page.pdf")
    print(f"wrote {folder / 'page.html'}")


if __name__ == "__main__":
    main(sys.argv[1:])
