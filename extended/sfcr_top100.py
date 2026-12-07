# ABOUTME: Forward feed at scale: for every downloaded SFCR of a roster, extract the QRT cells (solo and group modules),
# ABOUTME: run the Verum rules through solo or group bindings, and measure extraction, link coverage and rule reach.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project $P --with pdfplumber python sfcr_top100.py <roster.tsv> <out.json> [slug ...]

Reads out/sfcr/<slug>/source.json (written by sfcr_fetch.py) and the cell dictionary of DPM 2.8.2 for the modules aps
and apg (out/sfcr/cells-2.8.2-aps-apg.json). Writes out/sfcr/<slug>/cells.json and rules.json, and one summary row per
insurer to <out.json>. A group report reads its rule inputs through group bindings: a solo binding cell is replaced by
the group cell that carries the same data point (DPS); a binding with no such cell is listed, not guessed.
"""

from __future__ import annotations

import copy
import csv
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SFCR = HERE / "out" / "sfcr"
DICTIONARY = SFCR / "cells-2.8.2-aps-apg.json"
GROUP_TEMPLATE_PREFERENCE = ("S.23.01.22", "S.25.01.22", "S.25.05.22", "S.22.01.22")
KEPT = {"machine-agreed", "judge-confirmed"}


def group_bindings(bindings: dict, dictionary: list[dict]) -> tuple[dict, list[dict]]:
    """Bindings for a group report: "group_cells" when a person named them; else each solo-only cell becomes the group
    cell with the same DPS (the preferred group template first); cells of templates that both modules share stay.
    Returns the bindings and the ones dropped."""
    by_code = {c["code"]: c for c in dictionary}
    by_dps: dict[str, list[dict]] = {}
    for c in dictionary:
        by_dps.setdefault(c["dps"], []).append(c)
    rank = {t: i for i, t in enumerate(GROUP_TEMPLATE_PREFERENCE)}
    kept, dropped = [], []
    for b in bindings["bindings"]:
        if b.get("group_cells"):   # a person chose the group cells (the group template has no twin of the data point)
            kept.append({**copy.deepcopy(b), "cells": list(b["group_cells"]), "solo_cells": b["cells"]})
            continue
        cells = []
        for code in b["cells"]:
            cell = by_code.get(code)
            if cell and "apg" in cell["modules"]:
                cells.append(code)
                continue
            twins = sorted((d for d in by_dps.get(cell["dps"], []) if "apg" in d["modules"]) if cell else [],
                           key=lambda d: rank.get(d["template"], 99))
            if not twins:
                break
            cells.append(twins[0]["code"])
        if len(cells) == len(b["cells"]):
            kept.append({**copy.deepcopy(b), "cells": cells, "solo_cells": b["cells"]})
        else:
            dropped.append({"id": b["id"], "attribute": b["attribute"], "cells": b["cells"],
                            "why": "no group cell carries the same data point"})
    ids = {b["id"] for b in kept}
    out = copy.deepcopy({**bindings, "bindings": kept})
    proposals = out.get("proposals") or {}
    for items in (out.get("rules") or [], proposals.get("rules", []) if isinstance(proposals, dict) else proposals):
        for item in items:
            for row in item.get("rows", []):
                for key in ("inputs", "if_read", "optional"):
                    if key in row:
                        row[key] = {col: (b if b in ids else None) for col, b in row[key].items()}
    return out, dropped


def scope_dictionary(dictionary: list[dict], scope: str) -> list[dict]:
    """A solo SFCR prints only solo-module templates; without this the reader can name a solo page after the group
    template whose rows it also fits (Lloyd's, Utmost, Mediolanum Vita). A group SFCR prints both modules."""
    return [c for c in dictionary if scope.lower() != "solo" or "aps" in c["modules"]]


def report_kind(scope: str) -> str:
    """Solo or group from the roster's scope, not from the cells (a partly read group report looks solo)."""
    return "solo" if scope.lower() == "solo" else "group"


def link_coverage(cells: list[dict], dictionary: dict[str, dict], targets: dict[str, dict]) -> dict:
    """Share of extracted data cells whose data point has a kept target in the cell-level mapping (solo or group)."""
    data = [c for c in cells if c["code"] in dictionary and c.get("value") is not None]
    linked = [c for c in data if targets.get(dictionary[c["code"]]["dps"], {}).get("object_label")]
    attr = [c for c in linked if "." in targets[dictionary[c["code"]]["dps"]]["object_label"]]
    return {"data_cells": len(data), "linked": len(linked), "linked_to_attribute": len(attr),
            "rate": round(len(linked) / len(data), 4) if data else None}


def mapping_targets(paths: list[Path], dictionary: list[dict]) -> dict[str, dict]:
    """DPS -> the kept mapping row of the cell that names it (both modules)."""
    by_code = {c["code"]: c for c in dictionary}
    out: dict[str, dict] = {}
    for path in paths:
        if not path.exists():
            continue
        for row in csv.DictReader(path.open(), delimiter="\t"):
            cell = by_code.get(row["subject_id"])
            if cell and row.get("status") in KEPT and row.get("object_label"):
                out.setdefault(cell["dps"], row)
    return out


def run_one(slug: str, roster_row: dict, solo_bindings: Path, group_bindings_path: Path,
            mapping_paths: list[Path]) -> dict:
    import sfcr_extract as se
    import sfcr_rules

    folder = SFCR / slug
    config = json.loads((folder / "source.json").read_text())
    dictionary = scope_dictionary(json.loads(DICTIONARY.read_text()), roster_row["scope"])
    by_code = {c["code"]: c for c in dictionary}
    fmt = config.get("number_format")
    fmt = fmt if fmt and fmt.get("thousands") in {".", "space", "nbsp"} else None
    row = {"slug": slug, "rank": int(roster_row["rank"]), "insurer": roster_row["insurer"],
           "country": roster_row["country"], "scope": roster_row["scope"], "language": config.get("language", ""),
           "pages": config.get("pages"), "templates_printed": config.get("templates_printed", []),
           "unit": config.get("unit", ""), "number_format": (config.get("number_format") or {}).get("thousands", ",")}
    pdf = Path(config.get("annex_pdf_path") or config["pdf_path"])
    try:
        if config.get("annex_xlsx_path"):             # the QRTs as a workbook (AXA)
            import sfcr_xlsx
            cells, reader = sfcr_xlsx.read_workbook(Path(config["annex_xlsx_path"]), dictionary), "workbook"
        elif config.get("ocr_pages"):                 # the annex printed as images
            import sfcr_ocr
            cells = sfcr_ocr.extract_ocr(pdf, config["ocr_pages"], fmt, se.taxonomy_columns(dictionary),
                                         config.get("unit", ""), config.get("ocr_lang", "eng"), se.template_titles(dictionary))
            reader = "ocr"
        elif config.get("label_pages"):               # the annex printed without row and column codes
            import sfcr_labels
            cells = sfcr_labels.extract_labels(se.layout_pages(pdf, config.get("font_decode")), config["label_pages"],
                                               dictionary, fmt, config.get("unit", ""))
            reader = "labels"
        else:
            cells = se.extract(pdf, fmt, config.get("unit"), se.taxonomy_columns(dictionary),
                               {c["code"] for c in dictionary}, decode=config.get("font_decode"),
                               titles=se.template_titles(dictionary))
            reader = "decoded text" if config.get("font_decode") else "two text readers"
    except Exception as exc:  # a PDF the readers cannot open is a result, not a stop
        return {**row, "status": "extract-failed", "error": str(exc)[:200]}
    cells = se.mark_ratios(cells, {c["code"] for c in dictionary if c.get("data_type") == "Percent"})
    (folder / "cells.json").write_text(json.dumps(cells, ensure_ascii=False, indent=1))
    group = report_kind(roster_row["scope"]) == "group"
    bindings = group_bindings_path if group else solo_bindings
    try:
        sfcr_rules.main([str(bindings), str(folder / "cells.json"), str(folder / "rules.json")])
        rules = json.loads((folder / "rules.json").read_text())
    except Exception as exc:  # one report's rule error is a result for that report, not a stop for the run
        rules = []
        row["rules_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    rule_results = rules.get("rules", rules) if isinstance(rules, dict) else rules
    statuses = Counter(c["status"] for c in cells)
    templates_with_cells = sorted({c["template"] for c in cells if c.get("value") is not None})
    return {**row, "status": "extracted", "report_kind": "group" if group else "solo", "reader": reader,
            "cells": len(cells), "cell_status": dict(statuses),
            "agreed_share": round(statuses.get("agreed", 0) / max(1, len([c for c in cells if c["status"] != "blank-as-zero"])), 4)
            if reader in {"two text readers", "decoded text"} else None,
            "templates_with_cells": templates_with_cells,
            "templates_printed_not_read": sorted(set(row["templates_printed"]) - set(templates_with_cells)),
            "unknown_codes": sorted({c["code"] for c in cells if c["code"] not in by_code})[:20],
            "links": link_coverage(cells, by_code, mapping_targets(mapping_paths, dictionary)),
            "rules": summarise_rules(rule_results)}


def summarise_rules(results) -> dict:
    out: Counter = Counter()
    for r in results if isinstance(results, list) else []:
        out[r.get("result", "unknown")] += 1
    return dict(out)


def main(argv: list[str]) -> None:
    roster_path, out_path = Path(argv[0]), Path(argv[1])
    wanted = set(argv[2:])
    roster = {r["slug"]: r for r in csv.DictReader(roster_path.open(), delimiter="\t")}
    slugs = [s for s in roster if (SFCR / s / "source.json").exists() and (not wanted or s in wanted)]
    dictionary = json.loads(DICTIONARY.read_text())
    solo = HERE / "sfcr_bindings.yaml"
    group_path = SFCR / "sfcr_bindings_group.yaml"
    grouped, dropped = group_bindings(yaml.safe_load(solo.read_text()), dictionary)
    group_path.write_text(yaml.safe_dump({**grouped, "dropped_for_groups": dropped}, sort_keys=False, allow_unicode=True))
    mappings = [Path("../../mappings/eiopa-aps/mapping.tsv"), Path("out/eiopa-apg/mapping.tsv")]
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(run_one, s, roster[s], solo, group_path, mappings) for s in slugs]
        results = [f.result() for f in futures]
    old = {r["slug"]: r for r in json.loads(out_path.read_text())} if out_path.exists() else {}
    old.update({r["slug"]: r for r in results})
    out_path.write_text(json.dumps(sorted(old.values(), key=lambda r: r["rank"]), ensure_ascii=False, indent=1))
    print(Counter(r["status"] for r in results), Counter(r.get("report_kind") for r in results))


if __name__ == "__main__":
    main(sys.argv[1:])
