# ABOUTME: Cell dictionary of the Solvency II public-disclosure modules (solo aps, group apg) from an EIOPA DPM database,
# ABOUTME: one value unit per distinct data point (DPS) for map_values, and a cell-level diff between two DPM releases.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    python3 sfcr_cells.py dictionary <DPM.db> out/sfcr/cells-2.8.2.json [module ...]   (default: aps; group: apg)
    python3 sfcr_cells.py units out/sfcr/cells-2.8.2.json out/eiopa/mapping.tsv out/eiopa-aps/units.json
    python3 sfcr_cells.py diff <old DPM.db> <new DPM.db> out/sfcr/dpm-diff-2.8.2-vs-2.10.0.json

A cell is one non-shaded data cell of an aps table: template (S.23.01.01), row (R0580), column (C0010), the row and
column labels, the metric and the dimension members of its data point signature (DPS). Cells that share one DPS
report the same data point, so a unit is one DPS with every cell that carries it. The metric-level mapping of the
earlier EIOPA run (out/eiopa/mapping.tsv) is quoted in the unit text and its target is a retrieval hint.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

from dpm_units import english_labels, metric_records

PUBLIC_SOLO_MODULE = "aps"
DIMENSION = re.compile(r"s2c_dim:(\w+)\(s2c_(\w+):(\w+)\)")
METRIC = re.compile(r"MET\(s2md_met:(\w+)\)")
KEPT_STATUSES = {"machine-agreed", "judge-confirmed", "unreviewed", ""}


def open_read_only(path: str | Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def public_tables(db: sqlite3.Connection, module: str = PUBLIC_SOLO_MODULE) -> list[tuple[int, str, str]]:
    """(TableID, TableCode, template label) of every table of one module (the public solo module by default)."""
    return db.execute(
        """select distinct t.TableID, t.TableCode, g.TemplateOrTableLabel from mModule m
           join mModuleBusinessTemplate mb on mb.ModuleID = m.ModuleID
           join mTemplateOrTable g on g.TemplateOrTableID = mb.BusinessTemplateID
           join mTemplateOrTable b on b.ParentTemplateOrTableID = g.TemplateOrTableID
           join mTable t on t.TableCode = b.TemplateOrTableCode
           where m.ModuleCode = ? order by t.TableCode""", (module,)).fetchall()


def _ordinates(db: sqlite3.Connection) -> dict[int, tuple[str, str, int | None, str]]:
    return {oid: (code or "", label or "", parent, orientation) for oid, code, label, parent, orientation in db.execute(
        """select o.OrdinateID, o.OrdinateCode, o.OrdinateLabel, o.ParentOrdinateID, a.AxisOrientation
           from mAxisOrdinate o join mAxis a using(AxisID)""")}


def _label_path(oid: int, ordinates: dict[int, tuple[str, str, int | None, str]]) -> str:
    parts = []
    while oid is not None and oid in ordinates:
        _, label, parent, _ = ordinates[oid]
        parts.append(label.strip())
        oid = parent
    return " / ".join(reversed(parts))


def _member_labels(db: sqlite3.Connection, labels: dict[int, str]) -> dict[tuple[str, str], str]:
    return {(domain, code): labels.get(concept, label) for domain, code, label, concept in db.execute(
        "select d.DomainCode, m.MemberCode, m.MemberLabel, m.ConceptID from mMember m join mDomain d using(DomainID)")}


def cell_dictionary(db: sqlite3.Connection, modules: tuple[str, ...] = (PUBLIC_SOLO_MODULE,)) -> list[dict]:
    """The data cells of the modules' tables. A table that several modules share (S.02.01.02 is in aps and apg) gives
    its cells once, with every module that carries it in `modules`."""
    labels = english_labels(db)
    records = metric_records(db, labels)
    members = _member_labels(db, labels)
    dimensions = dict(db.execute("select DimensionCode, DimensionLabel from mDimension"))
    ordinates = _ordinates(db)
    positions: dict[int, list[int]] = defaultdict(list)
    for cid, oid in db.execute("select CellID, OrdinateID from mCellPosition"):
        positions[cid].append(oid)
    cells = []
    seen: dict[str, dict] = {}
    tables = [(m, t) for m in modules for t in public_tables(db, m)]
    for module, (table_id, table_code, template_label) in tables:
        if any(c["table"] == table_code for c in seen.values()):
            for c in seen.values():
                if c["table"] == table_code and module not in c["modules"]:
                    c["modules"].append(module)
            continue
        template = table_code.rsplit(".", 1)[0]
        for cid, code, dps in db.execute(
                "select CellID, BusinessCode, DPS from mTableCell where TableID = ? and not IsShaded and DPS is not null "
                "order by CellID", (table_id,)):
            # The business code {table,row,column,...} names the cell; the positions give the labels.
            row, col = (code.strip("{}").split(",") + ["", ""])[1:3]
            placed = {ordinates[oid][0]: _label_path(oid, ordinates) for oid in positions[cid] if oid in ordinates}
            row_label, col_label = placed.get(row, ""), placed.get(col, "")
            metric = (METRIC.findall(dps) or [""])[0]
            record = records.get(metric, {"name": "", "data_type": ""})
            cell = {
                "code": f"{template}/{row}/{col}", "template": template, "table": table_code, "modules": [module],
                "template_label": template_label, "row": row, "col": col, "row_label": row_label,
                "col_label": col_label, "metric": metric, "metric_label": record["name"],
                "data_type": record["data_type"], "dps": dps, "business_code": code,
                "dimensions": [{"dimension": dim, "dimension_label": dimensions.get(dim, dim), "member": f"{dom}:{mem}",
                                "member_label": members.get((dom, mem), mem)} for dim, dom, mem in DIMENSION.findall(dps)],
            }
            seen[cell["code"]] = cell
            cells.append(cell)
    return cells


def metric_links(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    """Metric code -> its row of the metric-level EIOPA mapping, for rows that kept a target."""
    return {r["subject_id"]: r for r in rows
            if r["table"] == "mMetric" and r["object_label"] and r.get("status", "") in KEPT_STATUSES}


def _unit_name(cell: dict) -> str:
    dims = "; ".join(f"{d['dimension_label']} = {d['member_label']}" for d in cell["dimensions"])
    return cell["metric_label"] + (f" ({dims})" if dims else "")


def cell_units(cells: list[dict], links: dict[str, dict[str, str]]) -> list[dict]:
    by_dps: dict[str, list[dict]] = defaultdict(list)
    for c in cells:
        by_dps[c["dps"]].append(c)
    units = []
    for dps, group in by_dps.items():
        group = sorted(group, key=lambda c: c["code"])
        first = group[0]
        where = "; ".join(f"{c['template']} {c['template_label']}, row {c['row']} {c['row_label']}, column {c['col']} "
                          f"{c['col_label']}" for c in group)
        description = (f"Solvency II public disclosure data point, {first['data_type'] or 'no data type'}. "
                       f"Metric {first['metric']}: {first['metric_label']}. Reported in: {where}.")
        hints = []
        link = links.get(first["metric"])
        if link:
            description += (f" The metric-level EIOPA run mapped metric {first['metric']} to {link['object_label']} "
                            f"({link['predicate_id']}, {link.get('status') or 'no status'}).")
            hints = [link["object_label"]]
        units.append({"table": f"{first.get('modules', ['aps'])[0]}_cell", "source_id": first["code"], "name": _unit_name(first), "kind": "reported cell",
                      "description": description, "values": [], "count": len(group),
                      "cells": [c["code"] for c in group], "dps": dps, "hints": hints})
    return units


def release_diff(old: list[dict], new: list[dict]) -> dict[str, dict[str, list[str]]]:
    """Per template: cell codes only in the new release, only in the old one, and cells whose DPS changed."""
    a = {c["code"]: c["dps"] for c in old}
    b = {c["code"]: c["dps"] for c in new}
    templates = sorted({c.split("/")[0] for c in a} | {c.split("/")[0] for c in b})
    out = {}
    for t in templates:
        ka = {c for c in a if c.startswith(t + "/")}
        kb = {c for c in b if c.startswith(t + "/")}
        out[t] = {"added": sorted(kb - ka), "removed": sorted(ka - kb),
                  "dps_changed": sorted(c for c in ka & kb if a[c] != b[c])}
    return out


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main(argv: list[str]) -> None:
    command = argv[0]
    if command == "dictionary":
        out = Path(argv[2])
        out.parent.mkdir(parents=True, exist_ok=True)
        modules = tuple(argv[3:]) or (PUBLIC_SOLO_MODULE,)
        out.write_text(json.dumps(cell_dictionary(open_read_only(argv[1]), modules), ensure_ascii=False, indent=1))
    elif command == "units":
        cells = json.loads(Path(argv[1]).read_text())
        out = Path(argv[3])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(cell_units(cells, metric_links(_read_tsv(Path(argv[2])))), ensure_ascii=False, indent=1))
    elif command == "diff":
        out = Path(argv[3])
        out.parent.mkdir(parents=True, exist_ok=True)
        diff = release_diff(cell_dictionary(open_read_only(argv[1])), cell_dictionary(open_read_only(argv[2])))
        out.write_text(json.dumps(diff, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
