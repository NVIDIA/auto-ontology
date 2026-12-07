# ABOUTME: Turns the EIOPA Solvency II DPM SQLite database into value-level units for map_values.
# ABOUTME: Code lists (domains, hierarchies), metrics, measure groups per basic concept, and S.* templates.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python dpm_units.py <EIOPA_Solvency_II_DPM_SQL_Database.db> [out/eiopa/units.json]
       python dpm_units.py --sql out/eiopa/units.json out/eiopa/eiopa_dpm.sql     (Postgres DDL + rows for the clone)

Writes a list of units, each {table, source_id, name, kind, description, values: [{code, label}], count}:
    code list      one per DPM domain that is not a reference list, and one per hierarchy of the LB, RT, MC, AM,
                   TB, EL, AP, VM and CN domains that has 3 to 80 members and is used by a metric or an open axis
                   of the annual solo reporting templates; count = members
    metric         one per metric used in the S.* tables of the annual solo reporting module (ars); count = templates
    measure group  one per basic concept (BC) of the monetary metrics, values = those metrics; count = metrics
    template       one per S.NN.NN base template (all versions and modules); count = metrics
Names are English labels (mConceptTranslation); values keep the first VALUES_KEPT members.
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

VALUES_KEPT = 40
TEMPLATE_METRICS_SHOWN = 15
ANNUAL_SOLO_MODULE = "ars"
# Reference lists (countries, currencies, sectors by zone, ...) and the metric domain are not value-level concepts.
SKIPPED_DOMAINS = {"ZN", "NC", "LA", "CU", "GA", "TL", "TF", "DO", "MET"}
HIERARCHY_DOMAINS = ("LB", "RT", "MC", "AM", "TB", "EL", "AP", "VM", "CN")
HIERARCHY_SIZE = (3, 80)
METRIC_REFERENCE = re.compile(r"MET\(s2md_met:(\w+)\)")


def english_labels(db: sqlite3.Connection) -> dict[int, str]:
    rows = db.execute(
        """select t.ConceptID, t.Text from mConceptTranslation t join mLanguage l using(LanguageID)
           where l.IsoCode = 'en' and t.Role = 'label'""")
    return dict(rows)


def values_of(members: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"code": code, "label": label} for code, label in members[:VALUES_KEPT]]


def unit(table: str, source_id: str, name: str, kind: str, description: str, values: list[dict[str, str]],
         count: int) -> dict:
    return {"table": table, "source_id": source_id, "name": name, "kind": kind, "description": description,
            "values": values, "count": count}


def base_template(table_code: str) -> str:
    return table_code[:7]


def annual_solo_tables(db: sqlite3.Connection) -> list[int]:
    return [r[0] for r in db.execute(
        """select distinct t.TableID from mModule m
           join mModuleBusinessTemplate mb on mb.ModuleID = m.ModuleID
           join mTemplateOrTable g on g.TemplateOrTableID = mb.BusinessTemplateID
           join mTemplateOrTable b on b.ParentTemplateOrTableID = g.TemplateOrTableID
           join mTable t on t.TableCode = b.TemplateOrTableCode
           where m.ModuleCode = ? and t.TableCode like 'S.%' order by t.TableID""", (ANNUAL_SOLO_MODULE,))]


def table_metrics(db: sqlite3.Connection, table_ids: list[int] | None = None) -> dict[str, set[str]]:
    """Metric code -> base templates whose cells use it, for the given tables (all S.* tables when None)."""
    rows = db.execute("select distinct t.TableCode, c.DPS, t.TableID from mTableCell c join mTable t using(TableID) "
                      "where t.TableCode like 'S.%'")
    out: dict[str, set[str]] = defaultdict(set)
    for code, dps, table_id in rows:
        if table_ids is None or table_id in table_ids:
            for metric in METRIC_REFERENCE.findall(dps or ""):
                out[metric].add(base_template(code))
    return out


def code_list_units(db: sqlite3.Connection, labels: dict[int, str], hierarchy_ids: set[int]) -> list[dict]:
    members: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for domain_id, code, label, concept in db.execute(
            "select DomainID, MemberCode, MemberLabel, ConceptID from mMember order by MemberID"):
        members[domain_id].append((code, labels.get(concept, label)))
    units = []
    for domain_id, code, label, concept in db.execute(
            "select DomainID, DomainCode, DomainLabel, ConceptID from mDomain where not IsTypedDomain order by DomainID"):
        if not code or code in SKIPPED_DOMAINS or not members[domain_id]:
            continue
        name = labels.get(concept, label)
        units.append(unit("mDomain", code, name, "code list", f"Domain {code}: {name}.", values_of(members[domain_id]),
                          len(members[domain_id])))
    marks = ",".join("?" * len(HIERARCHY_DOMAINS))
    for hierarchy_id, hierarchy_code, label, concept, domain_code, domain_label in db.execute(
            f"""select h.HierarchyID, h.HierarchyCode, h.HierarchyLabel, h.ConceptID, d.DomainCode, d.DomainLabel
                from mHierarchy h join mDomain d using(DomainID) where d.DomainCode in ({marks})
                order by d.DomainID, h.HierarchyID""", HIERARCHY_DOMAINS):
        nodes = [(code, labels.get(c, lab)) for code, lab, c in db.execute(
            """select m.MemberCode, m.MemberLabel, m.ConceptID from mHierarchyNode n join mMember m using(MemberID)
               where n.HierarchyID = ? order by n.Level, n."Order", n.rowid""", (hierarchy_id,))]
        if hierarchy_id in hierarchy_ids and HIERARCHY_SIZE[0] <= len(nodes) <= HIERARCHY_SIZE[1]:
            units.append(unit("mHierarchy", f"{domain_code}/{hierarchy_code}", labels.get(concept, label), "code list",
                              f"Hierarchy {hierarchy_code} of domain {domain_code} ({domain_label}).",
                              values_of(nodes), len(nodes)))
    return units


def used_hierarchies(db: sqlite3.Connection, metric_codes: set[str], table_ids: list[int]) -> set[int]:
    marks = ",".join("?" * len(metric_codes))
    by_metric = {r[0] for r in db.execute(
        f"""select mm.ReferencedHierarchyID from mMetric mm join mMember m on m.MemberID = mm.CorrespondingMemberID
            where mm.ReferencedHierarchyID is not null and m.MemberCode in ({marks})""", sorted(metric_codes))}
    marks = ",".join("?" * len(table_ids))
    by_open_axis = {r[0] for r in db.execute(
        f"""select r.HierarchyID from mOpenAxisValueRestriction r join mTableAxis ta using(AxisID)
            where ta.TableID in ({marks})""", table_ids)}
    return by_metric | by_open_axis


def metric_records(db: sqlite3.Connection, labels: dict[int, str]) -> dict[str, dict]:
    records = {}
    for code, label, concept, data_type, domain_code, domain_label in db.execute(
            """select m.MemberCode, m.MemberLabel, m.ConceptID, mm.DataType, d.DomainCode, d.DomainLabel
               from mMetric mm join mMember m on m.MemberID = mm.CorrespondingMemberID
               left join mDomain d on d.DomainID = mm.ReferencedDomainID"""):
        name = labels.get(concept, label).removeprefix("Metric: ")
        records[code] = {"name": name, "data_type": data_type, "domain": f"{domain_code} ({domain_label})" if domain_code else ""}
    return records


def metric_units(records: dict[str, dict], used: dict[str, set[str]]) -> list[dict]:
    units = []
    for code in sorted(used):
        r = records[code]
        description = r["data_type"] + (f"; values from domain {r['domain']}" if r["domain"] else "")
        description += f"; used in templates {', '.join(sorted(used[code]))}."
        units.append(unit("mMetric", code, r["name"], "metric", description, [], len(used[code])))
    return units


def measure_group_units(db: sqlite3.Connection, records: dict[str, dict], used: dict[str, set[str]],
                        labels: dict[int, str]) -> list[dict]:
    basic_concepts = {labels.get(c, label): code for code, label, c in db.execute(
        "select m.MemberCode, m.MemberLabel, m.ConceptID from mMember m join mDomain d using(DomainID) where d.DomainCode = 'BC'")}
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for code in sorted(used):
        r = records[code]
        concept = next((p[3:] for p in r["name"].split("|") if p.startswith("BC/")), None)
        if r["data_type"] == "Monetary" and concept:
            groups[concept].append((code, r["name"]))
    return [unit("mMember", f"BC/{basic_concepts.get(concept, concept)}", concept, "measure group",
                 f"Monetary metrics of the basic concept {concept}.", values_of(members), len(members))
            for concept, members in sorted(groups.items())]


def template_units(db: sqlite3.Connection, records: dict[str, dict]) -> list[dict]:
    labels: dict[str, str] = {}
    for code, label in db.execute(
            "select TemplateOrTableCode, TemplateOrTableLabel from mTemplateOrTable "
            "where TemplateOrTableType = 'TableGroup' and TemplateOrTableCode like 'S.%' order by TemplateOrTableCode"):
        labels.setdefault(base_template(code), label)
    metrics: dict[str, list[str]] = defaultdict(list)
    for metric, templates in sorted(table_metrics(db).items()):
        for template in templates:
            metrics[template].append(records[metric]["name"])
    open_axes: dict[str, list[str]] = defaultdict(list)
    for code, label in db.execute(
            """select t.TableCode, o.OrdinateLabel from mTable t join mTableAxis ta using(TableID)
               join mAxis a using(AxisID) join mAxisOrdinate o using(AxisID)
               where a.IsOpenAxis and t.TableCode like 'S.%' order by t.TableCode, o."Order", o.OrdinateID"""):
        if label not in open_axes[base_template(code)]:
            open_axes[base_template(code)].append(label)
    units = []
    for base in sorted(labels):
        held = sorted(metrics[base])
        shown = "; ".join(held[:TEMPLATE_METRICS_SHOWN]) + (
            f" (+{len(held) - TEMPLATE_METRICS_SHOWN} more)" if len(held) > TEMPLATE_METRICS_SHOWN else "")
        description = f"Holds {len(held)} metrics: {shown}."
        if open_axes[base]:
            description += f" Open axes: {'; '.join(open_axes[base])}."
        units.append(unit("mTemplateOrTable", base, labels[base], "template", description, [], len(held)))
    return units


def _quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def units_sql(units: list[dict]) -> str:
    """Postgres DDL and rows for the units: one table per DPM table, one row per unit, so the clone can ingest the DPM
    as a source and the value-level proposals can attach to the source_id column."""
    by_table: dict[str, list[dict]] = defaultdict(list)
    for u in units:
        by_table[u["table"]].append(u)
    sql = ""
    for table, rows in by_table.items():
        tn = table.lower()
        kinds = " or ".join(sorted({u["kind"] for u in rows}))
        sql += (f"create table {tn} (source_id text primary key, name text, kind text, description text, "
                f"value_count integer, values_shown text);\n")
        sql += f"comment on table {tn} is {_quote(f'EIOPA Solvency II DPM {table}: one row per {kinds} unit.')};\n"
        sql += f"comment on column {tn}.source_id is {_quote(f'DPM code of the {table} unit (domain, hierarchy, member, metric or template code).')};\n"
        sql += f"comment on column {tn}.name is {_quote('English label of the unit.')};\n"
        sql += f"comment on column {tn}.description is {_quote('What the unit is in the DPM.')};\n"
        sql += f"comment on column {tn}.values_shown is {_quote('The first member codes and labels of a code list, or the metrics of a group or template.')};\n"
        for u in rows:
            shown = "; ".join(f"{v['code']} = {v['label']}" if v["label"] != v["code"] else v["code"] for v in u["values"])
            sql += (f"insert into {tn} values ({_quote(u['source_id'])}, {_quote(u['name'])}, {_quote(u['kind'])}, "
                    f"{_quote(u['description'])}, {u['count']}, {_quote(shown)});\n")
    return sql


def build_units(db: sqlite3.Connection) -> list[dict]:
    labels = english_labels(db)
    records = metric_records(db, labels)
    tables = annual_solo_tables(db)
    used = table_metrics(db, tables)
    hierarchies = used_hierarchies(db, set(used), tables) if used and tables else set()
    return (code_list_units(db, labels, hierarchies) + metric_units(records, used)
            + measure_group_units(db, records, used, labels) + template_units(db, records))


def main(database: Path, out: Path) -> None:
    units = build_units(sqlite3.connect(database))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(units, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "--sql":
        Path(sys.argv[3]).write_text(units_sql(json.loads(Path(sys.argv[2]).read_text())))
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2] if len(sys.argv) > 2 else "out/eiopa/units.json"))
