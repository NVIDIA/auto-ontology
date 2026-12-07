# ABOUTME: Tests for typelists_to_ddl: Guidewire typelists (.tti plus .ttx extensions) become code tables with rows.
# ABOUTME: Fixtures copy the real shapes: base typelist, extension adding codes, typekey columns that reference them.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import typelists_to_ddl as tl

NS = 'xmlns="http://guidewire.com/typelists"'
FILES = {
    "config/metadata/typelist/PolicyPeriodStatus.tti": f"""<?xml version="1.0"?>
<typelist {NS} desc="Status of a policy period" name="PolicyPeriodStatus">
  <typecode code="Draft" desc="Draft period" name="Draft" priority="1"/>
  <typecode code="Bound" desc="Bound period" name="Bound" priority="2"/>
  <typecode code="Old" desc="No longer used" name="Old" retired="true"/>
</typelist>""",
    "config/extensions/typelist/PolicyPeriodStatus.ttx": f"""<?xml version="1.0"?>
<typelistextension {NS} name="PolicyPeriodStatus">
  <typecode code="Quoted_Ext" desc="Quoted (extension)" name="Quoted"/>
</typelistextension>""",
    "config/metadata/typelist/Empty.tti": f"""<?xml version="1.0"?>
<typelist {NS} desc="A shell with no codes" name="Empty"/>""",
}
LINEAGE = [
    {"table": "pc_policyperiod", "column": "status", "kind": "type key", "target": "PolicyPeriodStatus"},
    {"table": "pc_policyperiod", "column": "lapsed", "kind": "type key", "target": "Empty"},
    {"table": "pc_policyperiod", "column": "periodstart", "kind": "attribute", "target": ""},
]


def write(tmp_path: Path) -> Path:
    for rel, text in FILES.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return tmp_path


def test_typelists_merge_extensions_and_drop_shells(tmp_path: Path) -> None:
    lists = tl.load([write(tmp_path)])

    assert sorted(lists) == ["PolicyPeriodStatus"]
    t = lists["PolicyPeriodStatus"]
    assert t.description == "Status of a policy period"
    assert [(c.code, c.name, c.retired) for c in t.codes] == [
        ("Draft", "Draft", False), ("Bound", "Bound", False), ("Old", "Old", True), ("Quoted_Ext", "Quoted", False)]


def test_first_root_wins_and_later_roots_fill_gaps(tmp_path: Path) -> None:
    other = tmp_path / "other"
    (other / "config/metadata/typelist").mkdir(parents=True)
    (other / "config/metadata/typelist/PolicyPeriodStatus.tti").write_text(
        f'<typelist {NS} name="PolicyPeriodStatus"><typecode code="X" name="X"/></typelist>')
    (other / "config/metadata/typelist/LossCause.tti").write_text(
        f'<typelist {NS} desc="Cause of loss" name="LossCause"><typecode code="fire" name="Fire"/></typelist>')

    lists = tl.load([write(tmp_path / "main"), other])

    assert [c.code for c in lists["PolicyPeriodStatus"].codes][0] == "Draft"
    assert lists["LossCause"].codes[0].name == "Fire"


def test_code_tables_rows_and_foreign_keys(tmp_path: Path) -> None:
    lists = tl.load([write(tmp_path)])

    sql = tl.postgres_sql(lists, "pctl", LINEAGE)

    assert "create table pctl_policyperiodstatus (\n  typecode varchar(50) primary key,\n  name text,\n  description text,\n  priority integer,\n  retired boolean\n);" in sql
    assert "comment on table pctl_policyperiodstatus is 'Typelist PolicyPeriodStatus: Status of a policy period';" in sql
    assert "('Quoted_Ext', 'Quoted', 'Quoted (extension)', NULL, false)" in sql
    assert "alter table pc_policyperiod add foreign key (status) references pctl_policyperiodstatus (typecode);" in sql
    assert "lapsed" not in sql


def test_lineage_rows_name_the_using_columns(tmp_path: Path) -> None:
    lists = tl.load([write(tmp_path)])

    rows = {(r["table"], r["column"]): r for r in tl.lineage(lists, "guidewire_pc", "pctl", LINEAGE)}

    r = rows[("pctl_policyperiodstatus", "typecode")]
    assert r["kind"] == "key" and r["entity"] == "PolicyPeriodStatus" and r["subject_area"] == "Typelists"
    assert "pc_policyperiod.status" in r["entity_description"]
    assert rows[("pctl_policyperiodstatus", "name")]["kind"] == "attribute"
