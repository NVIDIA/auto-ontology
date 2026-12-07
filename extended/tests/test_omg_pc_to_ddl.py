# ABOUTME: Tests for omg_pc_to_ddl: the OMG P&C SQL Server DDL plus XMI definitions become Postgres DDL and lineage.
# ABOUTME: Fixtures are excerpts in the shape of the real E-OMG-PC-SQLServer.ddl and E-OMG-PC-LogicalDataModel.xmi.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import omg_pc_to_ddl as omg

DDL = """
CREATE TABLE Policy
(
	Policy_Identifier    int  NOT NULL ,
	Policy_Number        varchar(50)  NULL ,
	Effective_Date       datetime  NULL ,
	 PRIMARY KEY (Policy_Identifier ASC)
)
go



CREATE TABLE Policy_Coverage_Part
(
	Coverage_Part_Code   varchar(20)  NOT NULL ,
	Policy_Identifier    int  NOT NULL ,
	Premium_Amount       decimal(15,2)  NULL ,
	 PRIMARY KEY (Coverage_Part_Code ASC,Policy_Identifier ASC),
	 FOREIGN KEY (Policy_Identifier) REFERENCES Policy(Policy_Identifier)
)
go

CREATE TABLE Short_Rate
(
	Policy_Identifier    int  NOT NULL ,
	 PRIMARY KEY (Policy_Identifier ASC),
	 FOREIGN KEY (Policy_Identifier) REFERENCES Policy(Policy_Identifier)
)
go
"""

X = 'xmlns:CWM="org.omg.CWM1.0" xmlns:CWMXER="http://org.omg.java.cwmx.foundation/CWMXER"'
XMI = f"""<?xml version='1.0' ?>
<XMI {X} xmi.version="1.2"><XMI.content>
  <CWMXER:SubjectArea xmi.id="sa3" name="A3 - Policy">
    <CWM:Package.importedElement><CWM:ModelElement xmi.idref="e1"/><CWM:ModelElement xmi.idref="e2"/></CWM:Package.importedElement>
  </CWMXER:SubjectArea>
  <CWMXER:SubjectArea xmi.id="sa9" name="D1 - Product Coverage Reference">
    <CWM:Package.importedElement><CWM:ModelElement xmi.idref="e2"/></CWM:Package.importedElement>
  </CWMXER:SubjectArea>
  <CWMXER:Entity xmi.id="e1" name="POLICY" shortDescription="Policy is a contract of insurance.">
    <CWM:Classifier.feature>
      <CWMXER:Attribute xmi.id="a1" name="Policy Identifier" shortDescription="Policy Identifier identifies a Policy."/>
      <CWMXER:Attribute xmi.id="a2" name="Policy Number" shortDescription="Policy Number is the number on the policy's declaration."/>
      <CWMXER:Attribute xmi.id="a3" name="Effective Date" shortDescription="Effective Date is when the policy begins."/>
    </CWM:Classifier.feature>
  </CWMXER:Entity>
  <CWMXER:Entity xmi.id="e2" name="POLICY COVERAGE PART" shortDescription="Policy Coverage Part is a coverage part on a policy.">
    <CWM:Classifier.feature>
      <CWMXER:Attribute xmi.id="a4" name="Coverage Part Code" shortDescription="Coverage Part Code names the part."/>
      <CWMXER:Attribute xmi.id="a5" name="Policy Identifier" shortDescription="Policy Identifier identifies a Policy."/>
      <CWMXER:Attribute xmi.id="a6" name="Premium Amount" shortDescription="Premium Amount is the part's premium."/>
    </CWM:Classifier.feature>
  </CWMXER:Entity>
  <CWMXER:Entity xmi.id="e3" name="SHORT RATE" shortDescription="Short Rate is a cancellation with a penalty.">
    <CWM:Classifier.feature>
      <CWMXER:Attribute xmi.id="a7" name="Policy Identifier" shortDescription="Policy Identifier identifies a Policy."/>
    </CWM:Classifier.feature>
  </CWMXER:Entity>
</XMI.content></XMI>"""


def test_ddl_gives_tables_columns_keys_and_composite_primary_keys() -> None:
    tables = omg.parse_ddl(DDL)

    assert [t.name for t in tables] == ["Policy", "Policy_Coverage_Part", "Short_Rate"]
    part = tables[1]
    assert [(c.name, c.type, c.nullable) for c in part.columns] == [
        ("Coverage_Part_Code", "varchar(20)", False),
        ("Policy_Identifier", "int", False),
        ("Premium_Amount", "decimal(15,2)", True),
    ]
    assert part.primary_key == ["Coverage_Part_Code", "Policy_Identifier"]
    assert part.foreign_keys == [(["Policy_Identifier"], "Policy", ["Policy_Identifier"])]


def test_column_kind_keys_surrogate_identifiers_and_keeps_natural_key_columns_as_attributes() -> None:
    tables = {t.name: t for t in omg.parse_ddl(DDL)}

    assert omg.column_kind(tables["Policy"], "Policy_Identifier") == "key"
    assert omg.column_kind(tables["Policy"], "Policy_Number") == "attribute"
    assert omg.column_kind(tables["Policy_Coverage_Part"], "Coverage_Part_Code") == "attribute"
    assert omg.column_kind(tables["Policy_Coverage_Part"], "Policy_Identifier") == "foreign key"
    assert omg.column_kind(tables["Short_Rate"], "Policy_Identifier") == "foreign key"


def test_xmi_gives_definitions_and_subject_areas_keyed_by_table_name() -> None:
    entities = omg.parse_xmi(XMI)

    part = entities[omg.name_key("Policy_Coverage_Part")]
    assert part.name == "POLICY COVERAGE PART"
    assert part.description == "Policy Coverage Part is a coverage part on a policy."
    assert part.attributes[omg.name_key("Premium_Amount")] == ("Premium Amount", "Premium Amount is the part's premium.")
    assert part.subject_areas == ["A3 - Policy", "D1 - Product Coverage Reference"]
    assert entities[omg.name_key("Short_Rate")].subject_areas == []


def test_postgres_ddl_is_lowercase_with_timestamps_comments_and_foreign_keys_after_tables() -> None:
    tables = omg.parse_ddl(DDL)
    entities = omg.parse_xmi(XMI)

    sql = omg.postgres_sql(tables, entities)

    assert "create table policy (\n  policy_identifier int not null,\n  policy_number varchar(50),\n  effective_date timestamp,\n  primary key (policy_identifier)\n);" in sql
    assert "primary key (coverage_part_code, policy_identifier)" in sql
    assert "comment on table policy is 'Policy is a contract of insurance.';" in sql
    assert "comment on column policy.policy_number is 'Policy Number is the number on the policy''s declaration.';" in sql
    assert sql.index("alter table policy_coverage_part add foreign key (policy_identifier) references policy (policy_identifier);") > sql.index("create table short_rate")


def test_lineage_rows_use_the_lowercase_names_the_database_and_ingestion_see() -> None:
    rows = omg.lineage(omg.parse_ddl(DDL), omg.parse_xmi(XMI))

    by_key = {(r["table"], r["column"]): r for r in rows}
    assert len(rows) == 7
    r = by_key[("policy_coverage_part", "premium_amount")]
    assert r["database"] == "omg_pc"
    assert r["source_id"] == "Policy_Coverage_Part.Premium Amount"
    assert r["entity"] == "Policy_Coverage_Part"
    assert r["kind"] == "attribute"
    assert r["type"] == "decimal(15,2)"
    assert r["platform"] == ""
    assert r["subject_area"] == "A3 - Policy"
    assert r["entity_description"] == "Policy Coverage Part is a coverage part on a policy."
    fk = by_key[("policy_coverage_part", "policy_identifier")]
    assert (fk["kind"], fk["target"]) == ("foreign key", "Policy")
    assert by_key[("short_rate", "policy_identifier")]["subject_area"] == "unassigned"
