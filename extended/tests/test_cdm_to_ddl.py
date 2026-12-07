# ABOUTME: Tests for cdm_to_ddl: Microsoft CDM Property and Casualty entity files become Postgres tables, code tables and lineage.
# ABOUTME: Fixtures copy the real shapes: listLookup option sets, simple and polymorphic entity references, Dynamics system columns.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cdm_to_ddl as cdm

HEADER = ("database,table,column,source_id,source_name,entity,type,kind,target,platform,extension,description,"
          "entity_description,subject_area")


def option_type(values: list[list[str]]) -> dict:
    return {"dataTypeReference": "listLookup", "appliedTraits": [{"traitReference": "does.haveDefault", "arguments": [
        {"entityReference": {"entityShape": "listLookupValues", "constantValues": values}}]}]}


def member(name: str, data_type: object, purpose: object = "hasA", **extra: object) -> dict:
    return {"name": name, "displayName": name.title(), "description": f"{name} description", "isNullable": True,
            "purpose": purpose, "dataType": data_type, **extra}


def entity_doc(name: str, members: list[dict], description: str = "") -> dict:
    return {"definitions": [{"entityName": name, "description": description or f"{name} entity", "hasAttributes": [
        {"attributeGroupReference": {"attributeGroupName": "attributesAddedAtThisScope", "members": members}}]}]}


STATUS = option_type([["en", "Active", "0", "1"], ["en", "Inactive", "1", "2"]])
STATUS_CODE = option_type([["en", "Active", "1", "0", "1"], ["en", "Inactive", "2", "1", "2"]])
TIER = option_type([["en", "High", "104800000", "1"], ["en", "Medium", "104800001", "2"]])

POLICY = entity_doc("Policy", [
    member("policyId", "entityId", "identifiedBy"),
    member("name", "string", maximumLength=100),
    member("note", "string"),
    member("createdOn", "dateTime"),
    member("statecode", STATUS, "representsStateWith"),
    member("statuscode", STATUS_CODE, {"purposeReference": "representsCorrelatedStatusWith"}),
    member("tier", TIER),
    member("premium", "currency"),
    member("premium_Base", "currency"),
    member("rate", "decimal"),
    member("quantity", "integer"),
    member("effective", "date"),
    member("active", "boolean"),
    member("importSequenceNumber", "integer"),
    member("group", "string", maximumLength=20),
    member("parentpolicy", "entityId", entity={"source": "Policy"}),
    member("insurer", "entityId", entity={"source": "Insurer"}),
    member("owner", "entityId", isPolymorphicSource=True, entity={"source": {"entityReference": {
        "entityName": "PolicyOwnerOptions", "hasAttributes": [
            {"name": "accountOption", "entity": {"source": "Account"}},
            {"name": "userOption", "entity": {"source": "User"}}]}}}),
], "A contract of insurance")
INSURER = entity_doc("Insurer", [member("insurerId", "entityId", "identifiedBy"), member("name", "string")])
DOCS = [POLICY, INSURER]


@pytest.fixture
def es() -> dict[str, cdm.Entity]:
    return {e.name: e for e in map(cdm.parse, DOCS)}


def cols(es: dict[str, cdm.Entity], entity: str = "Policy") -> dict[str, cdm.Col]:
    return {c.source: c for c in cdm.columns(es[entity], es)}


@pytest.mark.parametrize("attr,pg", [
    ("name", "varchar(100)"), ("note", "varchar(255)"), ("createdOn", "timestamptz"), ("premium", "numeric(19,4)"),
    ("rate", "numeric"), ("quantity", "integer"), ("effective", "date"), ("active", "boolean"), ("policyId", "uuid"),
    ("tier", "integer"), ("statecode", "smallint"), ("statuscode", "smallint"), ("parentpolicy", "uuid"),
    ("owner", "uuid"),
])
def test_types_follow_the_cdm_data_type(es, attr, pg) -> None:
    assert cols(es)[attr].type == pg


def test_an_unknown_data_type_is_an_error() -> None:
    with pytest.raises(ValueError, match="geography"):
        cdm.pg_type(member("where", "geography"))


def test_identified_by_is_the_primary_key_and_references_become_foreign_keys(es) -> None:
    sql = cdm.postgres_sql(es)
    assert "create table cdm_policy (\n  policy_id uuid primary key," in sql
    assert "alter table cdm_policy add foreign key (insurer) references cdm_insurer (insurer_id);" in sql
    assert "alter table cdm_policy add foreign key (parentpolicy) references cdm_policy (policy_id);" in sql
    assert cols(es)["insurer"].kind == "foreign key" and cols(es)["insurer"].target == "Insurer"
    assert cols(es)["policyId"].kind == "key"


def test_polymorphic_references_stay_plain_uuid_columns_that_list_their_targets(es) -> None:
    owner = cols(es)["owner"]
    assert (owner.type, owner.kind, owner.target) == ("uuid", "attribute", "")
    assert owner.description.endswith("Polymorphic reference to one of: Account, User.")
    sql = cdm.postgres_sql(es)
    assert "foreign key (owner)" not in sql
    assert "comment on column cdm_policy.owner is 'owner description Polymorphic reference to one of: Account, User.';" in sql


def test_descriptions_become_table_and_column_comments_and_reserved_words_are_quoted(es) -> None:
    sql = cdm.postgres_sql(es)
    assert "comment on table cdm_policy is 'A contract of insurance';" in sql
    assert "comment on column cdm_policy.name is 'name description';" in sql
    assert '  "group" varchar(20),' in sql
    assert 'comment on column cdm_policy."group" is' in sql


def test_option_sets_get_a_code_table_and_a_type_key_column(es) -> None:
    tier = cols(es)["tier"]
    assert (tier.kind, tier.target) == ("type key", "cdm_policy_tier_codes")
    assert cdm.comment(tier).endswith("Values: 104800000 = High; 104800001 = Medium.")
    sql = cdm.postgres_sql(es)
    assert "create table cdm_policy_tier_codes (\n  code integer primary key,\n  label text\n);" in sql
    assert "insert into cdm_policy_tier_codes (code, label) values\n(104800000, 'High'),\n(104800001, 'Medium');" in sql
    assert "alter table cdm_policy add foreign key (tier) references cdm_policy_tier_codes (code);" in sql


def test_state_and_status_codes_have_no_code_table(es) -> None:
    sql = cdm.postgres_sql(es)
    assert "cdm_policy_statecode_codes" not in sql and "cdm_policy_statuscode_codes" not in sql
    assert "  statecode smallint," in sql
    assert [t["table"] for t in cdm.typelists(es)] == ["cdm_policy_tier_codes"]


def test_system_columns_and_currency_twins_are_flagged_as_platform(es) -> None:
    rows = {r["source_id"]: r for r in cdm.lineage(es, "cdm_pc")}
    for attr in ("createdOn", "statecode", "statuscode", "importSequenceNumber", "premium_Base"):
        assert (rows[f"Policy.{attr}"]["kind"], rows[f"Policy.{attr}"]["platform"]) == ("system", "yes"), attr
    for attr in ("policyId", "name", "premium", "tier", "insurer"):
        assert rows[f"Policy.{attr}"]["platform"] == "", attr


def test_lineage_rows_carry_source_names_descriptions_and_subject_area(es) -> None:
    rows = cdm.lineage(es, "cdm_pc")
    assert list(rows[0]) == HEADER.split(",")
    r = next(r for r in rows if r["source_id"] == "Policy.parentpolicy")
    assert r == {"database": "cdm_pc", "table": "cdm_policy", "column": "parentpolicy", "source_id": "Policy.parentpolicy",
                 "source_name": "Parentpolicy", "entity": "Policy", "type": "uuid", "kind": "foreign key", "target": "Policy",
                 "platform": "", "extension": "", "description": "parentpolicy description",
                 "entity_description": "A contract of insurance", "subject_area": "Policy"}
    assert {r["subject_area"] for r in rows if r["entity"] == "Insurer"} == {"Party"}
    assert len(rows) == 18 + 2


def test_typelists_have_the_typelist_shape_with_string_codes(es) -> None:
    assert cdm.typelists(es) == [{
        "name": "Policy_tier", "description": "tier description",
        "codes": [{"code": "104800000", "name": "High", "description": "High", "priority": 1, "retired": False},
                  {"code": "104800001", "name": "Medium", "description": "Medium", "priority": 2, "retired": False}],
        "table": "cdm_policy_tier_codes", "used_by": ["cdm_policy.tier"]}]


@pytest.mark.parametrize("entity,area", [
    ("Policy", "Policy"), ("PolicyAgent", "Policy"), ("LOB", "Policy"), ("PolicyProductLOB", "Policy"), ("Document", "Policy"),
    ("Coverage", "Coverage"), ("CoverageLOB", "Coverage"), ("CauseOfLossCatalog", "Coverage"),
    ("ExclusionInclusion", "Coverage"), ("TermDocumentPolicyPart", "Coverage"),
    ("Claim", "Claim"), ("ClaimRevision", "Claim"), ("InsuredAssetClaim", "Claim"), ("Payment", "Claim"),
    ("InsuredAutoAsset", "Asset"), ("AssetDetail", "Asset"), ("LOBAssetDetailCatalog", "Asset"),
    ("Account", "Party"), ("Agent", "Party"), ("Insurer", "Party"), ("ProfessionalLicense", "Party"),
    ("Country", "Reference"), ("StateProvince", "Reference"), ("DetailType", "Reference"),
])
def test_subject_area_comes_from_the_entity_name(entity, area) -> None:
    assert cdm.subject_area(entity) == area


def test_load_reads_the_entities_the_manifest_lists(tmp_path: Path) -> None:
    for name, doc in (("Policy", POLICY), ("Insurer", INSURER), ("Unlisted", entity_doc("Unlisted", []))):
        (tmp_path / f"{name}.cdm.json").write_text(json.dumps(doc))
    (tmp_path / "Model.manifest.cdm.json").write_text(json.dumps({"entities": [
        {"type": "LocalEntity", "entityName": n, "entityPath": f"{n}.cdm.json/{n}"} for n in ("Policy", "Insurer")]}))
    assert list(cdm.load(tmp_path)) == ["Policy", "Insurer"]


def test_main_writes_sql_lineage_and_typelists(tmp_path: Path) -> None:
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    for name, doc in (("Policy", POLICY), ("Insurer", INSURER)):
        (src / f"{name}.cdm.json").write_text(json.dumps(doc))
    (src / "Model.manifest.cdm.json").write_text(json.dumps({"entities": [
        {"entityName": n, "entityPath": f"{n}.cdm.json/{n}"} for n in ("Policy", "Insurer")]}))
    cdm.main("cdm_pc", out, src)
    assert "create table cdm_insurer" in (out / "cdm_pc.sql").read_text()
    assert (out / "columns.csv").read_text().splitlines()[0] == HEADER
    assert len(list(csv.DictReader(open(out / "columns.csv")))) == 20
    assert json.loads((out / "typelists.json").read_text())[0]["table"] == "cdm_policy_tier_codes"
