# ABOUTME: Tests for eti_to_ddl: Guidewire entity metadata (.eti/.etx) becomes Postgres tables and lineage.
# ABOUTME: Fixtures are small entity files in the shape of ContactManager 10 (entity, subtype, extension).
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eti_to_ddl as et

NS = 'xmlns="http://guidewire.com/datamodel"'
FILES = {
    "config/metadata/entity/ABContact.eti": f"""<?xml version="1.0"?>
<entity {NS} desc="Generic contact (either a person or a company)." entity="ABContact" table="abcontact" type="retireable">
  <implementsEntity name="Validatable"/>
  <column desc="Contact name." name="Name" nullok="true" type="shorttext"/>
  <column desc="Date the contact was verified." name="VerifiedDate" nullok="true" type="datetime"/>
  <typekey desc="Preferred currency." name="PreferredCurrency" nullok="true" typelist="Currency"/>
  <foreignkey columnName="PrimaryAddressID" desc="Primary address." fkentity="ABAddress" name="PrimaryAddress" nullok="true"/>
  <array arrayentity="ABContactAddress" desc="Secondary addresses." name="ContactAddresses"/>
</entity>""",
    "config/metadata/entity/ABPerson.eti": f"""<?xml version="1.0"?>
<subtype {NS} desc="Generic person." entity="ABPerson" supertype="ABContact">
  <column desc="Last name." name="LastName" nullok="false" type="lastname"/>
  <column desc="Number of dependents." name="NumDependents" nullok="true" type="integer"/>
</subtype>""",
    "config/metadata/entity/ABAddress.eti": f"""<?xml version="1.0"?>
<entity {NS} desc="An address." entity="ABAddress" table="abaddress" type="retireable">
  <column desc="City." name="City" nullok="true" type="city"/>
</entity>""",
    "config/metadata/entity/ABSearchCriteria.eti": f"""<?xml version="1.0"?>
<nonPersistentEntity {NS} desc="Search criteria." entity="ABSearchCriteria">
  <column desc="Name." name="Name" nullok="true" type="shorttext"/>
</nonPersistentEntity>""",
    "config/extensions/entity/ABContact.etx": f"""<?xml version="1.0"?>
<extension {NS} entityName="ABContact">
  <column desc="Training extension: loyalty tier." name="LoyaltyTier_Ext" nullok="true" type="shorttext"/>
</extension>""",
}


def write(tmp_path: Path) -> Path:
    for rel, text in FILES.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return tmp_path


def test_entities_merge_subtypes_and_extensions_into_the_supertype_table(tmp_path: Path) -> None:
    tables = et.load(write(tmp_path))

    assert sorted(tables) == ["abaddress", "abcontact"]
    contact = tables["abcontact"]
    assert contact.entity == "ABContact"
    names = [f.name for f in contact.fields]
    assert names == ["Name", "VerifiedDate", "PreferredCurrency", "PrimaryAddress", "LoyaltyTier_Ext", "LastName", "NumDependents"]
    last = next(f for f in contact.fields if f.name == "LastName")
    assert last.owner == "ABPerson" and last.description == "Last name."
    assert next(f for f in contact.fields if f.name == "LoyaltyTier_Ext").extension


def test_fields_become_typed_columns_with_fks_and_typelists(tmp_path: Path) -> None:
    tables = et.load(write(tmp_path))
    f = {x.name: x for x in tables["abcontact"].fields}

    assert (f["VerifiedDate"].column, f["VerifiedDate"].pg_type) == ("verifieddate", "timestamp")
    assert (f["PreferredCurrency"].kind, f["PreferredCurrency"].target, f["PreferredCurrency"].pg_type) == ("type key", "Currency", "varchar(50)")
    assert (f["PrimaryAddress"].kind, f["PrimaryAddress"].column, f["PrimaryAddress"].target) == ("foreign key", "primaryaddressid", "ABAddress")
    assert f["NumDependents"].pg_type == "integer" and f["Name"].pg_type == "text"


def test_sql_and_lineage(tmp_path: Path) -> None:
    tables = et.load(write(tmp_path))

    sql = et.postgres_sql(tables)
    rows = {(r["table"], r["column"]): r for r in et.lineage(tables, "guidewire_ab", {"Currency": ["usd", "eur"]})}

    assert "create table abcontact (\n  id bigint primary key," in sql
    assert "alter table abcontact add foreign key (primaryaddressid) references abaddress (id);" in sql
    assert "comment on column abcontact.lastname is 'Last name.';" in sql
    r = rows[("abcontact", "lastname")]
    assert r["source_id"] == "ABPerson.LastName" and r["entity"] == "ABContact" and r["subject_area"] == "ABContact"
    assert rows[("abcontact", "id")]["kind"] == "key"
    assert rows[("abcontact", "loyaltytier_ext")]["extension"] == "yes"


def test_platform_tables_are_recognised_and_business_tables_kept() -> None:
    for name in ("tabledatadist", "upgradeinstance", "loaderrorrow", "pluginlease", "geocodeworkitem", "standardworkqueue",
                 "messagehistory", "batchprocesslease", "dbperfreport", "maxkey", "tmpsearchcolumns", "frozenset"):
        assert et.platform_table(name), name
    for name in ("abcontact", "address", "bankaccount", "specialistservice", "vendorevaluation", "legalcase", "officialid"):
        assert not et.platform_table(name), name


def test_reserved_words_are_quoted_and_other_names_are_not() -> None:
    assert et.ident("group") == '"group"' and et.ident("user") == '"user"' and et.ident("order") == '"order"'
    assert et.ident("constraint") == '"constraint"' and et.ident("left") == '"left"' and et.ident("both") == '"both"'
    assert et.ident("abcontact") == "abcontact"
