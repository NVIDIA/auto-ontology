# ABOUTME: Tests for openapi_to_ddl: Guidewire Cloud API OpenAPI schemas become Postgres tables and lineage.
# ABOUTME: The fixture mirrors the real ClaimCenter 202603 shapes (packaging, references, typekeys, money, variants).
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import openapi_to_ddl as oa

REF = "#/components/schemas/"
SCHEMAS = {
    "Claim": {"description": "An insurance claim", "properties": {
        "claimNumber": {"type": "string", "title": "Claim number", "description": "The claim number"},
        "lossDate": {"type": "string", "format": "date-time", "description": "When the loss happened (Since 1.2.0)"},
        "lossCause": {"description": "Cause of loss", "x-gw-typelist": "LossCause", "allOf": [{"$ref": REF + "TypeKeyReference"}]},
        "mainContact": {"description": "The main contact", "x-gw-reference-schema": "ClaimContact",
                        "allOf": [{"$ref": REF + "SimpleReference"}]},
        "totalIncurred": {"description": "Total incurred", "allOf": [{"$ref": REF + "MonetaryAmount"}]},
        "lossLocation": {"description": "Where it happened", "allOf": [{"$ref": REF + "Address"}]},
        "flags": {"type": "array", "items": {"$ref": REF + "TypeKeyReference"}, "description": "Flags"},
        "exposures": {"type": "array", "items": {"$ref": REF + "Exposure"}, "description": "Exposures"},
        "id": {"type": "string", "description": "The unique identifier"},
        "arson": {"type": "boolean", "description": "Arson involved"},
        "reserveLines": {"type": "integer", "description": "Count"},
    }},
    "ClaimData": {"properties": {"attributes": {"allOf": [{"$ref": REF + "Claim"}]}, "checksum": {"type": "string"}}},
    "ClaimRequestInclusions": {"properties": {"Exposure": {"type": "array"}}},
    "AdminInclusions": {"properties": {"User": {"type": "array"}}},
    "ClaimList": {"properties": {"data": {"type": "array"}, "count": {"type": "integer"}, "links": {}}},
    "Exposure": {"description": "An exposure", "properties": {"coverage": {"type": "string", "description": "Coverage"}}},
    "Address": {"description": "A postal address", "discriminator": {"mapping": {"US": REF + "Address_US"}}},
    "Address_US": {"properties": {"city": {"type": "string", "description": "City"}, "state": {
        "x-gw-typelist": "State", "allOf": [{"$ref": REF + "TypeKeyReference"}], "description": "State"}}},
    "Address_Group1": {"properties": {"city": {"type": "string", "description": "City"},
                                      "postalCode": {"type": "string", "description": "Postal code"}}},
    "ClaimContact": {"description": "A contact on the claim", "discriminator": {"mapping": {}}},
    "ClaimContact_Person": {"properties": {"firstName": {"type": "string", "description": "First name"}}},
    "TypeKeyReference": {"properties": {"code": {"type": "string"}, "name": {"type": "string"}}},
    "SimpleReference": {"properties": {"id": {"type": "string"}, "displayName": {"type": "string"}}},
    "MonetaryAmount": {"properties": {"amount": {"type": "string"}, "currency": {"type": "string"}}},
}


def test_business_entities_drop_packaging_and_value_types_and_fold_variants() -> None:
    entities = oa.business_entities({"Claim": SCHEMAS}, SCHEMAS)

    assert sorted(entities) == ["Address", "Claim", "ClaimContact", "Exposure"]
    assert set(entities["Address"].properties) == {"city", "state", "postalCode"}
    assert list(entities["ClaimContact"].properties) == ["firstName"]
    assert entities["Claim"].api == "Claim"


def test_columns_turn_references_typekeys_and_money_into_typed_columns() -> None:
    entities = oa.business_entities({"Claim": SCHEMAS}, SCHEMAS)

    cols = {c.name: c for c in oa.columns(entities["Claim"], entities)}

    assert cols["id"].kind == "key" and cols["id"].type == "varchar(64)"
    assert (cols["claim_number"].type, cols["claim_number"].kind) == ("text", "attribute")
    assert cols["claim_number"].description == "Claim number. The claim number"
    assert cols["loss_date"].type == "timestamp" and cols["loss_date"].description == "When the loss happened"
    assert (cols["loss_cause"].kind, cols["loss_cause"].target, cols["loss_cause"].type) == ("type key", "LossCause", "varchar(50)")
    assert (cols["main_contact_id"].kind, cols["main_contact_id"].target) == ("foreign key", "ClaimContact")
    assert cols["total_incurred_amount"].type == "numeric" and cols["total_incurred_currency"].type == "varchar(3)"
    assert (cols["loss_location_id"].kind, cols["loss_location_id"].target) == ("foreign key", "Address")
    assert cols["flags"].type == "text[]"
    assert "exposures" not in cols
    assert cols["arson"].type == "boolean" and cols["reserve_lines"].type == "bigint"


def test_postgres_sql_names_tables_with_the_product_prefix_and_adds_foreign_keys_to_known_tables() -> None:
    entities = oa.business_entities({"Claim": SCHEMAS}, SCHEMAS)

    sql = oa.postgres_sql(entities, "cc")

    assert "create table cc_claim (\n  id varchar(64) primary key," in sql
    assert "comment on table cc_claim is 'An insurance claim';" in sql
    assert "alter table cc_claim add foreign key (main_contact_id) references cc_claimcontact (id);" in sql
    assert "alter table cc_claim add foreign key (loss_location_id) references cc_address (id);" in sql


def test_lineage_rows_carry_api_as_subject_area_and_entity_property_as_source_id() -> None:
    entities = oa.business_entities({"Claim": SCHEMAS}, SCHEMAS)

    rows = {(r["table"], r["column"]): r for r in oa.lineage(entities, "guidewire_cc", "cc")}

    r = rows[("cc_claim", "loss_cause")]
    assert r["source_id"] == "Claim.lossCause"
    assert r["subject_area"] == "Claim API"
    assert r["entity_description"] == "An insurance claim"
    assert rows[("cc_claim", "id")]["platform"] == ""
