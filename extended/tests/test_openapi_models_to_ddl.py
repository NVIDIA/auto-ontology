# ABOUTME: Tests for openapi_models_to_ddl: plain OpenAPI/Swagger model schemas (InsuranceNow, Socotra, BriteCore) as tables.
# ABOUTME: Fixtures copy each vendor's naming: Response/Request/Data variants, _2 copies, -def models, operation payloads.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import openapi_models_to_ddl as om

R = "#/components/schemas/"
SCHEMAS = {
    "PolicyResponse": {"type": "object", "description": "A policy", "properties": {
        "locator": {"type": "string", "format": "ulid", "description": "Policy locator"},
        "startTime": {"type": "string", "format": "date-time"},
        "currency": {"type": "string", "enum": ["USD", "EUR"]},
        "account": {"$ref": R + "AccountData"},
        "billing": {"type": "object", "properties": {"level": {"type": "string"}, "planName": {"type": "string"}}},
        "contacts": {"type": "array", "items": {"$ref": R + "ContactRef"}},
        "tags": {"type": "array", "items": {"type": "string"}},
    }},
    "PolicyRequest": {"type": "object", "properties": {"productName": {"type": "string", "description": "Product"}}},
    "AccountData": {"type": "object", "properties": {"name": {"type": "string"}, "amount": {"type": "number"}}},
    "ContactRef": {"type": "object", "properties": {"role": {"$ref": R + "Role"}}},
    "Role": {"type": "string", "enum": ["insured", "payer"], "description": "Contact role"},
    "Attribute_2": {"type": "object", "properties": {"code": {"type": "string"}}},
    "Attribute": {"type": "object", "properties": {"name": {"type": "string"}}},
    "ListPageResponsePolicy": {"type": "object", "properties": {"items": {"type": "array"}}},
    "ErrorResponse": {"type": "object", "properties": {"message": {"type": "string"}}},
    "ClaimSearchCriteria": {"type": "object", "properties": {"claimNumber": {"type": "string"}}},
    "request-cancel_claim": {"type": "object", "properties": {"reason": {"type": "string"}}},
    "phone-def": {"type": "object", "properties": {"phone": {"type": "string"}, "is_preferred": {"type": "boolean"}}},
    "APIClaimListItem": {"type": "object", "properties": {"currentOwner": {"type": "string"}}},
    "AccountUpdateReplace": {"type": "object", "properties": {"region": {"type": "string"}}},
    "AccountCreate": {"type": "object", "properties": {"name": {"type": "string"}}},
    "Application_Line": {"type": "object", "properties": {"lineCd": {"type": "string"}}},
    "PolicyStatusEvents": {"type": "object", "properties": {"status": {"type": "string"}}},
    "AccountMigrationIdMappings": {"type": "object", "properties": {"x": {"type": "string"}}},
    "DTOPhone": {"type": "object", "properties": {"extension": {"type": "string"}}},
    "Timestamp": {"type": "object", "properties": {"": {"type": "string"}, "@value": {"type": "string"}}},
    "ClaimSerializer": {"type": "object", "properties": {"id": {"type": "integer"}, "claim_number": {"type": "string"}}},
}


def entities():
    return om.entities({"Core API": SCHEMAS})


def test_variants_fold_into_one_entity_and_plumbing_is_dropped() -> None:
    es = entities()

    assert sorted(es) == ["Account", "Attribute", "Claim", "Contact", "Line", "Phone", "Policy", "Timestamp"]
    assert "extension" in dict(es["Phone"].props)
    ts = [c.name for c in om.columns(es["Timestamp"], es, {"Core API": SCHEMAS})]
    assert ts == ["id", "value"]
    assert "currentOwner" in dict(es["Claim"].props) and "region" in dict(es["Account"].props)
    assert [p for p, _ in es["Policy"].props][:3] == ["locator", "startTime", "currency"]
    assert "productName" in dict(es["Policy"].props)
    assert sorted(dict(es["Attribute"].props)) == ["code", "name"]
    assert es["Policy"].api == "Core API" and es["Policy"].description == "A policy"


def test_columns_types_enums_flattening_and_references() -> None:
    es = entities()
    cols = {c.name: c for c in om.columns(es["Policy"], es, {"Core API": SCHEMAS})}

    assert (cols["id"].kind, cols["id"].type) == ("key", "bigint")
    assert cols["start_time"].type == "timestamp"
    assert cols["currency"].description == "Values: USD, EUR."
    assert (cols["account_id"].kind, cols["account_id"].target) == ("foreign key", "Account")
    assert cols["billing_plan_name"].type == "text" and "billing_level" in cols
    assert cols["tags"].type == "text[]"
    assert "contacts" not in cols and "contacts_id" not in cols
    contact = {c.name: c for c in om.columns(es["Contact"], es, {"Core API": SCHEMAS})}
    assert contact["role"].description == "Contact role Values: insured, payer."


def test_own_id_is_the_key_and_sql_has_foreign_keys() -> None:
    es = entities()
    claim = {c.name: c for c in om.columns(es["Claim"], es, {"Core API": SCHEMAS})}

    assert (claim["id"].kind, claim["id"].type) == ("key", "bigint")
    sql = om.postgres_sql(es, {"Core API": SCHEMAS}, "brc")
    assert "create table brc_policy (\n  id bigint primary key," in sql
    assert "alter table brc_policy add foreign key (account_id) references brc_account (id);" in sql
    rows = om.lineage(es, {"Core API": SCHEMAS}, "britecore", "brc")
    r = next(r for r in rows if r["table"] == "brc_policy" and r["column"] == "currency")
    assert (r["source_id"], r["subject_area"], r["entity"]) == ("Policy.currency", "Core API", "Policy")


def test_array_wrapped_definition_is_unwrapped_to_its_items() -> None:
    schemas = {
        "AutoCompany": {"type": "array", "items": {"type": "object", "description": "A company", "properties": {
            "name": {"type": "string"}, "cnpj": {"type": "string"}}}},
        "Tags": {"type": "array", "items": {"type": "string"}},
    }
    es = om.entities({"Auto": schemas})

    assert sorted(es) == ["AutoCompany"]
    assert sorted(dict(es["AutoCompany"].props)) == ["cnpj", "name"]
    assert es["AutoCompany"].description == "A company"


def test_envelope_and_error_schemas_are_plumbing() -> None:
    props = {"x": {"type": "string"}}
    names = ["ResponseAutoList", "Links", "Meta", "XV", "XFapiInteractionId", "HeaderXV", "200Success", "404NotFound",
             "ErrorDetail", "ResponseError", "Metrics", "LinksOwner", "Company"]
    es = om.entities({"Auto": {n: {"type": "object", "properties": props} for n in names}})

    assert sorted(es) == ["Company", "LinksOwner", "Metrics"]


def test_enum_values_are_collected_per_distinct_set() -> None:
    schemas = dict(SCHEMAS, Other={"type": "object", "properties": {
        "money": {"type": "string", "enum": ["EUR", "USD"]}, "kind": {"type": "integer", "enum": [1, 2, 3]},
        "side": {"$ref": R + "Role"}}})
    apis = {"Core API": schemas}
    es = om.entities(apis)
    cols = {c.name: c for c in om.columns(es["Policy"], es, apis)}

    assert cols["currency"].enum == ("USD", "EUR") and cols["tags"].enum == ()
    sets = om.enums(es, apis, "brc")
    assert sets[("EUR", "USD")] == [("brc_policy", "currency"), ("brc_other", "money")]
    assert sets[("1", "2", "3")] == [("brc_other", "kind")]
    assert ("brc_contact", "role") in sets[("insured", "payer")] and ("brc_other", "side") in sets[("insured", "payer")]
