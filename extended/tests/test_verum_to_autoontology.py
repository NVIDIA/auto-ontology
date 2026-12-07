# ABOUTME: Tests for verum_to_autoontology — Iceberg DDL parsing, Postgres DDL emission, Ossie flattening.
# ABOUTME: Integration tests run the real incubator files through the Apache converter and a scratch Postgres.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import verum_to_autoontology as v

INCUBATOR = Path(os.environ.get("VERUM_INCUBATOR", "/nonexistent")) / "projections"

ICEBERG = """
CREATE NAMESPACE IF NOT EXISTS master;

CREATE TABLE IF NOT EXISTS master.customer (
  -- dq: dq-not-null
  customerId STRING NOT NULL COMMENT 'Platform-assigned id. It''s immutable.',
  premium DECIMAL(18, 2) COMMENT 'Annual premium',
  jurisdiction ARRAY<STRING> NOT NULL COMMENT 'Applicable jurisdictions',
  bornOn DATE,
  updatedAt TIMESTAMP COMMENT 'Last change'
)
USING iceberg
PARTITIONED BY (customerId)
COMMENT 'A natural person or legal entity.'
TBLPROPERTIES (
  'format-version' = '2'
);

CREATE TABLE IF NOT EXISTS transactional.policy (
  policyId STRING NOT NULL,
  customerId STRING COMMENT 'Holder',
  isActive BOOLEAN,
  seq INT,
  big LONG
)
USING iceberg;
"""

OSSIE = {
    "version": "0.1.1",
    "semantic_model": [
        {
            "name": "verum",
            "description": "Verum ontology",
            "datasets": [
                {
                    "name": "Customer",
                    "source": "master.customer",
                    "description": "A customer",
                    "primary_key": ["customerId"],
                    "ai_context": {"synonyms": ["client"]},
                    "fields": [
                        {
                            "name": "customerId",
                            "expression": {
                                "dialects": [
                                    {
                                        "dialect": "ANSI_SQL",
                                        "expression": "{customerId}",
                                    }
                                ]
                            },
                            "description": "id",
                        }
                    ],
                },
                {
                    "name": "Policy",
                    "source": "transactional.policy",
                    "description": "A policy",
                    "primary_key": ["policyId"],
                    "fields": [
                        {
                            "name": "customerId",
                            "expression": {
                                "dialects": [
                                    {
                                        "dialect": "ANSI_SQL",
                                        "expression": "{customerId}",
                                    }
                                ]
                            },
                            "description": "holder",
                        }
                    ],
                },
            ],
            "relationships": [
                {
                    "name": "HOLDS",
                    "from": "Policy",
                    "to": "Customer",
                    "from_columns": ["customerId"],
                    "to_columns": ["customerId"],
                },
                {
                    "name": "ODD",
                    "from": "Customer",
                    "to": "Policy",
                    "from_columns": ["customerId"],
                    "to_columns": ["customerId"],
                },
            ],
        }
    ],
}


def test_iceberg_tables_columns_types_and_comments_are_parsed() -> None:
    tables = v.parse_iceberg_ddl(ICEBERG)

    assert list(tables) == [("master", "customer"), ("transactional", "policy")]
    customer = tables[("master", "customer")]
    assert customer.comment == "A natural person or legal entity."
    assert [c.name for c in customer.columns] == [
        "customerId",
        "premium",
        "jurisdiction",
        "bornOn",
        "updatedAt",
    ]
    first = customer.columns[0]
    assert (first.type, first.not_null, first.comment) == (
        "STRING",
        True,
        "Platform-assigned id. It's immutable.",
    )
    assert customer.columns[1].type == "DECIMAL(18, 2)"
    assert customer.columns[2].type == "ARRAY<STRING>"
    assert customer.columns[3].comment is None


@pytest.mark.parametrize(
    ("iceberg", "postgres"),
    [
        ("STRING", "text"),
        ("DECIMAL(18, 2)", "numeric(18,2)"),
        ("ARRAY<STRING>", "text[]"),
        ("DATE", "date"),
        ("TIMESTAMP", "timestamptz"),
        ("TIMESTAMPTZ", "timestamptz"),
        ("BOOLEAN", "boolean"),
        ("INT", "integer"),
        ("INTEGER", "integer"),
        ("LONG", "bigint"),
    ],
)
def test_iceberg_types_map_to_postgres(iceberg: str, postgres: str) -> None:
    assert v.postgres_type(iceberg) == postgres


def test_unknown_iceberg_type_is_refused() -> None:
    with pytest.raises(ValueError, match="GEOMETRY"):
        v.postgres_type("GEOMETRY")


def test_ossie_is_flattened_to_version_0_2_with_physical_lowercase_bindings() -> None:
    flat = v.flat_ossie(OSSIE, database="verum_ontology")

    assert flat["version"] == "0.2.0.dev0"
    assert flat["name"] == "verum"
    assert "semantic_model" not in flat
    customer = flat["datasets"][0]
    assert customer["source"] == "verum_ontology.master.customer"
    assert customer["primary_key"] == ["customerid"]
    assert (
        customer["fields"][0]["expression"]["dialects"][0]["expression"] == "customerid"
    )
    assert customer["ai_context"] == {"synonyms": ["client"]}
    holds = flat["relationships"][0]
    assert (holds["from_columns"], holds["to_columns"]) == (
        ["customerid"],
        ["customerid"],
    )


def test_postgres_ddl_has_schemas_tables_keys_comments_and_only_valid_foreign_keys() -> (
    None
):
    tables = v.parse_iceberg_ddl(ICEBERG)
    flat = v.flat_ossie(OSSIE, database="verum_ontology")

    ddl = v.postgres_ddl(tables, flat)

    assert 'CREATE SCHEMA IF NOT EXISTS "master";' in ddl
    assert 'CREATE TABLE "master"."customer" (' in ddl
    assert '"customerid" text NOT NULL' in ddl
    assert '"premium" numeric(18,2)' in ddl
    assert 'PRIMARY KEY ("customerid")' in ddl
    assert (
        'COMMENT ON TABLE "master"."customer" IS \'A natural person or legal entity.\';'
        in ddl
    )
    assert (
        'COMMENT ON COLUMN "master"."customer"."customerid" IS \'Platform-assigned id. It\'\'s immutable.\';'
        in ddl
    )
    # HOLDS points at Customer's primary key, so it becomes a real foreign key.
    assert (
        'ALTER TABLE "transactional"."policy" ADD FOREIGN KEY ("customerid") '
        'REFERENCES "master"."customer" ("customerid");'
    ) in ddl
    # ODD points at a non-key column of Policy, which Postgres cannot enforce.
    assert 'REFERENCES "transactional"."policy"' not in ddl


@pytest.fixture(scope="module")
def real_inputs() -> tuple[dict, dict]:
    if not INCUBATOR.exists():
        pytest.skip("incubator checkout not present")
    tables = {}
    for name in ("primary_insurance.sql", "reinsurance.sql"):
        tables.update(v.parse_iceberg_ddl((INCUBATOR / "iceberg" / name).read_text()))
    ossie = yaml.safe_load(
        (INCUBATOR / "ossie" / "verum-semantic-model.json").read_text()
    )
    return tables, v.flat_ossie(ossie, database="verum_ontology")


def test_real_ontology_is_accepted_by_the_apache_converter(real_inputs) -> None:
    converter = pytest.importorskip("ossie_nvidia_auto_ontology")
    tables, flat = real_inputs

    native = yaml.safe_load(
        converter.convert_ossie_to_auto_ontology(yaml.safe_dump(flat, sort_keys=False))
    )

    assert len(tables) == len(flat["datasets"]) == 504
    assert len(native["semantic_layer"]["terms"]) == 504
    assert (
        len(native["data_layer"]["foreign_keys"]) == len(flat["relationships"]) == 1418
    )


def test_real_ddl_loads_into_postgres(real_inputs) -> None:
    psycopg = pytest.importorskip("psycopg")
    if not os.environ.get("POSTGRES_PASSWORD"):
        pytest.skip("POSTGRES_PASSWORD not set")
    server = f"postgresql://postgres:{os.environ['POSTGRES_PASSWORD']}@localhost:5432"
    name = "verum_ddl_test"
    with psycopg.connect(f"{server}/postgres", autocommit=True) as admin:
        admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.execute(f'CREATE DATABASE "{name}"')
    try:
        with psycopg.connect(f"{server}/{name}", autocommit=True) as conn:
            conn.execute(v.postgres_ddl(*real_inputs))
            count = conn.execute(
                "select count(*) from information_schema.tables where table_schema not in ('pg_catalog','information_schema')"
            ).fetchone()[0]
        assert count == 504
    finally:
        with psycopg.connect(f"{server}/postgres", autocommit=True) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_lowercase_iceberg_types_are_parsed_and_normalised() -> None:
    ddl = "CREATE TABLE IF NOT EXISTS master.x (\n  amount decimal(18,2) NOT NULL COMMENT 'EUR',\n  note string\n)\nUSING iceberg;\n"

    columns = v.parse_iceberg_ddl(ddl)[("master", "x")].columns

    assert [(c.name, c.type) for c in columns] == [
        ("amount", "DECIMAL(18,2)"),
        ("note", "STRING"),
    ]
