# ABOUTME: Tests for standards_to_ddl — WCIO/IAIABC element dictionaries modelled as Postgres record-layout tables.
# ABOUTME: Covers format-to-type mapping, column naming, table grouping, and that the real dictionaries load.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import standards_to_ddl as sd

FRAMEWORK = Path(os.environ.get("MAPPING_FRAMEWORK", "/nonexistent"))


@pytest.mark.parametrize(
    ("fmt", "pg"),
    [
        ("8 DATE", "date"),
        ("DATE", "date"),
        ("2 N", "numeric"),
        ("10 AN", "text"),
        ("30 A/N", "text"),
        ("1 A", "text"),
        ("$W9", "numeric(18,2)"),
        ("$T11", "numeric(18,2)"),
        ("$9.2", "numeric(18,2)"),
        ("5.3 F", "numeric"),
        ("%3.1", "numeric"),
        ("4.2", "numeric"),
        ("HHMM", "text"),
        ("", "text"),
    ],
)
def test_formats_map_to_postgres_types(fmt: str, pg: str) -> None:
    assert sd.postgres_type(fmt) == pg


def test_column_names_are_snake_case_and_unique_within_a_table() -> None:
    assert sd.column_name("ACCIDENT DATE") == "accident_date"
    assert sd.column_name("Employer's FEIN") == "employers_fein"
    assert sd.column_name("Date of Injury (DOI)") == "date_of_injury_doi"
    assert sd.column_name("2nd Report Date") == "c_2nd_report_date"
    assert sd.unique_names(["a", "b", "a", "a"]) == ["a", "b", "a_2", "a_3"]


def test_wcio_elements_go_to_every_product_that_uses_them() -> None:
    rows = [
        {
            "den": "1001",
            "name": "ACCIDENT DATE",
            "definition": "The date of the injury",
            "products": "WCCDCI;WCSTAT",
            "product_format": "WCSTAT(6 DATE), WCCDCI(8 DATE)",
        },
        {
            "den": "9",
            "name": "ODD ONE",
            "definition": "No product",
            "products": "",
            "product_format": "",
        },
    ]

    tables = sd.wcio_tables(rows)

    assert sorted(tables) == ["general", "wccdci", "wcstat"]
    accident = tables["wcstat"].columns[0]
    assert (accident.name, accident.type, accident.source_id) == (
        "accident_date",
        "date",
        "1001",
    )
    assert accident.comment == "The date of the injury"
    assert tables["general"].columns[0].source_id == "9"


def test_iaiabc_elements_split_into_froi_and_sroi_by_report() -> None:
    rows = [
        {
            "dn": "DN0031",
            "name": "Date of Injury",
            "format": "DATE",
            "on_report": "Both",
            "record_type": "148",
        },
        {
            "dn": "DN0080",
            "name": "Benefit Type Code",
            "format": "3 A/N",
            "on_report": "SROI",
            "record_type": "R22",
        },
        {
            "dn": "DN0015",
            "name": "Agency Claim Number",
            "format": "25 A/N",
            "on_report": "FROI",
            "record_type": "148",
        },
    ]

    tables = sd.iaiabc_tables(rows)

    assert [c.name for c in tables["froi"].columns] == [
        "date_of_injury",
        "agency_claim_number",
    ]
    assert [c.name for c in tables["sroi"].columns] == [
        "date_of_injury",
        "benefit_type_code",
    ]
    assert tables["sroi"].columns[1].source_id == "DN0080"


def test_ddl_creates_commented_tables_and_records_each_column_source() -> None:
    tables = sd.wcio_tables(
        [
            {
                "den": "1001",
                "name": "ACCIDENT DATE",
                "definition": "It's the date",
                "products": "WCSTAT",
                "product_format": "WCSTAT(6 DATE)",
            }
        ]
    )

    ddl = sd.postgres_ddl("wcio", tables)

    assert 'CREATE SCHEMA IF NOT EXISTS "wcio";' in ddl
    assert 'CREATE TABLE "wcio"."wcstat" (\n  "accident_date" date\n);' in ddl
    assert 'COMMENT ON TABLE "wcio"."wcstat" IS' in ddl
    assert (
        'COMMENT ON COLUMN "wcio"."wcstat"."accident_date" IS \'It\'\'s the date\';'
        in ddl
    )


@pytest.fixture(scope="module")
def real_tables():
    if not FRAMEWORK.exists():
        pytest.skip("mapping-framework not present")
    return sd.load(FRAMEWORK)


def test_real_dictionaries_cover_every_element(real_tables) -> None:
    wcio, iaiabc = real_tables
    assert len({c.source_id for t in wcio.values() for c in t.columns}) == 1012
    assert len({c.source_id for t in iaiabc.values() for c in t.columns}) == 255
    assert sorted(iaiabc) == ["froi", "sroi"]
    assert len(wcio) == 12


def test_real_ddl_loads_into_postgres(real_tables) -> None:
    psycopg = pytest.importorskip("psycopg")
    if not os.environ.get("POSTGRES_PASSWORD"):
        pytest.skip("POSTGRES_PASSWORD not set")
    server = f"postgresql://postgres:{os.environ['POSTGRES_PASSWORD']}@localhost:5432"
    name = "standards_ddl_test"
    with psycopg.connect(f"{server}/postgres", autocommit=True) as admin:
        admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.execute(f'CREATE DATABASE "{name}"')
    try:
        with psycopg.connect(f"{server}/{name}", autocommit=True) as conn:
            wcio, iaiabc = real_tables
            conn.execute(sd.postgres_ddl("wcio", wcio))
            conn.execute(sd.postgres_ddl("iaiabc", iaiabc))
            count = conn.execute(
                "select count(*) from information_schema.tables where table_schema in ('wcio','iaiabc')"
            ).fetchone()[0]
        assert count == 14
    finally:
        with psycopg.connect(f"{server}/postgres", autocommit=True) as admin:
            admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_long_names_fit_postgres_identifiers_and_stay_unique() -> None:
    """Postgres truncates identifiers to 63 bytes silently; truncate ourselves so lineage stays exact."""
    long_a = "EMPLOYER LIABILITY LIMIT AMOUNT FEDERAL BODILY INJURY BY ACCIDENT AMOUNT"
    long_b = "EMPLOYER LIABILITY LIMIT AMOUNT FEDERAL BODILY INJURY BY ACCIDENT TOTAL"
    rows = [
        {
            "den": str(i),
            "name": n,
            "definition": "",
            "products": "WCPOLS",
            "product_format": "WCPOLS(9 N)",
        }
        for i, n in enumerate([long_a, long_b])
    ]

    names = [c.name for c in sd.wcio_tables(rows)["wcpols"].columns]

    assert all(len(n) <= 63 for n in names)
    assert len(set(names)) == 2
