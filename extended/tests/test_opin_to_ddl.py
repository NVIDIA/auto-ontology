# ABOUTME: Tests for opin_to_ddl: Open Insurance Brasil spec selection, code tables from enums, and Portuguese-to-English translation.
# ABOUTME: Runs the conversion on small YAML specs in a temp folder; the translation client is a recorded stand-in for the LLM.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import opin_to_ddl as op

SPEC = """
openapi: 3.0.0
components:
  schemas:
    ResponseAutoList:
      type: object
      properties:
        data: {type: array, items: {type: string}}
    AutoProduct:
      type: array
      items:
        type: object
        description: Produto de seguro
        properties:
          name: {type: string, description: Nome do produto}
          segment: {type: string, enum: [AUTO, MOTO], description: Segmento}
          flag: {type: string, enum: [ONLY]}
"""


def write_specs(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "auto.yaml").write_text(SPEC)
    (folder / "other.yaml").write_text(SPEC.replace("AutoProduct", "OtherProduct").replace("[AUTO, MOTO]", "[MOTO, AUTO]"))


def test_spec_names_cover_products_insurance_and_customers_only() -> None:
    names = op.spec_names()

    assert len(names) == 31 + 13 + 1 and len(set(names)) == len(names)
    assert "customers" in names and "insurance-auto" in names and "auto-insurance" in names
    for skipped in ("insurance-aviation", "insurance-nautical", "insurance-nuclear", "insurance-petroleum", "quote-auto",
                    "consents", "resources", "ingestion", "discovery", "webhook", "notifications", "admin_metrics", "person-rc2"):
        assert skipped not in names


def test_code_tables_keep_two_to_sixty_values_and_name_the_columns_using_them() -> None:
    sets = {("AUTO", "MOTO"): [("opin_a", "segment"), ("opin_b", "segment")], ("ONLY",): [("opin_a", "flag")],
            tuple(str(i) for i in range(61)): [("opin_a", "big")], ("X", "Y", "Z"): [("opin_c", "kind")]}
    tables = op.code_tables(sets, "opin")

    assert [t["table"] for t in tables] == ["opin_codes_1", "opin_codes_2"]
    first = tables[0]
    assert first["name"] == "codes_1" and first["used_by"] == ["opin_a.segment", "opin_b.segment"]
    assert [c["code"] for c in first["codes"]] == ["AUTO", "MOTO"]
    assert set(first["codes"][0]) == {"code", "name", "description", "priority", "retired"}
    assert "opin_a.segment, opin_b.segment" in first["description"]


def test_columns_using_a_code_table_become_type_keys_targeting_it() -> None:
    rows = [{"table": "opin_a", "column": "segment", "kind": "attribute", "target": ""},
            {"table": "opin_a", "column": "name", "kind": "attribute", "target": ""}]
    tables = [{"name": "codes_1", "used_by": ["opin_a.segment"]}]

    op.apply_codes(rows, tables)

    assert (rows[0]["kind"], rows[0]["target"]) == ("type key", "codes_1")
    assert (rows[1]["kind"], rows[1]["target"]) == ("attribute", "")


class Recorder:
    def __init__(self) -> None:
        self.batches: list[dict] = []

    def json(self, system: str, user: str, purpose: str = "") -> dict:
        batch = json.loads(user)
        self.batches.append(batch)
        return {k: f"EN:{v}" for k, v in batch.items()}


def test_translate_batches_of_forty_and_resumes_from_the_cache(tmp_path: Path) -> None:
    cache = tmp_path / "translations.json"
    texts = [f"texto {i}" for i in range(85)] + ["texto 0", ""]
    client = Recorder()

    done = op.translate(texts, client, cache)

    assert sorted(len(b) for b in client.batches) == [5, 40, 40]
    assert done["texto 7"] == "EN:texto 7" and "" not in done
    assert json.loads(cache.read_text()) == done
    again = Recorder()
    assert op.translate(texts + ["texto novo"], again, cache)["texto novo"] == "EN:texto novo"
    assert [len(b) for b in again.batches] == [1]


def test_conversion_writes_sql_lineage_and_code_tables(tmp_path: Path) -> None:
    write_specs(tmp_path / "specs")
    out = tmp_path / "out"

    op.main(tmp_path / "specs", out, None, names=["auto", "other"])

    sql = (out / "opin.sql").read_text()
    assert "create table opin_auto_product (" in sql and "opin_response" not in sql
    rows = list(csv.DictReader(open(out / "columns.csv", encoding="utf-8")))
    assert list(rows[0])[:3] == ["database", "table", "column"] and "description_pt" not in rows[0]
    segment = next(r for r in rows if r["table"] == "opin_auto_product" and r["column"] == "segment")
    assert (segment["database"], segment["kind"], segment["target"], segment["subject_area"]) == ("opin", "type key", "codes_1", "auto")
    flag = next(r for r in rows if r["column"] == "flag")
    assert flag["kind"] == "attribute"
    tables = json.loads((out / "typelists.json").read_text())
    assert len(tables) == 1 and tables[0]["used_by"] == ["opin_auto_product.segment", "opin_other_product.segment"]


def test_translation_replaces_descriptions_and_keeps_the_portuguese(tmp_path: Path) -> None:
    write_specs(tmp_path / "specs")
    out = tmp_path / "out"

    op.main(tmp_path / "specs", out, Recorder(), names=["auto"])

    rows = list(csv.DictReader(open(out / "columns.csv", encoding="utf-8")))
    assert list(rows[0])[-1] == "description_pt"
    name = next(r for r in rows if r["column"] == "name")
    assert (name["description"], name["description_pt"], name["entity_description"]) == (
        "EN:Nome do produto", "Nome do produto", "EN:Produto de seguro")
    assert (out / "translations.json").exists()
