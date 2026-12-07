# ABOUTME: Converts the Open Insurance Brasil API specs (phase 1 products, phase 2 customers and insurance data) to a schema.
# ABOUTME: Enum value sets become code tables; --translate adds English descriptions beside the Portuguese ones.
# SPDX-License-Identifier: Apache-2.0
"""Usage: python opin_to_ddl.py <spec dir> [--translate] [--model <openrouter model>]

Reads the OpenAPI YAML files named in SPEC_NAMES from <spec dir> (docs/specs/current of
github.com/br-openinsurance/areadesenvolvedor), converts them with openapi_models_to_ddl and writes
out/opin/opin.sql, columns.csv and typelists.json. Every distinct enum value set of 2 to 60 values becomes a code
table opin_codes_<n>; the columns using it are type keys targeting it. With --translate, the Portuguese descriptions
are translated to English through llm_client (batches of 40, cached in out/opin/translations.json) and the
Portuguese is kept in column description_pt.
"""

from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

import openapi_models_to_ddl as om

DATABASE = "opin"
PREFIX = "opin"
BATCH = 40
MIN_CODES, MAX_CODES = 2, 60

PRODUCTS = (
    "assistance-general-assets", "auto-extended-warranty", "auto-insurance", "business", "capitalization-title",
    "condominium", "cyber-risk", "directors-officers-liability", "domestic-credit", "engineering",
    "environmental-liability", "equipment-breakdown", "errors-omissions-liability", "export-credit", "extended-warranty",
    "financial-risk", "general-liability", "global-banking", "home-insurance", "housing", "life-pension", "lost-profit",
    "named-operational-risks", "pension-plan", "person", "private-guarantee", "public-guarantee", "rent-guarantee",
    "rural", "stop-loss", "transport",
)
INSURANCE = (
    "insurance-acceptance-and-branches-abroad", "insurance-auto", "insurance-capitalization-title",
    "insurance-financial-assistance", "insurance-financial-risk", "insurance-housing", "insurance-life-pension",
    "insurance-patrimonial", "insurance-pension-plan", "insurance-person", "insurance-responsibility", "insurance-rural",
    "insurance-transport",
)
SPEC_NAMES = PRODUCTS + INSURANCE + ("customers",)

TRANSLATE_RULES = """You translate Brazilian Portuguese insurance API documentation into English.
The user message is a JSON object mapping ids to Portuguese texts. Answer with a JSON object with the same ids mapping
to the English translations. Keep technical tokens unchanged: enum values in capitals, identifiers, field names, the
word "Values:" lists, abbreviations such as SUSEP, CPF, CNPJ, PGBL, VGBL. Use standard insurance terminology."""


def spec_names() -> list[str]:
    return list(SPEC_NAMES)


def load_apis(spec_dir: Path, names: list[str]) -> dict[str, dict[str, dict]]:
    """API name (the file stem) -> its component schemas, read from YAML through JSON."""
    return {n: om.schemas_of(json.loads(json.dumps(yaml.safe_load((spec_dir / f"{n}.yaml").read_text(encoding="utf-8")),
                                                   default=str))) for n in names}


def code_tables(sets: dict[tuple[str, ...], list[tuple[str, str]]], prefix: str) -> list[dict]:
    """One typelists.json entry per enum value set with 2 to 60 values, numbered in order of first use."""
    out = []
    for values, users in sets.items():
        if not MIN_CODES <= len(values) <= MAX_CODES:
            continue
        name = f"codes_{len(out) + 1}"
        used_by = [f"{t}.{c}" for t, c in users]
        out.append({"name": name, "description": f"Enum values used by columns {', '.join(used_by)}.",
                    "codes": [{"code": v, "name": v, "description": "", "priority": i, "retired": False}
                              for i, v in enumerate(values, 1)],
                    "table": f"{prefix}_{name}", "used_by": used_by})
    return out


def apply_codes(rows: list[dict[str, str]], tables: list[dict]) -> None:
    """Columns that use a code table become type keys targeting it."""
    target = {u: t["name"] for t in tables for u in t["used_by"]}
    for r in rows:
        name = target.get(f"{r['table']}.{r['column']}")
        if name:
            r["kind"], r["target"] = "type key", name


def translate(texts: list[str], client, cache_path: Path) -> dict[str, str]:
    """English for every non-empty text; texts already in the cache are not sent again."""
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = sorted({t for t in texts if t and t not in cache})
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]

    def ask(batch: list[str]) -> dict[str, str]:
        reply = client.json(TRANSLATE_RULES, json.dumps({str(i): t for i, t in enumerate(batch)}, ensure_ascii=False),
                            "opin translation")
        return {t: reply[str(i)] for i, t in enumerate(batch) if isinstance(reply.get(str(i)), str)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        for done in pool.map(ask, batches):
            cache.update(done)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    missing = [t for t in todo if t not in cache]
    if missing:
        raise RuntimeError(f"{len(missing)} texts were not translated; run again to resume")
    return cache


def main(spec_dir: Path, out_dir: Path, client, names: list[str] = SPEC_NAMES) -> None:
    apis = load_apis(spec_dir, list(names))
    es = om.entities(apis)
    tables = [om.table_name(e, PREFIX) for e in es]
    assert len(tables) == len(set(tables)), "table name collision"
    rows = om.lineage(es, apis, DATABASE, PREFIX)
    code_sets = code_tables(om.enums(es, apis, PREFIX), PREFIX)
    apply_codes(rows, code_sets)
    header = list(rows[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    if client:
        english = translate([r[f] for r in rows for f in ("description", "entity_description")], client,
                            out_dir / "translations.json")
        header.append("description_pt")
        for r in rows:
            r["description_pt"] = r["description"]
            r["description"], r["entity_description"] = (english.get(r[f], "") for f in ("description", "entity_description"))
    (out_dir / f"{DATABASE}.sql").write_text(om.postgres_sql(es, apis, PREFIX))
    with open(out_dir / "columns.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, header)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "typelists.json").write_text(json.dumps(code_sets, indent=1, ensure_ascii=False))
    print(f"{len(apis)} specs -> {len(es)} tables, {len(rows)} columns, {len(code_sets)} code tables")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else None
    if model:
        args.remove(model)
    llm = None
    if "--translate" in sys.argv:
        from llm_client import Client, UsageLog

        llm = Client(model, UsageLog(Path("out/opin/llm-usage.jsonl")))
    Path("out/opin").mkdir(parents=True, exist_ok=True)
    main(Path(args[0]), Path("out/opin"), llm)
