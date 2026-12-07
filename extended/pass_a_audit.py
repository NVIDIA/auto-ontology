# ABOUTME: Audits which mapping runs lost pass-A attribute candidates to the HNSW filter gap: the plain
# ABOUTME: index scan against the fixed iterative scan on the same texts, and the stored candidate pools of value runs.
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env --env-file .env.verum python pass_a_audit.py out/pass-a-audit.json \\
        [--sample 300] source ...

Schema sources: a seeded sample of judged columns is embedded as pass A embeds them and queried twice on :3011 (plain scan,
iterative scan; top KNN_WIDE). Value sources: every unit, plus the count of stored pass-A pools without a retrieved
attribute. The plain-scan counts use today's vector store, which holds more proposals than the store held for runs
before 24 Nov afternoon; for those runs the stored pools are the evidence of what happened.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path


def gap(plain: list[list[str]], fixed: list[list[str]], k: int) -> dict:
    n = len(plain)
    out = {"elements": n, "plain_empty": sum(1 for p in plain if not p), "plain_short": sum(1 for p in plain if len(p) < k),
           "fixed_empty": sum(1 for f in fixed if not f), "fixed_short": sum(1 for f in fixed if len(f) < k)}
    out["plain_empty_rate"] = out["plain_empty"] / n if n else 0.0
    return out


def pools_without_retrieved_attribute(pools: dict[str, list[str]], hints: dict[str, list[str]]) -> int:
    return sum(1 for key, pool in pools.items() if not [c for c in pool if "." in c and c not in hints.get(key, [])])


def _embed(texts: list[str]) -> list[list[float] | None]:
    from dataclasses import replace

    from auto_ontology.utils.embedding import embed_texts, get_embed_params
    from map_values import embed_or_none

    params = replace(get_embed_params(), inference_batch_size=32, nim_http_max_concurrent=8)
    out: list[list[float] | None] = []
    for i in range(0, len(texts), 32):
        out += embed_or_none(texts[i:i + 32], params, embed_texts)
    return out


def _scan(texts: list[str], k: int) -> dict:
    from map_standards import retrieve

    vectors = [v for v in _embed(texts) if v is not None]
    plain = [[c.label for c in hits] for hits in retrieve(vectors, k=k, iterative=False)]
    fixed = [[c.label for c in hits] for hits in retrieve(vectors, k=k)]
    return gap(plain, fixed, k)


def audit_schema(name: str, sample: int, seed: int = 1) -> dict:
    from map_schema import KNN_WIDE, SOURCES, _load, column_text

    tables, _, _, _ = _load(SOURCES[name])
    cols = [(c, t) for t in tables for c in t.columns]
    picked = random.Random(seed).sample(cols, min(sample, len(cols)))
    return {"kind": "schema", "columns": len(cols), "sampled": len(picked),
            "scan_today": _scan([column_text(c, t) for c, t in picked], KNN_WIDE)}


def audit_values(name: str) -> dict:
    from map_values import SOURCES, load_units

    source = SOURCES[name]
    units = load_units(source)
    result = {"kind": "values", "units": len(units), "scan_today": _scan([u.text for u in units], 12)}
    pools_path = source.out / "pass-a" / "values" / "candidates.json"
    if pools_path.exists():
        pools = json.loads(pools_path.read_text())
        result["stored_pools_without_retrieved_attribute"] = pools_without_retrieved_attribute(
            pools, {u.key: u.hints for u in units})
    return result


def main(argv: list[str]) -> None:
    from map_values import SOURCES as VALUE_SOURCES

    out = Path(argv[0])
    sample = int(argv[argv.index("--sample") + 1]) if "--sample" in argv else 300
    names = [a for i, a in enumerate(argv[1:], 1) if not a.startswith("--") and argv[i - 1] != "--sample"]
    result = json.loads(out.read_text()) if out.exists() else {}
    for name in names:
        result[name] = audit_values(name) if name in VALUE_SOURCES else audit_schema(name, sample)
        print(name, json.dumps(result[name]))
        out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
