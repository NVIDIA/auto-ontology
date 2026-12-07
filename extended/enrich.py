# ABOUTME: Enriches retrieval text once and caches it: expanded name, synonyms and a one-line definition for every Verum
# ABOUTME: term and attribute (out/verum-enriched.json) and for every source table and column (out/<source>/columns-enriched.json).
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env python enrich.py verum
    uv run --project .. --env-file .env python enrich.py <source>

The cache is only read by map_schema's retrieval. Nothing here writes to :3011. Re-running skips cached keys.
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Callable

SYSTEM = """You expand insurance data-model names so that a lexical search can find the same concept under other words.
For each item give: "expanded" (the name written out in plain words, abbreviations expanded, camelCase split),
"synonyms" (2 to 4 other names the same concept has in insurance systems and standards such as ACORD, Guidewire,
Solvency II; short noun phrases), "definition" (one sentence, at most 25 words, what the value means).
Use the description given; do not invent facts beyond it. Answer with JSON only:
{"items": [{"key": "<key exactly as given>", "expanded": "...", "synonyms": ["...", "..."], "definition": "..."}]}"""


def batches(items: dict[str, str], cache: dict[str, dict], size: int) -> list[list[str]]:
    todo = [k for k in items if k not in cache]
    return [todo[i:i + size] for i in range(0, len(todo), size)]


def parse_reply(reply: dict, wanted: set[str]) -> dict[str, dict]:
    out = {}
    for it in reply.get("items", []) or []:
        key = it.get("key")
        if key not in wanted:
            continue
        syn = it.get("synonyms")
        out[key] = {
            "expanded": str(it.get("expanded", "") or ""),
            "synonyms": [s for s in syn if isinstance(s, str)] if isinstance(syn, list) else [],
            "definition": str(it.get("definition", "") or ""),
        }
    return out


def run(items: dict[str, str], cache_path: Path, ask: Callable[..., dict], size: int = 40, workers: int = 8) -> int:
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    lock = threading.Lock()
    done = 0

    def one(keys: list[str]) -> int:
        nonlocal done
        user = "\n".join(f"key={k}\n{items[k][:400]}" for k in keys)
        try:
            got = parse_reply(ask(SYSTEM, user, purpose="enrich"), set(keys))
        except Exception as exc:  # noqa: BLE001 - keep going; the batch can be re-run
            print(f"  ! batch {keys[0]}: {exc}")
            return 0
        with lock:
            cache.update(got)
            done += len(got)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False))
        return len(got)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, batches(items, cache, size)))
    return done


def verum_items() -> dict[str, str]:
    from map_schema import verum_targets

    terms, attrs = verum_targets()
    items = {name: f"Verum term {name}: {desc[:300]}" for name, desc in terms.items()}
    items.update({a.label: f"Verum attribute {a.attribute} of term {a.term}: {a.description[:300]}" for a in attrs})
    return items


def source_items(name: str) -> dict[str, str]:
    import csv

    from map_schema import SOURCES, load_tables

    source = SOURCES[name]
    with open(source.out / "columns.csv", encoding="utf-8") as fh:
        tables = load_tables(list(csv.DictReader(fh)), source.codes())
    items = {t.name: f"{source.label} table {t.entity}: {t.description[:300]}" for t in tables}
    for t in tables:
        for c in t.columns:
            items[c.key] = f"{source.label} column {c.field} ({c.kind}, {c.type}) of {t.entity}: {c.description[:300]}"
    return items


def main(target: str) -> None:
    from llm_client import Client, UsageLog

    client = Client(usage=UsageLog(Path("out/llm-usage.jsonl")))
    if target == "verum":
        items, path = verum_items(), Path("out/verum-enriched.json")
    else:
        from map_schema import SOURCES

        items, path = source_items(target), SOURCES[target].out / "columns-enriched.json"
    n = run(items, path, client.json, size=25)
    cached = len(json.loads(path.read_text())) if path.exists() else 0
    print(f"{target}: {len(items)} items, {n} enriched now, {cached} cached; usage {client.usage.totals()}")


if __name__ == "__main__":
    main(sys.argv[1])
