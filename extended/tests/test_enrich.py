# ABOUTME: Tests for enrich: batching of items, parsing of the model reply into the cache shape, and idempotent merging.
# ABOUTME: No live calls; the model is replaced by a function that returns a canned reply.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import enrich


def test_batches_skip_cached_items() -> None:
    items = {"A.x": "A x desc", "A.y": "A y desc", "B.z": "B z desc"}
    cache = {"A.y": {"expanded": "a y", "synonyms": [], "definition": "d"}}
    batches = enrich.batches(items, cache, size=2)
    assert [list(b) for b in batches] == [["A.x", "B.z"]]


def test_parse_reply_keeps_only_known_keys_and_shapes() -> None:
    reply = {"items": [
        {"key": "A.x", "expanded": "account x", "synonyms": ["acct x", "x of account", 3], "definition": "The x."},
        {"key": "nope", "expanded": "ignored"},
        {"key": "B.z", "synonyms": "not a list"},
    ]}
    out = enrich.parse_reply(reply, {"A.x", "B.z"})
    assert out["A.x"] == {"expanded": "account x", "synonyms": ["acct x", "x of account"], "definition": "The x."}
    assert out["B.z"] == {"expanded": "", "synonyms": [], "definition": ""}
    assert "nope" not in out


def test_run_merges_into_cache_file(tmp_path: Path) -> None:
    cache = tmp_path / "c.json"
    cache.write_text(json.dumps({"A.y": {"expanded": "a y", "synonyms": [], "definition": "d"}}))
    calls = []

    def fake(system: str, user: str, purpose: str = "") -> dict:
        calls.append(user)
        return {"items": [{"key": "A.x", "expanded": "ax", "synonyms": ["x"], "definition": "dx"}]}

    done = enrich.run({"A.x": "A x", "A.y": "A y"}, cache, fake, size=10, workers=1)
    assert done == 1 and len(calls) == 1
    saved = json.loads(cache.read_text())
    assert set(saved) == {"A.x", "A.y"} and saved["A.x"]["synonyms"] == ["x"]
