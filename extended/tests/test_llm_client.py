# ABOUTME: Tests for llm_client's pure parts: JSON extraction from a model reply, retry decisions, usage accounting.
# ABOUTME: The live OpenRouter call is probed only when OPENROUTER_API_KEY is set.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import llm_client as lc


def test_extract_json_handles_fences_and_prose() -> None:
    assert lc.extract_json('Sure:\n```json\n{"a": 1}\n```\nDone.') == {"a": 1}
    assert lc.extract_json('[{"k": "x"}]') == [{"k": "x"}]
    assert lc.extract_json("no json here") is None


def test_retry_only_on_transient_status() -> None:
    assert lc.should_retry(429) and lc.should_retry(503) and lc.should_retry(500)
    assert not lc.should_retry(400) and not lc.should_retry(401) and not lc.should_retry(200)


def test_backoff_grows_and_is_capped() -> None:
    waits = [lc.backoff(i) for i in range(6)]
    assert waits == sorted(waits) and waits[-1] <= 60 and waits[0] >= 1


def test_usage_log_accumulates(tmp_path: Path) -> None:
    log = lc.UsageLog(tmp_path / "usage.jsonl")
    log.add("m", {"prompt_tokens": 100, "completion_tokens": 20}, "stage2", 1.5)
    log.add("m", {"prompt_tokens": 50, "completion_tokens": 10}, "stage2", 0.5)
    assert log.totals() == {"calls": 2, "prompt_tokens": 150, "completion_tokens": 30}
    assert (tmp_path / "usage.jsonl").read_text().count("\n") == 2


@pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="needs OPENROUTER_API_KEY")
def test_live_json_reply() -> None:
    client = lc.Client(usage=lc.UsageLog(Path("/dev/null")))
    out = client.json("Reply with JSON only.", 'Return {"ok": true, "n": 2}', purpose="test")
    assert out == {"ok": True, "n": 2}
