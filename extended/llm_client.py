# ABOUTME: Small OpenRouter chat client for the mapping pipeline: JSON replies, retries with backoff, parallel calls,
# ABOUTME: and a usage log. The model defaults to DeepSeek flash; the key comes from OPENROUTER_API_KEY.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

import requests

DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1017"
URL = "https://openrouter.ai/api/v1/chat/completions"
# A local env file with OPENROUTER_API_KEY=... (never committed); OPENROUTER_ENV_FILE overrides the path.
KEY_FILE = Path(os.environ.get("OPENROUTER_ENV_FILE", Path(__file__).parent / ".env.openrouter"))


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key and KEY_FILE.exists():
        for line in KEY_FILE.read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise EnvironmentError("OPENROUTER_API_KEY is not set")
    return key


def extract_json(text: str) -> Any:
    """The first JSON object or array in a reply, with or without a code fence."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = m.group(1) if m else text
    start = min([i for i in (body.find("{"), body.find("[")) if i >= 0], default=-1)
    if start < 0:
        return None
    for end in range(len(body), start, -1):
        try:
            return json.loads(body[start:end])
        except json.JSONDecodeError:
            continue
    return None


def should_retry(status: int) -> bool:
    return status == 429 or status >= 500


def backoff(attempt: int) -> float:
    return min(60.0, 1.5 * (2 ** attempt))


class UsageLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def add(self, model: str, usage: dict, purpose: str, seconds: float) -> None:
        row = {"model": model, "purpose": purpose, "seconds": round(seconds, 2),
               "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0)}
        with self._lock:
            self._totals["calls"] += 1
            self._totals["prompt_tokens"] += row["prompt_tokens"]
            self._totals["completion_tokens"] += row["completion_tokens"]
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

    def totals(self) -> dict[str, int]:
        return dict(self._totals)


class Client:
    def __init__(self, model: str | None = None, usage: UsageLog | None = None, temperature: float = 0.0,
                 max_tokens: int = 24000, timeout: int = 300) -> None:
        self.model = model or os.environ.get("JUDGE_MODEL", DEFAULT_MODEL)
        self.usage = usage or UsageLog(Path("out/llm-usage.jsonl"))
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self._key = api_key()

    def chat(self, system: str, user: str, purpose: str = "", json_mode: bool = True, attempts: int = 6) -> str:
        body = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "reasoning": {"enabled": False},  # hidden reasoning counts against max_tokens and truncates long replies
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        last = ""
        for attempt in range(attempts):
            t0 = time.time()
            try:
                r = requests.post(URL, json=body, timeout=self.timeout,
                                  headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
            except requests.RequestException as exc:
                last = str(exc)
                time.sleep(backoff(attempt))
                continue
            if r.status_code == 200:
                data = r.json()
                self.usage.add(self.model, data.get("usage", {}), purpose, time.time() - t0)
                choice = data["choices"][0]
                if choice.get("finish_reason") == "length":
                    last = "reply truncated (finish_reason=length)"
                    raise RuntimeError(last)
                return choice["message"]["content"]
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if not should_retry(r.status_code):
                raise RuntimeError(last)
            time.sleep(backoff(attempt))
        raise RuntimeError(f"gave up after {attempts} attempts: {last}")

    def json(self, system: str, user: str, purpose: str = "") -> Any:
        """A parsed JSON reply; one more call when the first reply is not JSON."""
        for _ in range(2):
            out = extract_json(self.chat(system, user, purpose))
            if out is not None:
                return out
        raise RuntimeError("model did not return JSON")

    def map(self, fn: Callable[[Any], Any], items: Iterable[Any], workers: int = 8) -> list[Any]:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, items))
