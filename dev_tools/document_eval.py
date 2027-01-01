# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ask a fixed set of questions with chat's document search off, then on.

What it is for: seeing that document questions are answered and cited once the
search is on, and that questions about the data are answered as well as before.
The checks are exact (a number computed by the reference SQL, a pattern in the
answer, the files cited), so a run needs no judge.

See ``dev_tools/document_questions/README.md`` for how to load the files and
write another set. Usage, from the repo root::

    uv run python -m dev_tools.document_eval
    uv run python -m dev_tools.document_eval --questions my.json --repeat 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

DEFAULT_QUESTIONS = (
    Path(__file__).resolve().parent / "document_questions" / "questions.json"
)
KINDS = ("document", "both", "sql", "none")


def plain(text: str) -> str:
    """*text* with the thousands separators out of its numbers."""
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


def holds_number(text: str, value: float) -> bool:
    """Whether *text* states *value*, whatever its decimals are padded to."""
    found = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])", plain(text))
    return any(abs(float(number) - value) < 0.005 for number in found)


def cited_files(answer: dict[str, Any]) -> set[str]:
    """The files *answer* cites: a label is ``<file>, <place>``."""
    return {
        citation["label"].split(", ", 1)[0]
        for citation in answer.get("document_citations") or []
    }


def failures(
    question: dict[str, Any], answer: dict[str, Any], expected: float | None
) -> list[str]:
    """What is wrong with *answer*; empty when it passes."""
    response = plain(str(answer.get("response") or ""))
    problems = []
    # The rows count too: chat shows them, and the words may leave the number to them.
    stated = f"{response} {answer.get('sql_response_from_db') or ''}"
    if expected is not None and not holds_number(stated, expected):
        problems.append(f"does not state {expected:g}")
    for pattern in question.get("contains", []):
        if not re.search(pattern, response, re.IGNORECASE):
            problems.append(f"lacks /{pattern}/")
    for pattern in question.get("excludes", []):
        if re.search(pattern, response, re.IGNORECASE):
            problems.append(f"has /{pattern}/")
    return problems


def citation_failures(question: dict[str, Any], answer: dict[str, Any]) -> list[str]:
    """What is wrong with what *answer* cites. Checked only with the search on."""
    wanted, got = set(question.get("cites", [])), cited_files(answer)
    problems = [f"does not cite {name}" for name in sorted(wanted - got)]
    if not wanted and got:
        problems.append(f"cites {', '.join(sorted(got))}")
    return problems


def summary(runs: list[dict[str, Any]]) -> str:
    """Passes by kind of question, with the search off and on."""
    passed: Counter[tuple[str, bool]] = Counter()
    asked: Counter[tuple[str, bool]] = Counter()
    seconds: Counter[bool] = Counter()
    for run in runs:
        key = (run["kind"], run["documents"])
        asked[key] += 1
        passed[key] += not run["problems"]
        seconds[run["documents"]] += run["seconds"]
    lines = [f"{'kind':<10}{'off':>8}{'on':>8}"]
    for kind in KINDS:
        if not asked[kind, True]:
            continue
        cells = [f"{passed[kind, on]}/{asked[kind, on]}" for on in (False, True)]
        lines.append(f"{kind:<10}{cells[0]:>8}{cells[1]:>8}")
    means = [
        seconds[on] / max(sum(n for (_, was), n in asked.items() if was == on), 1)
        for on in (False, True)
    ]
    lines.append(f"{'seconds':<10}{means[0]:>8.1f}{means[1]:>8.1f}")
    return "\n".join(lines)


def _run(
    questions: Path, kinds: list[str], repeat: int, workers: int
) -> list[dict[str, Any]]:
    from auto_ontology.connectors.registry import create_connector
    from auto_ontology.documents.search import has_ready_documents
    from auto_ontology.retrieval.text_to_sql.main import get_agent_response

    asked = json.loads(questions.read_text(encoding="utf-8"))
    asked["questions"] = [q for q in asked["questions"] if q["kind"] in kinds]
    if not has_ready_documents():
        sys.exit("No document is ready. Upload the question set's files first.")
    connections = os.environ.get("CONNECTION_STRINGS", "").split(",")
    connectors = [create_connector(c.strip()) for c in connections if c.strip()]
    connector = next(
        (c for c in connectors if c.database_name == asked["database"]), None
    )
    if connector is None:
        sys.exit(f"CONNECTION_STRINGS has no database named {asked['database']!r}.")
    expected = {
        q["id"]: float(connector.execute(q["answer_sql"]).iloc[0, 0])
        for q in asked["questions"]
        if "answer_sql" in q
    }

    def ask(job: tuple[dict[str, Any], bool]) -> dict[str, Any]:
        question, documents = job
        started = time.perf_counter()
        try:
            answer = get_agent_response(
                {
                    "question": question["question"],
                    "connectors": [connector],
                    "target_db": asked["database"],
                    "document": documents,
                }
            )
            problems = failures(question, answer, expected.get(question["id"]))
            if documents:
                problems += citation_failures(question, answer)
        except Exception as error:  # noqa: BLE001 — one failure must not end the run
            answer, problems = {}, [f"failed: {error}"]
        return {
            "id": question["id"],
            "kind": question["kind"],
            "documents": documents,
            "problems": problems,
            "seconds": round(time.perf_counter() - started, 1),
            "response": answer.get("response"),
            "sql": answer.get("sql_code"),
            "cited": [c["label"] for c in answer.get("document_citations") or []],
        }

    jobs = [
        (question, documents)
        for _ in range(repeat)
        for question in asked["questions"]
        for documents in (False, True)
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(ask, jobs))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--kind", nargs="+", choices=KINDS, default=list(KINDS))
    parser.add_argument("--repeat", type=int, default=1, help="Times to ask each.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, help="Write every answer here as JSON.")
    args = parser.parse_args()

    from auto_ontology.env import load_env

    load_env()
    runs = _run(args.questions, args.kind, args.repeat, args.workers)
    if args.out:
        args.out.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    for run in runs:
        if run["problems"]:
            state = "on" if run["documents"] else "off"
            print(f"{run['id']} ({state}): {'; '.join(run['problems'])}")
    print()
    print(summary(runs))


if __name__ == "__main__":
    main()
