# SPDX-FileCopyrightText: Copyright (c) 2026 JY-Demo
# SPDX-License-Identifier: Apache-2.0

"""Compare paired human reviews with and without trace evidence on one approved panel."""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable

HEADER = ["project", "task_ref", "mode", "disposition", "seconds"]
MODES = ("transcript", "with_trace")
DISPOSITIONS = {"eval_only", "proposal_only", "both", "neither"}
REFERENCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")


def compare_reviews(lines: Iterable[str], project: str) -> dict[str, object]:
    """Require one decision per mode and task. Only aggregate counts leave the panel."""
    if not REFERENCE.fullmatch(project):
        raise ValueError("invalid project reference")
    reader = csv.reader(lines, strict=True)
    if next(reader, None) != HEADER:
        raise ValueError(f"expected header {','.join(HEADER)}")

    decisions: dict[str, dict[str, str]] = {mode: {} for mode in MODES}
    totals = {mode: {"evals": 0, "proposals": 0, "seconds": 0} for mode in MODES}
    for row in reader:
        where = f"line {reader.line_num}"
        if len(row) != len(HEADER):
            raise ValueError(f"{where}: expected five fields")
        scope, task, mode, disposition, seconds = row
        if scope != project or not REFERENCE.fullmatch(task):
            raise ValueError(f"{where}: different project or invalid task reference")
        if mode not in MODES or disposition not in DISPOSITIONS:
            raise ValueError(f"{where}: unknown review mode or disposition")
        if not seconds.isascii() or not seconds.isdecimal():
            raise ValueError(f"{where}: expected nonnegative whole seconds")
        if task in decisions[mode]:
            raise ValueError(f"{where}: repeated task in the same review mode")

        decisions[mode][task] = disposition
        totals[mode]["seconds"] += int(seconds)
        totals[mode]["evals"] += int(disposition in {"eval_only", "both"})
        totals[mode]["proposals"] += int(disposition in {"proposal_only", "both"})

    before, after = decisions["transcript"], decisions["with_trace"]
    if not before or before.keys() != after.keys():
        raise ValueError("both review modes must cover the same nonempty set of tasks")
    transitions = Counter(
        f"{decision}->{after[task]}" for task, decision in before.items()
    )
    return {
        "pairs": len(before),
        "same_disposition": sum(
            decision == after[task] for task, decision in before.items()
        ),
        **totals,
        "transitions": dict(transitions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", required=True, help="Expected project for all CSV rows on stdin"
    )
    args = parser.parse_args()
    try:
        report = compare_reviews(sys.stdin, args.project)
    except (csv.Error, UnicodeError):
        parser.error("invalid CSV")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
