# SPDX-FileCopyrightText: Copyright (c) 2026 JY-Demo
# SPDX-License-Identifier: Apache-2.0

"""Compare independent outcome labels on a fixed project-specific holdout."""

import argparse
import csv
import json
from collections.abc import Iterable
from pathlib import Path


def _index(
    lines: Iterable[str], project: str, field: str, allowed: set[str]
) -> dict[str, str]:
    reader = csv.reader(lines, strict=True)
    if next(reader, None) != ["project", "case_id", field]:
        raise ValueError(f"expected project,case_id,{field}")
    index = {}
    for row in reader:
        if len(row) != 3:
            raise ValueError("expected three columns")
        scope, key, label = row
        if not project.strip() or scope != project or not key or key.strip() != key:
            raise ValueError("invalid case ID or project mismatch")
        if key in index or label not in allowed:
            raise ValueError(f"duplicate case ID or unknown {field}")
        index[key] = label
    if not index:
        raise ValueError("empty panel")
    return index


def compare(
    panel: Iterable[str],
    baseline: Iterable[str],
    candidate: Iterable[str],
    project: str,
):
    """Compare complete runs only. A refusal here is on an answerable case."""
    groups = _index(panel, project, "group", {"holdout", "control"})
    outcomes = {"correct", "wrong", "refused"}
    old = _index(baseline, project, "outcome", outcomes)
    new = _index(candidate, project, "outcome", outcomes)
    if old.keys() != groups.keys() or new.keys() != groups.keys():
        raise ValueError("each run must cover exactly the pinned cases")

    report = {}
    for group in sorted(set(groups.values())):
        cases = [key for key, value in groups.items() if value == group]
        report[group] = {
            "cases": len(cases),
            "baseline_correct": sum(old[k] == "correct" for k in cases),
            "candidate_correct": sum(new[k] == "correct" for k in cases),
            "gains": sum(old[k] != "correct" and new[k] == "correct" for k in cases),
            "regressions": sum(
                old[k] == "correct" and new[k] != "correct" for k in cases
            ),
            "new_refusals": sum(
                old[k] != "refused" and new[k] == "refused" for k in cases
            ),
            "candidate_refusals": sum(new[k] == "refused" for k in cases),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    for name in ("panel", "baseline", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        with (
            args.panel.open(encoding="utf-8", newline="") as panel,
            args.baseline.open(encoding="utf-8", newline="") as baseline,
            args.candidate.open(encoding="utf-8", newline="") as candidate,
        ):
            result = compare(panel, baseline, candidate, args.project)
    except (OSError, csv.Error, UnicodeError):
        parser.error("cannot read UTF-8 CSV inputs")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
