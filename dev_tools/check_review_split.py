# SPDX-FileCopyrightText: Copyright (c) 2026 JY-Demo
# SPDX-License-Identifier: Apache-2.0

"""Check a complete, manually grouped review panel before scoring a holdout."""

import argparse
import csv
import json
import re
import sys
from collections.abc import Iterable

HEADER = ["project", "task_ref", "family_ref", "split"]
REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")


def check_split(lines: Iterable[str], project: str) -> dict[str, dict[str, int]]:
    """Reject overlaps in either direction and count each task only once."""
    if not REF.fullmatch(project):
        raise ValueError("invalid project reference")
    reader = csv.reader(lines, strict=True)
    if next(reader, None) != HEADER:
        raise ValueError(f"expected header {','.join(HEADER)}")

    tasks: set[str] = set()
    families: dict[str, str] = {}
    counts = {"regression": 0, "holdout": 0}
    for row in reader:
        where = f"line {reader.line_num}"
        if len(row) != len(HEADER):
            raise ValueError(f"{where}: expected four fields")
        scope, task, family, split = row
        if scope != project:
            raise ValueError(f"{where}: different project")
        if not REF.fullmatch(task) or not REF.fullmatch(family):
            raise ValueError(f"{where}: invalid reference")
        if split not in counts:
            raise ValueError(f"{where}: invalid split")
        if task in tasks:
            raise ValueError(f"{where}: repeated task")
        if families.setdefault(family, split) != split:
            raise ValueError(f"{where}: family crosses splits")
        tasks.add(task)
        counts[split] += 1

    if not all(counts.values()):
        raise ValueError("both regression and holdout tasks are required")
    return {
        split: {"tasks": count, "families": sum(s == split for s in families.values())}
        for split, count in counts.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", required=True, help="Expected project for all CSV rows on stdin"
    )
    args = parser.parse_args()
    try:
        result = check_split(sys.stdin, args.project)
    except (csv.Error, UnicodeError):
        parser.error("invalid CSV")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
