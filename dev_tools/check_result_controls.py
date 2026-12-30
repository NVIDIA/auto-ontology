# SPDX-FileCopyrightText: Copyright (c) 2026 JY-Demo
# SPDX-License-Identifier: Apache-2.0

"""Check reviewer-supplied result examples without executing SQL or emitting rows.

Run python -m dev_tools.check_result_controls < controls.json. Each entry in
accepted is one complete legal result, including all tied rows if required.
Each rejected example must differ from every accepted result. For example:

{"accepted": [[["a"], ["a"]], [["b"], ["b"]]], "rejected": [[["a"]]]}

Rows are unordered; column order, scalar types and multiplicity matter. Use
only approved, synthetic or redacted examples. This exact comparator does not
support numeric tolerance, ranking or database-specific coercions.
"""

import json
import math
import sys
from collections import Counter


def _fields(items):
    values = dict(items)
    if len(values) != len(items):
        raise ValueError("duplicate field")
    return values


def check_controls(panel: dict) -> dict[str, int]:
    """Flag negative controls that would pass a bag or set comparison."""
    if not isinstance(panel, dict) or set(panel) != {"accepted", "rejected"}:
        raise ValueError("expected accepted and rejected result lists")
    if not all(isinstance(v, list) and v for v in panel.values()):
        raise ValueError("each list needs at least one result")

    width = None

    def signature(rows):
        nonlocal width
        if not isinstance(rows, list):
            raise ValueError("each result must be an array of rows")
        counts = Counter()
        for row in rows:
            if not isinstance(row, list) or not row:
                raise ValueError("expected nonempty row arrays")
            if width is None:
                width = len(row)
            if len(row) != width:
                raise ValueError("inconsistent column count")
            for value in row:
                if type(value) not in (str, int, float, bool, type(None)) or (
                    isinstance(value, float) and not math.isfinite(value)
                ):
                    raise ValueError("expected finite JSON scalars")
            counts[tuple((type(value), value) for value in row)] += 1
        return counts

    legal = [signature(rows) for rows in panel["accepted"]]
    conflicts = set_only = 0
    for rows in panel["rejected"]:
        actual = signature(rows)
        if actual in legal:
            conflicts += 1
        elif any(actual.keys() == answer.keys() for answer in legal):
            set_only += 1
    return {
        "accepted_examples": len(legal),
        "negative_controls": len(panel["rejected"]),
        "contradictions": conflicts,
        "set_only_false_positives": set_only,
    }


def main() -> int:
    try:
        result = check_controls(json.load(sys.stdin, object_pairs_hook=_fields))
    except (ValueError, RecursionError):
        print(
            "Invalid control panel. Check the example in the module docstring.",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["contradictions"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
