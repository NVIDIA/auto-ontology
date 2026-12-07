# ABOUTME: Tests for report_values: the per-kind summary of the value-level mapping run.
# ABOUTME: Rows are reconciled mapping.tsv rows (agreement, role, target) for typelists and clause patterns.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import report_values as rv


def row(kind: str, agreement: str, target: str, role: str) -> dict[str, str]:
    return {"kind": kind, "agreement": agreement, "object_label": target, "role": role}


def test_summary_counts_units_mapped_agreement_roles_and_targets() -> None:
    rows = [row("typelist", "agree-target", "Policy.policyStatus", "value-domain"),
            row("typelist", "a-only", "Policy.policyStatus", "value-domain"),
            row("typelist", "agree-none", "", "NONE"),
            row("coverage pattern", "b-only", "Coverage", "instance")]

    s = rv.summary(rows)

    t = s["typelist"]
    assert (t["units"], t["mapped"]) == (3, 2)
    assert t["agreement"]["agree-target"] == 1 and t["agreement"]["agree-none"] == 1 and t["agreement"]["disagree"] == 0
    assert t["roles"] == {"value-domain": 2}
    assert t["targets"] == [("Policy.policyStatus", 2)]
    assert s["coverage pattern"]["targets"] == [("Coverage", 1)]
