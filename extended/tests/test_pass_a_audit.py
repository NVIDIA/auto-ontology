# ABOUTME: Tests for pass_a_audit: counting the elements whose pass-A attribute retrieval came back empty or short
# ABOUTME: with the plain index scan, against the fixed (iterative) scan, and the stored pools of value runs.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pass_a_audit as pa


def test_gap_counts_empty_and_short_results_of_each_scan() -> None:
    plain = [[], ["A.x"], ["A.x", "B.y"]]
    fixed = [["C.z", "D.w"], ["A.x", "E.v"], ["A.x", "B.y"]]

    assert pa.gap(plain, fixed, k=2) == {"elements": 3, "plain_empty": 1, "plain_short": 2, "fixed_empty": 0,
                                         "fixed_short": 0, "plain_empty_rate": 1 / 3}


def test_stored_value_pools_without_any_attribute_are_counted() -> None:
    pools = {"u1": ["Term", "Other"], "u2": ["Term.attr", "Term"], "u3": ["Hint.attr", "Term"]}
    hints = {"u3": ["Hint.attr"]}

    assert pa.pools_without_retrieved_attribute(pools, hints) == 2
