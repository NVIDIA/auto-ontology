# SPDX-FileCopyrightText: Copyright (c) 2026 JY-Demo
# SPDX-License-Identifier: Apache-2.0

"""Paired outcomes with independent controls."""

import json
import sys

import pytest

from dev_tools.compare_holdout_outcomes import compare, main

PANEL = ["project,case_id,group", "p,a,holdout", "p,b,holdout", "p,c,control"]
BEFORE = ["project,case_id,outcome", "p,a,wrong", "p,b,correct", "p,c,correct"]
AFTER = [BEFORE[0], "p,c,refused", "p,b,wrong", "p,a,correct"]


def test_unchanged_total_does_not_hide_turnover_or_control_regression():
    result = compare(PANEL, BEFORE, AFTER, "p")
    assert result["holdout"] == {
        "cases": 2,
        "baseline_correct": 1,
        "candidate_correct": 1,
        "gains": 1,
        "regressions": 1,
        "new_refusals": 0,
        "candidate_refusals": 0,
    }
    assert result["control"]["new_refusals"] == result["control"]["regressions"] == 1


def test_existing_refusal_is_not_new():
    holdout = compare(PANEL, AFTER, AFTER, "p")
    assert holdout["control"]["new_refusals"] == 0
    assert holdout["control"]["candidate_refusals"] == 1


@pytest.mark.parametrize(
    "run",
    [
        [],
        BEFORE[:1],
        BEFORE[:-1],
        BEFORE + ["p,d,correct"],
        BEFORE + [BEFORE[1]],
        BEFORE[:-1] + ["q,c,correct"],
        BEFORE[:-1] + ["p,c,missing"],
        BEFORE[:-1] + ["p, c,wrong"],
        BEFORE[:-1] + ["p,c"],
    ],
)
def test_runs_must_cover_the_pinned_panel(run):
    with pytest.raises(ValueError):
        compare(PANEL, BEFORE, run, "p")


def test_panel_cannot_repeat_a_case_across_groups():
    with pytest.raises(ValueError):
        compare(PANEL + ["p,c,holdout"], BEFORE, AFTER, "p")


def test_cli_outputs_only_aggregates(monkeypatch, tmp_path, capsys):
    paths = []
    for i, rows in enumerate((PANEL, BEFORE, AFTER)):
        path = tmp_path / f"{i}.csv"
        path.write_text("\n".join(rows).replace(",c,", ",private,"), encoding="utf-8")
        paths.append(str(path))
    monkeypatch.setattr(sys, "argv", ["compare", "--project", "p", *paths])
    main()
    output = capsys.readouterr().out
    assert "private" not in output
    assert json.loads(output) == compare(PANEL, BEFORE, AFTER, "p")
