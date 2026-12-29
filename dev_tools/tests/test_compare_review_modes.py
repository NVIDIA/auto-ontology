# SPDX-FileCopyrightText: Copyright (c) 2026 JY-Demo
# SPDX-License-Identifier: Apache-2.0

"""Synthetic comparisons of two reviews of the same panel."""

import csv
import io
import json
import sys

import pytest

from dev_tools.compare_review_modes import compare_reviews, main

HEADER = "project,task_ref,mode,disposition,seconds"
TRANSCRIPT = "books,case-1,transcript,eval_only,25"
TRACE = "books,case-1,with_trace,both,15"


def test_matches_by_task_and_counts_both_without_double_counting_pairs() -> None:
    rows = [
        TRANSCRIPT,
        "books,case-2,with_trace,proposal_only,30",
        "books,case-3,transcript,neither,14",
        "books,case-2,transcript,both,10",
        TRACE,
        "books,case-3,with_trace,neither,10",
    ]
    expected = {
        "pairs": 3,
        "same_disposition": 1,
        "transcript": {"evals": 2, "proposals": 1, "seconds": 49},
        "with_trace": {"evals": 1, "proposals": 2, "seconds": 55},
        "transitions": {
            "eval_only->both": 1,
            "both->proposal_only": 1,
            "neither->neither": 1,
        },
    }
    assert compare_reviews([HEADER, *rows], "books") == expected
    assert compare_reviews([HEADER, *reversed(rows)], "books") == expected


def test_equal_totals_can_mask_opposite_changes() -> None:
    result = compare_reviews(
        [
            HEADER,
            TRANSCRIPT,
            "books,case-1,with_trace,neither,25",
            "books,case-2,transcript,neither,25",
            "books,case-2,with_trace,eval_only,25",
        ],
        "books",
    )
    assert result["transcript"] == result["with_trace"]
    assert result["same_disposition"] == 0
    assert result["transitions"] == {"eval_only->neither": 1, "neither->eval_only": 1}


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [HEADER],
        ["unexpected,header", TRANSCRIPT, TRACE],
        [HEADER, TRANSCRIPT],
        [HEADER, TRACE],
        [HEADER, TRANSCRIPT, TRACE.replace("case-1", "case-2")],
        [HEADER, TRANSCRIPT, TRACE, TRANSCRIPT],
        [HEADER, TRANSCRIPT, TRACE, TRACE.replace("both", "neither")],
        [HEADER, TRANSCRIPT, TRACE.replace("books", "elsewhere")],
        [HEADER, TRANSCRIPT, TRACE.replace("with_trace", "other")],
        [HEADER, TRANSCRIPT, TRACE.replace("both", "unknown")],
        [HEADER, TRANSCRIPT, TRACE.replace("15", "-2")],
        [HEADER, TRANSCRIPT, TRACE.replace("15", "nan")],
        [HEADER, TRANSCRIPT, TRACE.replace("case-1", "")],
        [HEADER, TRANSCRIPT, TRACE + ",unexpected"],
    ],
)
def test_incomplete_or_invalid_panels_fail_as_a_whole(rows: list[str]) -> None:
    with pytest.raises(ValueError):
        compare_reviews(rows, "books")


def test_rejects_malformed_csv() -> None:
    with pytest.raises(csv.Error):
        compare_reviews([HEADER, '"unterminated'], "books")


@pytest.mark.parametrize(
    "extra", ["", "books,private-task,transcript,private-text,10\n"]
)
def test_cli_never_echoes_records(
    extra: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["compare_review_modes", "--project", "books"])
    monkeypatch.setattr(
        sys, "stdin", io.StringIO(f"{HEADER}\n{TRANSCRIPT}\n{TRACE}\n{extra}")
    )
    if extra:
        with pytest.raises(SystemExit, match="2"):
            main()
    else:
        main()
    out, err = capsys.readouterr()
    if extra:
        assert not out
        assert "line 4" in err
    else:
        assert json.loads(out)["pairs"] == 1
    assert all(
        value not in out + err
        for value in ("books", "case-1", "private-task", "private-text")
    )
