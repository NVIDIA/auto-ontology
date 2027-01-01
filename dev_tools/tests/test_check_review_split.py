# SPDX-FileCopyrightText: Copyright (c) 2026 JY-Demo
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from io import StringIO

import pytest

from dev_tools.check_review_split import main

HEADER = "project,task_ref,family_ref,split\n"
ROWS = "books,a,revenue,regression\nbooks,b,revenue,regression\nbooks,c,count,holdout\n"


def run_cli(data: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["check_review_split", "--project", "books"])
    monkeypatch.setattr(sys, "stdin", StringIO(data))
    main()


def test_paraphrases_can_stay_together(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_cli(HEADER + ROWS, monkeypatch)
    out, err = capsys.readouterr()
    assert not err
    assert json.loads(out) == {
        "regression": {"tasks": 2, "families": 1},
        "holdout": {"tasks": 1, "families": 1},
    }


@pytest.mark.parametrize(
    ("extra", "error"),
    [
        ("books,private,revenue,holdout", "family crosses splits"),
        ("books,private,count,regression", "family crosses splits"),
        ("books,a,private,holdout", "repeated task"),
        ("books,a,revenue,regression", "repeated task"),
        ("private,d,other,holdout", "different project"),
        ("books,d,,holdout", "invalid reference"),
        ("books,d,private,training", "invalid split"),
        ("books,d,private,holdout,extra", "expected four fields"),
        ('books,d,"private,holdout', "invalid CSV"),
    ],
)
def test_rejects_whole_manifest_without_echoing_input(
    extra: str,
    error: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match="2"):
        run_cli(HEADER + ROWS + extra + "\n", monkeypatch)
    out, err = capsys.readouterr()
    assert not out
    assert error in err
    assert "private" not in err


@pytest.mark.parametrize(
    "manifest",
    [
        "",
        HEADER,
        HEADER + "books,a,one,regression\n",
        HEADER + "books,a,one,holdout\n",
        HEADER.replace("task_ref", "family_ref") + ROWS,
    ],
)
def test_requires_a_complete_panel(
    manifest: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="2"):
        run_cli(manifest, monkeypatch)
