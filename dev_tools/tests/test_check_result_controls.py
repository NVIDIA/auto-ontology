# SPDX-FileCopyrightText: Copyright (c) 2026 JY-Demo
# SPDX-License-Identifier: Apache-2.0

"""Result controls for reviewed fixtures."""

import io
import sys

import pytest

from dev_tools.check_result_controls import check_controls, main


def test_whole_tied_alternatives_and_duplicate_counts():
    result = check_controls(
        {
            "accepted": [[["a"], ["a"]], [["a"], ["b"]]],
            "rejected": [[["b"], ["a"]], [["a"]], [["b"]], [["b"], ["b"]]],
        }
    )
    assert result == {
        "accepted_examples": 2,
        "negative_controls": 4,
        "contradictions": 1,
        "set_only_false_positives": 1,
    }


def test_empty_result_and_scalar_types():
    result = check_controls(
        {"accepted": [[], [[1, None]]], "rejected": [[[True, None]], [[None, 1]], []]}
    )
    assert result["contradictions"] == 1
    assert result["set_only_false_positives"] == 0


@pytest.mark.parametrize(
    "bad", [[], [None], [[[]]], [[[1, 2]]], [[[{}]]], [[[float("nan")]]]]
)
def test_invalid_panels(bad):
    with pytest.raises(ValueError):
        check_controls({"accepted": [[[1]]], "rejected": bad})


@pytest.mark.parametrize(
    "payload,code",
    [
        ('{"accepted":[[["private"]]],"rejected":[[]]}', 0),
        ('{"accepted":[[["private"]]],"rejected":[[["private"]]]}', 1),
        ('{"accepted":[[]],"accepted":[[["private"]]],"rejected":[[]]}', 2),
        ('{"private":', 2),
    ],
)
def test_exit_code_and_redaction(monkeypatch, capsys, payload, code):
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    assert main() == code
    out, err = capsys.readouterr()
    assert "private" not in out + err
