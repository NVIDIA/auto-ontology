# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Asking how a computed number is reported before it is graded.

An average or a ratio has a precision the question rarely states: whole
units or decimals, rounded or truncated, applied to each value or to the
result. A grader compares values exactly, so a guess there is a wrong
submission however right the formula is. When the caller grades and the user
can be asked, a submission that returns such a number is sent back once,
until a question about its precision has been asked.
"""

from __future__ import annotations

import re

from sqlglot import exp

from .context import ToolContext

_PRECISION_WORDS = re.compile(
    r"\b(?:decimals?|round(?:s|ed|ing)?|whole|precision|integers?|"
    r"truncat(?:e|es|ed|ing|ion)|significant|digits?)\b",
    re.IGNORECASE,
)

# What makes a value fractional even over whole-number columns.
_FRACTIONAL = (
    exp.Avg,
    exp.Div,
    exp.Stddev,
    exp.StddevPop,
    exp.StddevSamp,
    exp.Variance,
    exp.VariancePop,
    exp.PercentileCont,
)


def mentions_precision(text: str) -> bool:
    """Whether *text* is about how a number is rounded or how many decimals."""
    return bool(_PRECISION_WORDS.search(text or ""))


def fractional_outputs(statement: exp.Expression | None) -> list[str]:
    """The names of *statement*'s output columns computed as fractions."""
    if not isinstance(statement, exp.Query):
        return []
    return [
        projection.alias_or_name or projection.sql()
        for projection in statement.selects
        if projection.find(*_FRACTIONAL)
    ]


def submit_refusal(ctx: ToolContext, statement: exp.Expression | None) -> str | None:
    """Why *statement* waits for a question about its precision, once a question."""
    if ctx.precision_asked or ctx.precision_checked:
        return None
    if mentions_precision(ctx.question):
        return None
    outputs = fractional_outputs(statement)
    if not outputs:
        return None
    ctx.precision_checked = True
    names = ", ".join(outputs)
    return (
        f"Not submitted: {names} is computed (an average or a ratio), and "
        "nothing says how it is reported. Ask the user: whole units or how "
        "many decimals, rounded or truncated, and whether that applies to each "
        "value or to the final result. Then submit."
    )
