# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Does an answer cite numbers its own rows don't hold? (#252)

Asked how many ASNs Kestrel Components Ltd shipped, an answer said "1 ASN with a
total of 587 units" beside rows holding 17,999 and 9,550,743; on Wide World
Importers a backorders-by-year answer said 1,872 / 2,174 / 2,488 / 1,004
customers beside rows holding 583 / 612 / 634 / 512.

The check is deterministic and narrow, because a false alarm costs a rewrite and
an earlier, stricter version of it was withdrawn for its false positives. It
fires only when the rows hold numbers, no number the answer cites is one the
rows support, and the answer cites none of the rows' own values: the shape of an
answer describing a different query. An answer that cites its rows and adds a
figure of its own passes. That is a deliberate trade, so this check catches
stale prose and does not prove every figure in a passing answer.

One more case fires on its own: a cited number that the rows do not support but
that an *unverified* text states, such as the assumptions the model wrote before
the final query ran. That is where a stale figure comes from, so quoting it is
caught even when the answer also cites its rows.

A cited number is supported when, rounded to the precision it is written with or
within about 1%, it equals a value in the rows (a numeric cell, a number inside
a text cell), the row count, a column's sum, or, for a short result, a
difference or ratio of two cells in one row or one column, or a cell's share of
its column. Thousands separators, currency signs, ``K``/``M``/``B``,
thousand/million/billion and percentages are understood. A ratio that holds for
any data cannot support a percentage: a cell over itself, the one value that
makes up a whole column, and the row count.

A cited number without an ASCII minus is positive, but a negative value supports
it too where the text clearly makes it negative: "was −500" with U+2212, "a net
loss of 500" or "fell 3.2%". Whatever these few forms do not recognise has to
match with its sign.

Not checked: years, dates and times, numbers the question states, numbers in the
SQL (IDs, thresholds, ``LIMIT``), numbers in code spans, numbers inside
identifiers such as ``WWI-321-A`` or ``#587``, ordinals, "top N", and small
integers such as ranks or the count of items listed. A sign is kept: ``-100`` in
a question or in ``balance < -100`` covers ``-100``, while ``LIMIT 100`` and
``balance - 100`` do not.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from decimal import Decimal
from itertools import combinations, permutations
from typing import Any

_SMALL = 12
_RELATIVE = 0.011
_ABSOLUTE = 0.006
# Pairwise values multiply with the rows, and with them the chance that an
# unrelated number matches one by accident, so they stop at a short result.
_PAIR_ROWS = 12
_RATIO_ROWS = 50
_PAIR_COLUMNS = 10

_SCALES = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "trillion": 1e12,
}

_NUMBER = re.compile(
    r"(?<![\w.\-/#])(?<!\d:)"
    r"(?P<sign>-?)[$€£]?(?P<digits>\d[\d,]*(?:\.\d+)?)"
    r"(?:(?P<percent>\s?%|\s(?:percent|pct)\b)"
    r"|(?P<scale>\s?(?:[kmb]|bn)\b|\s(?:thousand|million|billion|trillion)\b))?"
    r"(?![\w\-/%]|[.:]\d)",
    re.IGNORECASE,
)
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
# "29 November", "November 29", "March 31," name a day, not a measure.
_DAY_OF_MONTH = re.compile(
    rf"(?:\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH}\b"
    rf"|\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b)",
    re.IGNORECASE,
)
# Quoted SQL and identifiers: fenced blocks and inline code spans.
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
_RANK_WORD = re.compile(r"\b(?:top|bottom|first|last|best|worst)\s+$", re.IGNORECASE)
# A typographic minus only after these, because elsewhere it may be a dash.
_MINUS_BEFORE = re.compile(
    r"(?:^|[|:=(]|\b(?:was|were|is|at|of|by|to)\b)[ \t*_]*[$€£]?\u2212$",
    re.IGNORECASE | re.MULTILINE,
)
# "a loss of 5", "fell by 5%": only these linking words may stand between, so
# that "fell to 5" is 5.
_NEGATIVE_BEFORE = re.compile(
    r"\b(?<!number of )(?:loss(?:es)?|lost|deficit|negative|down|lower|"
    r"(?:fall|decline|decrease|drop)s?|fell|fallen|falling|declin(?:ed|ing)|"
    r"decreas(?:ed|ing)|dropp(?:ed|ing)|shrank|shrunk|contracted|reduced)"
    r"(?:[ \t*_:|]+(?:of|by|was|is|were|an?|about|around|nearly|almost|roughly|"
    r"only|approximately|(?:for|in)\s+(?:the\s+)?[^\W_]+)){0,3}[ \t*_:|]+$",
    re.IGNORECASE,
)
# "profit/loss was 5" and "gain or loss of 5" do not say which of the two it is.
# "Income - down 5%" does: after a spaced hyphen, only "loss" is part of the label.
_EITHER_WAY = re.compile(
    r"\b(?:profits?|gains?|income)"
    r"(?:(?:[-\u2013]|\s*(?:/|&|\b(?:and|or)\b)\s*)(?:net\s+)?"
    r"|\s+[-\u2013\u2014]\s+(?:net\s+)?(?=loss))",
    re.IGNORECASE,
)
# "a 5% decline", but not "500 loss claims", which is a count.
_NEGATIVE_AFTER = re.compile(
    r"[ \t*_]+(?:net\s+)?(?:loss|deficit|decline|decrease|drop|lower)\b"
    r"(?=[\s*_]*(?:$|[^\w\s*-]|(?:in|of|from|for|on|over|than|versus|vs|compared|"
    r"year|this|last|and|but|or|to|at|during|since|due|because|driven|after|amid)\b))",
    re.IGNORECASE,
)
# A plus that starts a line is a list bullet if a space follows it.
_PLUS_BEFORE = re.compile(r"(?:\S[ \t]*\+[\s*_]*|\+[*_]*)$")
# "did not fall 5%" says nothing of the kind. A negation anywhere earlier in the
# paragraph counts: where its sentence ends is not worth guessing.
_NEGATION = re.compile(
    r"\b(?:not|cannot|never|no|nor|neither|without|avoid(?:ed|s|ing)?)\b|n['\u2019]t\b",
    re.IGNORECASE,
)
# A number in SQL, and what before a ``-`` says whether it is a sign.
_SQL_NUMBER = re.compile(r"(?<![A-Za-z_\d.])(-?)\s*(\d+(?:\.\d+)?)(?![\w.])")
_SQL_UNARY_AFTER = re.compile(
    r"(?:^|[(,=<>!+*/%\-]|\b(?:and|or|not|between|then|else|when|in|is|like|by|"
    r"select|where|on|having|case|limit|offset|return|values))$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Quantity:
    """One number as written: its value, and how precisely it was written."""

    text: str
    # (value, half a unit of its last written digit) per reading.
    readings: tuple[tuple[float, float], ...]
    percent: bool
    bare_integer: bool
    year: bool
    after_rank_word: bool
    # The text makes it negative, although ``readings`` are not.
    negative: bool


def _is_negative(before: str, after: str) -> bool:
    """Whether the text around a number written without ``-`` makes it negative."""
    # Only the nearest words matter, and a long answer has many numbers.
    near = max(0, len(before) - 200)
    if before.endswith("\u2212"):
        return _MINUS_BEFORE.search(before, near) is not None
    word = _NEGATIVE_BEFORE.search(before, near)
    if word and any(
        label.end() == word.start() for label in _EITHER_WAY.finditer(before, near)
    ):
        word = None
    if not (word or _NEGATIVE_AFTER.match(after)):
        return False
    paragraph = before.rfind("\n\n") + 1
    return not (
        _PLUS_BEFORE.search(before, near) or _NEGATION.search(before, paragraph)
    )


def numbers_in(text: str) -> list[Quantity]:
    """Every number *text* states."""
    found = []
    for match in _NUMBER.finditer(text):
        digits = match.group("digits").rstrip(",")
        try:
            number = float(digits.replace(",", ""))
        except ValueError:
            continue
        if match.group("sign"):
            number = -number
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        raw_suffix = match.group("scale") or ""
        suffix = raw_suffix.strip()
        scale = _SCALES.get(suffix.lower(), 1.0)
        # "300m" may be metres and "3 B" a grade: either reading supports the
        # number, and a small one is not checked.
        ambiguous = suffix == "m" or (
            raw_suffix[:1].isspace() and suffix.lower() in {"k", "m", "b", "bn"}
        )
        percent = bool(match.group("percent"))
        bare = not decimals and not percent and (scale == 1.0 or ambiguous)
        half_unit = 0.5 * 10.0**-decimals
        readings = [(number * scale, half_unit * scale)]
        if ambiguous:
            readings.append((number, half_unit))
        found.append(
            Quantity(
                text=match.group(0).strip().rstrip(","),
                readings=tuple(readings),
                percent=percent,
                bare_integer=bare,
                year=bare
                and re.fullmatch(r"\d{4}", digits) is not None
                and 1900 <= number <= 2100,
                after_rank_word=_RANK_WORD.search(text[: match.start()]) is not None,
                negative=not match.group("sign")
                and _is_negative(text[: match.start()], text[match.end() :]),
            )
        )
    return found


def _values_in(text: str) -> list[float]:
    """The numbers *text* states, both ways where it makes them negative.

    -500 is the same figure as "\u2212500" and "a loss of 500".
    """
    return [
        n
        for q in numbers_in(text)
        for value, _ in q.readings
        for n in ((value, -value) if q.negative else (value,))
    ]


def _prose(response: str) -> str:
    """The response without code spans and days of the month."""
    return _DAY_OF_MONTH.sub(" ", _CODE.sub(" ", response or ""))


def _sql_numbers(sql: str) -> set[float]:
    """The numbers a statement writes, signed only where ``-`` is a sign.

    ``balance < -100`` writes ``-100``; ``balance - 100`` writes ``100``.
    """
    found: set[float] = set()
    for match in _SQL_NUMBER.finditer(sql or ""):
        value = float(match.group(2))
        if match.group(1) and _SQL_UNARY_AFTER.search(sql[: match.start(1)].rstrip()):
            value = -value
        found.add(value)
    return found


def _cell_number(cell: Any) -> float | None:
    """A numeric cell, or a text cell that is one number (a serialized DECIMAL)."""
    if isinstance(cell, bool) or cell is None:
        return None
    if isinstance(cell, (int, float, Decimal)):
        return float(cell)
    if isinstance(cell, str):
        try:
            return float(cell.strip().replace(",", ""))
        except ValueError:
            return None
    return None


def _cell_values(rows: list[dict[str, Any]]) -> list[float]:
    """Every number the rows show: numeric cells and numbers inside text."""
    values: list[float] = []
    for row in rows:
        for cell in row.values():
            number = _cell_number(cell)
            if number is not None:
                values.append(number)
            elif isinstance(cell, str):
                values.extend(_values_in(cell))
    return values


@dataclass(frozen=True)
class _Derived:
    """A value that follows from the rows, and whether it is a ratio."""

    count: list[float]
    plain: list[float]
    ratios: list[float]


def _derived_values(rows: list[dict[str, Any]]) -> _Derived:
    """What follows simply from the rows: the row count and each column's sum.

    For a short result also differences, and the ratios a response states as
    percentages: one cell over another in the same row, and a cell's share of its
    column.
    """
    numeric = [
        {c: n for c, v in row.items() if (n := _cell_number(v)) is not None}
        for row in rows
    ]
    columns: dict[str, list[float]] = {}
    for row in numeric:
        for column, number in row.items():
            columns.setdefault(column, []).append(number)
    sums = {column: sum(numbers) for column, numbers in columns.items()}

    plain = list(sums.values())
    ratios: list[float] = []
    if len(rows) <= _RATIO_ROWS:
        for row in numeric:
            cells = list(row.items())[:_PAIR_COLUMNS]
            # Two different columns only: a cell over itself is 1 for any data.
            for (_, a), (_, b) in permutations(cells, 2):
                if b:
                    ratios.append(a / b)
            for (_, a), (_, b) in combinations(cells, 2):
                plain.extend((a - b, b - a))
        for column, numbers in columns.items():
            # A column one value makes up is 100% of itself for any data.
            if sums[column] and sum(1 for n in numbers if n) > 1:
                ratios.extend(n / sums[column] for n in numbers)
    if len(rows) <= _PAIR_ROWS:
        for numbers in columns.values():
            for a, b in combinations(numbers, 2):
                plain.extend((a - b, b - a))
                if b:
                    ratios.append((a - b) / b)
                    ratios.append((b - a) / b)
                if a:
                    ratios.append((b - a) / a)
                    ratios.append((a - b) / a)
    return _Derived([float(len(rows))], plain, ratios)


def _near(cited: Quantity, target: float, relative: float = _RELATIVE) -> bool:
    return any(
        abs(number - target) <= max(relative * abs(target), half_unit, _ABSOLUTE)
        for number, half_unit in cited.readings
    )


def _supported(
    cited: Quantity,
    cells: list[float],
    derived: _Derived,
    relative: float = _RELATIVE,
    negative: bool = False,
) -> bool:
    def near(target: float) -> bool:
        return _near(cited, target, relative) or (
            negative and target < 0 and _near(cited, -target, relative)
        )

    if cited.percent:
        # The row count is not a percentage, and a cell is one only when it holds
        # a fraction or is already written as one.
        direct = [*cells, *derived.plain]
        fractions = [v for v in (*cells, *derived.plain) if abs(v) <= 1]
        return (
            any(near(v) for v in direct)
            or any(near(v * 100) for v in fractions)
            or any(near(v * 100) for v in derived.ratios)
            or any(near(v) for v in derived.ratios)
        )
    return any(
        near(v) for v in (*cells, *derived.count, *derived.plain, *derived.ratios)
    )


def _stated(text: str) -> set[float]:
    return {n for q in numbers_in(text or "") for n, _ in q.readings}


def _checked(response: str, question: str, sql: str) -> list[Quantity]:
    """The cited numbers worth checking against the rows.

    A negative number that the question or SQL states is a threshold more often
    than a result, so it does not get to match a negative row value. SQL may
    write a percentage as a fraction: 3.2% as ``-0.032``.
    """
    stated = _stated(question) | _sql_numbers(sql)

    def negative_threshold(q: Quantity) -> bool:
        return any(
            math.isclose(-n, s) or (q.percent and math.isclose(-n, s * 100))
            for n, _ in q.readings
            for s in stated
        )

    return [
        replace(q, negative=q.negative and not negative_threshold(q))
        for q in numbers_in(_prose(response))
        if not q.year
        and not q.after_rank_word
        and not (q.bare_integer and any(abs(n) <= _SMALL for n, _ in q.readings))
        and not any(n in stated for n, _ in q.readings)
    ]


def contradicted_numbers(
    response: str,
    rows: list[dict[str, Any]],
    question: str = "",
    sql: str = "",
    unverified: str = "",
) -> list[str]:
    """The numbers *response* cites that its *rows* do not back.

    Two cases, both listed as the cited text in order:

    - the response cites a number that *unverified* states and the rows do not
      support: a figure carried over from before the final query ran;
    - the rows hold numbers and none of the checked numbers is supported, while
      the response cites none of the rows' own values (even a small one such as
      0): the prose of a different query.

    Otherwise empty, an empty or all-NULL result included.
    """
    checked = _checked(response, question, sql)
    if not checked:
        return []
    cells = _cell_values(rows)
    derived = _derived_values(rows)

    if unverified:
        stale = _values_in(_prose(unverified))
        leaked = [
            q
            for q in checked
            if any(_near(q, n, 0) or q.negative and _near(q, -n, 0) for n in stale)
            # Exact here: 640 is not backed by a 634 in the rows, although the
            # 1% that forgives rounding elsewhere would say so.
            and not _supported(q, cells, derived, 0, q.negative)
        ]
        if leaked:
            return [q.text for q in leaked]

    if not cells:
        return []
    if any(_supported(q, cells, derived, negative=q.negative) for q in checked):
        return []
    plain = _Derived([], [], [])
    if any(
        _supported(q, cells, plain) for q in numbers_in(_prose(response)) if not q.year
    ):
        return []
    return [q.text for q in checked]
