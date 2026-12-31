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

Not checked: years, dates and times, numbers the question states, numbers in the
SQL (IDs, thresholds, ``LIMIT``), numbers in code spans, numbers inside
identifiers such as ``WWI-321-A`` or ``#587``, ordinals, "top N", and small
integers such as ranks or the count of items listed. A sign is kept: ``-100`` in
a question or in ``balance < -100`` covers ``-100``, while ``LIMIT 100`` and
``balance - 100`` do not.

Nor is a number a cited document states, where the answer gives it as the
document's: see :func:`_without_quoted`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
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
            )
        )
    return found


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
                values.extend(n for q in numbers_in(cell) for n, _ in q.readings)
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
) -> bool:
    if cited.percent:
        # The row count is not a percentage, and a cell is one only when it holds
        # a fraction or is already written as one.
        direct = [*cells, *derived.plain]
        fractions = [v for v in (*cells, *derived.plain) if abs(v) <= 1]
        return (
            any(_near(cited, v, relative) for v in direct)
            or any(_near(cited, v * 100, relative) for v in fractions)
            or any(_near(cited, v * 100, relative) for v in derived.ratios)
            or any(_near(cited, v, relative) for v in derived.ratios)
        )
    return any(
        _near(cited, v, relative)
        for v in (*cells, *derived.count, *derived.plain, *derived.ratios)
    )


def _stated(text: str) -> set[float]:
    return {n for q in numbers_in(text or "") for n, _ in q.readings}


def _words(text: str) -> str:
    return f" {' '.join(re.findall(r'\w+', text.replace('_', ' ').casefold()))} "


def names_document(text: str, file_name: str) -> bool:
    """Whether *text* names the document *file_name*, by that or by the words of it.

    "the rental policy" names ``rental-policy.md``.
    """
    return _words(file_name.rpartition(".")[0] or file_name) in _words(text)


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_START = re.compile(
    r"[,;:](?=\s)|\s(?=(?:and|as|but|while|whereas|although|though|however|unlike)\b)",
    re.IGNORECASE,
)
_A_DOCUMENT = re.compile(r"\bdocuments?\b", re.IGNORECASE)
_THE_DATA = re.compile(r"\b(?:database|data|tables?|rows?|records?)\b", re.IGNORECASE)


def _without_quoted(
    prose: str, documents: Sequence[tuple[str, str]]
) -> tuple[str, str]:
    """*prose* without the numbers it gives as those of the cited *documents*.

    Each document is its file name and text. A number one of them states is given
    as the document's in a sentence that names a document, unless its own clause
    speaks of the data first: "the document's 1,000 films differ from the data"
    quotes the document, while "the database holds 1,000 films, as the review
    says" and "... per the review" claim it of the data, so it is still checked.

    The second text also leaves out what a document states where the sentences
    after one that names it go on without naming it, in any clause that does not
    speak of the data: "it also sets a fee of $1.25".
    """
    if not documents:
        return prose, prose
    stated = {n for name, text in documents for n in _stated(f"{name}\n{text}")}

    def names_one(text: str) -> bool:
        return _A_DOCUMENT.search(text) is not None or any(
            names_document(text, name) for name, _ in documents
        )

    def drop(match: re.Match[str]) -> str:
        before = match.string[: match.start()]
        if _THE_DATA.search(before) and not names_one(before):
            return match.group(0)
        return " " if _stated(match.group(0)) & stated else match.group(0)

    kept, kept_after = [], []
    named_before = False
    for sentence in _SENTENCE_END.split(prose):
        named = names_one(sentence)
        for clause in _CLAUSE_START.split(sentence):
            without = _NUMBER.sub(drop, clause)
            goes_on = named_before and not _THE_DATA.search(clause)
            kept.append(without if named else clause)
            kept_after.append(without if named or goes_on else clause)
        named_before = named_before or named
    return "\n".join(kept), "\n".join(kept_after)


def _checked(prose: str, question: str, sql: str) -> list[Quantity]:
    """The cited numbers worth checking against the rows."""
    stated = _stated(question) | _sql_numbers(sql)
    return [
        q
        for q in numbers_in(prose)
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
    documents: Sequence[tuple[str, str]] = (),
) -> list[str]:
    """The numbers *response* cites that its *rows* do not back.

    Two cases, both listed as the cited text in order:

    - the response cites a number that *unverified* states and the rows do not
      support: a figure carried over from before the final query ran;
    - the rows hold numbers and none of the checked numbers is supported, while
      the response cites none of the rows' own values (even a small one such as
      0): the prose of a different query.

    Otherwise empty, an empty or all-NULL result included. *documents* is the file
    name and text of each passage the response cites: a number it gives as one of
    theirs is not one the rows should hold.
    """
    prose, prose_after = _without_quoted(_prose(response), documents)
    checked = _checked(prose, question, sql)
    if not checked:
        return []
    cells = _cell_values(rows)
    derived = _derived_values(rows)

    if unverified:
        stale = [n for q in numbers_in(_prose(unverified)) for n, _ in q.readings]
        leaked = [
            q
            for q in _checked(prose_after, question, sql)
            if any(_near(q, n, 0) for n in stale)
            # Exact here: 640 is not backed by a 634 in the rows, although the
            # 1% that forgives rounding elsewhere would say so.
            and not _supported(q, cells, derived, 0)
        ]
        if leaked:
            return [q.text for q in leaked]

    if not cells:
        return []
    if any(_supported(q, cells, derived) for q in checked):
        return []
    plain = _Derived([], [], [])
    if any(
        _supported(q, cells, plain) for q in numbers_in(_prose(response)) if not q.year
    ):
        return []
    return [q.text for q in checked]
