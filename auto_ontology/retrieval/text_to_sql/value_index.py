# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find the stored values a question names, among the tables in scope.

The schema shown to SQL generation carries a few sample values per column. A
question that names any other value leaves the model to guess how it is stored,
and 'France' against a stored 'FRANCE' is a query that runs and matches
nothing. Profiling keeps the complete value list of every table it could read
in full (see ``auto_ontology.dal.column_values``); this looks the question up
in those lists and reports what it finds as value anchors, which the ReAct
``retrieve`` tool shows beside the tables they belong to (see
``react.values``).

The search runs from the values toward the question, not the other way. The
question's filter values are not known in advance: the phrases extraction
produces name concepts ('ASIA region', 'order placement date'), not literals.
A stored value that appears in the question is a literal by construction.

Three kinds of match are reported, strongest first. A value that occurs in
the question as whole words, ignoring case, is stated as a fact
(``kind="value"``). A value that only resembles a word run in it — a plural, a
derived form, or an abbreviation of it, 'MED BOX' for "medium boxes" — is
stated as a resemblance (``kind="similar"``), so that it is never read as proof
that the phrase itself is stored. And question words that sit inside a longer
value, "urgent" in '1-URGENT', are stated as contained (``kind="contains"``),
with the value sharing the most words with the question as the example.
"""

from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher
from typing import Any

from auto_ontology.dal.column_values import (
    find_column_values_in_text,
    find_column_values_resembling_text,
    find_column_values_with_words,
)

logger = logging.getLogger(__name__)

# A word: letters and digits of any script, so '北京' and 'München' are words
# as much as 'Paris' is. Underscores and punctuation separate.
_TOKEN = re.compile(r"[^\W_]+")
# Not preceded, and not followed, by a character of a word.
_NOT_AFTER_WORD = r"(?<![^\W_])"
_NOT_BEFORE_WORD = r"(?![^\W_])"

# A value this short matches only where the question spells it in the same
# case. Two- and three-letter codes are ordinary words in lower case ('IN',
# 'OR', 'ME' are states), and a question that means the code writes the code.
_CASE_SENSITIVE_MAX_LEN = 3

# Words a question uses to ask, which some column somewhere stores as a
# category ('Total', 'All', 'Other'). Matching them would turn the question's
# own grammar into filters.
_QUESTION_WORDS = frozenset(
    """
    a all an and any are as at average avg be by count data date day did do
    does each for from had has have how id in is it list many month much name
    names no none not number of on or other others per show sum than that the
    their there these this to total type unknown value values was were what
    when where which who with year yes
    """.split()
)

# pg_trgm strict word similarity a stored value must reach to be offered as a
# resemblance, and the character-level ratio the matched words must then reach.
# Both are needed: trigrams alone favour long values that share a common stem,
# and the ratio alone would compare against every word run in the question.
_SIMILARITY_THRESHOLD = 0.55
_SIMILAR_RATIO = 0.8
# Shorter values resemble too many words for a resemblance to mean anything.
_SIMILAR_MIN_LEN = 4

# A stored word counts as an abbreviation of a question word from this many
# letters: 'MED' for "medium". Two letters abbreviate too much ('NO', 'LG').
_ABBREVIATION_MIN_LEN = 3
# A value of one word is an abbreviation only if little is cut: the shorter
# word has this many letters and covers this much of the longer. 'ASIA' is
# "Asian"; 'TEX' is not "Texas" and 'SHIP' is not "shipped". A value of several
# words all found in a row needs no such test, the row being the evidence.
_SINGLE_WORD_MIN_LEN = 4
_SINGLE_WORD_COVERAGE = 0.6
_PLURAL_ENDINGS = ("s", "es")
# A question word is looked for inside longer values from this length up.
_CONTAINED_WORD_MIN_LEN = 4
# Columns reported as containing the question's words. Any more and the list
# is every column that mentions a common word.
_MAX_CONTAINING_COLUMNS = 4

_MAX_ANCHORS_PER_COLUMN = 3
_MAX_ANCHORS = 12


def _case_flags(value: str) -> int:
    return 0 if len(value.strip()) <= _CASE_SENSITIVE_MAX_LEN else re.IGNORECASE


def _verbatim_span(value: str, question: str) -> tuple[int, int] | None:
    """Where *question* spells *value* out in full, punctuation included, or None.

    'C++' is found only where "C++" is written, not at a bare "C". Like
    :func:`_span_in_question`, never inside a longer word.
    """
    literal = value.strip()
    if not _TOKEN.search(literal):
        return None
    pattern = _NOT_AFTER_WORD + re.escape(literal) + _NOT_BEFORE_WORD
    match = re.search(pattern, question, _case_flags(value))
    return match.span() if match else None


def _span_in_question(value: str, question: str) -> tuple[int, int] | None:
    """Where *value* occurs in *question* as whole words, or None.

    Spelled out in full where the question does that. Otherwise by its words
    alone, whatever separates them, so 'MED-BOX' is found at "med box"; that
    also finds 'C++' at a bare "C", which is why a value spelled out in full is
    preferred over it (see :func:`find_indexed_value_anchors`).

    The match never starts or ends inside a longer word, which is the part the
    database search cannot judge: it finds 'ASIA' inside "Asian".
    """
    verbatim = _verbatim_span(value, question)
    if verbatim is not None:
        return verbatim
    tokens = _TOKEN.findall(value)
    if not tokens:
        return None
    pattern = (
        _NOT_AFTER_WORD
        + r"[\W_]+".join(re.escape(token) for token in tokens)
        + _NOT_BEFORE_WORD
    )
    match = re.search(pattern, question, _case_flags(value))
    return match.span() if match else None


def _is_filter_phrase(phrase: str) -> bool:
    """Whether *phrase* can be a filter value rather than the question's grammar."""
    words = [word.lower() for word in _TOKEN.findall(phrase)]
    if not words or all(word.isdigit() for word in words):
        # A bare number is as likely a limit or a year as a stored code.
        return False
    if phrase.isupper() and len(phrase) <= _CASE_SENSITIVE_MAX_LEN:
        # Written as a code, so meant as one: "IN" is not the preposition.
        return True
    return not all(word in _QUESTION_WORDS for word in words)


def _closest_phrase(value: str, question: str) -> tuple[str, float]:
    """The run of question words most like *value*, and how alike it is."""
    size = max(1, len(_TOKEN.findall(value)))
    words = list(_TOKEN.finditer(question))
    best, best_ratio = "", 0.0
    for start in range(0, max(0, len(words) - size + 1)):
        phrase = question[words[start].start() : words[start + size - 1].end()]
        ratio = SequenceMatcher(None, value.lower(), phrase.lower()).ratio()
        if ratio > best_ratio:
            best, best_ratio = phrase, ratio
    return best, best_ratio


def _abbreviates(stored: str, asked: str, *, alone: bool) -> bool:
    """Whether word *stored* is *asked* cut short, or the reverse, or the same.

    *alone* says the value is this one word, which asks more of the match: a
    plural, or a cut that keeps most of the word — see
    :data:`_SINGLE_WORD_COVERAGE`.
    """
    if stored == asked:
        return True
    short, long = sorted((stored, asked), key=len)
    if len(short) < _ABBREVIATION_MIN_LEN or not long.startswith(short):
        return False
    if not alone or long[len(short) :] in _PLURAL_ENDINGS:
        return True
    return (
        len(short) >= _SINGLE_WORD_MIN_LEN
        and len(short) / len(long) >= _SINGLE_WORD_COVERAGE
    )


def _abbreviated_span(value: str, question: str) -> tuple[int, int] | None:
    """Where *question* has, word for word, what *value* abbreviates, or None."""
    stored = [token.lower() for token in _TOKEN.findall(value)]
    asked = list(_TOKEN.finditer(question))
    if not stored:
        return None
    alone = len(stored) == 1
    for start in range(len(asked) - len(stored) + 1):
        run = asked[start : start + len(stored)]
        if all(
            _abbreviates(token, word.group().lower(), alone=alone)
            for token, word in zip(stored, run)
        ):
            return run[0].start(), run[-1].end()
    return None


def _content_words(question: str) -> list[str]:
    """The question's words that could name a value, lowercased, in order."""
    return [
        word
        for word in dict.fromkeys(token.lower() for token in _TOKEN.findall(question))
        if len(word) >= _ABBREVIATION_MIN_LEN
        and not word.isdigit()
        and word not in _QUESTION_WORDS
    ]


def _column(row: dict[str, Any]) -> tuple[str, str]:
    """What tells one column from another: its table's id and its name."""
    return str(row["table_id"]), str(row["column_name"])


def _anchor(row: dict[str, Any], phrase: str, kind: str) -> dict[str, str]:
    return {
        "phrase": phrase,
        "table_id": str(row["table_id"]),
        "tbl": str(row["table_name"]),
        "col": str(row["column_name"]),
        "stored_value": str(row["value"]),
        "kind": kind,
    }


def find_indexed_value_anchors(
    question: str, relevant_tables: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """Value anchors for the stored values *question* names in *relevant_tables*.

    Exact matches come first, longest phrase first; within one column a match
    lying inside a longer one is dropped, so "New York" does not also report
    "York". A value the question spells out in full is placed before one found
    by its words alone, so 'C' is reported for "C" and 'C++' is not.
    Resemblances follow, then values that abbreviate or contain the
    question's words, each only for columns nothing stronger matched: a column
    that already holds the question's word needs no second guess.

    A column is told from another by its table's id, not its name: two schemas
    can each hold a ``CITY.NAME``, and a match in one says nothing of the other.
    """
    table_ids = [str(table["id"]) for table in relevant_tables if table.get("id")]
    if not table_ids or not question.strip():
        return []

    # Rows arrive longest value first. Those spelled out in full go first,
    # keeping that order among themselves (the sort is stable).
    exact = sorted(
        find_column_values_in_text(table_ids, question),
        key=lambda row: _verbatim_span(str(row["value"]), question) is None,
    )
    found: list[tuple[tuple[int, int], dict[str, str]]] = []
    spans_by_column: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for row in exact:
        span = _span_in_question(str(row["value"]), question)
        if span is None:
            continue
        phrase = question[span[0] : span[1]]
        if not _is_filter_phrase(phrase):
            continue
        column = _column(row)
        taken = spans_by_column.setdefault(column, [])
        if any(start <= span[0] and span[1] <= end for start, end in taken):
            continue
        if len(taken) >= _MAX_ANCHORS_PER_COLUMN:
            continue
        taken.append(span)
        found.append((span, _anchor(row, phrase, "value")))
    # Longest phrase first, as the rows were; ties keep the order found.
    anchors = [
        anchor
        for _, anchor in sorted(found, key=lambda entry: entry[0][0] - entry[0][1])
    ]

    similar_per_column: dict[tuple[str, str], int] = {}
    for row in find_column_values_resembling_text(
        table_ids, question, _SIMILARITY_THRESHOLD
    ):
        value = str(row["value"])
        column = _column(row)
        if column in spans_by_column or len(value.strip()) < _SIMILAR_MIN_LEN:
            continue
        if _span_in_question(value, question) is not None:
            # Spelled out whole: the exact search's to report or to refuse.
            continue
        if similar_per_column.get(column, 0) >= _MAX_ANCHORS_PER_COLUMN:
            continue
        phrase, ratio = _closest_phrase(value, question)
        if ratio < _SIMILAR_RATIO or not _is_filter_phrase(phrase):
            continue
        similar_per_column[column] = similar_per_column.get(column, 0) + 1
        anchors.append(_anchor(row, phrase, "similar"))

    settled = set(spans_by_column) | set(similar_per_column)
    anchors.extend(_word_anchors(question, table_ids, settled, anchors))
    return anchors[:_MAX_ANCHORS]


def _word_anchors(
    question: str,
    table_ids: list[str],
    settled: set[tuple[str, str]],
    stronger: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Anchors for values that abbreviate or contain the question's words.

    *settled* are the columns already matched more strongly, which get no
    resemblance, and *stronger* the anchors found for them. Values are fetched by
    the question's words and every prefix of them — the prefix is what reaches
    'MED' from "medium" — then sorted into resemblances (every word of the
    value abbreviates a word of the question, in a row) and containments
    (question words appear whole in a longer value).

    A containment is the weakest thing reported, so it is rationed. A word a
    stronger anchor already accounts for is not looked for again. Each column
    offers its one value sharing the most words with the question, and only
    the columns that share the most are kept: with "JPMorgan Chase Bank" in
    the question, the column holding all three words is the finding, and the
    dozen that merely hold 'bank' are not.
    """
    words = _content_words(question)
    prefixes = {
        word[:size]
        for word in words
        for size in range(_ABBREVIATION_MIN_LEN, len(word) + 1)
    }
    # Numbers rank values ('30-Year' over '15-Year') without being searched
    # for themselves: on their own they match too much to mean anything.
    numbers = list(dict.fromkeys(n for n in _TOKEN.findall(question) if n.isdigit()))
    rows = find_column_values_with_words(table_ids, words + numbers, sorted(prefixes))

    similar: dict[tuple[str, str], list[dict[str, str]]] = {}
    containing: dict[tuple[str, str], tuple[int, dict[str, str]]] = {}
    for row in rows:
        value = str(row["value"])
        column = _column(row)
        if _span_in_question(value, question) is not None:
            continue
        # A settled column needs no resemblance, but may still hold a value
        # sharing more of the question than what settled it: 'Bank' matched
        # exactly says little beside 'JPMorgan Chase Bank, National Association'.
        span = None if column in settled else _abbreviated_span(value, question)
        if span is not None:
            phrase = question[span[0] : span[1]]
            found = similar.setdefault(column, [])
            if _is_filter_phrase(phrase) and len(found) < _MAX_ANCHORS_PER_COLUMN:
                found.append(_anchor(row, phrase, "similar"))
            continue
        if column in containing:
            # Rows arrive most-shared-words first, so the first is the best.
            continue
        stored = {token.lower() for token in _TOKEN.findall(value)}
        shared = [word for word in words + numbers if word in stored]
        if any(
            len(word) >= _CONTAINED_WORD_MIN_LEN for word in shared if word in words
        ):
            containing[column] = (
                len(shared),
                _anchor(row, " ".join(shared), "contains"),
            )

    anchors = [anchor for found in similar.values() for anchor in found]
    accounted = {
        token.lower()
        for anchor in stronger + anchors
        for token in _TOKEN.findall(anchor["phrase"])
    }
    kept = [
        (shared, anchor)
        for column, (shared, anchor) in containing.items()
        if column not in similar
        and not set(anchor["phrase"].split()) & set(words) <= accounted
    ]
    most = max((shared for shared, _ in kept), default=0)
    anchors.extend(
        [anchor for shared, anchor in kept if shared == most][:_MAX_CONTAINING_COLUMNS]
    )
    return anchors


__all__ = ["find_indexed_value_anchors"]
