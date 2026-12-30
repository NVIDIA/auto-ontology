# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evidence about what a column's values mean, read from the profiling sample.

Four kinds, each only what the sampled rows show:

- **Code evidence.** A short code column (``region``: ``WE``, ``CEE``) next to
  a column whose every value sits under one code (``country``) is explained by
  it: ``WE: France, Germany, Spain``. The model reads the meaning from that,
  rather than guessing it from two letters.
- **Missing-value markers.** A frequent ``-1`` among ages that are otherwise
  never negative, ``9999`` far above the rest, ``N/A``, or ``9999-12-31``
  stand for "not recorded", and an ``AVG`` or ``MAX`` over them is wrong.
- **Code lists.** A code column some of whose values list several codes,
  separated by commas: an equality join on it matches only the rows holding
  one code.
- **Units from the name.** ``disk_mb``, ``latency_ms``, ``price_usd``. A unit
  is never inferred from the values: ``1200`` can be GB, MW or slots.

Each column gets one short text (``catalog_column.value_notes``), shown to the
description prompts and to text-to-SQL. Nothing here queries the warehouse.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from typing import Any

from auto_ontology.semantic.fk_values import holds_code_lists

logger = logging.getLogger(__name__)

#: Rules for the description prompts that read these notes.
EVIDENCE_RULES = """\
- Abbreviations and codes: expand one when it is standard (qty, USD, ISO \
country codes) or the evidence shows it (notes such as "codes by country — WE: \
France, Germany" mean WE is Western Europe). Otherwise either leave it as \
written or mark your reading as a guess ("likely Zone Redundant; not \
documented"); never state a guess as fact.
- Units: state one only when the name, description or notes give it; never \
infer a unit from the values.
- When the notes say a value likely marks a missing value, say so (\
"'N/A' when not recorded").
- When the notes call a number a special code, say it is a special value; \
name its meaning only when the column name or description supports it \
("-1 when not recorded" for an age, "9999 likely means unlimited" for a \
limit), otherwise just "-1 is a special value"."""

#: A code column holds at most this many distinct values in the sample.
_MAX_CODES = 25
#: ... each at most this long: ``WE``, ``CEE``, ``A1``, not ``Western Europe``.
_MAX_CODE_LEN = 6
#: Share of a partner's values that must sit under a single code.
_MIN_PURITY = 0.95
#: A partner value must be seen this many times on average to show purity.
_MIN_ROWS_PER_PARTNER_VALUE = 3
#: Partner values shown per code, and codes shown.
_SHOWN_PER_CODE = 4
_SHOWN_CODES = 12
#: A partner whose values are longer than this on average is free text.
_MAX_PARTNER_LEN = 40
#: A marker must be at least this share of the sampled rows, and this many rows.
_MIN_MARKER_SHARE = 0.02
_MIN_MARKER_ROWS = 3
_MAX_NOTES_CHARS = 400
#: A description batch shows each column's notes clipped to this.
_PROMPT_NOTES_CHARS = 200

_NUMERIC_MARKERS = (-1, -9, -99, -999, -9999, 999, 9999, 99999, 999999, 9999999)
_TEXT_MARKERS = frozenset(
    {
        "n/a",
        "na",
        "null",
        "none",
        "unknown",
        "unk",
        "-",
        "--",
        "?",
        "not available",
        "tbd",
    }
)
_DATE_MARKERS = ("9999-12-31", "9999-01-01", "1900-01-01", "1970-01-01", "0001-01-01")

_UNIT_BY_SUFFIX = {
    "kb": "KB",
    "mb": "MB",
    "gb": "GB",
    "tb": "TB",
    "bytes": "bytes",
    "pct": "percent",
    "percent": "percent",
    "usd": "USD",
    "eur": "EUR",
    "gbp": "GBP",
    "ms": "milliseconds",
    "sec": "seconds",
    "secs": "seconds",
    "seconds": "seconds",
    "mins": "minutes",
    "minutes": "minutes",
    "hrs": "hours",
    "hours": "hours",
    "days": "days",
    "kg": "kg",
    "km": "km",
    "kw": "kW",
    "kwh": "kWh",
    "mw": "MW",
    "mhz": "MHz",
    "ghz": "GHz",
}

#: Substrings of a free or categorical text type, shared with profiling.
TEXT_TYPES = ("char", "text", "string", "clob", "enum")
_NUMERIC_TYPE_WORDS = frozenset(
    {
        "int",
        "integer",
        "smallint",
        "bigint",
        "tinyint",
        "mediumint",
        "numeric",
        "decimal",
        "number",
        "float",
        "double",
        "real",
        "money",
    }
)


def prompt_note(notes: str) -> str:
    """*notes* clipped for a description prompt: the first codes are evidence enough."""
    if len(notes) <= _PROMPT_NOTES_CHARS:
        return notes
    return notes[: _PROMPT_NOTES_CHARS - 1].rstrip() + "…"


def _is_array(lowered: str) -> bool:
    return "[]" in lowered or lowered.startswith("_") or "array" in lowered


def is_text_type(data_type: str | None) -> bool:
    """Whether a declared type is free or categorical text, arrays excluded."""
    lowered = (data_type or "").lower()
    return not _is_array(lowered) and any(t in lowered for t in TEXT_TYPES)


def _is_text(data_type: str | None) -> bool:
    return is_text_type(data_type)


def _is_numeric(data_type: str | None) -> bool:
    """Whether a declared type is a plain number: ``point`` and ``integer[]`` are not."""
    lowered = (data_type or "").lower()
    if _is_array(lowered):
        return False
    return bool(_NUMERIC_TYPE_WORDS & set(re.findall(r"[a-z]+", lowered)))


def _name_tokens(name: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def unit_from_name(name: str, data_type: str | None) -> str | None:
    """The unit a numeric column's name ends in (``disk_mb`` → MB), else None."""
    if not _is_numeric(data_type):
        return None
    tokens = _name_tokens(name)
    if len(tokens) < 2:
        return None
    return _UNIT_BY_SUFFIX.get(tokens[-1])


def _share(count: int, total: int) -> str:
    return f"{round(100 * count / total)}% of rows"


def missing_markers(values: list[Any], data_type: str | None) -> list[str]:
    """Notes on values in *values* that likely stand for "not recorded"."""
    total = len(values)
    if not total:
        return []
    counts = Counter(values)
    notes = []

    def frequent(count: int) -> bool:
        return count >= _MIN_MARKER_ROWS and count / total >= _MIN_MARKER_SHARE

    if _is_numeric(data_type):
        numbers = [
            v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        found = {
            marker: count
            for marker in _NUMERIC_MARKERS
            if frequent(count := sum(1 for v in numbers if v == marker))
        }
        # The range of the real values, so -1 and -9999 do not hide each other.
        others = [v for v in numbers if v not in found]
        if not others:
            return notes
        for marker, count in found.items():
            low, high = min(others), max(others)
            outside = (marker < 0 and low >= 0) or (marker > 0 and high * 10 <= marker)
            if outside:
                notes.append(
                    f"{marker} ({_share(count, total)}) lies outside the other "
                    f"values ({_number(low)} to {_number(high)}): likely a "
                    'special code (such as "not recorded"), not a measurement'
                )
        return notes

    # Among a handful of categories, a word such as 'NA' (North America) or
    # 'none' (of none/low/critical) is a category, not a gap; how long the
    # other categories are does not matter.
    distinct = set(values)
    codes = len(distinct) <= _MAX_CODES and all(isinstance(v, str) for v in distinct)
    for value, count in counts.most_common():
        if not isinstance(value, str) or not frequent(count):
            continue
        text = value.strip()
        if text[:10] in _DATE_MARKERS:
            notes.append(
                f"'{value}' ({_share(count, total)}) is likely a placeholder date "
                "(not set, or no end), not a real one"
            )
        elif not text or (
            text.lower() in _TEXT_MARKERS and not (codes and text.isalnum())
        ):
            notes.append(
                f"'{value}' ({_share(count, total)}) likely marks a missing value"
            )
    return notes


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _looks_like_codes(values: list[Any]) -> bool:
    distinct = set(values)
    return (
        2 <= len(distinct) <= _MAX_CODES
        and all(isinstance(v, str) for v in distinct)
        and all(0 < len(v.strip()) <= _MAX_CODE_LEN for v in distinct)
    )


def code_list_note(values: list[Any], data_type: str | None) -> str | None:
    """Warn that an equality join misses the values listing several codes."""
    if not _is_text(data_type) or not holds_code_lists(values):
        return None
    listed = min((v for v in values if "," in v), key=len)
    return (
        f"some values list several codes separated by commas ({listed}): an "
        "equality join on this column matches only the rows holding one code"
    )


def code_evidence(
    rows: list[dict[str, Any]],
    column: str,
    candidates: list[str],
) -> str | None:
    """The column of *candidates* that explains *column*'s codes, as evidence.

    *rows* are the sampled rows, as ``{column: value}``. A candidate explains
    the codes when nearly every one of its values sits under a single code: a
    country belongs to one region. A candidate with a distinct value per row
    that outnumbers the codes is an identifier and explains nothing.
    """
    codes = [row.get(column) for row in rows if row.get(column) is not None]
    if not _looks_like_codes(codes):
        return None
    code_count = len(set(codes))
    best: tuple[tuple[float, int], str, dict[Any, Counter]] | None = None
    for partner in candidates:
        pairs = [
            (row[column], row[partner])
            for row in rows
            if row.get(column) is not None
            and isinstance(row.get(partner), str)
            and row[partner].strip()
        ]
        if not pairs:
            continue
        partner_values = [p for _, p in pairs]
        distinct = set(partner_values)
        if len(distinct) < code_count:
            continue
        if len(distinct) > code_count and len(distinct) >= 0.95 * len(pairs):
            continue
        # A value seen once is trivially pure, so a mostly-unique partner
        # explains nothing. A lookup with one value per code is the exception.
        if (
            len(distinct) > code_count
            and len(pairs) / len(distinct) < _MIN_ROWS_PER_PARTNER_VALUE
        ):
            continue
        if sum(len(p) for p in partner_values) / len(pairs) > _MAX_PARTNER_LEN:
            continue
        codes_of: dict[str, set] = defaultdict(set)
        for code, value in pairs:
            codes_of[value].add(code)
        purity = sum(1 for c in codes_of.values() if len(c) == 1) / len(codes_of)
        if purity < _MIN_PURITY:
            continue
        by_code: dict[Any, Counter] = defaultdict(Counter)
        for code, value in pairs:
            by_code[code][value] += 1
        # Every code explained beats one value more pure.
        rank = (len(by_code) / code_count, purity)
        if best is None or rank > best[0]:
            best = (rank, partner, by_code)
    if best is None:
        return None
    _, partner, by_code = best
    shown = sorted(by_code, key=lambda code: -sum(by_code[code].values()))
    parts = [
        f"{code}: "
        + ", ".join(v for v, _ in by_code[code].most_common(_SHOWN_PER_CODE))
        + (", …" if len(by_code[code]) > _SHOWN_PER_CODE else "")
        for code in shown[:_SHOWN_CODES]
    ]
    return f"codes by {partner} — " + "; ".join(parts)


def value_notes(
    rows: list[dict[str, Any]],
    types: dict[str, str | None],
    *,
    unique: set[str] = frozenset(),
) -> dict[str, str | None]:
    """A note for every column of *types*; None when there is no evidence.

    Every column gets an entry, an all-null one too, so a stored note the
    data no longer supports is cleared. Array and document values are left
    out: they are neither codes nor markers. A column whose note fails is
    left out, keeping its stored note, without costing the others theirs.

    *unique* names columns profiling found unique, which are never codes.
    """
    rows = [
        {name: value for name, value in row.items() if _hashable(value)} for row in rows
    ]
    present = {name for row in rows for name in row}
    text_columns = [n for n in types if n in present and _is_text(types[n])]
    notes: dict[str, str | None] = {}
    for name, data_type in types.items():
        try:
            notes[name] = _column_note(rows, name, data_type, text_columns, unique)
        except Exception:
            logger.warning(
                "value note for %s could not be computed", name, exc_info=True
            )
    return notes


def _hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _column_note(
    rows: list[dict[str, Any]],
    name: str,
    data_type: str | None,
    text_columns: list[str],
    unique: set[str],
) -> str | None:
    values = [row.get(name) for row in rows if row.get(name) is not None]
    parts: list[str] = []
    if unit := unit_from_name(name, data_type):
        parts.append(f"unit from the name: {unit}")
    # Markers before the code list: clipping should cut codes, never a marker.
    parts.extend(missing_markers(values, data_type))
    if note := code_list_note(values, data_type):
        parts.append(note)
    if _is_text(data_type) and name not in unique:
        evidence = code_evidence(rows, name, [c for c in text_columns if c != name])
        if evidence:
            parts.append(evidence)
    text = "; ".join(parts)
    if len(text) > _MAX_NOTES_CHARS:
        text = text[: _MAX_NOTES_CHARS - 1].rstrip() + "…"
    return text or None
