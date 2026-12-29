# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample values taken from column descriptions instead of the warehouse.

Some catalogs document a column's values in its description (``… Possible
values: Minor, Moderate, Severe.``, ``… Example: 13 Sep 2024.``). With the
``description_sample_values_enabled`` flag on, the FK-detection call names
those values and the passages listing them (``DescriptionValues``); this
module stores the values as the column's ``sample_values`` and removes the
passages from its description.
"""

from __future__ import annotations

import logging
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence

from auto_ontology.dal.datasources import (
    replace_column_descriptions,
    store_column_sample_values,
)
from auto_ontology.dal.session import write_transaction
from auto_ontology.semantic.models import DescriptionValues
from auto_ontology.utils.sample_values import dump_sample_values

logger = logging.getLogger(__name__)

_INTEGER_TYPE = re.compile(r"\b(?:int|integer|bigint|smallint|tinyint|int[248])\b")
_NUMERIC_TYPE = re.compile(
    r"\b(?:real|float[48]?|double|numeric|decimal|number|money)\b"
)
# Stands in for a removed passage until its boundary is tidied. A NUL never
# occurs in catalog text.
_REMOVED = "\x00"
# A removed passage (or a run of adjacent ones) with the spaces and periods
# around it: only these are rewritten, so text elsewhere keeps its own.
_REMOVED_SPAN = re.compile(rf"[\s.]*{_REMOVED}(?:[\s.]*{_REMOVED})*[\s.]*")


def strip_value_text(description: str, passages: Sequence[str]) -> str | None:
    """*description* without every occurrence of *passages*.

    ``None`` when no passage occurs in it verbatim: the model's copy is the
    only evidence of what to remove, and a near-miss is left alone rather
    than guessed at.
    """
    stripped = description
    for passage in sorted({p.strip() for p in passages if p.strip()}, key=len)[::-1]:
        stripped = stripped.replace(passage, _REMOVED)
    if _REMOVED not in stripped:
        return None

    def _tidy(match: re.Match[str]) -> str:
        at_start = match.start() == 0
        at_end = match.end() == len(stripped)
        period = "." if "." in match.group() and not at_start else ""
        space = "" if at_start or at_end else " "
        return period + space

    return _REMOVED_SPAN.sub(_tidy, stripped)


def typed_values(values: Sequence[str], data_type: str | None) -> list[Any]:
    """*values* as numbers when the column is numeric and every value reads as one.

    Profiled samples keep the warehouse's types, and readers tell a numeric
    column from a text one holding digits by them, so a ``BIGINT`` column
    documented as ``Possible values: 5.0, 10.0`` stores ``[5, 10]``.
    """
    lowered = (data_type or "").lower()
    is_integer = bool(_INTEGER_TYPE.search(lowered))
    if not is_integer and not _NUMERIC_TYPE.search(lowered):
        return list(values)
    numbers: list[Any] = []
    for value in values:
        try:
            number = Decimal(value.strip())
        except InvalidOperation:
            return list(values)
        if not number.is_finite():
            return list(values)
        if is_integer and number == number.to_integral_value():
            numbers.append(int(number))
            continue
        as_float = float(number)
        if Decimal(repr(as_float)) != number:
            return list(values)
        numbers.append(as_float)
    return numbers


def apply_description_values(
    table: dict[str, Any],
    columns: list[dict[str, Any]],
    entries: Sequence[DescriptionValues],
    pii_columns: set[str],
) -> None:
    """Store *entries* as sample values and remove their passages from descriptions.

    PII-tagged and JSON columns are skipped. *columns* (the table context) is
    updated in place, so the rest of the table's compilation sees the stored
    values and the shortened descriptions.
    """
    by_name = {col["name"]: col for col in columns if col.get("name")}
    samples: dict[str, list[Any]] = {}
    replacements: dict[str, tuple[str, str]] = {}
    for entry in entries:
        col = by_name.get(entry.column_name)
        if col is None or entry.column_name in pii_columns:
            continue
        if "json" in str(col.get("data_type") or "").lower():
            continue
        samples[entry.column_name] = typed_values(entry.values, col.get("data_type"))
        own = col.get("own_description")
        if own:
            stripped = strip_value_text(own, entry.value_text)
            if stripped is not None:
                replacements[entry.column_name] = (own, stripped)

    if not samples:
        return
    table_id = table["id"]
    with write_transaction():
        store_column_sample_values(table_id, samples)
        written = set(replace_column_descriptions(table_id, replacements))

    for name, values in samples.items():
        by_name[name]["sample_values"] = dump_sample_values(values)
    for name in written:
        new = replacements[name][1]
        by_name[name]["own_description"] = new
        by_name[name]["description"] = new
    logger.info(
        "[%s] sample values taken from %d column description(s); %d shortened",
        table["name"],
        len(samples),
        len(written),
    )
