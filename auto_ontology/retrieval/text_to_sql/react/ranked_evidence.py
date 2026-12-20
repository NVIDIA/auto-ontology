# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Flag observable gaps in small ranked results without rewriting the query."""

from __future__ import annotations

import json
import re

from sqlglot import exp

from auto_ontology.retrieval.text_to_sql.agents.sql_execution import QueryResponse
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.replayable import response_rows

_RANKING_QUESTION = re.compile(
    r"\b(top|bottom|best|worst|largest|smallest|highest|lowest|fastest|slowest|rank(?:ed|ing)?)\b",
    re.IGNORECASE,
)
_INCLUDE_MISSING = re.compile(
    r"\b(?:include|including|keep|retain)\s+"
    r"(?:(?:rows|items|records|observations)\s+with\s+)?"
    r"(?:null|missing|unknown|unmeasured)\b",
    re.IGNORECASE,
)
_MAX_RESULTS = 100


def _rank_column(outputs: list[exp.Expression], key: exp.Expression) -> int | None:
    """A visible form of the first sort key, if the mapping is unambiguous."""
    if isinstance(key, exp.Literal) and key.is_int:
        position = int(key.this)
        return position - 1 if 1 <= position <= len(outputs) else None
    alias = (
        key.name.casefold() if isinstance(key, exp.Column) and not key.table else None
    )
    if alias is not None:
        aliases = [i for i, col in enumerate(outputs) if col.alias.casefold() == alias]
        if aliases:
            return aliases[0] if len(aliases) == 1 else None
    matches = []
    for i, col in enumerate(outputs):
        value = col.unalias().unnest()
        # A plain ROUND preserves NULL and is often displayed while sorting
        # on the more precise source measure. Do not assume that of other functions.
        if isinstance(value, exp.Round) and value != key:
            value = value.this.unnest()
        if value == key:
            matches.append(i)
    return matches[0] if len(matches) == 1 else None


def submit_rejection(
    ctx: ToolContext,
    statement: exp.Expression | None,
    response: QueryResponse,
    resubmit: str,
) -> str | None:
    """Give the model one review chance for visibly suspect ranked evidence."""
    if (
        ctx.ranked_evidence_checked
        or ctx.last_answer_attempt
        or response.sliced
        or not isinstance(statement, exp.Select)
        or not _RANKING_QUESTION.search(ctx.question)
    ):
        return None
    order, limit = statement.args.get("order"), statement.args.get("limit")
    size = limit.expression if isinstance(limit, exp.Limit) else None
    if (
        not isinstance(order, exp.Order)
        or not order.expressions
        or not isinstance(size, exp.Literal)
        or not size.is_int
        or not 1 <= int(size.this) <= _MAX_RESULTS
    ):
        return None
    outputs = statement.expressions
    records = response_rows(response)
    if not records or any(len(row) != len(outputs) for row in records):
        return None

    problems = []
    key = _rank_column(outputs, order.expressions[0].this)
    if (
        key is not None
        and not _INCLUDE_MISSING.search(ctx.question)
        and any(row[key] is None for row in records)
    ):
        problems.append(
            "The result includes NULL for the first ranking value. If the question "
            "asks for ranked measurements or values, exclude missing ranking values "
            "before ordering and allow fewer rows than the limit."
        )
    # Without a projected identifier, exact duplicate outputs can be distinct
    # ranked entities with equal display names and values. Do not flag those.
    has_id = any(
        isinstance(value, exp.Column)
        and (value.name.casefold() == "id" or value.name.casefold().endswith("_id"))
        for value in (c.unalias() for c in outputs)
    )
    if (
        has_id
        and statement.args.get("joins")
        and len({json.dumps(row, sort_keys=True) for row in records}) != len(records)
    ):
        problems.append(
            "The joined result repeats identical rows that include an identifier. "
            "If these are copies of the same ranked item, deduplicate at the "
            "requested evidence grain before applying the limit. Keep separate "
            "items with equal measurements."
        )
    if not problems:
        return None
    ctx.ranked_evidence_checked = True
    return (
        "Not accepted yet. Check the population of the ranked result:\n- "
        + "\n- ".join(problems)
        + f"\n{resubmit.capitalize()} with the corrected query; if these rows are "
        "intentional, explain why and submit again."
    )
