# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The stored values a question names, for the ``retrieve`` tool to show.

A table block lists a few sample values per column. A question that names any
other value leaves the model to guess how it is stored, and ``= 'France'``
against a stored ``'FRANCE'`` runs, returns nothing, and reads as "none". The
model can look with ``run_sql``, but only if it thinks to, and each look costs
a turn and a query.

Profiling keeps the complete value list of the text columns it could read in
full (``catalog_column_value``). This looks the question up in the lists of
the tables a ``retrieve`` call shows and names what it finds under them:

    STORED VALUES named in the question:
    - "France": dw.NATION.N_NAME = 'FRANCE'
    - "medium boxes": dw.PART.P_CONTAINER has no value equal to it; closest is 'MED BOX'
    - "urgent": dw.ORDERS.O_PRIORITY has it only inside values like '1-URGENT'

Each kind is worded as what it is, because only the first supports an
equality filter on the stored spelling. No model call and no warehouse query
is made: the search is over the catalog, scoped to the tables shown, and
PII-tagged columns are never searched (see ``auto_ontology.dal.column_values``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.value_index import find_indexed_value_anchors

logger = logging.getLogger(__name__)

_HEADER = "STORED VALUES named in the question:"


@dataclass(frozen=True)
class StoredValues:
    """A STORED VALUES block, the tables it names, and the values it names.

    ``keys`` go into :attr:`ToolContext.shown_values` only once the block is
    known to be in the result, so one cut for space is named again later.
    """

    text: str
    tables: list[dict[str, Any]]
    keys: set[tuple[str, str, str]]


def _qualified(table: dict[str, Any]) -> str:
    return ".".join(p for p in (table.get("schema_name"), table.get("name")) if p)


def _search_text(ctx: ToolContext, query: str) -> str:
    """The question as asked, and the model's query when it adds to it.

    The question carries the literals; a query can carry one the model took
    from a clarification or an earlier result.
    """
    question = (ctx.question or "").strip()
    query = (query or "").strip()
    if not question:
        return query
    if not query or query.lower() in question.lower():
        return question
    return f"{question}\n{query}"


def _line(anchor: dict[str, str], tables: dict[str, dict[str, Any]]) -> str:
    table = tables.get(anchor["table_id"], {})
    column = f"{_qualified(table) or anchor['tbl']}.{anchor['col']}"
    phrase, value = anchor["phrase"], anchor["stored_value"]
    if anchor["kind"] == "contains":
        return (
            f'- "{phrase}": {column} has it only inside values like {value!r} '
            "(no value equals it)"
        )
    if anchor["kind"] == "similar":
        return f'- "{phrase}": {column} has no value equal to it; closest is {value!r}'
    return f'- "{phrase}": {column} = {value!r}'


def stored_value_lines(
    ctx: ToolContext, query: str, tables: list[dict[str, Any]]
) -> StoredValues | None:
    """The STORED VALUES block for *tables*, or None when it would be empty.

    A value already named earlier in the episode is not named again. A failed
    search returns None: the lines help, and the tables are the result.
    """
    by_id = {str(t["id"]): t for t in tables if t.get("id")}
    text = _search_text(ctx, query)
    if not by_id or not text:
        return None
    try:
        anchors = find_indexed_value_anchors(text, list(by_id.values()))
    except Exception:
        logger.warning("stored value lookup failed", exc_info=True)
        return None
    lines: list[str] = []
    named: dict[str, dict[str, Any]] = {}
    keys: set[tuple[str, str, str]] = set()
    for anchor in anchors:
        key = (anchor["table_id"], anchor["col"], anchor["stored_value"])
        if key in ctx.shown_values or key in keys or anchor["table_id"] not in by_id:
            continue
        keys.add(key)
        lines.append(_line(anchor, by_id))
        named[anchor["table_id"]] = by_id[anchor["table_id"]]
    if not lines:
        return None
    return StoredValues("\n".join([_HEADER, *lines]), list(named.values()), keys)


__all__ = ["StoredValues", "stored_value_lines"]
