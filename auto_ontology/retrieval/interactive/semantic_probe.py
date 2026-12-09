# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the semantic layer already knows about a question, for the clarify decision.

Two reads, both against Auto-Ontology's own store and never a connector, so a
caller that pays per database query or per question to the user gets them for
free:

- **Definitions**: the ReAct agent's information lookup run on the whole
  question. A term the semantic layer defines needs no question.
- **Descriptions**: the stored descriptions, unclipped, of the columns and
  tables that lookup matched -- a JSONB column's lists its fields.
- **Relationships**: the one-hop joins between the tables of the column
  attributes the question matches. Two tables joined by a single key are
  settled; joined by several keys (an order's billing and shipping customer)
  they are a question to ask. Declared keys and semantic FKs both count.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal.attributes import (
    fetch_attr_column_contexts,
    fetch_direct_join_edges,
)
from auto_ontology.dal.datasources import fetch_tables_and_columns_by_node_ids
from auto_ontology.retrieval.text_to_sql.react import jsonb_render
from auto_ontology.retrieval.text_to_sql.react.catalog import _meaning_hits
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.information import (
    render_hits,
    search_hits,
)
from auto_ontology.semantic.constants import LABEL_COLUMN_ATTRIBUTE

logger = logging.getLogger(__name__)

_MAX_DEFINITION_CHARS = 4000

_CONTEXT_BLOCK = """\
What Auto-Ontology's semantic layer defines for the question. Use it like external \
knowledge: a definition or SQL shown here says what a term means, so do not ask the user to \
define it again. A term of the question that is missing here, or only named with no \
definition or formula, is still unresolved:
{definitions}

Full descriptions of the columns and tables the question matches. A field, value or \
meaning described here is known, so do not ask the user about it:
{descriptions}

How the entities in the question are related:
{relationships}

When an entry above says two entities can be related in more than one way, and the question, \
external knowledge and prior clarifications do not say which one is meant, ask which \
relationship the user means, in business terms (for example "the customer who placed the \
order, or the one it ships to?"), never naming tables or columns. A single relationship is \
settled: do not ask about it.

"""


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _context(db_name: str | None) -> ToolContext:
    return ToolContext(connectors=[], database_name=db_name, information_answers=True)


def question_hits(question: str, db_name: str | None) -> list[dict[str, Any]]:
    """What the information lookup finds for *question*; ``[]`` when it fails."""
    try:
        return search_hits(_context(db_name), question)
    except Exception:
        logger.warning("Semantic probe — lookup failed", exc_info=True)
        return []


def semantic_definitions(
    question: str, db_name: str | None, hits: list[dict[str, Any]]
) -> str:
    """The information lookup's *hits* for *question*, or ``""`` when none."""
    if not hits:
        return ""
    try:
        found = render_hits(_context(db_name), question, hits, catalog_only=True)
    except Exception:
        logger.warning("Semantic probe — rendering the lookup failed", exc_info=True)
        return ""
    if not found or found.startswith("No matches"):
        return ""
    return _clip(found, _MAX_DEFINITION_CHARS)


def matched_descriptions(hits: list[dict[str, Any]], db_name: str | None) -> str:
    """The stored descriptions, whole, of the columns and tables among *hits*.

    A column attribute stands for its column. Columns and tables outside
    *db_name* and ones with no description are left out.
    """
    column_ids = [str(h["id"]) for h in hits if h.get("label") == Labels.COLUMN]
    attr_ids = [str(h["id"]) for h in hits if h.get("label") == LABEL_COLUMN_ATTRIBUTE]
    if attr_ids:
        contexts = fetch_attr_column_contexts(attr_ids, database_name=db_name)
        column_ids += [str(c["col_id"]) for c in contexts.values() if c.get("col_id")]
    table_ids = [str(h["id"]) for h in hits if h.get("label") == Labels.TABLE]
    if not column_ids and not table_ids:
        return ""
    tables, columns, _ = fetch_tables_and_columns_by_node_ids(
        list(dict.fromkeys(table_ids + column_ids))
    )

    def _here(row: dict[str, Any]) -> bool:
        return not db_name or row.get("database_name") == db_name

    lines: list[str] = []
    for row in tables.to_dict("records"):
        description = str(row.get("description") or "").strip()
        if description and _here(row):
            lines.append(f"- TABLE {row['table_name']}: {description}")
    wanted = set(column_ids)
    for row in columns.to_dict("records"):
        description = str(row.get("description") or "").strip()
        if str(row["id"]) in wanted and description and _here(row):
            head = (
                f"- {row['table_name']}.{row['column_name']} "
                f"({row.get('data_type') or '?'}): "
            )
            json_keys = jsonb_render.parse(description, row.get("data_type"))
            if json_keys is None:
                lines.append(head + description.replace("\n", "\n    "))
                continue
            keys = jsonb_render.key_lines(
                str(row["column_name"]),
                row.get("data_type"),
                json_keys,
                lambda text: text,
            )
            lines.append("\n".join([head + json_keys.summary, *keys]))
    return "\n".join(dict.fromkeys(lines))


def matched_attributes(question: str, db_name: str | None) -> list[tuple[str, str]]:
    """``(attribute name, attribute id)`` for each column attribute *question* matches."""
    hits = _meaning_hits(_context(db_name), question, [LABEL_COLUMN_ATTRIBUTE])
    ids = [str(h["id"]) for h in hits if h.get("label") == LABEL_COLUMN_ATTRIBUTE]
    contexts = fetch_attr_column_contexts(ids, database_name=db_name)
    return [
        (contexts[attr_id]["attr_name"] or attr_id, attr_id)
        for attr_id in dict.fromkeys(ids)
        if attr_id in contexts
    ]


def join_relationships(attributes: list[tuple[str, str]], db_name: str | None) -> str:
    """One line per pair of the attributes' tables that join directly, or ``""``."""
    contexts = fetch_attr_column_contexts(
        [attr_id for _, attr_id in attributes], database_name=db_name
    )
    names_by_table: dict[str, list[str]] = defaultdict(list)
    for name, attr_id in attributes:
        table_id = (contexts.get(attr_id) or {}).get("table_id")
        if table_id and name not in names_by_table[table_id]:
            names_by_table[table_id].append(name)
    if len(names_by_table) < 2:
        return ""

    by_pair: dict[frozenset[str], list[dict[str, str]]] = defaultdict(list)
    for edge in fetch_direct_join_edges(list(names_by_table)):
        by_pair[frozenset((edge["source_table_id"], edge["target_table_id"]))].append(
            edge
        )

    def _side(table_id: str, table: str) -> str:
        return f"{', '.join(repr(n) for n in names_by_table[table_id])} ({table})"

    lines: list[str] = []
    for edges in by_pair.values():
        first = edges[0]
        sides = (
            f"{_side(first['source_table_id'], first['source_table'])} and "
            f"{_side(first['target_table_id'], first['target_table'])}"
        )
        keys = "; ".join(
            f"{e['source_table']}.{e['source_column']} = "
            f"{e['target_table']}.{e['target_column']}"
            for e in edges
        )
        if len(edges) == 1:
            lines.append(f"- {sides}: one relationship, {keys}")
        else:
            lines.append(f"- {sides}: can be related in {len(edges)} ways, {keys}")
    return "\n".join(sorted(lines))


def semantic_context(question: str, db_name: str | None) -> str:
    """The decide-prompt block for *question*, or ``""`` when the layer adds nothing."""
    hits = question_hits(question, db_name)
    definitions = semantic_definitions(question, db_name, hits)
    try:
        descriptions = matched_descriptions(hits, db_name)
    except Exception:
        logger.warning("Semantic probe — description lookup failed", exc_info=True)
        descriptions = ""
    try:
        relationships = join_relationships(
            matched_attributes(question, db_name), db_name
        )
    except Exception:
        logger.warning("Semantic probe — join lookup failed", exc_info=True)
        relationships = ""
    if not definitions and not descriptions and not relationships:
        return ""
    logger.info(
        "Semantic probe — %d definition chars, %d description chars, relationships:\n%s",
        len(definitions),
        len(descriptions),
        relationships or "None",
    )
    return _CONTEXT_BLOCK.format(
        definitions=definitions or "None",
        descriptions=descriptions or "None",
        relationships=relationships or "None",
    )
