# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the semantic layer already knows about a question, for the clarify decision.

Two reads, both against Auto-Ontology's own store and never a connector, so a
caller that pays per database query or per question to the user gets them for
free:

- **Definitions**: the ReAct agent's information lookup run on the whole
  question. A term the semantic layer defines needs no question.
- **Relationships**: the one-hop joins between the tables of the column
  attributes the question matches. Two tables joined by a single key are
  settled; joined by several keys (an order's billing and shipping customer)
  they are a question to ask. Declared keys and semantic FKs both count.
"""

from __future__ import annotations

import logging
from collections import defaultdict

from auto_ontology.dal.attributes import (
    fetch_attr_column_contexts,
    fetch_direct_join_edges,
)
from auto_ontology.retrieval.text_to_sql.react.catalog import _meaning_hits
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.information import information
from auto_ontology.semantic.constants import LABEL_COLUMN_ATTRIBUTE

logger = logging.getLogger(__name__)

_MAX_DEFINITION_CHARS = 4000

_CONTEXT_BLOCK = """\
What Auto-Ontology's semantic layer defines for the question. Use it like external \
knowledge: a definition or SQL shown here says what a term means, so do not ask the user to \
define it again. A term of the question that is missing here, or only named with no \
definition or formula, is still unresolved:
{definitions}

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


def semantic_definitions(question: str, db_name: str | None) -> str:
    """The information lookup for *question*, or ``""`` when nothing matched."""
    try:
        found = information(_context(db_name), question)
    except Exception:
        logger.warning("Semantic probe — lookup failed", exc_info=True)
        return ""
    if not found or found.startswith("No matches"):
        return ""
    return _clip(found, _MAX_DEFINITION_CHARS)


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
    definitions = semantic_definitions(question, db_name)
    try:
        relationships = join_relationships(
            matched_attributes(question, db_name), db_name
        )
    except Exception:
        logger.warning("Semantic probe — join lookup failed", exc_info=True)
        relationships = ""
    if not definitions and not relationships:
        return ""
    logger.info(
        "Semantic probe — %d definition chars, relationships:\n%s",
        len(definitions),
        relationships or "None",
    )
    return _CONTEXT_BLOCK.format(
        definitions=definitions or "None",
        relationships=relationships or "None",
    )
