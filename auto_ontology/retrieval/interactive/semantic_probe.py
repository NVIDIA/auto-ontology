# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the semantic layer already knows, for the clarify decision.

Two reads, both against Auto-Ontology's own store and never a connector, so a
caller that pays per database query or per question to the user gets them for
free:

- **Definitions**: the ReAct agent's information lookup run on the question's
  terms. A term the semantic layer defines needs no question.
- **Relationships**: the one-hop joins between the tables the terms resolved
  to. Two tables joined by a single key are settled; joined by several keys
  (an order's billing and shipping customer) they are a question to ask.
  Declared keys always count; semantic FKs count when the compile inferred
  them (``run_semantic_compilation(semantic_fks=...)``).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Iterable

from auto_ontology.dal.attributes import (
    fetch_attr_column_contexts,
    fetch_direct_join_edges,
)
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.information import information

logger = logging.getLogger(__name__)

_MAX_TERMS = 6
_MAX_TERM_CHARS = 700

_CONTEXT_BLOCK = """\
What Auto-Ontology's semantic layer defines for terms in the question. Use it like external \
knowledge: a definition or SQL shown here says what the term means, so do not ask the user to \
define it again. A term that is only named, with no definition or formula, is still unresolved:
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


def semantic_definitions(terms: Iterable[str], db_name: str | None) -> str:
    """The information lookup for each of *terms*, or ``""`` when none matched."""
    ctx = ToolContext(connectors=[], database_name=db_name, information_answers=True)
    blocks: list[str] = []
    for term in list(dict.fromkeys(t for t in terms if t))[:_MAX_TERMS]:
        try:
            found = information(ctx, term)
        except Exception:
            logger.warning("Semantic probe — lookup failed for %r", term, exc_info=True)
            continue
        if not found or found.startswith("No matches"):
            continue
        blocks.append(f'"{term}":\n{_clip(found, _MAX_TERM_CHARS)}')
    return "\n\n".join(blocks)


def join_relationships(
    resolved_hits: list[tuple[str, str, float, str]], db_name: str | None
) -> str:
    """One line per pair of resolved tables that join directly, or ``""``."""
    attr_ids = [hit_id for *_, hit_id in resolved_hits if hit_id]
    contexts = fetch_attr_column_contexts(attr_ids, database_name=db_name)
    terms_by_table: dict[str, list[str]] = defaultdict(list)
    for entity, *_, hit_id in resolved_hits:
        table_id = (contexts.get(hit_id) or {}).get("table_id")
        if table_id and entity not in terms_by_table[table_id]:
            terms_by_table[table_id].append(entity)
    if len(terms_by_table) < 2:
        return ""

    by_pair: dict[frozenset[str], list[dict[str, str]]] = defaultdict(list)
    for edge in fetch_direct_join_edges(list(terms_by_table)):
        by_pair[frozenset((edge["source_table_id"], edge["target_table_id"]))].append(
            edge
        )

    def _side(table_id: str, table: str) -> str:
        return f"{', '.join(repr(t) for t in terms_by_table[table_id])} ({table})"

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


def semantic_context(
    terms: Iterable[str],
    resolved_hits: list[tuple[str, str, float, str]],
    db_name: str | None,
) -> str:
    """The decide-prompt block, or ``""`` when the semantic layer adds nothing."""
    definitions = semantic_definitions(terms, db_name)
    try:
        relationships = join_relationships(resolved_hits, db_name)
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
