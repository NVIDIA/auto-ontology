# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Demote the primary key of a table that extends another to a foreign key.

A warehouse keeps several tables keyed by the same entity: ``customers`` and
``dim_customer``, ``orders`` and ``orders_clean``, ``product`` and
``product_details``. ``process_table`` gives every such key a ColumnAttribute
of its own, so each copy looks like a separate entity and nothing joins them.

This pass runs before semantic FK resolution. For every table keyed by one
column it shortlists the tables it may extend — by name, and by whether their
key's stored values hold its key's — and asks the LLM which, if any, it does.
A confirmed extension loses its key's ColumnAttributes, and its key column
gets a ``SEMANTIC_FK`` to the parent's key attribute in their place.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from auto_ontology.dal.attributes import (
    demote_extension_key,
    fetch_extension_candidates,
)
from auto_ontology.dal.term_families import (
    fetch_family_candidates,
    fetch_table_families,
)
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.embed import SemanticEmbedder
from auto_ontology.semantic.fk_values import contains, is_value_search_ambiguous
from auto_ontology.semantic.models import ExtensionParentSelection
from auto_ontology.semantic.visit_enter import KEY_DISTINCT_VALUES_LIMIT
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    invoke_with_structured_output,
)
from auto_ontology.utils.sample_values import (
    parse_sample_values,
    stringify_sample_values,
)

logger = logging.getLogger(__name__)

_WORKERS = 2
_SHORTLIST_SIZE = 5
_PROMPT_COLUMNS = 40

#: Name tokens that say how a table was derived, not which entity it holds.
_AFFIX_TOKENS = frozenset(
    {
        "dim", "fact", "v", "vw", "view", "stg", "staging", "clean", "cleaned",
        "ext", "extension", "detail", "details", "info", "enriched", "curated",
        "tbl", "table",
    }
)  # fmt: skip

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")

_SYSTEM_PROMPT = """\
You are a database schema expert. You will be given a table keyed by a single \
primary-key column and a list of candidate tables, each prefixed with its \
table_id. Decide whether the table extends one of the candidates.

A table extends a candidate when each of its rows describes a row of the \
candidate, so its primary key identifies the same entity rows as the \
candidate's primary key. Typical cases: a cleaned or curated copy, a view, a \
dimension built over a source table, a satellite or detail table holding extra \
attributes of the same entity.

Rules:
- A table that merely references the candidate through a foreign key, or holds \
an entity of its own (an order is not an extension of a customer), does NOT \
extend it.
- When two tables are copies of each other, the candidate is the more \
fundamental one: the source rather than the view, the base table rather than \
the detail table.
- Return the exact table_id of the candidate, or null if none fits.
- Do NOT guess. If unsure, return null.
"""


def _core_tokens(name: str) -> tuple[str, ...]:
    """*name*'s entity tokens: lowercased, affixes dropped, plurals singular."""
    tokens = _TOKEN_SPLIT.split(_CAMEL_BOUNDARY.sub("_", name).lower())
    core = []
    for token in tokens:
        if not token or token in _AFFIX_TOKENS:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        core.append(token)
    return tuple(core)


def _name_rank(table: dict[str, Any], parent: dict[str, Any]) -> int | None:
    """0 when the two names hold the same entity, 1 when *table* adds to it."""
    own = _core_tokens(table["table_name"])
    other = _core_tokens(parent["table_name"])
    if not own or not other:
        return None
    if own == other:
        return 0
    if set(other) < set(own):
        return 1
    return None


def _key_names_parent_entity(table: dict[str, Any], parent: dict[str, Any]) -> bool:
    """Whether *table*'s key names the parent's entity rather than its own.

    ``customer_id`` over ``customers.id`` only qualifies the parent's entity.
    ``driverStandingsId`` over ``drivers.driverId`` adds ``standing``: the key
    identifies the child's own rows, and its overlap with the parent's is the
    coincidence of two surrogate keys both running 1..N.
    """
    allowed = set(_core_tokens(parent["table_name"])) | set(
        _core_tokens(parent["pk_column"])
    )
    tokens = set(_core_tokens(table["pk_column"]))
    return bool(tokens) and tokens <= allowed


def _values_contained(table: dict[str, Any], parent: dict[str, Any]) -> bool:
    """Whether *parent*'s key values hold *table*'s, by stored values only.

    Values too short to tell apart — small integer ids, flags — coincide with
    every surrogate key, so they never count as evidence.
    """
    own = parse_sample_values(table.get("distinct_values"))
    other = parse_sample_values(parent.get("distinct_values"))
    if not own or not other:
        return False
    if is_value_search_ambiguous(table["pk_column"], own):
        return False
    return contains(own, other, limit=KEY_DISTINCT_VALUES_LIMIT)


def _are_twins(
    table_id: str, other_id: str, families: dict[str, set[tuple[str, str]]]
) -> bool:
    """Whether the two are copies of one table in different term families."""
    own = families.get(table_id) or set()
    other = families.get(other_id) or set()
    return any(
        base == other_base and family != other_family
        for family, base in own
        for other_family, other_base in other
    )


def shortlist_parents(
    table: dict[str, Any],
    candidates: list[dict[str, Any]],
    families: dict[str, set[tuple[str, str]]],
) -> list[dict[str, Any]]:
    """The tables *table* may extend, most likely first.

    *candidates* are rows of ``fetch_extension_candidates``; *families* maps a
    table id to its ``(family_id, base_name)`` memberships. A candidate is kept
    when its name holds the same entity as *table*'s, or adds nothing *table*'s
    lacks, or when its key's values hold *table*'s. An added-name match with no
    value evidence also needs a key naming the parent's entity: a key naming
    the child's own (``driverStandingsId`` over ``drivers.driverId``) identifies
    different rows. The table itself and its twins in other term families never
    are.
    """
    ranked: list[tuple[int, int, str, dict[str, Any]]] = []
    for parent in candidates:
        if parent["table_id"] == table["table_id"]:
            continue
        if _are_twins(table["table_id"], parent["table_id"], families):
            continue
        name_rank = _name_rank(table, parent)
        by_values = _values_contained(table, parent)
        if name_rank is None and not by_values:
            continue
        if (
            name_rank == 1
            and not by_values
            and not _key_names_parent_entity(table, parent)
        ):
            continue
        ranked.append(
            (
                name_rank if name_rank is not None else 2,
                0 if by_values else 1,
                parent["table_name"],
                # Stale lists still shortlist a parent, but the model is told
                # of containment only when both lists are current.
                {
                    **parent,
                    "values_contained": by_values
                    and not table.get("distinct_values_stale")
                    and not parent.get("distinct_values_stale"),
                },
            )
        )
    ranked.sort(key=lambda item: item[:3])
    return [parent for *_, parent in ranked[:_SHORTLIST_SIZE]]


def accept_extensions(decisions: dict[str, str]) -> dict[str, str]:
    """The child -> parent *decisions* safe to apply together.

    A table picked as a parent keeps its key, so a child whose parent is itself
    a child is refused — which covers both a mutual pick and a chain.
    """
    return {
        child: parent for child, parent in decisions.items() if parent not in decisions
    }


def _describe_table(row: dict[str, Any], columns: list[str]) -> str:
    schema = row.get("schema_name")
    name = f"{schema}.{row['table_name']}" if schema else row["table_name"]
    lines = [
        f"Table: {name}",
        f"Description: {row.get('description') or '(none)'}",
        f"Primary key: {row['pk_column']} ({row.get('data_type') or ''})",
    ]
    # Stale values are a hint for the shortlist, not evidence for the model.
    lowest = (
        None
        if row.get("distinct_values_stale")
        else stringify_sample_values(row.get("distinct_values"), max_len=30)
    )
    if lowest:
        lines.append(f"Lowest key values: {', '.join(lowest)}")
    if columns:
        shown = columns[:_PROMPT_COLUMNS]
        more = (
            f" (+{len(columns) - len(shown)} more)" if len(columns) > len(shown) else ""
        )
        lines.append(f"Columns: {', '.join(shown)}{more}")
    return "\n".join(lines)


def _llm_pick_parent(
    table: dict[str, Any],
    shortlist: list[dict[str, Any]],
    columns: dict[str, list[str]],
) -> ExtensionParentSelection | None:
    """The shortlisted parent the LLM confirms, or ``None``."""
    blocks = []
    for parent in shortlist:
        marker = (
            " [key values contain this table's]" if parent["values_contained"] else ""
        )
        blocks.append(
            f"table_id={parent['table_id']}{marker}\n"
            + _describe_table(parent, columns.get(parent["table_id"], []))
        )
    human_text = (
        f"{_describe_table(table, columns.get(table['table_id'], []))}\n\n"
        "Candidate tables:\n\n" + "\n\n".join(blocks) + "\n\n"
        "Which candidate, if any, does this table extend? "
        "Return its exact table_id, or null."
    )
    result = invoke_with_structured_output(
        get_llm_client(temperature=0.0),
        [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=human_text)],
        ExtensionParentSelection,
    )
    if result is None or not result.parent_table_id:
        return None
    if result.parent_table_id not in {p["table_id"] for p in shortlist}:
        logger.warning(
            "resolve_extension_tables: LLM returned unknown table id %r for %s "
            "— discarding",
            result.parent_table_id,
            table["table_name"],
        )
        return None
    return result


def resolve_extension_tables(
    database_name: str, embedder: SemanticEmbedder | None = None
) -> int:
    """Demote the keys of the tables of *database_name* that extend another.

    Returns the number of tables whose key now references their parent's.
    """
    candidates = fetch_extension_candidates(database_name)
    children = [
        row for row in candidates if row["attribute_ids"] and not row["protected"]
    ]
    if not children:
        logger.info("resolve_extension_tables: no candidate tables")
        return 0

    families: dict[str, set[tuple[str, str]]] = {}
    for row in fetch_table_families(database_name):
        families.setdefault(row["table_id"], set()).add(
            (row["family_id"], row["base_name"])
        )
    columns = {
        row["table_id"]: list(row.get("columns") or [])
        for row in fetch_family_candidates(database_name)
    }
    by_id = {row["table_id"]: row for row in candidates}

    work = [
        (table, shortlist)
        for table in children
        if (shortlist := shortlist_parents(table, candidates, families))
    ]
    logger.info(
        "resolve_extension_tables: %d of %d table(s) have a possible parent",
        len(work),
        len(children),
    )

    decisions: dict[str, str] = {}
    rationales: dict[str, str] = {}

    def _decide(table: dict[str, Any], shortlist: list[dict[str, Any]]) -> None:
        if is_cancelled():
            return
        try:
            picked = _llm_pick_parent(table, shortlist, columns)
        except Exception:
            logger.exception(
                "resolve_extension_tables: LLM failed for %s", table["table_name"]
            )
            return
        if picked is not None:
            decisions[table["table_id"]] = picked.parent_table_id
            rationales[table["table_id"]] = picked.rationale.strip()

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        for future in as_completed(
            [pool.submit(_decide, table, shortlist) for table, shortlist in work]
        ):
            future.result()

    accepted = accept_extensions(decisions)
    for child in sorted(decisions.keys() - accepted.keys()):
        logger.info(
            "resolve_extension_tables: %s -> %s refused — the parent is itself "
            "an extension",
            by_id[child]["table_name"],
            by_id[decisions[child]]["table_name"],
        )

    demoted = 0
    for child, parent in sorted(accepted.items()):
        if is_cancelled():
            logger.info("resolve_extension_tables: cancelled")
            break
        table = by_id[child]
        try:
            deleted = demote_extension_key(
                table["pk_column_id"],
                table["attribute_ids"],
                by_id[parent]["key_attribute_id"],
                rationale=rationales.get(child) or None,
            )
        except ValueError:
            logger.warning(
                "resolve_extension_tables: %s -> %s not applied",
                table["table_name"],
                by_id[parent]["table_name"],
                exc_info=True,
            )
            continue
        if not deleted:
            continue
        demoted += 1
        logger.info(
            "resolve_extension_tables: %s.%s now references %s — %s",
            table["table_name"],
            table["pk_column"],
            by_id[parent]["table_name"],
            rationales.get(child) or "LLM decision",
        )
        if embedder is None:
            continue
        for attribute_id in deleted:
            try:
                embedder.vdb.delete_by_id(attribute_id)
            except Exception:
                logger.warning(
                    "resolve_extension_tables: removing attribute %s from the "
                    "VDB failed",
                    attribute_id,
                    exc_info=True,
                )

    logger.info("resolve_extension_tables: %d table(s) demoted", demoted)
    return demoted
