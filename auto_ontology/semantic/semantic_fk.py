# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve SEMANTIC_FK edges after taxonomy compilation.

Algorithm
---------
1. Find every Column node that has no SEMANTIC_FK edge and no HAS_ATTRIBUTE
   edge (i.e. a FK column that the taxonomy pass skipped). A column with its
   own attribute is added when profiling marked it unique but the full column
   repeats: the sample missed a child table's FK (``parties.case_id``). It is
   re-marked not unique first, so it is no longer offered as a target.
2. For each such column:
   a. **Declared FK fast path** — if a FOREIGN_KEY edge already exists in the
      graph, look up the ColumnAttribute attached to the target Column and
      create SEMANTIC_FK directly. A declared FK that targets *the column
      itself* is rejected; one that targets another column of the same table
      is a self-reference (``posts.parent_id → posts.id``) and is kept.
   b. **Inferred** — otherwise, search the *semantic* VDB for ColumnAttributes
      whose names and descriptions resemble the column, let the LLM pick one,
      and confirm the pick by comparing the two columns' ascending distinct
      values (``semantic.fk_values``); the other hits are tried in distance
      order when the pick fails. A hit other than the LLM's pick, or a pick
      whose stored values cannot be compared, is taken only when the full
      columns' containment holds. Below that, the LLM's pick alone still stands
      when the names share a word and its values match far more often than
      chance would (``_beats_chance``): sampled data drops parent rows. Text
      with surrounding whitespace is compared trimmed, here and in the join
      check. When no hit is confirmed, every key column
      whose stored values hold the FK's is shortlisted and the LLM picks from
      that list instead. Neither path offers another term family's copy of a
      table the column's own family has. A key on the column's own table is
      offered marked as a self-reference, and only the LLM's explicit pick of
      it is accepted — the distance-order fallback never lands there, since a
      table's own dense ``id`` holds nearly any integer FK's values. For the
      same reason the fallback is skipped altogether for a column whose values
      are all very short (``1..16``): only the LLM's pick can stand.
   c. **Validated** — an inferred edge is stored only when joining the two
      columns returns a row.
   d. **Guarded against coincidental values** — when the target key holds
      nearly every integer in the FK's range, containment would hold whatever
      the FK referred to (``products.prod_category_id`` in a dense
      ``customers.cust_id``). If the two names also share no word, the edge is
      stored only when an LLM shown names and descriptions, but no values,
      judges that the column refers to the target.

``PREVENT_SEMANTIC_FK_DB_QUERIES`` turns off everything that queries the
warehouse — on-demand probes, the value-only fallback, the join check and the
coincidence guard — leaving the LLM's vector-search pick unconfirmed.
"""

from __future__ import annotations

import logging
import math
import numbers
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from sqlglot import exp

from auto_ontology.connectors import get_connectors
from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.dal.attributes import (
    fetch_attr_column_contexts,
    fetch_profiled_unique_attributed_columns,
    fetch_semantic_fk_join_groups,
    fetch_value_key_candidates,
    find_column_attribute_by_column_id,
    find_unlinked_fk_columns,
    merge_semantic_fk,
    set_semantic_fk_join_default,
)
from auto_ontology.dal.datasources import (
    store_column_distinct_values,
    store_column_uniqueness,
)
from auto_ontology.dal.term_families import fetch_table_families
from auto_ontology.infra.feature_flags import is_semantic_fk_db_query_prevented
from auto_ontology.semantic.fk_values import (
    MIN_CONTAINMENT,
    containment,
    is_padded,
    is_value_search_ambiguous,
)
from auto_ontology.semantic.visit_enter import (
    KEY_DISTINCT_VALUES_LIMIT,
    execute_capped,
    probe_ascending_distinct_values,
)
from auto_ontology.utils.embedding import EmbedParams
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    invoke_with_structured_output,
)
from auto_ontology.utils.model_config import resolve
from auto_ontology.utils.retriever import Retriever
from auto_ontology.utils.sample_values import (
    parse_sample_values,
    stringify_sample_values,
)
from auto_ontology.semantic.models import (
    FkHitSelection,
    FkMeaningJudgement,
    SemanticFkJoinDefaultSelection,
)
from auto_ontology.vdb import get_semantic_vdb

logger = logging.getLogger(__name__)

_EMBED_ENDPOINT = resolve("EMBED", "ENDPOINT")
_EMBED_MODEL = resolve("EMBED", "MODEL")
_NVIDIA_API_KEY = resolve("EMBED", "API_KEY")
_WORKERS = 2
_SYSTEM_PROMPT = """\
You are a database schema expert. You will be given a foreign-key column \
description and a list of candidate primary-key columns retrieved from a \
vector search. Each candidate is prefixed with its unique column_id. \
Your task is to decide which candidate (if any) is the column that the \
foreign key references.

Rules:
- Return the exact column_id of the best matching candidate, or null if none fit.
- Only pick a candidate when you are confident it is the PK being referenced.
- A candidate marked [same table] is a self-reference: rows pointing at other \
rows of the same entity (a parent, a manager, an accepted answer). Pick it only \
when the column's name or description says so.
- Do NOT guess. If unsure, return null.
"""
_VALUE_SYSTEM_PROMPT = """\
You are a database schema expert. A foreign-key column's name matched no \
primary key, so candidate key columns were found by their values instead: each \
candidate, prefixed with its unique column_id, holds most of the foreign key's \
lowest distinct values. Shared values alone can be a coincidence — consecutive \
ids and short codes overlap across unrelated tables.

Rules:
- Pick a candidate only when its table is plausibly the entity the foreign key \
refers to, judging by names, descriptions and values together.
- A candidate marked [same table] is a self-reference: rows pointing at other \
rows of the same entity (a parent, a manager, an accepted answer). Pick it only \
when the column's name or description says so — the table's own key holds most \
of its integer columns' values.
- Return the exact column_id of that candidate, or null if none is plausible.
- Do NOT guess. If unsure, return null.
"""
# Candidates the value-only search hands the LLM.
_VALUE_SHORTLIST_SIZE = 5
# Share of the integers in a FK's value range the target key holds, at or above
# which the FK's values would be contained whatever they referred to.
_DENSE_KEY_SHARE = 0.9
# Below MIN_CONTAINMENT, the LLM's pick still stands when its names share a
# word and its matches are too many to be chance: sampled data drops parent
# rows, so ``parties.case_id`` finds only 1% of its values in
# ``collisions.case_id`` — where chance would find none. The binomial tail
# P(at least the matches seen | chance) has to fall below this.
_CHANCE_P_VALUE = 1e-6
# Chance assumes FK values spread evenly over their range; auto-increment
# columns crowd low and overlap more, so the share also has to beat chance
# by this factor.
_CHANCE_FACTOR = 3.0
# A match or two may be a typo or a shared sentinel (``0``, ``-1``).
_MIN_MATCHED_VALUES = 3
# Text values at least this long, and not all digits, almost never coincide
# (hashes, ``nm0000288``); shorter codes (``U001``) do.
_DISTINCTIVE_TEXT_LENGTH = 8
# Words every key name may carry; sharing one says nothing about the entity.
_GENERIC_NAME_WORDS = frozenset(
    {"id", "ids", "key", "pk", "fk", "code", "no", "num", "number", "the", "of"}
)
# Last words that mark a column as an identifier, and so a possible foreign key.
_IDENTIFIER_WORDS = frozenset({"id", "ids", "key", "code", "no", "num", "ref", "fk"})
_NAME_SPLIT = re.compile(r"[^a-z0-9]+")
_NAME_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_MEANING_SYSTEM_PROMPT = """\
You check one inferred foreign key in a relational database. Judge by meaning \
only: the names and descriptions given. No data values are shown on purpose: \
the target key holds nearly every value in the foreign key's range, so the \
values would overlap whatever the column referred to.

Decide whether each value of the source column identifies one row of the \
target table, the way a foreign key does. A column named after a role (a \
winner, a captain, a manager) can still point at the entity that plays the role.
"""

_JOIN_DEFAULT_SYSTEM_PROMPT = """\
You are choosing the default foreign-key relationship used to join two database
tables. Several columns on the same source table reference the same target column,
but each column can represent a different business role.

Choose the relationship that most naturally represents an unqualified join between
the source and target tables. Return exactly one supplied source_column_id. Return
null only when the schema context is genuinely insufficient. Never invent an ID.
"""


def resolve_semantic_fks(database_name: str) -> int:
    """Create SEMANTIC_FK edges for all unlinked FK columns.

    Runs after the taxonomy while-loop in ``compile_semantic_layer``.
    Returns the total number of SEMANTIC_FK edges created.
    """
    created = _resolve_semantic_fks(database_name)
    select_semantic_fk_join_defaults(database_name)
    return created


def _resolve_semantic_fks(database_name: str) -> int:
    """Create missing semantic FK edges before default selection."""
    prevented = is_semantic_fk_db_query_prevented()
    connector = None if prevented else _resolve_connector(database_name)
    candidates = find_unlinked_fk_columns(database_name)
    if connector is not None:
        candidates += _repeating_attributed_columns(database_name, connector)
    if not candidates:
        logger.info("resolve_semantic_fks: no unlinked FK columns found")
        return 0

    logger.info(
        "resolve_semantic_fks: %d candidate column(s) to process", len(candidates)
    )

    declared_written = 0
    total_candidates = len(candidates)
    llm_queue: list[tuple[int, dict[str, Any]]] = []

    def _log_start(index: int, col: dict[str, Any]) -> None:
        logger.info(
            "Resolving semantic FK edges… (%d/%d): %s.%s",
            index,
            total_candidates,
            col.get("table_name"),
            col.get("name"),
        )

    for index, col in enumerate(candidates, start=1):
        fk_target_col_id: str | None = col.get("fk_target_col_id")
        if fk_target_col_id:
            if fk_target_col_id == col["id"]:
                _log_start(index, col)
                logger.debug(
                    "resolve_semantic_fks [declared]: %s.%s declared FK targets "
                    "itself — rejecting",
                    col.get("table_name"),
                    col.get("name"),
                )
                continue
            attr_id = find_column_attribute_by_column_id(fk_target_col_id)
            if attr_id:
                _log_start(index, col)
                # merge_semantic_fk refuses (and logs) a cross-database edge on
                # its own -- should be structurally impossible for a declared
                # FK, whose target is always a column in the same connected
                # database, but treat "not written" the same as "no attribute
                # found" rather than assume.
                if merge_semantic_fk(col["id"], attr_id):
                    declared_written += 1
                    logger.debug(
                        "resolve_semantic_fks [declared]: %s.%s → attr %s",
                        col.get("table_name"),
                        col.get("name"),
                        attr_id,
                    )
                else:
                    llm_queue.append((index, col))
            else:
                logger.debug(
                    "resolve_semantic_fks [declared]: target column %s has no ColumnAttribute — queuing for LLM",
                    fk_target_col_id,
                )
                llm_queue.append((index, col))
        else:
            llm_queue.append((index, col))

    logger.info(
        "resolve_semantic_fks: %d declared FK(s) resolved; %d queued for inference",
        declared_written,
        len(llm_queue),
    )

    if not llm_queue:
        return declared_written

    retriever = _build_retriever(database_name)
    if retriever is None:
        logger.warning(
            "resolve_semantic_fks: EMBED_API_KEY not set — skipping LLM/VDB path "
            "for %d column(s)",
            len(llm_queue),
        )
        return declared_written
    keys: _KeyIndex | None = None
    if prevented:
        logger.info(
            "resolve_semantic_fks: PREVENT_SEMANTIC_FK_DB_QUERIES is set — "
            "inferred FKs are neither confirmed by values nor validated by a join"
        )
    elif connector is not None:
        keys = _KeyIndex(database_name, connector)

    families = _Families(fetch_table_families(database_name))
    inferred_written = 0

    def _resolve_one(index: int, col: dict[str, Any]) -> bool:
        _log_start(index, col)
        try:
            attr_id = _resolve_via_vdb(col, retriever, database_name, keys, families)
            if attr_id and keys is not None:
                if not _join_returns_rows(keys, col, attr_id):
                    return False
                if not _passes_coincidence_guard(keys, col, attr_id):
                    return False
            # The VDB where-filter already scopes hits to database_name, but
            # it's a query-time filter over a collection shared by every
            # ingested database, not physical isolation -- the same shape of
            # mechanism that let Term nodes leak across databases elsewhere.
            # merge_semantic_fk verifies against the catalog before writing
            # rather than trust the filter alone, and logs its own rejection.
            if attr_id and merge_semantic_fk(col["id"], attr_id):
                logger.debug(
                    "resolve_semantic_fks [resolved]: %s.%s → attr %s",
                    col.get("table_name"),
                    col.get("name"),
                    attr_id,
                )
                return True
        except Exception:
            logger.exception(
                "resolve_semantic_fks [llm]: unexpected error for column %s",
                col.get("id"),
            )
        return False

    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        futures = {
            pool.submit(_resolve_one, index, col): col for index, col in llm_queue
        }
        for future in as_completed(futures):
            if future.result():
                inferred_written += 1

    total = declared_written + inferred_written
    logger.info(
        "resolve_semantic_fks: done — %d declared + %d inferred = %d total "
        "SEMANTIC_FK edge(s)",
        declared_written,
        inferred_written,
        total,
    )
    return total


def select_semantic_fk_join_defaults(database_name: str) -> int:
    """Persist exactly one join-path default for every semantic FK group."""
    rows = fetch_semantic_fk_join_groups(database_name)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["source_table_id"], row["target_attribute_id"])
        grouped.setdefault(key, []).append(row)

    ambiguous = [group for group in grouped.values() if len(group) > 1]
    llm = None
    if ambiguous:
        try:
            llm = get_llm_client()
        except EnvironmentError:
            logger.warning(
                "Semantic FK join-default selection has no configured LLM; "
                "using deterministic fallbacks for %d group(s)",
                len(ambiguous),
            )
        except Exception:
            logger.exception(
                "Semantic FK join-default client initialization failed; "
                "using deterministic fallbacks for %d group(s)",
                len(ambiguous),
            )

    for (source_table_id, target_attribute_id), group in grouped.items():
        selected_column_id = group[0]["source_column_id"]
        if len(group) > 1:
            llm_selected = _select_join_default_with_llm(group, llm)
            if llm_selected is None:
                selected_column_id = _deterministic_join_default(group)
                logger.warning(
                    "Semantic FK join-default selection fell back to %s for %s -> %s",
                    selected_column_id,
                    group[0]["source_table_name"],
                    group[0]["target_table_name"],
                )
            else:
                selected_column_id = llm_selected

        set_semantic_fk_join_default(
            source_table_id,
            target_attribute_id,
            selected_column_id,
        )
        logger.info(
            "Semantic FK join default: %s.%s -> %s.%s",
            group[0]["source_table_name"],
            next(
                row["source_column_name"]
                for row in group
                if row["source_column_id"] == selected_column_id
            ),
            group[0]["target_table_name"],
            group[0]["target_column_name"],
        )

    return len(grouped)


def _select_join_default_with_llm(
    group: list[dict[str, Any]],
    llm: object | None,
) -> str | None:
    """Return an exact source-column ID selected by the LLM, or ``None``."""
    if llm is None:
        return None

    first = group[0]
    candidates = "\n".join(
        (
            f"- source_column_id: {row['source_column_id']}\n"
            f"  column: {row['source_column_name']}\n"
            f"  description: {row.get('source_column_description') or '(none)'}"
        )
        for row in group
    )
    prompt = f"""\
Source table: {first["source_table_name"]}
Source table description: {first.get("source_table_description") or "(none)"}
Target table: {first["target_table_name"]}
Target table description: {first.get("target_table_description") or "(none)"}
Target column: {first["target_column_name"]}
Target column description: {first.get("target_column_description") or "(none)"}
Target semantic attribute: {first.get("target_attribute_name") or "(none)"}

Candidate relationships:
{candidates}
"""
    try:
        result = invoke_with_structured_output(
            llm,
            [
                SystemMessage(content=_JOIN_DEFAULT_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ],
            SemanticFkJoinDefaultSelection,
        )
    except Exception:
        logger.exception(
            "Semantic FK join-default LLM failed for %s -> %s",
            first["source_table_name"],
            first["target_table_name"],
        )
        return None

    selected = result.selected_column_id if result is not None else None
    valid_ids = {row["source_column_id"] for row in group}
    if selected not in valid_ids:
        if selected is not None:
            logger.warning(
                "Semantic FK join-default LLM returned unknown column id %r",
                selected,
            )
        return None
    return selected


def _deterministic_join_default(group: list[dict[str, Any]]) -> str:
    """Choose a stable fallback when the LLM cannot decide."""
    return min(
        group,
        key=lambda row: (
            str(row.get("source_column_name") or "").casefold(),
            str(row["source_column_id"]),
        ),
    )["source_column_id"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_connector(database_name: str) -> SQLDatabase | None:
    """Return the configured connector matching *database_name*."""
    target = database_name.casefold()
    for connector in get_connectors():
        name = getattr(connector, "database_name", None)
        if isinstance(name, str) and name.casefold() == target:
            return connector
    return None


def _repeating_attributed_columns(
    database_name: str, connector: SQLDatabase
) -> list[dict[str, Any]]:
    """Profiled-unique attributed columns whose full values repeat.

    Each one is re-marked not unique, which also stops it being offered as a
    FK target. Those named like identifiers are returned for resolution like
    any unlinked column: their own attribute came from a sample that missed the
    repeats (``parties.case_id`` referring to ``collisions.case_id``). A
    repeating latitude or timestamp is only re-marked. A column whose count
    cannot run keeps its profile.
    """
    repeating: list[dict[str, Any]] = []
    for col in fetch_profiled_unique_attributed_columns(database_name):
        try:
            df = execute_capped(connector, _uniqueness_sql(connector, col))
        except Exception as exc:
            logger.info(
                "resolve_semantic_fks [uniqueness]: %s.%s count failed (%s)",
                col.get("table_name"),
                col.get("name"),
                type(exc).__name__,
            )
            continue
        if df is None or len(df) == 0:
            continue
        total, distinct = int(df.iloc[0, 0] or 0), int(df.iloc[0, 1] or 0)
        if total <= distinct:
            continue
        identifier = _looks_like_identifier(str(col["name"]))
        logger.info(
            "resolve_semantic_fks [uniqueness]: %s.%s was profiled unique but "
            "holds %d values, %d distinct; re-marked not unique%s",
            col.get("table_name"),
            col.get("name"),
            total,
            distinct,
            " and resolved as a foreign key" if identifier else "",
        )
        store_column_uniqueness(col["table_id"], {col["name"]: False})
        if identifier:
            repeating.append({**col, "is_unique": False})
    return repeating


def _looks_like_identifier(name: str) -> bool:
    """Whether a column's name ends in an identifier word (``case_id``, ``CaseID``)."""
    words = _NAME_SPLIT.split(_NAME_CAMEL_BOUNDARY.sub("_", name).lower())
    words = [word for word in words if word]
    return bool(words) and words[-1] in _IDENTIFIER_WORDS


def _uniqueness_sql(connector: SQLDatabase, col: dict[str, Any]) -> str:
    """Count *col*'s non-null values and its distinct ones."""
    column = _render(connector, exp.column(str(col["name"]), quoted=True))
    source = connector.qualify(col.get("schema_name"), col["table_name"])
    return (
        f"SELECT COUNT({column}) AS total, COUNT(DISTINCT {column}) AS distinct_values "
        f"FROM {source}"
    )


def _build_retriever(database_name: str) -> Retriever | None:
    """Build a Retriever backed by the semantic VDB, or None when the API key is absent."""
    if not _NVIDIA_API_KEY:
        return None

    return Retriever(
        get_semantic_vdb(database_name=database_name),
        EmbedParams(
            model_name=_EMBED_MODEL,
            embed_invoke_url=_EMBED_ENDPOINT,
            api_key=_NVIDIA_API_KEY,
        ),
    )


def _build_query_text(col: dict[str, Any]) -> str:
    """Build an embedding query string from a column's context."""
    parts: list[str] = [f"column_name: {col.get('name', '')}"]
    desc = (col.get("description") or "").strip()
    if desc:
        parts.append(f"description: {desc}")
    sample_str = _format_sample_values(col.get("sample_values"))
    if sample_str:
        parts.append(sample_str)
    return ", ".join(parts)


def _format_sample_values(raw: Any) -> str:
    """Return a 'sample_values: ...' string, or empty when unavailable."""
    values = stringify_sample_values(raw, max_len=30)
    if not values:
        return ""
    return "sample_values: " + ", ".join(values)


class _KeyIndex:
    """The run's candidate key columns and their ascending distinct values.

    A candidate whose values were never stored — compiled before the values
    existed, or its probe failed — is probed when first compared, and the
    result stored so the next compile need not ask again.
    """

    def __init__(self, database_name: str, connector: SQLDatabase) -> None:
        self.connector = connector
        self._rows = {
            row["attribute_id"]: row
            for row in fetch_value_key_candidates(database_name)
        }
        self._values: dict[str, list[Any] | None] = {
            attribute_id: parse_sample_values(row.get("distinct_values"))
            for attribute_id, row in self._rows.items()
        }
        self._lock = threading.Lock()

    def target(self, attribute_id: str) -> dict[str, Any] | None:
        return self._rows.get(attribute_id)

    def values(self, attribute_id: str) -> list[Any] | None:
        row = self._rows.get(attribute_id)
        if row is None:
            return None
        with self._lock:
            cached = self._values.get(attribute_id)
        if cached is not None:
            return cached or None
        probed = probe_ascending_distinct_values(
            self.connector,
            row.get("schema_name"),
            row["table_name"],
            row["column_name"],
        )
        if probed:
            store_column_distinct_values(row["table_id"], {row["column_name"]: probed})
        with self._lock:
            self._values[attribute_id] = probed or []
        return probed or None

    def stored(self) -> list[tuple[dict[str, Any], list[Any]]]:
        """Candidates with values already in hand; never probes."""
        with self._lock:
            return [
                (self._rows[attribute_id], values)
                for attribute_id, values in self._values.items()
                if values
            ]


class _Families:
    """The term families of one database, by table and by base name."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._members: dict[str, set[tuple[str, str]]] = {}
        self._bases: dict[str, set[str]] = {}
        for row in rows:
            self._members.setdefault(row["table_id"], set()).add(
                (row["family_id"], row["base_name"])
            )
            self._bases.setdefault(row["family_id"], set()).add(row["base_name"])

    def crosses(self, source_table_id: str | None, target_table_id: str | None) -> bool:
        """Whether the target is another family's copy of a table the source's has.

        ``OLD_ROOMS.hotel_id`` refers to ``OLD_HOTELS``, never ``NEW_HOTELS``.
        Only that is refused: when the source's family has no ``HOTELS`` of
        its own, ``NEW_HOTELS`` is the only one there is, and a table outside
        every family — a shared dimension — is open to all of them.
        """
        source = self._members.get(source_table_id or "")
        target = self._members.get(target_table_id or "")
        if not source or not target:
            return False
        source_families = {family for family, _ in source}
        if any(family in source_families for family, _ in target):
            return False
        return any(
            base in self._bases[family]
            for family in source_families
            for _, base in target
        )


_NO_FAMILIES = _Families([])


def _resolve_via_vdb(
    col: dict[str, Any],
    retriever: Retriever,
    database_name: str,
    keys: _KeyIndex | None = None,
    families: _Families = _NO_FAMILIES,
) -> str | None:
    """Return the id of the ColumnAttribute *col* references, or ``None``.

    The LLM picks among the vector-search hits; with *keys* (warehouse
    queries allowed) the pick has to be confirmed by values, and the other
    hits are tried in distance order when it is not. A column without stored
    values cannot be compared, so its pick stands unconfirmed. When no hit is
    confirmed the value-only search runs.

    A candidate that is another family's copy of a table the column's own
    family has is never offered (:meth:`_Families.crosses`).
    """
    hits = [
        hit
        for hit in _vector_hits(col, retriever, database_name)
        if not families.crosses(
            col.get("table_id"), (hit.get("metadata") or {}).get("table_id")
        )
    ]
    selected = _llm_pick_hit(col, hits) if hits else None
    if keys is None:
        return selected
    fk_values = parse_sample_values(col.get("distinct_values"))
    if not fk_values:
        return selected
    confirmed = _confirm_by_values(col, fk_values, hits, selected, keys)
    if confirmed:
        return confirmed
    return _match_by_values_only(col, fk_values, keys, families)


def _vector_hits(
    col: dict[str, Any],
    retriever: Retriever,
    database_name: str,
) -> list[dict[str, Any]]:
    """Up to 6 unique ColumnAttribute hits resembling *col*.

    Runs two queries of top 3 each — name + description, which captures
    semantic context, and name only, which survives a noisy or absent
    description. The FK column itself is excluded, and so are candidates whose
    owning column is not unique, which cannot be the referenced key; another
    key of its own table stays, as a possible self-reference. The hit's
    ``metadata["id"]`` is the ColumnAttribute id.
    """
    vdb_kwargs = {
        "where": {
            "label": "ColumnAttribute",
            "database_name": database_name,
            "is_unique": True,
        }
    }
    full_query = _build_query_text(col)
    name_query = f"column_name: {col.get('name', '')}"

    full_hits = retriever.query(full_query, top_k=3, vdb_kwargs=vdb_kwargs) or []
    name_hits = retriever.query(name_query, top_k=3, vdb_kwargs=vdb_kwargs) or []

    seen_ids: set[str] = set()
    merged: list[dict[str, Any]] = []
    for hit in full_hits + name_hits:
        hit_id = (hit.get("metadata") or {}).get("id", "")
        if hit_id and hit_id not in seen_ids:
            seen_ids.add(hit_id)
            merged.append(hit)

    return [
        hit
        for hit in merged
        if (hit.get("metadata") or {}).get("table_id")
        and not (
            _on_own_table(col, hit)
            and (hit.get("metadata") or {}).get("source_column") == col.get("name")
        )
    ]


def _on_own_table(col: dict[str, Any], hit: dict[str, Any]) -> bool:
    """Whether the candidate *hit* lives on the FK column's own table."""
    table_id = col.get("table_id")
    return bool(table_id) and (hit.get("metadata") or {}).get("table_id") == table_id


def _confirm_by_values(
    col: dict[str, Any],
    fk_values: list[Any],
    hits: list[dict[str, Any]],
    selected: str | None,
    keys: _KeyIndex,
) -> str | None:
    """The first hit — the LLM's pick, then by distance — whose values hold *col*'s.

    The LLM's pick is confirmed by the stored lowest values when they can be
    compared. Any other hit overrules the LLM, and only the full columns can
    show that: a key's lowest values ``1..20`` hold a sparse FK's ``1, 11``
    without the key holding the rest. The full columns also decide when the
    stored values cannot be compared at all.

    A hit on *col*'s own table is tried only as the LLM's pick, and so is every
    hit when *col*'s values are ones any surrogate key holds
    (:func:`is_value_search_ambiguous`) — ``votes.VoteTypeId`` in ``1..16``
    is contained in ``comments.Id`` without referring to it.
    """
    ordered = [selected] if selected else []
    if is_value_search_ambiguous(str(col.get("name") or ""), fk_values):
        hits = []
    for hit in sorted(hits, key=_hit_score):
        hit_id = (hit.get("metadata") or {}).get("id")
        if hit_id and hit_id not in ordered and not _on_own_table(col, hit):
            ordered.append(hit_id)
    for attribute_id in ordered:
        key_values = keys.values(attribute_id)
        share = containment(fk_values, key_values, limit=KEY_DISTINCT_VALUES_LIMIT)
        if share is not None and share < MIN_CONTAINMENT:
            # The pick's stored values are only the key's lowest: when they are
            # cut, the full columns decide, as for a pick they cannot compare.
            truncated = len(key_values or []) >= KEY_DISTINCT_VALUES_LIMIT
            if attribute_id != selected or not truncated:
                continue
        elif attribute_id == selected and share is not None:
            return attribute_id
        # Either the stored values cannot be compared (the FK's lowest values
        # lie beyond the key's stored ones), or this hit would overrule the
        # LLM: a few low values prove neither, so the full columns decide.
        trim = is_padded(fk_values) or is_padded(key_values)
        counts = _full_counts(keys, col, attribute_id, trim=trim)
        full = counts[0] / counts[1] if counts else None
        if full is None or full < MIN_CONTAINMENT:
            if (
                attribute_id == selected
                and counts
                and _beats_chance(keys, col, attribute_id, fk_values, *counts)
            ):
                return attribute_id
            logger.info(
                "resolve_semantic_fks [values]: %s.%s — hit %s holds %s of its "
                "values over the full columns; not taken",
                col.get("table_name"),
                col.get("name"),
                attribute_id,
                "an unknown share" if full is None else f"{full:.0%}",
            )
            continue
        if attribute_id != selected:
            logger.info(
                "resolve_semantic_fks [values]: %s.%s confirmed by values on "
                "hit %s rather than the LLM's pick %s (%.0f%% over the full "
                "columns)",
                col.get("table_name"),
                col.get("name"),
                attribute_id,
                selected,
                full * 100,
            )
        return attribute_id
    if selected:
        logger.info(
            "resolve_semantic_fks [values]: %s.%s — no vector-search hit holds "
            "its values, including the LLM's pick %s",
            col.get("table_name"),
            col.get("name"),
            selected,
        )
    return None


def _match_by_values_only(
    col: dict[str, Any],
    fk_values: list[Any],
    keys: _KeyIndex,
    families: _Families,
) -> str | None:
    """Pick among the key columns whose stored values hold *col*'s."""
    if is_value_search_ambiguous(str(col.get("name") or ""), fk_values):
        return None
    scored: list[tuple[float, dict[str, Any], list[Any]]] = []
    for row, values in keys.stored():
        if row["column_id"] == col.get("id") or families.crosses(
            col.get("table_id"), row["table_id"]
        ):
            continue
        share = containment(fk_values, values, limit=KEY_DISTINCT_VALUES_LIMIT)
        if share is not None and share >= MIN_CONTAINMENT:
            scored.append((share, row, values))
    if not scored:
        return None
    scored.sort(
        key=lambda item: (-item[0], item[1]["table_name"], item[1]["column_name"])
    )
    candidates = [
        {
            "metadata": {"id": row["attribute_id"], "table_id": row["table_id"]},
            "text": (
                f"{row.get('schema_name') or ''}.{row['table_name']}."
                f"{row['column_name']} ({row.get('data_type') or 'unknown type'}); "
                f"holds {share:.0%} of the foreign key's comparable values; "
                f"lowest values: {', '.join(stringify_sample_values(values, max_len=30) or [])}"
            ),
        }
        for share, row, values in scored[:_VALUE_SHORTLIST_SIZE]
    ]
    selected = _llm_pick_hit(
        col,
        candidates,
        system_prompt=_VALUE_SYSTEM_PROMPT,
        source="matched by values",
    )
    if selected:
        logger.info(
            "resolve_semantic_fks [values-only]: %s.%s → attr %s, from %d candidate(s)",
            col.get("table_name"),
            col.get("name"),
            selected,
            len(candidates),
        )
    return selected


def _join_returns_rows(keys: _KeyIndex, col: dict[str, Any], attribute_id: str) -> bool:
    """Whether joining *col* to the attribute's column returns a row.

    Retried with both sides cast to text when the plain join fails, as it does
    when the warehouse refuses to compare the two types; a join that runs and
    returns nothing is final. When either column's stored values carry
    surrounding whitespace, the join compares trimmed text only.
    """
    target = keys.target(attribute_id)
    trim = is_padded(parse_sample_values(col.get("distinct_values"))) or (
        target is not None and is_padded(keys.values(attribute_id))
    )
    if target is None:
        logger.warning(
            "resolve_semantic_fks [join]: %s.%s — attr %s is not a known key "
            "column; not stored",
            col.get("table_name"),
            col.get("name"),
            attribute_id,
        )
        return False
    label = (
        f"{col.get('table_name')}.{col.get('name')} -> "
        f"{target['table_name']}.{target['column_name']}"
    )
    for as_text in (True,) if trim else (False, True):
        sql = _join_probe_sql(keys.connector, col, target, as_text=as_text, trim=trim)
        try:
            df = execute_capped(keys.connector, sql)
        except Exception as exc:
            logger.info(
                "resolve_semantic_fks [join]: %s failed%s (%s)",
                label,
                " as text" if as_text else "",
                type(exc).__name__,
            )
            continue
        if df is not None and len(df) > 0:
            return True
        logger.info(
            "resolve_semantic_fks [join]: %s returns no rows; not stored", label
        )
        return False
    logger.info("resolve_semantic_fks [join]: %s could not run; not stored", label)
    return False


def _passes_coincidence_guard(
    keys: _KeyIndex, col: dict[str, Any], attribute_id: str
) -> bool:
    """Whether an inferred edge survives the check for coincidental values.

    An edge whose names share a word, or whose target key leaves gaps in the
    FK's range, passes as before. Otherwise its values prove nothing, and the
    meaning-only LLM judgement decides.
    """
    target = keys.target(attribute_id)
    if target is None:
        return True
    if _names_share_a_word(
        str(col.get("name") or ""),
        str(target["column_name"]),
        str(target["table_name"]),
    ):
        return True
    share = _dense_key_share(keys.connector, col, target)
    if share is None or share < _DENSE_KEY_SHARE:
        return True
    label = (
        f"{col.get('table_name')}.{col.get('name')} -> "
        f"{target['table_name']}.{target['column_name']}"
    )
    accepted, rationale = _judge_by_meaning(col, attribute_id, target)
    logger.info(
        "resolve_semantic_fks [coincidence]: %s — key holds %.0f%% of the FK's "
        "range and the names share no word; %s by meaning (%s)",
        label,
        share * 100,
        "kept" if accepted else "not stored",
        rationale or "no rationale",
    )
    return accepted


def _name_words(name: str) -> set[str]:
    """The words of a column or table name, with simple singular forms."""
    words = set(_NAME_SPLIT.split(_NAME_CAMEL_BOUNDARY.sub("_", name).lower()))
    words -= _GENERIC_NAME_WORDS | {""}
    forms = set(words)
    for word in words:
        if word.endswith("ies"):
            forms.add(word[:-3] + "y")
        elif word.endswith("s"):
            forms.add(word[:-1])
    return forms


def _names_share_a_word(fk_name: str, key_name: str, table_name: str) -> bool:
    """Whether the FK's name shares a word with the target key or its table."""
    return bool(
        _name_words(fk_name) & (_name_words(key_name) | _name_words(table_name))
    )


def _dense_key_share(
    connector: SQLDatabase, col: dict[str, Any], target: dict[str, Any]
) -> float | None:
    """Share of the integers in *col*'s value range that the target key holds.

    ``None`` when the FK's values are not integers or a query cannot run: the
    share is defined only over an integer range.
    """
    try:
        bounds = execute_capped(connector, _range_sql(connector, col))
    except Exception as exc:
        logger.info(
            "resolve_semantic_fks [coincidence]: %s.%s range query failed (%s)",
            col.get("table_name"),
            col.get("name"),
            type(exc).__name__,
        )
        return None
    if bounds is None or len(bounds) == 0:
        return None
    low, high = bounds.iloc[0, 0], bounds.iloc[0, 1]
    if not all(
        isinstance(v, numbers.Real)
        and not isinstance(v, bool)
        and float(v).is_integer()
        for v in (low, high)
    ):
        return None
    low, high = int(low), int(high)
    try:
        held = execute_capped(
            connector, _keys_in_range_sql(connector, target, low, high)
        )
    except Exception as exc:
        logger.info(
            "resolve_semantic_fks [coincidence]: %s.%s key count failed (%s)",
            target["table_name"],
            target["column_name"],
            type(exc).__name__,
        )
        return None
    if held is None or len(held) == 0:
        return None
    return float(held.iloc[0, 0] or 0) / (high - low + 1)


def _render(connector: SQLDatabase, expression: exp.Expression) -> str:
    try:
        return expression.sql(dialect=getattr(connector, "dialect", None) or None)
    except ValueError:
        return expression.sql()


def _range_sql(connector: SQLDatabase, col: dict[str, Any]) -> str:
    """The lowest and highest non-null value of *col*."""
    fk = _render(connector, exp.column(str(col["name"]), quoted=True))
    source = connector.qualify(col.get("schema_name"), col["table_name"])
    return (
        f"SELECT MIN({fk}) AS low, MAX({fk}) AS high FROM {source} "
        f"WHERE {fk} IS NOT NULL"
    )


def _keys_in_range_sql(
    connector: SQLDatabase, target: dict[str, Any], low: int, high: int
) -> str:
    """Count the target key's distinct values between *low* and *high*."""
    key = exp.column(str(target["column_name"]), quoted=True)
    between = exp.Between(
        this=key, low=exp.Literal.number(low), high=exp.Literal.number(high)
    )
    target_table = connector.qualify(target.get("schema_name"), target["table_name"])
    return (
        f"SELECT COUNT(DISTINCT {_render(connector, key)}) AS held "
        f"FROM {target_table} WHERE {_render(connector, between)}"
    )


def _judge_by_meaning(
    col: dict[str, Any], attribute_id: str, target: dict[str, Any]
) -> tuple[bool, str]:
    """Whether the LLM, shown no values, judges that *col* refers to the target.

    A failed or empty answer counts as a rejection: the edge's values prove
    nothing, so without the judgement there is no evidence to store it on.
    """
    context = fetch_attr_column_contexts([attribute_id], database_name=None).get(
        attribute_id, {}
    )
    human_text = (
        "SOURCE COLUMN\n"
        f"{col.get('table_name')}.{col.get('name')}: "
        f"{col.get('description') or '(no description)'}\n\n"
        "TARGET\n"
        f"Table {target['table_name']} ({context.get('term_name') or 'no term'}): "
        f"{context.get('table_description') or '(no description)'}\n"
        f"Key column {target['column_name']}: "
        f"{context.get('attr_name') or target['column_name']}: "
        f"{context.get('attr_description') or '(no description)'}\n\n"
        "Does each value of the source column identify one row of the target table?"
    )
    try:
        result = invoke_with_structured_output(
            get_llm_client(max_tokens=1024),
            [
                SystemMessage(content=_MEANING_SYSTEM_PROMPT),
                HumanMessage(content=human_text),
            ],
            FkMeaningJudgement,
        )
    except Exception:
        logger.warning(
            "resolve_semantic_fks [coincidence]: judgement failed for %s.%s",
            col.get("table_name"),
            col.get("name"),
            exc_info=True,
        )
        return False, "judgement failed"
    if result is None:
        return False, "no judgement"
    return bool(result.references), result.rationale


def _beats_chance(
    keys: _KeyIndex,
    col: dict[str, Any],
    attribute_id: str,
    fk_values: list[Any],
    matched: int,
    total: int,
) -> bool:
    """Whether the pick's low containment is still far more than chance.

    Chance is the share of the FK's integer range the key occupies: the
    matches must be unlikely under it (:func:`_binomial_tail`) and beat it by
    :data:`_CHANCE_FACTOR`. For text values long enough to be distinctive it
    is taken as nil. The names have to share a word, and at least
    :data:`_MIN_MATCHED_VALUES` values have to match.
    """
    target = keys.target(attribute_id)
    if target is None or matched < _MIN_MATCHED_VALUES:
        return False
    if not _names_share_a_word(
        str(col.get("name") or ""),
        str(target["column_name"]),
        str(target["table_name"]),
    ):
        return False
    share = matched / total
    density = _dense_key_share(keys.connector, col, target)
    if density is not None:
        tail = _binomial_tail(matched, total, density)
        beats = share >= _CHANCE_FACTOR * density and tail < _CHANCE_P_VALUE
        chance = f"{density:.2%} by chance, p={tail:.1e}"
    else:
        rendered = [str(v).strip() for v in fk_values]
        beats = all(
            len(v) >= _DISTINCTIVE_TEXT_LENGTH and not v.isdigit() for v in rendered
        )
        chance = "distinctive text" if beats else "short or numeric text"
    logger.info(
        "resolve_semantic_fks [chance]: %s.%s -> %s.%s holds %d/%d of its values "
        "(%.1f%%, %s); %s",
        col.get("table_name"),
        col.get("name"),
        target["table_name"],
        target["column_name"],
        matched,
        total,
        share * 100,
        chance,
        "taken" if beats else "not taken",
    )
    return beats


def _binomial_tail(matched: int, total: int, chance: float) -> float:
    """P(at least *matched* of *total* values match), each matching by *chance*.

    Summed in log space from *matched* up, stopping once the terms no longer
    add to the sum: past the mean they only shrink.
    """
    if matched <= 0:
        return 1.0
    if chance <= 0.0:
        return 0.0
    if chance >= 1.0:
        return 1.0
    log_p, log_q = math.log(chance), math.log1p(-chance)
    log_total = math.lgamma(total + 1)
    terms: list[float] = []
    for count in range(matched, total + 1):
        term = (
            log_total
            - math.lgamma(count + 1)
            - math.lgamma(total - count + 1)
            + count * log_p
            + (total - count) * log_q
        )
        terms.append(term)
        if count > total * chance and term < max(terms) - 40:
            break
    peak = max(terms)
    return min(1.0, math.exp(peak) * sum(math.exp(t - peak) for t in terms))


def _full_containment(
    keys: _KeyIndex, col: dict[str, Any], attribute_id: str, *, trim: bool = False
) -> float | None:
    """Share of *col*'s distinct non-null values found in the attribute's column."""
    counts = _full_counts(keys, col, attribute_id, trim=trim)
    return counts[0] / counts[1] if counts else None


def _full_counts(
    keys: _KeyIndex, col: dict[str, Any], attribute_id: str, *, trim: bool = False
) -> tuple[int, int] | None:
    """*col*'s distinct non-null values held by the attribute's column, and all of them.

    Computed over the whole of both columns, not their stored lowest values.
    Retried with both sides cast to text when the plain comparison fails;
    with *trim*, compared as trimmed text only. ``None`` when the target is
    unknown, the query cannot run, or *col* holds no values.
    """
    target = keys.target(attribute_id)
    if target is None:
        return None
    for as_text in (True,) if trim else (False, True):
        sql = _containment_sql(keys.connector, col, target, as_text=as_text, trim=trim)
        try:
            df = execute_capped(keys.connector, sql)
        except Exception as exc:
            logger.info(
                "resolve_semantic_fks [containment]: %s.%s -> %s.%s failed%s (%s)",
                col.get("table_name"),
                col.get("name"),
                target["table_name"],
                target["column_name"],
                " as text" if as_text else "",
                type(exc).__name__,
            )
            continue
        if df is None or len(df) == 0:
            return None
        total, matched = df.iloc[0, 0], df.iloc[0, 1]
        if not total:
            return None
        return int(matched or 0), int(total)
    return None


def _compared(
    expression: exp.Expression, *, as_text: bool, trim: bool
) -> exp.Expression:
    """*expression* as a join compares it: cast to text, and trimmed."""
    if as_text or trim:
        expression = exp.cast(expression, "TEXT")
    if trim:
        expression = exp.Trim(this=expression)
    return expression


def _containment_sql(
    connector: SQLDatabase,
    col: dict[str, Any],
    target: dict[str, Any],
    *,
    as_text: bool,
    trim: bool = False,
) -> str:
    """Count *col*'s distinct values, and those the target column holds.

    Membership is tested with ``IN`` rather than a ``LEFT JOIN``: ClickHouse
    fills an unmatched join row with the type's default instead of NULL unless
    ``join_use_nulls`` is set, which would count every FK value as held.
    """
    dialect = getattr(connector, "dialect", None) or None
    fk = _compared(
        exp.Column(this=exp.to_identifier(str(col["name"]), quoted=True)),
        as_text=as_text,
        trim=trim,
    )
    key = _compared(
        exp.Column(this=exp.to_identifier(str(target["column_name"]), quoted=True)),
        as_text=as_text,
        trim=trim,
    )

    def render(expression: exp.Expression) -> str:
        try:
            return expression.sql(dialect=dialect)
        except ValueError:
            return expression.sql()

    source = connector.qualify(col.get("schema_name"), col["table_name"])
    target_table = connector.qualify(target.get("schema_name"), target["table_name"])
    return (
        # The membership test sits below the aggregate: SQL Server refuses a
        # subquery inside one.
        "SELECT COUNT(*) AS total, SUM(m.held) AS matched FROM "
        "(SELECT CASE WHEN f.v IN "
        f"(SELECT {render(key)} FROM {target_table}) THEN 1 ELSE 0 END AS held FROM "
        f"(SELECT DISTINCT {render(fk)} AS v FROM {source} "
        f"WHERE {render(exp.column(str(col['name']), quoted=True))} IS NOT NULL) f) m"
    )


def _join_probe_sql(
    connector: SQLDatabase,
    col: dict[str, Any],
    target: dict[str, Any],
    *,
    as_text: bool,
    trim: bool = False,
) -> str:
    """``SELECT 1 ... JOIN ... LIMIT 1`` over the two columns."""
    dialect = getattr(connector, "dialect", None) or None
    left = _compared(
        exp.Column(
            this=exp.to_identifier(str(col["name"]), quoted=True),
            table=exp.to_identifier("s"),
        ),
        as_text=as_text,
        trim=trim,
    )
    right = _compared(
        exp.Column(
            this=exp.to_identifier(str(target["column_name"]), quoted=True),
            table=exp.to_identifier("t"),
        ),
        as_text=as_text,
        trim=trim,
    )
    condition = exp.EQ(this=left, expression=right)
    try:
        rendered = condition.sql(dialect=dialect)
    except ValueError:
        rendered = condition.sql()
    source = connector.qualify(col.get("schema_name"), col["table_name"])
    target_table = connector.qualify(target.get("schema_name"), target["table_name"])
    return (
        f"SELECT 1 AS hit FROM {source} s JOIN {target_table} t ON {rendered} LIMIT 1"
    )


def _hit_score(hit: dict[str, Any]) -> float:
    """Return the hit's vector distance (lower is closer); missing or malformed is worst.

    The retriever reports it as ``_distance``. This used to read ``score``,
    which no hit ever carried, so every candidate tied and the first one won.
    """
    try:
        return float(hit.get("_distance", float("inf")))
    except (TypeError, ValueError):
        return float("inf")


def _llm_pick_hit(
    col: dict[str, Any],
    hits: list[dict[str, Any]],
    *,
    system_prompt: str = _SYSTEM_PROMPT,
    source: str = "from vector search",
) -> str | None:
    """Ask the LLM which candidate column the foreign key references.

    Returns the ``column_id`` from the chosen hit's metadata, or ``None`` when
    the LLM is not confident enough to pick any candidate.

    The ``column_id`` label only has to be internally consistent between the
    candidate list and the instruction that references it — but it *is* part of
    the prompt, so changing it changes model behaviour.
    """
    col_ctx = (
        f"Foreign-key column: {col.get('name', '')} "
        f"(table: {col.get('table_name', '')})\n"
        f"Description: {col.get('description') or '(none)'}\n"
        f"Sample values: {_format_sample_values(col.get('sample_values')) or '(none)'}"
    )
    lowest = stringify_sample_values(col.get("distinct_values"), max_len=30)
    if lowest:
        col_ctx += f"\nLowest distinct values: {', '.join(lowest)}"

    candidates_lines: list[str] = []
    for hit in hits:
        column_id = (hit.get("metadata") or {}).get("id", "")
        text = (hit.get("text") or "")[:300]
        marker = " [same table]" if _on_own_table(col, hit) else ""
        candidates_lines.append(f"column_id={column_id}{marker} | {text}")
    candidates_block = "\n".join(candidates_lines)

    human_text = (
        f"{col_ctx}\n\n"
        f"Candidate PK columns ({source}):\n{candidates_block}\n\n"
        "Which candidate does this FK column reference? "
        "Return its exact column_id value, or null if none are a confident match."
    )

    result = invoke_with_structured_output(
        get_llm_client(max_tokens=4096),
        [SystemMessage(content=system_prompt), HumanMessage(content=human_text)],
        FkHitSelection,
    )
    if result is None:
        return None

    selected = result.selected_id
    if not selected:
        return None

    valid_ids = {(hit.get("metadata") or {}).get("id") for hit in hits}
    if selected not in valid_ids:
        logger.warning(
            "resolve_semantic_fks: LLM returned unknown id %r for column %s — discarding",
            selected,
            col.get("id"),
        )
        return None

    return selected
