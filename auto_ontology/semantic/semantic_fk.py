# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve SEMANTIC_FK edges after taxonomy compilation.

Algorithm
---------
1. Find every Column node that has no SEMANTIC_FK edge and no HAS_ATTRIBUTE
   edge (i.e. a FK column that the taxonomy pass skipped), and the attributed
   text columns whose probed values are all codes, compared code by code when
   a value lists several separated by commas. They keep their attribute, and
   get a SEMANTIC_FK beside it only when a key's values hold theirs (step b's
   containment, not the LLM's pick alone nor a share that only beats chance).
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
      values that cannot refer to the key do (``_beats_chance``): sampled data
      drops parent rows. Integers are compared with themselves shifted by a
      few, text with unrelated key columns of similar length. Text with
      surrounding whitespace is compared trimmed, here and in the join check.
      A count that times out is retried once over a capped set of FK values,
      never as text. When no hit is confirmed, every key column
      whose stored values hold the FK's is shortlisted and the LLM picks from
      that list instead. Neither path offers another term family's copy of a
      table the column's own family has, where the column's families are its
      table's and the one whose prefix its name starts with. A key on the
      column's own table is offered marked as a self-reference, and only the
      LLM's explicit pick of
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

Turning the ``semantic_fk_validation_enabled`` flag off turns off everything that
queries the warehouse — on-demand probes, the value-only fallback, the join check
and the coincidence guard — leaving the LLM's vector-search pick unconfirmed.
"""

from __future__ import annotations

import logging
import numbers
import re
import threading
import time
from collections.abc import Set
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, NamedTuple

from langchain_core.messages import HumanMessage, SystemMessage
from sqlglot import exp

from auto_ontology.connectors import get_connectors
from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.connectors.db_errors import (
    is_infrastructure_error,
    is_resource_exhausted,
    is_timeout_error,
)
from auto_ontology.dal.attributes import (
    SemanticFkEvidence,
    fetch_attr_column_contexts,
    fetch_semantic_fk_join_groups,
    fetch_value_key_candidates,
    find_column_attribute_by_column_id,
    find_unlinked_fk_columns,
    merge_semantic_fk,
    not_useful_column_ids,
    set_semantic_fk_join_defaults,
)
from auto_ontology.dal.datasources import store_column_distinct_values
from auto_ontology.dal.pii import pii_tagged_column_ids, writing_values_of
from auto_ontology.dal.term_families import fetch_table_families
from auto_ontology.infra.feature_flags import is_flag_enabled
from auto_ontology.semantic.fk_values import (
    MIN_CONTAINMENT,
    containment,
    holds_code_lists,
    is_padded,
    is_value_search_ambiguous,
    looks_like_codes,
    split_code_lists,
)
from auto_ontology.semantic.models import (
    FkHitSelection,
    FkMeaningJudgement,
    SemanticFkJoinDefaultSelection,
)
from auto_ontology.semantic.term_families import name_prefix
from auto_ontology.semantic.visit_enter import (
    KEY_DISTINCT_VALUES_LIMIT,
    FkCheckBudgetExhausted,
    defer_fk_column,
    deferred_fk_column_ids,
    discard_ascending_probe,
    execute_fk_check,
    probe_ascending_distinct_values,
    record_probe_skip,
    settle_fk_column,
)
from auto_ontology.utils.column_types import is_string_type
from auto_ontology.utils.embedding import get_embed_params
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    invoke_with_structured_output,
)
from auto_ontology.utils.retriever import Retriever
from auto_ontology.utils.sample_values import (
    dump_sample_values,
    parse_sample_values,
    stringify_sample_values,
)
from auto_ontology.utils.sql_limits import with_row_limit
from auto_ontology.vdb import get_semantic_vdb

logger = logging.getLogger(__name__)

_WORKERS = 2
# Seconds without a column finishing after which the columns still being
# resolved are logged, with how long each has run.
_STALL_LOG_INTERVAL_S = 60.0
_OUTCOME_LABELS = {True: "linked", False: "no edge", None: "deferred"}
# One later caller may retry an inconclusive duplicate check in the same pass.
_TARGET_UNIQUENESS_ATTEMPTS = 2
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
# word and its values match far more often than values that cannot refer to
# the key: sampled data drops parent rows, so ``parties.case_id`` finds only
# 1% of its values in ``collisions.case_id``. Its share has to be this many
# times the best share of the comparisons.
_CHANCE_FACTOR = 3.0
# Integer FK values shifted by these no longer refer to the rows they named,
# but land in a dense key as often as the real ones would by chance.
_VALUE_SHIFTS = (1, -1, 2, -2, 3, -3, 4, -4, 5, -5)
# Text has no shift: it is compared with up to this many key columns of other
# tables whose names share no word with the FK's and whose stored values are
# about as long, within this many characters of the FK's median length.
_DECOY_COLUMNS = 3
_DECOY_LENGTH_SLACK = 2
# A match or two may be a typo or a shared sentinel (``0``, ``-1``).
_MIN_MATCHED_VALUES = 3
# Distinct FK values a containment count is capped to once the full count
# has timed out.
_CAPPED_FK_VALUES = 1000
# Words every key name may carry; sharing one says nothing about the entity.
_GENERIC_NAME_WORDS = frozenset(
    {"id", "ids", "key", "pk", "fk", "code", "no", "num", "number", "the", "of"}
)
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
tables. Several relationships connect the same pair of tables, in either direction,
and each can represent a different business role.

Choose the relationship that most naturally represents an unqualified join between
the two tables. Return exactly one supplied relationship_id. Return null only when
the schema context is genuinely insufficient. Never invent an ID.
"""


def resolve_semantic_fks(
    database_name: str,
    *,
    excluded_table_ids: frozenset[str] = frozenset(),
    deferred_column_ids: set[str] | None = None,
) -> int:
    """Create semantic FKs; report inconclusive key checks through *deferred_column_ids*.

    Columns whose checks were refused or inconclusive are added to
    *deferred_column_ids*. The unmatched-attribute stage skips them, so that a
    later compile can decide. The return value counts the edges created.
    """
    created = _resolve_semantic_fks(
        database_name, excluded_table_ids, deferred_column_ids
    )
    if deferred_column_ids is not None:
        # Limits and timeouts met on the way; a column linked after all is
        # no longer among them.
        deferred_column_ids.update(deferred_fk_column_ids(database_name))
        logger.info(
            "resolve_semantic_fks: %d column(s) left for the next compile",
            len(deferred_column_ids),
        )
    started = time.monotonic()
    pairs = select_semantic_fk_join_defaults(database_name)
    logger.info(
        "Semantic FK join defaults: %d table pair(s) set in %.1fs",
        pairs,
        time.monotonic() - started,
    )
    return created


def _resolve_semantic_fks(
    database_name: str,
    excluded_table_ids: frozenset[str],
    deferred_column_ids: set[str] | None = None,
) -> int:
    """Create missing semantic FK edges before default selection."""
    candidates = [
        col
        for col in find_unlinked_fk_columns(
            database_name,
            excluded_table_ids=excluded_table_ids,
            with_attributed=is_flag_enabled("semantic_fk_validation_enabled"),
        )
        if not col.get("is_attributed") or _is_code_column(col)
    ]
    for col in candidates:
        if col.get("is_attributed"):
            _compare_single_codes(col)
    if not candidates:
        logger.info("resolve_semantic_fks: no unlinked FK columns found")
        return 0
    # One candidate row per declared target. Compare the complete set when
    # publishing a fallback, including targets filtered out of this pass.
    declarations: dict[str, set[str]] = {}
    for row in candidates:
        if target_id := row.get("fk_target_col_id"):
            declarations.setdefault(row["id"], set()).add(target_id)
    pii = pii_tagged_column_ids([col["id"] for col in candidates])
    for col in candidates:
        col["is_pii"] = col["id"] in pii
    # A declared FK into a not-useful column is not re-pointed at a guessed
    # target; the column stays unlinked and is attached as a plain attribute.
    not_useful_targets = not_useful_column_ids(
        [col["fk_target_col_id"] for col in candidates if col.get("fk_target_col_id")]
    )
    if not_useful_targets:
        skipped = [
            col
            for col in candidates
            if col.get("fk_target_col_id") in not_useful_targets
        ]
        logger.info(
            "resolve_semantic_fks: %d declared FK(s) point at a not-useful "
            "column — no semantic FK: %s",
            len(skipped),
            [f"{col.get('table_name')}.{col.get('name')}" for col in skipped],
        )
        candidates = [
            col
            for col in candidates
            if col.get("fk_target_col_id") not in not_useful_targets
        ]
        if not candidates:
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
                if merge_semantic_fk(
                    col["id"], attr_id, SemanticFkEvidence(method="declared")
                ):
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
    if not is_flag_enabled("semantic_fk_validation_enabled"):
        logger.info(
            "resolve_semantic_fks: semantic_fk_validation is off — "
            "inferred FKs are neither confirmed by values nor validated by a join"
        )
    else:
        connector = _resolve_connector(database_name)
        if connector is not None:
            keys = _KeyIndex(
                database_name,
                connector,
                probe=not is_flag_enabled("description_sample_values_enabled"),
            )

    if keys is None:
        # An attributed column is linked only on values this run can compare.
        llm_queue = [(i, col) for i, col in llm_queue if not col.get("is_attributed")]
        if not llm_queue:
            return declared_written

    families = _Families(fetch_table_families(database_name))
    inferred_written = 0
    started_at: dict[str, float] = {}

    def _resolve_one(index: int, col: dict[str, Any]) -> bool | None:
        started_at[str(col["id"])] = time.monotonic()
        _log_start(index, col)
        trace = _Trace()
        try:
            attr_id = _resolve_via_vdb(
                col, retriever, database_name, keys, families, trace=trace
            )
            if attr_id and col.get("is_attributed") and not _values_hold(trace):
                logger.info(
                    "resolve_semantic_fks [code column]: %s.%s → attr %s not "
                    "confirmed by its values; keeping the attribute alone",
                    col.get("table_name"),
                    col.get("name"),
                    attr_id,
                )
                return False
            if attr_id and keys is not None:
                if not _passes_coincidence_guard(keys, col, attr_id, trace=trace):
                    return None if trace.unchecked else False
                # The meaning decision can outlive an earlier source's proof.
                verified = _join_returns_rows(keys, col, attr_id, check_fanout=True)
                if verified is not True:
                    return verified
                trace.join_verified = True
            # The VDB where-filter already scopes hits to database_name, but
            # it's a query-time filter over a collection shared by every
            # ingested database, not physical isolation -- the same shape of
            # mechanism that let Term nodes leak across databases elsewhere.
            # merge_semantic_fk verifies against the catalog before writing
            # rather than trust the filter alone, and logs its own rejection.
            if attr_id:
                merged = _merge_inference(
                    col["id"],
                    attr_id,
                    trace.evidence(),
                    keys,
                    expected_declarations=frozenset(declarations.get(col["id"], ())),
                )
                if not merged:
                    return merged
                if keys is not None:
                    settle_fk_column(keys.connector, col["id"])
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
            # The catalog, the warehouse or the model failed: nothing was
            # decided, and an attached column would never be resolved again.
            return None
        # No target found, but a count that did not finish may have hidden it.
        return None if trace.unchecked else False

    deferred: set[str] = set()
    settled = 0
    with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
        futures = {
            pool.submit(_resolve_one, index, col): col for index, col in llm_queue
        }
        pending = set(futures)
        while pending:
            done, pending = wait(
                pending, timeout=_STALL_LOG_INTERVAL_S, return_when=FIRST_COMPLETED
            )
            if not done:
                _log_running_columns(
                    [futures[future] for future in pending], started_at
                )
                continue
            for future in done:
                col = futures[future]
                outcome = future.result()
                settled += 1
                if outcome is True:
                    inferred_written += 1
                elif outcome is None:
                    deferred.add(str(col["id"]))
                logger.info(
                    "resolve_semantic_fks: finished (%d/%d) %s.%s — %s after %.1fs",
                    settled,
                    len(futures),
                    col.get("table_name"),
                    col.get("name"),
                    _OUTCOME_LABELS.get(outcome, str(outcome)),
                    time.monotonic() - started_at.get(str(col["id"]), time.monotonic()),
                )
    if deferred_column_ids is not None:
        deferred_column_ids.update(deferred)
    if deferred:
        logger.info(
            "resolve_semantic_fks: %d column(s) have inconclusive join checks; no edge stored",
            len(deferred),
        )

    total = declared_written + inferred_written
    logger.info(
        "resolve_semantic_fks: done — %d declared + %d inferred = %d total "
        "SEMANTIC_FK edge(s)",
        declared_written,
        inferred_written,
        total,
    )
    return total


def _log_running_columns(
    pending: list[dict[str, Any]], started_at: dict[str, float]
) -> None:
    """Log the columns still being resolved, and how many wait for a worker."""
    now = time.monotonic()
    running = sorted(
        (
            (now - started_at[str(col["id"])], col)
            for col in pending
            if str(col["id"]) in started_at
        ),
        key=lambda item: -item[0],
    )
    logger.info(
        "resolve_semantic_fks: no column finished in %.0fs; still resolving %s; "
        "%d column(s) not started",
        _STALL_LOG_INTERVAL_S,
        ", ".join(
            f"{col.get('table_name')}.{col.get('name')} ({elapsed:.0f}s)"
            for elapsed, col in running
        )
        or "none",
        len(pending) - len(running),
    )


def _is_code_column(col: dict[str, Any]) -> bool:
    """Whether an attributed column holds codes worth checking as a reference."""
    return is_string_type(col.get("data_type")) and looks_like_codes(
        parse_sample_values(col.get("distinct_values"))
    )


def _compare_single_codes(col: dict[str, Any]) -> None:
    """Have a column whose values list several codes compared code by code.

    Its whole values are found in no key. An equality join still matches the
    rows that hold one code, and the join check asks for no more than that.
    """
    values = parse_sample_values(col.get("distinct_values"))
    if values and holds_code_lists(values):
        col["distinct_values"] = dump_sample_values(split_code_lists(values))


def _values_hold(trace: _Trace) -> bool:
    """Whether the target's values held the column's, not just enough of them.

    A column that already has an attribute was not taken for a reference, so
    neither the model's pick nor a share that only beats chance is enough.
    """
    return (
        trace.method in {"value_confirmed", "value_match"}
        and trace.containment is not None
        and trace.containment >= MIN_CONTAINMENT
    )


def _merge_inference(
    column_id: str,
    attribute_id: str,
    evidence: SemanticFkEvidence | None,
    keys: _KeyIndex | None,
    *,
    expected_declarations: frozenset[str] = frozenset(),
) -> bool | None:
    # Bind the proof to the indexed physical column, not just its movable attribute.
    target = keys.target(attribute_id) if keys is not None else None
    if target and (owner := target.get("column_id")):
        # A refused owner-bound write is inconclusive, not a negative match.
        # Keep the source available for the next pass's live catalog read.
        return (
            merge_semantic_fk(
                column_id,
                attribute_id,
                evidence,
                expected_owner=owner,
                expected_declarations=expected_declarations,
            )
            or None
        )
    return merge_semantic_fk(column_id, attribute_id, evidence)


def _edge(row: dict[str, Any]) -> tuple[str, str]:
    return (row["source_column_id"], row["target_attribute_id"])


def _join_default_groups(
    rows: list[dict[str, Any]],
) -> dict[frozenset[str], list[dict[str, Any]]]:
    """Each semantic FK under the unordered pair of tables it joins, once per pair.

    A FK whose attribute has owner columns in several tables joins each of them,
    so it is a candidate in each of those pairs.
    """
    grouped: dict[frozenset[str], dict[tuple[str, str], dict[str, Any]]] = {}
    for row in rows:
        pair = frozenset((row["source_table_id"], row["target_table_id"]))
        candidates = grouped.setdefault(pair, {})
        seen = candidates.get(_edge(row))
        if seen is None:
            candidates[_edge(row)] = dict(row)
        elif row.get("is_declared_fk"):
            seen["is_declared_fk"] = True
    return {pair: list(candidates.values()) for pair, candidates in grouped.items()}


def _join_default_pool(group: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The candidates a default may come from: the declared FKs, when there are any."""
    declared = [row for row in group if row.get("is_declared_fk")]
    return declared or group


def select_semantic_fk_join_defaults(database_name: str) -> int:
    """Persist exactly one join-path default for every pair of joined tables.

    A declared FK beats any inferred one between the same two tables: the
    database asserts it, while an inferred FK only matched values.
    """
    logger.info("Semantic FK join defaults: reading the joined table pairs…")
    rows = fetch_semantic_fk_join_groups(database_name)
    grouped = _join_default_groups(rows)

    ambiguous = [
        group for group in grouped.values() if len(_join_default_pool(group)) > 1
    ]
    logger.info(
        "Semantic FK join defaults: %d table pair(s), %d joined by several "
        "relationships and chosen by the LLM",
        len(grouped),
        len(ambiguous),
    )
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

    edges: list[tuple[str, str]] = []
    enabled: set[tuple[str, str]] = set()
    for group in grouped.values():
        edges.extend(_edge(row) for row in group)
        pool = _join_default_pool(group)
        selected = pool[0]
        if len(pool) > 1:
            logger.info(
                "Semantic FK join default for %s: choosing among %d relationships",
                _pair_label(group),
                len(pool),
            )
            llm_selected = _select_join_default_with_llm(pool, llm)
            if llm_selected is None:
                selected = _deterministic_join_default(pool)
                logger.warning(
                    "Semantic FK join-default selection fell back to %s.%s for %s",
                    selected["source_table_name"],
                    selected["source_column_name"],
                    _pair_label(group),
                )
            else:
                selected = llm_selected

        enabled.add(_edge(selected))
        logger.info(
            "Semantic FK join default for %s: %s%s",
            _pair_label(group),
            _relationship_label(selected),
            " (declared)" if selected.get("is_declared_fk") else "",
        )

    if set_semantic_fk_join_defaults(edges, enabled):
        return len(grouped)

    # A selected edge disappeared or became ambiguous while we waited for
    # a preference. Retry independent, unchanged pairs once, without asking
    # the model again. Never toggle a shared edge of a changed pair.
    current = _join_default_groups(fetch_semantic_fk_join_groups(database_name))
    changed = {
        _edge(row)
        for pair in grouped.keys() | current.keys()
        if grouped.get(pair) != current.get(pair)
        for row in grouped.get(pair, []) + current.get(pair, [])
    }
    stable = [
        (component, count)
        for component, count in _independent_defaults(grouped)
        if component.isdisjoint(changed)
    ]
    # A single conflict should cost one more batch, not a round trip per
    # pair. Split only a batch that still conflicts, never a shared edge.
    applied, writes = _apply_default_batches(stable, enabled)
    logger.info(
        "Semantic FK defaults: retried %d of %d table pairs in %d batch write(s)",
        sum(count for _, count in stable),
        len(grouped),
        writes,
    )
    if applied < len(grouped):
        logger.warning(
            "Semantic FK defaults: applied %d of %d table pairs after catalog changes",
            applied,
            len(grouped),
        )
    return applied


def _apply_default_batches(
    components: list[tuple[set[tuple[str, str]], int]],
    enabled: set[tuple[str, str]],
) -> tuple[int, int]:
    """The table pairs applied, and the batch writes it took."""
    if not components:
        return 0, 0
    edges = {edge for component, _ in components for edge in component}
    if set_semantic_fk_join_defaults(sorted(edges), enabled & edges):
        return sum(count for _, count in components), 1
    if len(components) == 1:
        return 0, 1
    mid = len(components) // 2
    first, first_writes = _apply_default_batches(components[:mid], enabled)
    second, second_writes = _apply_default_batches(components[mid:], enabled)
    return first + second, 1 + first_writes + second_writes


def _independent_defaults(
    grouped: dict[frozenset[str], list[dict[str, Any]]],
) -> list[tuple[set[tuple[str, str]], int]]:
    """Pairs sharing any edge (even transitively) must be written together."""
    pairs_by_edge: dict[tuple[str, str], set[frozenset[str]]] = {}
    for pair, group in grouped.items():
        for row in group:
            pairs_by_edge.setdefault(_edge(row), set()).add(pair)
    remaining = set(grouped)
    components = []
    while remaining:
        pending = [remaining.pop()]
        edges: set[tuple[str, str]] = set()
        count = 0
        while pending:
            pair = pending.pop()
            count += 1
            for row in grouped[pair]:
                edge = _edge(row)
                if edge in edges:
                    continue
                edges.add(edge)
                neighbors = pairs_by_edge[edge] & remaining
                pending.extend(neighbors)
                remaining.difference_update(neighbors)
        components.append((edges, count))
    return components


def _pair_label(group: list[dict[str, Any]]) -> str:
    first = group[0]
    return " <-> ".join(
        sorted({first["source_table_name"], first["target_table_name"]})
    )


def _relationship_label(row: dict[str, Any]) -> str:
    return (
        f"{row['source_table_name']}.{row['source_column_name']} -> "
        f"{row['target_table_name']}.{row['target_column_name']}"
    )


def _select_join_default_with_llm(
    group: list[dict[str, Any]],
    llm: object | None,
) -> dict[str, Any] | None:
    """Return the candidate the LLM selected, or ``None``."""
    if llm is None:
        return None

    by_id = {f"r{index}": row for index, row in enumerate(group, start=1)}
    tables = {
        row[f"{side}_table_id"]: (
            row[f"{side}_table_name"],
            row.get(f"{side}_table_description"),
        )
        for row in group
        for side in ("source", "target")
    }
    table_lines = "\n".join(
        f"- {name}: {description or '(no description)'}"
        for name, description in sorted(tables.values(), key=lambda t: t[0])
    )
    candidates = "\n".join(
        (
            f"- relationship_id: {relationship_id}\n"
            f"  join: {_relationship_label(row)}\n"
            f"  source column description: "
            f"{row.get('source_column_description') or '(none)'}\n"
            f"  target column description: "
            f"{row.get('target_column_description') or '(none)'}\n"
            f"  target semantic attribute: {row.get('target_attribute_name') or '(none)'}"
        )
        for relationship_id, row in by_id.items()
    )
    first = group[0]
    prompt = f"""\
Tables:
{table_lines}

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
            "Semantic FK join-default LLM failed for %s",
            _pair_label([first]),
        )
        return None

    selected = result.selected_relationship_id if result is not None else None
    if selected not in by_id:
        if selected is not None:
            logger.warning(
                "Semantic FK join-default LLM returned unknown relationship id %r",
                selected,
            )
        return None
    return by_id[selected]


def _deterministic_join_default(group: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose a stable fallback when the LLM cannot decide."""
    return min(
        group,
        key=lambda row: (
            str(row.get("source_table_name") or "").casefold(),
            str(row.get("source_column_name") or "").casefold(),
            str(row["source_column_id"]),
            str(row["target_attribute_id"]),
        ),
    )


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


def _build_retriever(database_name: str) -> Retriever | None:
    """Build a Retriever backed by the semantic VDB, or None when the API key is absent."""
    # Resolved per call: a `python -m` entry point imports this module before
    # it loads `.env`, so import-time settings would be the defaults.
    params = get_embed_params()
    if not params.api_key:
        return None

    return Retriever(get_semantic_vdb(), params)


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


def _store_key_values(
    table_id: str, column_id: str, column_name: str, values: list[Any]
) -> bool:
    """Store values read during FK resolution, unless the column is PII by now.

    Its tags were read when resolution began. Returns whether the values may be
    used: ``False`` means they were not stored and must not reach a model.
    """
    with writing_values_of(column_id) as allowed:
        if allowed:
            store_column_distinct_values(table_id, {column_name: values})
    return allowed


class _KeyIndex:
    """The run's candidate key columns and their ascending distinct values.

    A candidate whose values were never stored — compiled before the values
    existed, or its probe failed — is probed when first compared, and the
    result stored so the next compile need not ask again. Stored values are
    compared as they are, even when profiling could not read them again
    (``visit_enter._store_key_distinct_values``). With *probe* off
    (the ``description_sample_values_enabled`` flag) it is never probed and
    only stored values are compared.
    """

    def __init__(
        self,
        database_name: str,
        connector: SQLDatabase,
        *,
        probe: bool = True,
    ) -> None:
        self.connector = connector
        self._probe = probe
        self._rows = {
            row["attribute_id"]: row
            for row in fetch_value_key_candidates(database_name)
        }
        self._values: dict[str, list[Any] | None] = {
            attribute_id: parse_sample_values(row.get("distinct_values"))
            for attribute_id, row in self._rows.items()
        }
        self._write_locks = {
            attr: threading.Lock()
            for attr, values in self._values.items()
            if values is None
        }
        self._lock = threading.Lock()
        self._duplicate_targets: set[tuple[str, bool, bool]] = set()
        self._checking_targets: dict[
            tuple[str, bool, bool], Future[tuple[bool | None, Exception | None]]
        ] = {}
        self._target_check_attempts: dict[tuple[str, bool, bool], int] = {}
        self._target_check_errors: dict[tuple[str, bool, bool], Exception | None] = {}

    def target(self, attribute_id: str) -> dict[str, Any] | None:
        return self._rows.get(attribute_id)

    def check_target_key(
        self, attribute_id: str, *, as_text: bool, trim: bool
    ) -> tuple[bool | None, Exception | None]:
        """Whether the target is unique, or None and the error if inconclusive.

        Simultaneous callers share a scan. Later sources must not inherit
        an earlier positive result: the warehouse can change between checks.
        Only inconclusive scans consume the retry budget. A known duplicate
        disqualifies the target for the rest of this pass. Each caller gets the
        error of the scan it waited for, or of the last one once the attempts
        are spent.
        """
        target = self.target(attribute_id)
        if target is None:
            return False, None
        label = f"{target['table_name']}.{target['column_name']}"
        cache_key = (attribute_id, as_text, trim)
        with self._lock:
            if cache_key in self._duplicate_targets:
                return False, None
            pending = self._checking_targets.get(cache_key)
            elected = pending is None
            if pending is None:
                attempts = self._target_check_attempts.get(cache_key, 0)
                if attempts >= _TARGET_UNIQUENESS_ATTEMPTS:
                    return None, self._target_check_errors[cache_key]
                pending = self._checking_targets[cache_key] = Future()
        if not elected:
            return pending.result()
        verdict: bool | None = None
        error: Exception | None = None
        try:
            duplicates = execute_fk_check(
                self.connector,
                _duplicate_target_key_sql(
                    self.connector, target, as_text=as_text, trim=trim
                ),
            )
            if duplicates is not None:
                verdict = duplicates.empty
            if not verdict:
                logger.info(
                    "resolve_semantic_fks [join]: target %s is not verified unique; not stored",
                    label,
                )
        except Exception as exc:
            logger.info(
                "resolve_semantic_fks [join]: could not verify target %s uniqueness (%s); not stored",
                label,
                type(exc).__name__,
            )
            error = exc
        finally:
            with self._lock:
                if verdict is None:
                    self._target_check_attempts[cache_key] = attempts + 1
                    self._target_check_errors[cache_key] = error
                elif not verdict:
                    self._duplicate_targets.add(cache_key)
                pending.set_result((verdict, error))
                del self._checking_targets[cache_key]
        return verdict, error

    def values(self, attribute_id: str) -> list[Any] | None:
        row = self._rows.get(attribute_id)
        if row is None:
            return None
        with self._lock:
            cached = self._values.get(attribute_id)
        if cached is not None:
            return cached or None
        if not self._probe:
            return None
        # Tagged since the candidates were fetched: not even read.
        if pii_tagged_column_ids([row["column_id"]]):
            with self._lock:
                self._values[attribute_id] = []
            return None
        probed = probe_ascending_distinct_values(
            self.connector,
            row.get("schema_name"),
            row["table_name"],
            row["column_name"],
        )
        # Serialize writes for this key only. A failed write leaves the shared
        # probe result available for retry without another warehouse query.
        with self._write_locks[attribute_id]:
            cached = self._values[attribute_id]
            if cached:
                return cached
            # Another caller found the column tagged PII during this read, or
            # the tag is found now: the run's shared result must not keep it.
            if probed and (
                cached is not None
                or not _store_key_values(
                    row["table_id"], row["column_id"], row["column_name"], probed
                )
            ):
                discard_ascending_probe(
                    self.connector,
                    row.get("schema_name"),
                    row["table_name"],
                    row["column_name"],
                )
                probed = []
            with self._lock:
                self._values[attribute_id] = probed or []
        return probed or None

    def targets(self) -> list[dict[str, Any]]:
        """Every candidate key column's row."""
        return list(self._rows.values())

    def stored(self) -> list[tuple[dict[str, Any], list[Any]]]:
        """Candidates with values already in hand; never probes."""
        with self._lock:
            return [
                (self._rows[attribute_id], values)
                for attribute_id, values in self._values.items()
                if values
            ]


class _Families:
    """The term families of one database, by table, by base name and by prefix."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._members: dict[str, set[tuple[str, str]]] = {}
        self._bases: dict[str, set[str]] = {}
        self._by_prefix: dict[str, set[str]] = {}
        for row in rows:
            self._members.setdefault(row["table_id"], set()).add(
                (row["family_id"], row["base_name"])
            )
            self._bases.setdefault(row["family_id"], set()).add(row["base_name"])
            if row.get("prefix"):
                self._by_prefix.setdefault(str(row["prefix"]).upper(), set()).add(
                    row["family_id"]
                )

    def crosses(
        self,
        source_table_id: str | None,
        target_table_id: str | None,
        column_name: str | None = None,
    ) -> bool:
        """Whether the target is another family's copy of a table the source's has.

        ``OLD_ROOMS.hotel_id`` refers to ``OLD_HOTELS``, never ``NEW_HOTELS``.
        Only that is refused: when the source's family has no ``HOTELS`` of
        its own, ``NEW_HOTELS`` is the only one there is, and a table outside
        every family — a shared dimension — is open to all of them.

        The source's families are its table's and, given *column_name*, the
        family whose prefix the column's name starts with: a column named after
        one family's key refers to that family's copy, even from a table that
        belongs to no family.
        """
        target = self._members.get(target_table_id or "")
        if not target:
            return False
        source_families = {
            family for family, _ in self._members.get(source_table_id or "", ())
        }
        if column_name and (prefix := name_prefix(column_name)):
            source_families |= self._by_prefix.get(prefix, set())
        if not source_families:
            return False
        if any(family in source_families for family, _ in target):
            return False
        return any(
            base in self._bases[family]
            for family in source_families
            for _, base in target
        )


_NO_FAMILIES = _Families([])


@dataclass
class _Trace:
    """What one column's resolution measured, filled in as it goes.

    The resolvers return only the chosen attribute id; a caller that wants to
    store how it was chosen passes a trace and reads it back afterwards.
    """

    method: str | None = None
    containment: float | None = None
    vector_distance: float | None = None
    join_verified: bool | None = None
    rationale: str | None = None
    unchecked: bool = False  # An unavailable count is not a negative result.

    def evidence(self) -> SemanticFkEvidence | None:
        if self.method is None:
            return None
        return SemanticFkEvidence(
            method=self.method,
            containment=self.containment,
            vector_distance=self.vector_distance,
            join_verified=self.join_verified,
            rationale=self.rationale,
        )

    def confirmed(
        self,
        hits: list[dict[str, Any]],
        attribute_id: str,
        selected: str | None,
        share: float | None,
    ) -> None:
        self.method = "value_confirmed"
        self.containment = share
        self.vector_distance = _hit_distance(hits, attribute_id)
        if attribute_id != selected:
            # The model's reason argued for a different column.
            self.rationale = None


def _hit_distance(hits: list[dict[str, Any]], attribute_id: str) -> float | None:
    """The retriever distance of the hit for *attribute_id*, if it has one."""
    for hit in hits:
        if (hit.get("metadata") or {}).get("id") == attribute_id:
            score = _hit_score(hit)
            return None if score == float("inf") else score
    return None


def _resolve_via_vdb(
    col: dict[str, Any],
    retriever: Retriever,
    database_name: str,
    keys: _KeyIndex | None = None,
    families: _Families = _NO_FAMILIES,
    *,
    trace: _Trace | None = None,
) -> str | None:
    """Return the id of the ColumnAttribute *col* references, or ``None``.

    The LLM picks among the vector-search hits; with *keys* (warehouse
    queries allowed) the pick has to be confirmed by values, and the other
    hits are tried in distance order when it is not. A column without stored
    values cannot be compared, so its pick stands unconfirmed. When no hit is
    confirmed the value-only search runs.

    A candidate that is another family's copy of a table the column's own
    family has is never offered (:meth:`_Families.crosses`).

    *trace*, when given, records which of these paths chose the result and
    what it measured.
    """
    hits = [
        hit
        for hit in _vector_hits(col, retriever, database_name)
        if not families.crosses(
            col.get("table_id"),
            (hit.get("metadata") or {}).get("table_id"),
            col.get("name"),
        )
    ]
    selected = _llm_pick_hit(col, hits, trace=trace) if hits else None
    fk_values = (
        parse_sample_values(col.get("distinct_values")) if keys is not None else None
    )
    if keys is None or not fk_values:
        if selected and trace is not None:
            trace.method = "llm_pick"
            trace.vector_distance = _hit_distance(hits, selected)
        return selected
    rejected: set[str] = set()
    confirmed = _confirm_by_values(
        col, fk_values, hits, selected, keys, rejected=rejected, trace=trace
    )
    if confirmed:
        return confirmed
    return _match_by_values_only(
        col, fk_values, keys, families, rejected=rejected, trace=trace
    )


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
    *,
    rejected: set[str] | None = None,
    trace: _Trace | None = None,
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

    Hits the full columns reject are added to *rejected*, so the value-only
    search does not offer them again on their stored values.
    """
    ordered = [selected] if selected else []
    # An ambiguous column may only confirm the pick; *hits* stays whole so the
    # pick's distance can still be recorded.
    fallbacks = (
        [] if is_value_search_ambiguous(str(col.get("name") or ""), fk_values) else hits
    )
    for hit in sorted(fallbacks, key=_hit_score):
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
            if trace is not None:
                trace.confirmed(hits, attribute_id, selected, share)
            return attribute_id
        # Either the stored values cannot be compared (the FK's lowest values
        # lie beyond the key's stored ones), or this hit would overrule the
        # LLM: a few low values prove neither, so the full columns decide.
        # A count capped after a timeout covers an arbitrary subset of the FK's
        # values: it may back the LLM's pick, but cannot overrule the LLM, set
        # a share for the chance check, or reject a key for the value search.
        trim = is_padded(fk_values) or is_padded(key_values)
        counts = _full_counts(
            keys,
            col,
            attribute_id,
            trim=trim,
            capped=attribute_id == selected,
            trace=trace,
        )
        full = counts.matched / counts.total if counts else None
        if full is None or full < MIN_CONTAINMENT:
            if (
                attribute_id == selected
                and counts
                # A capped count cannot be judged, only reported on the trace.
                and (counts.complete or trace is not None)
                and _beats_chance(
                    keys,
                    col,
                    attribute_id,
                    fk_values,
                    counts.matched,
                    counts.total,
                    trim=trim,
                    complete=counts.complete,
                    trace=trace,
                )
            ):
                if trace is not None:
                    trace.confirmed(
                        hits, attribute_id, selected, counts.matched / counts.total
                    )
                return attribute_id
            logger.info(
                "resolve_semantic_fks [values]: %s.%s — hit %s holds %s of its "
                "values over %s; not taken",
                col.get("table_name"),
                col.get("name"),
                attribute_id,
                "an unknown share" if full is None else f"{full:.0%}",
                "the full columns"
                if not counts or counts.complete
                else f"{counts.total} of them, capped after a timeout",
            )
            if rejected is not None and counts and counts.complete:
                rejected.add(attribute_id)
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
        if trace is not None:
            # A capped count's share is over an arbitrary subset of the values.
            share = full if counts and counts.complete else None
            trace.confirmed(hits, attribute_id, selected, share)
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
    *,
    rejected: Set[str] = frozenset(),
    trace: _Trace | None = None,
) -> str | None:
    """Pick among the key columns whose stored values hold *col*'s.

    Key columns in *rejected* were already refused over the full columns.
    """
    if is_value_search_ambiguous(str(col.get("name") or ""), fk_values):
        return None
    scored: list[tuple[float, dict[str, Any], list[Any]]] = []
    for row, values in keys.stored():
        if (
            row["column_id"] == col.get("id")
            or row["attribute_id"] in rejected
            or families.crosses(col.get("table_id"), row["table_id"], col.get("name"))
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
        trace=trace,
    )
    if selected and trace is not None:
        trace.method = "value_match"
        trace.containment = next(
            share for share, row, _ in scored if row["attribute_id"] == selected
        )
        trace.vector_distance = None
    if selected:
        logger.info(
            "resolve_semantic_fks [values-only]: %s.%s → attr %s, from %d candidate(s)",
            col.get("table_name"),
            col.get("name"),
            selected,
            len(candidates),
        )
    return selected


def _join_returns_rows(
    keys: _KeyIndex,
    col: dict[str, Any],
    attribute_id: str,
    *,
    check_fanout: bool = False,
    full_coverage: bool = False,
) -> bool | None:
    """Whether the join matches a row and has a verified key, or None to defer.

    The sampled-unique flag nominates candidates; it is not a key constraint.
    Check for duplicate non-null target values after the successful probe's
    explicit cast or trim. Before writing an inferred edge, check_fanout also
    requires a fresh, non-multiplying match on this source; full_coverage
    additionally requires every non-null input to match. Neither check
    protects against subsequent source mutations.

    Retried with both sides cast to text when the plain join fails, as it does
    when the warehouse refuses to compare the two types, but not after a
    timeout or a lost connection, which the text join would repeat at the same
    cost; a join that runs and returns nothing is final. A timed-out probe
    leaves the source eligible for a later compile.
    When either column's stored values carry surrounding whitespace, the join
    compares trimmed text only.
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
        sql: str | None = None
        try:
            sql = _join_probe_sql(
                keys.connector, col, target, as_text=as_text, trim=trim
            )
            df = execute_fk_check(keys.connector, sql)
        except Exception as exc:
            logger.info(
                "resolve_semantic_fks [join]: %s failed%s (%s)",
                label,
                " as text" if as_text else "",
                type(exc).__name__,
            )
            if _gave_up(exc, sql):
                # Running out of time or memory is not an empty join. Leave the
                # column eligible for verification on a later compilation.
                _record_fk_failure(keys.connector, "FK join", col, target, exc)
                return None
            continue
        if df is not None and len(df) > 0:
            unique, error = keys.check_target_key(
                attribute_id, as_text=as_text, trim=trim
            )
            if error is not None:
                # Sources share the scan, but each is left without its edge.
                _record_fk_failure(
                    keys.connector, "FK key uniqueness", col, target, error
                )
            if unique is not True or not (check_fanout or full_coverage):
                return unique
            return _source_matches(
                keys.connector,
                col,
                target,
                as_text=as_text,
                trim=trim,
                full_coverage=full_coverage,
            )
        logger.info(
            "resolve_semantic_fks [join]: %s returns no rows; not stored", label
        )
        return False
    logger.info("resolve_semantic_fks [join]: %s could not run; not stored", label)
    return False


def _passes_coincidence_guard(
    keys: _KeyIndex,
    col: dict[str, Any],
    attribute_id: str,
    *,
    trace: _Trace | None = None,
) -> bool:
    """Whether an inferred edge survives the check for coincidental values.

    An edge whose names share a word, or whose target key leaves gaps in the
    FK's range, passes as before. Otherwise its values prove nothing, and the
    meaning-only LLM judgement decides. A PII-tagged FK's range is never read,
    as compilation reads none of its values: unless the names share a word,
    the meaning decides. An edge the meaning keeps is traced as
    ``meaning_judged``, with the judgement's reason. When the run has no time
    left for the range queries the edge is refused, and the next run decides.

    A text column named exactly like its target key always goes to the
    meaning: ``book_authors.Name`` and ``users.Name`` can share every first
    name, and the shared name is the only reason the column was nominated.
    """
    target = keys.target(attribute_id)
    if target is None:
        return True
    same_text_name = (
        is_string_type(col.get("data_type"))
        and str(col.get("name") or "").lower() == str(target["column_name"]).lower()
    )
    if not same_text_name and _names_share_a_word(
        str(col.get("name") or ""),
        str(target["column_name"]),
        str(target["table_name"]),
    ):
        return True
    if same_text_name:
        reason = "a text column named like its key, so equal labels prove nothing"
    elif col.get("is_pii"):
        reason = (
            "the FK is tagged PII, so its range is not read, and the names "
            "share no word"
        )
    else:
        try:
            share = _dense_key_share(keys.connector, col, target)
        except FkCheckBudgetExhausted:
            return False
        if share is None or share < _DENSE_KEY_SHARE:
            return True
        reason = f"key holds {share:.0%} of the FK's range and the names share no word"
    label = (
        f"{col.get('table_name')}.{col.get('name')} -> "
        f"{target['table_name']}.{target['column_name']}"
    )
    accepted, rationale = _judge_by_meaning(col, attribute_id, target)
    # An unanswered judgement defers the column with no attribute, so a model
    # that keeps failing must be visible above info level.
    logger.log(
        logging.WARNING if accepted is None else logging.INFO,
        "resolve_semantic_fks [coincidence]: %s — %s; %s by meaning (%s)",
        label,
        reason,
        "kept"
        if accepted
        else "deferred to the next compile, no answer"
        if accepted is None
        else "not stored",
        rationale or "no rationale",
    )
    if accepted and trace is not None:
        trace.method = "meaning_judged"
        trace.rationale = (rationale or "").strip() or None
    if accepted is None and trace is not None:
        trace.unchecked = True
    return bool(accepted)


def _name_words(name: str) -> set[str]:
    """The words of a column or table name, with simple singular forms."""
    words = set(_NAME_SPLIT.split(_NAME_CAMEL_BOUNDARY.sub("_", name).lower()))
    forms: set[str] = set()
    for word in words - {""}:
        if word.endswith("ies"):
            singular = word[:-3] + "y"
        elif word.endswith("s"):
            singular = word[:-1]
        else:
            singular = word
        if {word, singular} & _GENERIC_NAME_WORDS:
            continue
        forms |= {word, singular}
    return forms - {""}


def _names_share_a_word(fk_name: str, key_name: str, table_name: str) -> bool:
    """Whether the FK's name shares a word with the target key or its table."""
    return bool(
        _name_words(fk_name) & (_name_words(key_name) | _name_words(table_name))
    )


def _is_integral(value: Any) -> bool:
    if isinstance(value, Decimal):
        # float() would round 1.0000000000000000001 to an integer.
        return value.is_finite() and value == value.to_integral_value()
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and float(value).is_integer()
    )


def _dense_key_share(
    connector: SQLDatabase, col: dict[str, Any], target: dict[str, Any]
) -> float | None:
    """Share of the integers in *col*'s value range that the target key holds.

    ``None`` when the FK's values are not integers or a query cannot run: the
    share is defined only over an integer range.

    Raises:
        FkCheckBudgetExhausted: the run may not query the source any more.
    """
    try:
        bounds = execute_fk_check(connector, _range_sql(connector, col))
    except Exception as exc:
        if _gave_up(exc):
            _record_fk_failure(connector, "FK coincidence", col, target, exc)
        if isinstance(exc, FkCheckBudgetExhausted):
            raise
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
    if not all(_is_integral(v) for v in (low, high)):
        return None
    low, high = int(low), int(high)
    try:
        held = execute_fk_check(
            connector, _keys_in_range_sql(connector, target, low, high)
        )
    except Exception as exc:
        if _gave_up(exc):
            _record_fk_failure(connector, "FK coincidence", col, target, exc)
        if isinstance(exc, FkCheckBudgetExhausted):
            raise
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
) -> tuple[bool | None, str]:
    """Whether the LLM, shown no values, judges that *col* refers to the target.

    A failed or empty answer is inconclusive, not evidence against the edge.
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
            get_llm_client(max_tokens=4096),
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
        return None, "judgement failed"
    if result is None:
        return None, "no judgement"
    return bool(result.references), result.rationale


def _beats_chance(
    keys: _KeyIndex,
    col: dict[str, Any],
    attribute_id: str,
    fk_values: list[Any],
    matched: int,
    total: int,
    *,
    trim: bool = False,
    complete: bool = True,
    trace: _Trace | None = None,
) -> bool:
    """Whether the pick's low containment is still far more than chance.

    Chance is measured, not assumed: the share of values that cannot refer to
    the key yet land in it. For integers those are the FK's own values shifted
    by :data:`_VALUE_SHIFTS`; for text, the FK's values looked up in unrelated
    key columns (:func:`_decoys`). The real share has to be
    :data:`_CHANCE_FACTOR` times the best of them, the names have to share a
    word, and at least :data:`_MIN_MATCHED_VALUES` values have to match.

    Every comparison is counted over all of the FK's values, like the pick's
    share: one that times out is left out rather than counted over a capped
    subset, whose rate would not be comparable. Without a comparison the pick
    is not taken, and *trace* is marked unchecked when one did not finish. For
    the same reason a pick whose own count was capped (*complete* false) is not
    taken but marked unchecked, when there is something to compare it with.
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
    unfinished = _Trace()
    if not trim and _all_integers(fk_values):
        kind = "shifted values"
        comparisons = [
            lambda shift=shift: _full_counts(
                keys,
                col,
                attribute_id,
                offset=shift,
                capped=False,
                trace=unfinished,
            )
            for shift in _VALUE_SHIFTS
        ]
    else:
        kind = "unrelated key columns"
        comparisons = [
            lambda decoy=decoy: _full_counts(
                keys,
                col,
                decoy,
                trim=trim or is_padded(keys.values(decoy)),
                capped=False,
                trace=unfinished,
            )
            for decoy in _decoys(keys, col, attribute_id, fk_values)
        ]
    if not complete:
        if comparisons and trace is not None:
            trace.unchecked = True
        return False
    best: float | None = None
    for compare in comparisons:
        counts = compare()
        if counts is None:
            continue
        best = max(best or 0.0, counts[0] / counts[1])
        if share < _CHANCE_FACTOR * best:
            break
    if best is None and unfinished.unchecked and trace is not None:
        trace.unchecked = True
    beats = best is not None and share >= _CHANCE_FACTOR * best
    logger.info(
        "resolve_semantic_fks [chance]: %s.%s -> %s.%s holds %d/%d of its values "
        "(%.1f%%; %s hold %s); %s",
        col.get("table_name"),
        col.get("name"),
        target["table_name"],
        target["column_name"],
        matched,
        total,
        share * 100,
        kind,
        "nothing measurable" if best is None else f"up to {best:.1%}",
        "taken" if beats else "not taken",
    )
    return beats


def _all_integers(values: list[Any]) -> bool:
    return bool(values) and all(
        isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in values
    )


def _median_length(values: list[Any] | None) -> float | None:
    lengths = sorted(len(str(v).strip()) for v in values or [] if v is not None)
    return lengths[len(lengths) // 2] if lengths else None


def _decoys(
    keys: _KeyIndex, col: dict[str, Any], attribute_id: str, fk_values: list[Any]
) -> list[str]:
    """Key columns *col* cannot refer to whose text is about as long as its own.

    On tables other than *col*'s and the pick's, and named with no word in
    common with *col*; closest in median length first.
    """
    length = _median_length(fk_values)
    if length is None:
        return []
    target = keys.target(attribute_id) or {}
    own_tables = {col.get("table_id"), target.get("table_id")}
    fk_name = str(col.get("name") or "")
    scored: list[tuple[float, str, str, str]] = []
    for row, values in keys.stored():
        if row["attribute_id"] == attribute_id or row["table_id"] in own_tables:
            continue
        if not values or not all(isinstance(v, str) for v in values):
            continue
        if _names_share_a_word(fk_name, row["column_name"], row["table_name"]):
            continue
        decoy_length = _median_length(values)
        if decoy_length is None or abs(decoy_length - length) > _DECOY_LENGTH_SLACK:
            continue
        scored.append(
            (
                abs(decoy_length - length),
                row["table_name"],
                row["column_name"],
                row["attribute_id"],
            )
        )
    return [attribute for *_, attribute in sorted(scored)[:_DECOY_COLUMNS]]


def _full_containment(
    keys: _KeyIndex, col: dict[str, Any], attribute_id: str, *, trim: bool = False
) -> float | None:
    """Share of *col*'s distinct non-null values found in the attribute's column."""
    counts = _full_counts(keys, col, attribute_id, trim=trim)
    return counts[0] / counts[1] if counts else None


class _Counts(NamedTuple):
    """FK values held by a key column, out of *total*, and whether *total* is all of them."""

    matched: int
    total: int
    complete: bool = True


def _full_counts(
    keys: _KeyIndex,
    col: dict[str, Any],
    attribute_id: str,
    *,
    trim: bool = False,
    offset: int = 0,
    capped: bool = True,
    trace: _Trace | None = None,
) -> _Counts | None:
    """*col*'s distinct non-null values held by the attribute's column, and all of them.

    Computed over the whole of both columns, not their stored lowest values;
    with *offset*, each FK value is shifted by it first. Retried with both
    sides cast to text when the plain comparison fails; with *trim*, compared
    as trimmed text only. A count that times out or loses its connection is
    retried once over at most :data:`_CAPPED_FK_VALUES` distinct FK values,
    unless *capped* is false, and never as text, which would cost as much
    again; when that retry fails too, for any reason, there is no count. A
    capped count that reached the cap is not ``complete``. ``None`` when the
    target is unknown, the query cannot run, or *col* holds no values; *trace*
    is marked unchecked when it is because the count did not finish.
    """
    target = keys.target(attribute_id)
    if target is None:
        return None
    limits = (None, _CAPPED_FK_VALUES) if capped else (None,)
    for as_text in (True,) if trim else (False, True):
        for limit in limits:
            sql: str | None = None
            try:
                sql = _containment_sql(
                    keys.connector,
                    col,
                    target,
                    as_text=as_text,
                    trim=trim,
                    offset=offset,
                    limit=limit,
                )
                df = execute_fk_check(keys.connector, sql)
            except Exception as exc:
                logger.info(
                    "resolve_semantic_fks [containment]: %s.%s -> %s.%s failed%s%s (%s)",
                    col.get("table_name"),
                    col.get("name"),
                    target["table_name"],
                    target["column_name"],
                    " as text" if as_text else "",
                    f" over {limit} values" if limit else "",
                    type(exc).__name__,
                )
                gave_up = _gave_up(exc, sql)
                if gave_up:
                    # Before the return below: a retry the spent budget refused
                    # has to leave the column to the next run.
                    _record_fk_failure(
                        keys.connector,
                        "FK containment",
                        col,
                        target,
                        exc,
                    )
                if not gave_up and not limit:
                    break
                if limit or not capped:
                    if trace is not None:
                        trace.unchecked = True
                    return None
                continue
            if df is None or len(df) == 0:
                return None
            total, matched = df.iloc[0, 0], df.iloc[0, 1]
            if not total:
                return None
            return _Counts(
                int(matched or 0),
                int(total),
                complete=limit is None or int(total) < limit,
            )
    return None


def _gave_up(exc: BaseException, statement: str | None = None) -> bool:
    """Whether *exc* is the warehouse giving up, not the SQL being wrong.

    It ran out of time, memory or disk, or the connection was lost.

    Pass the *statement* that was executed: drivers echo it in their errors, and
    a marker phrase inside the SQL is not a diagnosis.
    """
    return (
        isinstance(exc, TimeoutError)
        or is_infrastructure_error(exc, statement)
        or is_resource_exhausted(exc, statement)
        or is_timeout_error(exc, statement)
    )


def _record_fk_failure(
    connector: SQLDatabase,
    kind: str,
    col: dict[str, Any],
    target: dict[str, Any],
    exc: Exception,
) -> None:
    """Name an FK check that could not finish in the compile summary.

    Its column is left to the next run when the spent budget refused the check.
    After any other failure the caller decides whether evidence is missing.
    """
    if isinstance(exc, FkCheckBudgetExhausted):
        defer_fk_column(connector, col["id"])
    record_probe_skip(
        connector,
        kind,
        _table_label(col),
        f"{col.get('name')} -> {_table_label(target)}.{target['column_name']}",
        _skip_reason(exc),
    )


def _table_label(row: dict[str, Any]) -> str:
    """The row's table, with its schema: another schema may hold a namesake."""
    schema = row.get("schema_name")
    return f"{schema}.{row['table_name']}" if schema else str(row["table_name"])


def _skip_reason(exc: Exception) -> str:
    """What the compile summary gives as the reason for a check that failed."""
    if isinstance(exc, FkCheckBudgetExhausted):
        return str(exc)
    return type(exc).__name__


def _text_cast_type(connector: SQLDatabase) -> str:
    """The type a join casts both sides to when it compares them as text.

    The connector names it, because only it knows whether its engine's
    spelling of TEXT can be compared (Oracle's, CLOB, cannot).
    """
    cast_type = getattr(connector, "text_cast_type", None)
    if not isinstance(cast_type, str) or not cast_type:
        return "TEXT"
    return cast_type


def _compared(
    expression: exp.Expression,
    *,
    as_text: bool,
    trim: bool,
    cast_type: str = "TEXT",
) -> exp.Expression:
    """*expression* as a join compares it: cast to text, and trimmed."""
    if as_text or trim:
        # Parsed without a dialect on purpose: reading TEXT as ClickHouse
        # would drop the Nullable() the rendered cast has always carried.
        expression = exp.cast(expression, cast_type)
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
    offset: int = 0,
    limit: int | None = None,
) -> str:
    """Count *col*'s distinct values, and those the target column holds.

    With *offset*, each FK value is shifted by it before the lookup; with
    *limit*, at most that many distinct FK values are counted.

    Membership is tested with ``IN`` rather than a ``LEFT JOIN``: ClickHouse
    fills an unmatched join row with the type's default instead of NULL unless
    ``join_use_nulls`` is set, which would count every FK value as held.
    """
    dialect = getattr(connector, "dialect", None) or None
    cast_type = _text_cast_type(connector)
    fk = _compared(
        exp.Column(this=exp.to_identifier(str(col["name"]), quoted=True)),
        as_text=as_text,
        trim=trim,
        cast_type=cast_type,
    )
    key = _compared(
        exp.Column(this=exp.to_identifier(str(target["column_name"]), quoted=True)),
        as_text=as_text,
        trim=trim,
        cast_type=cast_type,
    )

    def render(expression: exp.Expression) -> str:
        try:
            return expression.sql(dialect=dialect)
        except ValueError:
            return expression.sql()

    source = connector.qualify(col.get("schema_name"), col["table_name"])
    target_table = connector.qualify(target.get("schema_name"), target["table_name"])
    values = (
        f"SELECT DISTINCT {render(fk)} AS v FROM {source} "
        f"WHERE {render(exp.column(str(col['name']), quoted=True))} IS NOT NULL"
    )
    if limit:
        values = with_row_limit(values, limit, dialect)
    shifted = f"f.v {'-' if offset < 0 else '+'} {abs(offset)}" if offset else "f.v"
    return (
        # The membership test sits below the aggregate: SQL Server refuses a
        # subquery inside one.
        "SELECT COUNT(*) AS total, SUM(m.held) AS matched FROM "
        f"(SELECT CASE WHEN {shifted} IN "
        f"(SELECT {render(key)} FROM {target_table}) THEN 1 ELSE 0 END AS held FROM "
        f"({values}) f) m"
    )


def _source_matches(
    connector: SQLDatabase,
    col: dict[str, Any],
    target: dict[str, Any],
    *,
    as_text: bool,
    trim: bool,
    full_coverage: bool,
) -> bool | None:
    """Verify multiplicity, and coverage only when the edge claims it.

    A left join cannot lose input rows. Extra rows therefore prove fanout;
    counting non-null matches separately catches a missing value even when
    a duplicate elsewhere would cancel it in an inner join.
    """
    try:
        source = connector.qualify(col.get("schema_name"), col["table_name"])
        parent = connector.qualify(target.get("schema_name"), target["table_name"])
        left, right = _join_operands(connector, col, target, as_text=as_text, trim=trim)
        # Count the raw population. Oracle turns a space-only value into NULL
        # when trimmed: that is a missing match, not a missing input.
        raw, _ = _join_operands(connector, col, target, as_text=False)
        # SQLite can choose a different collation when the parent comes first.
        predicates = [f"{left} = {right}"]
        if getattr(connector, "dialect", None) == "sqlite":
            predicates.append(f"{right} = {left}")
        for predicate in predicates:
            # Oracle rejects a scalar subquery beside an ungrouped aggregate.
            sql = (
                "SELECT i.inputs, j.joined_rows, j.matched_rows FROM "
                f"(SELECT COUNT(*) AS inputs FROM {source} s WHERE {raw} IS NOT NULL) i "
                f"CROSS JOIN (SELECT COUNT(*) AS joined_rows, COUNT({right}) AS matched_rows "
                f"FROM {source} s LEFT JOIN {parent} t ON {predicate} "
                f"WHERE {raw} IS NOT NULL) j"
            )
            if getattr(connector, "dialect", None) == "clickhouse":
                # Default-filled outer rows count as matches even for absent keys.
                sql += " SETTINGS join_use_nulls = 1"
            result = execute_fk_check(connector, sql)
            if result is None or result.shape != (1, 3):
                return None
            inputs, joined, matched = result.iloc[0]
            if not (inputs == joined and 0 < matched <= inputs):
                return False
            if full_coverage and matched != inputs:
                return False
    except Exception as exc:
        logger.info(
            "resolve_semantic_fks [join]: final join check failed (%s)",
            type(exc).__name__,
        )
        _record_fk_failure(connector, "FK join", col, target, exc)
        return None
    return True


def _join_operands(
    connector: SQLDatabase,
    col: dict[str, Any],
    target: dict[str, Any],
    *,
    as_text: bool,
    trim: bool = False,
) -> tuple[str, str]:
    """Render the same qualified operands for probing and final validation."""
    dialect = getattr(connector, "dialect", None) or None
    cast_type = _text_cast_type(connector)
    left = _compared(
        exp.Column(
            this=exp.to_identifier(str(col["name"]), quoted=True),
            table=exp.to_identifier("s"),
        ),
        as_text=as_text,
        trim=trim,
        cast_type=cast_type,
    )
    right = _compared(
        exp.Column(
            this=exp.to_identifier(str(target["column_name"]), quoted=True),
            table=exp.to_identifier("t"),
        ),
        as_text=as_text,
        trim=trim,
        cast_type=cast_type,
    )
    try:
        return left.sql(dialect=dialect), right.sql(dialect=dialect)
    except ValueError:
        return left.sql(), right.sql()


def _join_probe_sql(
    connector: SQLDatabase,
    col: dict[str, Any],
    target: dict[str, Any],
    *,
    as_text: bool,
    trim: bool = False,
) -> str:
    """SELECT 1 over the two columns, capped at one row."""
    dialect = getattr(connector, "dialect", None) or None
    left, right = _join_operands(connector, col, target, as_text=as_text, trim=trim)
    rendered = f"{left} = {right}"
    source = connector.qualify(col.get("schema_name"), col["table_name"])
    target_table = connector.qualify(target.get("schema_name"), target["table_name"])
    return with_row_limit(
        f"SELECT 1 AS hit FROM {source} s JOIN {target_table} t ON {rendered}",
        1,
        dialect,
    )


def _duplicate_target_key_sql(
    connector: SQLDatabase,
    target: dict[str, Any],
    *,
    as_text: bool,
    trim: bool,
) -> str:
    """Return at most one witness of a duplicate in the proposed target key."""
    dialect = getattr(connector, "dialect", None) or None
    column = _compared(
        exp.column(str(target["column_name"]), quoted=True),
        as_text=as_text,
        trim=trim,
        cast_type=_text_cast_type(connector),
    )
    try:
        key = column.sql(dialect=dialect)
    except ValueError:
        key = column.sql()
    table = connector.qualify(target.get("schema_name"), target["table_name"])
    return with_row_limit(
        f"SELECT 1 AS duplicate_key FROM {table} WHERE {key} IS NOT NULL "
        f"GROUP BY {key} HAVING COUNT(*) > 1",
        1,
        dialect,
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
    trace: _Trace | None = None,
) -> str | None:
    """Ask the LLM which candidate column the foreign key references.

    Returns the ``column_id`` from the chosen hit's metadata, or ``None`` when
    the LLM is not confident enough to pick any candidate. A valid pick's
    stated reason goes to *trace*.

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

    if trace is not None:
        trace.rationale = (result.rationale or "").strip() or None
    return selected
