# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Semantic compilation entry: flat table-by-table taxonomy pass."""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import TracebackType

from auto_ontology.dal.datasources import (
    fetch_all_tables_without_term,
    fetch_table_column_names,
    fetch_table_context,
    fetch_table_keys,
)
from auto_ontology.infra.feature_flags import (
    is_flag_enabled,
)
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.domain import DomainSummary, load_domain_summary
from auto_ontology.semantic.fk_suggester import (
    build_column_table_index,
    build_key_table_index,
)
from auto_ontology.semantic.embed import SemanticEmbedder
from auto_ontology.semantic.models import ProcessTableResult
from auto_ontology.semantic.visit_enter import process_table, reset_sampling_breaker

logger = logging.getLogger(__name__)

#: Tables compiled at once when ``SEMANTIC_TABLE_WORKERS`` is unset. Each table
#: makes its own LLM calls, so a model endpoint that accepts more concurrent
#: requests can take a higher value. Commits stay in table order either way.
_DEFAULT_WORKERS = 3
_FAILED_TABLE_LOG_LIMIT = 20

# Returned by a table worker whose processing raised, so the run can tell a
# failed table from one it skipped on purpose (no columns, or cancelled).
_FAILED = object()


def _workers() -> int:
    """``SEMANTIC_TABLE_WORKERS`` as a positive int, or the default when unset."""
    raw = os.environ.get("SEMANTIC_TABLE_WORKERS", "").strip()
    if not raw:
        return _DEFAULT_WORKERS
    try:
        workers = int(raw)
    except ValueError:
        workers = 0
    if workers < 1:
        raise ValueError(
            f"SEMANTIC_TABLE_WORKERS must be a positive whole number, got {raw!r}"
        )
    return workers


def _summarize_table_names(table_names: list[str]) -> str:
    """Keep failure logs bounded while the exception retains every table name."""
    names = sorted(table_names)
    shown = ", ".join(names[:_FAILED_TABLE_LOG_LIMIT])
    omitted = len(names) - _FAILED_TABLE_LOG_LIMIT
    return f"{shown}, and {omitted} more" if omitted > 0 else shown


_UNLABELLED_COLUMN_LOG_LIMIT = 10


def _summarize_column_names(columns: list[str]) -> str:
    """A table's unlabelled columns for the log, bounded like the table names."""
    shown = ", ".join(columns[:_UNLABELLED_COLUMN_LOG_LIMIT])
    omitted = len(columns) - _UNLABELLED_COLUMN_LOG_LIMIT
    return f"{shown}, and {omitted} more" if omitted > 0 else shown


class TableCompilationError(RuntimeError):
    """One or more tables raised during :func:`compile_semantic_layer`.

    Raised only after every table has had its turn, so one bad table still
    does not stop the others. It carries the count of tables that did compile,
    so a caller can finish the stages that build on them before re-raising.

    A later pass retries only tables with no Term. The table IDs let callers
    keep later stages from creating fallback Terms for failed tables.
    """

    def __init__(
        self,
        failed_tables: list[str],
        compiled: int,
        total: int,
        *,
        failed_table_ids: frozenset[str] = frozenset(),
    ) -> None:
        self.failed_tables = failed_tables
        self.failed_table_ids = failed_table_ids
        self.compiled = compiled
        self.total = total
        super().__init__(
            f"{len(failed_tables)} of {total} table(s) failed to compile: "
            f"{_summarize_table_names(failed_tables)}"
        )


def _qualified_name(table: dict) -> str:
    schema = table.get("schema_name")
    return f"{schema}.{table['name']}" if schema else table["name"]


class _OrderedCommitQueue:
    """Coordinate table commit turns without serializing LLM extraction."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._next_position = 0
        self._skipped: set[int] = set()

    def wait(self, position: int) -> None:
        with self._condition:
            while position != self._next_position:
                self._condition.wait()

    def advance(self, position: int) -> None:
        with self._condition:
            while position != self._next_position:
                self._condition.wait()
            self._advance_locked()

    def skip(self, position: int) -> None:
        """Give up a turn **without** waiting for it to come round.

        Giving up a turn used to mean waiting for it first, which holds a pool
        worker for as long as the tables ahead take — and the workers are few
        (``SEMANTIC_TABLE_WORKERS``). Cancelling a backlog makes every queued table skip at
        once, so that cost lands exactly when the point is to stop quickly.

        Recording the skip instead releases the worker immediately, and also
        allows a position to be given up out of order, which waiting cannot
        express at all: a skip of a position whose predecessors have not had
        their turns would simply block forever.

        The skip is consumed when its turn arrives, cascading through any run
        of consecutive skips.
        """
        with self._condition:
            self._skipped.add(position)
            self._drain_skipped_locked()
            self._condition.notify_all()

    def _advance_locked(self) -> None:
        self._next_position += 1
        self._drain_skipped_locked()
        self._condition.notify_all()

    def _drain_skipped_locked(self) -> None:
        while self._next_position in self._skipped:
            self._skipped.discard(self._next_position)
            self._next_position += 1


class _OrderedCommitSlot:
    """One table's turn in a compilation-wide canonical commit sequence."""

    def __init__(self, queue: _OrderedCommitQueue, position: int) -> None:
        self._queue = queue
        self._position = position
        self._entered = False
        self._completed = False

    def __enter__(self) -> None:
        self._queue.wait(self._position)
        self._entered = True

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._queue.advance(self._position)
        self._completed = True

    def skip_if_unused(self) -> None:
        """Give up this turn when processing returned before committing.

        Non-blocking (see :meth:`_OrderedCommitQueue.skip`): waiting for the
        turn would hold a pool worker, and cancellation makes every queued
        table skip at once.
        """
        if self._entered or self._completed:
            return
        self._queue.skip(self._position)
        self._completed = True


def _table_commit_key(database_name: str, table: dict) -> tuple[str, ...]:
    """Canonical table order used to decide unqualified Term-name ownership."""
    parts = (
        database_name,
        str(table.get("schema_name") or ""),
        str(table.get("name") or ""),
    )
    return (*[part.casefold() for part in parts], *parts, str(table.get("id") or ""))


def compile_semantic_layer(
    database_name: str,
    *,
    domain_summary: DomainSummary | None = None,
    embedder: SemanticEmbedder | None = None,
) -> int:
    """Run full taxonomy compilation over every table in the store.

    Tables are processed in parallel (LLM calls for FK detection and term
    extraction run concurrently). Term commits run in canonical table order,
    making ownership of an unqualified colliding name deterministic while
    leaving the expensive LLM work parallel.

    Returns the number of tables compiled. A table that raises does not stop
    the others; once every table has run, :class:`TableCompilationError` is
    raised naming the failed ones, so the pass is not reported as a success.
    """
    workers = _workers()
    # A warehouse that was unreachable during an earlier run in this worker
    # must not stay un-sampled for this one.
    reset_sampling_breaker(database_name)
    summary = domain_summary or load_domain_summary(database_name)
    tables = sorted(
        fetch_all_tables_without_term(database_name),
        key=lambda table: _table_commit_key(database_name, table),
    )
    # Every table's key, read once: FK detection nominates columns named after
    # another table, and on a recompile most of those tables already have Terms.
    key_tables = build_key_table_index(fetch_table_keys(database_name))
    # And every table's column names, for text columns named like another
    # table's (sessions_v.ZoneName and zone_v.ZoneName).
    column_tables = build_column_table_index(fetch_table_column_names(database_name))
    same_name_keys: dict[tuple[str, str, str], bool | None] = {}
    commit_queue = _OrderedCommitQueue()
    # Read once per run, not once per table: the flag lives in Postgres and
    # tables are processed in parallel, so a per-table read would be hundreds
    # of connections and could also change mid-run.
    is_probe_distinct_values = is_flag_enabled("distinct_value_probing_enabled")
    if not is_probe_distinct_values:
        logger.info(
            "Distinct value probing is disabled in settings — sampling rows as "
            "usual, but skipping the per-column DISTINCT probes"
        )
    is_probe_key_values = is_flag_enabled("semantic_fk_validation_enabled")
    if not is_probe_key_values:
        logger.info(
            "semantic_fk_validation is off — skipping the key-value probes "
            "semantic FK resolution would compare"
        )
    is_extract_table_sql_attributes = is_flag_enabled("table_sql_attributes_enabled")
    if is_extract_table_sql_attributes:
        logger.info(
            "table_sql_attributes is on — proposing SQL attributes from each "
            "term's columns"
        )

    # Read once per run for the same reason as the flags above.
    is_mark_junction_tables = is_flag_enabled("junction_tables_enabled")
    if is_mark_junction_tables:
        logger.info(
            "junction_tables is on — marking tables the FK-detection call "
            "classifies as junctions"
        )
    is_generate_descriptions = is_flag_enabled("description_generation_enabled")
    is_profile_uniqueness = is_flag_enabled("data_profiling_enabled")
    is_capture_sample_values = is_flag_enabled("columns_sample_values_enabled")
    is_detect_date_formats = is_flag_enabled("date_time_format_detection_enabled")
    is_sample_values_from_descriptions = is_flag_enabled(
        "description_sample_values_enabled"
    )
    if is_sample_values_from_descriptions:
        logger.info(
            "description_sample_values is on — taking sample values from column "
            "descriptions; no sample or distinct values are queried or stored"
        )
    if is_generate_descriptions:
        logger.info(
            "description_generation is on — writing LLM descriptions for "
            "undocumented columns"
        )

    # Set the first time a table is dropped, so the "we are cancelling" line is
    # logged once rather than once per table.
    cancel_logged = threading.Event()

    def _process(
        table: dict, position: int, display_index: int
    ) -> ProcessTableResult | object | None:
        commit_slot = _OrderedCommitSlot(commit_queue, position)
        table_name = table["name"]
        # Checked here rather than before submitting: every table is queued up
        # front, so this is what turns the backlog into no-ops and lets the pool
        # drain in about one table's time instead of one database's.
        if is_cancelled():
            if not cancel_logged.is_set():
                cancel_logged.set()
                # Say this out loud: the tables already running cannot be
                # interrupted, and one mid-LLM-call can take minutes. Without a
                # line here the pass goes silent and looks wedged.
                logger.info(
                    "Compilation cancelled — dropping the queued tables and "
                    "waiting for the up-to-%d already running to finish",
                    workers,
                )
            commit_slot.skip_if_unused()
            return None
        try:
            ctx = fetch_table_context(table["id"])

            if not ctx.get("columns"):
                logger.warning("Table %s has no columns — skipping", table_name)
                return None

            logger.info(
                "[%d/%d] Processing table: %s",
                display_index,
                len(tables),
                table_name,
            )
            return process_table(
                table,
                ctx,
                domain_summary=summary,
                embedder=embedder,
                database_name=database_name,
                probe_distinct_values=is_probe_distinct_values,
                probe_key_values=is_probe_key_values,
                extract_table_sql_attributes=is_extract_table_sql_attributes,
                mark_junction_tables=is_mark_junction_tables,
                generate_descriptions=is_generate_descriptions,
                profile_uniqueness=is_profile_uniqueness,
                capture_sample_values=is_capture_sample_values,
                detect_date_formats=is_detect_date_formats,
                sample_values_from_descriptions=is_sample_values_from_descriptions,
                commit_slot=commit_slot,
                key_tables=key_tables,
                column_tables=column_tables,
                same_name_keys=same_name_keys,
            )
        except Exception:
            logger.exception("Unexpected error processing table %s", table_name)
            return _FAILED
        finally:
            commit_slot.skip_if_unused()

    count = 0
    failed_tables: dict[str, str] = {}
    sql_attr_failures: dict[str, list[str]] = {}
    unlabelled: dict[str, list[str]] = {}

    if embedder is not None:
        embedder.vdb.create_index()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_process, table, position, position + 1): table
            for position, table in enumerate(tables)
        }
        for future in as_completed(futures):
            result = future.result()
            if result is _FAILED:
                failed_table = futures[future]
                failed_tables[failed_table["id"]] = _qualified_name(failed_table)
            elif result is not None:
                count += 1
                logger.debug(
                    "  terms=%s attrs=%s sql_attrs=%s",
                    result.term_names,
                    result.attr_names,
                    result.sql_attr_names,
                )
                if result.sql_attr_failed_terms:
                    qualified = _qualified_name(futures[future])
                    sql_attr_failures[qualified] = result.sql_attr_failed_terms
                if result.unlabelled_columns:
                    unlabelled[_qualified_name(futures[future])] = (
                        result.unlabelled_columns
                    )

    if sql_attr_failures:
        logger.error(
            "SQL attribute extraction failed for %d table(s): %s. These tables "
            "already have Terms, so recompiling will not retry them.",
            len(sql_attr_failures),
            "; ".join(
                f"{table} ({', '.join(terms)})"
                for table, terms in sorted(sql_attr_failures.items())
            ),
        )

    if unlabelled:
        logger.warning(
            "Term labelling left %d column(s) of %d table(s) under their column "
            "names: %s. These tables already have Terms, so recompiling will not "
            "retry them.",
            sum(len(columns) for columns in unlabelled.values()),
            len(unlabelled),
            "; ".join(
                f"{table} ({_summarize_column_names(columns)})"
                for table, columns in sorted(unlabelled.items())
            ),
        )

    cancelled = is_cancelled()
    failed_table_names = list(failed_tables.values())
    if failed_tables:
        logger.error(
            "Compilation %s with failures — %d table(s) processed, %d failed: %s",
            "cancelled" if cancelled else "complete",
            count,
            len(failed_tables),
            _summarize_table_names(failed_table_names),
        )

    if cancelled:
        logger.info(
            "Compilation cancelled — %d of %d table(s) compiled before stopping",
            count,
            len(tables),
        )
    elif not failed_tables:
        logger.info("Compilation complete — %d table(s) processed", count)

    if failed_tables:
        # This pass must not be recorded as a success with tables missing.
        raise TableCompilationError(
            sorted(failed_table_names),
            count,
            len(tables),
            failed_table_ids=frozenset(failed_tables),
        )
    return count
