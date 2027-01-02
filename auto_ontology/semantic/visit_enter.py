# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-table taxonomy compilation: FK detection, Term + ColumnAttributes."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import Future
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, datetime, time as dt_time
from decimal import Decimal
from itertools import combinations, islice
from typing import TYPE_CHECKING, Any, Iterator, Sequence

import pandas as pd
from psycopg.errors import DeadlockDetected
from sqlalchemy.exc import DBAPIError

from auto_ontology.connectors import get_connectors
from auto_ontology.connectors.db_errors import (
    is_infrastructure_error,
    is_lost_during_query,
)
from auto_ontology.dal.attributes import merge_column_attribute
from auto_ontology.dal.datasources import (
    begin_profiled_key_refresh,
    clear_column_values,
    mark_table_as_junction,
    set_not_useful_columns,
    store_column_date_formats,
    store_column_distinct_ratios,
    store_column_distinct_values,
    store_column_sample_values,
    store_column_sample_values_complete,
    store_column_uniqueness,
    store_column_value_notes,
    store_empty_column_marks,
    store_profiled_key,
)
from auto_ontology.dal.pii import pii_tagged_column_ids
from auto_ontology.dal.session import write_transaction
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.constants import SQL_ATTR_SOURCE_TABLE
from auto_ontology.semantic.date_format import infer_date_format, is_date_type
from auto_ontology.dal.terms import (
    fetch_terms_and_attributes_for_table,
    upsert_table_term,
)
from auto_ontology.semantic.deterministic import (
    column_attribute_specs,
    fill_missing_column_descriptions,
    lacks_description,
)
from auto_ontology.semantic.description_values import apply_description_values
from auto_ontology.semantic.domain import DomainSummary
from auto_ontology.semantic.embed import _MAX_EMBEDDED_JSON_SAMPLE_LEN, SemanticEmbedder
from auto_ontology.semantic.fk_suggester import (
    ColumnTableIndex,
    KeyTableIndex,
    declared_pk_column_names,
    suggest_potential_foreign_keys,
)
from auto_ontology.semantic.models import ColumnAttributeSpec, ProcessTableResult
from auto_ontology.semantic.sql_attribute_extractor import extract_sql_attributes
from auto_ontology.semantic.value_notes import TEXT_TYPES, value_notes
from auto_ontology.semantic.term_extractor import (
    apply_display_names_to_specs,
    extract_term,
)
from auto_ontology.server.sql_attributes.service import (
    SqlAttributeExpressionConflict,
    SqlAttributeNameConflict,
    create_sql_attribute,
)
from auto_ontology.utils.sql_identifiers import quoted_identifier
from auto_ontology.utils.sql_limits import with_row_limit

if TYPE_CHECKING:
    from auto_ontology.connectors.base import SQLDatabase

logger = logging.getLogger(__name__)

# Row cap for the per-column profiling sample.
_PROFILING_SAMPLE_LIMIT = 1000
# Seed for engines that can repeat a random sample, so recompiling an unchanged
# table profiles the same rows.
_RANDOM_SAMPLE_SEED = 7
# A percentage sample aims for this many times the cap, so rounding and block
# sampling still fill it; the LIMIT keeps it at the cap.
_RANDOM_SAMPLE_OVERSAMPLING = 2
# Postgres SYSTEM sampling takes whole pages, and pages hold neighbouring rows
# (often one day each). 2x the cap is ~10 pages; 20x spreads the sample over
# ~100 pages and still reads only 20,000 rows.
_POSTGRES_PAGE_OVERSAMPLING = 20
# How long a profiling query may run before it is cancelled, on connectors that
# support a cap. A bounded sample off a healthy warehouse is seconds; anything
# past this is an engine that cannot get resources, and waiting out the driver's
# own timeout (900s on Kyuubi) buys nothing.
_PROFILING_QUERY_TIMEOUT_SECONDS = 120
# Consecutive sample failures after which sampling is abandoned for the run.
_MAX_CONSECUTIVE_SAMPLE_FAILURES = 3
# Most-common values kept per column.
_PROFILING_TOP_N = 5
# Columns checked by one statement that counts their values (``_count_empty_columns``).
_EMPTY_COLUMN_COUNT_BATCH = 500
# Lowest distinct values kept per suspected FK/PK column (`distinct_values`).
KEY_DISTINCT_VALUES_LIMIT = 20
# Share of sampled non-null values that must be distinct for a column to count
# as unique. Below 1 so a stray duplicate or a dirty row does not hide a key;
# under 20 values it still means every value distinct.
_UNIQUE_RATIO = 0.95

# Bound both the quadratic search for triples and the full-table checks.
_MAX_TRIPLE_COMPANIONS = 16
_MAX_COMPOSITE_PROBES = 3
# String sample values longer than this are persisted only when the column's
# values repeat: in a mostly-distinct column a long value is prose (a comment,
# a note), while in a repeating one it is a category or a name.
_MAX_SAMPLE_VALUE_LEN = 30
# String sample values longer than this are never persisted, so a blob never
# reaches a prompt.
_MAX_REPEATED_SAMPLE_VALUE_LEN = 200
# Declared data-type substrings whose sample values are not persisted.
_EXCLUDED_SAMPLE_TYPES = ("date", "time", "timestamp", "datetime", "uuid")
# A text column with at most this many distinct values is treated as
# categorical: we capture its full distinct value set (via a DISTINCT probe)
# instead of only the most-common values from the sample. This ensures
# rare-but-meaningful enum values (e.g. 'Banned', 'Restricted') land in the
# description even when the sample holds none of their rows. The sample's own
# distinct count decides whether to probe: the table holds at least as many, so
# a sample past this cap rules the column out.
_LOW_CARDINALITY_MAX = 25
# Declared data-type substrings whose values ``COUNT(DISTINCT ...)`` cannot
# compare on every engine (see ``_is_distinct_countable``).
_NOT_DISTINCT_COUNTABLE_TYPES = (
    "json",
    "array",
    "struct",
    "map",
    "variant",
    "blob",
    "bytea",
)
# Declared data-type substrings treated as free/categorical text.
_TEXT_SAMPLE_TYPES = TEXT_TYPES
# JSONB nested-key names that mark a sibling value as unit-qualified (e.g.
# {"value": 45000, "unit": "annual"}). When a container has one of these,
# every other key in that container is annotated with the unit key's path so
# the SQL generator sees, right next to the value, that it must not compare
# two such values without checking the unit matches.
_UNIT_MARKER_KEYS = ("unit", "units", "uom", "currency", "measure")
# JSONB nested-key name substrings that plausibly hold a date/timestamp
# string. Gates which nested keys are worth pulling example values for below
# — cheap and imprecise by design (a name-based heuristic, not a value-based
# one), since the alternative (capturing examples for every nested key) would
# bloat every JSONB column's description with mostly-irrelevant values.
_DATE_KEY_HINTS = ("date", "_dt", "day", "time", "moment", "schedule", "_on", "_at")

# Shape patterns for free-text values that hold a date/timestamp as a string
# (a JSONB nested leaf, or a "text"-typed column that was never cast to a
# real date type — both are common in these benchmark schemas). Matched
# against the *shape* only (digit widths / separators), never asserting a
# day/month reading for ambiguous slash-separated forms — that can't be
# recovered from the shape alone and a wrong guess would be worse than no
# guess. Order doesn't matter: a value is tested against every pattern and
# can only ever match one (they're mutually exclusive shapes).
_DATE_SHAPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("YYYY-MM-DD", re.compile(r"^\d{4}-\d{2}-\d{2}")),
    ("YYYY/MM/DD", re.compile(r"^\d{4}/\d{1,2}/\d{1,2}$")),
    ("DD/MM/YYYY or MM/DD/YYYY (ambiguous)", re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")),
    ("DD/MM/YY or MM/DD/YY (ambiguous)", re.compile(r"^\d{2}/\d{2}/\d{2}$")),
    ("Mon DD, YYYY", re.compile(r"^[A-Za-z]{3,9} \d{1,2},? \d{4}$")),
)

# Tables are processed in parallel (ThreadPoolExecutor in pipeline.py), but the
# commit phase is serialized so collision-qualified Term names are allocated in
# a stable order and each table's store writes and embedding stay together.
term_commit_lock = threading.Lock()


@contextmanager
def _step(table_name: str, description: str) -> Iterator[None]:
    """Log one compilation step for a table, with how long it took.

    Tables compile in parallel, so every line carries the table name — the
    ``[table] step…`` / ``[table] step done`` pairing is what makes interleaved
    output readable. Most steps are LLM or warehouse round-trips, so the elapsed
    time is the useful part when compilation feels slow.
    """
    logger.info("[%s] %s…", table_name, description)
    started = time.monotonic()
    try:
        yield
    finally:
        logger.info(
            "[%s] %s done in %.1fs", table_name, description, time.monotonic() - started
        )


def terms_with_assignments(
    term_result: Any,
    spec_by_column: dict[str, ColumnAttributeSpec],
) -> list[tuple[Any, list[Any]]]:
    """Terms that have at least one resolvable column attribute."""
    persisted = []
    for term in term_result.terms:
        assignments = [a for a in term.attributes if a.source_column in spec_by_column]
        if assignments:
            persisted.append((term, assignments))
    return persisted


def _resolve_connector(database_name: str | None) -> "SQLDatabase | None":
    """Return the loaded connector whose ``database_name`` matches, or None."""
    if not database_name:
        return None
    key = database_name.casefold()
    for connector in get_connectors():
        db = getattr(connector, "database_name", None)
        if db is not None and db.casefold() == key:
            return connector
    return None


@dataclass
class ProfilingCost:
    """Source reads and seconds one table's profiling spent, by phase.

    ``sampling`` is the sample itself (a row count or estimate, the random
    sample, the first-rows fallback); ``category`` is the per-column DISTINCT
    check that proves a category list complete. Everything else (uniqueness,
    empty-column counts) is ``other``. A failed read counts too: it cost the
    source the same.
    """

    reads: Counter = field(default_factory=Counter)
    seconds: defaultdict = field(default_factory=lambda: defaultdict(float))

    def summary(self) -> str:
        return ", ".join(
            f"{phase} {self.reads[phase]} ({self.seconds[phase]:.1f}s)"
            for phase in ("sampling", "category", "other")
        )


_profiling_cost: ContextVar[ProfilingCost | None] = ContextVar(
    "profiling_cost", default=None
)
_profiling_phase: ContextVar[str] = ContextVar("profiling_phase", default="other")


@contextmanager
def _phase(name: str) -> Iterator[None]:
    token = _profiling_phase.set(name)
    try:
        yield
    finally:
        _profiling_phase.reset(token)


def execute_capped(connector: "SQLDatabase", sql: str) -> pd.DataFrame:
    """Run a profiling query, capped on connectors that advertise a free cap.

    ``is True`` rather than a plain truthiness check: a test double answers
    every attribute with something truthy, and silently passing ``timeout_s``
    to a connector that does not take it would be a TypeError in production.
    """
    cost = _profiling_cost.get()
    started = time.monotonic()
    try:
        if getattr(connector, "supports_statement_timeout", False) is True:
            return connector.execute(sql, timeout_s=_PROFILING_QUERY_TIMEOUT_SECONDS)
        return connector.execute(sql)
    finally:
        if cost is not None:
            phase = _profiling_phase.get()
            cost.reads[phase] += 1
            cost.seconds[phase] += time.monotonic() - started


# What the optional probes (distinct values, ascending key values) may cost one
# source in one run. That many timeouts of one kind of probe, with no success of
# that kind between them, show that its columns are too large to scan that way.
# The number is well above what one large table with several keys, or a few such
# tables profiled together, can reach. Each kind counts alone, because the
# DISTINCT probe can stop early where the ordered one cannot, and would keep
# clearing its timeouts. The total time bounds what is left, scattered timeouts
# included; it is a budget of time rather than of columns so that a source which
# answers quickly is probed in full, however wide its tables are. A probe that
# is already running when the budget ends is left to finish. The time is the sum
# over all probes, not wall-clock time: tables are profiled in parallel, so with
# three at once it can run out after a third of it has passed.
_MAX_PROBE_TIMEOUTS = int(os.environ.get("SEMANTIC_PROBE_MAX_TIMEOUTS", "10"))
_MAX_PROBE_SECONDS = int(os.environ.get("SEMANTIC_PROBE_BUDGET_SECONDS", "10800"))
# What the queries that validate inferred FKs may cost one source in one run.
# Apart from the probes' budget: an inferred FK is stored only after its join
# check ran, so sharing one would let slow profiling cost a run all its FKs.
# Summed over parallel checks in the same way.
_MAX_FK_CHECK_SECONDS = int(os.environ.get("SEMANTIC_FK_CHECK_BUDGET_SECONDS", "10800"))
# How many columns or tables one line of the compile summary names.
_SUMMARY_EXAMPLES = 5

# What the compile summary says a skipped or failed read means, by kind.
_SKIP_CONSEQUENCES = {
    "distinct": "sampled values only",
    "ascending": "the key values stored earlier, if any, are kept",
    "row sample": "no values were sampled",
    "random sample": "the first rows were sampled instead",
    "uniqueness": "uniqueness judged from the sample only",
    "empty-column": "columns left unmarked",
    "FK containment": "no full count of the FK's values in the key",
    "FK join": "relationship not stored",
    "FK key uniqueness": "relationships to this key not stored",
    "FK coincidence": "relationship not checked for coincidental values",
}


class FkCheckBudgetExhausted(TimeoutError):
    """The run has spent the time it may use to validate inferred FKs."""

    def __init__(self) -> None:
        super().__init__("FK check time budget exhausted")


class _SamplingCircuitBreaker:
    """Stop sampling a warehouse that has stopped answering sample queries.

    A stalled engine fails every sample the same way and costs the full timeout
    each time — 86 tables x 120s is nearly three hours spent producing no
    sample values at all, on top of which nothing downstream improves. After
    ``_MAX_CONSECUTIVE_SAMPLE_FAILURES`` in a row the rest of the run skips
    sampling and says so once.

    Only timeouts and connectivity failures count. A table that raises because
    of a permission or a type the driver cannot decode says nothing about the
    warehouse, and must not disable sampling for the other 85.

    The distinct and ordered-key probes are optional and can each scan a whole
    column, so they share one time budget per run (``probe``), and each kind has
    a limit of timeouts in a row. Reaching either stops only those probes; the row
    samples of later tables go on. A probe that cannot reach the source still
    counts against the entire source.

    The statement that counts a table's empty columns keeps a streak of its own
    (``record_failure(..., counting=True)``) and does not touch the one above. A
    bounded sample that succeeds resets that streak, so without a streak of its
    own a count that times out on every table would never be stopped and would
    cost its timeout each time. Tripping it stops the counting only: the samples
    go on.

    The whole-table uniqueness check (``record_failure(..., uniqueness=True)``)
    keeps a third streak for the same reason: a successful sample or empty-column
    count must not clear its timeouts. The random sample
    (``record_failure(..., random_sample=True)``) keeps a fourth: the
    ``LIMIT`` sample that replaces a failed one succeeds, and would otherwise
    clear the streak every time. Tripping it stops random sampling only.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._failures: dict[str, int] = defaultdict(int)
        self._tripped: set[str] = set()
        self._count_failures: dict[str, int] = defaultdict(int)
        # Per source: one attempt per (kind, table, column).
        self._probes: dict[
            str, dict[tuple[str, str, str], Future[list[Any] | None]]
        ] = defaultdict(dict)
        # Per source and kind of probe: timeouts in a row.
        self._probe_timeouts: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self._probe_seconds: dict[str, float] = defaultdict(float)
        self._fk_check_seconds: dict[str, float] = defaultdict(float)
        self._fk_deferred: dict[str, set[str]] = defaultdict(set)
        self._probe_skips: dict[str, set[tuple[str, str, str, str]]] = defaultdict(set)
        self._count_tripped: set[str] = set()
        self._unique_failures: dict[str, int] = defaultdict(int)
        self._unique_tripped: set[str] = set()
        self._random_failures: dict[str, int] = defaultdict(int)
        self._random_tripped: set[str] = set()

    @staticmethod
    def _key(connector: "SQLDatabase") -> str:
        # Casefolded to match _resolve_connector: a connector loaded from
        # CONNECTION_STRINGS can spell its database differently from the
        # catalog name a run is compiled under, and a key that disagrees with
        # the reset would leave the breaker open for every later run.
        name = getattr(connector, "database_name", None)
        return str(name).casefold() if name else str(id(connector))

    def is_open(self, connector: "SQLDatabase") -> bool:
        with self._lock:
            return self._key(connector) in self._tripped

    def record_success(self, connector: "SQLDatabase") -> None:
        with self._lock:
            self._failures.pop(self._key(connector), None)

    def count_is_open(self, connector: "SQLDatabase") -> bool:
        with self._lock:
            return self._key(connector) in self._count_tripped

    def record_count_success(self, connector: "SQLDatabase") -> None:
        with self._lock:
            self._count_failures.pop(self._key(connector), None)

    def uniqueness_is_open(self, connector: "SQLDatabase") -> bool:
        with self._lock:
            return self._key(connector) in self._unique_tripped

    def record_uniqueness_success(self, connector: "SQLDatabase") -> None:
        with self._lock:
            self._unique_failures.pop(self._key(connector), None)

    def random_is_open(self, connector: "SQLDatabase") -> bool:
        with self._lock:
            return self._key(connector) in self._random_tripped

    def record_random_success(self, connector: "SQLDatabase") -> None:
        with self._lock:
            self._random_failures.pop(self._key(connector), None)

    def record_failure(
        self,
        connector: "SQLDatabase",
        error: BaseException,
        *,
        counting: bool = False,
        uniqueness: bool = False,
        random_sample: bool = False,
    ) -> bool:
        """Count *error* against the warehouse. Returns whether it counted.

        *counting* marks a failure of the empty-column count, *uniqueness* one
        of the whole-table uniqueness check and *random_sample* one of the random
        sample. Each adds to its own streak, which only a success of the same
        statement resets, and never to the sampling streak, so none can disable
        value sampling. The distinct and key probes go through :meth:`probe`.

        A query cut off while it ran counts towards those separate streaks only.
        A proxy can cut long queries while the source is up, so it must not stop
        the sampling of every later table.
        """
        if not isinstance(error, TimeoutError) and not is_infrastructure_error(error):
            return False
        separate = counting or uniqueness or random_sample
        if not separate and is_lost_during_query(error):
            return False
        key = self._key(connector)
        if random_sample:
            with self._lock:
                self._random_failures[key] += 1
                newly_tripped = (
                    self._random_failures[key] >= _MAX_CONSECUTIVE_SAMPLE_FAILURES
                    and key not in self._random_tripped
                )
                if newly_tripped:
                    self._random_tripped.add(key)
            if newly_tripped:
                logger.warning(
                    "Random sampling disabled for %s — %d consecutive random "
                    "samples timed out or could not reach the warehouse. "
                    "Profiling samples the first rows instead.",
                    key,
                    _MAX_CONSECUTIVE_SAMPLE_FAILURES,
                )
            return True
        if uniqueness:
            with self._lock:
                self._unique_failures[key] += 1
                newly_tripped = (
                    self._unique_failures[key] >= _MAX_CONSECUTIVE_SAMPLE_FAILURES
                    and key not in self._unique_tripped
                )
                if newly_tripped:
                    self._unique_tripped.add(key)
            if newly_tripped:
                logger.warning(
                    "Whole-table uniqueness checks disabled for %s — %d "
                    "consecutive checks timed out or could not reach the "
                    "warehouse. Uniqueness falls back to the sample.",
                    key,
                    _MAX_CONSECUTIVE_SAMPLE_FAILURES,
                )
            return True
        if counting:
            with self._lock:
                self._count_failures[key] += 1
                newly_tripped = (
                    self._count_failures[key] >= _MAX_CONSECUTIVE_SAMPLE_FAILURES
                    and key not in self._count_tripped
                )
                if newly_tripped:
                    self._count_tripped.add(key)
            if newly_tripped:
                logger.warning(
                    "Counting empty columns disabled for %s — %d consecutive "
                    "counts timed out or could not reach the warehouse. Sampling "
                    "continues.",
                    key,
                    _MAX_CONSECUTIVE_SAMPLE_FAILURES,
                )
            return True
        with self._lock:
            self._failures[key] += 1
            if self._failures[key] < _MAX_CONSECUTIVE_SAMPLE_FAILURES:
                return True
            if key in self._tripped:
                return True
            self._tripped.add(key)
        logger.warning(
            "Value sampling disabled for %s — %d consecutive sample queries "
            "timed out or could not reach the warehouse. Compilation continues "
            "without sample values.",
            key,
            _MAX_CONSECUTIVE_SAMPLE_FAILURES,
        )
        return True

    def probe(
        self, connector: "SQLDatabase", kind: str, table: str, column: str, sql: str
    ) -> list[Any] | None:
        """Share a single attempt across table profiling and lazy FK lookups.

        A column is probed at most once per run, whether or not that succeeds.
        So a key whose probe failed early keeps its stored list until the next
        run, even when the source recovers before FK resolution.
        Only claiming the attempt holds the lock. Independent queries can run
        concurrently and callers waiting for the same result release the lock.
        """
        key = self._key(connector)
        with self._lock:
            pending = self._probes[key].get((kind, table, column))
            if pending is None:
                if key in self._tripped:
                    reason = "source sampling disabled"
                elif self._probe_timeouts[key][kind] >= _MAX_PROBE_TIMEOUTS:
                    reason = "probe timeout budget exhausted"
                elif self._probe_seconds[key] >= _MAX_PROBE_SECONDS:
                    reason = "probe time budget exhausted"
                else:
                    reason = None
                if reason:
                    self._probe_skips[key].add((kind, table, column, reason))
                    return None
                result: Future[list[Any] | None] = Future()
                self._probes[key][(kind, table, column)] = result
        if pending is not None:
            return pending.result()

        values = None
        started = time.monotonic()
        try:
            frame = execute_capped(connector, sql)
            self.record_success(connector)
            with self._lock:
                self._probe_timeouts[key].pop(kind, None)
            if frame is not None:
                values = (
                    []
                    if frame.empty
                    else [_json_ready_sample(v) for v in frame.iloc[:, 0].tolist()]
                )
        except Exception as exc:
            self._probe_failed(connector, kind, table, column, exc)
        finally:
            with self._lock:
                self._probe_seconds[key] += time.monotonic() - started
            result.set_result(values)
        return values

    def discard_probe(
        self, connector: "SQLDatabase", kind: str, table: str, column: str
    ) -> None:
        """Drop the values a finished probe read, without allowing another."""
        emptied: Future[list[Any] | None] = Future()
        emptied.set_result(None)
        with self._lock:
            probes = self._probes.get(self._key(connector), {})
            if (kind, table, column) in probes:
                probes[(kind, table, column)] = emptied

    def fk_check(self, connector: "SQLDatabase", sql: str) -> pd.DataFrame:
        """Run a query that validates an inferred FK, within the run's budget.

        Raises:
            FkCheckBudgetExhausted: earlier checks used the budget up. It is a
                ``TimeoutError``, so callers treat it as a check that timed out.
        """
        key = self._key(connector)
        with self._lock:
            if self._fk_check_seconds[key] >= _MAX_FK_CHECK_SECONDS:
                raise FkCheckBudgetExhausted
        started = time.monotonic()
        try:
            return execute_capped(connector, sql)
        finally:
            with self._lock:
                self._fk_check_seconds[key] += time.monotonic() - started

    def record_probe_skip(
        self, connector: "SQLDatabase", kind: str, table: str, column: str, reason: str
    ) -> None:
        """Have the compile summary say that a read was skipped or failed."""
        with self._lock:
            self._probe_skips[self._key(connector)].add((kind, table, column, reason))

    def defer_fk(self, connector: "SQLDatabase", column_id: str) -> None:
        """Remember an FK column that this run could not decide."""
        with self._lock:
            self._fk_deferred[self._key(connector)].add(column_id)

    def settle_fk(self, connector: "SQLDatabase", column_id: str) -> None:
        """Forget a deferral: the column was linked after all."""
        with self._lock:
            self._fk_deferred[self._key(connector)].discard(column_id)

    def deferred_fks(self, database_name: str) -> frozenset[str]:
        with self._lock:
            return frozenset(self._fk_deferred.get(database_name.casefold(), ()))

    def _probe_failed(
        self,
        connector: "SQLDatabase",
        kind: str,
        table: str,
        column: str,
        error: Exception,
    ) -> None:
        key = self._key(connector)
        # A query cut off while it ran is too long for the source, like one that
        # timed out: the next connection tells whether the source is down.
        cut_off = is_lost_during_query(error)
        connection_failure = is_infrastructure_error(error) and not cut_off
        with self._lock:
            if cut_off or (isinstance(error, TimeoutError) and not connection_failure):
                self._probe_timeouts[key][kind] += 1
            self._probe_skips[key].add((kind, table, column, type(error).__name__))
        if connection_failure:
            self.record_failure(connector, error)

    def report_probes(self, database_name: str) -> None:
        """Log the reads the run skipped or lost, and forget them.

        One line per kind and reason, naming a few: a spent budget can skip
        thousands of columns. The debug log names them all.
        """
        with self._lock:
            key = database_name.casefold()
            self._probes.pop(key, None)
            skipped = self._probe_skips.pop(key, set())
        groups: dict[tuple[str, str], list[str]] = defaultdict(list)
        for kind, table, column, reason in sorted(skipped):
            groups[(kind, reason)].append(f"{table}.{column}" if column else table)
        for (kind, reason), names in sorted(groups.items()):
            more = len(names) - _SUMMARY_EXAMPLES
            logger.warning(
                "Compilation summary (%s): incomplete %s check on %s%s (%s); %s",
                database_name,
                kind,
                ", ".join(names[:_SUMMARY_EXAMPLES]),
                f" and {more} more" if more > 0 else "",
                reason,
                _SKIP_CONSEQUENCES[kind],
            )
            if more > 0:
                logger.debug(
                    "Compilation summary (%s): every incomplete %s check (%s): %s",
                    database_name,
                    kind,
                    reason,
                    ", ".join(names),
                )

    def reset(self, database_name: str) -> None:
        key = database_name.casefold()
        with self._lock:
            self._probes.pop(key, None)
            self._probe_timeouts.pop(key, None)
            self._probe_seconds.pop(key, None)
            self._fk_check_seconds.pop(key, None)
            self._fk_deferred.pop(key, None)
            self._probe_skips.pop(key, None)
            self._failures.pop(key, None)
            self._tripped.discard(key)
            self._count_failures.pop(key, None)
            self._count_tripped.discard(key)
            self._unique_failures.pop(key, None)
            self._unique_tripped.discard(key)
            self._random_failures.pop(key, None)
            self._random_tripped.discard(key)


_sampling_breaker = _SamplingCircuitBreaker()


def record_probe_skip(
    connector: "SQLDatabase", kind: str, table: str, column: str, reason: str
) -> None:
    """Have the compile summary say that a read was skipped or failed."""
    _sampling_breaker.record_probe_skip(connector, kind, table, column, reason)


def execute_fk_check(connector: "SQLDatabase", sql: str) -> pd.DataFrame:
    """Run a query that validates an inferred FK; see ``fk_check``."""
    return _sampling_breaker.fk_check(connector, sql)


def defer_fk_column(connector: "SQLDatabase", column_id: str) -> None:
    """Leave an FK column that this run could not decide to the next one."""
    _sampling_breaker.defer_fk(connector, column_id)


def settle_fk_column(connector: "SQLDatabase", column_id: str) -> None:
    """Take back a deferral once the column's relationship is stored."""
    _sampling_breaker.settle_fk(connector, column_id)


def deferred_fk_column_ids(database_name: str) -> frozenset[str]:
    """The FK columns *database_name*'s run could not decide."""
    return _sampling_breaker.deferred_fks(database_name)


def report_skipped_probes(database_name: str) -> None:
    """Log what *database_name*'s run skipped, as part of its compile summary."""
    _sampling_breaker.report_probes(database_name)


def reset_sampling_breaker(database_name: str) -> None:
    """Re-enable sampling for *database_name* at the start of a run.

    The breaker is process-wide and long-lived, so without this a warehouse
    that was down during one run would stay un-sampled for every later run in
    the same worker. Scoped to one database on purpose: compilation runs for
    different datasources are not mutually exclusive, and clearing the whole
    breaker would hand a run already in flight back the warehouse it had just
    proven dead.
    """
    _sampling_breaker.reset(database_name)


def _is_excluded_sample_type(data_type: str | None) -> bool:
    """Whether a column's declared type disqualifies it from sample storage."""
    if not data_type:
        return False
    lowered = data_type.lower()
    return any(token in lowered for token in _EXCLUDED_SAMPLE_TYPES)


def _is_text_sample_type(data_type: str | None) -> bool:
    """Whether a column's declared type is free/categorical text."""
    if not data_type:
        return False
    lowered = data_type.lower()
    return any(token in lowered for token in _TEXT_SAMPLE_TYPES)


def _is_distinct_countable(data_type: str | None) -> bool:
    """Whether ``COUNT(DISTINCT <column>)`` can run on the declared type.

    ``json``, arrays and structured types have no equality on some engines, and
    one such column would fail the statement for every column checked with it.
    """
    if not data_type:
        return True
    lowered = data_type.lower()
    return not (
        lowered.endswith("[]")
        or any(token in lowered for token in _NOT_DISTINCT_COUNTABLE_TYPES)
    )


def _date_shapes_seen(values: Sequence[Any]) -> list[str]:
    """Distinct recognized date/timestamp shapes among *values*, in first-seen order.

    Non-string values are skipped rather than matched. The caller gates on the
    *declared* type, and that gate cannot tell a scalar from a collection of
    one: ClickHouse's ``Array(String)`` contains the ``string`` token, so an
    array column reaches here with ``list`` values, which ``re.match`` rejects
    with a TypeError. That aborted the whole table's profiling — caught one
    frame up and logged as "column profiling failed", so the samples,
    uniqueness and date formats for every column in the table were silently
    dropped. A non-string cannot carry a *textual* date shape anyway, which is
    the only thing this looks for.

    A value that matches none of :data:`_DATE_SHAPE_PATTERNS` is silently
    ignored rather than counted as "no date shape" for the whole column —
    this only exists to catch a column mixing more than one *recognized*
    shape (e.g. some rows ``YYYY-MM-DD``, others ``YYYY/MM/DD``), which is a
    real, observed bug: a fixed-format parser silently mis-parses whichever
    shape it wasn't written for. It intentionally does not try to classify
    every possible date-like string — an odd one-off format (e.g. a literal
    "12th Jun." style column) is left to speak for itself via the raw sample
    values already shown, rather than force a wrong or overly-broad match.
    """
    shapes: list[str] = []
    for value in values:
        if not isinstance(value, str):
            continue
        for label, pattern in _DATE_SHAPE_PATTERNS:
            if pattern.match(value):
                if label not in shapes:
                    shapes.append(label)
                break
    return shapes


def _json_ready_sample(value: Any) -> Any:
    """Convert a live warehouse value to a JSON-serializable Python native.

    Drivers hand back types that no downstream consumer can serialize as-is:
    numpy scalars, ``Decimal``, ``datetime``, and the lists/dicts Postgres
    returns for array and JSON columns. Stringifying the whole sample up front
    is what this replaces — a number that survives as ``int`` stays a number
    all the way into storage, and only genuinely non-scalar values are
    rendered as text.

    numpy scalars are unwrapped by duck-typing ``.item()`` rather than by
    importing numpy, which is only present here transitively through pandas.
    """
    unwrap = getattr(value, "item", None)
    if callable(unwrap) and not isinstance(value, (str, bytes, bytearray)):
        try:
            value = unwrap()
        except Exception:
            pass

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, (datetime, date, dt_time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(k): _json_ready_sample(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_ready_sample(v) for v in value]
    return str(value)


def _sample_key(value: Any) -> str:
    """Stable grouping key for a sample value, including unhashable ones.

    Uniqueness and most-common counts both need to group equal values, but
    array and JSON columns come back as lists and dicts, which cannot go in a
    set. Keying on the JSON rendering keeps those columns countable while
    holding ``1``, ``"1"`` and ``True`` apart, which a plain ``str()`` key
    would collapse.
    """
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return str(value)


def _keep_persisted_sample(value: Any, *, repeats: bool = False) -> bool:
    """Whether a profiled value is short enough to persist as a sample.

    The length cap exists to keep prose and blobs out of prompts, so it only
    means anything for text: numbers and booleans are always worth persisting
    however many digits they have. Non-scalars are judged by their rendered
    length, since that is what a reader ultimately sees. *repeats* says the
    column's sampled values repeat, so a long value is a category or a name
    rather than prose, and gets the higher cap.
    """
    if isinstance(value, (bool, int, float)):
        return True
    text = value if isinstance(value, str) else _sample_key(value)
    limit = _MAX_REPEATED_SAMPLE_VALUE_LEN if repeats else _MAX_SAMPLE_VALUE_LEN
    return len(text) <= limit


def _result_row_cap(connector: "SQLDatabase") -> int | None:
    """The connector's :attr:`~SQLDatabase.result_row_cap`, if it declares one.

    Checked as an ``int``: a test double answers every attribute with a mock.
    """
    cap = getattr(connector, "result_row_cap", None)
    return cap if isinstance(cap, int) and not isinstance(cap, bool) else None


def _distinct_values_if_low_cardinality(
    connector: "SQLDatabase",
    qualified: str,
    col_name: str,
    cap: int,
) -> list[Any] | None:
    """Return the full distinct value set for a low-cardinality column.

    Runs ``SELECT DISTINCT <col> ... LIMIT cap + 1``. Returns the distinct
    values (in their native types) when the column has at most *cap* distinct
    non-null values; returns ``None`` for high-cardinality columns (more than *cap*
    distinct values) or on any error, so the caller falls back to the
    most-common-values behaviour. The limit bounds the output. A column with
    few distinct values can still require a full scan.

    A connector that cuts results at *cap* + 1 rows or fewer could hand back a
    shortened list that reads as complete, so it is not probed.
    """
    row_cap = _result_row_cap(connector)
    if row_cap is not None and row_cap <= cap + 1:
        _sampling_breaker.record_probe_skip(
            connector, "distinct", qualified, col_name, "connector row cap too low"
        )
        return None
    dialect = getattr(connector, "dialect", None)
    quoted = quoted_identifier(col_name, dialect)
    # Built outside the ``try``: a query sqlglot cannot rewrite says nothing
    # about the warehouse, so it must not reach the sampling breaker.
    try:
        sql = with_row_limit(
            f"SELECT DISTINCT {quoted} FROM {qualified} WHERE {quoted} IS NOT NULL",
            cap + 1,
            dialect,
        )
    except ValueError as exc:
        _sampling_breaker.record_probe_skip(
            connector, "distinct", qualified, col_name, str(exc)
        )
        logger.warning(
            "Distinct-value probe on %s.%s skipped: %s", qualified, col_name, exc
        )
        return None
    values = _sampling_breaker.probe(connector, "distinct", qualified, col_name, sql)
    # Nothing else in the run asks for them, and the column may yet be tagged PII.
    _sampling_breaker.discard_probe(connector, "distinct", qualified, col_name)
    return values if values and len(values) <= cap else None


def _read_count(value: Any) -> int | None:
    """*value* as a row count, or ``None`` when it does not read as one."""
    value = _json_ready_sample(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value >= 0 and float(value).is_integer():
        return int(value)
    return None


def _count_empty_columns(
    connector: "SQLDatabase",
    table_name: str,
    qualified: str,
    candidates: list[str],
) -> list[str]:
    """The *candidates* that hold no value in any row of the table.

    A sample of the first rows cannot show it: a column that is NULL there may
    hold values further down. One ``COUNT(*)`` and one ``COUNT(<column>)`` per
    candidate, in a statement per ``_EMPTY_COLUMN_COUNT_BATCH`` columns, read by
    position because a driver may rename the labels. A column is empty when its
    count is zero in a statement that counted at least one row.

    Anything else proves nothing: a row count of zero, a number that does not
    read as an integer, or a statement that fails. A failure counts against the
    count's own streak (see ``_SamplingCircuitBreaker``), never against the
    sampling breaker, ends the counting for the table and leaves the rest of its
    candidates unproven. The streak counts tables: it is reset only when every
    statement of the table ran, and the result is logged only then.
    """
    dialect = getattr(connector, "dialect", None)
    empty: list[str] = []
    for start in range(0, len(candidates), _EMPTY_COLUMN_COUNT_BATCH):
        if _sampling_breaker.is_open(connector) or _sampling_breaker.count_is_open(
            connector
        ):
            _sampling_breaker.record_probe_skip(
                connector,
                "empty-column",
                qualified,
                "",
                "disabled after repeated failures",
            )
            break
        # A wide table runs several full-table reads; a stop request ends them
        # here rather than after the last one.
        if is_cancelled():
            break
        batch = candidates[start : start + _EMPTY_COLUMN_COUNT_BATCH]
        counts = ", ".join(
            f"COUNT({quoted_identifier(name, dialect)}) AS ao_c{position}"
            for position, name in enumerate(batch)
        )
        try:
            df = execute_capped(
                connector, f"SELECT COUNT(*) AS ao_n_rows, {counts} FROM {qualified}"
            )
            n_rows = _read_count(df.iat[0, 0])
            non_null = [_read_count(df.iat[0, i + 1]) for i in range(len(batch))]
        except Exception as exc:
            _sampling_breaker.record_failure(connector, exc, counting=True)
            _sampling_breaker.record_probe_skip(
                connector, "empty-column", qualified, "", type(exc).__name__
            )
            logger.warning(
                "[%s] counting the values of %d all-null column(s) failed (%s) — "
                "leaving them unmarked",
                table_name,
                len(candidates) - start,
                type(exc).__name__,
            )
            break
        if n_rows:
            empty += [name for name, count in zip(batch, non_null) if count == 0]
    else:
        # Only a table whose statements all ran resets the count's streak: a
        # wide table whose first batch succeeds and whose second times out
        # counts as one failure, not as a failure undone by a success.
        _sampling_breaker.record_count_success(connector)
        logger.info(
            "[%s] %d of %d all-null column(s) confirmed empty",
            table_name,
            len(empty),
            len(candidates),
        )
    return empty


def _table_distinct_ratios(
    connector: "SQLDatabase",
    table_name: str,
    qualified: str,
    candidates: list[str],
) -> dict[str, tuple[float, bool]]:
    """Each candidate's distinct ratio and whether it is present in every row.

    A first-rows sample cannot see a repeat past its prefix, so a column that
    looked unique there is measured once more over the whole table: one
    ``COUNT(<column>)`` and one ``COUNT(DISTINCT <column>)`` per candidate in a
    single statement, read by position because a driver may rename the labels.

    Returns only the candidates the statement measured. A candidate with no
    non-null value, a count that does not read as an integer, an open breaker,
    a stop request or a failed statement leaves it out, so the caller keeps the
    sample's verdict. A failure counts against the check's own streak (see
    ``_SamplingCircuitBreaker``), which no other statement's success resets.
    """
    if not candidates:
        return {}
    if _sampling_breaker.is_open(connector) or _sampling_breaker.uniqueness_is_open(
        connector
    ):
        _sampling_breaker.record_probe_skip(
            connector, "uniqueness", qualified, "", "disabled after repeated failures"
        )
        return {}
    if is_cancelled():
        return {}
    dialect = getattr(connector, "dialect", None)
    counts = ", ".join(
        f"COUNT({quoted}) AS ao_n{position}, COUNT(DISTINCT {quoted}) AS ao_d{position}"
        for position, name in enumerate(candidates)
        if (quoted := quoted_identifier(name, dialect))
    )
    try:
        df = execute_capped(
            connector, f"SELECT {counts}, COUNT(*) AS ao_rows FROM {qualified}"
        )
        rows = _read_count(df.iat[0, 2 * len(candidates)])
        measured = [
            (_read_count(df.iat[0, 2 * i]), _read_count(df.iat[0, 2 * i + 1]))
            for i in range(len(candidates))
        ]
    except Exception as exc:
        _sampling_breaker.record_failure(connector, exc, uniqueness=True)
        _sampling_breaker.record_probe_skip(
            connector, "uniqueness", qualified, "", type(exc).__name__
        )
        logger.warning(
            "[%s] checking the uniqueness of %d column(s) over the table failed "
            "(%s) — keeping the sample's verdict",
            table_name,
            len(candidates),
            type(exc).__name__,
        )
        return {}
    _sampling_breaker.record_uniqueness_success(connector)
    return {
        name: (distinct / non_null, non_null == rows)
        for name, (non_null, distinct) in zip(candidates, measured)
        if non_null and distinct is not None
    }


def _composite_candidates(samples: dict[str, list[str]]) -> Iterator[list[str]]:
    """Try the most distinct column with the smallest separators first."""
    if len(samples) < 2:
        return
    counts = {name: len(set(keys)) for name, keys in samples.items()}
    anchor = max(counts, key=counts.__getitem__)
    size = len(samples[anchor])
    if counts[anchor] < 2:
        return
    # Even a constant in the sample may separate repeats beyond it when the
    # leading column looked unique in the sample but failed its table check.
    companions = [name for name in samples if name != anchor]
    companions.sort(key=counts.__getitem__)
    for name in companions:
        if counts[anchor] * counts[name] < size:
            continue
        if len(set(zip(samples[anchor], samples[name]))) == size:
            yield [anchor, name]
    varying = [name for name in companions if counts[name] > 1]
    for left, right in combinations(varying[:_MAX_TRIPLE_COMPANIONS], 2):
        if counts[anchor] * counts[left] * counts[right] < size:
            continue
        if len(set(zip(samples[anchor], samples[left], samples[right]))) == size:
            yield [anchor, left, right]


def _confirmed_composite_key(
    connector: "SQLDatabase", qualified: str, samples: dict[str, list[str]]
) -> list[str] | None:
    """Only a distinct, non-null tuple for every source row can be a key."""
    dialect = getattr(connector, "dialect", None)
    candidates = _composite_candidates(samples)
    for names in islice(candidates, _MAX_COMPOSITE_PROBES):
        if (
            is_cancelled()
            or _sampling_breaker.is_open(connector)
            or _sampling_breaker.uniqueness_is_open(connector)
        ):
            break
        quoted = [quoted_identifier(name, dialect) for name in names]
        present = " AND ".join(f"{column} IS NOT NULL" for column in quoted)
        # Oracle rejects an aggregate beside a scalar subquery without GROUP BY.
        sql = (
            f"SELECT n.ao_n, d.ao_d FROM "
            f"(SELECT COUNT(*) AS ao_n FROM {qualified}) n CROSS JOIN "
            f"(SELECT COUNT(*) AS ao_d FROM "
            f"(SELECT DISTINCT {', '.join(quoted)} FROM {qualified} "
            f"WHERE {present}) ao_keys) d"
        )
        try:
            counts = execute_capped(connector, sql)
            rows = _read_count(counts.iat[0, 0])
            distinct = _read_count(counts.iat[0, 1])
        except Exception as exc:
            _sampling_breaker.record_failure(connector, exc, uniqueness=True)
            logger.warning(
                "Composite key check failed for %s (%s)", qualified, type(exc).__name__
            )
            break
        if rows is None or distinct is None:
            break
        _sampling_breaker.record_uniqueness_success(connector)
        if rows >= len(samples[names[0]]) and rows == distinct and not is_cancelled():
            return names
    return None


def probe_ascending_distinct_values(
    connector: "SQLDatabase",
    schema_name: str | None,
    table_name: str,
    column_name: str,
) -> list[Any] | None:
    """The column's lowest :data:`KEY_DISTINCT_VALUES_LIMIT` distinct values.

    In the warehouse's own ascending order, which is what makes two columns'
    lists comparable although each is cut short (``semantic.fk_values``).
    Return ``None`` for a failed or skipped probe. Only exact ordered values
    can safely be compared as the lowest keys in FK validation.
    """
    dialect = getattr(connector, "dialect", None)
    quoted = quoted_identifier(column_name, dialect)
    qualified = table_name
    try:
        qualified = connector.qualify(schema_name, table_name)
        sql = with_row_limit(
            f"SELECT DISTINCT {quoted} FROM {qualified} "
            f"WHERE {quoted} IS NOT NULL ORDER BY {quoted}",
            KEY_DISTINCT_VALUES_LIMIT,
            dialect,
        )
    except ValueError as exc:
        _sampling_breaker.record_probe_skip(
            connector, "ascending", qualified, column_name, str(exc)
        )
        logger.warning(
            "Ascending distinct-value probe on %s.%s skipped: %s",
            qualified,
            column_name,
            exc,
        )
        return None
    return _sampling_breaker.probe(connector, "ascending", qualified, column_name, sql)


def discard_ascending_probe(
    connector: "SQLDatabase",
    schema_name: str | None,
    table_name: str,
    column_name: str,
) -> None:
    """Forget the values read from a column, without allowing another read."""
    _sampling_breaker.discard_probe(
        connector, "ascending", connector.qualify(schema_name, table_name), column_name
    )


def pii_column_names(columns: Sequence[dict[str, Any]]) -> set[str]:
    """Names of the catalog *columns* tagged ``PII``, which are never sampled."""
    ids = {str(col["id"]): col.get("name") for col in columns if col.get("id")}
    return {
        name
        for column_id in pii_tagged_column_ids(list(ids))
        if (name := ids.get(column_id))
    }


def _store_key_distinct_values(
    table: dict[str, Any],
    connector: "SQLDatabase",
    column_names: set[str],
) -> None:
    """Probe and persist the ascending distinct values of suspected key columns.

    When a column cannot be read again, because its probe failed or a limit
    skipped it, the list stored by an earlier compile is kept, and FK resolution
    goes on using it as if it were current. If the column's values changed in the
    meantime, a relationship may be confirmed or missed on the old ones, until a
    later compile reads the column. That is accepted: it is rare, and dropping the
    list would cost every slow column its evidence.

    Once stored, the values are dropped from the run's shared probe results: FK
    resolution takes them from the catalog, which is cleared when a column is
    tagged PII in the meantime.
    """
    values: dict[str, list[Any]] = {}
    for column_name in sorted(column_names):
        probed = probe_ascending_distinct_values(
            connector, table.get("schema_name"), table["name"], column_name
        )
        # None is a failed or skipped read: keep the stored list. An empty list is
        # a successful read of a column without values, and clears it.
        if probed is not None:
            values[column_name] = probed
    store_column_distinct_values(table["id"], values)
    for column_name in values:
        discard_ascending_probe(
            connector, table.get("schema_name"), table["name"], column_name
        )


def _catalog_names_by_label(
    labels: Sequence[Any], catalog_names: Sequence[str]
) -> dict[Any, str]:
    """Map the sample frame's column labels to the table's catalog column names.

    A driver may return result labels in another case than the catalog holds,
    while everything profiling stores or returns is matched on the catalog
    name. In order: a label equal to a catalog name is that column; otherwise
    a label whose case-folded form equals the case-folded name of exactly one
    catalog column is that column. A label left without a column, or sharing
    one with another label, is absent from the result and is not profiled.
    """
    names = set(catalog_names)
    names_by_folded: dict[str, list[str]] = defaultdict(list)
    for name in names:
        names_by_folded[name.casefold()].append(name)
    label_texts = {str(label) for label in labels}

    targets: list[str | None] = []
    for label in labels:
        text = str(label)
        if text in names:
            targets.append(text)
            continue
        alike = names_by_folded.get(text.casefold(), [])
        # A column whose exact name is among the labels belongs to that label.
        folds_to_one = len(alike) == 1 and alike[0] not in label_texts
        targets.append(alike[0] if folds_to_one else None)

    claims = Counter(target for target in targets if target is not None)
    return {
        label: target
        for label, target in zip(labels, targets)
        if target is not None and claims[target] == 1
    }


def _declares_unsampled_types(connector: "SQLDatabase") -> bool:
    """Whether *connector* keeps any column type out of the row sample."""
    types = getattr(connector, "unsampled_column_types", None)
    return isinstance(types, (set, frozenset)) and bool(types)


def _unsampled_column_names(
    columns: list[dict[str, Any]], connector: "SQLDatabase"
) -> set[str]:
    """Columns whose declared type the connector keeps out of the row sample.

    See :attr:`SQLDatabase.unsampled_column_types`. The type is compared in
    upper case without its length, so ``LONG RAW`` and ``TIMESTAMP(6)`` read
    as the catalog stores them.
    """
    if not _declares_unsampled_types(connector):
        return set()
    types = connector.unsampled_column_types
    return {
        name
        for col in columns
        if (name := col.get("name"))
        and str(col.get("data_type") or "").split("(", 1)[0].strip().upper() in types
    }


def _row_count(connector: "SQLDatabase", qualified: str) -> int | None:
    """How many rows *qualified* holds, or ``None`` when that is not known.

    Postgres answers from ``pg_class``'s planner estimate, which costs nothing;
    a relation it has no estimate for is counted only when ``TABLESAMPLE`` can
    sample it, so a view is never scanned just to be refused. Every other
    engine counts.
    """
    dialect = getattr(connector, "dialect", None)
    if dialect == "postgres":
        name = qualified.replace("'", "''")
        # A partitioned parent holds no estimate of its own (autovacuum never
        # analyzes one), so its leaves' estimates are added up instead. A
        # never-analyzed leaf (-1) leaves the total unknown, and so counted,
        # unless the known leaves alone already exceed the sample limit.
        df = execute_capped(
            connector,
            "SELECT CASE WHEN c.relkind = 'p' THEN ("
            "SELECT CASE WHEN bool_or(l.reltuples < 0) AND "
            f"SUM(GREATEST(l.reltuples, 0)) <= {_PROFILING_SAMPLE_LIMIT} THEN -1 "
            "ELSE SUM(GREATEST(l.reltuples, 0)) END::bigint "
            "FROM pg_partition_tree(c.oid) t JOIN pg_class l ON l.oid = t.relid "
            "WHERE t.isleaf) ELSE c.reltuples::bigint END AS ao_rows "
            "FROM pg_class c "
            f"WHERE c.oid = to_regclass('{name}') AND c.relkind IN ('r', 'm', 'p')",
        )
        if df is None or df.empty:
            return None
        estimate = df.iloc[0, 0]
        if estimate is not None and int(estimate) >= 0:
            return int(estimate)
    df = execute_capped(connector, f"SELECT COUNT(*) AS ao_rows FROM {qualified}")
    if df is None or df.empty:
        return None
    return int(df.iloc[0, 0])


def _random_sample_sql(
    connector: "SQLDatabase", select_list: str, qualified: str
) -> tuple[str | None, bool]:
    """A random sample of up to the cap's rows, and whether it samples a share.

    The SQL is ``None`` to read the first rows instead. ``LIMIT`` returns the
    rows the engine reaches first, which on a table loaded by date are one
    day's. Engines that sample a fixed number of rows do so directly. The
    others sample a share of the rows, sized from the row count; a table no
    larger than the cap is read whole by ``LIMIT`` anyway, so it gets ``None``,
    as does an engine without a sampling clause.
    """
    dialect = getattr(connector, "dialect", None)
    limit = _PROFILING_SAMPLE_LIMIT
    head = f"SELECT {select_list} FROM {qualified}"
    if dialect == "snowflake":
        return f"{head} SAMPLE ({limit} ROWS)", False
    if dialect == "duckdb":
        return (
            f"{head} USING SAMPLE reservoir({limit} ROWS) "
            f"REPEATABLE ({_RANDOM_SAMPLE_SEED})"
        ), False
    if dialect not in ("databricks", "spark", "postgres", "trino"):
        return None, False
    rows = _row_count(connector, qualified)
    if rows is None or rows <= limit:
        return None, False
    factor = (
        _POSTGRES_PAGE_OVERSAMPLING
        if dialect == "postgres"
        else _RANDOM_SAMPLE_OVERSAMPLING
    )
    percent = min(100.0, 100.0 * limit * factor / rows)
    share = f"{percent:.6f}".rstrip("0").rstrip(".")
    # The sampled rows come back in scan order, so the LIMIT alone would keep
    # the oversampled share's first rows; shuffling the small set first keeps
    # the spread. The shuffle is fixed where the sample is, so a repeatable
    # sample keeps the same rows: Postgres orders by a hash of the row's
    # address. Trino can seed neither.
    if dialect == "postgres":
        clause = f"TABLESAMPLE SYSTEM ({share}) REPEATABLE ({_RANDOM_SAMPLE_SEED})"
        shuffle = "md5(tableoid::text || ctid::text)"
    elif dialect == "trino":
        clause = f"TABLESAMPLE BERNOULLI ({share})"
        shuffle = "random()"
    else:
        clause = f"TABLESAMPLE ({share} PERCENT) REPEATABLE ({_RANDOM_SAMPLE_SEED})"
        shuffle = f"rand({_RANDOM_SAMPLE_SEED})"
    return f"{head} {clause} ORDER BY {shuffle} LIMIT {limit}", True


def _random_sample(
    connector: "SQLDatabase", table_name: str, select_list: str, qualified: str
) -> tuple[pd.DataFrame | None, bool]:
    """Rows sampled at random across *qualified*, and whether a share was sampled.

    No frame means sample the first rows, and also stands for any failure: the
    caller then runs the ``LIMIT`` sample it always ran, so a random sample can
    only improve on it.
    """
    if _sampling_breaker.random_is_open(connector):
        _sampling_breaker.record_probe_skip(
            connector,
            "random sample",
            qualified,
            "",
            "disabled after repeated failures",
        )
        return None, False
    try:
        sql, share = _random_sample_sql(connector, select_list, qualified)
        if sql is None:
            return None, False
        df = execute_capped(connector, sql)
    except Exception as exc:
        _sampling_breaker.record_failure(connector, exc, random_sample=True)
        _sampling_breaker.record_probe_skip(
            connector, "random sample", qualified, "", type(exc).__name__
        )
        logger.warning(
            "[%s] random sample failed (%s) — sampling the first rows instead",
            table_name,
            type(exc).__name__,
        )
        return None, False
    _sampling_breaker.record_random_success(connector)
    _sampling_breaker.record_success(connector)
    if df is None or df.empty:
        return None, False
    return df, share


def calculate_columns_profiling(
    table: dict[str, Any],
    columns: list[dict[str, Any]],
    connector: "SQLDatabase",
    *,
    probe_distinct_values: bool = True,
    pii_columns: set[str] | None = None,
    profile_uniqueness: bool = True,
    capture_sample_values: bool = True,
    detect_date_formats: bool = True,
    cost: ProfilingCost | None = None,
) -> dict[str, dict[str, Any]]:
    """Profile a table's columns from a live sample of up to 1000 rows.

    Three switches decide what the sample is used for, and the sample itself
    runs only when at least one is on (otherwise nothing is queried and ``{}``
    comes back):

    - ``profile_uniqueness`` (the ``data_profiling_enabled`` flag): compute and
      persist ``is_unique`` and ``distinct_ratio``. With distinct probing enabled,
      also verify a candidate pair or triple when no single column is a key.
    - ``capture_sample_values`` (``columns_sample_values_enabled``): compute and
      persist ``sample_values``. The ``probe_distinct_values`` probe refines
      those values, so it runs only when this is on too.
    - ``detect_date_formats`` (``date_time_format_detection_enabled``): infer and
      persist the date ``format``.

    A result entry carries only the keys whose switch is on; a consumer reads a
    missing ``is_unique`` or ``sample_values`` as unknown.

    Columns tagged ``PII`` (``pii_columns``, looked up from the catalog when
    None) are left out of the ``SELECT`` itself, so their values never leave
    the warehouse. They get no profile at all -- no samples, ``is_unique``,
    ratio, or format.

    Samples up to 1000 rows at random across the table where the engine can
    (``_random_sample``, under ``probe_distinct_values``), else runs
    ``SELECT * ... LIMIT 1000``, and, for every column, computes an
    ``is_unique`` flag (at least 95% of non-null values distinct, the measured
    share persisted as ``distinct_ratio``) and the 5 most-common
    values. When the sample is partial (the table holds more rows than it
    read) and ``probe_distinct_values`` is on, every column it judged unique is
    measured again over the whole table in one statement
    (``_table_distinct_ratios``), and that ratio replaces the sample's. A
    non-unique text column whose sample holds at most ``_LOW_CARDINALITY_MAX``
    distinct values is a category: it gets its full value set, from the sample
    when that is the whole table and from a ``SELECT DISTINCT`` probe
    otherwise, so a value the sample holds no row of is not lost.
    ``sample_values_complete`` records whether a column's stored values are
    all it holds.

    ``probe_distinct_values`` gates only that second step. The bounded
    ``SELECT * ... LIMIT 1000`` runs whenever one of the three switches above is
    on; the DISTINCT probe is the unbounded one (a full-column scan per column on warehouses where
    ``DISTINCT`` + ``LIMIT`` does not early-stop), so it is what the
    "Distinct Column Sample Values" setting turns off. With it off, a column keeps
    the top-N values from the row sample rather than gaining nothing.

    Sample values keep the type the warehouse returned (see
    ``_json_ready_sample``): a numeric column profiles as ``[10, 20, 30]``,
    not ``["10", "20", "30"]``. The types survive storage, since a column's
    ``sample_values`` is persisted as JSON; only readers that need display
    text coerce through ``stringify_sample_values``.

    Persists to catalog columns: ``is_unique`` for every column,
    ``distinct_ratio`` for every column with a non-null sampled value,
    ``format`` for date/time-typed or text columns whose sampled values share
    one storage notation — resolved by validating every value against
    strptime candidates (see ``auto_ontology.semantic.date_format``), so it can settle
    genuinely ambiguous-looking shapes (``13/07/2011`` can only be day-first)
    rather than merely flag them — and ``sample_values`` for every column
    except those whose declared type is a date/time/uuid (individual string
    values longer than 30 chars are dropped). A text column whose real values
    mix more than one recognized date/timestamp shape (e.g. some rows
    ``YYYY-MM-DD``, others ``YYYY/MM/DD``) gets an explicit mixed-format
    warning appended, checked against the full sample rather than only the
    stored top-5 so a rare minority shape isn't missed. JSONB nested keys
    whose name hints at a date (see ``_DATE_KEY_HINTS``) get the same
    treatment plus a raw example value when no recognized shape matches at
    all.

    Returns ``{column_name: {"sample_values": [top-5 values], "is_unique":
    bool, "format": str | None}}`` for every profiled column (values
    unfiltered — includes dates, uuids and long strings).

    Every column name above is the catalog column name, not the sample frame's
    label: the labels are mapped once, before the per-column work (see
    ``_catalog_names_by_label``), and a label that maps to no single catalog
    column is not profiled.

    A column that is NULL in every sampled row is counted over the whole table
    (see ``_count_empty_columns``). One that holds no value there is not probed
    and is stored with ``sample_values = '[]'`` (``store_empty_column_marks``);
    every other sampled column loses a ``'[]'`` an earlier compilation left. The
    count is an unbounded read like the DISTINCT probe, so it runs under the
    same switches: ``probe_distinct_values`` and ``capture_sample_values``.

    The source reads and seconds spent are logged once per table, sampling and
    the category check apart; pass *cost* to read them too.
    """
    if not (profile_uniqueness or capture_sample_values or detect_date_formats):
        return {}
    cost = cost if cost is not None else ProfilingCost()
    token = _profiling_cost.set(cost)
    try:
        return _profile_columns(
            table,
            columns,
            connector,
            probe_distinct_values=probe_distinct_values,
            pii_columns=pii_columns,
            profile_uniqueness=profile_uniqueness,
            capture_sample_values=capture_sample_values,
            detect_date_formats=detect_date_formats,
        )
    finally:
        _profiling_cost.reset(token)
        logger.info("[%s] profiling reads: %s", table["name"], cost.summary())


def _is_missing(value: Any) -> bool:
    """None, NaN or NaT, as ``dropna`` drops them; arrays are values."""
    return value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value)))


def _value_notes(
    df: Any,
    catalog_name_by_label: dict[str, str],
    type_by_column: dict[str, str | None],
    uniqueness: dict[str, bool],
) -> dict[str, str | None]:
    """Value notes for the sampled columns; see :mod:`.value_notes`.

    JSON columns are left out: their values are documents, not codes.
    A failure costs only the notes, never the profile.
    """
    labels = {
        label: name
        for label, name in catalog_name_by_label.items()
        if "json" not in (type_by_column.get(name) or "").lower()
    }
    try:
        rows = [
            {
                labels[label]: _json_ready_sample(value)
                for label, value in record.items()
                if label in labels and not _is_missing(value)
            }
            for record in df[list(labels)].to_dict("records")
        ]
        return value_notes(
            rows,
            {name: type_by_column.get(name) for name in labels.values()},
            unique={name for name, flag in uniqueness.items() if flag},
        )
    except Exception:
        logger.warning("value notes could not be computed", exc_info=True)
        return {}


def _profile_columns(
    table: dict[str, Any],
    columns: list[dict[str, Any]],
    connector: "SQLDatabase",
    *,
    probe_distinct_values: bool,
    pii_columns: set[str] | None,
    profile_uniqueness: bool,
    capture_sample_values: bool,
    detect_date_formats: bool,
) -> dict[str, dict[str, Any]]:
    """The body of :func:`calculate_columns_profiling`, its cost being recorded."""
    schema_name = table.get("schema_name")
    table_name = table["name"]
    # Qualification is the connector's rule, not ours: engines with a
    # catalog.schema.table namespace prepend their bound catalog here, and a
    # two-level name would resolve against the wrong catalog.
    qualified = connector.qualify(schema_name, table_name)

    if pii_columns is None:
        pii_columns = pii_column_names(columns)
    skipped = set(pii_columns) | _unsampled_column_names(columns, connector)
    # A connector that keeps some types out of the sample never gets ``*``: a
    # large-object column added since the catalog was read would come back with
    # it, and be read in full before profiling could ignore it.
    if skipped or _declares_unsampled_types(connector):
        dialect = getattr(connector, "dialect", None)
        selected = [
            quoted_identifier(name, dialect)
            for col in columns
            if (name := col.get("name")) and name not in skipped
        ]
        if not selected:
            logger.info(
                "[%s] every column is tagged PII or too large to sample — "
                "skipping value sampling",
                table_name,
            )
            return {}
        select_list = ", ".join(selected)
    else:
        select_list = "*"

    # Order refreshes before any source read. A later pass can invalidate a
    # key even when both passes started with an empty catalog hint.
    refresh_id = begin_profiled_key_refresh(table["id"]) if profile_uniqueness else None

    # A random sample reads the whole table on some engines, so it runs under
    # the switch that gates the other unbounded reads.
    with _phase("sampling"):
        df, sampled_share = (
            _random_sample(connector, table_name, select_list, qualified)
            if probe_distinct_values
            else (None, False)
        )
    if df is None:
        try:
            sql = with_row_limit(
                f"SELECT {select_list} FROM {qualified}",
                _PROFILING_SAMPLE_LIMIT,
                getattr(connector, "dialect", None),
            )
        except ValueError as exc:
            logger.warning("[%s] column profiling skipped: %s", table_name, exc)
            return {}
        try:
            with _phase("sampling"):
                df = execute_capped(connector, sql)
        except Exception as exc:
            _sampling_breaker.record_failure(connector, exc)
            _sampling_breaker.record_probe_skip(
                connector, "row sample", qualified, "", type(exc).__name__
            )
            logger.warning(
                "[%s] column profiling query failed — skipping",
                table_name,
                exc_info=True,
            )
            return {}
        _sampling_breaker.record_success(connector)

        if df is None or df.empty:
            if refresh_id is not None and "profiled_key" in table:
                store_profiled_key(table["id"], None, refresh_id=refresh_id)
            return {}
    # A sample shorter than the cap is the whole table. A percentage sample can
    # fall short of the cap, but is taken only from a table larger than it.
    # So is one the connector cut at its own row cap.
    row_cap = _result_row_cap(connector)
    sample_is_partial = (
        sampled_share
        or len(df) >= _PROFILING_SAMPLE_LIMIT
        or (row_cap is not None and len(df) >= row_cap)
    )

    type_by_column = {
        col.get("name"): col.get("data_type") for col in columns if col.get("name")
    }

    profiling: dict[str, dict[str, Any]] = {}
    sample_values: dict[str, list] = {}
    # Whether a column's stored values are all the values it holds.
    samples_complete: dict[str, bool] = {}
    uniqueness: dict[str, bool] = {}
    distinct_ratios: dict[str, float] = {}
    find_key = profile_uniqueness and probe_distinct_values and not table.get("pk")
    key_samples: dict[str, list[str]] = {}
    non_null_columns: set[str] = set()
    date_formats: dict[str, str] = {}

    labels = list(df.columns)
    # A label may map only to a column that was allowed into the sample: a
    # driver that shortens a label must not point it at a withheld PII column.
    mappable_names = [name for name in type_by_column if name not in pii_columns]
    catalog_name_by_label = _catalog_names_by_label(labels, mappable_names)
    skipped = len(labels) - len(catalog_name_by_label)
    if skipped:
        logger.warning(
            "[%s] %d of %d sampled column label(s) match no single catalog "
            "column — not profiled",
            table_name,
            skipped,
            len(labels),
        )

    empty_columns: list[str] = []
    if capture_sample_values and probe_distinct_values:
        all_null = [
            catalog_name_by_label[label]
            for label, is_null in zip(labels, df.isna().all())
            if is_null and label in catalog_name_by_label
        ]
        if all_null:
            empty_columns = _count_empty_columns(
                connector, table_name, qualified, all_null
            )
    empty_set = set(empty_columns)

    for column in labels:
        col_name = catalog_name_by_label.get(column)
        if col_name is None:
            continue
        try:
            series = df[column].dropna()
            values = [_json_ready_sample(v) for v in series.tolist()]
            # Group through _sample_key rather than the values themselves:
            # Postgres array columns come back as Python lists and JSON/JSONB
            # as dict/list, neither of which can go in a set or a Counter.
            keys = [_sample_key(value) for value in values]

            distinct_ratio = len(set(keys)) / len(keys) if keys else None
            is_unique = distinct_ratio is not None and distinct_ratio >= _UNIQUE_RATIO

            first_by_key: dict[str, Any] = {}
            for key, value in zip(keys, values):
                first_by_key.setdefault(key, value)
            top5 = [
                first_by_key[key]
                for key, _ in Counter(keys).most_common(_PROFILING_TOP_N)
            ]
        except Exception:
            logger.warning(
                "[%s] profiling failed for column %r — skipping column",
                table_name,
                col_name,
                exc_info=True,
            )
            continue

        declared_type = type_by_column.get(col_name)

        # Keep the original row alignment. A dropped NULL shifts every tuple
        # after it. Only integral values and short text are key candidates.
        if len(keys) == len(df):
            non_null_columns.add(col_name)
        if (
            find_key
            and col_name in non_null_columns
            and _is_distinct_countable(declared_type)
            and not is_date_type(declared_type)
            and not re.search(
                r"\b(decimal|numeric|number|float|real|double|money)\b",
                declared_type or "",
                re.I,
            )
            and all(
                type(v) is int
                or (isinstance(v, str) and len(v) <= _MAX_SAMPLE_VALUE_LEN)
                for v in values
            )
        ):
            key_samples[col_name] = keys

        # A categorical text column gets its full distinct value set, the most
        # common first, so a tier or status the sample holds no row of (e.g.
        # 'Banned') still reaches the model. The DISTINCT probe reads the
        # table; when it is off or fails, a sample of the whole table holds
        # every value as well.
        col_values = top5
        distinct_in_sample = len(first_by_key)
        complete = False
        if (
            capture_sample_values
            and not is_unique
            and distinct_in_sample <= _LOW_CARDINALITY_MAX
            and _is_text_sample_type(declared_type)
            and col_name not in empty_set
        ):
            distinct_vals = None
            if probe_distinct_values:
                with _phase("category"):
                    distinct_vals = _distinct_values_if_low_cardinality(
                        connector, qualified, col_name, _LOW_CARDINALITY_MAX
                    )
            if distinct_vals is None and not sample_is_partial:
                distinct_vals = list(first_by_key.values())
            if distinct_vals is not None:
                merged = list(top5)
                seen_keys = {_sample_key(value) for value in merged}
                for value in distinct_vals:
                    key = _sample_key(value)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        merged.append(value)
                col_values = merged
                complete = True
        if not sample_is_partial and distinct_in_sample <= len(col_values):
            complete = True

        # SQLite (and other loosely-typed sources) declare dates as TEXT, so the
        # declared type alone misses them: infer from the values as well, which
        # only yields a format when every sampled value shares one notation.
        # Unlike main's port, this does NOT suppress sample_values below just
        # because a format was found — samples stay available to FK inference
        # (semantic_fk.py's SQL-probe fallback reads persisted sample_values),
        # and date values are short enough that keeping them costs little.
        date_format = (
            infer_date_format(series)
            if detect_date_formats
            and (is_date_type(declared_type) or _is_text_sample_type(declared_type))
            else None
        )
        if date_format:
            date_formats[col_name] = date_format

        entry: dict[str, Any] = {}
        if capture_sample_values:
            entry["sample_values"] = col_values
        if profile_uniqueness:
            uniqueness[col_name] = is_unique
            if distinct_ratio is not None:
                distinct_ratios[col_name] = distinct_ratio
            entry["is_unique"] = is_unique
        if detect_date_formats:
            entry["format"] = date_format
        profiling[col_name] = entry

        if not capture_sample_values or _is_excluded_sample_type(declared_type):
            continue

        # JSONB columns: the raw value is a Python dict and its string
        # representation always exceeds _MAX_SAMPLE_VALUE_LEN, so the normal
        # filter would silently discard everything.  Instead, extract the
        # unique key names from the sampled rows — flat keys at the top level
        # and one level of nesting — so the SQL generator sees the actual
        # field paths it needs to write correct ->/->> expressions.
        if "json" in (declared_type or "").lower():
            top_level_keys: list[str] = []
            containers: dict[str, list[str]] = {}
            # Example raw values per (container, nested_key) — only collected
            # for keys whose name hints at a date/timestamp (see
            # _DATE_KEY_HINTS); every other nested key stays name-only, same
            # as before. These are never a Column's real "sample_values" (the
            # column itself is JSONB, not text) — they exist solely to let a
            # date-shape check run on a nested leaf the way it already can on
            # a plain text column.
            nested_date_examples: dict[tuple[str, str], list[str]] = {}
            # Example raw values per top-level flat key (e.g. 'Tx_Adh' ->
            # ['High', 'Medium', 'Compliant']). Unlike nested_date_examples
            # above, this is collected for every flat key, not just
            # date-hinted ones — a bare key name like 'Tx_Adh' gives the SQL
            # generator no way to tell it apart from a same-purpose flat
            # column (e.g. 'med_adh') that already shows its real sample
            # values; showing the actual values here closes that gap.
            top_level_examples: dict[str, list[str]] = {}
            for raw_val in df[column].dropna():
                if not isinstance(raw_val, dict):
                    continue
                for k, v in raw_val.items():
                    if isinstance(v, dict):
                        nested = containers.setdefault(k, [])
                        for nested_k, nested_v in v.items():
                            if nested_k not in nested:
                                nested.append(nested_k)
                            is_date_hint = any(
                                hint in nested_k.lower() for hint in _DATE_KEY_HINTS
                            )
                            if nested_v is None or not is_date_hint:
                                continue
                            examples = nested_date_examples.setdefault(
                                (k, nested_k), []
                            )
                            str_v = str(nested_v)
                            if (
                                len(examples) < 3
                                and str_v not in examples
                                and (len(str_v) <= _MAX_SAMPLE_VALUE_LEN)
                            ):
                                examples.append(str_v)
                    else:
                        if k not in top_level_keys:
                            top_level_keys.append(k)
                        if v is None:
                            continue
                        examples = top_level_examples.setdefault(k, [])
                        str_v = str(v)
                        if (
                            len(examples) < _PROFILING_TOP_N
                            and str_v not in examples
                            and (len(str_v) <= _MAX_SAMPLE_VALUE_LEN)
                        ):
                            examples.append(str_v)

            # embed.py's ColumnAttribute embedding text (_format_sample_values)
            # drops any individual sample_values entry over
            # _MAX_EMBEDDED_JSON_SAMPLE_LEN chars WHOLE, not truncated — so an
            # over-length annotation risks losing the entry, including the
            # bare key name, from retrieval entirely (this was already true
            # pre-existing for the WARNING/date-format annotations below,
            # which had no fallback at all). ``_safe_annotate`` keeps
            # appending as much annotation as fits, falling back a step at a
            # time rather than an all-or-nothing choice, so a key's own name
            # is never lost just because a longer example/format string
            # didn't fit next to it. The SQL-gen prompt (sql_from_semantic.py)
            # applies no such filter — it always sees the full, un-capped
            # entry — so this only trims what retrieval-time embedding sees.
            # Note this budgets the *formatted* entry (brackets/quotes
            # included) against _MAX_EMBEDDED_JSON_SAMPLE_LEN (the JSON-only,
            # 60-char budget), not the raw-value cutoff (_MAX_SAMPLE_VALUE_LEN,
            # 30 chars) used above when deciding whether a value was worth
            # collecting as an example candidate at all — those are two
            # different questions with two different budgets.
            def _safe_annotate(base: str, *annotations: str) -> str:
                entry = base
                for ann in annotations:
                    candidate = f"{entry} {ann}"
                    if len(candidate) <= _MAX_EMBEDDED_JSON_SAMPLE_LEN:
                        entry = candidate
                    else:
                        break
                return entry

            json_keys: list[str] = []
            for k, nested_keys in containers.items():
                unit_key = next(
                    (nk for nk in nested_keys if nk.lower() in _UNIT_MARKER_KEYS),
                    None,
                )
                for nested_k in nested_keys:
                    base = f"{k}.{nested_k}"
                    unit_ann = (
                        f"[unit: {k}.{unit_key}]"
                        if unit_key and nested_k != unit_key
                        else None
                    )
                    examples = nested_date_examples.get((k, nested_k))
                    date_ann = None
                    if examples:
                        shapes = _date_shapes_seen(examples)
                        if len(shapes) > 1:
                            # Try every observed shape first (this is the one
                            # place fewer items changes the *meaning*, not
                            # just the detail level — dropping a shape here
                            # could hide a real mixed-format bug), then fall
                            # back to just flagging that shapes are mixed
                            # without enumerating them, before giving up the
                            # annotation entirely.
                            full = (
                                "[WARNING mixed date formats observed: "
                                f"{', '.join(shapes)}]"
                            )
                            short = "[WARNING mixed date formats observed]"
                            date_ann = (
                                full
                                if len(f"{base} {full}")
                                <= _MAX_EMBEDDED_JSON_SAMPLE_LEN
                                else short
                            )
                        elif shapes:
                            date_ann = f"[date format: {shapes[0]}]"
                        else:
                            date_ann = f"[e.g. {examples[0]!r}]"
                    anns = [a for a in (unit_ann, date_ann) if a]
                    json_keys.append(_safe_annotate(base, *anns))
            for k in top_level_keys:
                examples = top_level_examples.get(k)
                if not examples:
                    json_keys.append(k)
                    continue
                # Greedily fit as many distinct example values as the length
                # budget allows (1 up to len(examples), all collected up to
                # _PROFILING_TOP_N) instead of a fixed count — a short key
                # with short values (e.g. 'Tx_Adh': 'High'/'Low'/'Compliant')
                # gets more signal than a fixed cap of 1 would give it, while
                # a long key/value pair still degrades gracefully to fewer
                # examples, then to the bare key, rather than being dropped.
                best = k
                for n in range(1, len(examples) + 1):
                    candidate = f"{k} [e.g. {', '.join(repr(e) for e in examples[:n])}]"
                    if len(candidate) <= _MAX_EMBEDDED_JSON_SAMPLE_LEN:
                        best = candidate
                    else:
                        break
                json_keys.append(best)

            if json_keys:
                # Capped well above the typical real key count (see
                # mental_health.treatmentoutcomes.txprogmet, which has 11) so
                # a wide-but-not-huge JSONB column doesn't lose keys to a
                # cap tuned for a narrower column shape seen elsewhere.
                sample_values[col_name] = json_keys[:20]
            # Key names, capped, are never all of a column's values; written so
            # a column that was text and is now JSON loses an old True.
            samples_complete[col_name] = False
            continue

        repeats = distinct_ratio is not None and distinct_ratio < _UNIQUE_RATIO
        filtered = [v for v in col_values if _keep_persisted_sample(v, repeats=repeats)]
        # A value dropped for its length leaves the list short of complete. A
        # column none of whose values can be stored keeps its old samples, so
        # it is written False: the old list must not still claim to be all.
        samples_complete[col_name] = (
            bool(filtered) and complete and len(filtered) == len(col_values)
        )
        if _is_text_sample_type(declared_type):
            # Checked against the full up-to-1000-row sample, not just the
            # top-5/distinct values kept for display — a minority format can
            # be entirely absent from the top-5 while still breaking a
            # fixed-format parser on real rows (observed: a column mostly
            # 'YYYY-MM-DD' with a rare 'YYYY/MM/DD' minority).
            shapes = _date_shapes_seen(list(series))
            if len(shapes) > 1:
                filtered.append(
                    f"[WARNING mixed date formats observed: {', '.join(shapes)}]"
                )
                # The warning is no value, so a list holding it is not all values.
                samples_complete[col_name] = False
        if filtered:
            sample_values[col_name] = filtered

    table_id = table["id"]
    notes: dict[str, str | None] = {}
    if capture_sample_values:
        notes = _value_notes(df, catalog_name_by_label, type_by_column, uniqueness)
        for name, note in notes.items():
            if note and name in profiling:
                profiling[name]["value_notes"] = note
        # One transaction: the samples and the marks of one compilation stand
        # or fall together, so a failed marks write cannot leave new samples
        # beside the marks of an earlier compilation.
        with write_transaction():
            store_column_sample_values(table_id, sample_values)
            store_column_sample_values_complete(table_id, samples_complete)
            store_column_value_notes(table_id, notes)
            store_empty_column_marks(
                table_id,
                empty_columns,
                [
                    name
                    for name in catalog_name_by_label.values()
                    if name not in empty_set
                ],
            )
    if profile_uniqueness:
        # A sample shorter than the cap is the whole table, so its verdict
        # already holds; a full one only saw the table's first rows.
        # An unbounded read, so it runs under the same switch as the DISTINCT
        # probe and the empty-column count.
        if probe_distinct_values and sample_is_partial:
            candidates = [
                name
                for name, unique in uniqueness.items()
                if unique and _is_distinct_countable(type_by_column.get(name))
            ]
            measured = _table_distinct_ratios(
                connector, table_name, qualified, candidates
            )
            # A sample-only ratio cannot establish a single-column key.
            non_null_columns.intersection_update(measured)
            for name, (ratio, present) in measured.items():
                # Uniqueness is measured among non-NULL values. A key, unlike
                # that ratio, has to cover every row.
                if not present:
                    non_null_columns.discard(name)
                    key_samples.pop(name, None)
                uniqueness[name] = ratio >= _UNIQUE_RATIO
                distinct_ratios[name] = ratio
                profiling[name]["is_unique"] = uniqueness[name]
        key = None
        if find_key and not any(
            distinct_ratios.get(name) == 1.0 for name in non_null_columns
        ):
            key = _confirmed_composite_key(connector, qualified, key_samples)
        with write_transaction():
            # The catalog snapshot can predate another profiling pass. A null
            # hint in that snapshot does not mean there is nothing to clear.
            if refresh_id is not None and (key or "profiled_key" in table):
                store_profiled_key(table_id, key, refresh_id=refresh_id)
            store_column_uniqueness(table_id, uniqueness)
            store_column_distinct_ratios(table_id, distinct_ratios)
    if detect_date_formats:
        store_column_date_formats(table_id, date_formats)

    return profiling


def _holds_each_value_once(
    connector: "SQLDatabase", schema_name: str, table_name: str, column: str
) -> bool | None:
    """Whether *column* holds each non-null value once over its whole table.

    ``None`` when the count could not run (see :func:`_table_distinct_ratios`).
    """
    measured = _table_distinct_ratios(
        connector,
        table_name,
        connector.qualify(schema_name or None, table_name),
        [column],
    ).get(column)
    if measured is None:
        return None
    ratio, _ = measured
    return ratio >= 1.0


def process_table(
    table: dict[str, Any],
    ctx: dict[str, Any],
    *,
    domain_summary: DomainSummary | None,
    embedder: SemanticEmbedder | None = None,
    database_name: str | None = None,
    probe_distinct_values: bool = True,
    probe_key_values: bool = True,
    extract_table_sql_attributes: bool = False,
    mark_junction_tables: bool = True,
    generate_descriptions: bool = True,
    profile_uniqueness: bool = True,
    capture_sample_values: bool = True,
    detect_date_formats: bool = True,
    sample_values_from_descriptions: bool = False,
    commit_slot: AbstractContextManager[None] | None = None,
    key_tables: KeyTableIndex | None = None,
    column_tables: ColumnTableIndex | None = None,
    same_name_keys: dict[tuple[str, str, str], bool | None] | None = None,
) -> ProcessTableResult:
    """Build taxonomy nodes for one table: Term and ColumnAttributes.

    ``key_tables`` indexes the database's single-column-keyed tables by name
    (see :func:`~auto_ontology.semantic.fk_suggester.build_key_table_index`),
    so FK detection can nominate a column named after one of them.
    ``column_tables`` indexes every table by its column names (see
    :func:`~auto_ontology.semantic.fk_suggester.build_column_table_index`), so
    it can nominate a repeating text column named like another table's, when
    that column holds each value once. ``same_name_keys`` caches those checks
    for the whole compile; without it, a connector, or ``probe_key_values``,
    nothing is nominated.

    ``probe_distinct_values`` mirrors the "Distinct Column Sample Values" setting,
    read once per run by the caller. It gates only the per-column ``SELECT
    DISTINCT`` probes, not the bounded row sample.

    ``probe_key_values`` mirrors the ``semantic_fk_validation_enabled`` flag:
    whether the suspected FK and PK columns get their ascending distinct values
    probed for semantic FK resolution.

    ``extract_table_sql_attributes`` mirrors the ``table_sql_attributes_enabled`` flag:
    whether each Term with at least two mapped columns gets LLM-proposed
    derived-metric SqlAttributes (``source="table"``). Off by default.

    ``mark_junction_tables`` mirrors the ``junction_tables_enabled`` flag: whether
    a table the FK-detection call classifies as a junction is marked as one.

    ``generate_descriptions`` mirrors the ``description_generation_enabled`` flag:
    whether undocumented columns get an LLM-written description.

    ``profile_uniqueness``, ``capture_sample_values`` and ``detect_date_formats``
    mirror the ``data_profiling_enabled``, ``columns_sample_values_enabled`` and
    ``date_time_format_detection_enabled`` flags; see
    :func:`calculate_columns_profiling` for what each controls. The sample is
    skipped when all three are off.

    ``sample_values_from_descriptions`` mirrors the
    ``description_sample_values_enabled`` flag: no sample or distinct values
    are queried, and those stored earlier are kept. Instead the FK-detection
    call names the values each column's description lists, which are stored as
    its sample values and removed from the description (see
    :mod:`auto_ontology.semantic.description_values`). It overrides
    ``capture_sample_values``, ``probe_distinct_values`` and
    ``probe_key_values``.

    Each defaults to its flag's registry default, so a caller that passes
    nothing does what a deployment that never touched the toggles would do.
    ``pipeline.py`` passes the values it read for the run.

    ``commit_slot`` lets the parallel pipeline impose canonical table ordering
    only on persistence. Direct callers fall back to the process-local lock.
    """
    table_id = table["id"]
    table_name = table["name"]
    if sample_values_from_descriptions:
        capture_sample_values = False
        probe_distinct_values = False
        probe_key_values = False

    # Columns profiling — requires a live connector; skipped only when one is
    # unavailable. The bounded SELECT * ... LIMIT sample runs unless
    # profile_uniqueness, capture_sample_values, and detect_date_formats are
    # all off; probe_distinct_values gates the unbounded DISTINCT probes
    # inside. It persists
    # sample_values, is_unique, and format onto Column nodes, and maps those
    # values for FK detection below.
    connector = _resolve_connector(database_name)
    columns_profiling_samples: dict[str, dict[str, Any]] = {}
    # PII columns are never sampled and their catalog values never reach a
    # prompt. When the tags cannot be read, nothing is sampled and every
    # persisted profile is cleared: guessing that no column is PII would move
    # exactly the values this guards.
    pii_columns: set[str] | None
    try:
        pii_columns = pii_column_names(ctx.get("columns", []))
    except Exception:
        logger.debug("PII tag lookup failed", exc_info=True)
        pii_columns = None
    for col in ctx.get("columns", []):
        if pii_columns is None or col.get("name") in pii_columns:
            col["sample_values"] = None
    if pii_columns is None:
        clear_column_values(
            table_id,
            sorted(n for col in ctx.get("columns", []) if (n := col.get("name"))),
        )
    elif pii_columns:
        clear_column_values(table_id, sorted(pii_columns))
    if pii_columns is None:
        logger.warning(
            "[%s] Skipping value sampling — could not read PII tags", table_name
        )
    elif not (profile_uniqueness or capture_sample_values or detect_date_formats):
        logger.info(
            "[%s] Skipping value sampling — data_profiling, columns_sample_values "
            "and date_time_format_detection are all off",
            table_name,
        )
    elif connector is not None and _sampling_breaker.is_open(connector):
        # Already established that this warehouse is not answering samples.
        # Re-asking costs the timeout per table and returns nothing.
        schema_name = table.get("schema_name")
        _sampling_breaker.record_probe_skip(
            connector,
            "row sample",
            f"{schema_name}.{table_name}" if schema_name else table_name,
            "",
            "source sampling disabled",
        )
        logger.info(
            "[%s] Skipping value sampling — sampling is disabled for this run",
            table_name,
        )
    elif connector is not None:
        column_count = len(ctx.get("columns", []))
        try:
            with _step(table_name, f"Sampling column values ({column_count} columns)"):
                columns_profiling_samples = calculate_columns_profiling(
                    table,
                    ctx.get("columns", []),
                    connector,
                    probe_distinct_values=probe_distinct_values,
                    pii_columns=pii_columns,
                    profile_uniqueness=profile_uniqueness,
                    capture_sample_values=capture_sample_values,
                    detect_date_formats=detect_date_formats,
                )
        except Exception:
            logger.warning(
                "[%s] column profiling failed — continuing without it",
                table_name,
                exc_info=True,
            )
    else:
        logger.info(
            "[%s] Skipping value sampling — no live connector for %r",
            table_name,
            database_name,
        )

    # Samples stored earlier are kept: once a compile has removed the values
    # from a description, a recompile cannot read them again.
    values_from_descriptions = (
        sample_values_from_descriptions and pii_columns is not None
    )

    # --- FK detection (LLM + declared); results not written to the store ---
    declared_fks = ctx.get("fks", [])
    is_same_name_key = None
    # Only with validation on: a same-name nomination is linked on the
    # strength of the value, join and meaning checks that validation runs.
    if (
        connector is not None
        and probe_key_values
        and probe_distinct_values
        and same_name_keys is not None
    ):
        cache = same_name_keys

        def is_same_name_key(schema: str, other: str, column: str) -> bool | None:
            key = (schema, other, column)
            if key not in cache:
                cache[key] = _holds_each_value_once(connector, schema, other, column)
            return cache[key]

    with _step(table_name, "Detecting foreign keys"):
        fk_suggestions = suggest_potential_foreign_keys(
            table,
            ctx,
            columns_profiling_samples,
            extract_description_values=values_from_descriptions,
            key_tables=key_tables,
            column_tables=column_tables,
            is_same_name_key=is_same_name_key,
        )
    if values_from_descriptions and fk_suggestions.description_values:
        try:
            apply_description_values(
                table,
                ctx.get("columns", []),
                fk_suggestions.description_values,
                pii_columns or set(),
            )
        except Exception:
            logger.warning(
                "[%s] storing sample values from descriptions failed — continuing "
                "without them",
                table_name,
                exc_info=True,
            )
    suggested_fk_names = {s.column_name for s in fk_suggestions.suggestions}
    declared_fk_names = {
        fk["source_column"] for fk in declared_fks if fk.get("source_column")
    }
    all_fk_names = declared_fk_names | suggested_fk_names

    # None means the model gave no answer: keep whatever an earlier pass stored.
    not_useful_names = set(fk_suggestions.not_useful_column_names or ())
    if fk_suggestions.not_useful_column_names is not None:
        set_not_useful_columns(table_id, not_useful_names)
    if not_useful_names:
        logger.info(
            "[%s] not useful column(s), no attributes or semantic FKs: %s",
            table_name,
            sorted(not_useful_names),
        )

    column_names = {col.get("name") for col in ctx.get("columns", [])}
    key_names = (
        all_fk_names
        | declared_pk_column_names(table)
        | set(fk_suggestions.pk_column_names)
    ) & column_names
    key_names -= pii_columns or set()
    key_names -= not_useful_names
    if (
        probe_key_values
        and pii_columns is not None
        and key_names
        and connector is not None
    ):
        with _step(table_name, f"Probing key values ({len(key_names)} columns)"):
            _store_key_distinct_values(table, connector, key_names)

    # Payload-bearing junctions are wider than the pure two-key shape handled
    # by the later bridge pass. Require both the conservative LLM decision and
    # structural evidence for at least two FK roles before persisting it.
    # A name match alone nominates a column for resolution, not a role.
    if (
        mark_junction_tables
        and len(ctx.get("columns", [])) > 2
        and fk_suggestions.is_junction_table
        and len(
            declared_fk_names | (suggested_fk_names - fk_suggestions.name_rule_only)
        )
        >= 2
    ):
        mark_table_as_junction(table_id)
        logger.info(
            "[%s] marked as a junction table: %s",
            table_name,
            fk_suggestions.junction_table_rationale or "LLM table-grain decision",
        )

    useful_columns = [
        col for col in ctx.get("columns", []) if col.get("name") not in not_useful_names
    ]
    # Foreign-key columns are described too: two keys to one table
    # (bill_to_id, ship_to_id) differ only in the role their description names.
    references = {
        fk["source_column"]: ".".join(
            part for part in (fk["target_table"], fk.get("target_column")) if part
        )
        for fk in declared_fks
        if fk.get("source_column") and fk.get("target_table")
    }
    undocumented = sum(1 for col in useful_columns if lacks_description(col))
    if undocumented and not generate_descriptions:
        logger.info(
            "[%s] Skipping descriptions for %d column(s) — "
            "description_generation_enabled is off",
            table_name,
            undocumented,
        )
    elif undocumented:
        with _step(table_name, f"Describing {undocumented} undocumented column(s)"):
            fill_missing_column_descriptions(
                table_id,
                useful_columns,
                columns_profiling_samples,
                table=table,
                all_columns=ctx.get("columns", []),
                references=references,
            )

    # --- Build attribute specs for non-FK columns ---
    specs = column_attribute_specs(
        useful_columns,
        declared_fks,
        suggested_fk_columns=all_fk_names,
    )
    if not specs:
        logger.warning("[%s] no non-FK columns — skipping Term creation", table_name)
        return ProcessTableResult()

    # --- LLM: propose Term(s) and display names ---
    with _step(table_name, f"Generating terms ({len(specs)} columns)"):
        term_result = extract_term(table, ctx, specs, domain_summary=domain_summary)
    apply_display_names_to_specs(term_result, specs)
    fallback_reason = term_result.fallback_reason
    spec_by_column = {spec.source_column: spec for spec in specs}
    persisted_terms = terms_with_assignments(term_result, spec_by_column)

    if not persisted_terms:
        logger.warning(
            "[%s] LLM assigned no columns to any Term (%d candidates)",
            table_name,
            len(specs),
        )
        return ProcessTableResult()

    # Serialize collision-safe name allocation, store writes, and VDB embedding.
    result_term_names: list[str] = []
    result_attr_names: list[str] = []
    terms: list = []
    attrs_by_term: dict[str, list[dict]] = defaultdict(list)

    commit_context = commit_slot if commit_slot is not None else term_commit_lock
    with commit_context:
        with _step(table_name, f"Writing {len(persisted_terms)} term(s) to the graph"):
            commit_terms(
                persisted_terms,
                spec_by_column,
                table_id,
                result_term_names,
                result_attr_names,
                fallback_reason=fallback_reason,
            )

        logger.info(
            "[%s] → Terms %s (%d attrs, %d suspected FKs)%s%s",
            table_name,
            result_term_names,
            len(result_attr_names),
            len(all_fk_names),
            (f" — placeholder: {fallback_reason}" if fallback_reason else ""),
            (
                f" — {len(term_result.unlabelled_columns)} column(s) unlabelled"
                if term_result.unlabelled_columns
                else ""
            ),
        )

        # Fetch persisted terms — used for embedding.
        try:
            terms, attrs = fetch_terms_and_attributes_for_table(table_id)
            for attr in attrs:
                if attr.get("term_name"):
                    attrs_by_term[attr["term_name"]].append(attr)
        except Exception:
            logger.warning("[%s] failed to fetch persisted terms", table_name)

        # The embedding reads sample_values from the catalog; without the PII
        # tags it is not built at all.
        if pii_columns is None and embedder is not None and terms:
            logger.warning(
                "[%s] Skipping inline embed — could not read PII tags", table_name
            )
        elif embedder is not None and terms:
            try:
                with _step(table_name, f"Embedding {len(terms)} term(s)"):
                    for term in terms:
                        embedder.embed_term(term, attrs_by_term.get(term["name"], []))
            except Exception:
                logger.warning("[%s] inline embed failed", table_name)

    # The Term writes it serializes are complete, and
    # this is one LLM call per Term.
    result_sql_attr_names: list[str] = []
    sql_attr_failed_terms: list[str] = []
    if extract_table_sql_attributes and database_name is not None and terms:
        if pii_columns is None:
            logger.warning(
                "[%s] Skipping SQL attribute extraction — could not read PII tags",
                table_name,
            )
        else:
            try:
                with _step(table_name, "Extracting SQL attributes"):
                    result_sql_attr_names, sql_attr_failed_terms = (
                        _extract_sql_attrs_for_terms(
                            table,
                            ctx,
                            terms,
                            attrs_by_term,
                            database_name,
                            pii_columns=pii_columns,
                            profiling=columns_profiling_samples,
                        )
                    )
            except Exception:
                logger.error(
                    "[%s] SqlAttribute extraction failed", table_name, exc_info=True
                )
                sql_attr_failed_terms = [t.get("name") for t in terms]

    return ProcessTableResult(
        term_names=result_term_names,
        attr_names=result_attr_names,
        sql_attr_names=result_sql_attr_names,
        sql_attr_failed_terms=sql_attr_failed_terms,
        unlabelled_columns=list(term_result.unlabelled_columns),
    )


def commit_terms(
    persisted_terms: list,
    spec_by_column: dict[str, ColumnAttributeSpec],
    table_id: str,
    result_term_names: list[str],
    result_attr_names: list[str],
    fallback_reason: str | None = None,
) -> None:
    """Write a table's Terms and required ColumnAttributes in one transaction.

    *fallback_reason* stores the Terms as placeholders; see
    :func:`auto_ontology.dal.terms.upsert_table_term`.
    """
    if not persisted_terms:
        return

    for attempt in range(2):
        try:
            term_names, attr_names = _write_table_terms(
                persisted_terms, spec_by_column, table_id, fallback_reason
            )
        except DBAPIError as exc:
            if attempt == 1 or not isinstance(exc.orig, DeadlockDetected):
                raise
            logger.warning(
                "Retrying Term writes after a deadlock for table %s", table_id
            )
        else:
            result_term_names.extend(term_names)
            result_attr_names.extend(attr_names)
            return


def _write_table_terms(
    persisted_terms: list,
    spec_by_column: dict[str, ColumnAttributeSpec],
    table_id: str,
    fallback_reason: str | None,
) -> tuple[list[str], list[str]]:
    term_names: list[str] = []
    attr_names: list[str] = []
    with write_transaction():
        for term, assignments in persisted_terms:
            persisted = upsert_table_term(
                term.name,
                term.description,
                table_id,
                synonyms=term.synonyms,
                fallback_reason=fallback_reason,
            )
            if persisted is None:
                continue
            _, term_name = persisted
            if term_name != term.name:
                logger.info(
                    "Qualified colliding Term name %r as %r for table %s",
                    term.name,
                    term_name,
                    table_id,
                )
            term_names.append(term_name)
            for assignment in assignments:
                spec = spec_by_column[assignment.source_column]
                attribute_id = merge_column_attribute(
                    term_name=term_name,
                    table_id=table_id,
                    source_column=spec.source_column,
                    attr_name=spec.display_name,
                    datatype=spec.datatype,
                )
                if attribute_id is None:
                    raise RuntimeError(
                        f"Could not link column {spec.source_column!r} "
                        f"to Term {term_name!r} for table {table_id}"
                    )
                attr_names.append(spec.display_name)

    return term_names, attr_names


def _extract_sql_attributes_for_table(
    table: dict[str, Any],
    columns: list[dict[str, Any]],
    schema_name: str | None,
    term: dict[str, Any],
    database_name: str,
) -> list[str]:
    """Run LLM extraction + persistence for one persisted Term's columns.

    Returns the names of the SqlAttributes created.
    """
    term_id = term.get("id")
    proposals = extract_sql_attributes(
        table,
        columns,
        schema_name,
        {"name": term.get("name"), "description": term.get("description") or ""},
    )
    created_names: list[str] = []

    for proposal in proposals:
        try:
            row = create_sql_attribute(
                name=proposal.name,
                description=proposal.description,
                expression=proposal.expression,
                term_id=term_id,
                connector=database_name,
                source=SQL_ATTR_SOURCE_TABLE,
            )
        except (SqlAttributeNameConflict, SqlAttributeExpressionConflict):
            logger.debug("SqlAttribute %r already exists — skipping", proposal.name)
            continue
        except Exception:
            logger.warning(
                "  Failed to persist SqlAttribute %r", proposal.name, exc_info=True
            )
            continue
        created_names.append(row["name"])
        logger.info("  Created SqlAttribute %r", proposal.name)

    return created_names


def _extract_sql_attrs_for_terms(
    table: dict[str, Any],
    ctx: dict[str, Any],
    terms: list,
    attrs_by_term: dict[str, list[dict]],
    database_name: str,
    *,
    pii_columns: set[str],
    profiling: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Propose SqlAttributes for each Term with at least two mapped columns.

    PII-tagged columns are left out entirely: their names and values would
    otherwise reach the prompt. ``ctx`` was read before this run's profiling,
    so freshly sampled values from *profiling* take precedence.

    Returns the created SqlAttribute names and the names of the Terms whose
    extraction failed. One Term failing does not stop the others.
    """
    col_by_name: dict[str, dict[str, Any]] = {}
    for col in ctx.get("columns", []):
        name = col.get("name")
        if not name or name in pii_columns:
            continue
        sampled = profiling.get(name, {}).get("sample_values")
        col_by_name[name] = {**col, "sample_values": sampled} if sampled else col

    schema_name = table.get("schema_name")
    names: list[str] = []
    failed_terms: list[str] = []

    for term in terms:
        term_name = term.get("name")
        filtered_cols = [
            col_by_name[a["source_column"]]
            for a in attrs_by_term.get(term_name, [])
            if a.get("source_column") in col_by_name
        ]
        if len(filtered_cols) < 2:
            continue
        try:
            names.extend(
                _extract_sql_attributes_for_table(
                    table, filtered_cols, schema_name, term, database_name
                )
            )
        except Exception:
            logger.error(
                "[%s] SqlAttribute extraction failed for Term %r",
                table.get("name"),
                term_name,
                exc_info=True,
            )
            failed_terms.append(term_name)
    return names, failed_terms
