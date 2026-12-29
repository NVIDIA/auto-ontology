# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Text to PQL pipeline (the twin of ``sql_gen``): retrieve, generate, validate, predict, repair.

Differences from SQL generation:

* The model emits a PQL query **and**, optionally, an *entity-selection* read-only SQL that scopes which
  entities to score (the D4 ``SQL pre-filter -> entity-ID list -> predict(indices=...)`` pattern).
* Validity is checked with the **cheap** graph parse (``KumoModel.validate_pql`` -> ``parse_query``, no
  inference): its error is the repair signal. ``predict()`` then produces the actual answer (and also
  self-validates). Entity scaling above the per-call cap is handled by ``KumoModel.predict`` (batch mode).
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Protocol

import pandas as pd
from langchain_core.language_models import BaseChatModel

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.infra import deadline
from auto_ontology.retrieval.kumo.budget import RefusedForCapacity
from auto_ontology.retrieval.kumo.prompts import build_pql_prompt
from auto_ontology.utils.llm_invoke import invoke_text

logger = logging.getLogger(__name__)


def quote_ident(identifier: str, char: str = '"') -> str:
    """Quote a SQL identifier with *char*, escaping embedded occurrences by doubling."""
    return char + identifier.replace(char, char * 2) + char


def _sql_table(table: str, table_names: dict[str, str] | None) -> str:
    """Schema-qualified SQL name for a graph table, else a quoted bare name.

    The Kumo graph refers to tables by their bare name (``GPUS``); the live
    database needs ``"SCHEMA"."GPUS"``. ``table_names`` maps the graph name to
    that qualified form. Graph and PQL table names carry the catalog's real
    casing, so the lookup is an exact match.
    """
    if table_names:
        qualified = table_names.get(table)
        if qualified is not None:
            return qualified
    return quote_ident(table)


_FROM_JOIN_RE = re.compile(r'\b(FROM|JOIN)\s+"?([A-Za-z_]\w*)"?', re.IGNORECASE)


def _qualify_from_clauses(sql: str, table_names: dict[str, str] | None) -> str:
    """Schema-qualify bare table names after FROM / JOIN in model-authored SQL.

    Only the table token following FROM / JOIN is rewritten (quoted or not), so
    column references are untouched. Used for the LLM's entity-selection SQL,
    whose table names are the bare graph names (matched on the catalog's real
    casing).
    """
    if not table_names:
        return sql

    def repl(match: "re.Match[str]") -> str:
        qualified = table_names.get(match.group(2))
        return f"{match.group(1)} {qualified}" if qualified else match.group(0)

    return _FROM_JOIN_RE.sub(repl, sql)


_PQL_FENCE = re.compile(r"```pql\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_GENERIC_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

_IDENT = r"(?:`[^`\r\n]+`|[A-Za-z_]\w*)"


def unquote_name(name: str) -> str:
    """Strips the backticks a quoted PQL name carries."""
    if len(name) >= 2 and name.startswith("`") and name.endswith("`"):
        return name[1:-1]
    return name


def quote_name(name: str) -> str:
    """Quotes a name only when PQL's bare identifier cannot spell it."""
    if name == "*" or re.fullmatch(r"[A-Za-z_]\w*", name):
        return name
    return f"`{name}`"


_PREDICT_LINE_START = re.compile(r"(?im)^[ \t]*PREDICT\b")
_QUALIFIED_IDENTIFIER = re.compile(rf"(?P<table>{_IDENT})\.(?P<column>{_IDENT})")
_GRAPH_TABLE_LINE = re.compile(
    rf"(?m)^(?P<table>{_IDENT}|[^(\r\n]+?)\((?P<columns>[^()]*)\)(?:\s+--.*)?$"
)
_FOR_ENTITY = re.compile(
    rf"\bFOR\s+(?P<each>EACH\s+)?(?P<table>{_IDENT})\.(?P<pk>{_IDENT})",
    re.IGNORECASE,
)
_LIST_DISTINCT = re.compile(r"\bLIST_DISTINCT\b", re.IGNORECASE)
_CHANGE_INTENT = re.compile(
    r"\b(gain|gains|loss|losses|increase|increases|decrease|decreases|change|changes|delta|growth|"
    r"decline|declines|drop|drops|rise|rises|up|down)\b",
    re.IGNORECASE,
)
_CHANGE_COL_MARKER = re.compile(
    r"(?:^|_)(?:change|delta|qoq|mom|yoy)(?:_|$)", re.IGNORECASE
)
_WINDOWED_AGG_TARGET = re.compile(
    rf"\b(SUM|AVG|MIN|MAX)\s*\(\s*({_IDENT})\s*\.\s*({_IDENT})"
    r"\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*([A-Za-z]+)\s*\)",
    re.IGNORECASE,
)
_METRIC_SUFFIX = re.compile(
    r"(_usd|_amount|_count|_qty|_rate|_pct|_percent|_value|_total)$", re.IGNORECASE
)

# --- Static PQL lint (catches known-bad shapes BEFORE the backend, with an actionable repair message) ----
# These shapes pass KumoRFM's cheap parse (validate_pql) yet fail at predict time with opaque backend errors
# (Invalid Syntax, Internal Server Error, Missing foreign key). Catching them here turns a slow, uninformative
# multi-attempt failure into a targeted repair signal the next generation can actually act on.
_SELECT_TOKEN = re.compile(r"\bSELECT\b", re.IGNORECASE)
_PQL_BANNED_TIME_FUNCS = re.compile(
    r"\b(CURRENT_TIMESTAMP|CURRENT_DATE|CURRENT_TIME|GETDATE|SYSDATE|SYSTIMESTAMP|TODAY)\b|\bNOW\s*\(",
    re.IGNORECASE,
)
_RANK_TOP = re.compile(r"\bRANK\s+TOP\b", re.IGNORECASE)
_FOR_EACH_KW = re.compile(r"\bFOR\s+EACH\b", re.IGNORECASE)
_AGG_OPEN = re.compile(r"\b(COUNT|SUM|AVG|MIN|MAX|LIST_DISTINCT)\s*\(", re.IGNORECASE)
_TABLE_COL = re.compile(rf"({_IDENT})\s*\.\s*({_IDENT}|\*)")
# The trailing ``, <start>, <end>, <unit>`` window args inside an aggregation (e.g. ``, 0, 90, days``).
_WINDOW_TAIL = re.compile(r",\s*-?\d+\s*,\s*-?\d+\s*,\s*[A-Za-z]+\s*$")
_REL_COMPARISON = re.compile(rf"({_IDENT})\s*\.\s*({_IDENT})\s*(>=|<=|>|<(?!>))")
_NON_ORDINAL_STYPES = frozenset({"categorical", "multicategorical", "ID", "text"})


class PqlStaticError(ValueError):
    """A PQL shape rejected by the cheap static lint before it reaches the backend."""


def _balanced_paren_body(text: str, open_idx: int) -> str:
    """Return the substring inside the parenthesis that opens at ``open_idx`` (handles nesting)."""
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : i]
    return text[open_idx + 1 :]


def _aggregation_clauses(pql: str) -> list[tuple[str, str | None]]:
    """Yield ``(aggregated_table, inner_where_or_None)`` for each ``AGG(<table>.* [WHERE ...], ...)``.

    The inner WHERE is the part of the aggregation body after ``WHERE`` and before the trailing window args;
    the FOR-EACH entity filter lives outside the parens and is intentionally not returned here.

    The table name comes back unquoted, matching what ``parse_entity`` and the graph edges carry: a name
    PQL has to backtick (one containing a space) would otherwise never compare equal to either.
    """
    clauses: list[tuple[str, str | None]] = []
    for match in _AGG_OPEN.finditer(pql):
        body = _balanced_paren_body(pql, match.end() - 1)
        body = _WINDOW_TAIL.sub("", body).strip()
        parts = re.split(r"\bWHERE\b", body, maxsplit=1, flags=re.IGNORECASE)
        table_match = _TABLE_COL.search(parts[0])
        if not table_match:
            continue
        where_clause = parts[1] if len(parts) > 1 else None
        clauses.append((unquote_name(table_match.group(1)), where_clause))
    return clauses


def validate_pql_static(
    pql: str,
    *,
    edges: list[tuple[str, str, str]] | None = None,
    col_stypes: dict[str, dict[str, str]] | None = None,
) -> None:
    """Reject known-bad PQL shapes with an actionable message, before the backend is ever called.

    Catches the failure families seen in the ERP stress sweep: a SQL subquery inside PQL/``ASSUMING``, SQL
    time functions like ``CURRENT_TIMESTAMP``, a cross-table predicate inside an aggregation ``WHERE``, a
    misplaced ``RANK TOP``, and — when ``edges`` (the graph's ``(src, fk, dst)`` foreign keys) are supplied —
    an aggregation whose event table has no DIRECT foreign key to the prediction entity (KumoRFM does not
    traverse multi-hop paths inside an aggregation). When ``col_stypes`` (``table -> {column -> declared
    stype}``) is supplied, it also rejects a ``>``/``<`` comparison against a declared non-ordinal column.
    Raises :class:`PqlStaticError` (a ``ValueError``) so it flows into the existing repair loop as
    ``prev_error``.
    """
    text = pql.strip()
    if not text:
        raise PqlStaticError("Empty PQL.")

    # 1. PQL has no subqueries — a stray SELECT means the model wrote SQL inside the PREDICT (e.g. ASSUMING).
    if _SELECT_TOKEN.search(text):
        raise PqlStaticError(
            "PQL has no SQL subqueries — remove the SELECT. To reach a related table, rely on the graph's "
            "foreign keys (the entity→event link is implicit); to restrict entities, use a plain WHERE on the "
            "entity table after FOR EACH; and put any entity-selection SQL in the SEPARATE ```sql block — "
            "never inside PREDICT and never inside ASSUMING."
        )

    # 2. SQL time functions are not valid in PQL — the forward window is the (start, end, unit) args.
    banned = _PQL_BANNED_TIME_FUNCS.search(text)
    if banned:
        raise PqlStaticError(
            f"PQL does not support the SQL time expression '{banned.group(0).strip()}'. The prediction window "
            "is already relative to the data's anchor time via the (start, end, unit) arguments. To restrict "
            "to entities in a future window (e.g. open / at-risk orders), do that date filter in the SEPARATE "
            "entity-selection ```sql block, not inside the PQL."
        )

    # 3. RANK TOP belongs immediately after the target, BEFORE FOR EACH — never after it.
    for_each = _FOR_EACH_KW.search(text)
    if for_each:
        rank = _RANK_TOP.search(text)
        if rank and rank.start() > for_each.start():
            raise PqlStaticError(
                "RANK TOP is misplaced: it goes immediately after the target and BEFORE FOR EACH "
                "(PREDICT <target> RANK TOP k FOR EACH <entity>.<pk>), not after it. Move it, or drop it — a "
                "binary/regression target needs no RANK because its scores already rank the entities."
            )

    # 4. An aggregation's WHERE can only filter the aggregated event table (no cross-table predicate).
    for agg_table, where_clause in _aggregation_clauses(text):
        if not where_clause:
            continue
        for tbl, _col in _TABLE_COL.findall(where_clause):
            if unquote_name(tbl).lower() != agg_table.lower():
                raise PqlStaticError(
                    f"The WHERE inside the {agg_table} aggregation can only filter columns of '{agg_table}' "
                    f"(the aggregated event table); it references '{tbl}', which PQL cannot express as a "
                    f"cross-table predicate inside an aggregation. Drop the '{tbl}.' condition (or use a column "
                    f"that lives on '{agg_table}'); to scope by a related table's attribute, filter the "
                    f"entities in the entity-selection ```sql block instead."
                )

    # 5. Each aggregation's event table must have a DIRECT foreign key to the FOR EACH entity. KumoRFM does not
    #    auto-traverse multi-hop paths inside an aggregation (e.g. po_receipts -> purchase_orders -> suppliers),
    #    so it rejects such queries with an opaque "Missing foreign key". Catch it here and name the tables that
    #    DO link directly to the entity (typically a rollup), so the repair lands on a valid shape.
    if edges:
        entity = parse_entity(text)
        if entity is not None:
            entity_table = entity[0].lower()
            direct = sorted(
                {src for src, _fk, dst in edges if dst.lower() == entity_table}
            )
            direct_lower = {t.lower() for t in direct}
            for agg_table, _where in _aggregation_clauses(text):
                at = agg_table.lower()
                if at != entity_table and at not in direct_lower:
                    alts = (
                        ", ".join(direct)
                        if direct
                        else "(none — pick a different entity)"
                    )
                    raise PqlStaticError(
                        f"'{agg_table}' has no direct foreign key to the prediction entity '{entity[0]}', and "
                        f"KumoRFM cannot traverse a multi-hop path inside an aggregation. Aggregate a table that "
                        f"links DIRECTLY to '{entity[0]}' instead (one of: {alts}) — a monthly/daily rollup is "
                        f"usually the right choice — or change the entity. To bring in an attribute that lives "
                        f"two hops away, pre-filter the entities in the entity-selection ```sql block."
                    )

    if col_stypes:
        for tbl, col, op in _REL_COMPARISON.findall(text):
            stype = col_stypes.get(unquote_name(tbl).lower(), {}).get(
                unquote_name(col).lower()
            )
            if stype in _NON_ORDINAL_STYPES:
                raise PqlStaticError(
                    f"'{tbl}.{col}' is a {stype} column and cannot be compared with '{op}'. Compare a "
                    f"categorical column with '=' / '!=' against one of its sampled values (see the column "
                    f"list) instead — e.g. a status/flag value — or use a numeric column for a threshold."
                )


class PqlValidatorModel(Protocol):
    """Minimal KumoModel interface used here (satisfied by :class:`kumo_rfm.kumo_client.KumoModel`)."""

    def validate_pql(self, query: str) -> Any: ...

    def predict(
        self, query: str, indices: list[Any] | None = None, **kwargs: Any
    ) -> Any: ...


@dataclass
class PqlGenerationResult:
    """Outcome of a text-to-PQL generation + prediction."""

    question: str
    pql: str = ""
    entity_sql: str | None = None
    success: bool = False
    attempts: int = 0
    error: str | None = None
    num_entities: int = 0
    population: int = 0
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    explanation: str | None = None
    explanation_warning: str | None = None
    explanation_details: Any = None
    group_by: str | None = None
    truncated: bool = False
    note: str | None = None
    prediction_table: str | None = None
    prediction_table_columns: list[str] = field(default_factory=list)


class PqlPopulationTooLargeError(RefusedForCapacity, ValueError):
    """A whole-population question over more entities than one run can score.

    Distinct from a query the repair loop can fix: no rewriting of the PQL makes
    the population smaller, so this is surfaced to the asker rather than retried.
    """


def _population_refusal(pql: str, population: int, cap: int) -> str:
    """Say what was asked for, what it would cost, and what to ask instead.

    Named rather than rounded down: a total over a slice of the population,
    presented as a total, is wrong in a way the reader cannot see, so this
    refuses instead of answering.
    """
    parsed = parse_entity(pql)
    entity = f"{parsed[0]}" if parsed else "entities"
    covered = (
        "an unknown number of"
        if population >= _UNCOUNTED_POPULATION
        else f"{population:,}"
    )
    return (
        f"This question covers {covered} {entity}, and one prediction run scores at "
        f"most {cap:,}. Answering it from part of them would report a total that "
        f"reads like the whole. Ask about a narrower group, such as one segment, "
        f"region or time period, and the answer will cover all of it."
    )


class PqlGroupByError(ValueError):
    """A grouped-prediction request that cannot be served (bad group-by column, or wrong target type)."""


def _is_forecast(pql: str) -> bool:
    """A ``FORECAST n TIMEFRAMES`` query: predicts a time series for a SINGLE entity (SDK constraint)."""
    return re.search(r"\bFORECAST\b", pql, re.IGNORECASE) is not None


_EXISTENCE_COUNT = re.compile(
    rf"PREDICT\s+COUNT\s*\(\s*{_IDENT}\s*\.\s*\*", re.IGNORECASE
)


def _is_existence_count_pql(pql: str) -> bool:
    """True for the degenerate ``COUNT(<child>.*)`` parent→immediate-child existence shape with no
    discriminating filter — KumoRFM device-side-asserts on it DETERMINISTICALLY, so an assert there is the
    shape and must fail fast. Any other shape that asserts (e.g. a large SUM aggregation) is hitting an
    INTERMITTENT CUDA fault and should be retried instead. A filter on the aggregation makes the count a
    real outcome (e.g. late/slip), so a WHERE before FOR EACH means it is not the degenerate shape."""
    match = _EXISTENCE_COUNT.search(pql)
    if not match:
        return False
    for_each = _FOR_EACH_KW.search(pql)
    head = pql[: for_each.start()] if for_each else pql
    return "where" not in head.lower()


def _order_forecast(df: Any) -> Any:
    """Order a forecast result chronologically by its ``TIME`` column (timeframes in sequence)."""
    for col in df.columns:
        if col.upper() == "TIME":
            try:
                return df.sort_values(col)
            except Exception:  # noqa: BLE001 - odd column; keep original order
                return df
    return df


def _rank_prediction(df: Any) -> Any:
    """Sort a prediction descending by its score column (``True_PROB``/``*_PROB``/``*_PRED``) so the agent
    sees the top entities first; leaves order untouched if there is no such column (e.g. pre-ranked
    RANK/link-prediction output)."""
    cols = list(df.columns)
    lowered = {c.lower(): c for c in cols}
    sort_col = None
    for key in ("true_prob", "probability"):
        if key in lowered:
            sort_col = lowered[key]
            break
    if sort_col is None:
        for c in cols:
            cl = c.lower()
            if cl.endswith("_prob") and cl != "false_prob":
                sort_col = c
                break
    if sort_col is None:
        for c in cols:
            if c.lower().endswith("_pred") or c.upper() == "TARGET_PRED":
                sort_col = c
                break
    if sort_col is not None:
        try:
            return df.sort_values(sort_col, ascending=False)
        except Exception:  # noqa: BLE001 - non-numeric/odd column; fall back to original order
            return df
    return df


# Prediction-frame columns that are never the predicted value (KumoRFM metadata columns).
_NON_VALUE_COLS = frozenset({"entity", "anchor_timestamp", "time"})


def _entity_id_column(df: Any, pk: str) -> str:
    """The column in a prediction frame that holds the entity primary-key values (KumoRFM uses ``ENTITY``)."""
    lowered = {c.lower(): c for c in df.columns}
    if "entity" in lowered:
        return lowered["entity"]
    if pk.lower() in lowered:
        return lowered[pk.lower()]
    return list(df.columns)[0]


def _prediction_value_column(df: Any, *, id_col: str) -> str:
    """The single numeric column holding the predicted value/probability to aggregate.

    Handles regression (one predicted-value column) and binary classification (the positive-class
    probability, ``*_True`` / ``True_PROB`` / ``*_PROB``). Raises for shapes that can't be aggregated by a
    scalar (multi-class, link prediction)."""
    import pandas.api.types as pat

    candidates = [
        c for c in df.columns if c != id_col and c.lower() not in _NON_VALUE_COLS
    ]
    lowered = {c.lower(): c for c in candidates}
    for key in ("true_prob", "probability"):
        if key in lowered:
            return lowered[key]
    positive = [
        c
        for c in candidates
        if (c.lower().endswith("_true") or c.lower().endswith("_prob"))
        and "false" not in c.lower()
    ]
    if len(positive) == 1:
        return positive[0]
    numeric = [c for c in candidates if pat.is_numeric_dtype(df[c])]
    if len(numeric) == 1:
        return numeric[0]
    for c in candidates:
        if c.lower().endswith("_pred") or c.upper() == "TARGET_PRED":
            return c
    raise PqlGroupByError(
        "This prediction's output cannot be aggregated by a group (it is multi-class or link prediction, which "
        "has no single value to sum/average). Group-by is supported for regression and binary predictions."
    )


def aggregate_prediction_by(
    prediction: Any,
    *,
    table: str,
    pk: str,
    group_by: str,
    connector: SQLDatabase,
    table_names: dict[str, str] | None = None,
) -> Any:
    """Roll a per-entity prediction up to per-group totals — the post-hoc aggregation PQL cannot do itself.

    Joins each scored entity to its ``group_by`` attribute (a read-only lookup on the entity table), then
    groups and aggregates the predicted value: ``total`` (sum, for additive targets like revenue/counts),
    ``average`` (mean, for rates/probabilities) and ``n_entities`` (group size). Returns a small DataFrame
    sorted by total descending. Raises :class:`PqlGroupByError` if ``group_by`` is not a column of the
    entity table or the prediction has no scalar value to aggregate.
    """
    id_col = _entity_id_column(prediction, pk)
    value_col = _prediction_value_column(prediction, id_col=id_col)
    try:
        dim = connector.execute(
            f"SELECT {quote_ident(pk)}, {quote_ident(group_by)} "
            f"FROM {_sql_table(table, table_names)} "
            f"WHERE {quote_ident(pk)} IS NOT NULL",
            **deadline.statement_cap(connector),
        )
    except Exception as exc:  # noqa: BLE001 - turn an opaque warehouse error into an actionable group-by error
        try:
            valid = list(
                connector.execute(
                    f"SELECT * FROM {_sql_table(table, table_names)} LIMIT 1",
                    **deadline.statement_cap(connector),
                ).columns
            )
        except Exception:  # noqa: BLE001 - best-effort column listing for the message
            valid = []
        raise PqlGroupByError(
            f"Cannot group by '{group_by}': it is not a column of '{table}'."
            + (f" Valid columns: {valid}." if valid else "")
        ) from exc

    left = prediction[[id_col, value_col]].copy()
    left["__key"] = left[id_col].astype(str)
    right = dim.copy()
    right["__key"] = right[pk].astype(str)
    merged = left.merge(right[["__key", group_by]], on="__key", how="left")
    grouped = (
        merged.dropna(subset=[group_by])
        .groupby(group_by)[value_col]
        .agg(total="sum", average="mean", n_entities="count")
        .reset_index()
    )
    return grouped.sort_values("total", ascending=False)


# Markers for a transient infra/server hiccup (not a problem with the query). The PQL has already passed
# validate_pql, so retrying the SAME query is right (e.g. the DuckDB mirror "closed pending query result"
# race clears on retry, and KumoRFM 5xx/timeouts are transient).
_TRANSIENT_EXEC_MARKERS = (
    "closed pending query result",
    "internal server error",
    "an unexpected exception occurred",
    "model inference fail",
    "service unavailable",
    "temporarily unavailable",
    "timed out",
    "timeout",
    "connection reset",
    "connection aborted",
    "502",
    "503",
    "504",
    "429",
)

# Markers for a KumoRFM context/GPU-capacity failure (a wide graph like gpu_fleet lands ~27MB of context,
# right at the SDK's 30MB ceiling). The GPU errors (CUDA "illegal memory access" / OOM) are INTERMITTENT —
# the same full-neighbourhood request that fails one moment can succeed on retry — so they are retried at
# FULL accuracy first (see _predict_resilient). The "context size exceeds" rejection is the exception: it is
# DETERMINISTIC (same query -> same oversize context), so it steps straight down to a smaller neighbourhood
# rather than re-hitting the same wall 3 times (see _retry_at_full_neighbourhood). Shrinking the
# neighbourhood is the last resort to salvage *a* prediction when full settings cannot complete.
#
# The SDK's per-table row cap ("... contains 32,000 rows, exceeding the 10,000-row limit",
# kumo_relational_engine.rfm.payload.MAX_TABLE_ROWS) is the same kind of DETERMINISTIC rejection: it is raised
# client-side while serializing the request, before anything is sent, and the row count is a direct
# product of the neighbourhood (FAST samples 1,000 context anchors x 32 first-hop neighbours = 32,000
# rows in one related table), so only a smaller neighbourhood clears it. Without this marker the
# rejection escapes _predict_resilient into the regenerate loop, which burns the whole PQL repair
# budget rewriting a query that was never the problem.
_CONTEXT_CAPACITY_MARKERS = (
    "cuda",
    "illegal memory access",
    "out of memory",
    "context size exceeds",
    "-row limit",
)

# A parse error at PREDICT time is spurious: the query already passed validate_pql (the cheap parse) moments
# earlier, so a parse failure during predict is the KumoRFM server in a degraded state (observed right after a
# transient 5xx, alongside gRPC GOAWAY). Retry the SAME call rather than discard a known-valid query — link
# prediction in particular recovers within a couple of retries once the server settles.
_SPURIOUS_PREDICT_PARSE_MARKERS = (
    "failed to parse query",
    "could not process the text",
)

_EMPTY_CONTEXT_MARKERS = (
    "failed to collect any context examples",
    "too restrictive",
)


def _is_transient_exec_error(message: str) -> bool:
    """True if a predict error is a transient infra/server hiccup."""
    return any(marker in message.lower() for marker in _TRANSIENT_EXEC_MARKERS)


def _is_context_capacity_error(message: str) -> bool:
    """True if a predict error is a KumoRFM context/GPU-capacity failure."""
    return any(marker in message.lower() for marker in _CONTEXT_CAPACITY_MARKERS)


def _is_context_size_limit_error(message: str) -> bool:
    """True for the DETERMINISTIC context-too-big rejections: the total 'context size exceeds the limit'
    and the SDK's per-table '...-row limit'. In both the SDK builds the context, measures it, and rejects it
    for being over a ceiling, so the identical query yields the identical oversize context every time —
    retrying the same neighbourhood cannot help, only a smaller one can."""
    lowered = message.lower()
    return "context size exceeds" in lowered or "-row limit" in lowered


# Markers for a TERMINAL backend failure: the generated *shape* is not serveable for this dataset, so neither
# retrying the same call nor regenerating a similar query will help. Unlike the (intermittent) capacity errors
# above, these are deterministic, so we fail fast with a clear message instead of burning the repair budget
# and the neighbourhood backoff re-hitting the same wall.
#   * "device-side assert" — a deterministic KumoRFM CUDA assertion hit by degenerate parent→immediate-child
#     existence targets (e.g. COUNT(order_lines.*) FOR EACH sales_orders); stepping the neighbourhood down
#     does not help (it is the data/shape, not the context size).
# NOTE: link-prediction's "Unsupported cast from list<item: string> to utf8" is NOT here — it is fixed at the
# source by the LIST_DISTINCT string-dtype compatibility shim in kumo_client, so recommendations now run.
_UNSUPPORTED_SHAPE_MARKERS = ("device-side assert",)


def _is_unsupported_shape_error(message: str) -> bool:
    """True if a predict error is a deterministic, unrecoverable 'this shape is not serveable' failure."""
    return any(marker in message.lower() for marker in _UNSUPPORTED_SHAPE_MARKERS)


def _is_empty_context_error(message: str) -> bool:
    """True if a predict/explain error is an empty entity set (WHERE matched no learnable entity)."""
    return any(marker in message.lower() for marker in _EMPTY_CONTEXT_MARKERS)


def _friendly_empty_context_message() -> str:
    """A user-facing explanation for an empty-entity-set failure, with the concrete next step."""
    return (
        "KumoRFM found no entity matching the prediction's filter, so it could not gather any context "
        "examples. The WHERE clause likely references an id that does not exist (or a placeholder). Pass a "
        "real entity id taken from a prediction ranking or an rfm__sql_query result, not a placeholder."
    )


def _friendly_backend_unavailable_message() -> str:
    """User-facing explanation for a KumoRFM backend failure on a query that is itself valid."""
    return (
        "The KumoRFM prediction service returned an internal error, so the prediction could "
        "not be computed. The query itself was accepted and validated — this is a backend "
        "fault, not a problem with the question. Please retry; if it persists, the KumoRFM "
        "deployment (KUMO_RFM_API_URL) needs attention."
    )


def _is_spurious_predict_parse_error(message: str) -> bool:
    """True if a PREDICT-time parse error is the spurious kind (the query already passed validate_pql)."""
    return any(marker in message.lower() for marker in _SPURIOUS_PREDICT_PARSE_MARKERS)


def _friendly_unsupported_message(pql: str, raw_error: str) -> str:
    """A user-facing explanation (no raw backend stack text) for a terminal unsupported-shape failure, with a
    concrete next step the agent can take."""
    return (
        "KumoRFM could not compute this prediction shape for this dataset — the parent→child relationship "
        "is not learnable as a generic existence/count prediction. Predict a specific outcome instead "
        "(e.g. a late/slip status with a WHERE filter on the event table), or use rfm__sql_query for a "
        "historical count."
    )


def _is_retryable_exec_error(message: str) -> bool:
    """True if a predict error is worth retrying the SAME call: transient infra hiccups, the (intermittent)
    capacity errors, AND a spurious post-validate parse error (server degradation). Retrying capacity errors at
    the FULL neighbourhood is what preserves accuracy — we never reduce the model's context unless full settings
    persistently fail. A terminal unsupported-shape error is never retried (it is deterministic), even if it
    mentions CUDA."""
    if _is_unsupported_shape_error(message):
        return False
    return (
        _is_transient_exec_error(message)
        or _is_context_capacity_error(message)
        or _is_spurious_predict_parse_error(message)
    )


def _retry_at_full_neighbourhood(message: str) -> bool:
    """Which errors to retry at the FULL neighbourhood before stepping down. Same as the general retry rule
    but EXCLUDES the deterministic context-size-limit rejection: retrying the identical query at the same
    neighbourhood just re-hits the same oversize context, so step straight down to a smaller one. Transient
    infra/GPU (CUDA/OOM) and spurious post-validate parse errors are still retried at full to keep accuracy."""
    return _is_retryable_exec_error(message) and not _is_context_size_limit_error(
        message
    )


_REFLECTION_FUNCTION_NAME = "__reflection__"


def _emit_retry_note(text: str) -> None:
    """Surface a tool-internal retry as a collapsible trace note on the running predict node, via NAT's
    intermediate-step pipeline, so the UI shows that an attempt failed and is being retried rather than an
    endless spinner. No-op without an active NAT context (CLI / tests); never raises into the predict path."""
    try:
        import uuid

        from nat.builder.context import Context
        from nat.data_models.intermediate_step import IntermediateStepPayload
        from nat.data_models.intermediate_step import IntermediateStepType
        from nat.data_models.intermediate_step import StreamEventData

        manager = getattr(Context.get(), "intermediate_step_manager", None)
        if manager is None:
            return
        step_id = str(uuid.uuid4())
        # Unique step name so each note stays its own trace step (folded under the running predict),
        # matching the side-channel note convention instead of merging into one.
        name = f"{_REFLECTION_FUNCTION_NAME}:{step_id[:8]}"
        manager.push_intermediate_step(
            IntermediateStepPayload(
                UUID=step_id,
                event_type=IntermediateStepType.FUNCTION_START,
                name=name,
                data=StreamEventData(input=name),
            )
        )
        manager.push_intermediate_step(
            IntermediateStepPayload(
                UUID=step_id,
                event_type=IntermediateStepType.FUNCTION_END,
                name=name,
                data=StreamEventData(input=name, output=text),
            )
        )
    except Exception:  # noqa: BLE001
        logger.debug("retry trace note failed", exc_info=True)


def _predict_with_retry(
    call: Callable[[], Any],
    *,
    retries: int,
    backoff: float = 1.5,
    retryable: Callable[[str], bool] = _is_retryable_exec_error,
) -> Any:
    """Run *call* (a no-arg predict), retrying the SAME query while *retryable* matches the error.

    Used only after ``validate_pql`` has passed, so a failure here is an execution error — a transient or
    intermittent-capacity one is retried as-is rather than discarding a valid query. ``retryable`` selects
    which errors to retry (default: transient + capacity); callers that want to react to capacity errors
    differently (e.g. explain, which steps down hops) pass a narrower predicate.

    Raises :class:`~auto_ontology.infra.deadline.DeadlineExceeded` instead of starting a wait that would
    outlast the question's deadline. A capacity error is re-raised even then: the caller answers it with a
    smaller neighbourhood, which needs no wait.
    """
    last_exc: Exception | None = None
    for i in range(retries + 1):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - classified by message; re-raised below
            last_exc = exc
            if i == retries or not retryable(str(exc)):
                raise
            wait = backoff * (i + 1)
            if not deadline.fits(wait):
                if _is_context_capacity_error(str(exc)):
                    raise
                raise deadline.DeadlineExceeded(
                    f"The prediction needs a retry that would outlast the question's deadline: {exc}"
                ) from exc
            logger.info(
                "Predict error (retry %d/%d, same query): %s",
                i + 1,
                retries,
                str(exc)[:160],
            )
            if i == 0:
                _emit_retry_note(
                    "A prediction attempt failed (transient model or capacity error). Retrying."
                )
            time.sleep(wait)
    raise last_exc  # pragma: no cover - loop always returns or raises


# How hard to retry at the FULL (accuracy-preserving) neighbourhood before stepping down. One retry rides
# through a single transient KumoRFM hiccup (a 5xx is often followed by a spurious parse error before it
# settles); beyond that, dropping to a smaller context escapes a persistent GPU/capacity fault faster than
# repeating the same heavy request. Tier 1 is therefore 2 attempts.
_FULL_NEIGHBORHOOD_RETRIES = 1

# Entity ceiling for a grouped prediction: high enough to score whole dimension populations (customers,
# products, suppliers) so per-group totals are complete, but bounded so a grouping over a huge event entity
# (e.g. every sales_order) can't explode — past this the totals are flagged partial.
_GROUP_BY_MAX_ENTITIES = 10_000

_PREDICT_BATCH_SIZE = 1000

# Last-resort fallbacks if the full neighbourhood persistently hits a capacity error. None = the SDK default
# for the run mode (full accuracy). The fallbacks step DOWN gradually (the SDK FAST default is [32, 32]) so
# we keep as much of the model's receptive field as possible while still fitting under the GPU ceiling; the
# final [8, 8] (~1-2MB context) is the smallest field worth salvaging a result with when larger ones fault.
_CONTEXT_BACKOFF_NEIGHBORS: tuple[list[int] | None, ...] = (
    None,
    [24, 24],
    [16, 16],
    [8, 8],
)


class _NeighbourhoodMemo:
    """Remembers ladder rungs already proven too big for the graph in THIS run.

    The SDK's size rejections (total context size and the per-table row cap) are
    DETERMINISTIC given the graph and the neighbourhood, and the row count is driven by
    anchors x neighbours rather than by the query text — so a rung that overflowed on one
    PQL attempt overflows on the next one too. Without this memo every regenerate attempt
    re-walks the ladder from full and re-pays the identical rejected serializations
    (observed: 3 wasted rejections per attempt across 5 attempts on a 3.7M-row table).

    Only the deterministic size errors raise the floor. Intermittent CUDA/OOM faults must
    NOT — the same full-neighbourhood request often succeeds on retry, and the design is
    accuracy-first, so those keep starting from the top.
    """

    __slots__ = ("floor",)

    def __init__(self) -> None:
        self.floor = 0

    def note_too_big(self, index: int) -> None:
        self.floor = max(self.floor, index + 1)


def _predict_resilient(
    predict_fn: Callable[[list[int] | None], Any],
    *,
    device_assert_terminal: bool = True,
    memo: "_NeighbourhoodMemo | None" = None,
) -> Any:
    """Run ``predict_fn(num_neighbors)`` accuracy-first.

    Predict at the FULL neighbourhood and retry it hard on intermittent infra/GPU errors — the same
    full-accuracy request usually succeeds on retry, so we never silently trade accuracy for a smaller
    context. ONLY if the full neighbourhood keeps hitting a context/GPU-capacity error after those retries
    do we step down to a smaller neighbourhood, purely to salvage *a* correct prediction rather than fail.
    Non-capacity errors propagate (to the regenerate loop).

    A CUDA ``device-side assert`` is deterministic ONLY for the degenerate existence-count shape
    (``device_assert_terminal=True`` → propagate immediately); for any other shape it is an INTERMITTENT
    fault (large-batch predicts hit it ~1-in-5), so it is retried and stepped down like a capacity error.
    """

    def _retryable(message: str) -> bool:
        if _is_unsupported_shape_error(message):
            return not device_assert_terminal
        return _retry_at_full_neighbourhood(message)

    last_exc: Exception | None = None
    # Skip rungs a previous attempt in this run already proved too big (see _NeighbourhoodMemo).
    # Never skip the whole ladder: the last rung is always tried, so a wrong memo costs accuracy
    # rather than the result.
    start = min(memo.floor, len(_CONTEXT_BACKOFF_NEIGHBORS) - 1) if memo else 0
    if start:
        logger.info(
            "Starting at neighbourhood %s — larger ones already overflowed this run.",
            _CONTEXT_BACKOFF_NEIGHBORS[start],
        )
    for index in range(start, len(_CONTEXT_BACKOFF_NEIGHBORS)):
        num_neighbors = _CONTEXT_BACKOFF_NEIGHBORS[index]
        # Retry hard at the FIRST rung actually used, not merely at the full one: when the memo
        # starts the ladder lower, that rung is now the accuracy-preserving choice and deserves
        # the same protection against a single transient hiccup.
        retries = _FULL_NEIGHBORHOOD_RETRIES if index == start else 0
        try:
            return _predict_with_retry(
                lambda nn=num_neighbors: predict_fn(nn),
                retries=retries,
                retryable=_retryable,
            )
        except Exception as exc:  # noqa: BLE001 - classified by message; re-raised below
            last_exc = exc
            assert_err = _is_unsupported_shape_error(str(exc))
            if assert_err and device_assert_terminal:
                raise
            if not (assert_err or _is_context_capacity_error(str(exc))):
                raise
            if memo is not None and _is_context_size_limit_error(str(exc)):
                memo.note_too_big(index)
            if num_neighbors is None:
                logger.warning(
                    "Full neighbourhood hit a KumoRFM capacity/assert error; falling back to a smaller "
                    "neighbourhood to salvage a prediction (reduced context). Error: %s",
                    str(exc)[:160],
                )
                _emit_retry_note(
                    "The prediction kept failing at full context. Retrying with a smaller context window to "
                    "recover a result."
                )
            else:
                logger.info(
                    "Capacity/assert error at neighbourhood %s; shrinking further.",
                    num_neighbors,
                )
                _emit_retry_note(
                    f"Still over capacity at neighbourhood {num_neighbors}. Shrinking the context further and retrying."
                )
    raise last_exc  # pragma: no cover - loop always returns or raises


def _predict_in_batches(
    indices: list[Any] | None,
    predict_call: Callable[[list[Any] | None, list[int] | None], Any],
    *,
    device_assert_terminal: bool = True,
    memo: "_NeighbourhoodMemo | None" = None,
) -> Any:
    """Run the resilient predict over ``indices`` in ordered chunks of at most ``_PREDICT_BATCH_SIZE``.

    The KumoRFM server raises a CUDA device-side assert on a single very large per-entity batch, so a
    whole-population prediction (thousands of entities) is split into chunks that each stay under the
    server's ceiling and the per-chunk frames are concatenated. A small scope (or ``None`` for a single
    entity / the SDK default) runs in one call. Each chunk goes through :func:`_predict_resilient`
    independently; since each entity's prediction depends only on its own subgraph, the concatenated result
    is equivalent to scoring the whole scope at once.
    """
    if not indices or len(indices) <= _PREDICT_BATCH_SIZE:
        return _predict_resilient(
            lambda nn: predict_call(indices, nn),
            device_assert_terminal=device_assert_terminal,
            memo=memo,
        )
    import pandas as pd

    frames = []
    for start in range(0, len(indices), _PREDICT_BATCH_SIZE):
        chunk = indices[start : start + _PREDICT_BATCH_SIZE]
        frames.append(
            _predict_resilient(
                lambda nn, c=chunk: predict_call(c, nn),
                device_assert_terminal=device_assert_terminal,
                memo=memo,
            )
        )
    return pd.concat(frames, ignore_index=True)


_EXPLAIN_BACKOFF_NEIGHBORS: tuple[list[int] | None, ...] = (None, [16], [8])


def _explain_resilient(explain_fn: Callable[[list[int] | None], Any]) -> Any:
    """Run ``explain_fn(num_neighbors)`` for one entity, accuracy-first: retry hard at the FULL neighbourhood
    before stepping the depth DOWN to salvage the call.

    Stepping down is not free for an explanation the way it is for a plain prediction: a shallow neighbourhood
    starves the gradient attribution and the per-cell scores collapse to zero, so the "top drivers" — the
    whole point of explain — silently vanish. KumoRFM's intermittent CUDA ``device-side assert`` fires in
    bursts (the same query that fails one moment succeeds the next), so we ride those out at full depth
    (``_FULL_NEIGHBORHOOD_RETRIES``) and only shrink as a last resort. First success wins; an empty entity set
    (bad/placeholder id) is terminal — a shallower neighbourhood cannot populate an empty filter.
    """
    last_exc: Exception | None = None
    for num_neighbors in _EXPLAIN_BACKOFF_NEIGHBORS:
        retries = _FULL_NEIGHBORHOOD_RETRIES if num_neighbors is None else 1
        try:
            return _predict_with_retry(
                lambda nn=num_neighbors: explain_fn(nn),
                retries=retries,
                retryable=_is_transient_exec_error,
            )
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if _is_empty_context_error(str(exc)):
                logger.info(
                    "Explain hit an empty entity set (bad/placeholder id); not stepping the "
                    "neighbourhood down (it cannot help an empty filter)."
                )
                raise
            logger.info(
                "Explain failed at neighbourhood %s (%s); trying a shallower one.",
                num_neighbors or "default",
                str(exc)[:140],
            )
    raise last_exc  # pragma: no cover


def extract_pql(text: str) -> str:
    """Pull a PQL statement from a model response.

    An unfenced response must put ``PREDICT`` at the start of a line. This
    avoids treating prose such as "we need to predict ..." as executable PQL.
    PQL is a single statement, so only that line is accepted when no explicit
    fence/tag bounds it.
    """
    match = _PQL_FENCE.search(text)
    if match and match.group(1).strip():
        candidate = match.group(1)
        bounded = True
    else:
        tag = re.search(r"\[PQL\](.*?)\[/PQL\]", text, re.DOTALL | re.IGNORECASE)
        candidate = tag.group(1) if tag else text
        bounded = tag is not None
    start = _PREDICT_LINE_START.search(candidate)
    if start is None:
        return ""
    pql = candidate[start.start() :]
    if not bounded:
        pql = pql.splitlines()[0]
    return pql.strip().rstrip(";").strip()


def canonicalize_pql_identifiers(pql: str, graph_ddl: str) -> str:
    """Match qualified PQL identifiers to the graph's exact casing.

    Snowflake commonly reports uppercase identifiers while PostgreSQL and
    Databricks commonly report lowercase identifiers. KumoRFM's parser is
    case-sensitive, so generated identifiers are rewritten using graph metadata
    instead of connector-specific assumptions.
    """
    tables: dict[str, tuple[str, dict[str, str]]] = {}
    for match in _GRAPH_TABLE_LINE.finditer(graph_ddl):
        table = unquote_name(match.group("table"))
        columns: dict[str, str] = {}
        for definition in match.group("columns").split(","):
            parts = definition.strip().rsplit(maxsplit=1)
            if parts:
                # The DDL quotes a name PQL cannot spell bare, and the lookup is by
                # the name itself: keyed with the backticks still on, a quoted column
                # would never match and would keep whatever casing the model guessed.
                column = unquote_name(parts[0])
                columns[column.casefold()] = column
        tables[table.casefold()] = (table, columns)

    def replace(match: re.Match[str]) -> str:
        entry = tables.get(unquote_name(match.group("table")).casefold())
        if entry is None:
            return match.group(0)
        table, columns = entry
        raw_column = unquote_name(match.group("column"))
        column = columns.get(raw_column.casefold(), raw_column)
        return f"{quote_name(table)}.{quote_name(column)}"

    return _QUALIFIED_IDENTIFIER.sub(replace, pql)


def extract_entity_sql(text: str) -> str | None:
    """Pull the optional entity-selection SQL (a ```sql block that is not the ```pql block)."""
    for match in _GENERIC_FENCE.finditer(text):
        block = match.group(1).strip()
        if (
            block
            and "PREDICT" not in block.upper()
            and re.match(r"(?is)^\s*(WITH|SELECT)\b", block)
        ):
            return block.rstrip(";").strip()
    return None


def parse_entity(pql: str) -> tuple[str, str] | None:
    """Parse the entity from population and single-entity PQL ``FOR`` clauses."""
    match = _FOR_ENTITY.search(pql)
    if match is None:
        return None
    return (unquote_name(match.group("table")), unquote_name(match.group("pk")))


def _metric_stem(column: str) -> str:
    """Return the business-metric stem from a numeric column name."""
    return _METRIC_SUFFIX.sub("", column.lower())


def _explicit_change_candidate(
    table: str,
    column: str,
    *,
    col_stypes: dict[str, dict[str, str]] | None,
    schema_text: str = "",
) -> str | None:
    """Find a same-table explicit change/delta target for a level metric column.

    This is intentionally schema-driven and domain-agnostic: for a question about gains/losses/change, if
    the model picked ``revenue_usd`` and the same table exposes ``revenue_qoq_change_usd``, the latter is the
    target. Columns already containing a change marker are left alone.
    """
    if _CHANGE_COL_MARKER.search(column):
        return None
    table_cols: dict[str, str] = {}
    if col_stypes:
        for t_name, cols in col_stypes.items():
            if t_name.lower() == table.lower():
                table_cols = {c.lower(): c for c in cols}
                break
    if schema_text:
        table_col_pattern = re.compile(
            rf"\b{re.escape(table)}\.([A-Za-z_]\w*)\b", re.IGNORECASE
        )
        for match in table_col_pattern.finditer(schema_text):
            table_cols.setdefault(match.group(1).lower(), match.group(1))
        block_pattern = re.compile(
            rf"\b{re.escape(table)}\b\s*\((.*?)\)", re.IGNORECASE | re.DOTALL
        )
        for match in block_pattern.finditer(schema_text):
            for name in re.findall(r"\b[A-Za-z_]\w*\b", match.group(1)):
                if name.upper() not in {
                    "CREATE",
                    "TABLE",
                    "PRIMARY",
                    "KEY",
                    "FOREIGN",
                    "REFERENCES",
                }:
                    table_cols.setdefault(name.lower(), name)
    if not table_cols:
        return None
    stem = _metric_stem(column)
    candidates = [
        original
        for lowered, original in table_cols.items()
        if _CHANGE_COL_MARKER.search(lowered)
        and (lowered.startswith(stem + "_") or stem in lowered.split("_"))
    ]
    if not candidates:
        return None
    original_lower = column.lower()

    def score(name: str) -> tuple[int, int, int, int]:
        lowered = name.lower()
        return (
            1 if "qoq" in lowered else 0,
            1 if original_lower.endswith("_usd") and lowered.endswith("_usd") else 0,
            1 if "pct" not in lowered and "percent" not in lowered else 0,
            -len(lowered),
        )

    return max(candidates, key=score)


def prefer_explicit_change_targets(
    pql: str,
    question: str,
    *,
    col_stypes: dict[str, dict[str, str]] | None = None,
    schema_text: str = "",
) -> str:
    """Rewrite level targets to explicit change targets for gain/loss/change questions when available."""
    if not _CHANGE_INTENT.search(question or ""):
        return pql

    def repl(match: re.Match[str]) -> str:
        agg, table, column, start, end, unit = match.groups()
        replacement = _explicit_change_candidate(
            unquote_name(table),
            unquote_name(column),
            col_stypes=col_stypes,
            schema_text=schema_text,
        )
        if not replacement:
            return match.group(0)
        return f"{agg}({table}.{quote_name(replacement)}, {start}, {end}, {unit})"

    return _WINDOWED_AGG_TARGET.sub(repl, pql)


def _count_entities(connector: SQLDatabase, source: str, pk: str) -> int:
    """How many entities the question covers, when a LIMIT query cannot say.

    A count that fails is reported as the cap itself rather than as zero: an
    unknown population must not read as a small one, since that is what would
    let an answer over a slice be presented as an answer over everything.
    """
    try:
        df = connector.execute(
            f"SELECT COUNT(DISTINCT {quote_ident(pk)}) FROM {source} "
            f"WHERE {quote_ident(pk)} IS NOT NULL",
            **deadline.statement_cap(connector),
        )
        return int(df.iloc[0, 0]) if not df.empty else 0
    except Exception:
        logger.info("Could not count the entities in %s.", source, exc_info=True)
        return _UNCOUNTED_POPULATION


_UNCOUNTED_POPULATION = 1 << 62


def _run_entity_sql(connector: SQLDatabase, sql: str) -> pd.DataFrame:
    """Run the planner's entity-selection SQL the way chat runs agent SQL.

    The model writes it, so it gets the same gate as the ReAct agent's SQL: one
    side-effect-free read (``WITH u AS (UPDATE … RETURNING id) SELECT id FROM u``
    is a SELECT at the root), then a read-only transaction under the chat
    statement timeout where the connector supports them.

    Raises:
        ValueError: *sql* is not a single side-effect-free read; the message
            says why, so the PQL repair loop can show the model.
    """
    from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql
    from auto_ontology.retrieval.text_to_sql.react.run_sql import check_read_query

    problems = check_read_query(sql, getattr(connector, "dialect", None)).problems
    if problems:
        raise ValueError("Entity-selection SQL was not run: " + "; ".join(problems))
    return execute_chat_sql(connector, sql, kind="KumoRFM entity SQL")


def _resolve_indices(
    pql: str,
    entity_sql: str | None,
    connector: SQLDatabase,
    max_entities: int,
    table_names: dict[str, str] | None = None,
    available_entity_ids: dict[str, list[Any]] | None = None,
) -> tuple[list[Any], int]:
    """Resolve entity IDs, and how many the question really covers.

    An explicit entity-selection query is still executed against the source,
    then intersected with graph IDs. Without a filter, graph IDs are used
    directly instead of issuing a second nondeterministic ``LIMIT`` query whose
    rows may differ from the graph sample.

    The second return value is the size of the population BEFORE any cap, which
    is what tells an answer over a slice apart from an answer over everything.
    Where the only way to learn it is a ``LIMIT`` query that cannot report what
    it left behind, one count is asked for; a count is cheap next to scoring
    every row it counted.
    """
    entity = parse_entity(pql)
    available = (
        available_entity_ids.get(entity[0].casefold())
        if available_entity_ids and entity
        else None
    )
    if entity_sql:
        df = _run_entity_sql(connector, _qualify_from_clauses(entity_sql, table_names))
        ids = df.iloc[:, 0].dropna().tolist() if not df.empty else []
        if available is not None:
            allowed = set(available)
            ids = [value for value in ids if value in allowed]
    elif available is not None:
        ids = available
    else:
        if entity is None:
            return [], 0
        table, pk = entity
        source = _sql_table(table, table_names)
        df = connector.execute(
            f"SELECT DISTINCT {quote_ident(pk)} FROM {source} "
            f"WHERE {quote_ident(pk)} IS NOT NULL LIMIT {int(max_entities)}",
            **deadline.statement_cap(connector),
        )
        ids = df.iloc[:, 0].dropna().tolist() if not df.empty else []
        if len(ids) >= max_entities:
            population = _count_entities(connector, source, pk)
            if population > max_entities:
                logger.info("Capping entities from %d to %d.", population, max_entities)
            return ids[:max_entities], population
        return ids, len(ids)
    population = len(ids)
    if population > max_entities:
        logger.info("Capping entities from %d to %d.", population, max_entities)
        ids = ids[:max_entities]
    return ids, population


def _persist_full_prediction(
    prediction: Any,
    *,
    pql: str,
    mirror_path: str,
    table: str,
    lock: Any,
    result: PqlGenerationResult,
) -> None:
    """Write the FULL per-entity prediction to a mirror scratch table for SQL comparison.

    Renames KumoRFM's ``ENTITY`` column to the entity primary key so a follow-up
    ``rfm__sql_query`` can JOIN the scratch table to source tables naturally.
    Best-effort: a persistence failure never fails an otherwise-good prediction.
    """
    from kumo_rfm.predict_store import persist_prediction

    try:
        entity = parse_entity(pql)
        pk = entity[1] if entity else None
        id_col = _entity_id_column(prediction, pk or "")
        frame = prediction
        if pk and id_col != pk:
            frame = prediction.rename(columns={id_col: pk})
        persist_prediction(mirror_path, table, frame, lock=lock)
        result.prediction_table = table
        result.prediction_table_columns = list(frame.columns)
    except Exception:  # noqa: BLE001 - persistence is an enhancement, never a hard dependency
        logger.warning(
            "Failed to persist prediction to scratch table %s", table, exc_info=True
        )


_ANCHOR_TABLE_RE = re.compile(
    rf"(?:SUM|COUNT|AVG|MIN|MAX|FIRST|LAST|LIST_DISTINCT)\s*\(\s*({_IDENT})\.",
    re.IGNORECASE,
)
_ANCHOR_WINDOW_RE = re.compile(
    r",\s*\d+\s*,\s*(\d+)\s*,\s*(day|days|week|weeks|month|months|year|years)\s*\)",
    re.IGNORECASE,
)
_ANCHOR_UNIT_DAYS = {
    "day": 1,
    "days": 1,
    "week": 7,
    "weeks": 7,
    "month": 30,
    "months": 30,
    "year": 365,
    "years": 365,
}


def _forecast_anchor(
    pql: str,
    connector: SQLDatabase,
    time_columns: dict[str, str | None] | None,
    *,
    now: Any = None,
    table_names: dict[str, str] | None = None,
) -> Any:
    """Anchor a forward prediction at *now* (a true "forecast from today"), capped so the
    ``[anchor, anchor + horizon]`` window never runs past the data.

    KumoRFM derives its default anchor from the data's MAX timestamp. On a dataset whose data extends past
    today that makes it forecast a window with no in-context future and return degenerate (collapsed or
    wildly over-extrapolated) predictions. Anchoring at *now* lands the window inside real data; the cap
    keeps it valid even when *now* is already at/after the data's edge. Returns a ``pd.Timestamp`` for
    ``anchor_time``, or ``None`` to let the SDK derive it (non-temporal query / unknown horizon / no time
    column / lookup failure)."""
    if not time_columns:
        return None
    tm = _ANCHOR_TABLE_RE.search(pql or "")
    wm = _ANCHOR_WINDOW_RE.search(pql or "")
    if not tm or not wm:
        return None
    anchor_table = unquote_name(tm.group(1))
    time_col = time_columns.get(anchor_table)
    if not time_col:
        return None
    horizon_days = int(wm.group(1)) * _ANCHOR_UNIT_DAYS[wm.group(2).lower()]
    try:
        import pandas as pd

        df = connector.execute(
            f"SELECT MAX({quote_ident(time_col)}) AS m "
            f"FROM {_sql_table(anchor_table, table_names)}",
            **deadline.statement_cap(connector),
        )
        data_max = (
            pd.Timestamp(df.iloc[0, 0])
            if (not df.empty and df.iloc[0, 0] is not None)
            else None
        )
    except Exception:  # noqa: BLE001 - anchor is best-effort; fall back to the SDK default
        return None
    if data_max is None:
        return None
    safe = data_max - pd.Timedelta(days=horizon_days + 7)
    now_ts = (
        pd.Timestamp(now)
        if now is not None
        else pd.Timestamp(pd.Timestamp.today().date())
    )
    return min(now_ts, safe)


class PqlOriginError(ValueError):
    """The requested prediction origin cannot be used or verified."""


def _anchor_options(
    pql: str,
    connector: SQLDatabase,
    time_columns: dict[str, str | None] | None,
    table_names: dict[str, str] | None,
    validated_pql: Any,
    anchor_time: pd.Timestamp | None,
    context_anchor_time: pd.Timestamp | None,
) -> dict[str, pd.Timestamp]:
    if anchor_time is None:
        if context_anchor_time is not None:
            raise PqlOriginError(
                "Specify a forecast origin alongside the context cutoff."
            )
        default = _forecast_anchor(
            pql, connector, time_columns, table_names=table_names
        )
        return {"anchor_time": default} if default is not None else {}
    if not time_columns or not any(time_columns.values()):
        raise PqlOriginError(
            "The requested forecast origin requires timestamped graph data."
        )
    options = {"anchor_time": anchor_time}
    if context_anchor_time is None:
        return options
    if context_anchor_time > anchor_time:
        raise PqlOriginError(
            "The context cutoff cannot be later than the forecast origin."
        )
    # The SDK only warns if context labels would use data past the prediction origin.
    # Use its parsed calendar offset, not the undated heuristic's approximate day count.
    window = validated_pql.target_ast.date_offset_range
    if (
        window is not None
        and context_anchor_time + window.end_date_offset > anchor_time
    ):
        raise PqlOriginError(
            "The context cutoff plus the PQL target window ends after the forecast "
            "origin. Choose an earlier context cutoff."
        )
    options["context_anchor_time"] = context_anchor_time
    return options


def _verify_origin(prediction: Any, requested: pd.Timestamp | None) -> None:
    if requested is None:
        return
    if not isinstance(prediction, pd.DataFrame) or prediction.empty:
        raise PqlOriginError(
            "Kumo returned no rows to verify the requested forecast origin."
        )
    # The SDK correlates response rows with the anchor timestamps of the generated
    # prediction instances. This checks that lineage, not a separate server echo.
    column = next(
        (
            name
            for name in prediction.columns
            if str(name).casefold() == "anchor_timestamp"
        ),
        None,
    )
    if (
        column is None
        or not pd.to_datetime(
            prediction[column], utc=True, errors="coerce", format="mixed"
        )
        .eq(pd.to_datetime(requested, utc=True))
        .all()
    ):
        raise PqlOriginError(
            "Kumo did not return the requested forecast origin on every row."
        )


_STALE_ANCHOR_DAYS = 31


def _join_notes(*notes: str | None) -> str | None:
    """Keep every note a run has to make, rather than the last one written."""
    kept = [note for note in notes if note]
    return "\n\n".join(kept) if kept else None


def _stale_anchor_note(anchor: Any, *, now: Any = None) -> str | None:
    """Say when a forward prediction is not anchored anywhere near today.

    KumoRFM anchors within the data, so a warehouse that stopped being loaded
    pulls the window back to where the data ends. The prediction is still the
    best one the data supports, but it answers "the next 30 days" as they looked
    from that date, and a reader who is not told reads it as the next 30 days
    from now.
    """
    if anchor is None:
        return None
    import pandas as pd

    anchored = pd.Timestamp(anchor)
    today = (
        pd.Timestamp(now)
        if now is not None
        else pd.Timestamp(pd.Timestamp.today().date())
    )
    behind = (today - anchored).days
    if behind <= _STALE_ANCHOR_DAYS:
        return None
    return (
        f"This prediction is anchored at {anchored.date()}, {behind:,} days ago, "
        f"because that is as far as the data reaches. It is a forecast from that "
        f"date, not from today."
    )


def _resolve_single_index(
    pql: str,
    entity: str | None,
    connector: SQLDatabase,
    table_names: dict[str, str] | None = None,
    available_entity_ids: dict[str, list[Any]] | None = None,
) -> list[Any]:
    """Resolve one entity-id (the PK value to explain) to its correctly-typed value via the read-only guard.

    Matches on the string form of the PK so a user-supplied id (always a string) finds an int/str key alike.
    """
    parsed = parse_entity(pql)
    if parsed is None or entity is None:
        return []
    table, pk = parsed
    if available_entity_ids:
        for value in available_entity_ids.get(table.casefold(), []):
            if str(value) == str(entity):
                return [value]
        return []
    safe = str(entity).replace("'", "''")
    string_type = "VARCHAR"
    df = connector.execute(
        f"SELECT {quote_ident(pk)} FROM {_sql_table(table, table_names)} "
        f"WHERE CAST({quote_ident(pk)} AS {string_type}) = '{safe}' LIMIT 1",
        **deadline.statement_cap(connector),
    )
    return df.iloc[:, 0].tolist() if not df.empty else []


def _scope_explain_entity(pql: str, entity: str) -> str:
    """Make an explanation PQL visibly target the exact entity passed to the tool.

    The SDK still receives the warehouse-resolved, correctly typed value through ``indices``. Keeping the
    same scope in the PQL is important for trace accuracy and prevents a model-produced example id from
    describing a different entity than the one actually explained.
    """
    match = _FOR_ENTITY.search(pql)
    if match is None:
        return pql

    table, pk = match.group("table"), match.group("pk")
    tail = pql[match.end() :]
    ident = rf"{re.escape(table)}\s*\.\s*{re.escape(pk)}"
    value = r"(?:'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|[^\s]+)"

    # Discard a stale single-entity value or the legacy FOR EACH ... WHERE pk=value form before applying
    # the authoritative entity supplied by the tool call.
    if match.group("each"):
        tail = re.sub(
            rf"^\s+WHERE\s+{ident}\s*=\s*{value}(?=\s*(?:ASSUMING|$))",
            "",
            tail,
            flags=re.IGNORECASE,
        )
    else:
        tail = re.sub(rf"^\s*=\s*{value}", "", tail, count=1, flags=re.IGNORECASE)

    safe = str(entity).replace("'", "''")
    return f"{pql[: match.start()]}FOR {table}.{pk}='{safe}'{tail}"


_GENERIC_ENTITY_FILTER_RE = re.compile(
    rf"(?P<head>\bFOR\s+EACH\s+(?P<table>{_IDENT})\.(?P<pk>{_IDENT}))"
    rf"\s+WHERE\s+(?P=table)\.(?P<column>{_IDENT})\s*=\s*'(?P<value>[^']+)'"
    r"(?P<tail>\s*(?:ASSUMING\b.*)?$)",
    re.IGNORECASE,
)
_GENERIC_ENTITY_TYPE_COLUMNS = {"customer_type", "account_type", "entity_type", "type"}
_GLOSSARY_ENTRY_RE = re.compile(r"^-\s+(?P<name>[^:\n]+):(?P<description>.*)$")


def _glossary_entries(organization: str) -> list[tuple[str, str]]:
    """``(name, description)`` pairs from the ``GLOSSARY`` section of *organization*.

    The section is rendered as one ``- name: description`` line per entry.
    """
    entries: list[tuple[str, str]] = []
    in_glossary = False
    for line in organization.splitlines():
        stripped = line.strip()
        if stripped == "GLOSSARY":
            in_glossary = True
        elif in_glossary and (entry := _GLOSSARY_ENTRY_RE.match(stripped)):
            entries.append((entry["name"].strip(), entry["description"].strip()))
        elif in_glossary and not stripped and entries:
            in_glossary = False
    return entries


def _glossary_scopes_filter(
    question_l: str, column: str, value_l: str, organization: str
) -> bool:
    """Whether a glossary term the question uses is defined by this column or value."""
    for name, description in _glossary_entries(organization):
        description_l = description.lower()
        if (column in description_l or value_l in description_l) and re.search(
            rf"(?<!\w){re.escape(name.lower())}(?!\w)", question_l
        ):
            return True
    return False


def _strip_unasked_generic_entity_filter(
    pql: str, question: str, organization: str = ""
) -> str:
    """Remove inferred entity-type filters when the user asked for the whole population.

    LLM repair sometimes turns generic words like "accounts" into a type filter, e.g.
    ``customers.customer_type = 'enterprise'``. That silently narrows top-N predictions. Keep explicit
    user scopes: if the column or value is named in the question, or a glossary term in *organization*
    that the question uses is defined by it, leave the filter intact. A glossary that merely mentions
    the column does not count: that would keep the filter for every question.
    """
    match = _GENERIC_ENTITY_FILTER_RE.search(pql)
    if not match:
        return pql
    column = match.group("column").lower()
    if column not in _GENERIC_ENTITY_TYPE_COLUMNS:
        return pql
    question_l = (question or "").lower()
    value_l = match.group("value").lower()
    if column in question_l or value_l in question_l:
        return pql
    if _glossary_scopes_filter(question_l, column, value_l, organization):
        return pql
    return (
        pql[: match.start()]
        + match.group("head")
        + match.group("tail")
        + pql[match.end() :]
    )


def predict_all(
    pql: str,
    *,
    kumo_model: PqlValidatorModel,
    connector: SQLDatabase,
    entity_sql: str | None = None,
    max_entities: int = 2000,
    time_columns: dict[str, str | None] | None = None,
    table_names: dict[str, str] | None = None,
    anchor_time: pd.Timestamp | None = None,
    context_anchor_time: pd.Timestamp | None = None,
) -> Any:
    """Run a pre-built, known-good PQL over the full entity scope and return the COMPLETE prediction frame.

    Unlike :func:`generate_pql`, this takes an explicit PQL (no LLM generation) and does not truncate to a
    preview — callers that must compare or rank *every* scored entity (e.g. a population-wide forecast vs a
    baseline) need all rows. Resolves the entity scope (explicit ``entity_sql`` or the PQL's own WHERE) and
    runs the same accuracy-first resilient predict path as :func:`generate_pql`.
    """
    scope = entity_sql if entity_sql is not None else extract_entity_sql(pql)
    indices, population = _resolve_indices(
        pql, scope, connector, max_entities, table_names
    )
    if population > max_entities:
        raise PqlPopulationTooLargeError(
            _population_refusal(pql, population, max_entities)
        )
    validated_pql = kumo_model.validate_pql(pql) if anchor_time is not None else None
    anchors = _anchor_options(
        pql,
        connector,
        time_columns,
        table_names,
        validated_pql,
        anchor_time,
        context_anchor_time,
    )

    def _predict_call(idx: list[Any] | None, num_neighbors: list[int] | None) -> Any:
        kw: dict[str, Any] = dict(anchors)
        if num_neighbors is not None:
            kw["num_neighbors"] = num_neighbors
        prediction = kumo_model.predict(pql, indices=idx or None, **kw)
        _verify_origin(prediction, anchor_time)
        return prediction

    raw = _predict_in_batches(
        indices, _predict_call, device_assert_terminal=_is_existence_count_pql(pql)
    )
    return _rank_prediction(raw)


def generate_pql(
    question: str,
    *,
    llm: BaseChatModel,
    kumo_model: PqlValidatorModel,
    connector: SQLDatabase,
    graph_ddl: str,
    graph_edges: list[tuple[str, str, str]] | None = None,
    graph_col_stypes: dict[str, dict[str, str]] | None = None,
    column_reference: str = "",
    vector_store: Any = None,
    success_cache: Any = None,
    dataset: str = "",
    max_tries: int = 5,
    escalation_llm: BaseChatModel | None = None,
    max_entities: int = 2000,
    max_preview_rows: int = 50,
    explain: bool = False,
    explain_entity: str | None = None,
    on_pql: Callable[[str, str | None], None] | None = None,
    group_by: str | None = None,
    mirror_path: str | None = None,
    persist_table: str | None = None,
    persist_lock: Any = None,
    time_columns: dict[str, str | None] | None = None,
    table_names: dict[str, str] | None = None,
    available_entity_ids: dict[str, list[Any]] | None = None,
    examples: list[dict[str, str]] | None = None,
    organization: str = "",
    anchor_time: pd.Timestamp | None = None,
    context_anchor_time: pd.Timestamp | None = None,
) -> PqlGenerationResult:
    """Generate a PQL, validate it cheaply against the graph, scope entities, and predict (with repair).

    The repair signal is the cheap ``validate_pql`` parse error (or a ``predict`` error); on failure
    ``(prev_pql, error)`` is fed back. ``escalation_llm`` handles the final attempt (D11).

    ``examples`` are verified ``{question, query}`` PQL few-shots (retrieved from the
    ``PqlAnalysis`` corpus); they populate the prompt's "Verified examples" section.
    ``organization`` is the deployment's instructions and glossary, for every attempt.
    ``anchor_time`` pins prediction to a requested origin. ``context_anchor_time``
    independently caps the context anchors for that dated prediction.
    """
    examples = examples or []
    docs: list[str] = []

    result = PqlGenerationResult(question=question)
    prev_pql: str | None = None
    prev_error: str | None = None
    # Shared across every attempt of this run so the backoff ladder is not re-walked from
    # the full neighbourhood each time (see _NeighbourhoodMemo).
    neighbourhood_memo = _NeighbourhoodMemo()

    # Snowflake stores unquoted identifiers uppercase (so the graph tables are
    # uppercase); tell the LLM to match that case in the PQL.
    try:
        dialect = getattr(connector, "dialect", None)
    except Exception:  # noqa: BLE001 - dialect is a property; never fail generation over it
        dialect = None

    for attempt in range(1, max_tries + 1):
        active_llm = (
            escalation_llm
            if (escalation_llm is not None and attempt == max_tries)
            else llm
        )
        prompt = build_pql_prompt(
            graph_ddl=graph_ddl,
            columns=column_reference,
            docs=docs,
            examples=examples,
            question=question,
            explain_entity=explain_entity if explain else None,
            prev_pql=prev_pql,
            prev_error=prev_error,
            dialect=dialect,
            organization=organization,
            forecast_origin=str(anchor_time.date())
            if anchor_time is not None
            else None,
            context_origin=(
                str(context_anchor_time.date())
                if context_anchor_time is not None
                else None
            ),
        )
        result.attempts = attempt
        try:
            raw = invoke_text(active_llm, prompt)
        except Exception as exc:  # noqa: BLE001 - LLM/gateway failure: record and retry, never crash the run
            prev_error = str(exc)
            result.error = prev_error
            logger.info(
                "PQL attempt %d/%d: LLM generation failed: %s",
                attempt,
                max_tries,
                prev_error[:160],
            )
            continue
        pql = extract_pql(raw)
        if not pql:
            prev_error = (
                "The response did not contain a PQL statement beginning with "
                "PREDICT on its own line."
            )
            result.error = prev_error
            logger.info(
                "PQL attempt %d/%d failed: %s",
                attempt,
                max_tries,
                prev_error,
            )
            continue
        pql = canonicalize_pql_identifiers(pql, graph_ddl)
        pql = prefer_explicit_change_targets(
            pql,
            question,
            col_stypes=graph_col_stypes,
            schema_text="\n".join([graph_ddl, column_reference, *docs]),
        )
        pql = _strip_unasked_generic_entity_filter(pql, question, organization)
        entity_sql = extract_entity_sql(raw)
        if explain and explain_entity:
            pql = _scope_explain_entity(pql, explain_entity)
        result.pql = pql
        result.entity_sql = entity_sql
        if on_pql is not None and pql and pql.strip():
            try:
                on_pql(pql, entity_sql)
            except Exception:  # noqa: BLE001 - surfacing the PQL early must never break the run
                logger.debug("on_pql callback failed", exc_info=True)
        try:
            validate_pql_static(pql, edges=graph_edges, col_stypes=graph_col_stypes)
            validated_pql = kumo_model.validate_pql(pql)

            def anchor_options() -> dict[str, pd.Timestamp]:
                return _anchor_options(
                    pql,
                    connector,
                    time_columns,
                    table_names,
                    validated_pql,
                    anchor_time,
                    context_anchor_time,
                )

            if explain:
                indices = _resolve_single_index(
                    pql,
                    explain_entity,
                    connector,
                    table_names,
                    available_entity_ids,
                )
                if not indices:
                    raise ValueError(
                        f"Entity '{explain_entity}' not found in the dataset for this query."
                    )

                anchors = anchor_options()
                default_anchor = (
                    anchors.get("anchor_time") if anchor_time is None else None
                )
                result.note = _join_notes(
                    result.note, _stale_anchor_note(default_anchor)
                )

                def _explain_call(num_neighbors: list[int] | None) -> Any:
                    kw: dict[str, Any] = {
                        "explain": True,
                        "run_mode": "fast",
                        **anchors,
                    }
                    if num_neighbors is not None:
                        kw["num_neighbors"] = num_neighbors
                    return kumo_model.predict(pql, indices=indices, **kw)

                expl = _explain_resilient(_explain_call)
                result.num_entities = 1
                result.explanation = getattr(expl, "summary", None)
                result.explanation_warning = getattr(expl, "warning", None)
                result.explanation_details = getattr(expl, "details", None)
                prediction = getattr(expl, "prediction", None)
                _verify_origin(prediction, anchor_time)
                if prediction is not None and hasattr(prediction, "columns"):
                    if default_anchor is not None and not any(
                        str(column).casefold() == "anchor_timestamp"
                        for column in prediction.columns
                    ):
                        prediction = prediction.copy()
                        prediction["ANCHOR_TIMESTAMP"] = default_anchor
                    result.columns = list(prediction.columns)
                    result.rows = prediction.head(max_preview_rows).to_dict("records")
                    if persist_table and mirror_path and persist_lock is not None:
                        _persist_full_prediction(
                            prediction,
                            pql=pql,
                            mirror_path=mirror_path,
                            table=persist_table,
                            lock=persist_lock,
                            result=result,
                        )
            else:
                forecast = _is_forecast(pql)
                whole_population = group_by or bool(persist_table)
                entity_cap = (
                    max(max_entities, _GROUP_BY_MAX_ENTITIES)
                    if whole_population
                    else max_entities
                )
                scope_sql = entity_sql
                if group_by and entity_sql:
                    scope_sql = None
                    if re.search(r"\b(WHERE|LIMIT)\b", entity_sql, re.IGNORECASE):
                        result.note = (
                            "A grouped breakdown scores every entity and aggregates by "
                            f"'{group_by}', so the planner's entity filter was not applied — these totals "
                            "cover the whole population. Ask without grouping to filter a sub-population."
                        )
                    result.entity_sql = None
                indices, population = _resolve_indices(
                    pql,
                    scope_sql,
                    connector,
                    entity_cap,
                    table_names,
                    available_entity_ids,
                )
                if whole_population and population > entity_cap:
                    raise PqlPopulationTooLargeError(
                        _population_refusal(pql, population, entity_cap)
                    )
                if forecast:
                    if len(indices) > 1:
                        parsed = parse_entity(pql)
                        entity_table = parsed[0] if parsed else "entity"
                        result.note = (
                            f"LIMITATION: KumoRFM forecasts a multi-period time series for ONE {entity_table} at "
                            f"a time, so a month-by-month forecast for ALL {entity_table}s in one run is not "
                            f"supported. It supports EITHER (a) a multi-horizon forecast for a single "
                            f"{entity_table}, OR (b) a single-horizon prediction across all {entity_table}s. "
                            f"{len(indices)} {entity_table}s matched; shown below is the multi-period forecast "
                            f"for just one ({indices[0]}). To cover the whole population, run a single-horizon "
                            f"prediction across all {entity_table}s first, then a multi-horizon forecast for the "
                            f"few {entity_table}s of interest (one at a time). Tell the user both options and ask "
                            f"which they want — do NOT imply the all-entity month-by-month result was produced."
                        )
                    indices = indices[:1]

                anchors = anchor_options()
                default_anchor = (
                    anchors.get("anchor_time") if anchor_time is None else None
                )
                result.note = _join_notes(
                    result.note, _stale_anchor_note(default_anchor)
                )

                def _predict_call(
                    idx: list[Any] | None, num_neighbors: list[int] | None
                ) -> Any:
                    kw: dict[str, Any] = dict(anchors)
                    if num_neighbors is not None:
                        kw["num_neighbors"] = num_neighbors
                    prediction = kumo_model.predict(pql, indices=idx or None, **kw)
                    _verify_origin(prediction, anchor_time)
                    return prediction

                raw = _predict_in_batches(
                    indices,
                    _predict_call,
                    device_assert_terminal=_is_existence_count_pql(pql),
                    memo=neighbourhood_memo,
                )
                if group_by:
                    if forecast or _LIST_DISTINCT.search(pql):
                        raise PqlGroupByError(
                            "group_by is only supported for per-entity regression/binary predictions, not "
                            "forecasts or link prediction."
                        )
                    entity = parse_entity(pql)
                    if entity is None:
                        raise PqlGroupByError(
                            "Could not determine the prediction entity to group from the PQL."
                        )
                    grouped = aggregate_prediction_by(
                        raw,
                        table=entity[0],
                        pk=entity[1],
                        group_by=group_by,
                        connector=connector,
                        table_names=table_names,
                    )
                    result.group_by = group_by
                    result.num_entities = len(raw)
                    result.population = population
                    result.truncated = population > entity_cap
                    result.columns = list(grouped.columns)
                    result.rows = grouped.to_dict("records")
                else:
                    prediction = (
                        _order_forecast(raw) if forecast else _rank_prediction(raw)
                    )
                    result.num_entities = len(indices)
                    result.population = population
                    result.truncated = not forecast and population > entity_cap
                    result.columns = list(prediction.columns)
                    result.rows = prediction.head(max_preview_rows).to_dict("records")
                    if (
                        persist_table
                        and mirror_path
                        and persist_lock is not None
                        and not forecast
                    ):
                        _persist_full_prediction(
                            prediction,
                            pql=pql,
                            mirror_path=mirror_path,
                            table=persist_table,
                            lock=persist_lock,
                            result=result,
                        )
            result.success = True
            result.error = None
            # Success-cache omitted with the RAG port (no vector store to write back to).
            return result
        except PqlOriginError as exc:
            result.error = str(exc)
            logger.info("Prediction origin rejected: %s", str(exc)[:160])
            break
        except PqlPopulationTooLargeError as exc:
            result.error = str(exc)
            logger.info("Prediction refused, population too large: %s", str(exc)[:160])
            break
        except PqlGroupByError as exc:
            # A bad group-by (unknown column / un-aggregatable target) is a usage error, not a query the repair
            # loop can fix — surface it immediately with the actionable message.
            result.error = str(exc)
            logger.info("Grouped-prediction request rejected: %s", str(exc)[:160])
            break
        except Exception as exc:  # noqa: BLE001 - error feeds the repair loop
            prev_pql, prev_error = pql, str(exc)
            result.error = prev_error
            logger.info(
                "PQL attempt %d/%d failed: %s", attempt, max_tries, prev_error[:160]
            )
            if _is_unsupported_shape_error(prev_error):
                if _is_existence_count_pql(pql):
                    result.error = _friendly_unsupported_message(pql, prev_error)
                else:
                    result.error = (
                        "KumoRFM hit an intermittent backend error while computing this prediction "
                        "and it persisted across retries. Please try the question again."
                    )
                logger.info("Device-side assert on a valid query; not regenerating.")
                break
            # A context/GPU-capacity error on a valid query survived the neighbourhood backoff: regenerating
            # the PQL cannot help (the data/graph is what's too big), so stop and report rather than burn
            # the remaining attempts re-hitting the same server limit.
            if _is_context_capacity_error(prev_error):
                logger.info(
                    "Persistent context/GPU-capacity error on a valid query; not regenerating."
                )
                break
            if _is_empty_context_error(prev_error):
                result.error = _friendly_empty_context_message()
                logger.info(
                    "Empty entity set (no context examples) on a valid query; not regenerating."
                )
                break
            # The query passed both validators and the backend still failed (e.g. the NIM
            # answering /v1/predictions with a bare HTTP 500). That is infrastructure, not the
            # query: the predict path already retried it, and the LLM would only regenerate the
            # same statement, so stop instead of burning every remaining attempt on a fault no
            # rewrite can address.
            if _is_transient_exec_error(prev_error):
                result.error = _friendly_backend_unavailable_message()
                logger.warning(
                    "KumoRFM backend error on a valid query; not regenerating. Error: %s",
                    prev_error[:200],
                )
                break

    return result
