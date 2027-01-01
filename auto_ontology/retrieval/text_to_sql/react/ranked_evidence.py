# SPDX-License-Identifier: Apache-2.0

"""Guard bounded ranked evidence queries against NULL and duplicate padding.

Two silent correctness failures corrupt top-N / ranked SQL queries without
raising database errors:

1. **Missing-value padding:** ``ORDER BY o.measured_delta ASC NULLS LAST LIMIT 3``
   sorts ``NULL``s to the bottom but does not exclude them. When fewer than 3
   rows have a measured delta, ``NULL`` rows pad the remaining slots up to the
   limit. Eligibility (``WHERE o.measured_delta IS NOT NULL``) must be applied
   before ranking unless the user explicitly asked to include missing values.
2. **Join-induced duplicate padding:** joining a primary evidence table to a
   1-to-many relationship table (such as ``evidence_links``) before ``LIMIT`` or
   ``ROW_NUMBER()``/``RANK()``/``DENSE_RANK()`` repeats each observation once
   per link, crowding distinct observations out of the top-N slots. Fixing that
   with value-only deduplication (``SELECT DISTINCT o.measured_delta``) drops
   distinct observations that happen to share the same metric value; grain must
   be established before joining (``EXISTS``, ``IN (SELECT ...)``, or a
   pre-deduplicated CTE) or deduplicated by the entity's identity key. Queries
   that project columns from the detail table are left alone because they
   request detail/event grain.

Static checks follow the same proven-only discipline as :mod:`.fanout`: they
report only what the catalog or SQL structure proves (known nullable columns,
outer-join nullable sides, ``NULLIF``/``CASE`` without non-null ``ELSE``, and
join columns with profiled repeats). A post-execution row backstop inspects
returned top-N rows when static profiling is unavailable, catching observed
``NULL`` ordering values or duplicate primary keys with zero false positives.

Every refusal holds back a given SQL text at most once (never on
``ctx.last_answer_attempt``), and post-execution hold-backs cache the executed
``QueryResponse`` so an unchanged resubmission never pays for a second query.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.dal.datasources import fetch_table_ranking_profile
from auto_ontology.retrieval.text_to_sql.agents.sql_execution import QueryResponse
from auto_ontology.retrieval.text_to_sql.react import answer_synthesis, config
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext

logger = logging.getLogger(__name__)

_MAX_REPORTED = 5
_MAX_DERIVED_DEPTH = 6

_WINDOW_RANK_FUNCS = (exp.RowNumber, exp.Rank, exp.DenseRank)
_NULLABLE_AGGS = (exp.Sum, exp.Avg, exp.Min, exp.Max)
_STRICT_COMPARISONS = (
    exp.EQ,
    exp.NEQ,
    exp.GT,
    exp.GTE,
    exp.LT,
    exp.LTE,
    exp.Like,
    exp.ILike,
    exp.Between,
    exp.In,
)
_STRICT_SCALAR_OPS = (
    exp.Add,
    exp.Sub,
    exp.Mul,
    exp.Div,
    exp.IntDiv,
    exp.Mod,
    exp.Neg,
    exp.Abs,
    exp.Round,
    exp.Floor,
    exp.Ceil,
    exp.Trunc,
    exp.Sign,
    exp.Pow,
    exp.Sqrt,
    exp.Cbrt,
    exp.Exp,
    exp.Ln,
    exp.Log,
    exp.Sin,
    exp.Cos,
    exp.Tan,
    exp.Asin,
    exp.Acos,
    exp.Atan,
    exp.Atan2,
    exp.Cast,
    exp.TryCast,
    exp.Lower,
    exp.Upper,
    exp.Length,
    exp.Trim,
    exp.Substring,
    exp.Left,
    exp.Right,
    exp.Reverse,
    exp.DateTrunc,
    exp.TimestampTrunc,
    exp.Extract,
    exp.Year,
    exp.Month,
    exp.Day,
    exp.DateDiff,
    exp.TimeStrToTime,
)

# Patterns matching an explicit request to include missing / NULL values.
_NEGATION_PREFIX_RE = re.compile(
    r"(?:^|\b)(?:do\s+not|don't|dont|not|never|no|without)\s*$",
    re.IGNORECASE,
)
_INCLUDE_MISSING_PATTERNS: tuple[tuple[re.Pattern[str], bool], ...] = (
    # (regex, check_negation_prefix)
    (
        re.compile(
            r"\b(?:include|including|keep|keeping|retain|retaining|preserve|"
            r"preserving|allow|allowing)\b(?:\s+\w+){0,5}\s+\b"
            r"(?:missing|nulls?|unmeasured|blank|empty|unknown|unavailable)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            r"\b(?:show|return|list)\b(?:\s+\w+){0,4}\s+\b(?:nulls?|unmeasured)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            r"\bwith\s+(?:missing|nulls?|unmeasured)\s+"
            r"(?:measurements?|values?|metrics?|scores?|deltas?|data|"
            r"observations?|entries|rows)\b",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            r"\b(?:even\s+(?:if|when)|whether\s+or\s+not)\b(?:\s+\w+){0,6}\s+\b"
            r"(?:missing|nulls?|unmeasured|measured|blank|empty|unknown|unavailable)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        re.compile(
            r"\bwith\s+or\s+without\b(?:\s+\w+){0,3}\s+\b"
            r"(?:measurements?|values?|metrics?|scores?|deltas?|data|readings?|"
            r"numbers?|amounts?|results?|ranks?|ratings?|nulls?|missing|unmeasured)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        re.compile(
            r"\b(?:do\s+not|don't|dont|never)\s+"
            r"(?:exclude|filter(?:\s+out)?|drop|omit|remove)\b(?:\s+\w+){0,4}\s+\b"
            r"(?:missing|nulls?|unmeasured|blank|empty|unknown|unavailable)\b",
            re.IGNORECASE,
        ),
        False,
    ),
)


@dataclass(frozen=True)
class RankingProfile:
    """What the catalog proves about one table's keys, repeats, and nullability.

    Extends :class:`~auto_ontology.retrieval.text_to_sql.react.fanout.KeyProfile`
    with ``nullable`` and ``non_null`` column sets. Unknown nullability
    (``is_nullable is None``) appears in neither set so static checks only act
    on what the catalog proves.
    """

    pk: tuple[str, ...] = ()
    unique: frozenset[str] = frozenset()
    repeats: frozenset[str] = frozenset()
    nullable: frozenset[str] = frozenset()
    non_null: frozenset[str] = frozenset()

    @classmethod
    def from_catalog(cls, row: dict[str, Any]) -> RankingProfile:
        """Build from :func:`fetch_table_ranking_profile` (or 2-tuple key shape)."""
        pk = tuple(str(c).lower() for c in row.get("pk") or ())
        pk_set = set(pk)
        unique = set(pk) if len(pk) == 1 else set()
        repeats: set[str] = set()
        nullable: set[str] = set()
        non_null: set[str] = set(pk_set)
        for name, entry in (row.get("columns") or {}).items():
            col = name.lower()
            if len(entry) >= 3:
                is_unique, ratio, is_nullable = entry[0], entry[1], entry[2]
            else:
                is_unique, ratio = entry[0], entry[1]
                is_nullable = None
            if ratio is not None and ratio < 1.0:
                repeats.add(col)
            elif is_unique:
                unique.add(col)
            if is_nullable is False:
                non_null.add(col)
            elif is_nullable is True and col not in pk_set:
                nullable.add(col)
        return cls(
            pk=pk,
            unique=frozenset(unique),
            repeats=frozenset(repeats - unique),
            nullable=frozenset(nullable - non_null),
            non_null=frozenset(non_null),
        )


ProfileLookup = Callable[[str, str | None], RankingProfile | None]
_Fixed = dict[str, dict[str, frozenset[str]]]


class _Columns(Protocol):
    """What the ranked-evidence check needs from the catalog."""

    def columns(self, table: str, schema: str | None) -> list[str] | None:
        """Column names of *table*, or ``None`` when the catalog has no such table."""


@dataclass(frozen=True)
class RankedFinding:
    """One ranked-evidence issue found in a bounded top-N query."""

    kind: str
    detail: str
    message: str

    def describe(self) -> str:
        return self.message


@dataclass
class _Source:
    name: str
    schema: str | None
    physical: bool
    alias: str
    scope: Scope | None = None


def question_includes_missing(question: str, evidence: str = "") -> bool:
    """Whether *question* or *evidence* explicitly asks to include missing/NULLs."""
    text = f"{question or ''} {evidence or ''}".strip()
    if not text:
        return False
    for pattern, check_negation in _INCLUDE_MISSING_PATTERNS:
        for match in pattern.finditer(text):
            if check_negation:
                prefix = text[max(0, match.start() - 24) : match.start()]
                if _NEGATION_PREFIX_RE.search(prefix):
                    continue
            return True
    return False


# -- static AST + catalog checks ---------------------------------------------


def find_ranked_issues(
    statement: exp.Expression,
    catalog: _Columns,
    profile: ProfileLookup,
    *,
    include_missing: bool = False,
) -> list[RankedFinding]:
    """Every bounded ranked-evidence issue proven in *statement*; none when unsure."""
    try:
        scopes = traverse_scope(statement)
    except Exception:  # noqa: BLE001 — a shape sqlglot cannot scope is not a finding
        logger.debug("ranked_evidence: could not scope the query", exc_info=True)
        return []

    cache: dict[tuple[str, str | None], RankingProfile | None] = {}

    def cached(name: str, schema: str | None) -> RankingProfile | None:
        key = (name.lower(), (schema or "").lower() or None)
        if key not in cache:
            cache[key] = profile(name, schema)
        return cache[key]

    scope_helpers: dict[int, _ScopeContext] = {}

    def helper_for(scope: Scope) -> _ScopeContext:
        sid = id(scope)
        if sid not in scope_helpers:
            scope_helpers[sid] = _ScopeContext(scope, catalog, cached)
        return scope_helpers[sid]

    found: list[RankedFinding] = []
    seen_window_scopes: set[int] = set()

    for scope in scopes:
        if not isinstance(scope.expression, exp.Select):
            continue
        select = scope.expression
        ctx = helper_for(scope)

        # 1. Direct ORDER BY ... LIMIT / TOP / FETCH
        order = select.args.get("order")
        limit = select.args.get("limit")
        if order is not None and limit is not None:
            order_exprs = _resolve_order_expressions(order, select)
            if not include_missing:
                found += _check_null_eligibility(ctx, order_exprs, helper_for)
            found += _check_join_grain(ctx, helper_for, is_window=False, outer_ctx=None)
            # If this bounded SELECT reads from a single derived CTE/subquery
            # that itself joins multiple tables without its own LIMIT, check
            # whether that inner join pads the outer top-N result.
            inner_scope = _single_derived_source(ctx)
            if inner_scope is not None and not inner_scope.expression.args.get("limit"):
                inner_ctx = helper_for(inner_scope)
                found += _check_join_grain(
                    inner_ctx, helper_for, is_window=False, outer_ctx=ctx
                )

        # 2. QUALIFY bounding a window rank function in this same SELECT
        qualify = select.args.get("qualify")
        if qualify is not None:
            bounded_windows = _bounded_windows_in_qualify(select, qualify)
            if bounded_windows:
                seen_window_scopes.add(id(scope))
                win_orders = _window_order_expressions(bounded_windows, select)
                if not include_missing:
                    found += _check_null_eligibility(ctx, win_orders, helper_for)
                found += _check_join_grain(
                    ctx,
                    helper_for,
                    is_window=True,
                    outer_ctx=None,
                    bounded_windows=bounded_windows,
                )

        # 3. Outer WHERE bounding a window rank column produced by a child Scope
        where = select.args.get("where")
        if where is not None:
            for alias, source in ctx.sources.items():
                if (
                    source.scope is None
                    or not isinstance(source.scope.expression, exp.Select)
                    or id(source.scope) in seen_window_scopes
                ):
                    continue
                bounded_windows = _bounded_windows_from_outer(
                    source.scope.expression, alias, where.this
                )
                if not bounded_windows:
                    continue
                seen_window_scopes.add(id(source.scope))
                inner_ctx = helper_for(source.scope)
                win_orders = _window_order_expressions(
                    bounded_windows, source.scope.expression
                )
                if not include_missing:
                    found += _check_null_eligibility(inner_ctx, win_orders, helper_for)
                found += _check_join_grain(
                    inner_ctx,
                    helper_for,
                    is_window=True,
                    outer_ctx=ctx,
                    bounded_windows=bounded_windows,
                )

    return list(dict.fromkeys(found))


class _ScopeContext:
    """Parsed sources, joins, outer-nullable sides, and GROUP BY of one SELECT."""

    def __init__(self, scope: Scope, catalog: _Columns, profile: ProfileLookup) -> None:
        self.scope = scope
        self.select: exp.Select = scope.expression
        self.catalog = catalog
        self.profile = profile
        self.sources: dict[str, _Source] = {}
        for alias, (_node, source) in scope.selected_sources.items():
            physical = isinstance(source, exp.Table) and bool(source.name)
            derived_scope = source if isinstance(source, Scope) else None
            self.sources[alias.lower()] = _Source(
                name=source.name if physical else alias,
                schema=(source.db or None) if physical else None,
                physical=physical,
                alias=alias,
                scope=derived_scope,
            )
        self.outer_nullable: set[str] = set()
        self.keys: dict[str, dict[str, str]] = {a: {} for a in self.sources}
        self.uncertain: set[str] = set()
        self.grouped: dict[str, set[str]] = {a: set() for a in self.sources}
        self.fixed: _Fixed = {a: {} for a in self.sources}
        self.inner_on_conditions: list[exp.Expression] = []
        self._read_joins()
        self._read_group_by()

    def local(self, column: exp.Column) -> bool:
        return column.find_ancestor(exp.Select) is self.select

    def alias_of(self, column: exp.Column) -> str | None:
        qualifier = (column.table or "").lower()
        if qualifier:
            return qualifier if qualifier in self.sources else None
        name = column.name.lower()
        owners = [alias for alias in self.sources if self._has_column(alias, name)]
        if len(owners) == 1:
            return owners[0]
        if len(self.sources) == 1:
            only = next(iter(self.sources))
            if not self.sources[only].physical:
                return only
        return None

    def _has_column(self, alias: str, name: str) -> bool:
        source = self.sources.get(alias)
        if source is None:
            return False
        if source.physical:
            columns = self.catalog.columns(source.name, source.schema) or []
            return name in {c.lower() for c in columns}
        if source.scope is not None and isinstance(source.scope.expression, exp.Select):
            exposed = _derived_output_map(source.scope.expression)
            if name in exposed:
                return True
            if _select_has_star(source.scope.expression):
                return True
        return False

    def _read_joins(self) -> None:
        conditions: list[exp.Expression] = []
        first = self.select.args.get("from_") or self.select.args.get("from")
        left = [first.this.alias_or_name.lower()] if first else []
        for join in self.select.args.get("joins") or []:
            right = join.this.alias_or_name.lower()
            side = (join.side or "").upper()
            if side == "LEFT":
                self.outer_nullable.add(right)
            elif side == "RIGHT":
                self.outer_nullable.update(left)
            elif side == "FULL":
                self.outer_nullable.update(left)
                self.outer_nullable.add(right)
            if join.args.get("method"):
                self.uncertain.add(right)
            if on := join.args.get("on"):
                conditions.append(on)
                if side not in ("LEFT", "RIGHT", "FULL"):
                    self.inner_on_conditions.append(on)
            for using in join.args.get("using") or []:
                self._read_using(left, right, using.name)
            left.append(right)
        if where := self.select.args.get("where"):
            conditions.append(where.this)
        for condition in conditions:
            for conjunct in _conjuncts(condition):
                self._read_conjunct(conjunct)

    def _read_using(self, left: list[str], right: str, using: str) -> None:
        name = using.lower()
        if right not in self.sources:
            return
        owners = [alias for alias in left if self._has_column(alias, name)]
        if len(owners) != 1:
            self.uncertain.add(right)
            return
        self.keys[right].setdefault(name, using)
        self.keys[owners[0]].setdefault(name, using)

    def _read_conjunct(self, conjunct: exp.Expression) -> None:
        if isinstance(conjunct, exp.EQ) and not conjunct.find(exp.Select):
            left, right = _bare(conjunct.this), _bare(conjunct.expression)
            if isinstance(left, exp.Column) and isinstance(right, exp.Column):
                a, b = self.alias_of(left), self.alias_of(right)
                if a and b and a != b and self.local(left) and self.local(right):
                    self.keys[a].setdefault(left.name.lower(), left.name)
                    self.keys[b].setdefault(right.name.lower(), right.name)
                    return
        self._read_fixed(conjunct, self.fixed)

    def _read_fixed(self, conjunct: exp.Expression, fixed: _Fixed) -> None:
        if isinstance(conjunct, exp.EQ):
            sides = [
                (conjunct.this, conjunct.expression),
                (conjunct.expression, conjunct.this),
            ]
        elif isinstance(conjunct, exp.In):
            values = conjunct.expressions or []
            if conjunct.args.get("query") or len(values) != 1:
                return
            sides = [(conjunct.this, values[0])]
        else:
            return
        for side, value in sides:
            column = _unparen(side)
            if not isinstance(column, exp.Column) or not self.local(column):
                continue
            alias = self.alias_of(column)
            if alias is None:
                continue
            reads = self._value_reads(_unparen(value), alias)
            if reads is not None:
                fixed[alias][column.name.lower()] = reads
                return

    def _value_reads(self, value: exp.Expression, alias: str) -> frozenset[str] | None:
        if isinstance(value, exp.Subquery):
            inner = {t.alias_or_name.lower() for t in value.find_all(exp.Table)}
            inner |= {cte.alias_or_name.lower() for cte in value.find_all(exp.CTE)}
            if alias in inner:
                return None
            return frozenset(
                c.name.lower()
                for c in value.find_all(exp.Column)
                if (c.table or "").lower() == alias
            )
        if value.find(exp.Column, exp.Select):
            return None
        return frozenset()

    def _read_group_by(self) -> None:
        group = self.select.args.get("group")
        if not group:
            return
        outputs = _derived_output_map(self.select)
        for item in group.expressions:
            item = _resolve_select_ref(item, self.select, outputs, self.alias_of)
            if isinstance(item, exp.Column) and (alias := self.alias_of(item)):
                self.grouped[alias].add(item.name.lower())

    def repeating_key(
        self, alias: str, helper_for: Callable[[Scope], _ScopeContext]
    ) -> tuple[str, str] | None:
        """``(table_name, written_key)`` when *alias* provably repeats per join key."""
        source = self.sources.get(alias)
        keys = self.keys.get(alias) or {}
        if source is None or alias in self.uncertain or len(keys) != 1:
            return None
        ((key, written),) = keys.items()
        if source.physical:
            table_name = source.name
            profile = self.profile(source.name, source.schema)
            effective_key = key
        else:
            resolved = _passthrough_source_column(source, key, helper_for)
            if resolved is None:
                return None
            table_name, schema, effective_key = resolved
            profile = self.profile(table_name, schema)
        if profile is None:
            return None
        if effective_key in profile.unique or effective_key not in profile.repeats:
            return None
        grouped = self.grouped.get(alias) or set()
        if grouped & profile.unique or (profile.pk and set(profile.pk) <= grouped):
            return None
        fixed = self.fixed.get(alias) or {}
        pinned = {col for col, reads in fixed.items() if reads <= {key}}
        if pinned & profile.unique or (
            profile.pk and set(profile.pk) <= pinned | {effective_key}
        ):
            return None
        return table_name, written


def _deduplicates_column(
    select: exp.Select, inner_ctx: _ScopeContext, target_col: str
) -> bool:
    """Whether *select*'s DISTINCT or GROUP BY guarantees at most one row per *target_col*."""
    group = select.args.get("group")
    if group is not None:
        outputs = _derived_output_map(select)
        non_const: list[exp.Expression] = []
        for item in group.expressions:
            resolved = _resolve_select_ref(item, select, outputs, inner_ctx.alias_of)
            if not _is_constant(resolved):
                non_const.append(_unparen(resolved))
        if non_const and all(
            isinstance(e, exp.Column) and e.name.lower() == target_col
            for e in non_const
        ):
            return True

    distinct = select.args.get("distinct")
    if distinct is not None:
        distinct_on = (
            list(distinct.args["on"].expressions)
            if isinstance(distinct, exp.Distinct) and distinct.args.get("on")
            else None
        )
        exprs = (
            distinct_on
            if distinct_on is not None
            else [e.unalias() for e in select.expressions]
        )
        if any(
            isinstance(_unparen(e), exp.Star)
            or (
                isinstance(_unparen(e), exp.Column)
                and isinstance(_unparen(e).this, exp.Star)
            )
            for e in exprs
        ):
            return False
        non_const = [_unparen(e) for e in exprs if not _is_constant(_unparen(e))]
        if non_const and all(
            isinstance(e, exp.Column) and e.name.lower() == target_col
            for e in non_const
        ):
            return True
    return False


def _passthrough_source_column(
    source: _Source,
    col_name: str,
    helper_for: Callable[[Scope], _ScopeContext],
    depth: int = 0,
) -> tuple[str, str | None, str] | None:
    """If a derived source passes rows of one physical table through without
    deduplicating *col_name*, return ``(table_name, schema, physical_col)``."""
    if depth >= _MAX_DERIVED_DEPTH or source.scope is None:
        return None
    inner_select = source.scope.expression
    if not isinstance(inner_select, exp.Select):
        return None
    if inner_select.args.get("limit"):
        return None
    inner_ctx = helper_for(source.scope)
    if len(inner_ctx.sources) != 1:
        return None
    only_source = next(iter(inner_ctx.sources.values()))
    outputs = _derived_output_map(inner_select)
    expr = outputs.get(col_name.lower())
    if expr is None:
        if _select_has_star(inner_select):
            target_col = col_name.lower()
        else:
            return None
    else:
        expr = _unparen(expr)
        if not isinstance(expr, exp.Column):
            return None
        target_col = expr.name.lower()
    if _deduplicates_column(inner_select, inner_ctx, target_col):
        return None
    if only_source.physical:
        return only_source.name, only_source.schema, target_col
    return _passthrough_source_column(only_source, target_col, helper_for, depth + 1)


# -- Check A: NULL eligibility before ranking --------------------------------


def _check_null_eligibility(
    ctx: _ScopeContext,
    order_exprs: list[exp.Expression],
    helper_for: Callable[[Scope], _ScopeContext],
) -> list[RankedFinding]:
    findings: list[RankedFinding] = []
    for raw_expr in order_exprs:
        expr = _unparen(raw_expr)
        if _is_non_null_order_helper(expr):
            continue
        if not _is_proven_nullable(expr, ctx, helper_for):
            continue
        if _is_guarded_non_null(expr, ctx, helper_for):
            continue
        shown = expr.sql()
        findings.append(
            RankedFinding(
                kind="null_eligibility",
                detail=shown,
                message=(
                    f"Ordering expression {shown} can be NULL and is not filtered "
                    "non-NULL before ranking. Even with NULLS LAST, NULL rows pad "
                    "the remaining top-N slots when fewer than N measured rows "
                    f"exist. Add WHERE {shown} IS NOT NULL (or HAVING for an "
                    "aggregate) before ranking, unless missing values are "
                    "explicitly requested."
                ),
            )
        )
    return findings


def _is_non_null_order_helper(expr: exp.Expression) -> bool:
    """Expressions that are never NULL or exist solely to sort NULLs last/first."""
    expr = _unparen(expr)
    if isinstance(expr, (exp.Literal, exp.Count, exp.Is, *_WINDOW_RANK_FUNCS)):
        return True
    if isinstance(expr, exp.Not) and isinstance(_unparen(expr.this), exp.Is):
        return True
    if isinstance(expr, exp.Case):
        default = expr.args.get("default")
        ifs = expr.args.get("ifs") or []
        if (
            default is not None
            and isinstance(_unparen(default), exp.Literal)
            and ifs
            and all(isinstance(_unparen(i.args.get("true")), exp.Literal) for i in ifs)
        ):
            return True
    return False


def _is_proven_nullable(
    expr: exp.Expression,
    ctx: _ScopeContext,
    helper_for: Callable[[Scope], _ScopeContext],
    depth: int = 0,
) -> bool:
    """Whether *expr* is proven nullable by catalog metadata or SQL structure."""
    if depth >= _MAX_DERIVED_DEPTH:
        return False
    expr = _unparen(expr)
    if isinstance(expr, (exp.Literal, exp.Count, exp.Is, *_WINDOW_RANK_FUNCS)):
        return False
    if isinstance(expr, exp.Null):
        return True
    if isinstance(expr, exp.Nullif):
        return True
    if isinstance(expr, exp.Coalesce):
        args = [expr.this, *(expr.expressions or [])]
        args = [a for a in args if a is not None]
        if not args:
            return False
        # Non-null if any fallback is a non-null literal or proven non-null.
        for arg in args:
            u = _unparen(arg)
            if isinstance(u, exp.Literal):
                return False
            if isinstance(u, exp.Column) and _is_proven_non_null_col(
                u, ctx, helper_for, depth
            ):
                return False
        return all(_is_proven_nullable(a, ctx, helper_for, depth + 1) for a in args)
    if isinstance(expr, exp.Case):
        default = expr.args.get("default")
        if default is None or isinstance(_unparen(default), exp.Null):
            return True
        branches = [i.args.get("true") for i in (expr.args.get("ifs") or [])]
        branches.append(default)
        return any(
            b is not None and _is_proven_nullable(b, ctx, helper_for, depth + 1)
            for b in branches
        )
    if isinstance(expr, exp.If):
        true_br = expr.args.get("true")
        false_br = expr.args.get("false")
        if false_br is None or isinstance(_unparen(false_br), exp.Null):
            return True
        return any(
            b is not None and _is_proven_nullable(b, ctx, helper_for, depth + 1)
            for b in (true_br, false_br)
        )
    if isinstance(expr, exp.Filter):
        inner = _unparen(expr.this)
        if isinstance(inner, exp.Count):
            return False
        if isinstance(inner, _NULLABLE_AGGS):
            return True
        return _is_proven_nullable(inner, ctx, helper_for, depth + 1)
    if isinstance(expr, _NULLABLE_AGGS):
        arg = expr.this
        if arg is None:
            return False
        if isinstance(arg, exp.Distinct):
            arg = arg.expressions[0] if arg.expressions else None
        return arg is not None and _is_proven_nullable(arg, ctx, helper_for, depth + 1)
    if isinstance(expr, exp.Column):
        alias = ctx.alias_of(expr)
        if alias is None:
            return False
        if alias in ctx.outer_nullable:
            return True
        source = ctx.sources[alias]
        if source.physical:
            profile = ctx.profile(source.name, source.schema)
            if profile is None:
                return False
            col = expr.name.lower()
            if col in profile.non_null:
                return False
            return col in profile.nullable
        if source.scope is not None and isinstance(source.scope.expression, exp.Select):
            inner_ctx = helper_for(source.scope)
            inner_expr = _derived_column_expr(source.scope.expression, expr.name)
            if inner_expr is not None:
                return _is_proven_nullable(inner_expr, inner_ctx, helper_for, depth + 1)
        return False
    if isinstance(expr, _STRICT_SCALAR_OPS):
        children = _strict_scalar_operands(expr)
        return any(_is_proven_nullable(c, ctx, helper_for, depth + 1) for c in children)
    return False


def _strict_scalar_operands(expr: exp.Expression) -> list[exp.Expression]:
    """Value-carrying child expressions of a strict scalar operator or function."""
    if isinstance(expr, (exp.Cast, exp.TryCast)):
        keys: tuple[str, ...] = ("this",)
    elif isinstance(expr, (exp.Round, exp.Floor, exp.Ceil, exp.Trunc)):
        keys = ("this", "decimals")
    elif isinstance(expr, exp.Substring):
        keys = ("this", "start", "length")
    elif isinstance(expr, exp.Extract):
        keys = ("expression",)
    elif isinstance(expr, exp.DateDiff):
        keys = ("this", "expression", "unit")
    else:
        keys = ("this", "expression")
    return [
        v
        for k in keys
        if isinstance(v := expr.args.get(k), exp.Expression)
        and not isinstance(v, exp.Var)
    ]


def _is_proven_non_null_col(
    column: exp.Column,
    ctx: _ScopeContext,
    helper_for: Callable[[Scope], _ScopeContext],
    depth: int,
) -> bool:
    alias = ctx.alias_of(column)
    if alias is None or alias in ctx.outer_nullable:
        return False
    source = ctx.sources[alias]
    if source.physical:
        profile = ctx.profile(source.name, source.schema)
        return profile is not None and column.name.lower() in profile.non_null
    if (
        depth < _MAX_DERIVED_DEPTH
        and source.scope is not None
        and isinstance(source.scope.expression, exp.Select)
    ):
        inner_expr = _derived_column_expr(source.scope.expression, column.name)
        if isinstance(inner_expr, exp.Column):
            return _is_proven_non_null_col(
                inner_expr, helper_for(source.scope), helper_for, depth + 1
            )
    return False


def _is_guarded_non_null(
    expr: exp.Expression,
    ctx: _ScopeContext,
    helper_for: Callable[[Scope], _ScopeContext],
    depth: int = 0,
) -> bool:
    """Whether *expr* is proven non-NULL by WHERE / HAVING / inner-JOIN ON."""
    if depth >= _MAX_DERIVED_DEPTH:
        return False
    expr = _unparen(expr)
    is_agg = isinstance(expr, (*_NULLABLE_AGGS, exp.Filter))

    # Build the predicates that run before ranking in this scope.
    predicates: list[exp.Expression] = []
    if where := ctx.select.args.get("where"):
        predicates.append(where.this)
    if not is_agg:
        # Inner-join ON filters rows before ranking; outer-join ON does not
        # eliminate unmatched NULLs on the outer-nullable side.
        for on in ctx.inner_on_conditions:
            if not _references_outer_nullable(expr, ctx):
                predicates.append(on)
    if is_agg and (having := ctx.select.args.get("having")):
        predicates.append(having.this)

    # Also match output aliases of *expr* in HAVING (e.g. HAVING avg_delta IS NOT NULL).
    output_aliases = _output_aliases_for(expr, ctx.select)

    for pred in predicates:
        if _predicate_guards(pred, expr, ctx, output_aliases if is_agg else ()):
            return True

    # Note: an outer WHERE on a window-ranked CTE runs *after* ROW_NUMBER()/RANK()
    # assigns ranks, so it does not count as pre-ranking eligibility.

    # If *expr* is a non-filtered aggregate (SUM/AVG/MIN/MAX) over an input that
    # is guarded non-NULL by WHERE in this scope, every surviving group has at
    # least one non-NULL value, so the aggregate cannot be NULL.
    if isinstance(expr, _NULLABLE_AGGS) and expr.this is not None:
        arg = expr.this
        if isinstance(arg, exp.Distinct):
            arg = arg.expressions[0] if arg.expressions else None
        if arg is not None and _is_guarded_non_null(arg, ctx, helper_for, depth + 1):
            return True

    # If *expr* is a strict scalar expression (e.g. ABS(o.measured_delta),
    # POWER(o.measured_delta, 2), or o.a - o.b), it is guarded if every
    # proven-nullable operand is guarded.
    if isinstance(expr, _STRICT_SCALAR_OPS):
        operands = _strict_scalar_operands(expr)
        nullable_ops = [
            op for op in operands if _is_proven_nullable(op, ctx, helper_for, depth + 1)
        ]
        if nullable_ops and all(
            _is_guarded_non_null(op, ctx, helper_for, depth + 1) for op in nullable_ops
        ):
            return True

    # If *expr* is a column from a derived CTE/subquery, check whether the
    # inner scope already filtered its underlying expression non-NULL.
    if isinstance(expr, exp.Column):
        alias = ctx.alias_of(expr)
        if alias is not None and alias not in ctx.outer_nullable:
            source = ctx.sources[alias]
            if source.scope is not None and isinstance(
                source.scope.expression, exp.Select
            ):
                inner_ctx = helper_for(source.scope)
                inner_expr = _derived_column_expr(source.scope.expression, expr.name)
                if inner_expr is not None:
                    return _is_guarded_non_null(
                        inner_expr, inner_ctx, helper_for, depth + 1
                    )

    return False


def _references_outer_nullable(expr: exp.Expression, ctx: _ScopeContext) -> bool:
    return any(
        (ctx.alias_of(col) in ctx.outer_nullable) for col in expr.find_all(exp.Column)
    )


def _output_aliases_for(expr: exp.Expression, select: exp.Select) -> tuple[str, ...]:
    target_key = _expr_key(expr, None)
    names: list[str] = []
    for item in select.expressions:
        if item.alias and _expr_key(_unparen(item.unalias()), None) == target_key:
            names.append(item.alias.lower())
    return tuple(names)


def _predicate_guards(
    pred: exp.Expression,
    target: exp.Expression,
    ctx: _ScopeContext,
    alias_names: tuple[str, ...] = (),
) -> bool:
    """Whether boolean predicate *pred* guarantees *target* is NOT NULL."""
    pred = _unparen(pred)
    if isinstance(pred, exp.And):
        return _predicate_guards(
            pred.this, target, ctx, alias_names
        ) or _predicate_guards(pred.expression, target, ctx, alias_names)
    if isinstance(pred, exp.Or):
        # An OR proves non-NULL only if *every* branch proves non-NULL.
        return _predicate_guards(
            pred.this, target, ctx, alias_names
        ) and _predicate_guards(pred.expression, target, ctx, alias_names)
    if isinstance(pred, exp.Not):
        inner = _unparen(pred.this)
        if isinstance(inner, exp.Is) and isinstance(
            _unparen(inner.expression), exp.Null
        ):
            return _strict_contains(_unparen(inner.this), target, ctx, alias_names)
        if isinstance(inner, _STRICT_COMPARISONS):
            # In SQL 3VL, NOT (x = 5) is UNKNOWN when x is NULL, so WHERE drops it.
            return _comparison_guards(inner, target, ctx, alias_names)
        return False
    if isinstance(pred, _STRICT_COMPARISONS):
        return _comparison_guards(pred, target, ctx, alias_names)
    return False


def _comparison_guards(
    comp: exp.Expression,
    target: exp.Expression,
    ctx: _ScopeContext,
    alias_names: tuple[str, ...],
) -> bool:
    if isinstance(comp, exp.In):
        has_rhs = bool(comp.expressions) or comp.args.get("query") is not None
        if not has_rhs:
            return False
        return _strict_contains(_unparen(comp.this), target, ctx, alias_names)
    if isinstance(comp, exp.Between):
        return _strict_contains(_unparen(comp.this), target, ctx, alias_names)
    return _strict_contains(_unparen(comp.this), target, ctx, alias_names) or (
        comp.expression is not None
        and _strict_contains(_unparen(comp.expression), target, ctx, alias_names)
    )


def _strict_contains(
    node: exp.Expression,
    target: exp.Expression,
    ctx: _ScopeContext,
    alias_names: tuple[str, ...],
) -> bool:
    """Whether *node* evaluates to NULL whenever *target* is NULL."""
    node = _unparen(node)
    if _same_expr(node, target, ctx):
        return True
    if (
        alias_names
        and isinstance(node, exp.Column)
        and not node.table
        and node.name.lower() in alias_names
    ):
        return True
    if isinstance(node, _STRICT_SCALAR_OPS):
        children = _strict_scalar_operands(node)
        return any(_strict_contains(c, target, ctx, alias_names) for c in children)
    return False


def _same_expr(a: exp.Expression, b: exp.Expression, ctx: _ScopeContext) -> bool:
    return _expr_key(_unparen(a), ctx) == _expr_key(_unparen(b), ctx)


def _expr_key(expr: exp.Expression, ctx: _ScopeContext | None) -> str:
    expr = _unparen(expr)
    if isinstance(expr, exp.Column) and ctx is not None:
        alias = ctx.alias_of(expr)
        if alias is not None:
            return f"col:{alias}.{expr.name.lower()}"
    if isinstance(expr, exp.Column):
        qual = (expr.table or "").lower()
        return f"col:{qual}.{expr.name.lower()}" if qual else f"col:{expr.name.lower()}"
    # Normalize identifiers and column qualifiers without altering string literals.
    copy = expr.copy()
    if ctx is not None:
        for col in copy.find_all(exp.Column):
            if alias := ctx.alias_of(col):
                col.set("table", exp.to_identifier(alias))
    for ident in copy.find_all(exp.Identifier):
        ident.set("this", ident.name.lower())
    for anon in copy.find_all(exp.Anonymous):
        anon.set("this", anon.name.lower())
    return copy.sql()


# -- Check B: Output grain & join-induced duplicate padding ------------------


def _is_dense_rank_duplicate_invariant(
    bounded_windows: list[exp.Window],
    ctx: _ScopeContext,
    repeating_aliases: set[str],
) -> bool:
    """Whether *bounded_windows* are all ``DENSE_RANK`` whose partition/order keys
    never depend on *repeating_aliases* (so duplicate joined rows remain peers)."""
    if not bounded_windows or not all(
        isinstance(w.this, exp.DenseRank) for w in bounded_windows
    ):
        return False
    outputs = _derived_output_map(ctx.select)
    for win in bounded_windows:
        exprs: list[exp.Expression] = []
        for part in win.args.get("partition_by") or []:
            exprs.append(
                _resolve_select_ref(part, ctx.select, outputs, lambda _c: None)
            )
        if order := win.args.get("order"):
            exprs.extend(_resolve_order_expressions(order, ctx.select))
        for expr in exprs:
            if expr.find(exp.Select, exp.Subquery):
                return False
            for col in expr.find_all(exp.Column):
                if not ctx.local(col):
                    continue
                owner = ctx.alias_of(col)
                if owner is None or owner in repeating_aliases:
                    return False
    return True


def _check_join_grain(
    ctx: _ScopeContext,
    helper_for: Callable[[Scope], _ScopeContext],
    *,
    is_window: bool,
    outer_ctx: _ScopeContext | None,
    bounded_windows: list[exp.Window] | None = None,
) -> list[RankedFinding]:
    if len(ctx.sources) < 2:
        return []

    projected, has_unqualified_star = _projected_sources(ctx)
    if has_unqualified_star:
        return []

    # Identify repeating joined tables whose columns are NOT projected in SELECT.
    findings: list[RankedFinding] = []
    projected_owners = [
        (alias, ctx.sources[alias])
        for alias in sorted(projected)
        if alias in ctx.sources and ctx.sources[alias].physical
    ]
    repeating_by_alias: dict[str, tuple[str, str]] = {}
    for alias in sorted(ctx.sources):
        if alias in projected:
            continue
        rep = ctx.repeating_key(alias, helper_for)
        if rep is not None:
            repeating_by_alias[alias] = rep
    repeating_aliases = set(repeating_by_alias)
    dense_rank_invariant = _is_dense_rank_duplicate_invariant(
        bounded_windows or [], ctx, repeating_aliases
    )

    for alias, (detail_table, written_key) in repeating_by_alias.items():
        detail_alias = ctx.sources[alias].alias
        join_key = f"{detail_alias}.{written_key}"

        if is_window:
            # Window ranking runs after GROUP BY and before DISTINCT (in this
            # SELECT or any outer SELECT). Only GROUP BY in *ctx* covering
            # every projected owner's identity key deduplicates before ranking,
            # except for duplicate-invariant DENSE_RANK where duplicate ties do
            # not shift ranks and an identity-keyed DISTINCT removes duplicates
            # safely.
            if ctx.select.args.get("group"):
                val_only = _value_only_group_finding(
                    ctx, projected_owners, detail_table, join_key
                )
                if val_only is not None:
                    findings.append(val_only)
                continue
            dedup_ctx = outer_ctx if outer_ctx is not None else ctx
            if dense_rank_invariant and dedup_ctx.select.args.get("distinct"):
                val_only = _value_only_distinct_finding(
                    ctx,
                    dedup_ctx,
                    projected_owners,
                    detail_table,
                    join_key,
                )
                if val_only is not None:
                    findings.append(val_only)
                continue
            findings.append(
                RankedFinding(
                    kind="join_fanout_window",
                    detail=f"{detail_table}.{written_key}",
                    message=(
                        f"Joining {detail_table} on {join_key} repeats rows before "
                        "window ranking (ROW_NUMBER/RANK/DENSE_RANK), which can "
                        "crowd distinct entities out of the top-N ranks even if an "
                        "outer SELECT uses DISTINCT. Establish grain before "
                        f"joining with EXISTS, IN (SELECT {written_key} FROM "
                        f"{detail_table} ...), or a pre-deduplicated CTE."
                    ),
                )
            )
            continue

        # Direct LIMIT ranking (either on *ctx* itself, or on *outer_ctx* reading
        # *ctx* directly).
        dedup_ctx = outer_ctx if outer_ctx is not None else ctx
        has_group = bool(ctx.select.args.get("group")) or (
            outer_ctx is not None and bool(outer_ctx.select.args.get("group"))
        )
        has_distinct = bool(ctx.select.args.get("distinct")) or (
            outer_ctx is not None and bool(outer_ctx.select.args.get("distinct"))
        )

        if not has_group and not has_distinct:
            owner_hint = (
                f" ({', '.join(s.name for _, s in projected_owners)})"
                if projected_owners
                else ""
            )
            findings.append(
                RankedFinding(
                    kind="join_fanout_limit",
                    detail=f"{detail_table}.{written_key}",
                    message=(
                        f"Joining {detail_table} on {join_key} repeats each "
                        f"ranked row{owner_hint} once per matching {detail_table} "
                        f"row ({join_key} has repeated values) before LIMIT, "
                        "crowding distinct rows out of the top-N result. "
                        "Establish grain before joining with EXISTS, "
                        f"IN (SELECT {written_key} FROM {detail_table} ...), a "
                        f"pre-deduplicated CTE (SELECT DISTINCT {written_key} "
                        f"FROM {detail_table}), or deduplicate by the primary "
                        "table's identity key before ranking."
                    ),
                )
            )
            continue

        if has_group:
            val_only = _value_only_group_finding(
                ctx,
                projected_owners,
                detail_table,
                join_key,
                outer_ctx=outer_ctx,
            )
            if val_only is not None:
                findings.append(val_only)
        elif has_distinct:
            val_only = _value_only_distinct_finding(
                ctx,
                dedup_ctx,
                projected_owners,
                detail_table,
                join_key,
            )
            if val_only is not None:
                findings.append(val_only)

    return findings


def _projected_sources(ctx: _ScopeContext) -> tuple[set[str], bool]:
    """Aliases projected directly in *ctx.select*'s outputs, and whether ``*``."""
    projected: set[str] = set()
    for item in ctx.select.expressions:
        expr = _unparen(item.unalias())
        if isinstance(expr, exp.Star):
            return set(), True
        if isinstance(expr, exp.Column) and isinstance(expr.this, exp.Star):
            if expr.table and expr.table.lower() in ctx.sources:
                projected.add(expr.table.lower())
            else:
                return set(), True
            continue
        # Skip pure window-rank expressions like ROW_NUMBER() OVER (...)
        if isinstance(expr, exp.Window) and isinstance(expr.this, _WINDOW_RANK_FUNCS):
            continue
        for col in expr.find_all(exp.Column):
            if not ctx.local(col):
                continue
            # A column used solely inside an aggregate (e.g. COUNT(l.link_id))
            # does not change the row grain to the detail table.
            if col.find_ancestor(exp.AggFunc, exp.Select) is not ctx.select:
                continue
            if alias := ctx.alias_of(col):
                projected.add(alias)
    return projected, False


def _identity_covered(cols: set[str], profile: RankingProfile) -> bool:
    """Whether *cols* covers the table's identity key.

    When a declared primary key exists, require the primary key itself rather
    than any profiled-unique measure column (a float metric can have ratio 1.0
    in a sample while still being a value, not entity identity). Fall back to
    profiled unique columns only when no primary key is declared.
    """
    if profile.pk:
        return set(profile.pk) <= cols
    return bool(cols & profile.unique)


def _has_known_identity(profile: RankingProfile | None) -> bool:
    return profile is not None and (bool(profile.pk) or bool(profile.unique))


def _is_windowed_agg(agg: exp.AggFunc) -> bool:
    """Whether *agg* is a window function (e.g. ``RANK() OVER (...)`` or
    ``COUNT(*) OVER (...)``) rather than a grouping aggregate."""
    if isinstance(agg, _WINDOW_RANK_FUNCS):
        return True
    node: exp.Expression = agg
    parent = node.parent
    while isinstance(parent, exp.Paren):
        node = parent
        parent = node.parent
    if isinstance(parent, exp.Filter) and parent.this is node:
        node = parent
        parent = node.parent
        while isinstance(parent, exp.Paren):
            node = parent
            parent = node.parent
    return isinstance(parent, exp.Window) and parent.this is node


def _select_has_local_aggregate(select: exp.Select) -> bool:
    """Whether *select* computes a grouping aggregate in SELECT, HAVING, QUALIFY, or ORDER BY."""
    parts: list[exp.Expression] = list(select.expressions)
    if having := select.args.get("having"):
        parts.append(having.this)
    if qualify := select.args.get("qualify"):
        parts.append(qualify.this)
    if order := select.args.get("order"):
        parts.extend(order.expressions)
    for part in parts:
        for agg in part.find_all(exp.AggFunc):
            if agg.find_ancestor(exp.Select) is select and not _is_windowed_agg(agg):
                return True
    return False


def _value_only_group_finding(
    ctx: _ScopeContext,
    projected_owners: list[tuple[str, _Source]],
    detail_table: str,
    join_key: str,
    outer_ctx: _ScopeContext | None = None,
) -> RankedFinding | None:
    """Refuse GROUP BY that omits a projected owner's known identity key.

    Skip intentional aggregate-group rankings (e.g. ``SELECT o.label,
    COUNT(l.link_id) AS n ... GROUP BY o.label ORDER BY n DESC LIMIT 3``) where
    GROUP BY defines the aggregation grain rather than deduplicating raw rows.
    """
    if _select_has_local_aggregate(ctx.select) or (
        outer_ctx is not None and _select_has_local_aggregate(outer_ctx.select)
    ):
        return None
    for alias, owner in projected_owners:
        profile = ctx.profile(owner.name, owner.schema)
        if not _has_known_identity(profile):
            continue
        assert profile is not None
        grouped_cols = set(ctx.grouped.get(alias) or set())
        if outer_ctx is not None and outer_ctx.select.args.get("group"):
            grouped_cols |= _outer_mapped_columns(
                outer_ctx, ctx, alias, _group_by_expressions(outer_ctx.select)
            )
        if not _identity_covered(grouped_cols, profile):
            key_desc = (
                ", ".join(profile.pk) if profile.pk else sorted(profile.unique)[0]
            )
            return RankedFinding(
                kind="value_only_dedup",
                detail=f"{owner.name}.{key_desc}",
                message=(
                    f"Grouping without {owner.name}'s identity key ({key_desc}) "
                    f"after joining {detail_table} on {join_key} deduplicates by "
                    "value instead of identity, which collapses distinct "
                    f"{owner.name} rows that share the same metric value. "
                    f"Include {key_desc} in GROUP BY or establish grain before "
                    "joining with EXISTS, IN (SELECT ...), or a pre-deduplicated CTE."
                ),
            )
    return None


def _value_only_distinct_finding(
    ctx: _ScopeContext,
    dedup_ctx: _ScopeContext,
    projected_owners: list[tuple[str, _Source]],
    detail_table: str,
    join_key: str,
) -> RankedFinding | None:
    """Refuse SELECT DISTINCT (or DISTINCT ON) that omits the owner's identity key."""
    distinct_node = dedup_ctx.select.args.get("distinct")
    distinct_on = (
        list(distinct_node.args["on"].expressions)
        if isinstance(distinct_node, exp.Distinct) and distinct_node.args.get("on")
        else None
    )
    target_exprs = (
        distinct_on
        if distinct_on is not None
        else [e.unalias() for e in dedup_ctx.select.expressions]
    )

    for alias, owner in projected_owners:
        profile = ctx.profile(owner.name, owner.schema)
        if not _has_known_identity(profile):
            continue
        assert profile is not None
        if dedup_ctx is ctx:
            cols, has_owner_star = _bare_owner_columns(target_exprs, ctx, alias)
        else:
            has_owner_star = _select_has_star(dedup_ctx.select) and _owner_star_in(
                ctx, alias
            )
            cols = _outer_mapped_columns(dedup_ctx, ctx, alias, target_exprs)
        if has_owner_star or _identity_covered(cols, profile):
            continue
        key_desc = ", ".join(profile.pk) if profile.pk else sorted(profile.unique)[0]
        return RankedFinding(
            kind="value_only_dedup",
            detail=f"{owner.name}.{key_desc}",
            message=(
                f"SELECT DISTINCT omits {owner.name}'s identity key ({key_desc}) "
                f"after joining {detail_table} on {join_key}. Deduplicating by "
                "value collapses distinct rows that share the same metric value. "
                f"Include {key_desc} in the selection or establish grain before "
                "joining with EXISTS, IN (SELECT ...), or a pre-deduplicated CTE."
            ),
        )
    return None


def _bare_owner_columns(
    exprs: list[exp.Expression], ctx: _ScopeContext, alias: str
) -> tuple[set[str], bool]:
    cols: set[str] = set()
    for expr in exprs:
        u = _unparen(expr)
        if isinstance(u, exp.Star):
            return cols, True
        if isinstance(u, exp.Column) and isinstance(u.this, exp.Star):
            if not u.table or u.table.lower() == alias:
                return cols, True
            continue
        if isinstance(u, exp.Column) and ctx.alias_of(u) == alias:
            cols.add(u.name.lower())
    return cols, False


def _owner_star_in(ctx: _ScopeContext, alias: str) -> bool:
    for item in ctx.select.expressions:
        u = _unparen(item.unalias())
        if isinstance(u, exp.Star):
            return True
        if isinstance(u, exp.Column) and isinstance(u.this, exp.Star):
            if not u.table or u.table.lower() == alias:
                return True
    return False


def _outer_mapped_columns(
    outer_ctx: _ScopeContext,
    inner_ctx: _ScopeContext,
    owner_alias: str,
    outer_exprs: list[exp.Expression],
) -> set[str]:
    """Map columns referenced in *outer_exprs* back to *owner_alias* in *inner_ctx*."""
    inner_outputs = _derived_output_map(inner_ctx.select)
    cols: set[str] = set()
    for expr in outer_exprs:
        u = _unparen(expr)
        if isinstance(u, exp.Star) or (
            isinstance(u, exp.Column) and isinstance(u.this, exp.Star)
        ):
            inner_cols, _ = _bare_owner_columns(
                [e.unalias() for e in inner_ctx.select.expressions],
                inner_ctx,
                owner_alias,
            )
            cols |= inner_cols
            continue
        if not isinstance(u, exp.Column):
            continue
        mapped = inner_outputs.get(u.name.lower())
        if mapped is not None:
            m = _unparen(mapped)
            if isinstance(m, exp.Column) and inner_ctx.alias_of(m) == owner_alias:
                cols.add(m.name.lower())
    return cols


def _group_by_expressions(select: exp.Select) -> list[exp.Expression]:
    group = select.args.get("group")
    if not group:
        return []
    outputs = _derived_output_map(select)
    result: list[exp.Expression] = []
    for item in group.expressions:
        result.append(_resolve_select_ref(item, select, outputs, lambda _c: None))
    return result


# -- bounded ranking & window helpers ----------------------------------------


def _single_derived_source(ctx: _ScopeContext) -> Scope | None:
    if len(ctx.sources) != 1:
        return None
    source = next(iter(ctx.sources.values()))
    if source.scope is not None and isinstance(source.scope.expression, exp.Select):
        return source.scope
    return None


def _resolve_order_expressions(
    order: exp.Order, select: exp.Select
) -> list[exp.Expression]:
    outputs = _derived_output_map(select)
    exprs: list[exp.Expression] = []
    for item in order.expressions:
        target = item.this if isinstance(item, exp.Ordered) else item
        resolved = _resolve_select_ref(target, select, outputs, lambda _c: None)
        exprs.append(resolved)
    return exprs


def _resolve_select_ref(
    node: exp.Expression,
    select: exp.Select,
    outputs: dict[str, exp.Expression],
    alias_of: Callable[[exp.Column], str | None],
) -> exp.Expression:
    node = _unparen(node)
    if isinstance(node, exp.Literal) and node.is_int:
        position = int(node.this) - 1
        if 0 <= position < len(select.expressions):
            return _unparen(select.expressions[position].unalias())
    if (
        isinstance(node, exp.Column)
        and not node.table
        and alias_of(node) is None
        and node.name.lower() in outputs
    ):
        return _unparen(outputs[node.name.lower()])
    return node


def _bounded_windows_in_qualify(
    select: exp.Select, qualify: exp.Qualify
) -> list[exp.Window]:
    condition = qualify.this
    bounded: list[exp.Window] = []
    # Direct window function inside QUALIFY (e.g. QUALIFY ROW_NUMBER() OVER (...) <= 3)
    for win in condition.find_all(exp.Window):
        if isinstance(win.this, _WINDOW_RANK_FUNCS) and win.args.get("order"):
            if _is_upper_bound_on_window(condition, win):
                bounded.append(win)
    # Aliased window function in SELECT referenced in QUALIFY (e.g. QUALIFY rn <= 3)
    for item in select.expressions:
        expr = _unparen(item.unalias())
        if (
            item.alias
            and isinstance(expr, exp.Window)
            and isinstance(expr.this, _WINDOW_RANK_FUNCS)
            and expr.args.get("order")
            and _is_upper_bound_on_column(condition, None, item.alias.lower())
        ):
            bounded.append(expr)
    return bounded


def _bounded_windows_from_outer(
    inner_select: exp.Select, source_alias: str, outer_where: exp.Expression
) -> list[exp.Window]:
    bounded: list[exp.Window] = []
    for item in inner_select.expressions:
        expr = _unparen(item.unalias())
        if (
            item.alias
            and isinstance(expr, exp.Window)
            and isinstance(expr.this, _WINDOW_RANK_FUNCS)
            and expr.args.get("order")
            and _is_upper_bound_on_column(
                outer_where, source_alias.lower(), item.alias.lower()
            )
        ):
            bounded.append(expr)
    return bounded


def _window_order_expressions(
    windows: list[exp.Window], select: exp.Select
) -> list[exp.Expression]:
    exprs: list[exp.Expression] = []
    for win in windows:
        order = win.args.get("order")
        if order is not None:
            exprs.extend(_resolve_order_expressions(order, select))
    return exprs


def _is_upper_bound_on_window(condition: exp.Expression, window: exp.Window) -> bool:
    target_sql = window.sql().lower()
    return _condition_has_upper_bound(
        condition, lambda node: _unparen(node).sql().lower() == target_sql
    )


def _is_upper_bound_on_column(
    condition: exp.Expression, source_alias: str | None, col_name: str
) -> bool:
    def matches(node: exp.Expression) -> bool:
        u = _unparen(node)
        if not isinstance(u, exp.Column) or u.name.lower() != col_name:
            return False
        if not u.table or source_alias is None:
            return True
        return u.table.lower() == source_alias

    return _condition_has_upper_bound(condition, matches)


def _condition_has_upper_bound(
    condition: exp.Expression, matcher: Callable[[exp.Expression], bool]
) -> bool:
    for conjunct in _conjuncts(condition):
        c = _unparen(conjunct)
        if isinstance(c, (exp.LTE, exp.LT, exp.EQ)):
            if matcher(c.this) and _is_constant(c.expression):
                return True
        if isinstance(c, (exp.GTE, exp.GT, exp.EQ)):
            if (
                c.expression is not None
                and matcher(c.expression)
                and _is_constant(c.this)
            ):
                return True
        if isinstance(c, exp.Between):
            if matcher(c.this) and _is_constant(c.args.get("high")):
                return True
        if isinstance(c, exp.In):
            values = c.expressions or []
            if (
                not c.args.get("query")
                and values
                and matcher(c.this)
                and all(_is_constant(v) for v in values)
            ):
                return True
    return False


def _is_constant(node: exp.Expression | None) -> bool:
    return node is not None and not node.find(exp.Column, exp.Select, exp.Subquery)


def _derived_output_map(select: exp.Select) -> dict[str, exp.Expression]:
    outputs: dict[str, exp.Expression] = {}
    for item in select.expressions:
        unaliased = _unparen(item.unalias())
        if item.alias:
            outputs[item.alias.lower()] = unaliased
        elif isinstance(unaliased, exp.Column) and not isinstance(
            unaliased.this, exp.Star
        ):
            outputs[unaliased.name.lower()] = unaliased
    return outputs


def _derived_column_expr(select: exp.Select, col_name: str) -> exp.Expression | None:
    outputs = _derived_output_map(select)
    if col_name.lower() in outputs:
        return outputs[col_name.lower()]
    if _select_has_star(select):
        return exp.Column(this=exp.to_identifier(col_name))
    return None


def _select_has_star(select: exp.Select) -> bool:
    for item in select.expressions:
        u = _unparen(item.unalias())
        if isinstance(u, exp.Star) or (
            isinstance(u, exp.Column) and isinstance(u.this, exp.Star)
        ):
            return True
    return False


def _unparen(node: exp.Expression) -> exp.Expression:
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def _bare(node: exp.Expression) -> exp.Expression:
    while isinstance(node, (exp.Paren, exp.Cast, exp.TryCast)):
        node = node.this
    return node


def _conjuncts(condition: exp.Expression) -> list[exp.Expression]:
    condition = _unparen(condition)
    if isinstance(condition, exp.And):
        return _conjuncts(condition.this) + _conjuncts(condition.expression)
    return [condition]


# -- post-execution row backstop ---------------------------------------------


def _is_null_value(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _is_star_output(expr: exp.Expression) -> bool:
    u = _unparen(expr.unalias())
    return isinstance(u, exp.Star) or (
        isinstance(u, exp.Column) and isinstance(u.this, exp.Star)
    )


def _is_unambiguous_result_name(name: str, lower_to_actual: dict[str, str]) -> bool:
    """Whether *name* appears in *lower_to_actual* without any ``__<n>`` duplicates."""
    if name not in lower_to_actual:
        return False
    prefix = f"{name}__"
    return not any(
        k.startswith(prefix) and k[len(prefix) :].isdigit() for k in lower_to_actual
    )


def _source_column_width(src: Any, catalog: _Columns, depth: int = 0) -> int | None:
    if depth >= _MAX_DERIVED_DEPTH:
        return None
    if isinstance(src, exp.Table) and src.name:
        cols = catalog.columns(src.name, src.db or None)
        return len(cols) if cols is not None else None
    if isinstance(src, Scope) and isinstance(src.expression, exp.Select):
        total = 0
        for item in src.expression.expressions:
            if _is_star_output(item):
                w = _select_star_width(item, src, catalog, depth + 1)
                if w is None:
                    return None
                total += w
            else:
                total += 1
        return total
    return None


def _select_star_width(
    star_expr: exp.Expression,
    scope: Scope,
    catalog: _Columns,
    depth: int = 0,
) -> int | None:
    if depth >= _MAX_DERIVED_DEPTH:
        return None
    u = _unparen(star_expr.unalias())
    if isinstance(u, exp.Star):
        if u.args.get("except_") or u.args.get("replace") or u.args.get("rename"):
            return None
        select = scope.expression
        if isinstance(select, exp.Select):
            for join in select.args.get("joins") or []:
                if join.args.get("using") or (join.kind or "").upper() == "NATURAL":
                    return None
        total = 0
        for _alias, (_node, src) in scope.selected_sources.items():
            w = _source_column_width(src, catalog, depth + 1)
            if w is None:
                return None
            total += w
        return total
    if isinstance(u, exp.Column) and isinstance(u.this, exp.Star):
        if (
            u.this.args.get("except_")
            or u.this.args.get("replace")
            or u.this.args.get("rename")
        ):
            return None
        target = (u.table or "").lower()
        for alias, (_node, src) in scope.selected_sources.items():
            if alias.lower() == target:
                return _source_column_width(src, catalog, depth + 1)
        return None
    return None


def _positional_key_with_stars(
    idx: int,
    outputs: list[exp.Expression],
    row_keys: list[str],
    statement: exp.Select | None,
    catalog: _Columns | None,
) -> str | None:
    """Resolve output *idx* when ``*`` appears on both sides using catalog widths."""
    if statement is None or catalog is None:
        return None
    try:
        scopes = traverse_scope(statement)
    except Exception:  # noqa: BLE001
        return None
    if not scopes:
        return None
    root = scopes[-1]
    if root.expression is not statement:
        return None
    offset = 0
    total = 0
    for i, expr in enumerate(outputs):
        if _is_star_output(expr):
            w = _select_star_width(expr, root, catalog)
            if w is None:
                return None
        else:
            w = 1
        if i == idx:
            offset = total
        total += w
    if total == len(row_keys) and 0 <= offset < len(row_keys):
        return row_keys[offset]
    return None


def _result_key_for_output(
    idx: int,
    out_name: str | None,
    outputs: list[exp.Expression],
    row_keys: list[str],
    lower_to_actual: dict[str, str],
    statement: exp.Select | None = None,
    catalog: _Columns | None = None,
) -> str | None:
    """Resolve output expression *idx* to its key in *row_keys*.

    Prefer positional mapping whenever no ``*`` shifts the index, so duplicate
    output aliases (e.g. ``score`` and ``score__2``) map to the exact column.
    When ``*`` appears on both sides of *idx*, compute exact star widths from
    *catalog* (verified against ``len(row_keys)``) and fall back to *out_name*
    only when it has no ``__<n>`` duplicates in *row_keys*.
    """
    if not any(_is_star_output(e) for e in outputs[: idx + 1]) and 0 <= idx < len(
        row_keys
    ):
        return row_keys[idx]
    if not any(_is_star_output(e) for e in outputs[idx:]):
        pos = len(row_keys) - (len(outputs) - idx)
        if 0 <= pos < len(row_keys):
            return row_keys[pos]
    exact = _positional_key_with_stars(idx, outputs, row_keys, statement, catalog)
    if exact is not None:
        return exact
    if out_name is not None and _is_unambiguous_result_name(out_name, lower_to_actual):
        return lower_to_actual[out_name]
    return None


def _output_display_name(out: exp.Expression) -> str | None:
    out_expr = _unparen(out.unalias())
    if out.alias:
        return out.alias.lower()
    if isinstance(out_expr, exp.Column) and not isinstance(out_expr.this, exp.Star):
        return out_expr.name.lower()
    return None


def _is_non_null_coalesce(expr: exp.Expression) -> bool:
    return isinstance(expr, exp.Coalesce) and any(
        isinstance(_unparen(a), exp.Literal)
        for a in [expr.this, *(expr.expressions or [])]
        if a is not None
    )


def _match_expr_to_row_key(
    raw: exp.Expression,
    outputs: list[exp.Expression],
    row_keys: list[str],
    lower_to_actual: dict[str, str],
    statement: exp.Select | None = None,
    catalog: _Columns | None = None,
) -> str | None:
    # 1. Resolve unqualified ORDER BY names against output aliases across the
    #    entire projection before matching source expressions (explicit aliases
    #    take precedence over unaliased display names, matching SQL semantics).
    if isinstance(raw, exp.Column) and not raw.table:
        target_name = raw.name.lower()
        for idx, out in enumerate(outputs):
            if out.alias and out.alias.lower() == target_name:
                return _result_key_for_output(
                    idx,
                    target_name,
                    outputs,
                    row_keys,
                    lower_to_actual,
                    statement,
                    catalog,
                )
        for idx, out in enumerate(outputs):
            out_name = _output_display_name(out)
            if not out.alias and out_name == target_name:
                return _result_key_for_output(
                    idx,
                    out_name,
                    outputs,
                    row_keys,
                    lower_to_actual,
                    statement,
                    catalog,
                )

    # 2. Exact expression match against projected expressions.
    raw_key = _expr_key(raw, None)
    for idx, out in enumerate(outputs):
        out_expr = _unparen(out.unalias())
        out_name = _output_display_name(out)
        if raw_key == _expr_key(out_expr, None):
            return _result_key_for_output(
                idx, out_name, outputs, row_keys, lower_to_actual, statement, catalog
            )

    # 3. Qualifier-compatible column match against projected expressions.
    if isinstance(raw, exp.Column):
        for idx, out in enumerate(outputs):
            out_expr = _unparen(out.unalias())
            out_name = _output_display_name(out)
            if (
                isinstance(out_expr, exp.Column)
                and raw.name.lower() == out_expr.name.lower()
                and (
                    not raw.table
                    or not out_expr.table
                    or raw.table.lower() == out_expr.table.lower()
                )
            ):
                return _result_key_for_output(
                    idx,
                    out_name,
                    outputs,
                    row_keys,
                    lower_to_actual,
                    statement,
                    catalog,
                )

    # 4. Star-projected fallback when the column was exposed via `*`.
    if isinstance(raw, exp.Column) and any(_is_star_output(e) for e in outputs):
        col_name = raw.name.lower()
        if _is_unambiguous_result_name(col_name, lower_to_actual):
            return lower_to_actual[col_name]
    return None


def _top_level_order_keys(
    statement: exp.Select,
    row_keys: list[str],
    catalog: _Columns | None = None,
) -> list[str]:
    """Output keys in *row_keys* corresponding to top-level bounded ORDER BY."""
    order = statement.args.get("order")
    limit = statement.args.get("limit")
    if order is None or limit is None:
        return []

    lower_to_actual = {k.lower(): k for k in row_keys}
    outputs = list(statement.expressions)
    matched: list[str] = []

    for item in order.expressions:
        raw = _unparen(item.this if isinstance(item, exp.Ordered) else item)
        # Resolve ordinal ORDER BY positions (e.g. ORDER BY 2) before skipping literals.
        if isinstance(raw, exp.Literal) and raw.is_int:
            pos = int(raw.this) - 1
            if 0 <= pos < len(outputs) and not any(
                _is_star_output(e) for e in outputs[: pos + 1]
            ):
                target_expr = _unparen(outputs[pos].unalias())
                if _is_non_null_order_helper(target_expr) or _is_non_null_coalesce(
                    target_expr
                ):
                    continue
                key = _result_key_for_output(
                    pos,
                    _output_display_name(outputs[pos]),
                    outputs,
                    row_keys,
                    lower_to_actual,
                    statement,
                    catalog,
                )
                if key is not None and key not in matched:
                    matched.append(key)
            elif 0 <= pos < len(row_keys) and row_keys[pos] not in matched:
                matched.append(row_keys[pos])
            continue
        if _is_non_null_order_helper(raw) or _is_non_null_coalesce(raw):
            continue
        found_key = _match_expr_to_row_key(
            raw, outputs, row_keys, lower_to_actual, statement, catalog
        )
        if found_key is not None and found_key not in matched:
            matched.append(found_key)
    return matched


def _top_level_window_order_keys(
    statement: exp.Select,
    row_keys: list[str],
    catalog: _Columns | None = None,
) -> tuple[bool, list[str]]:
    """``(is_bounded_window, output_keys)`` for a top-level window-ranked query."""
    lower_to_actual = {k.lower(): k for k in row_keys}
    outputs = list(statement.expressions)
    bounded_windows: list[tuple[exp.Window, exp.Select]] = []

    if qualify := statement.args.get("qualify"):
        for win in _bounded_windows_in_qualify(statement, qualify):
            bounded_windows.append((win, statement))
    elif where := statement.args.get("where"):
        try:
            scopes = traverse_scope(statement)
        except Exception:  # noqa: BLE001
            logger.debug(
                "ranked_evidence: could not scope query for window order keys",
                exc_info=True,
            )
            return False, []
        root = scopes[-1] if scopes else None
        if root is not None and isinstance(root.expression, exp.Select):
            for alias, (_node, src) in root.selected_sources.items():
                if isinstance(src, Scope) and isinstance(src.expression, exp.Select):
                    for win in _bounded_windows_from_outer(
                        src.expression, alias, where.this
                    ):
                        bounded_windows.append((win, src.expression))

    if not bounded_windows:
        return False, []

    matched: list[str] = []
    for win, owner_select in bounded_windows:
        for raw in _window_order_expressions([win], owner_select):
            u = _unparen(raw)
            if _is_non_null_order_helper(u) or _is_non_null_coalesce(u):
                continue
            if owner_select is statement:
                key = _match_expr_to_row_key(
                    u, outputs, row_keys, lower_to_actual, statement, catalog
                )
                if key is not None and key not in matched:
                    matched.append(key)
                continue
            # Map inner ordering expression through inner projection names, then
            # through the outer SELECT's output aliases (e.g. measured_delta AS delta).
            inner_names: list[str] = []
            u_key = _expr_key(u, None)
            for out in owner_select.expressions:
                out_expr = _unparen(out.unalias())
                out_name = _output_display_name(out)
                if out_name is None:
                    continue
                if _expr_key(out_expr, None) == u_key or (
                    isinstance(u, exp.Column)
                    and isinstance(out_expr, exp.Column)
                    and u.name.lower() == out_expr.name.lower()
                    and (
                        not u.table
                        or not out_expr.table
                        or u.table.lower() == out_expr.table.lower()
                    )
                ):
                    if out_name not in inner_names:
                        inner_names.append(out_name)
            if (
                not inner_names
                and isinstance(u, exp.Column)
                and _select_has_star(owner_select)
            ):
                inner_names.append(u.name.lower())
            for inner_name in inner_names:
                probe_col = exp.Column(this=exp.to_identifier(inner_name))
                key = _match_expr_to_row_key(
                    probe_col, outputs, row_keys, lower_to_actual, statement, catalog
                )
                if key is not None and key not in matched:
                    matched.append(key)
    return True, matched


def _observed_duplicate_identity(
    statement: exp.Select,
    rows: list[dict[str, Any]],
    catalog: _Columns,
    profiles: ProfileLookup,
) -> RankedFinding | None:
    """Detect repeated primary/unique keys in returned rows of a joined top-N query."""
    if len(rows) < 2:
        return None
    try:
        scopes = traverse_scope(statement)
    except Exception:  # noqa: BLE001
        logger.debug(
            "ranked_evidence: could not scope query for duplicate identity check",
            exc_info=True,
        )
        return None
    if not scopes:
        return None
    root = scopes[-1]
    if not isinstance(root.expression, exp.Select):
        return None

    cache: dict[tuple[str, str | None], RankingProfile | None] = {}

    def cached(name: str, schema: str | None) -> RankingProfile | None:
        key = (name.lower(), (schema or "").lower() or None)
        if key not in cache:
            cache[key] = profiles(name, schema)
        return cache[key]

    root_ctx = _ScopeContext(root, catalog, cached)
    join_ctx: _ScopeContext | None = None
    if len(root_ctx.sources) >= 2:
        join_ctx = root_ctx
    elif inner_scope := _single_derived_source(root_ctx):
        inner_ctx = _ScopeContext(inner_scope, catalog, cached)
        if len(inner_ctx.sources) >= 2:
            join_ctx = inner_ctx

    if join_ctx is None:
        return None

    projected, has_star = _projected_sources(join_ctx)
    if has_star or len(projected) != 1:
        return None
    owner_alias = next(iter(projected))
    owner = join_ctx.sources.get(owner_alias)
    if owner is None or not owner.physical:
        return None

    profile = cached(owner.name, owner.schema)
    if not _has_known_identity(profile):
        return None
    assert profile is not None

    # Map owner columns -> output column names in rows[0].
    row_keys = list(rows[0].keys())
    lower_to_actual = {k.lower(): k for k in row_keys}
    outputs = list(statement.expressions)
    col_to_row_key: dict[str, str] = {}
    inner_outputs = (
        _derived_output_map(join_ctx.select) if join_ctx is not root_ctx else {}
    )
    for idx, item in enumerate(outputs):
        u = _unparen(item.unalias())
        if isinstance(u, exp.Column) and not isinstance(u.this, exp.Star):
            out_name = item.alias.lower() if item.alias else u.name.lower()
            actual = _result_key_for_output(
                idx,
                out_name,
                outputs,
                row_keys,
                lower_to_actual,
                statement,
                catalog,
            )
            if actual is None:
                continue
            if join_ctx is root_ctx:
                if root_ctx.alias_of(u) != owner_alias:
                    continue
                col_to_row_key.setdefault(u.name.lower(), actual)
            else:
                mapped = inner_outputs.get(u.name.lower())
                if mapped is not None:
                    m = _unparen(mapped)
                    if (
                        isinstance(m, exp.Column)
                        and join_ctx.alias_of(m) == owner_alias
                    ):
                        col_to_row_key.setdefault(m.name.lower(), actual)
                else:
                    col_to_row_key.setdefault(u.name.lower(), actual)

    candidate_keys: list[tuple[str, ...]] = (
        [profile.pk] if profile.pk else [(ucol,) for ucol in sorted(profile.unique)]
    )

    for key_cols in candidate_keys:
        if not all(c in col_to_row_key for c in key_cols):
            continue
        seen: set[tuple[Any, ...]] = set()
        for row in rows:
            vals = tuple(row.get(col_to_row_key[c]) for c in key_cols)
            if all(_is_null_value(v) for v in vals):
                continue
            if vals in seen:
                key_desc = ", ".join(key_cols)
                return RankedFinding(
                    kind="duplicate_identity_observed",
                    detail=f"{owner.name}.{key_desc}",
                    message=(
                        f"The returned ranked rows repeat {owner.name}'s identity "
                        f"key ({key_desc}), indicating a join multiplied rows "
                        "before ranking and can crowd distinct rows out of the "
                        "top-N slots. Establish grain before joining with EXISTS, "
                        "IN (SELECT ...), a pre-deduplicated CTE, or deduplicate "
                        f"by {key_desc} before ranking."
                    ),
                )
            seen.add(vals)
    return None


def result_rejection(
    ctx: ToolContext,
    connector: SQLDatabase,
    catalog: _Columns,
    statement: exp.Expression | None,
    sql: str,
    db_response: QueryResponse,
    resubmit: str = "submit this version",
) -> str | None:
    """Post-execution backstop for returned NULL ordering values or duplicate keys.

    Catches unprofiled tables where static checks could not prove nullability or
    join repeats. Holds back a SQL text at most once and caches ``db_response``
    in ``ctx.empty_result_checked`` so an unchanged resubmission never re-runs.
    """
    if (
        not config.ranked_evidence_check_enabled()
        or ctx.last_answer_attempt
        or statement is None
        or not isinstance(statement, exp.Select)
        or sql in ctx.ranked_evidence_refused
    ):
        return None

    rows = answer_synthesis.rows_from_result(db_response.result)
    if not rows:
        return None
    row_keys = list(rows[0].keys())
    if not row_keys:
        return None

    order_keys = _top_level_order_keys(statement, row_keys, catalog)
    is_bounded_window, window_keys = _top_level_window_order_keys(
        statement, row_keys, catalog
    )
    is_bounded = bool(
        (
            statement.args.get("order") is not None
            and statement.args.get("limit") is not None
        )
        or is_bounded_window
    )
    if not is_bounded:
        return None

    findings: list[RankedFinding] = []
    if not question_includes_missing(ctx.question, ctx.evidence):
        checked_keys = list(dict.fromkeys([*order_keys, *window_keys]))
        for key in checked_keys:
            if any(_is_null_value(row.get(key)) for row in rows):
                findings.append(
                    RankedFinding(
                        kind="null_padding_observed",
                        detail=key,
                        message=(
                            f"The returned top-N rows include NULL in ordering "
                            f"column {key}, padding the ranked slots. Filter "
                            f"{key} IS NOT NULL before ranking unless missing "
                            "values are explicitly requested."
                        ),
                    )
                )

    database_name = getattr(connector, "database_name", None)
    try:
        profiles = ranking_profiles(ctx, database_name)
        dup_finding = _observed_duplicate_identity(statement, rows, catalog, profiles)
        if dup_finding is not None:
            findings.append(dup_finding)
    except Exception:  # noqa: BLE001 — backstop must never break submission
        logger.debug("ranked_evidence: post-exec identity check failed", exc_info=True)

    if not findings:
        return None

    ctx.ranked_evidence_refused.add(sql)
    ctx.empty_result_checked[statement.sql()] = (connector, db_response)
    return (
        "Not accepted. The ranked result contains padded or repeated rows:\n- "
        f"{_listed(findings)}\nIf this result is intentional, {resubmit} again unchanged."
    )


# -- catalog lookup and tool integration -------------------------------------


class CatalogRankingProfiles:
    """:data:`ProfileLookup` over the catalog the episode's SQL checks loaded."""

    def __init__(self, schemas: dict[str, Any]) -> None:
        self._schemas = schemas

    def __call__(self, table: str, schema: str | None) -> RankingProfile | None:
        ids = []
        for key, owner in self._schemas.items():
            if schema and (key or "").lower() != schema.lower():
                continue
            frame = getattr(owner, "tables_df", None)
            if frame is None or "id" not in frame or "table_name" not in frame:
                continue
            rows = frame.loc[frame["table_name"].str.lower() == table.lower(), "id"]
            ids += [str(i) for i in rows if i]
        if len(ids) != 1:
            return None
        row = fetch_table_ranking_profile(ids[0])
        return RankingProfile.from_catalog(row) if row else None


def ranking_profiles(ctx: ToolContext, database_name: str | None) -> ProfileLookup:
    """The ranking profiles of *database_name*'s tables from the loaded catalog."""
    return CatalogRankingProfiles(ctx.schemas.get(database_name) or {})


def safe_find_ranked_issues(
    statement: exp.Expression,
    catalog: _Columns,
    ctx: ToolContext,
    database_name: str | None,
) -> list[RankedFinding]:
    """:func:`find_ranked_issues`, where a failing lookup finds nothing."""
    if not config.ranked_evidence_check_enabled():
        return []
    try:
        return find_ranked_issues(
            statement,
            catalog,
            ranking_profiles(ctx, database_name),
            include_missing=question_includes_missing(ctx.question, ctx.evidence),
        )
    except Exception:  # noqa: BLE001
        logger.warning("ranked_evidence check failed; not applied", exc_info=True)
        return []


def _listed(findings: list[RankedFinding]) -> str:
    return "\n- ".join(f.describe() for f in findings[:_MAX_REPORTED])


def submit_refusal(
    ctx: ToolContext,
    findings: list[RankedFinding],
    sql: str,
    resubmit: str = "submit this version",
) -> str | None:
    """Why ``submit`` refuses *sql*, the first time only; ``None`` to accept it."""
    if (
        not config.ranked_evidence_check_enabled()
        or not findings
        or ctx.last_answer_attempt
        or sql in ctx.ranked_evidence_refused
    ):
        return None
    ctx.ranked_evidence_refused.add(sql)
    return (
        "Not accepted. This ranked query can pad or distort its top-N results:\n- "
        f"{_listed(findings)}\nIf this query is intentional, {resubmit} again unchanged."
    )


def run_sql_hint(findings: list[RankedFinding], limit: int) -> str:
    """A note of at most *limit* chars for ``run_sql``'s result; it only warns."""
    if not config.ranked_evidence_check_enabled() or not findings or limit < 2:
        return ""
    hint = (
        "\n\nNote: this ranked query can pad or distort its top-N results:\n- "
        f"{_listed(findings)}"
    )
    return hint if len(hint) <= limit else hint[: limit - 1] + "…"
