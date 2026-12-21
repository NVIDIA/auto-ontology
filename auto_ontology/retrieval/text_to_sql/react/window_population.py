# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Window aggregates a pre-window filter narrows: the ``submit`` check.

``SELECT units, MIN(units) OVER (PARTITION BY department) FROM courses
WHERE units > (SELECT AVG(units) FROM courses)`` returns the right rows
with the wrong minimum when the question names the department minimum
over all courses and only restricts which rows are shown: ``WHERE`` runs
before the window, so the minimum is read from the shown rows alone.

A same-SELECT filter is not by itself evidence of that mistake. The same
SQL is correct when the user names the filtered set as the measure's
input, and an eligibility filter before the window is correct when the
display restriction sits outside it. So a query is held only when both
halves are proved (see :mod:`.window_scope` for the question's half):

- the question explicitly measures over a wider population than it shows;
- the SQL narrows the window's population before it (a same-SELECT
  ``WHERE`` or ``HAVING``, an inner join's ``ON``, the aggregate's own
  ``FILTER``, or a filter in a CTE or derived table feeding the window)
  and restricts nothing after it. A correct query under that contract
  must restrict rows after the measure, so "narrowed before, nothing
  after" is wrong whatever the eligibility filter was. Repeating the
  same filter after the window does not count as restricting after it.

An unclear contract never holds; it earns a neutral ``run_sql`` hint.
A filtered-input contract earns nothing. A held query stays held on
resubmission, however it is reworded, until the shape changes; only the
episode's last answer attempt is accepted, marked unresolved, because
refusing it would leave no answer at all.

Not read: ``QUALIFY`` and ``DISTINCT`` (both run after the window; a
``QUALIFY`` counts as the post-window restriction), set-operation
branches, and a
display condition written as a semi-join inside the window's scope.
Grouped queries are read: ``WHERE`` and ``HAVING`` both run before a
grouped window. Named windows resolve to their definition's partition.
An order-by frame aggregate is read like any other window aggregate.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from auto_ontology.retrieval.text_to_sql.react import config, window_scope
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext

logger = logging.getLogger(__name__)

_MAX_REPORTED = 5
_MAX_DESCRIBE_PART_CHARS = 300
_MAX_LISTED_FILTERS = 3
_MAX_SOURCE_DEPTH = 8


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _clip_middle(text: str, limit: int) -> str:
    """*text* clipped to *limit* chars, keeping its start and its end."""
    if len(text) <= limit:
        return text
    if limit < 3:
        return _clip(text, limit)
    head = limit // 2
    return text[:head] + "…" + text[-(limit - head - 1) :]


# Ranking and navigation functions are not aggregates, but sqlglot files
# them under ``AggFunc``; excluded explicitly. ``First`` and ``Last`` stay.
_NON_AGGREGATE_WINDOW_FUNCS = (
    exp.Rank,
    exp.DenseRank,
    exp.Ntile,
    exp.CumeDist,
    exp.PercentRank,
    exp.Lag,
    exp.Lead,
    exp.FirstValue,
    exp.LastValue,
    exp.NthValue,
)

_MEASURE_OF = {
    exp.Min: "min",
    exp.Max: "max",
    exp.Avg: "avg",
    exp.Sum: "sum",
    exp.Count: "count",
}


@dataclass(frozen=True)
class ShrunkWindow:
    """One window aggregate narrowed before it, with nothing after it."""

    window: str
    filters: tuple[str, ...]
    measure: str = "other"
    post_limit: bool = False
    narrows_measured: bool = False

    @property
    def fingerprint(self) -> str:
        return self.window + "|" + "|".join(sorted(self.filters))

    def describe(self) -> str:
        window = _clip_middle(self.window, _MAX_DESCRIBE_PART_CHARS)
        shown = self.filters[:_MAX_LISTED_FILTERS]
        filters = ", ".join(f"`{_clip(f, _MAX_DESCRIBE_PART_CHARS)}`" for f in shown)
        if len(self.filters) > len(shown):
            filters += f", and {len(self.filters) - len(shown)} more"
        return (
            f"{window} is computed after a filter that narrows its "
            f"population ({filters}), and nothing restricts rows after it. "
            "Compute the window in a CTE or derived table over the wider "
            "population first (keeping any population-defining filter "
            "inside it), then apply the display filter outside it."
        )


def find_shrunk_windows(statement: exp.Expression) -> list[ShrunkWindow]:
    """Window aggregates narrowed before them, with no restriction after.

    Shape only: whether a finding may hold a submission depends on the
    question's contract, which :func:`submit_refusal` reads.
    """
    try:
        return _Check(statement).candidates()
    except Exception:  # noqa: BLE001 — a shape we cannot read is not a finding
        logger.debug("window population: could not read the query", exc_info=True)
        return []


class _Check:
    def __init__(self, statement: exp.Expression):
        self.statement = statement
        self.selects = list(statement.find_all(exp.Select))
        self.ctes: dict[str, exp.Select] = {}
        for cte in statement.find_all(exp.CTE):
            if isinstance(cte.this, exp.Select):
                self.ctes[cte.alias.lower()] = cte.this
        # Consumer graph: which selects read each select's output.
        self.consumers: dict[int, list[exp.Select]] = {}
        for select in self.selects:
            for source in self._inputs(select):
                self.consumers.setdefault(id(source), []).append(select)
        # Selects on the output path: the statement's own select and
        # everything feeding it. A scalar subquery reading a CTE is not
        # on that path, so its filters restrict nothing shown.
        self.output_path: set[int] = set()
        root = statement if isinstance(statement, exp.Select) else None
        stack = [root] if root is not None else []
        while stack:
            select = stack.pop()
            if id(select) in self.output_path:
                continue
            self.output_path.add(id(select))
            stack += self._inputs(select)

    def candidates(self) -> list[ShrunkWindow]:
        found: list[ShrunkWindow] = []
        for select in self.selects:
            found += self._in_select(select)
        return list(dict.fromkeys(found))

    def _in_select(self, select: exp.Select) -> list[ShrunkWindow]:
        windows = [
            node
            for node in select.find_all(exp.Window)
            if self._local(node, select)
            and isinstance(_aggregate(node), exp.AggFunc)
            and not isinstance(_aggregate(node), _NON_AGGREGATE_WINDOW_FUNCS)
            and not _is_named_definition(node)
        ]
        if not windows:
            return []
        pre = self._pre_conjuncts(select, depth=0)
        if not pre and not any(_filter_conjuncts(w) for w in windows):
            return []
        post = self._post_conjuncts(select)
        found = []
        for window in windows:
            partition = _partition_columns(window, select)
            measured = _measured_columns(window)
            narrowing = tuple(
                dict.fromkeys(
                    conjunct.sql()
                    for conjunct in pre
                    if _narrows(conjunct, partition, select)
                    and not _null_guard(conjunct, measured)
                )
            )
            # The aggregate's own FILTER narrows only itself.
            own = _filter_conjuncts(window)
            narrowing += tuple(c.sql() for c in own if _narrows(c, partition, select))
            narrowing = tuple(dict.fromkeys(narrowing))
            if not narrowing:
                continue
            if self._restricted_after(select, post, narrowing, measured):
                continue
            found.append(
                ShrunkWindow(
                    window.sql(),
                    narrowing,
                    _MEASURE_OF.get(type(_aggregate(window)), "other"),
                    self._has_limit(select),
                    any(
                        c.name.lower() in measured
                        for conjunct in pre
                        for c in conjunct.find_all(exp.Column)
                        if not _inside_subquery(c, conjunct)
                    ),
                )
            )
        return found

    # -- filters before the window -------------------------------------

    def _pre_conjuncts(
        self, select: exp.Select, depth: int, seen: frozenset[int] = frozenset()
    ) -> list[exp.Expression]:
        """Conjuncts that run before *select*'s windows, sources included."""
        conjuncts: list[exp.Expression] = []
        for key in ("where", "having"):
            clause = select.args.get(key)
            if clause:
                conjuncts += _conjuncts(clause.this)
        conjuncts += self._join_conjuncts(select)
        if depth < _MAX_SOURCE_DEPTH:
            for source in self._inputs(select):
                if id(source) not in seen:
                    conjuncts += self._pre_conjuncts(
                        source, depth + 1, seen | {id(select)}
                    )
        return conjuncts

    def _join_conjuncts(self, select: exp.Select) -> list[exp.Expression]:
        """Inner-join ``ON`` conjuncts that filter, not merely match.

        A pure equi-join between two tables matches rows; a conjunct
        reading one side only, or comparing against a value, filters
        them before the window. A left join's ``ON`` keeps left rows.
        """
        conjuncts = []
        for join in select.args.get("joins") or []:
            if (join.args.get("side") or "").upper() in ("LEFT", "RIGHT", "FULL"):
                continue
            on = join.args.get("on")
            if not on:
                continue
            for conjunct in _conjuncts(on):
                if (
                    isinstance(conjunct, exp.EQ)
                    and isinstance(conjunct.this, exp.Column)
                    and isinstance(conjunct.expression, exp.Column)
                ):
                    continue
                conjuncts.append(conjunct)
        return conjuncts

    def _inputs(self, select: exp.Select) -> list[exp.Select]:
        """CTEs and derived tables in *select*'s own FROM/JOIN, only.

        A subquery in the SELECT list or WHERE is not a source feeding
        the window, however its own filters read.
        """
        roots: list[exp.Expression] = []
        from_clause = select.args.get("from_")
        if from_clause:
            roots.append(from_clause.this)
        for join in select.args.get("joins") or []:
            if (join.args.get("side") or "").upper() in ("LEFT", "RIGHT", "FULL"):
                continue
            roots.append(join.this)
        inputs: list[exp.Select] = []
        for root in roots:
            if isinstance(root, exp.Subquery) and isinstance(root.this, exp.Select):
                inputs.append(root.this)
            elif isinstance(root, exp.Table):
                cte = self.ctes.get(root.name.lower())
                if cte is not None and cte is not select:
                    inputs.append(cte)
        return list({id(s): s for s in inputs}.values())

    # -- restrictions after the window ---------------------------------

    def _post_conjuncts(self, select: exp.Select) -> list[exp.Expression]:
        """WHERE conjuncts of selects reading *select*'s output, transitively."""
        conjuncts: list[exp.Expression] = []
        seen: set[int] = set()
        stack = list(self.consumers.get(id(select), []))
        while stack:
            consumer = stack.pop()
            if id(consumer) in seen or id(consumer) not in self.output_path:
                continue
            seen.add(id(consumer))
            for key in ("where", "having"):
                clause = consumer.args.get(key)
                if clause:
                    conjuncts += _conjuncts(clause.this)
            conjuncts += self._join_conjuncts(consumer)
            stack += self.consumers.get(id(consumer), [])
        return conjuncts

    def _restricted_after(
        self,
        select: exp.Select,
        post: list[exp.Expression],
        narrowing: tuple[str, ...],
        measured: frozenset[str] = frozenset(),
    ) -> bool:
        """Whether rows are restricted after the window, duplicates aside."""
        if select.args.get("qualify"):
            return True
        narrowed = {_normalize(f) for f in narrowing}
        if any(
            _normalize(c.sql()) not in narrowed and not _trivial(c, measured)
            for c in post
        ):
            return True
        # A consumer's QUALIFY also restricts after the window.
        seen: set[int] = set()
        stack = list(self.consumers.get(id(select), []))
        while stack:
            consumer = stack.pop()
            if id(consumer) in seen or id(consumer) not in self.output_path:
                continue
            seen.add(id(consumer))
            if consumer.args.get("qualify"):
                return True
            stack += self.consumers.get(id(consumer), [])
        return False

    def _has_limit(self, select: exp.Select) -> bool:
        """A LIMIT on the window's select or an output-path consumer."""
        if select.args.get("limit"):
            return True
        seen: set[int] = set()
        stack = list(self.consumers.get(id(select), []))
        while stack:
            consumer = stack.pop()
            if id(consumer) in seen or id(consumer) not in self.output_path:
                continue
            seen.add(id(consumer))
            if consumer.args.get("limit"):
                return True
            stack += self.consumers.get(id(consumer), [])
        return False

    def _local(self, node: exp.Expression, select: exp.Select) -> bool:
        return node.find_ancestor(exp.Select) is select


def _is_named_definition(node: exp.Window) -> bool:
    """``WINDOW w AS (...)`` parses as a Window whose ``this`` is the name."""
    return isinstance(node.this, exp.Identifier)


def _aggregate(window: exp.Window) -> exp.Expression:
    """The aggregate inside *window*, unwrapping a ``FILTER`` clause."""
    node = window.this
    if isinstance(node, exp.Filter):
        return node.this
    return node


def _filter_conjuncts(window: exp.Window) -> list[exp.Expression]:
    if isinstance(window.this, exp.Filter):
        clause = window.this.expression
        if isinstance(clause, exp.Where):
            return _conjuncts(clause.this)
    return []


def _partition_columns(window: exp.Window, select: exp.Select) -> list[exp.Column]:
    """The window's bare partition columns, named windows resolved.

    A partition item that computes from a column does not exempt a
    filter on that column. GROUP BY columns are not partitions: the
    group rows are the window's input, so filtering them narrows it.
    """
    parts = list(window.args.get("partition_by") or [])
    if not parts:
        alias = window.args.get("alias")
        name = alias.name if hasattr(alias, "name") else str(alias or "")
        for node in select.find_all(exp.Window):
            if _is_named_definition(node) and node.this.name.lower() == name.lower():
                parts = list(node.args.get("partition_by") or [])
                break
    columns = []
    for part in parts:
        if isinstance(part, exp.Paren):
            part = part.this
        if isinstance(part, exp.Column):
            columns.append(part)
    return columns


def _narrows(
    conjunct: exp.Expression, partition: list[exp.Column], select: exp.Select
) -> bool:
    """Whether *conjunct* can remove rows from within a partition.

    Judged by the columns it reads outside any subquery: a conjunct
    reading only bare partition columns keeps or drops whole partitions.
    A conjunct reading no column (a correlated EXISTS) is not judged.
    """
    # Columns inside a subquery belong to that subquery; the conjunct's
    # own outer columns are the ones with no SELECT between them and it.
    columns = [
        c for c in conjunct.find_all(exp.Column) if not _inside_subquery(c, conjunct)
    ]
    return any(not _covered(column, partition) for column in columns)


def _inside_subquery(column: exp.Column, conjunct: exp.Expression) -> bool:
    node = column.parent
    while node is not None and node is not conjunct:
        if isinstance(node, (exp.Select, exp.Subquery)):
            return True
        node = node.parent
    return False


def _covered(column: exp.Column, partition: list[exp.Column]) -> bool:
    for part in partition:
        if part.name.lower() != column.name.lower():
            continue
        if part.table and column.table and part.table.lower() != column.table.lower():
            continue
        return True
    return False


def _conjuncts(condition: exp.Expression) -> list[exp.Expression]:
    condition = condition.this if isinstance(condition, exp.Paren) else condition
    if isinstance(condition, exp.And):
        return _conjuncts(condition.this) + _conjuncts(condition.expression)
    return [condition]


def _normalize(sql: str) -> str:
    """SQL with table qualifiers dropped, so `m.units` matches `units`."""
    try:
        parsed = sqlglot.parse_one(sql)
    except Exception:  # noqa: BLE001
        return " ".join(sql.lower().split())
    for column in parsed.find_all(exp.Column):
        column.set("table", None)
        column.set("db", None)
        column.set("catalog", None)
    return " ".join(parsed.sql().lower().split())


def _measured_columns(window: exp.Window) -> frozenset[str]:
    agg = _aggregate(window)
    if isinstance(agg, exp.Count) and isinstance(agg.this, exp.Star):
        return frozenset()
    return frozenset(c.name.lower() for c in agg.find_all(exp.Column))


def _null_guard(conjunct: exp.Expression, measured: frozenset[str]) -> bool:
    """``measured IS NOT NULL``: aggregates already ignore those rows."""
    if not isinstance(conjunct, exp.Not):
        return False
    node = conjunct.this
    return (
        isinstance(node, exp.Is)
        and isinstance(node.expression, exp.Null)
        and isinstance(node.this, exp.Column)
        and node.this.name.lower() in measured
    )


def _trivial(conjunct: exp.Expression, measured: frozenset[str] = frozenset()) -> bool:
    """A conjunct that restricts nothing a window measure reads."""
    if _null_guard(conjunct, measured):
        return True
    return not list(conjunct.find_all(exp.Column))


def safe_find_shrunk_windows(statement: exp.Expression) -> list[ShrunkWindow]:
    if config.window_population_mode() == "off":
        return []
    try:
        return find_shrunk_windows(statement)
    except Exception:  # noqa: BLE001
        logger.warning("window population check failed; not applied", exc_info=True)
        return []


def _listed(findings: list[ShrunkWindow]) -> str:
    return "\n- ".join(f.describe() for f in findings[:_MAX_REPORTED])


def _held(ctx: ToolContext, findings: list[ShrunkWindow]) -> list[ShrunkWindow]:
    """Findings the question's contract allows holding."""
    if config.window_population_mode() != "hold" or not findings:
        return []
    contract = window_scope.contract(ctx)
    if contract.scope != "all":
        return []
    return [
        f
        for f in findings
        if (contract.measure == "other" or f.measure in ("other", *contract.measures))
        # A top-N LIMIT restricts after the window, so an eligibility
        # filter before it is not held; a filter on the measured column
        # itself still is, since that is the display restriction moved
        # before the measure.
        and not (
            f.post_limit and contract.display_kind == "top_n" and not f.narrows_measured
        )
    ]


def submit_refusal(
    ctx: ToolContext,
    findings: list[ShrunkWindow],
    sql: str,
    resubmit: str = "submit this version",
) -> str | None:
    """Why ``submit`` refuses *sql*, or ``None`` to accept it.

    Held only under the wider-population contract, and held every time
    the same finding is resubmitted. On the last answer attempt the
    query is accepted and marked unresolved rather than leaving the
    episode with no answer.
    """
    held = _held(ctx, findings)
    if not held:
        return None
    if ctx.last_answer_attempt:
        ctx.window_population_unresolved = True
        logger.warning("window population: accepting held query on last attempt")
        return None
    ctx.window_population_held.update(f.fingerprint for f in held)
    contract = window_scope.contract(ctx)
    head = (
        "Not accepted. The question measures over the wider population "
        f'("{contract.measure_phrase}") and only restricts which rows are '
        "shown, but this query filters before the window:\n- "
    )
    tail = (
        "\nRestructure it as above and submit that version; resubmitting "
        "this shape will be refused again."
    )
    listed = _listed(held)
    limit = config.max_observation_chars()
    if len(head) + len(listed) + len(tail) <= limit:
        return head + listed + tail
    room = max(limit - len(head) - len(tail) - 1, 0)
    return head + listed[:room] + "…" + tail


def run_sql_hint(ctx: ToolContext, findings: list[ShrunkWindow], limit: int) -> str:
    """A note of at most *limit* chars for ``run_sql``'s result.

    Strong under the wider contract, neutral when the contract is
    unclear, and nothing when the filtered set is the named input.
    """
    if config.window_population_mode() == "off" or not findings or limit < 2:
        return ""
    contract = window_scope.contract(ctx)
    if contract.scope == "displayed":
        return ""
    if contract.scope == "all":
        hint = (
            "\n\nNote: the question measures over the wider population "
            f'("{contract.measure_phrase}"), but a filter narrows this '
            f"window before it reads:\n- {_listed(findings)}"
        )
    else:
        hint = (
            "\n\nNote: a filter narrows this window aggregate's population "
            f"before it reads:\n- {_listed(findings)}\n"
            "Decide which population the question names before submitting."
        )
    return hint if len(hint) <= limit else hint[: limit - 1] + "…"
