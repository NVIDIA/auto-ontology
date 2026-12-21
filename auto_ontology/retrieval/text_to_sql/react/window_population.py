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
``QUALIFY`` counts as the post-window restriction), windows whose value
never reaches the answer (an unused CTE, a semi-join),
a display condition written as a semi-join inside the window's scope,
a repeated filter compared across a rename (the repeat is compared as
text with qualifiers dropped), and an unqualified correlated reference
inside a subquery that has its own ``FROM`` (assumed to bind there).
Set-operation branches are read as roots.
Grouped queries are read: ``WHERE`` and ``HAVING`` both run before a
grouped window. Named windows resolve to their definition's partition.
An order-by frame aggregate is read like any other window aggregate.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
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
class PopulationPredicate:
    """What kind of population a narrowing filter defines, if any.

    The kind is kept, not collapsed to a bool: ``units > 0`` defines the
    positive population and ``units <> 0`` the nonzero one, and only the
    qualifier the question names can establish either. The filtered
    column is kept too: "paid" is a property of a price column, not of
    any column that happens to be positive, while "positive" and
    "nonzero" describe the measured column itself.
    """

    kind: str = "other"
    value: str = ""
    column: str = ""
    on_measure: bool = False


@dataclass(frozen=True)
class ShrunkWindow:
    """One window aggregate narrowed before it, with nothing after it."""

    window: str
    filters: tuple[str, ...]
    measure: str = "other"
    post_limit: bool = False
    predicates: tuple[PopulationPredicate, ...] = ()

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
    def __init__(self, statement: exp.Expression) -> None:
        self.statement = statement
        self.selects = list(statement.find_all(exp.Select))
        self.cte_bodies: dict[str, exp.Expression] = {}
        for cte in statement.find_all(exp.CTE):
            self.cte_bodies[cte.alias.lower()] = cte.this
        # The name a consumer sees each output column under, by
        # position. A column list (``w(department, displayed_min)``)
        # overrides the inner aliases; without one the first branch's
        # output names apply to every set-operation branch. ``None``
        # is unresolvable: a list whose count does not match, or a
        # star under a list.
        self.exposed: dict[int, tuple[str, ...] | None] = {}
        for cte in statement.find_all(exp.CTE):
            self._register_exposed(cte.this, cte.args.get("alias"))
        for select in self.selects:
            roots: list[exp.Expression] = []
            from_clause = select.args.get("from_")
            if from_clause:
                roots.append(from_clause.this)
            roots += [join.this for join in select.args.get("joins") or []]
            for root in roots:
                if isinstance(root, exp.Subquery):
                    self._register_exposed(root.this, root.args.get("alias"))
        # Two graphs, two questions. Row flow (_inputs, inner joins
        # only): which filters narrow a window's input rows. Value flow
        # (_value_inputs, every join side): which selects carry a
        # window's value towards the answer. A left-joined source's
        # filters do not narrow the outer rows, but its window value
        # still reaches the answer when projected.
        self.consumers: dict[int, list[exp.Select]] = {}
        self.value_consumers: dict[int, list[exp.Select]] = {}
        for select in self.selects:
            for source in self._inputs(select):
                self.consumers.setdefault(id(source), []).append(select)
            for source in self._value_inputs(select):
                self.value_consumers.setdefault(id(source), []).append(select)
        self.roots = _root_selects(statement)
        # Later set-operation branches take their column names from the
        # first branch by position, so a window there cannot be
        # followed by name; treat it as reaching.
        self.later_branches: set[int] = set()
        for node in statement.find_all(exp.SetOperation):
            branches = _root_selects(node)
            self.later_branches |= {id(b) for b in branches[1:]}
        # Selects whose values can reach the answer: the roots,
        # everything feeding them through FROM/JOIN, and scalar
        # subqueries in their projections (their value is shown). A
        # semi-join subquery or an unused CTE is not on that path.
        self.answer_path: set[int] = set()
        self.scalar_roots: set[int] = set()
        self.scalar_enclosing: dict[int, list[exp.Select]] = {}
        stack = list(self.roots)
        while stack:
            select = stack.pop()
            if id(select) in self.answer_path:
                continue
            self.answer_path.add(id(select))
            stack += self._value_inputs(select)
            for proj in select.expressions:
                for sub in proj.find_all(exp.Subquery):
                    for scalar in _root_selects(sub.this):
                        self.scalar_roots.add(id(scalar))
                        self.scalar_enclosing.setdefault(id(scalar), []).append(select)
                        stack.append(scalar)

    def _register_exposed(
        self, body: exp.Expression, alias: exp.Expression | None
    ) -> None:
        branches = _root_selects(body)
        if not branches:
            return
        columns = alias.args.get("columns") if alias else None
        if columns:
            names = tuple(column.name.lower() for column in columns)
            for branch in branches:
                if len(branch.expressions) != len(names) or any(
                    _is_star(proj) for proj in branch.expressions
                ):
                    self.exposed[id(branch)] = None
                else:
                    self.exposed[id(branch)] = names
            return
        names = tuple(
            ""
            if _is_star(proj)
            else (proj.alias if isinstance(proj, exp.Alias) else proj.name).lower()
            for proj in branches[0].expressions
        )
        for branch in branches:
            self.exposed[id(branch)] = names

    def _exposed_name(self, select: exp.Select, index: int) -> str | None:
        """The name a consumer sees *select*'s *index*-th output under.

        ``None`` when a column list makes it unresolvable; the caller
        treats that as untrackable, never as absent.
        """
        if id(select) in self.exposed:
            names = self.exposed[id(select)]
            if names is None or index >= len(names):
                return None
            return names[index]
        proj = select.expressions[index]
        if _is_star(proj):
            return ""
        return (proj.alias if isinstance(proj, exp.Alias) else proj.name).lower()

    def _feeding(self, select: exp.Select) -> frozenset[int]:
        """Selects whose rows feed *select*, itself included."""
        seen: set[int] = set()
        stack = [select]
        while stack:
            current = stack.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            stack += self._inputs(current)
        return frozenset(seen)

    def candidates(self) -> list[ShrunkWindow]:
        found: list[ShrunkWindow] = []
        for select in self.selects:
            if id(select) in self.answer_path:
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
        feeding = self._feeding(select)
        found = []
        for window in windows:
            partition = self._equated_partition(
                select, _partition_columns(window, select)
            )
            partition_names = _targets(partition)
            measured = _targets(_measured_column_objs(window))
            direct = _targets(_direct_measured_column_objs(window))

            if not self._reaches_answer(window, select):
                continue
            narrowing_pairs = [
                (conjunct, origin)
                for conjunct, origin in pre
                if _narrows(
                    conjunct,
                    lambda col, origin=origin: self._is_partition(
                        col, origin, select, partition, partition_names, feeding
                    ),
                )
                and not self._is_null_guard(conjunct, origin, select, direct, feeding)
            ]
            # The aggregate's own FILTER narrows only itself.
            narrowing_pairs += [
                (c, select)
                for c in _filter_conjuncts(window)
                if _narrows(
                    c,
                    lambda col: self._is_partition(
                        col, select, select, partition, partition_names, feeding
                    ),
                )
                and not self._is_null_guard(c, select, select, direct, feeding)
            ]
            narrowing = tuple(dict.fromkeys(c.sql() for c, _ in narrowing_pairs))
            if not narrowing:
                continue
            if self._restricted_after(select, post, narrowing, frozenset(measured)):
                continue
            found.append(
                ShrunkWindow(
                    window.sql(),
                    narrowing,
                    _MEASURE_OF.get(type(_aggregate(window)), "other"),
                    self._has_limit(select),
                    tuple(
                        _predicate_kind(
                            c,
                            lambda col, origin=origin: self._renames_to(
                                col, origin, select, direct, feeding
                            ),
                        )
                        for c, origin in narrowing_pairs
                    ),
                )
            )
        return found

    # -- filters before the window -------------------------------------

    def _pre_conjuncts(
        self, select: exp.Select, depth: int, seen: frozenset[int] = frozenset()
    ) -> list[tuple[exp.Expression, exp.Select]]:
        """Conjuncts before *select*'s windows, with the select each lives in.

        The origin matters for lineage: a filter inside a source that
        renames the partition column (``department AS d``) is judged
        against that source's projections, not the outer select's.
        """
        conjuncts: list[tuple[exp.Expression, exp.Select]] = []
        for key in ("where", "having"):
            clause = select.args.get(key)
            if clause:
                conjuncts += [(c, select) for c in _conjuncts(clause.this)]
        conjuncts += [(c, select) for c in self._join_conjuncts(select)]
        if depth < _MAX_SOURCE_DEPTH:
            for source in self._inputs(select):
                if id(source) not in seen:
                    conjuncts += self._pre_conjuncts(
                        source, depth + 1, seen | {id(select)}
                    )
        return conjuncts

    def _equated_partition(
        self, select: exp.Select, partition: list[exp.Column]
    ) -> list[exp.Column]:
        """Partition columns closed over this select's column equalities.

        ``FROM w z JOIN w a ON z.d = a.d`` partitions by ``z.d`` and
        ``a.d`` alike, so a whole-partition filter on either binding
        keeps whole partitions. Equalities in intermediate selects
        are not read; that stays a conservative hold.
        """
        conjuncts: list[exp.Expression] = []
        where = select.args.get("where")
        if where:
            conjuncts += _conjuncts(where.this)
        for join in select.args.get("joins") or []:
            if (join.args.get("side") or "").upper() in ("LEFT", "RIGHT", "FULL"):
                continue
            if join.args.get("on"):
                conjuncts += _conjuncts(join.args["on"])
        expanded = list(partition)
        changed = True
        while changed:
            changed = False
            for conjunct in conjuncts:
                if not (
                    isinstance(conjunct, exp.EQ)
                    and isinstance(conjunct.this, exp.Column)
                    and isinstance(conjunct.expression, exp.Column)
                ):
                    continue
                for known, other in (
                    (conjunct.this, conjunct.expression),
                    (conjunct.expression, conjunct.this),
                ):
                    if _covered(known, expanded) and not _covered(other, expanded):
                        expanded.append(other)
                        changed = True
        return expanded

    def _is_partition(
        self,
        column: exp.Column,
        origin: exp.Select,
        select: exp.Select,
        partition: list[exp.Column],
        partition_names: dict[str, frozenset[str]],
        feeding: frozenset[int],
    ) -> bool:
        if origin is select:
            return _covered(column, partition)
        return self._renames_to(column, origin, select, partition_names, feeding)

    def _is_null_guard(
        self,
        conjunct: exp.Expression,
        origin: exp.Select,
        select: exp.Select,
        direct: dict[str, frozenset[str]],
        feeding: frozenset[int],
    ) -> bool:
        if not isinstance(conjunct, exp.Not):
            return False
        node = conjunct.this
        return (
            isinstance(node, exp.Is)
            and isinstance(node.expression, exp.Null)
            and isinstance(node.this, exp.Column)
            and self._renames_to(node.this, origin, select, direct, feeding)
        )

    def _renames_to(
        self,
        column: exp.Column,
        origin: exp.Select,
        select: exp.Select,
        targets: dict[str, frozenset[str]],
        feeding: frozenset[int],
    ) -> bool:
        """Whether *column*, written in *origin*, is a *targets* column of
        *select* after following bare-projection renames up the source
        chain (``department AS d``, or a column list's exposed name).

        This proves an exemption, so every path must land: every
        binding a consumer knows the source by (a self-join has two),
        and every consumer feeding *select*. One binding landing on
        the target while another drops the column, or lands on a
        namesake, proves nothing.
        """
        if not targets:
            return False
        if origin is select:
            qualifiers = targets.get(column.name.lower())
            return qualifiers is not None and (
                not qualifiers or not column.table or column.table.lower() in qualifiers
            )

        def path(
            current: exp.Select,
            names: frozenset[str],
            qualifier: str,
            first: bool,
            seen: frozenset[int],
        ) -> bool:
            if id(current) in seen:
                return False
            seen = seen | {id(current)}
            renamed: set[str] = set()
            for index, projection in enumerate(current.expressions):
                proj = (
                    projection.this if isinstance(projection, exp.Alias) else projection
                )
                if isinstance(proj, exp.Star):
                    # A bare * projects every column, unless a column
                    # list renames them by a position we cannot read.
                    if self.exposed.get(id(current), ()) is not None:
                        renamed |= names
                    continue
                if isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                    if self.exposed.get(id(current), ()) is None:
                        continue
                    if (
                        proj.table.lower() == qualifier
                        or (not first and not qualifier)
                        or (
                            first
                            and not qualifier
                            and len(current.args.get("joins") or []) == 0
                        )
                    ):
                        renamed |= names
                    continue
                if not isinstance(proj, exp.Column):
                    continue
                if proj.name.lower() not in names:
                    continue
                if not _qualifier_matches(qualifier, proj, current):
                    continue
                alias = self._exposed_name(current, index)
                if alias:
                    renamed.add(alias)
            if not renamed:
                return False
            consumers = [
                consumer
                for consumer in self.consumers.get(id(current), [])
                if id(consumer) in feeding
            ]
            if not consumers:
                return False
            for consumer in consumers:
                aliases = self._aliases_of(current, consumer) or {None}
                for alias in aliases:
                    if consumer is select:
                        if not any(
                            name in targets
                            and (not targets[name] or alias in targets[name])
                            for name in renamed
                        ):
                            return False
                    elif not path(
                        consumer, frozenset(renamed), alias or "", False, seen
                    ):
                        return False
            return True

        return path(
            origin,
            frozenset({column.name.lower()}),
            column.table.lower(),
            True,
            frozenset(),
        )

    def _aliases_of(self, source: exp.Select, consumer: exp.Select) -> set[str]:
        """Every name *consumer* knows *source* by (a self-join has two)."""
        roots: list[exp.Expression] = []
        from_clause = consumer.args.get("from_")
        if from_clause:
            roots.append(from_clause.this)
        for join in consumer.args.get("joins") or []:
            roots.append(join.this)
        aliases: set[str] = set()
        for root in roots:
            if isinstance(root, exp.Subquery) and any(
                branch is source for branch in _root_selects(root.this)
            ):
                if root.alias:
                    aliases.add(root.alias.lower())
            if isinstance(root, exp.Table):
                body = self.cte_bodies.get(root.name.lower())
                if body is not None and any(
                    branch is source for branch in _root_selects(body)
                ):
                    aliases.add((root.alias or root.name).lower())
        return aliases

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

    def _value_inputs(self, select: exp.Select) -> list[exp.Select]:
        """Sources whose values *select* can carry, whatever the join side."""
        return self._inputs(select, all_joins=True)

    def _references(
        self, consumer: exp.Select, names: frozenset[str], aliases: set[str]
    ) -> list[exp.Column]:
        """Columns in *consumer* referencing *names* of its source.

        A correlated reference inside a scalar or EXISTS subquery
        counts: ``(SELECT w.m)`` shows ``w``'s value. A reference
        shadowed by an intervening select's own binding does not, and
        neither does one inside a CTE body or a derived table, which
        are sources judged as consumers in their own right.
        """
        matching = []
        for col in consumer.find_all(exp.Column):
            if col.name.lower() not in names:
                continue
            node = col.parent
            shadowed = False
            while node is not None and node is not consumer:
                if isinstance(node, exp.CTE) or (
                    isinstance(node, exp.Subquery)
                    and isinstance(node.parent, (exp.From, exp.Join))
                ):
                    shadowed = True
                    break
                if isinstance(node, exp.Select):
                    bound: set[str] = set()
                    roots: list[exp.Expression] = []
                    from_clause = node.args.get("from_")
                    if from_clause:
                        roots.append(from_clause.this)
                    roots += [join.this for join in node.args.get("joins") or []]
                    for root in roots:
                        if isinstance(root, (exp.Table, exp.Subquery)) and root.alias:
                            bound.add(root.alias.lower())
                        elif isinstance(root, exp.Table):
                            bound.add(root.name.lower())
                    if col.table and col.table.lower() in bound:
                        shadowed = True
                        break
                    if not col.table and bound:
                        shadowed = True
                        break
                node = node.parent
            if shadowed or node is not consumer:
                continue
            if not col.table or col.table.lower() in aliases:
                matching.append(col)
        return matching

    def _reaches_answer(self, window: exp.Window, select: exp.Select) -> bool:
        """Whether *window*'s value can affect the answer rows or values.

        A window in a root select does. Otherwise its projection name
        must be referenced, directly or through renames and stars, by
        consumers on the answer path; a reference outside a projection
        (WHERE, ORDER BY, QUALIFY) affects which rows are shown. An
        unused CTE, or a window column nobody projects, never reaches.
        """
        if any(select is root for root in self.roots) or (
            id(select) in self.scalar_roots
        ):
            return True
        carried = {
            self._exposed_name(select, index)
            for index, proj in enumerate(select.expressions)
            if any(node is window for node in proj.find_all(exp.Window))
        }
        if (
            not carried
            or "" in carried
            or None in carried
            or id(select) in self.later_branches
        ):
            # Outside the projection (ORDER BY, QUALIFY, ...), or
            # projected without a name we can follow (a column-alias
            # list, a later set-operation branch): reached unless
            # proved otherwise, never dropped for an untrackable name.
            return True
        stack = [(select, frozenset(carried), frozenset())]
        while stack:
            current, names, seen = stack.pop()
            if id(current) in seen:
                continue
            seen = seen | {id(current)}
            for consumer in self.value_consumers.get(id(current), []):
                if id(consumer) not in self.answer_path:
                    continue
                aliases = self._aliases_of(current, consumer)
                matching = self._references(consumer, names, aliases)
                stars = [
                    proj
                    for proj in consumer.expressions
                    if isinstance(
                        proj.this if isinstance(proj, exp.Alias) else proj, exp.Star
                    )
                    or (
                        isinstance(proj, exp.Column)
                        and isinstance(proj.this, exp.Star)
                        and (not proj.table or proj.table.lower() in aliases)
                    )
                ]
                if any(consumer is root for root in self.roots) or (
                    id(consumer) in self.scalar_roots
                ):
                    if matching or stars:
                        return True
                    continue
                projected = {
                    id(col)
                    for proj in consumer.expressions
                    for col in proj.find_all(exp.Column)
                }
                if any(id(col) not in projected for col in matching):
                    return True
                carried_on: set[str] = set()
                if stars:
                    if self.exposed.get(id(consumer), ()) is None:
                        return True
                    carried_on |= names
                for index, proj in enumerate(consumer.expressions):
                    if any(
                        id(col) in {id(c) for c in proj.find_all(exp.Column)}
                        for col in matching
                    ):
                        exposed = self._exposed_name(consumer, index)
                        if exposed is None:
                            return True
                        carried_on.add(exposed)
                if carried_on:
                    stack.append((consumer, frozenset(carried_on), seen))
        return False

    def _inputs(self, select: exp.Select, all_joins: bool = False) -> list[exp.Select]:
        """CTEs and derived tables in *select*'s own FROM/JOIN, only.

        A subquery in the SELECT list or WHERE is not a source feeding
        the window, however its own filters read. Outer joins are
        excluded for row flow (their filters do not narrow the outer
        rows) and included for value flow.
        """
        roots: list[exp.Expression] = []
        from_clause = select.args.get("from_")
        if from_clause:
            roots.append(from_clause.this)
        for join in select.args.get("joins") or []:
            if not all_joins and (join.args.get("side") or "").upper() in (
                "LEFT",
                "RIGHT",
                "FULL",
            ):
                continue
            roots.append(join.this)
        inputs: list[exp.Select] = []
        for root in roots:
            if isinstance(root, exp.Subquery):
                # A set-operation body contributes its branch selects.
                inputs += _root_selects(root.this)
            elif isinstance(root, exp.Table):
                body = self.cte_bodies.get(root.name.lower())
                if body is not None:
                    inputs += [
                        branch for branch in _root_selects(body) if branch is not select
                    ]
        return list({id(s): s for s in inputs}.values())

    # -- restrictions after the window ---------------------------------

    def _post_conjuncts(self, select: exp.Select) -> list[exp.Expression]:
        """WHERE conjuncts of selects reading *select*'s output, transitively."""
        conjuncts: list[exp.Expression] = []
        seen: set[int] = set()
        stack = list(self.value_consumers.get(id(select), []))
        while stack:
            consumer = stack.pop()
            if id(consumer) in seen or id(consumer) not in self.answer_path:
                continue
            seen.add(id(consumer))
            if id(consumer) in self.scalar_roots:
                # Its WHERE/LIMIT picks the shown value; the enclosing
                # select's restriction is the one after the window.
                stack += self.scalar_enclosing.get(id(consumer), [])
                continue
            for key in ("where", "having"):
                clause = consumer.args.get(key)
                if clause:
                    conjuncts += _conjuncts(clause.this)
            conjuncts += self._join_conjuncts(consumer)
            stack += self.value_consumers.get(id(consumer), [])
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
        stack = list(self.value_consumers.get(id(select), []))
        while stack:
            consumer = stack.pop()
            if id(consumer) in seen or id(consumer) not in self.answer_path:
                continue
            seen.add(id(consumer))
            if id(consumer) in self.scalar_roots:
                # Its WHERE/LIMIT picks the shown value; the enclosing
                # select's restriction is the one after the window.
                stack += self.scalar_enclosing.get(id(consumer), [])
                continue
            if consumer.args.get("qualify"):
                return True
            stack += self.value_consumers.get(id(consumer), [])
        return False

    def _has_limit(self, select: exp.Select) -> bool:
        """A LIMIT on the window's select or an answer-path consumer.

        A scalar subquery's LIMIT picks one shown value; it is not the
        top-N display restriction.
        """
        if select.args.get("limit"):
            return True
        seen: set[int] = set()
        stack = list(self.value_consumers.get(id(select), []))
        while stack:
            consumer = stack.pop()
            if id(consumer) in seen or id(consumer) not in self.answer_path:
                continue
            seen.add(id(consumer))
            if id(consumer) in self.scalar_roots:
                # Its WHERE/LIMIT picks the shown value; the enclosing
                # select's restriction is the one after the window.
                stack += self.scalar_enclosing.get(id(consumer), [])
                continue
            if consumer.args.get("limit"):
                return True
            stack += self.value_consumers.get(id(consumer), [])
        return False

    def _local(self, node: exp.Expression, select: exp.Select) -> bool:
        return node.find_ancestor(exp.Select) is select


def _root_selects(statement: exp.Expression) -> list[exp.Select]:
    """The statement's own selects; set-operation branches are roots."""
    if isinstance(statement, exp.Select):
        return [statement]
    if isinstance(statement, exp.SetOperation):
        return _root_selects(statement.this) + _root_selects(statement.expression)
    if isinstance(statement, exp.Subquery):
        return _root_selects(statement.this)
    return []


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


def _narrows(conjunct: exp.Expression, covered: Callable[[exp.Column], bool]) -> bool:
    """Whether *conjunct* can remove rows from within a partition.

    Judged by the columns it reads outside any subquery: a conjunct
    reading only partition columns keeps or drops whole partitions.
    A conjunct reading no column (a correlated EXISTS) is not judged.
    """
    columns = [
        c for c in conjunct.find_all(exp.Column) if not _inside_subquery(c, conjunct)
    ]
    return any(not covered(column) for column in columns)


def _qualifier_matches(
    qualifier: str, projection: exp.Column, origin: exp.Select
) -> bool:
    """Whether a column qualified by *qualifier* and a bare *projection*
    of *origin* are one column. Qualified on both sides, the qualifiers
    must agree. A qualified column against an unqualified projection
    matches only when *origin* reads one table, so the name cannot
    belong to a join partner.
    """
    if qualifier and projection.table:
        return qualifier == projection.table.lower()
    if qualifier:
        return len(origin.args.get("joins") or []) == 0
    return True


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
    except sqlglot.errors.SqlglotError:
        logger.debug("window population: could not normalize %r", sql, exc_info=True)
        return " ".join(sql.lower().split())
    for column in parsed.find_all(exp.Column):
        column.set("table", None)
        column.set("db", None)
        column.set("catalog", None)
    return " ".join(parsed.sql().lower().split())


def _is_star(projection: exp.Expression) -> bool:
    node = projection.this if isinstance(projection, exp.Alias) else projection
    return isinstance(node, exp.Star) or (
        isinstance(node, exp.Column) and isinstance(node.this, exp.Star)
    )


def _targets(columns: list[exp.Column]) -> dict[str, frozenset[str]]:
    """Column name -> qualifiers it is written with (empty: unqualified)."""
    targets: dict[str, set[str]] = {}
    for column in columns:
        targets.setdefault(column.name.lower(), set())
        if column.table:
            targets[column.name.lower()].add(column.table.lower())
    return {name: frozenset(q) for name, q in targets.items()}


def _measured_column_objs(window: exp.Window) -> list[exp.Column]:
    agg = _aggregate(window)
    if isinstance(agg, exp.Count) and isinstance(agg.this, exp.Star):
        return []
    return list(agg.find_all(exp.Column))


def _direct_measured_column_objs(window: exp.Window) -> list[exp.Column]:
    """The aggregate's direct argument column, for the null guard.

    ``COUNT(*)`` has none: it counts rows, so ``x IS NOT NULL`` before
    it changes the count and is never a guard. ``COUNT(DISTINCT x)``
    unwraps to ``x``, which the aggregate already ignores when NULL.
    """
    agg = _aggregate(window)
    if isinstance(agg, exp.Count) and isinstance(agg.this, exp.Star):
        return []
    arg = agg.this
    if isinstance(arg, exp.Distinct) and len(arg.expressions) == 1:
        arg = arg.expressions[0]
    return [arg] if isinstance(arg, exp.Column) else []


def _predicate_kind(
    conjunct: exp.Expression,
    is_measured: Callable[[exp.Column], bool] | None = None,
) -> PopulationPredicate:
    """The population *conjunct* defines, by kind and column.

    ``price > 0`` is the paid population, ``units > 0`` the positive
    one, ``units <> 0`` the nonzero one, ``status = 'active'`` the
    active one, a bare boolean column its own name. A threshold like
    ``price > 100``, a reversed ``0 > price``, and anything
    unrecognised define no named population: kind ``other``, which
    no qualifier establishes.
    """

    def make(kind: str, value: str, column: exp.Column | None) -> PopulationPredicate:
        return PopulationPredicate(
            kind,
            value,
            column.name.lower() if column else "",
            bool(column is not None and is_measured and is_measured(column)),
        )

    if isinstance(conjunct, exp.Column):
        name = conjunct.name.lower()
        return make("flag", re.sub(r"^(is|has)_", "", name), conjunct)
    if (
        isinstance(conjunct, exp.Is)
        and isinstance(conjunct.this, exp.Column)
        and isinstance(conjunct.expression, exp.Boolean)
        and conjunct.expression.this
    ):
        name = conjunct.this.name.lower()
        return make("flag", re.sub(r"^(is|has)_", "", name), conjunct.this)
    if isinstance(conjunct, exp.Not):
        node = conjunct.this
        if (
            isinstance(node, exp.Is)
            and isinstance(node.expression, exp.Null)
            and isinstance(node.this, exp.Column)
        ):
            return make("not_null", node.this.name.lower(), node.this)
        return PopulationPredicate()
    ops = {exp.GT: "gt", exp.LT: "lt", exp.NEQ: "ne", exp.EQ: "eq"}
    op = ops.get(type(conjunct))
    if op is None:
        return PopulationPredicate()
    column, value = conjunct.this, conjunct.expression
    if isinstance(value, exp.Column) and isinstance(column, (exp.Literal, exp.Boolean)):
        column, value = value, column
        op = {"gt": "lt", "lt": "gt"}.get(op, op)
    if op == "eq" and isinstance(column, exp.Column) and isinstance(value, exp.Boolean):
        if not value.this:
            return PopulationPredicate()
        name = column.name.lower()
        return make("flag", re.sub(r"^(is|has)_", "", name), column)
    if not isinstance(column, exp.Column) or not isinstance(value, exp.Literal):
        return PopulationPredicate()
    if op == "eq":
        if value.name.lower() == "true":
            name = column.name.lower()
            return make("flag", re.sub(r"^(is|has)_", "", name), column)
        return make("eq_literal", value.name.lower(), column)
    try:
        if float(value.name) != 0:
            return PopulationPredicate()
    except ValueError:
        return PopulationPredicate()
    return make(f"{op}_zero", "", column)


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


_BROAD_WORDS = frozenset(
    {"all", "every", "whole", "entire", "overall", "full", "complete"}
)
# "Paid" and its kin describe a price column; "positive" and
# "nonzero" describe the measured column. One set cannot serve both:
# ``units > 0`` under "all paid courses" narrows by the wrong column.
_PAID_QUALIFIERS = frozenset({"paid", "priced", "billable"})
_PAYMENT_COLUMN_PARTS = frozenset({"price", "fee", "cost", "charge", "tuition"})


def _qualifiers(measure_phrase: str) -> frozenset[str]:
    """Qualifier words the phrase names: "all paid online courses"
    gives {paid, online}, "all courses" gives {}. Every broad word's
    run counts ("for every department across all paid courses"); the
    head noun is dropped, the run stops at a preposition, and a run
    naming both sides ("all paid and unpaid courses") establishes
    nothing."""
    words = re.findall(r"[a-z-]+", measure_phrase.lower())
    qualifiers: set[str] = set()
    for index, word in enumerate(words):
        if word not in _BROAD_WORDS:
            continue
        run = []
        for following in words[index + 1 :]:
            if not run and following in ("of", "the"):
                continue
            if following in (
                "across",
                "over",
                "among",
                "for",
                "of",
                "with",
                "by",
                "in",
                "from",
                "at",
                "per",
                "that",
            ):
                break
            run.append(following)
        if any(
            w in ("and", "or", "not")
            or w in ("unpaid", "inactive", "unavailable")
            or (w.startswith("non-") and w != "non-zero")
            for w in run
        ):
            continue
        if len(run) > 1:
            qualifiers |= set(run[:-1])
    return frozenset(qualifiers)


def _established(predicate: PopulationPredicate, qualifiers: frozenset[str]) -> bool:
    """Whether the named qualifiers define this predicate's population.

    Paid/priced/billable need a payment column (a ``price``/``fee``/
    ``cost``/``charge``/``tuition`` part, or the qualifier itself as
    in ``amount_paid``); positive/nonzero need the filter on the
    measured column itself. Kind alone establishes nothing.
    """
    if predicate.kind == "gt_zero":
        if "positive" in qualifiers and predicate.on_measure:
            return True
        paid = qualifiers & _PAID_QUALIFIERS
        parts = frozenset(re.split(r"[^a-z]+", predicate.column))
        return bool(paid) and bool(parts & (_PAYMENT_COLUMN_PARTS | paid))
    if predicate.kind == "ne_zero":
        return bool(qualifiers & {"nonzero", "non-zero"}) and predicate.on_measure
    if predicate.kind in ("eq_literal", "flag"):
        return predicate.value in qualifiers
    return False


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
        # A top-N LIMIT restricts after the window, so a filter before
        # it that defines the population the question names ("all paid
        # courses", ``price > 0``; "all active courses",
        # ``status = 'active'``) is not held. Every narrowing filter
        # must be established that way: dropping rows on any column
        # changes the measure, so a filter on a column the aggregate
        # does not read, a display threshold, or a predicate kind the
        # qualifier does not define (``> 0`` under "all nonzero") is
        # the display restriction moved before the measure, and held.
        and not (
            f.post_limit
            and contract.display_kind == "top_n"
            and f.predicates
            and all(
                _established(predicate, _qualifiers(contract.measure_phrase))
                for predicate in f.predicates
            )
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
        # Accepted unresolved; the caller stamps that on the submission
        # it actually accepts, so a later check rejecting this attempt
        # leaves no stale flag behind.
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


def accepted_unresolved(ctx: ToolContext, findings: list[ShrunkWindow]) -> bool:
    """Whether *findings* would hold, but this is the last attempt.

    Pure: the caller attaches the result to the accepted submission.
    """
    return bool(ctx.last_answer_attempt and _held(ctx, findings))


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
