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
a repeat written under a new name (counted as a restriction, the safe
direction), an unqualified correlated reference
inside a subquery that has its own ``FROM`` (assumed to bind there),
a nullable-side source nested inside a CTE or derived table (only the
window select's own join roots are judged per window), and an inner
join after an outer one promoting a nullable side by null-rejecting
it. Set-operation branches are read as roots. A nullable join side
narrows a window that reads its columns, and also one whose value
depends on how many times each preserved row appears (``COUNT``,
``SUM``, a positional frame); ``MIN``/``MAX`` and ``DISTINCT``
aggregates over preserved columns do not depend on that multiplicity.
Grouped queries are read: ``WHERE`` and ``HAVING`` both run before a
grouped window. Named windows resolve through their inheritance chain
to the partition and frame they copy. An order-by frame aggregate is
read like any other window aggregate; a NULL-row removal is exempt
only under a frame whose membership is decided by key values, not by
row or peer-group positions.

A finding holds only when every measure the question's phrase could
name is narrowed: a filtered window measuring a different column than
the named measure is left alone, and an ambiguous match (the named
measure may already be computed correctly elsewhere) earns a hint,
not a refusal.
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
    """One window aggregate narrowed before it, with nothing after it.

    ``names`` are the measure's identity tokens (its argument columns,
    the source columns they rename, its exposed name); ``others`` are
    ``(kind, names, fingerprint, population)`` for every other measure
    reaching the answer, fingerprint empty when that measure is not
    itself a finding. ``population`` is ``None`` when a plain
    aggregate's narrowing is not proved, else the predicates its own
    input is narrowed by: a plain aggregate is a correct alternative
    only when its population is the one the question names.
    ``statement_terms`` are the identity tokens of every
    column and alias in the statement outside the partition/group
    columns. The hold decision compares the question's measure phrase
    against all of them: kind alone does not identify a measure.
    """

    window: str
    filters: tuple[str, ...]
    measure: str = "other"
    post_limit: bool = False
    predicates: tuple[PopulationPredicate, ...] = ()
    names: frozenset[str] = frozenset()
    others: tuple[
        tuple[str, frozenset[str], str, tuple[PopulationPredicate, ...] | None], ...
    ] = ()
    statement_terms: frozenset[str] = frozenset()
    # Narrowing proved only through join multiplicity: filtering a
    # nullable side changes the value only if it can match a
    # preserved row more than once, which no schema here proves (a
    # grouped lookup never does). Such a finding advises, never holds.
    # ``predicates`` holds proved narrowing only; multiplicity and
    # FULL-join pairing evidence ride separately, typed, so a mixed
    # finding is judged per predicate, not by one collapsed bool.
    # ``filters`` stays the ordered union of every narrowing conjunct,
    # so the fingerprint is unchanged by the split.
    advise_only: bool = False
    proved_filters: tuple[str, ...] = ()
    multiplicity_predicates: tuple[PopulationPredicate, ...] = ()
    multiplicity_filters: tuple[str, ...] = ()
    pairing_predicates: tuple[PopulationPredicate, ...] = ()
    pairing_filters: tuple[str, ...] = ()

    @property
    def fingerprint(self) -> str:
        return self.window + "|" + "|".join(sorted(self.filters))

    def describe(self) -> str:
        window = _clip_middle(self.window, _MAX_DESCRIBE_PART_CHARS)
        listed = self.proved_filters or self.filters
        shown = listed[:_MAX_LISTED_FILTERS]
        filters = ", ".join(f"`{_clip(f, _MAX_DESCRIBE_PART_CHARS)}`" for f in shown)
        if len(listed) > len(shown):
            filters += f", and {len(listed) - len(shown)} more"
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
        # Two graphs, two questions. Row flow (_inputs): sources whose
        # filters remove output rows, so they narrow every window in
        # the select; a nullable join side is row flow only for a
        # window reading its columns (see _nullable_extras). Value
        # flow (_value_inputs, every join side): which selects carry a
        # window's value towards the answer. A left-joined source's
        # filters do not narrow the outer rows, but its window value
        # still reaches the answer when projected.
        self.value_consumers: dict[int, list[exp.Select]] = {}
        for select in self.selects:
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
        # Two passes: findings first, then each finding is tagged with
        # its measure identity and every other measure reaching the
        # answer, so the hold decision can tell the named measure from
        # a differently filtered one of the same kind.
        found: list[tuple[ShrunkWindow, exp.Window, exp.Select]] = []
        for select in self.selects:
            if id(select) in self.answer_path:
                found += self._in_select(select)
        if not found:
            return []
        measures = self._measures(found)
        tagged: dict[str, ShrunkWindow] = {}
        for finding, window, select in found:
            if finding.fingerprint in tagged:
                continue
            measured_columns = _measured_column_objs(window)
            window_index = next(
                (
                    i
                    for i, proj in enumerate(select.expressions)
                    if any(node is window for node in proj.find_all(exp.Window))
                ),
                None,
            )
            window_exposed = (
                self._exposed_name(select, window_index)
                if window_index is not None
                else None
            )
            others = tuple(
                (kind, names, fingerprint, population)
                for (
                    kind,
                    names,
                    fingerprint,
                    node_id,
                    owner,
                    plain,
                    exposed,
                    arg_names,
                    population,
                ) in measures
                if node_id != id(window)
                and not (
                    plain
                    and (
                        owner is select
                        or self._is_window_input(
                            measured_columns, exposed, owner, select
                        )
                        or (window_exposed and window_exposed in arg_names)
                    )
                )
            )
            # Grouping tokens anywhere in the statement identify the
            # group, not the measure: "smallest department total"
            # groups by department in an upstream CTE.
            grouped_terms: set[str] = set()
            grouped = list(_partition_columns(window, select))
            for other_select in self.selects:
                group = other_select.args.get("group")
                if group:
                    grouped += list(group.find_all(exp.Column))
            for node in self.statement.find_all(exp.Window):
                for part in node.args.get("partition_by") or []:
                    grouped += list(part.find_all(exp.Column))
            for column in grouped:
                grouped_terms |= window_scope.identity_terms(column.name)
            statement_terms = frozenset(
                term
                for column in self.statement.find_all(exp.Column)
                for term in window_scope.identity_terms(column.name)
            ) | frozenset(
                term
                for node in self.statement.find_all(exp.Alias)
                for term in window_scope.identity_terms(node.alias)
            )
            tagged[finding.fingerprint] = ShrunkWindow(
                window=finding.window,
                filters=finding.filters,
                measure=finding.measure,
                post_limit=finding.post_limit,
                predicates=finding.predicates,
                names=self._measure_names(window, select),
                others=others,
                statement_terms=statement_terms - grouped_terms,
                advise_only=finding.advise_only,
                proved_filters=finding.proved_filters,
                multiplicity_predicates=finding.multiplicity_predicates,
                multiplicity_filters=finding.multiplicity_filters,
                pairing_predicates=finding.pairing_predicates,
                pairing_filters=finding.pairing_filters,
            )
        return list(tagged.values())

    def _is_window_input(
        self,
        measured_columns: list[exp.Column],
        exposed: str,
        owner: exp.Select,
        select: exp.Select,
    ) -> bool:
        """Whether a plain aggregate is what the window measures.

        Bare-name equality is not enough: a rival ``MIN(units) AS
        units`` in a joined CTE shares the measured column's name
        without being read by the window. The measured column must
        resolve to the aggregate's select through its qualifier, or
        be unqualified with exactly one root exposing the name.
        """
        if not exposed:
            return False
        for column in measured_columns:
            if column.name.lower() != exposed:
                continue
            roots = self._roots(select)
            if column.table:
                if any(
                    _root_alias(root) == column.table.lower()
                    and any(
                        branch is owner
                        for branch in self._root_selects_of(root, select)
                    )
                    for root in roots
                ):
                    return True
                continue
            exposing = [
                root
                for root in roots
                if any(
                    self._exposed_name(branch, index) == exposed
                    for branch in self._root_selects_of(root, select)
                    for index in range(len(branch.expressions))
                )
            ]
            if len(exposing) == 1 and any(
                branch is owner for branch in self._root_selects_of(exposing[0], select)
            ):
                return True
        return False

    def _projection_shown(self, select: exp.Select, index: int) -> bool:
        """Whether a projection's value is shown in the answer.

        Stricter than reaching the answer: a plain aggregate used
        only in a consumer's WHERE filters rows but is not the
        displayed measure, so it is no rival to a narrowed window.
        The value must be carried through projections to a root or
        scalar root.
        """
        if any(select is root for root in self.roots) or (
            id(select) in self.scalar_roots
        ):
            return True
        exposed = self._exposed_name(select, index)
        if not exposed:
            return True  # untrackable name: assume shown
        stack = [(select, frozenset({exposed}), frozenset())]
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
                projected_ids = {
                    id(col)
                    for proj in consumer.expressions
                    for col in proj.find_all(exp.Column)
                }
                shown_here = stars or any(id(col) in projected_ids for col in matching)
                if any(consumer is root for root in self.roots) or (
                    id(consumer) in self.scalar_roots
                ):
                    if shown_here:
                        return True
                    continue
                carried_on: set[str] = set()
                if stars:
                    if self.exposed.get(id(consumer), ()) is None:
                        return True
                    carried_on |= names
                for proj_index, proj in enumerate(consumer.expressions):
                    if any(
                        id(col) in {id(c) for c in proj.find_all(exp.Column)}
                        for col in matching
                    ):
                        name = self._exposed_name(consumer, proj_index)
                        if name is None:
                            return True
                        carried_on.add(name)
                if carried_on:
                    stack.append((consumer, frozenset(carried_on), seen))
        return False

    def _in_select(
        self, select: exp.Select
    ) -> list[tuple[ShrunkWindow, exp.Window, exp.Select]]:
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
        post = self._post_conjuncts(select)
        feeding = self._feeding(select)
        found = []
        for window in windows:
            if not self._reaches_answer(window, select):
                continue
            # A nullable join side is row flow for this window when
            # the window reads its columns (filtering that source
            # turns its values NULL or removes the matched rows) or
            # when its value depends on join multiplicity (filtering
            # that source changes how often each preserved row
            # appears). An outer join's ON filter on that side does
            # the same, so it joins the pre-window conjuncts too.
            extras = self._nullable_extras(window, select)
            pre_w = list(pre)
            feeding_w = set(feeding)
            # Evidence per conjunct: proved, multiplicity, or pairing
            # (a FULL ON filter unpairing rows). Proved wins over the
            # others, pairing over multiplicity, whatever arrived first.
            evidence: dict[int, str] = {id(c): "proved" for c, _ in pre_w}
            rank = {"multiplicity": 0, "pairing": 1, "proved": 2}

            def add_pair(pair: tuple[exp.Expression, exp.Select], kind: str) -> None:
                if pair not in pre_w:
                    pre_w.append(pair)
                for known in pre_w:
                    if known == pair:
                        current = evidence.get(id(known[0]))
                        if current is None or rank[kind] > rank[current]:
                            evidence[id(known[0])] = kind

            for extra, only_multiplicity in extras:
                feeding_w |= self._feeding(extra)
                for pair in self._pre_conjuncts(extra, depth=1):
                    add_pair(pair, "multiplicity" if only_multiplicity else "proved")
            for conjunct, origin, kind in self._outer_on_conjuncts(window, select):
                add_pair((conjunct, origin), kind)
            feeding_w = frozenset(feeding_w)
            if not pre_w and not _filter_conjuncts(window):
                continue
            partition = self._equated_partition(
                select, _partition_columns(window, select)
            )
            partition_names = _targets(partition)
            direct = _targets(_direct_measured_column_objs(window))
            # Removing NULL rows before a positional frame changes
            # frame membership, so the null guard exempts only under
            # a value-decided frame. The FILTER guard below keeps its
            # exemption: its frame rows remain.
            positional = _positional_frame(window, select)
            narrowing_pairs = [
                (conjunct, origin)
                for conjunct, origin in pre_w
                if _narrows(
                    conjunct,
                    lambda col, origin=origin: self._is_partition(
                        col, origin, select, partition, partition_names, feeding_w
                    ),
                )
                and (
                    positional
                    or not self._is_null_guard(
                        conjunct, origin, select, direct, feeding_w
                    )
                )
            ]
            pre_narrowing = list(narrowing_pairs)
            # The aggregate's own FILTER narrows only itself.
            narrowing_pairs += [
                (c, select)
                for c in _filter_conjuncts(window)
                if _narrows(
                    c,
                    lambda col: self._is_partition(
                        col, select, select, partition, partition_names, feeding_w
                    ),
                )
                and not self._is_null_guard(c, select, select, direct, feeding_w)
            ]
            narrowing = tuple(dict.fromkeys(c.sql() for c, _ in narrowing_pairs))
            if not narrowing:
                continue
            kinds = [evidence.get(id(c), "proved") for c, _ in narrowing_pairs]
            if self._restricted_after(
                select,
                post,
                narrowing_pairs,
                self._null_free_guards(pre_narrowing, window, select, feeding),
            ):
                continue

            # Evidence identity is origin plus qualified text: an
            # unproved copy of a proved conjunct on the same binding
            # adds nothing, but the same predicate on another binding
            # (another origin, or another qualifier in this select)
            # is independent evidence: its side can still repeat rows.
            proved_keys = {
                (id(origin), " ".join(c.sql().lower().split()))
                for (c, origin), k in zip(narrowing_pairs, kinds)
                if k == "proved"
            }

            def predicates_for(kind: str) -> tuple[PopulationPredicate, ...]:
                return tuple(
                    _predicate_kind(
                        c,
                        lambda col, origin=origin: self._renames_to(
                            col, origin, select, direct, feeding_w
                        ),
                    )
                    for (c, origin), k in zip(narrowing_pairs, kinds)
                    if k == kind
                    and not (
                        kind != "proved"
                        and (id(origin), " ".join(c.sql().lower().split()))
                        in proved_keys
                    )
                )

            def filters_for(kind: str) -> tuple[str, ...]:
                return tuple(
                    dict.fromkeys(
                        c.sql()
                        for (c, origin), k in zip(narrowing_pairs, kinds)
                        if k == kind
                        and not (
                            kind != "proved"
                            and (id(origin), " ".join(c.sql().lower().split()))
                            in proved_keys
                        )
                    )
                )

            found.append(
                (
                    ShrunkWindow(
                        window.sql(),
                        narrowing,
                        _MEASURE_OF.get(type(_aggregate(window)), "other"),
                        self._has_limit(select),
                        predicates_for("proved"),
                        advise_only=not any(kind == "proved" for kind in kinds),
                        proved_filters=filters_for("proved"),
                        multiplicity_predicates=predicates_for("multiplicity"),
                        multiplicity_filters=filters_for("multiplicity"),
                        pairing_predicates=predicates_for("pairing"),
                        pairing_filters=filters_for("pairing"),
                    ),
                    window,
                    select,
                )
            )
        return found

    # -- measure identity ------------------------------------------------

    def _measures(
        self, found: list[tuple[ShrunkWindow, exp.Window, exp.Select]]
    ) -> list[
        tuple[
            str,
            frozenset[str],
            str,
            int,
            exp.Select,
            bool,
            str,
            frozenset[str],
            tuple[PopulationPredicate, ...] | None,
        ]
    ]:
        """Every measure reaching the answer, finding or not.

        ``(kind, names, fingerprint, node id, owner, plain, exposed,
        argument names, population)``;
        fingerprint is empty for a measure that is not a finding.
        Plain (non-window) aggregates count too: a scalar or grouped
        aggregate may already compute the named measure, but only
        when its own input is the named population, so its narrowing
        predicates ride along. A plain
        aggregate in the finding's own select is excluded per finding
        in :meth:`candidates`: beside ``MIN(SUM(units)) OVER ()`` the
        ``SUM`` is the window's input, not a rival.
        """
        fingerprints = {id(window): f.fingerprint for f, window, _ in found}
        measures = []
        for select in self.selects:
            if id(select) not in self.answer_path:
                continue
            for window in select.find_all(exp.Window):
                if (
                    not self._local(window, select)
                    or not isinstance(_aggregate(window), exp.AggFunc)
                    or isinstance(_aggregate(window), _NON_AGGREGATE_WINDOW_FUNCS)
                    or _is_named_definition(window)
                    or not self._reaches_answer(window, select)
                ):
                    continue
                measures.append(
                    (
                        _MEASURE_OF.get(type(_aggregate(window)), "other"),
                        self._measure_names(window, select),
                        fingerprints.get(id(window), ""),
                        id(window),
                        select,
                        False,
                        "",
                        frozenset(),
                        None,
                    )
                )
            for index, proj in enumerate(select.expressions):
                if not self._projection_shown(select, index):
                    continue
                # Plain aggregates in this projection only: do not
                # descend into windows or subqueries, whose measures
                # are enumerated under their own select.
                stack = [proj.this if isinstance(proj, exp.Alias) else proj]
                while stack:
                    node = stack.pop()
                    if isinstance(node, (exp.Window, exp.Select, exp.Subquery)):
                        continue
                    if isinstance(node, exp.AggFunc) and not isinstance(
                        node, _NON_AGGREGATE_WINDOW_FUNCS
                    ):
                        agg = node
                        arg_names = set()
                        for column in agg.find_all(exp.Column):
                            arg_names.add(column.name.lower())
                            arg_names |= self._source_names(select, column, 0)
                        measures.append(
                            (
                                _MEASURE_OF.get(type(agg), "other"),
                                self._aggregate_names(agg, select, index),
                                "",
                                id(agg),
                                select,
                                True,
                                self._exposed_name(select, index) or "",
                                frozenset(arg_names),
                                self._plain_population(agg, select),
                            )
                        )
                        continue
                    stack += list(node.iter_expressions())
        return measures

    def _plain_population(
        self, agg: exp.Expression, owner: exp.Select
    ) -> tuple[PopulationPredicate, ...] | None:
        """Predicates narrowing a plain aggregate's own input, if proved.

        ``None`` means narrowing is not proved: the aggregate may
        compute the broader population, so it can still block a hold
        on a tie. A proved tuple means every candidate the phrase
        could name is narrowed, unless the predicates define the
        named population itself (``price > 0`` under "all paid"),
        which :func:`_verdicts` judges. The owner's ``HAVING`` runs
        after aggregation and does not narrow the value; a correlated
        equality is grouping, not narrowing; a conjunct reading only
        outer columns restricts the enclosing rows, not this input.
        """
        feeding = self._feeding(owner)
        group = owner.args.get("group")
        partition = []
        for part in group.expressions if group else []:
            node = part.this if isinstance(part, exp.Paren) else part
            if isinstance(node, exp.Column):
                partition.append(node)
        aliases = {_root_alias(root) for root in self._roots(owner)}

        def outer(column: exp.Column) -> bool:
            return bool(column.table) and column.table.lower() not in aliases

        conjuncts: list[tuple[exp.Expression, exp.Select, bool]] = []
        where = owner.args.get("where")
        if where:
            conjuncts += [(c, owner) for c in _conjuncts(where.this)]
        conjuncts += [(c, owner) for c in self._join_conjuncts(owner)]
        for source in self._inputs(owner):
            conjuncts += self._pre_conjuncts(source, depth=1)
        if isinstance(agg.parent, exp.Filter):
            clause = agg.parent.expression
            if isinstance(clause, exp.Where):
                conjuncts += [(c, owner) for c in _conjuncts(clause.this)]
        # Correlation equalities name the group: the inner side joins
        # the partition, and the conjunct itself does not narrow.
        kept: list[tuple[exp.Expression, exp.Select]] = []
        for conjunct, origin in conjuncts:
            if origin is owner and isinstance(conjunct, exp.EQ):
                sides = (conjunct.this, conjunct.expression)
                correlated = False
                for inner, other in (sides, sides[::-1]):
                    other_columns = list(other.find_all(exp.Column))
                    if (
                        isinstance(inner, exp.Column)
                        and not outer(inner)
                        and other_columns
                        and all(outer(column) for column in other_columns)
                    ):
                        partition.append(inner)
                        correlated = True
                        break
                if correlated:
                    continue
                if all(
                    isinstance(side, exp.Column) and not outer(side) for side in sides
                ):
                    continue  # a join match inside the owner
            kept.append((conjunct, origin))
        partition_names = _targets(partition)
        direct = _targets(_direct_arg_objs(agg))
        narrowing = [
            (conjunct, origin)
            for conjunct, origin in kept
            if _narrows(
                conjunct,
                lambda col, origin=origin: (
                    (origin is owner and outer(col))
                    or self._is_partition(
                        col, origin, owner, partition, partition_names, feeding
                    )
                ),
            )
            and not self._is_null_guard(conjunct, origin, owner, direct, feeding)
        ]
        if not narrowing:
            return None
        return tuple(
            _predicate_kind(
                conjunct,
                lambda col, origin=origin: self._renames_to(
                    col, origin, owner, direct, feeding
                ),
            )
            for conjunct, origin in narrowing
        )

    def _measure_names(self, window: exp.Window, select: exp.Select) -> frozenset[str]:
        index = next(
            (
                i
                for i, proj in enumerate(select.expressions)
                if any(node is window for node in proj.find_all(exp.Window))
            ),
            None,
        )
        return self._aggregate_names(_aggregate(window), select, index, window)

    def _aggregate_names(
        self,
        agg: exp.Expression,
        select: exp.Select,
        index: int | None,
        window: exp.Window | None = None,
    ) -> frozenset[str]:
        names: set[str] = set()
        columns = (
            []
            if isinstance(agg, exp.Count) and isinstance(agg.this, exp.Star)
            else list(agg.find_all(exp.Column))
        )
        for column in columns:
            names |= window_scope.identity_terms(column.name)
            for source in self._source_names(select, column, 0):
                names |= window_scope.identity_terms(source)
        if index is not None:
            exposed = self._exposed_name(select, index)
            if exposed:
                names |= window_scope.identity_terms(exposed)
        # Partition and grouping tokens identify the group, not the
        # measure; an alias like department_min must not match the
        # phrase's "department".
        grouped: list[exp.Column] = []
        if window is not None:
            grouped += _partition_columns(window, select)
        group = select.args.get("group")
        if group:
            grouped += list(group.find_all(exp.Column))
        for column in grouped:
            names -= window_scope.identity_terms(column.name)
        return frozenset(names)

    def _source_names(
        self, select: exp.Select, column: exp.Column, depth: int
    ) -> set[str]:
        """Column names *column* renames, followed down through sources.

        Best effort and non-proving: ``units AS credits`` in a CTE
        gives ``{units}`` for ``MIN(credits)``, so the phrase
        "minimum units" still identifies the measure. Stops at base
        tables and at the source-depth bound.
        """
        if depth >= _MAX_SOURCE_DEPTH:
            return set()
        names: set[str] = set()
        for root in self._roots(select):
            alias = _root_alias(root)
            if column.table and alias != column.table.lower():
                continue
            for branch in self._root_selects_of(root, select):
                for index, proj in enumerate(branch.expressions):
                    if self._exposed_name(branch, index) != column.name.lower():
                        continue
                    node = proj.this if isinstance(proj, exp.Alias) else proj
                    for inner in node.find_all(exp.Column):
                        names.add(inner.name.lower())
                        names |= self._source_names(branch, inner, depth + 1)
        return names

    def _roots(self, select: exp.Select) -> list[exp.Expression]:
        roots: list[exp.Expression] = []
        from_clause = select.args.get("from_")
        if from_clause:
            roots.append(from_clause.this)
        roots += [join.this for join in select.args.get("joins") or []]
        return roots

    def _root_selects_of(
        self, root: exp.Expression, select: exp.Select
    ) -> list[exp.Select]:
        if isinstance(root, exp.Subquery):
            return _root_selects(root.this)
        if isinstance(root, exp.Table):
            body = self.cte_bodies.get(root.name.lower())
            if body is not None:
                return [
                    branch for branch in _root_selects(body) if branch is not select
                ]
        return []

    def _nullable_extras(
        self, window: exp.Window, select: exp.Select
    ) -> list[tuple[exp.Select, bool]]:
        """Nullable join sources this window depends on, as selects.

        Dependence is reading the side's columns, or a value that
        changes with join multiplicity: filtering the nullable
        source changes how many times each preserved row appears,
        which moves ``COUNT``/``SUM`` and any positional frame, but
        not ``MIN``/``MAX`` or a ``DISTINCT`` aggregate over
        preserved columns.
        """
        roots = _row_roots(select)
        nullable = [root for root, is_nullable in roots if is_nullable]
        if not nullable:
            return []
        sensitive = _multiplicity_sensitive(window, select)
        # The window node itself carries the aggregate, partition and
        # order columns; chain definitions add inherited ones.
        columns = list(window.find_all(exp.Column))
        for definition in _window_chain(window, select)[1:]:
            columns += list(definition.find_all(exp.Column))
        extras: dict[int, tuple[exp.Select, bool]] = {}
        for root in nullable:
            reads = self._window_reads_root(columns, root, roots, select)
            if not sensitive and not reads:
                continue
            for source in self._root_selects_of(root, select):
                # A source reached by reading its columns is proved
                # narrowing even if another root reaches it only
                # through multiplicity.
                known = extras.get(id(source))
                extras[id(source)] = (
                    source,
                    bool(known and known[1]) and not reads if known else not reads,
                )
        return list(extras.values())

    def _outer_on_conjuncts(
        self, window: exp.Window, select: exp.Select
    ) -> list[tuple[exp.Expression, exp.Select, str]]:
        """Outer-join ``ON`` filters on a side this window depends on.

        ``LEFT JOIN a ON a.department = c.department AND a.units > 10``
        removes matches exactly as filtering ``a`` in a derived table
        does, so a window reading ``a`` or depending on multiplicity
        is narrowed by it. Pure column equalities only match rows.
        A conjunct reading only partition columns still exempts,
        although it collapses multiplicity; that stays unread.

        Evidence is per conjunct. Under FULL both sides are preserved,
        so an ``ON`` filter only unpairs rows: it is proved narrowing
        only when the window reads both sides (partition and order
        columns count; unmatched rows move partitions). Reading one
        side, a multiplicity-sensitive aggregate moves only if a row
        can match more than once. ``COUNT(*)``, positional frames,
        and null-extension-sensitive arguments (``MIN(COALESCE(x,
        0))`` reads synthetic rows a direct ``MIN(x)`` ignores)
        move by pairing alone, even with unique keys, so they carry
        pairing evidence, not multiplicity. A later inner/semi/right
        join reading the opposite side removes unmatched rows of
        the read side, which is dependence on both sides: proved.
        """
        joins = select.args.get("joins") or []
        if not any(_join_flow(join) in ("left", "right", "full") for join in joins):
            return []
        sensitive = _multiplicity_sensitive(window, select)
        columns = list(window.find_all(exp.Column))
        for definition in _window_chain(window, select)[1:]:
            columns += list(definition.find_all(exp.Column))
        roots = _row_roots(select)
        # Roots each join makes nullable, left-associatively.
        earlier: list[exp.Expression] = []
        from_clause = select.args.get("from_")
        if from_clause:
            earlier.append(from_clause.this)
        conjuncts: list[tuple[exp.Expression, exp.Select, str]] = []
        for position, join in enumerate(joins):
            flow = _join_flow(join)
            if flow in ("semi", "anti"):
                continue
            if flow in ("left", "right", "full"):
                if flow == "full":
                    reads_earlier = any(
                        self._window_reads_root(columns, root, roots, select)
                        for root in earlier
                    )
                    reads_this = self._window_reads_root(
                        columns, join.this, roots, select
                    )
                    if reads_earlier and reads_this:
                        kind = "proved"
                    elif (reads_earlier or reads_this) and self._later_join_removes(
                        joins[position + 1 :],
                        earlier if reads_this else [join.this],
                    ):
                        # A later inner/semi/right join reading the
                        # opposite side null-rejects unmatched rows
                        # of the read side, so they never reach the
                        # window: dependence on both sides.
                        kind = "proved"
                    elif not sensitive and not _null_extension_sensitive(window):
                        kind = ""
                    elif (
                        not sensitive
                        or _null_extension_sensitive(window)
                        or _positional_frame(window, select)
                        or not list(_aggregate(window).find_all(exp.Column))
                    ):
                        # Pairing alone: counts, positions, and
                        # null-extended values move only if unmatched
                        # rows exist.
                        kind = "pairing"
                    else:
                        kind = "multiplicity"
                else:
                    nullable = [join.this] if flow == "left" else earlier
                    reads = any(
                        self._window_reads_root(columns, root, roots, select)
                        for root in nullable
                    )
                    kind = "proved" if reads else "multiplicity" if sensitive else ""
                if kind:
                    on = join.args.get("on")
                    if on:
                        conjuncts += [
                            (c, select, kind)
                            for c in _conjuncts(on)
                            if not (
                                isinstance(c, exp.EQ)
                                and isinstance(c.this, exp.Column)
                                and isinstance(c.expression, exp.Column)
                            )
                        ]
            earlier.append(join.this)
        return conjuncts

    @staticmethod
    def _later_join_removes(
        later: list[exp.Join], opposite: list[exp.Expression]
    ) -> bool:
        """Whether a later join null-rejects unmatched rows.

        Unmatched rows of the read side carry NULLs in every
        opposite-side root. A later inner/semi/right join whose ON
        null-rejects an opposite root removes exactly those rows;
        left/full/anti joins preserve them. Unqualified columns
        prove nothing about which root they read.
        """
        aliases = {_root_alias(root) for root in opposite} - {""}
        if not aliases:
            return False
        for join in later:
            if _join_flow(join) not in ("inner", "semi", "right"):
                continue
            on = join.args.get("on")
            if on and any(
                column.table and column.table.lower() in aliases
                for conjunct in _conjuncts(on)
                for column in _null_rejected_operands(conjunct)
            ):
                return True
        return False

    def _window_reads_root(
        self,
        columns: list[exp.Column],
        root: exp.Expression,
        roots: list[tuple[exp.Expression, bool]],
        select: exp.Select,
    ) -> bool:
        alias = _root_alias(root)
        for column in columns:
            if column.table:
                if alias and column.table.lower() == alias:
                    return True
                continue
            # Unqualified: read only when every root's exposed names
            # are known and exactly one root exposes the column.
            exposed = []
            for other, _ in roots:
                branches = self._root_selects_of(other, select)
                if not branches:
                    exposed = None
                    break
                names = {
                    self._exposed_name(branch, index)
                    for branch in branches
                    for index in range(len(branch.expressions))
                }
                exposed.append(column.name.lower() in names)
            if exposed is not None and sum(exposed) == 1:
                index = exposed.index(True)
                if roots[index][0] is root:
                    return True
        return False

    # -- filters before the window -------------------------------------

    def _pre_conjuncts(
        self, select: exp.Select, depth: int, seen: frozenset[int] = frozenset()
    ) -> list[tuple[exp.Expression, exp.Select]]:
        """Conjuncts before *select*'s windows, with the select each lives in.

        The origin matters for lineage: a filter inside a source that
        renames the partition column (``department AS d``) is judged
        against that source's projections, not the outer select's.
        """
        conjuncts: list[tuple[exp.Expression, exp.Select, bool]] = []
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
            # An outer join's equality does not hold on null-extended
            # rows, and a semi/anti join's right side is not in scope.
            if _join_flow(join) != "inner":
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
        row_only: bool = False,
    ) -> bool:
        """Whether *column*, written in *origin*, is a *targets* column of
        *select* after following bare-projection renames up the source
        chain (``department AS d``, or a column list's exposed name).

        This proves an exemption, so every path must land: every
        binding a consumer knows the source by (a self-join has two),
        and every consumer feeding *select*. One binding landing on
        the target while another drops the column, or lands on a
        namesake, proves nothing. With ``row_only`` every hop must
        also be a row-flow edge: identity survives a nullable join,
        but a non-NULL proof does not, because null-extended rows
        reach the consumer with NULLs the source filter rejected.
        """
        if not targets:
            return False
        if row_only and origin is not select and id(origin) not in feeding:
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
                for consumer in self.value_consumers.get(id(current), [])
                if id(consumer) in feeding
                and (
                    not row_only
                    or any(
                        id(source) == id(current) for source in self._inputs(consumer)
                    )
                )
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
        """Inner/semi-join ``ON`` conjuncts that filter, not merely match.

        A pure equi-join between two tables matches rows; a conjunct
        reading one side only, or comparing against a value, filters
        them before the window. An outer join's ``ON`` keeps the
        preserved rows; a semi join's ``ON`` filters the left rows,
        and an anti join's non-equi conjuncts select which left rows
        survive unmatched.
        """
        conjuncts = []
        for join in select.args.get("joins") or []:
            if _join_flow(join) not in ("inner", "semi", "anti"):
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
        the window, however its own filters read. For row flow only
        the non-nullable join roots count: their filters remove
        output rows. A nullable side (the right of LEFT, the left of
        RIGHT, either side of FULL) narrows only a window reading
        its columns; that per-window case is _nullable_extras. Value
        flow includes every join side.
        """
        if all_joins:
            roots = self._roots(select)
        else:
            roots = [root for root, nullable in _row_roots(select) if not nullable]
        inputs: list[exp.Select] = []
        for root in roots:
            inputs += self._root_selects_of(root, select)
        return list({id(s): s for s in inputs}.values())

    # -- restrictions after the window ---------------------------------

    def _post_conjuncts(
        self, select: exp.Select
    ) -> list[tuple[exp.Expression, exp.Select]]:
        """WHERE conjuncts of selects reading *select*'s output, transitively.

        Each conjunct keeps the consumer it lives in: names are only
        meaningful in that scope, so lineage checks need it.
        """
        conjuncts: list[tuple[exp.Expression, exp.Select, bool]] = []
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
                    conjuncts += [(c, consumer) for c in _conjuncts(clause.this)]
            conjuncts += [(c, consumer) for c in self._join_conjuncts(consumer)]
            stack += self.value_consumers.get(id(consumer), [])
        return conjuncts

    def _null_free_guards(
        self,
        pre_narrowing: list[tuple[exp.Expression, exp.Select]],
        window: exp.Window,
        select: exp.Select,
        feeding: frozenset[int],
    ) -> list[tuple[exp.Column, exp.Select]]:
        """Columns proved non-NULL in the window select's output rows.

        The aggregate's direct argument (it already ignores NULL
        rows) and direct operands of narrowing filters that remove
        rows: a filter in a nullable source or an anti join's ON
        proves nothing about output rows, because null-extended or
        unmatched rows survive with NULLs. Each column keeps its
        origin select so lineage can carry it into a consumer's
        scope; a bare name would match a namesake rename.
        """
        guards = [(column, select) for column in _direct_measured_column_objs(window)]
        for conjunct, origin in pre_narrowing:
            if id(origin) not in feeding:
                continue
            join = conjunct.find_ancestor(exp.Join)
            if join is not None and _join_flow(join) not in ("inner", "semi"):
                continue
            guards += [(column, origin) for column in _null_rejected_operands(conjunct)]
        return guards

    def _restricted_after(
        self,
        select: exp.Select,
        post: list[tuple[exp.Expression, exp.Select]],
        narrowing_pairs: list[tuple[exp.Expression, exp.Select]],
        guards: list[tuple[exp.Column, exp.Select]],
    ) -> bool:
        """Whether rows are restricted after the window, duplicates aside.

        A post-window ``x IS NOT NULL`` is trivial only when a guard
        column reaches ``x`` through row-flow lineage: the
        aggregate's direct argument, or a column a narrowing filter
        already null-rejects. For ``MIN(COALESCE(units, 0))`` the
        outer guard is a display restriction and counts, and a
        namesake rename (``price AS units``) proves nothing. A post
        conjunct repeating a narrowing filter is not a restriction
        either, but only when each of its columns is the same column
        by identity lineage, not merely the same name or text.
        """
        if select.args.get("qualify"):
            return True
        for conjunct, consumer in post:
            if self._is_repeat(select, conjunct, consumer, narrowing_pairs):
                continue
            if not list(conjunct.find_all(exp.Column)):
                continue
            guarded = _null_guard_column(conjunct)
            if guarded is not None and any(
                self._renames_to(
                    column,
                    origin,
                    consumer,
                    _targets([guarded]),
                    self._feeding(consumer),
                    row_only=True,
                )
                for column, origin in guards
            ):
                continue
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

    def _is_repeat(
        self,
        select: exp.Select,
        conjunct: exp.Expression,
        consumer: exp.Select,
        narrowing_pairs: list[tuple[exp.Expression, exp.Select]],
    ) -> bool:
        """Whether *conjunct* repeats a narrowing filter on the same rows.

        Text equality (qualifiers dropped) plus identity lineage for
        each aligned column pair. Base-table equality alone is not row
        identity: a prerequisite join reads a different row of the
        same table, so its filter restricts displayed rows. The
        base-column fallback survives only for the scalar shape, where
        the consumer does not take the window select as a row source
        and has a single root resolving to that base table; a
        self-joined enclosing select is ambiguous and restricts. An
        anti join's ON text means "no match", not the filter itself,
        so it never repeats. A repeat written under a new name is not
        recognised and counts as a restriction, the safe direction.
        """
        text = _normalize(conjunct.sql())
        post_columns = [
            column
            for column in conjunct.find_all(exp.Column)
            if not _inside_subquery(column, conjunct)
        ]
        scalar_shape = all(
            source is not select for source in self._value_inputs(consumer)
        )
        for narrowing, origin in narrowing_pairs:
            join = narrowing.find_ancestor(exp.Join)
            if join is not None and _join_flow(join) == "anti":
                continue
            if _normalize(narrowing.sql()) != text:
                continue
            columns = [
                column
                for column in narrowing.find_all(exp.Column)
                if not _inside_subquery(column, narrowing)
            ]
            if len(columns) != len(post_columns):
                continue
            if all(
                self._renames_to(
                    column,
                    origin,
                    consumer,
                    _targets([post_column]),
                    self._feeding(consumer),
                )
                or (
                    scalar_shape
                    and self._base_column(column, origin) is not None
                    and self._base_column(column, origin)
                    == self._base_column(post_column, consumer)
                    and self._single_root_for_table(
                        consumer, self._base_column(post_column, consumer)[0]
                    )
                )
                for column, post_column in zip(columns, post_columns)
            ):
                return True
        return False

    def _single_root_for_table(self, consumer: exp.Select, table: str) -> bool:
        """Whether exactly one of *consumer*'s roots reads *table*.

        An unresolved root is ambiguous, never absent: it could read
        the same table under a shape lineage cannot follow.
        """
        resolved = [
            self._root_base_tables(root, consumer, 0) for root in self._roots(consumer)
        ]
        if any(tables is None for tables in resolved):
            return False
        return sum(1 for tables in resolved if table in tables) == 1

    def _root_base_tables(
        self, root: exp.Expression, select: exp.Select, depth: int
    ) -> set[str] | None:
        if depth >= _MAX_SOURCE_DEPTH:
            return None
        branches = self._root_selects_of(root, select)
        if not branches:
            return {root.name.lower()} if isinstance(root, exp.Table) else None
        tables: set[str] = set()
        for branch in branches:
            for inner in self._roots(branch):
                inner_tables = self._root_base_tables(inner, branch, depth + 1)
                if inner_tables is None:
                    return None
                tables |= inner_tables
        return tables

    def _base_column(
        self, column: exp.Column, select: exp.Select, depth: int = 0
    ) -> tuple[str, str] | None:
        """The base table column *column* reads, through bare projections.

        A scalar subquery breaks lineage (the window CTE's ``units``
        never projects into the enclosing select), but a repeat there
        is still the same population when both sides read
        ``courses.units``. A rename resolves to its source, so
        ``price AS units`` is ``courses.price``, never a namesake
        match. Unresolvable or ambiguous is ``None``.
        """
        if depth >= _MAX_SOURCE_DEPTH:
            return None
        roots = self._roots(select)
        if column.table:
            roots = [
                root for root in roots if _root_alias(root) == column.table.lower()
            ]
            if len(roots) != 1:
                return None
        elif len(roots) != 1:
            return None
        root = roots[0]
        branches = self._root_selects_of(root, select)
        if not branches:
            if isinstance(root, exp.Table):
                return (root.name.lower(), column.name.lower())
            return None
        resolved = set()
        for branch in branches:
            for index, projection in enumerate(branch.expressions):
                if self._exposed_name(branch, index) != column.name.lower():
                    continue
                node = (
                    projection.this if isinstance(projection, exp.Alias) else projection
                )
                if not isinstance(node, exp.Column) or isinstance(node.this, exp.Star):
                    return None
                base = self._base_column(node, branch, depth + 1)
                if base is None:
                    return None
                resolved.add(base)
        return resolved.pop() if len(resolved) == 1 else None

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


def _window_chain(window: exp.Window, select: exp.Select) -> list[exp.Window]:
    """*window* plus the named definitions it copies, in order.

    ``OVER w`` with ``WINDOW base AS (...), w AS (base ORDER BY x)``
    gives ``[window, w, base]``. Only the select's own definitions
    count: a nested subquery's namesake ``WINDOW w`` is a different
    window. A repeated or missing name stops the chain.
    """
    chain = [window]
    seen: set[str] = set()
    current = window
    while True:
        alias = current.args.get("alias")
        name = alias.name if hasattr(alias, "name") else str(alias or "")
        if not name or name.lower() in seen:
            return chain
        seen.add(name.lower())
        definition = next(
            (
                node
                for node in select.args.get("windows") or []
                if _is_named_definition(node) and node.this.name.lower() == name.lower()
            ),
            None,
        )
        if definition is None:
            return chain
        chain.append(definition)
        current = definition


def _partition_columns(window: exp.Window, select: exp.Select) -> list[exp.Column]:
    """The window's bare partition columns, named windows resolved.

    The first non-empty ``PARTITION BY`` along the inheritance chain
    wins. A partition item that computes from a column does not
    exempt a filter on that column. GROUP BY columns are not
    partitions: the group rows are the window's input, so filtering
    them narrows it.
    """
    parts: list[exp.Expression] = []
    for node in _window_chain(window, select):
        parts = list(node.args.get("partition_by") or [])
        if parts:
            break
    columns = []
    for part in parts:
        if isinstance(part, exp.Paren):
            part = part.this
        if isinstance(part, exp.Column):
            columns.append(part)
    return columns


def _positional_frame(window: exp.Window, select: exp.Select) -> bool:
    """Whether frame membership depends on row or peer-group positions.

    ``ROWS``/``GROUPS`` with an offset bound: removing a NULL row
    shifts the positions, so a pre-window ``IS NOT NULL`` filter
    changes values even though the aggregate ignores NULL inputs.
    No frame, a ``RANGE`` frame, and ``ROWS``/``GROUPS`` bounded only
    by UNBOUNDED/CURRENT ROW are decided by key values relative to
    the current row, so removing NULL rows changes nothing. An
    unreadable bound is positional, conservatively.
    """
    spec = None
    for node in _window_chain(window, select):
        spec = node.args.get("spec")
        if spec is not None:
            break
    if spec is None:
        return False
    kind = str(spec.args.get("kind") or "").upper()
    if kind == "RANGE":
        return False
    if kind not in ("ROWS", "GROUPS"):
        return True
    for bound in (spec.args.get("start"), spec.args.get("end")):
        if bound is None:
            continue  # no BETWEEN end means CURRENT ROW
        if isinstance(bound, str) and bound.upper() in ("UNBOUNDED", "CURRENT ROW"):
            continue
        return True
    return False


def _join_flow(join: exp.Join) -> str:
    """How *join* flows rows: inner, left, right, full, semi or anti."""
    kind = str(join.args.get("kind") or "").upper()
    if kind in ("SEMI", "ANTI"):
        return kind.lower()
    side = str(join.args.get("side") or "").upper()
    if side in ("LEFT", "RIGHT", "FULL"):
        return side.lower()
    return "inner"


def _row_roots(select: exp.Select) -> list[tuple[exp.Expression, bool]]:
    """FROM/JOIN roots with whether each is nullable, left-associative.

    A non-nullable root's filters remove output rows. A nullable
    root's rows survive null-extended when its source is filtered,
    so it narrows only a window reading its columns. FULL makes
    both sides nullable in that sense; RIGHT makes everything
    before it nullable and its own side preserved. Semi/anti right
    sides are not row sources at all.
    """
    roots: list[tuple[exp.Expression, bool]] = []
    from_clause = select.args.get("from_")
    if from_clause:
        roots.append((from_clause.this, False))
    for join in select.args.get("joins") or []:
        flow = _join_flow(join)
        if flow in ("semi", "anti"):
            continue
        if flow == "inner":
            roots.append((join.this, False))
        elif flow == "left":
            roots.append((join.this, True))
        elif flow == "right":
            roots = [(root, True) for root, _ in roots]
            roots.append((join.this, False))
        elif flow == "full":
            roots = [(root, True) for root, _ in roots]
            roots.append((join.this, True))
    return roots


def _root_alias(root: exp.Expression) -> str:
    """The name a select knows *root* by, lowercased ("" if none)."""
    if isinstance(root, (exp.Table, exp.Subquery)):
        alias = root.alias or (root.name if isinstance(root, exp.Table) else "")
        return alias.lower()
    return ""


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
    if column is conjunct:
        return False  # a bare boolean conjunct: WHERE is_active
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
    return _direct_arg_objs(_aggregate(window))


def _direct_arg_objs(agg: exp.Expression) -> list[exp.Column]:
    """The aggregate's direct argument column, for the null guard.

    ``COUNT(*)`` has none: it counts rows, so ``x IS NOT NULL`` before
    it changes the count and is never a guard. ``COUNT(DISTINCT x)``
    unwraps to ``x``, which the aggregate already ignores when NULL.
    """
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


def _null_guard_column(conjunct: exp.Expression) -> exp.Column | None:
    """The column of an ``x IS NOT NULL`` conjunct, else ``None``."""
    if not isinstance(conjunct, exp.Not):
        return None
    node = conjunct.this
    if (
        isinstance(node, exp.Is)
        and isinstance(node.expression, exp.Null)
        and isinstance(node.this, exp.Column)
    ):
        return node.this
    return None


_NULL_REJECTING = (
    exp.GT,
    exp.LT,
    exp.GTE,
    exp.LTE,
    exp.EQ,
    exp.NEQ,
    exp.In,
    exp.Between,
    exp.Like,
    exp.ILike,
)


def _null_rejected_operands(conjunct: exp.Expression) -> list[exp.Column]:
    """Direct operands a conjunct proves non-NULL.

    ``units > 5`` before the window means a later guard on the same
    column repeats it rather than restricting displayed rows. Only a
    direct operand counts: ``COALESCE(units, 10) > 5`` lets NULL
    rows through.
    """
    operands: list[exp.Expression] = []
    if isinstance(conjunct, _NULL_REJECTING):
        operands = [conjunct.this, conjunct.expression]
    elif isinstance(conjunct, exp.Is) and isinstance(conjunct.expression, exp.Boolean):
        operands = [conjunct.this]
    return [operand for operand in operands if isinstance(operand, exp.Column)]


def _multiplicity_sensitive(window: exp.Window, select: exp.Select) -> bool:
    """Whether the window's value depends on join multiplicity.

    Filtering a nullable join side changes how many times each
    preserved row appears. ``COUNT``/``SUM``/``AVG`` and unknown
    aggregates move with that; ``MIN``/``MAX``, boolean aggregates
    and ``ANY_VALUE`` read the same set of values, and a
    ``DISTINCT`` aggregate deduplicates the copies. A positional
    frame moves for every aggregate, because removed matches shift
    row positions. The exemption must be proved, so anything
    unrecognised counts as sensitive.
    """
    if _positional_frame(window, select):
        return True
    agg = _aggregate(window)
    if isinstance(agg.this, exp.Distinct):
        return False
    return not isinstance(
        agg, (exp.Min, exp.Max, exp.LogicalAnd, exp.LogicalOr, exp.AnyValue)
    )


# Argument shapes that stay NULL when their column is NULL, so a
# NULL-ignoring aggregate cannot see synthetic outer-join rows.
_STRICT_BINARY = (
    exp.Add,
    exp.Sub,
    exp.Mul,
    exp.Div,
    exp.Mod,
    exp.Pow,
    exp.EQ,
    exp.NEQ,
    exp.GT,
    exp.LT,
    exp.GTE,
    exp.LTE,
)
_STRICT_UNARY = (exp.Neg, exp.Abs, exp.Cast, exp.TryCast, exp.Paren)


def _strict(node: exp.Expression) -> bool:
    if isinstance(node, exp.Column):
        return True
    if not list(node.find_all(exp.Column)):
        return True
    if isinstance(node, _STRICT_BINARY):
        return _strict(node.this) and _strict(node.expression)
    if isinstance(node, _STRICT_UNARY):
        return _strict(node.this)
    return False


def _null_extension_sensitive(window: exp.Window) -> bool:
    """Whether synthetic NULL-extended rows can move the value.

    ``MIN(x)`` ignores them; ``MIN(COALESCE(x, 0))`` and
    ``COUNT(DISTINCT COALESCE(x, 0))`` read them as a real value.
    Only a provably strict argument is exempt; anything else
    (CASE, IS NULL tests, unknown functions) counts as sensitive.
    """
    agg = _aggregate(window)
    arg = agg.this
    if isinstance(arg, exp.Distinct) and len(arg.expressions) == 1:
        arg = arg.expressions[0]
    if arg is None or isinstance(arg, exp.Star):
        return False
    return not _strict(arg)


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


def _top_n_state(
    scope: window_scope.MeasureScope, display_kind: str, finding: ShrunkWindow
) -> str:
    """Top-N exemption state: ``skip``, ``advise``, or ``no``.

    A top-N LIMIT restricts after the window, so a filter before it
    that defines the population the question names ("all paid
    courses", ``price > 0``; "all active courses",
    ``status = 'active'``) is not held. Every proved narrowing filter
    must be established that way: dropping rows on any column changes
    the measure, so a filter on a column the aggregate does not read,
    a display threshold, or a predicate kind the qualifier does not
    define (``> 0`` under "all nonzero") is the display restriction
    moved before the measure, and held. Multiplicity or pairing
    evidence beside established proved filters only advises: the
    grouped lookup may be one row per key, but nothing proves it.
    """
    if not (finding.post_limit and display_kind == "top_n"):
        return "no"
    qualifiers = _qualifiers(scope.measure_phrase)
    if not all(_established(predicate, qualifiers) for predicate in finding.predicates):
        return "no"
    # Pairing never defines a named population: FULL keeps the rows
    # its ON filter unpairs, so pairing evidence always advises.
    if finding.pairing_predicates:
        return "advise"
    unproved = finding.multiplicity_predicates
    if not finding.predicates and not unproved:
        return "no"
    # Beside proved evidence, multiplicity always advises: a
    # qualifier explains a population filter, not row repetition
    # from a second binding. Pure multiplicity established by the
    # named population still skips (the grouped lookup).
    if finding.predicates and unproved:
        return "advise"
    if all(_established(predicate, qualifiers) for predicate in unproved):
        return "skip"
    return "advise"


def _top_n_exempt(
    scope: window_scope.MeasureScope, display_kind: str, finding: ShrunkWindow
) -> bool:
    return _top_n_state(scope, display_kind, finding) == "skip"


def _verdicts(
    contract: window_scope.WindowContract, findings: list[ShrunkWindow]
) -> list[tuple[ShrunkWindow, str]]:
    """Hold / advise / skip per finding, under each measure's own scope.

    Pure and mode-independent, so ``submit`` and ``run_sql`` decide
    in one place. Scope is per measure: a question measuring the
    average over all rows and the minimum over the shown rows holds
    a narrowed average and leaves a narrowed minimum alone, in
    whichever order it states them. A finding that specifically
    matches a displayed measure (kind and identity tokens) is that
    measure, never a wider one beside it; a finding matching no
    measure specifically falls back to kind alone, unless a displayed
    measure of that kind could be it, which only advises.
    """
    broad = [s for s in contract.scoped_measures if s.scope == "all"]
    displayed = [s for s in contract.scoped_measures if s.scope == "displayed"]
    by_fingerprint = {f.fingerprint: f for f in findings}
    verdicts = []
    for finding in findings:
        # Specificity is the best kind-compatible identity match, not
        # any shared token: a wider average units does not speak for
        # a narrowed minimum because the finding names units, and a
        # displayed materials fee does not claim a lab-fee finding
        # through the shared token "fee" when the wider lab-fee
        # contract matches it in full. A tie is genuinely ambiguous.
        def match(scope: window_scope.MeasureScope) -> tuple[int, int]:
            if not _scope_could_name(scope, finding):
                return (0, 0)
            terms = scope.identity
            overlap = len(terms & finding.names)
            # Exact identity beats a full match, which beats a
            # partial one sharing a token: average units across all
            # beside average unit price among those still holds a
            # narrowed AVG(units), though its names are included in
            # the displayed identity. Full runs either way: the
            # phrase may use more words than the column ("average
            # unit price", AVG(price)).
            if terms and terms == finding.names:
                return (2, overlap)
            full = bool(
                terms
                and (
                    terms <= finding.names or (finding.names and finding.names <= terms)
                )
            )
            return (1 if full else 0, overlap)

        per_scope = [
            (
                scope,
                _verdict_for_scope(
                    scope, contract.display_kind, finding, by_fingerprint
                ),
                match(scope),
            )
            for scope in broad
        ]
        displayed_match = max((match(scope) for scope in displayed), default=(0, 0))
        best_match = max(
            [displayed_match, *(matched for _, _, matched in per_scope)],
            default=(0, 0),
        )
        displayed_specific = best_match > (0, 0) and displayed_match == best_match
        displayed_possible = any(
            _scope_could_name(scope, finding)
            and not (scope.measure_terms & finding.statement_terms)
            for scope in displayed
        )
        specific = [
            verdict
            for _, verdict, matched in per_scope
            if best_match > (0, 0) and matched == best_match
        ]
        if displayed_specific:
            # The shown-rows measure itself: never a hold, and no hint
            # either, unless a wider contract specifically names this
            # same finding too, which is genuinely ambiguous.
            verdict = (
                "advise" if any(v in ("hold", "advise") for v in specific) else "skip"
            )
        elif specific:
            # This finding is a named wider measure; other measures'
            # contracts do not speak for it.
            verdict = (
                "hold"
                if "hold" in specific
                else "advise"
                if "advise" in specific
                else "skip"
            )
        elif any(v == "hold" for _, v, _ in per_scope):
            verdict = "advise" if displayed_possible else "hold"
        elif any(v == "advise" for _, v, _ in per_scope):
            verdict = "advise"
        else:
            verdict = "skip"
        verdicts.append((finding, verdict))
    return verdicts


def _scope_could_name(scope: window_scope.MeasureScope, finding: ShrunkWindow) -> bool:
    """Whether *finding*'s kind is one *scope*'s phrase could name."""
    return (
        scope.measure == "other"
        or finding.measure in scope.measures
        or finding.measure == "other"
    )


def _verdict_for_scope(
    scope: window_scope.MeasureScope,
    display_kind: str,
    finding: ShrunkWindow,
    by_fingerprint: dict[str, ShrunkWindow],
) -> str:
    """Hold / advise / skip for one finding under one wider contract.

    A finding holds only when every measure the phrase could name is
    narrowed: candidates are the finding and the other measures
    reaching the answer with a compatible kind, scored by identity
    tokens shared with the phrase. A specific match elsewhere makes
    this finding a different measure (skip); a tie with a measure
    computed correctly, or with an exempt one, is ambiguous
    (advise); no token match at all falls back to kind alone, as
    before. A plain aggregate rival blocks the hold only when its
    own population is not proved narrowed, or its narrowing defines
    the named population (``price > 0`` under "all paid"): a rival
    narrowed by the display filter is wrong the same way.
    """
    if _top_n_state(scope, display_kind, finding) == "skip":
        return "skip"
    # (kind, names, is_self, blocks_hold)
    candidates: list[tuple[str, frozenset[str], bool, bool]] = [
        (finding.measure, finding.names, True, False)
    ]
    qualifiers = _qualifiers(scope.measure_phrase)
    for kind, names, fingerprint, population in finding.others:
        other = by_fingerprint.get(fingerprint) if fingerprint else None
        if other is not None:
            # A multiplicity-only rival is not proved narrowed
            # either, so it cannot unlock a hold on this window.
            # A rival in the top-N advise state may likewise be
            # the correct measure, so it blocks too.
            blocks = other.advise_only or _top_n_state(scope, display_kind, other) in (
                "skip",
                "advise",
            )
        elif population is None:
            blocks = True
        else:
            blocks = all(
                _established(predicate, qualifiers) for predicate in population
            )
        candidates.append((kind, names, False, blocks))
    compatible = [
        candidate
        for position, candidate in enumerate(candidates)
        if scope.measure == "other"
        or candidate[0] in scope.measures
        # An unknown-kind finding may be the named measure; an
        # unknown-kind rival (STRING_AGG and kin) may not.
        or (position == 0 and candidate[0] == "other")
    ]
    if not compatible or not compatible[0][2]:
        return "skip"
    # Identity after the measure word must match in full, in either
    # direction: the phrase may use more words than the column
    # ("average unit price" against AVG(price)) or fewer. A crossing
    # match ("average lab fee" against AVG(materials_fee), sharing
    # only "fee") is a different measure that happens to share a
    # word, so it advises rather than holds. Group words before the
    # measure ("department minimum tuition") are not identity and
    # need not appear in the finding's names.
    terms = scope.identity
    scores = [len(terms & candidate[1]) for candidate in compatible]
    full = [
        candidate
        for candidate in compatible
        if terms and (terms <= candidate[1] or (candidate[1] and candidate[1] <= terms))
    ]
    if full:
        best = full
    elif max(scores) > 0:
        # A rival matching in full would have been best above; a
        # crossing match here, self or rival, proves neither.
        return "advise"
    elif terms & finding.statement_terms:
        # The phrase names a column or alias present in the
        # statement, but no enumerated measure matches it: the
        # named measure may be computed by a shape the gate does
        # not enumerate (FIRST_VALUE, a summary column), so this
        # finding is ambiguous, not proved to be the measure.
        return "advise"
    else:
        best = compatible
    if all(not candidate[2] for candidate in best):
        return "skip"
    if finding.advise_only or _top_n_state(scope, display_kind, finding) == "advise":
        return "advise"
    if all(not candidate[3] for candidate in best):
        return "hold"
    return "advise"


def _broad_phrases(contract: window_scope.WindowContract) -> str:
    """The wider-population phrases, for refusal and hint wording."""
    phrases = [
        scope.measure_phrase
        for scope in contract.scoped_measures
        if scope.scope == "all" and scope.measure_phrase
    ]
    return '", "'.join(dict.fromkeys(phrases)) or contract.measure_phrase


def _held(ctx: ToolContext, findings: list[ShrunkWindow]) -> list[ShrunkWindow]:
    """Findings the question's contract allows holding."""
    if config.window_population_mode() != "hold" or not findings:
        return []
    contract = window_scope.contract(ctx)
    if not any(scope.scope == "all" for scope in contract.scoped_measures):
        return []
    return [f for f, verdict in _verdicts(contract, findings) if verdict == "hold"]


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
        f'("{_broad_phrases(contract)}") and only restricts which rows are '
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

    Strong under the wider contract for findings that would hold, a
    softer check-whether note for ambiguous measure matches, neutral
    when the contract is unclear, and nothing when the filtered set
    is the named input or every finding is exempt or measures a
    different column than the phrase names. The exemption and
    identity decisions are _verdicts', shared with ``submit`` and
    independent of the check's mode: hint mode still warns.
    """
    if config.window_population_mode() == "off" or not findings or limit < 2:
        return ""
    contract = window_scope.contract(ctx)
    broad = [s for s in contract.scoped_measures if s.scope == "all"]
    if contract.scoped_measures and not broad:
        return ""
    if broad:
        verdicts = _verdicts(contract, findings)
        held = [f for f, verdict in verdicts if verdict == "hold"]
        advised = [
            f
            for f, verdict in verdicts
            if verdict == "advise"
            and not f.advise_only
            and not any(
                _top_n_state(scope, contract.display_kind, f) == "advise"
                for scope in broad
            )
        ]
        multiplicity = [
            f
            for f, verdict in verdicts
            if verdict == "advise" and f.multiplicity_filters
        ]
        pairing = [
            f for f, verdict in verdicts if verdict == "advise" and f.pairing_filters
        ]
        parts = []
        if held:
            parts.append(
                "\n\nNote: the question measures over the wider population "
                f'("{_broad_phrases(contract)}"), but a filter narrows this '
                f"window before it reads:\n- {_listed(held)}"
            )
        if advised:
            parts.append(
                "\n\nNote: a filter narrows this window before it reads; "
                "check whether it is the measure named in "
                f'"{_broad_phrases(contract)}", computed over the wider '
                "population, before submitting:\n- "
                + "\n- ".join(
                    f"{f.window} is computed after a filter that narrows "
                    f"its population ({', '.join(f.proved_filters or f.filters)}), "
                    "and nothing restricts rows after it."
                    for f in advised[:_MAX_REPORTED]
                )
            )
        if multiplicity:
            parts.append(
                "\n\nNote: an outer join may repeat rows before this "
                "window reads; check whether the joined side has one "
                "row per key before submitting:\n- "
                + "\n- ".join(
                    f"{f.window} is computed after a filter on the joined "
                    f"side ({', '.join(f.multiplicity_filters or f.filters)})."
                    for f in multiplicity[:_MAX_REPORTED]
                )
            )
        if pairing:
            parts.append(
                "\n\nNote: a FULL JOIN filter changes which rows pair "
                "and which stay unmatched before this window reads, so "
                "counts, positions and null-extended values can move "
                "even when each side has "
                "one row per key; check the pairing before "
                "submitting:\n- "
                + "\n- ".join(
                    f"{f.window} is computed after a FULL JOIN filter "
                    f"({', '.join(f.pairing_filters)})."
                    for f in pairing[:_MAX_REPORTED]
                )
            )
        hint = "".join(parts)
    else:
        plain = [f for f in findings if not f.advise_only]
        multiplicity = [f for f in findings if f.multiplicity_filters]
        pairing = [f for f in findings if f.pairing_filters]
        parts = []
        if plain:
            parts.append(
                "\n\nNote: a filter narrows this window aggregate's population "
                f"before it reads:\n- {_listed(plain)}\n"
                "Decide which population the question names before submitting."
            )
        if multiplicity:
            parts.append(
                "\n\nNote: an outer join may repeat rows before this "
                "window reads; check whether the joined side has one "
                "row per key before submitting:\n- "
                + "\n- ".join(
                    f"{f.window} is computed after a filter on the joined "
                    f"side ({', '.join(f.multiplicity_filters or f.filters)})."
                    for f in multiplicity[:_MAX_REPORTED]
                )
            )
        if pairing:
            parts.append(
                "\n\nNote: a FULL JOIN filter changes which rows pair "
                "and which stay unmatched before this window reads, so "
                "counts, positions and null-extended values can move "
                "even when each side has "
                "one row per key; check the pairing before "
                "submitting:\n- "
                + "\n- ".join(
                    f"{f.window} is computed after a FULL JOIN filter "
                    f"({', '.join(f.pairing_filters)})."
                    for f in pairing[:_MAX_REPORTED]
                )
            )
        hint = "".join(parts)
    return hint if len(hint) <= limit else hint[: limit - 1] + "…"
