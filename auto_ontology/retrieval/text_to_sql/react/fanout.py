# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregates a join repeats: the ``submit`` check for join fanout.

``SUM(s.rate) FROM suppliers s JOIN asn a ON a.supplier_id = s.id`` adds each
supplier's rate once per ASN, and nothing in the result says so: the query
runs and the totals look plausible. This module finds that shape in one
SELECT at a time. An aggregate is reported when the query also joins a table
that is not among the ones the aggregate reads, and that table's only join
column has values that repeat, so every row it is joined to is counted once
per match.

It only reports what the catalog proves. "Repeats" means profiling saw a
value twice in the column's sample (``distinct_ratio`` below 1.0) and the
column is not a declared single-column key. Everything else leaves the query
alone: a join column with no measured ratio, a join on more than one column,
a joined table that a condition provably narrows to one row per join key,
derived tables, ``COUNT(DISTINCT ...)``, unbound row counts, window aggregates, and
a ``GROUP BY`` that holds a unique key of the joined table. An aggregate over
a subquery or CTE that already aggregated the detail is not affected, because
that inner SELECT is checked on its own and the outer one joins no detail
rows.

"Provably one row per join key" means a ``WHERE``, ``ON`` or aggregate
``FILTER`` condition sets a unique column of the joined table, or every column
of its key besides the join column, to one value: a literal, ``IN`` with one
value, or a scalar subquery that reads the table only through its join column
(``a.id = (SELECT MAX(a2.id) ... WHERE a2.supplier_id = a.supplier_id)``). Any
other condition, such as ``a.qty > 0``, ``a.status = 'OPEN'``, ``IN (1, 2)`` or
a validity window, can keep several rows per key, so the report stands.

Normally a repeat submission is accepted: the question may want one value
per detail row. For an explicit parent count, either scalar or grouped by
one direct parent column, counting the joined rows still counts matches on
retry. Give the model a chance to repair that query while there are turns left.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

from auto_ontology.dal.datasources import fetch_table_key_profile
from auto_ontology.retrieval.text_to_sql.react import config
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext

logger = logging.getLogger(__name__)

_MEASURES = (exp.Sum, exp.Avg, exp.Count)
_MAX_REPORTED = 5

# Bind only a direct count request with a clear end to the noun phrase.
# In particular, "count order lines" does not ask for orders.
_COUNT_TARGET = re.compile(
    r"^(?:how many|(?:what is the )?number of|count(?: the(?: number of)?)?) "
    r"(?:(?:distinct|unique) )?([\w ]+?)"
    r"(?=$| (?:with|that|which|who|where|having|have|had|are|were)\b)"
)
# A trailing grain clarification must name the same entity as the count target.
# Allow a separate imperative clarification, not arbitrary extra sentences.
_COUNT_ONCE = re.compile(
    r"(?:,? count(?:ing)?|[.?] count) each (\w+(?: \w+)*?) (?:only )?once$"
)


@dataclass(frozen=True)
class KeyProfile:
    """What the catalog proves about one table's columns, names lowercased.

    ``unique`` holds a declared single-column primary key and columns profiled
    unique with no repeat in their sample. ``repeats`` holds columns whose
    sample had a value twice, which no unique column can.
    """

    pk: tuple[str, ...] = ()
    unique: frozenset[str] = frozenset()
    repeats: frozenset[str] = frozenset()

    @classmethod
    def from_catalog(cls, row: dict[str, Any]) -> KeyProfile:
        """From :func:`fetch_table_key_profile`'s shape."""
        pk = tuple(str(c).lower() for c in row.get("pk") or ())
        unique = set(pk) if len(pk) == 1 else set()
        repeats = set()
        for name, (is_unique, ratio) in (row.get("columns") or {}).items():
            if ratio is not None and ratio < 1.0:
                repeats.add(name.lower())
            elif is_unique:
                unique.add(name.lower())
        return cls(pk, frozenset(unique), frozenset(repeats - unique))


# (table name, schema or None) -> the table's profile, None when unknown.
ProfileLookup = Callable[[str, str | None], KeyProfile | None]
# source -> column set to one value -> the source's own columns that value reads.
_Fixed = dict[str, dict[str, frozenset[str]]]


class _Columns(Protocol):
    """What the fanout check needs from the catalog: a table's column names."""

    def columns(self, table: str, schema: str | None) -> list[str] | None:
        """Column names of *table*, or ``None`` when the catalog has no such table."""


@dataclass(frozen=True)
class Fanout:
    """One aggregate that a joined table repeats."""

    aggregate: str
    measured: tuple[str, ...]
    detail: str
    detail_alias: str
    key: str
    entity_count: bool = False
    parent_alias: str = ""
    parent_key: str = ""

    def describe(self) -> str:
        read = ", ".join(self.measured)
        key = f"{self.detail_alias}.{self.key}"
        if self.entity_count:
            return (
                f"The question counts {read}, but {self.aggregate} counts joined "
                f"rows. Several {self.detail} rows can match one {read} row "
                f"({key} has repeated values). Count the distinct {read} key, "
                f"use EXISTS, or reduce {self.detail} to one row per {self.key} "
                "before joining."
            )
        return (
            f"{self.aggregate} reads {read} rows, but the join to {self.detail} on "
            f"{key} repeats each of them once per matching {self.detail} row "
            f"({key} has repeated values). Aggregate {self.detail} in a subquery "
            f"or CTE grouped by {self.key} before joining it, or compute each "
            "measure in its own subquery at the grain it belongs to and join "
            "those results. To count rows of one table, count the distinct "
            "values of its key."
        )


@dataclass
class _Source:
    name: str
    schema: str | None
    physical: bool
    alias: str


def find_fanouts(
    statement: exp.Expression,
    catalog: _Columns,
    profile: ProfileLookup,
    *,
    question: str = "",
) -> list[Fanout]:
    """Every aggregate in *statement* that a join repeats; none when unsure."""
    try:
        scopes = traverse_scope(statement)
    except Exception:  # noqa: BLE001 — a shape sqlglot cannot scope is not a finding
        logger.debug("fanout: could not scope the query", exc_info=True)
        return []
    cache: dict[tuple[str, str | None], KeyProfile | None] = {}

    def cached(name: str, schema: str | None) -> KeyProfile | None:
        key = (name.lower(), (schema or "").lower() or None)
        if key not in cache:
            try:
                cache[key] = profile(name, schema)
            except Exception:  # noqa: BLE001 — advisory check; other tables may still have evidence
                logger.warning(
                    "fanout profile unavailable; skipping table", exc_info=True
                )
                cache[key] = None
        return cache[key]

    found: list[Fanout] = []
    for scope in scopes:
        if isinstance(scope.expression, exp.Select):
            found += _ScopeCheck(scope, catalog, cached).fanouts(
                question if scope.expression is statement else ""
            )
    return list(dict.fromkeys(found))


class _ScopeCheck:
    """The fanout check of one SELECT, without the queries nested in it."""

    def __init__(self, scope: Scope, catalog: _Columns, profile: ProfileLookup):
        self.select = scope.expression
        self.scope = scope
        self.catalog = catalog
        self.profile = profile
        self.sources: dict[str, _Source] = {}
        for alias, (_node, source) in scope.selected_sources.items():
            physical = isinstance(source, exp.Table) and bool(source.name)
            self.sources[alias.lower()] = _Source(
                source.name if physical else alias,
                (source.db or None) if physical else None,
                physical,
                alias,
            )
        # Join columns per source: lowercased name -> the name as written.
        self.keys: dict[str, dict[str, str]] = {a: {} for a in self.sources}
        self.uncertain: set[str] = set()
        self.anti_joined: set[str] = set()
        self.grouped: dict[str, set[str]] = {a: set() for a in self.sources}
        self.fixed: _Fixed = {a: {} for a in self.sources}

    def fanouts(self, question: str) -> list[Fanout]:
        if len(self.sources) < 2:
            return []
        count = (
            self._entity_count(question)
            if question and config.entity_count_check_enabled()
            else None
        )
        aggregates = [a for a in self.scope.find_all(*_MEASURES) if _counts_rows(a)]
        if not aggregates and not count:
            return []
        self._read_joins()
        self._read_group_by()
        if count:
            aggregate, parent, detail = count
            owner = self.sources[parent]
            child = self.sources[detail]
            key = self._repeating_key(detail, child)
            if key and (profile := self.profile(owner.name, owner.schema)):
                if len(profile.pk) == 1 and tuple(self.keys[parent]) == profile.pk:
                    return [
                        Fanout(
                            aggregate.sql(),
                            (owner.name,),
                            child.name,
                            child.alias,
                            key,
                            entity_count=True,
                            parent_alias=owner.alias,
                            parent_key=profile.pk[0],
                        )
                    ]
        found = []
        for aggregate in aggregates:
            measured = self._measured(aggregate)
            if not measured:
                continue
            # ``SUM(x) FILTER (WHERE a.id = 2)`` keeps one row of ``a`` for
            # this aggregate only.
            filtered: _Fixed = {a: {} for a in self.sources}
            if isinstance(aggregate.parent, exp.Filter):
                where = aggregate.parent.expression
                for conjunct in _conjuncts(getattr(where, "this", where)):
                    self._read_fixed(conjunct, filtered)
            for alias, source in self.sources.items():
                if alias in measured:
                    continue
                key = self._repeating_key(alias, source, filtered[alias])
                if key:
                    found.append(
                        Fanout(
                            aggregate.sql(),
                            tuple(self.sources[a].name for a in sorted(measured)),
                            source.name,
                            source.alias,
                            key,
                        )
                    )
        return found

    def _entity_count(self, question: str) -> tuple[exp.Count, str, str] | None:
        """The single requested count and parent/detail aliases, when explicit."""
        if len(self.sources) != 2 or not all(s.physical for s in self.sources.values()):
            return None
        projections = [e.unalias() for e in self.select.expressions]
        counts = [e for e in projections if isinstance(e, exp.Count)]
        if len(counts) != 1:
            return None
        count = counts[0]
        if not (
            isinstance(count.this, (exp.Star, exp.Column))
            or (isinstance(count.this, exp.Literal) and count.this.is_number)
        ):
            return None
        # Multiple instructions or an explicit per-match request can make a
        # repeated parent intentional. Fall back to the ordinary fanout check.
        text = " ".join(question.lower().split()).rstrip("?.!")
        # A contrast between filters ("open rather than closed") keeps the target.
        if re.search(r"\brather than count(?:ing)?\b", text):
            return None
        once = _COUNT_ONCE.search(text)
        if once:
            text = text[: once.start()]
            # Don't strip a negated clarification or bind it across a second request.
            if re.search(r"\b(and|or|plus|also|not|without|instead|avoid)\b", text):
                return None
        if re.search(r"[.,;:?!]|\b(per|each|duplicates?|repeated|every)\b", text):
            return None
        group = self.select.args.get("group")
        target_text, group_text = text, ""
        if group is not None:
            target_text, _, group_text = text.rpartition(" by ")
        match = _COUNT_TARGET.match(target_text)
        if not match:
            return None
        target = match[1].replace("_", " ")
        if once:
            # Require the same noun, allowing only a simple plural (supplier/suppliers).
            noun = once[1].replace("_", " ")
            if target not in (noun, noun + "s"):
                return None
        parents = [
            alias
            for alias, source in self.sources.items()
            if source.name.lower().replace("_", " ") == target
        ]
        if len(parents) != 1:
            return None
        parent = parents[0]
        detail = next(a for a in self.sources if a != parent)
        filters = target_text[match.end() :]
        if group is not None:
            # Require the same direct parent column in the projection,
            # GROUP BY and question. Do not infer expressions or ordinals.
            dimensions = [e for e in projections if e is not count]
            if (
                len(dimensions) != 1
                or len(group.expressions) != 1
                or any(v for k, v in group.args.items() if k != "expressions")
            ):
                return None
            dimension = dimensions[0]
            grouped = group.expressions[0]
            if (
                not isinstance(dimension, exp.Column)
                or not isinstance(grouped, exp.Column)
                or self._alias_of(dimension) != parent
                or self._alias_of(grouped) != parent
                or dimension.name.lower() != grouped.name.lower()
            ):
                return None
            # A filter can precede or follow the named grouping column.
            name = dimension.name.lower().replace("_", " ")
            if group_text != name and not group_text.startswith(f"{name} with "):
                return None
            # Only the trailing filter, not the grouping column, can name the detail.
            filters += group_text.removeprefix(name)
        elif len(projections) != 1:
            return None
        if once and once.group().startswith((".", "?")):
            # Bind across a sentence boundary only if the request names both
            # sides. A second mention can mean the opposite endpoint, but a
            # detail name can itself contain the parent name.
            rest = filters.replace("_", " ")
            detail_name = self.sources[detail].name.lower().replace("_", " ")
            rest, mentions = re.subn(rf"\b{re.escape(detail_name)}\b", " ", rest)
            if not mentions or re.search(
                rf"\b{re.escape(target.removesuffix('s'))}s?\b", rest
            ):
                return None
        return count, parent, detail

    # -- columns ---------------------------------------------------------

    def _local(self, column: exp.Column) -> bool:
        return column.find_ancestor(exp.Select) is self.select

    def _alias_of(self, column: exp.Column) -> str | None:
        """The source of this SELECT that *column* reads, when certain."""
        qualifier = (column.table or "").lower()
        if qualifier:
            return qualifier if qualifier in self.sources else None
        name = column.name.lower()
        owners = [alias for alias in self.sources if self._has_column(alias, name)]
        return owners[0] if len(owners) == 1 else None

    def _has_column(self, alias: str, name: str) -> bool:
        """Whether *alias* is a catalog table with a column *name* (lowercased)."""
        source = self.sources.get(alias)
        if source is None or not source.physical:
            return False
        columns = self.catalog.columns(source.name, source.schema) or []
        return name in {c.lower() for c in columns}

    def _measured(self, aggregate: exp.Expression) -> set[str] | None:
        """The sources *aggregate* adds up; None when any is unknown.

        A column read only to pick a ``CASE`` or ``IF`` branch is not added up:
        ``SUM(CASE WHEN a.qty > 0 THEN s.rate END)`` adds ``s`` rows, once per
        ``a`` row. With no column in any branch the condition's are the ones.
        """
        local = [c for c in aggregate.this.find_all(exp.Column) if self._local(c)]
        columns = [c for c in local if not _picks_branch(c, aggregate)] or local
        aliases = {self._alias_of(c) for c in columns}
        if not aliases or None in aliases:
            return None
        return aliases  # type: ignore[return-value]

    # -- joins -------------------------------------------------------------

    def _read_joins(self) -> None:
        """Equi-join columns per source, and sources whose joins are unclear."""
        conditions: list[exp.Expression] = []
        first = self.select.args.get("from_") or self.select.args.get("from")
        # The sources a join's USING can name: those left of it.
        left = [first.this.alias_or_name.lower()] if first else []
        for join in self.select.args.get("joins") or []:
            right = join.this.alias_or_name.lower()
            if join.args.get("method"):  # NATURAL: the columns are implicit
                self.uncertain.add(right)
            if on := join.args.get("on"):
                conditions.append(on)
            for using in join.args.get("using") or []:
                self._read_using(left, right, using.name)
            left.append(right)
        if where := self.select.args.get("where"):
            conditions.append(where.this)
        for condition in conditions:
            for conjunct in _conjuncts(condition):
                self._read_conjunct(conjunct)
        self._read_anti_joins()

    def _read_anti_joins(self) -> None:
        """A LEFT join cannot repeat rows when WHERE keeps only its nonmatches."""
        where = self.select.args.get("where")
        if where is None:
            return
        nulls: dict[str, set[str]] = {}
        for conjunct in _conjuncts(where.this):
            if not isinstance(conjunct, exp.Is) or not isinstance(
                conjunct.expression, exp.Null
            ):
                continue
            column = _unparen(conjunct.this)
            if isinstance(column, exp.Column) and self._local(column):
                if alias := self._alias_of(column):
                    nulls.setdefault(alias, set()).add(column.name.lower())
        for join in self.select.args.get("joins") or []:
            alias = join.this.alias_or_name.lower()
            if join.side != "LEFT" or alias not in nulls:
                continue
            source = self.sources.get(alias)
            if source is None or not source.physical:
                continue
            # A sampled unique column can still be nullable. Only declared PK
            # columns, or bare equality operands (NULL cannot match), prove it.
            profile = self.profile(source.name, source.schema)
            nonnull = set(profile.pk) if profile else set()
            nonnull.update(c.name.lower() for c in join.args.get("using") or [])
            on = join.args.get("on")
            for conjunct in _conjuncts(on) if on is not None else []:
                if not isinstance(conjunct, exp.EQ):
                    continue
                left, right = _unparen(conjunct.this), _unparen(conjunct.expression)
                for column, other in ((left, right), (right, left)):
                    if (
                        isinstance(column, exp.Column)
                        and self._local(column)
                        and self._alias_of(column) == alias
                        and isinstance(other, exp.Column)
                        and self._local(other)
                        and self._alias_of(other) not in (None, alias)
                    ):
                        nonnull.add(column.name.lower())
            if nulls[alias] & nonnull:
                self.anti_joined.add(alias)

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
                a, b = self._alias_of(left), self._alias_of(right)
                if a and b and a != b and self._local(left) and self._local(right):
                    self.keys[a].setdefault(left.name.lower(), left.name)
                    self.keys[b].setdefault(right.name.lower(), right.name)
                    return
        self._read_fixed(conjunct, self.fixed)

    def _read_fixed(self, conjunct: exp.Expression, fixed: _Fixed) -> None:
        """Record the column *conjunct* sets to one value, if it sets one.

        ``fixed[source][column]`` is the source's own columns the value reads,
        empty for a literal, so a correlated value is checked against the join
        column once it is known.
        """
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
            if not isinstance(column, exp.Column) or not self._local(column):
                continue
            alias = self._alias_of(column)
            if alias is None:
                continue
            reads = self._value_reads(_unparen(value), alias)
            if reads is not None:
                fixed[alias][column.name.lower()] = reads
                return

    def _value_reads(self, value: exp.Expression, alias: str) -> frozenset[str] | None:
        """*alias*'s columns a single *value* reads; None when it is not one value.

        A literal reads none. A scalar subquery reads the columns it names on
        *alias* from outside; one that reuses the name *alias* inside is unclear.
        """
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
        outputs = {
            e.alias.lower(): e.unalias() for e in self.select.expressions if e.alias
        }
        for item in group.expressions:
            item = _unparen(item)
            if isinstance(item, exp.Literal) and item.is_int:
                position = int(item.this) - 1
                if 0 <= position < len(self.select.expressions):
                    item = _unparen(self.select.expressions[position].unalias())
            elif (
                isinstance(item, exp.Column)
                and not item.table
                and self._alias_of(item) is None
                and item.name.lower() in outputs
            ):
                item = _unparen(outputs[item.name.lower()])
            if isinstance(item, exp.Column) and (alias := self._alias_of(item)):
                self.grouped[alias].add(item.name.lower())

    # -- the finding -------------------------------------------------------

    def _repeating_key(
        self,
        alias: str,
        source: _Source,
        filtered: dict[str, frozenset[str]] | None = None,
    ) -> str | None:
        """The join column through which *alias* repeats the other rows, if proven.

        *filtered* is what the aggregate's own ``FILTER`` sets, beside the
        conditions of the whole SELECT.
        """
        keys = self.keys.get(alias) or {}
        if (
            not source.physical
            or alias in self.uncertain
            or alias in self.anti_joined
            or len(keys) != 1
        ):
            return None
        profile = self.profile(source.name, source.schema)
        if profile is None:
            return None
        ((key, written),) = keys.items()
        if key in profile.unique or key not in profile.repeats:
            return None
        grouped = self.grouped.get(alias) or set()
        if grouped & profile.unique or (profile.pk and set(profile.pk) <= grouped):
            # One row of it per group: grouping by its key undoes the repeat.
            return None
        fixed = {**self.fixed[alias], **(filtered or {})}
        # The join column is one value per key, so a value read through it is.
        pinned = {column for column, reads in fixed.items() if reads <= {key}}
        if pinned & profile.unique or (
            profile.pk and set(profile.pk) <= pinned | {key}
        ):
            # At most one of its rows per join key: nothing is repeated.
            return None
        return written


def _counts_rows(aggregate: exp.Expression) -> bool:
    """Whether *aggregate* adds up rows, so repeating a row changes it."""
    if isinstance(aggregate.find_ancestor(exp.Window, exp.Select), exp.Window):
        return False
    argument = aggregate.this
    return argument is not None and not isinstance(argument, (exp.Distinct, exp.Star))


def _picks_branch(column: exp.Column, aggregate: exp.Expression) -> bool:
    """Whether *column* only decides which ``CASE``/``IF`` branch *aggregate* adds."""
    node: exp.Expression | None = column
    while node is not None and node is not aggregate:
        parent = node.parent
        if isinstance(parent, (exp.If, exp.Case)) and node.arg_key == "this":
            return True
        node = parent
    return False


def _unparen(node: exp.Expression) -> exp.Expression:
    """*node* without parentheses; a cast stays, since it can merge keys."""
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def _bare(node: exp.Expression) -> exp.Expression:
    while isinstance(node, (exp.Paren, exp.Cast, exp.TryCast)):
        node = node.this
    return node


def _conjuncts(condition: exp.Expression) -> list[exp.Expression]:
    condition = _bare(condition) if isinstance(condition, exp.Paren) else condition
    if isinstance(condition, exp.And):
        return _conjuncts(condition.this) + _conjuncts(condition.expression)
    return [condition]


# -- the catalog -------------------------------------------------------------


class CatalogKeyProfiles:
    """:data:`ProfileLookup` over the catalog the episode's SQL checks loaded.

    A table name that more than one schema has, and the query does not
    qualify, is unknown rather than guessed: the database's search path picks.
    """

    def __init__(self, schemas: dict[str, Any]):
        self._schemas = schemas

    def __call__(self, table: str, schema: str | None) -> KeyProfile | None:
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
        row = fetch_table_key_profile(ids[0])
        return KeyProfile.from_catalog(row) if row else None


def key_profiles(ctx: ToolContext, database_name: str | None) -> ProfileLookup:
    """The profiles of *database_name*'s tables, from the catalog loaded for it."""
    return CatalogKeyProfiles(ctx.schemas.get(database_name) or {})


def safe_find_fanouts(
    statement: exp.Expression,
    catalog: _Columns,
    ctx: ToolContext,
    database_name: str | None,
) -> list[Fanout]:
    """:func:`find_fanouts`, where a failing lookup supplies no evidence for that table.

    The check only advises against a query that already passed the others, so
    an error in it must not keep the query from running.
    """
    if not config.fanout_check_enabled():
        return []
    try:
        return find_fanouts(
            statement, catalog, key_profiles(ctx, database_name), question=ctx.question
        )
    except Exception:  # noqa: BLE001
        logger.warning("fanout check failed; not applied", exc_info=True)
        return []


def _listed(fanouts: list[Fanout]) -> str:
    return "\n- ".join(f.describe() for f in fanouts[:_MAX_REPORTED])


def submit_refusal(
    ctx: ToolContext,
    fanouts: list[Fanout],
    sql: str,
    resubmit: str = "submit this version",
) -> str | None:
    """Why ``submit`` refuses *sql*, or ``None`` to accept it.

    *resubmit* says how to send the same query again, as in ``submit``. On the
    last answer attempt a profile alone cannot establish a mismatch.
    """
    if not config.fanout_check_enabled() or not fanouts or ctx.last_answer_attempt:
        return None
    if any(f.entity_count for f in fanouts):
        return f"Not accepted. {_listed(fanouts)}"
    if sql in ctx.fanout_refused:
        return None
    ctx.fanout_refused.add(sql)
    return (
        "Not accepted. A join repeats the rows an aggregate adds up:\n- "
        f"{_listed(fanouts)}\nIf the question does want one value per row of the "
        f"joined table, {resubmit} again unchanged."
    )


def run_sql_hint(fanouts: list[Fanout], limit: int) -> str:
    """A note of at most *limit* chars for ``run_sql``'s result; it only warns."""
    if not config.fanout_check_enabled() or not fanouts or limit < 2:
        return ""
    hint = (
        f"\n\nNote: a join repeats the rows an aggregate adds up:\n- {_listed(fanouts)}"
    )
    return hint if len(hint) <= limit else hint[: limit - 1] + "…"
