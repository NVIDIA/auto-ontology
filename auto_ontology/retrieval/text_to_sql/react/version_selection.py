# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile a caller-verified SQLite record-version rule into query-local CTEs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, build_scope

RELATION = "ao_locked_versions"
RANKED = "ao_lock_ranked"
ORIGINAL_ID = "ao_original_id"
ORIGINAL_LABEL = "ao_original_label"
VERSION_RANK = "ao_version_rank"
_RESERVED_RELATIONS = {RELATION, RANKED}


def _identifier(name: str) -> str:
    return exp.to_identifier(name, quoted=True).sql(dialect="sqlite")


class VersionSelectionError(ValueError):
    """The SQL is not usable with a managed record-version selection."""


@dataclass(frozen=True)
class VersionSelection:
    """An explicit, verified SQLite version rule attached to one agent request.

    The caller must establish that corrections link directly to originals,
    timestamps are ISO-8601, and latest means timestamp then sequence then key.
    This object compiles that rule; it does not discover it from prose.
    """

    table: str
    primary_key: str
    original_label: str
    corrects: str
    recorded_at: str
    sequence: str
    cutoff: date
    columns: tuple[str, ...]

    def __post_init__(self) -> None:
        names = {name.casefold() for name in self.columns}
        if (
            not self.table.strip()
            or self.table.casefold() in _RESERVED_RELATIONS
            or len(names) != len(self.columns)
            or any(not name.strip() for name in names)
            or names & {ORIGINAL_ID, ORIGINAL_LABEL, VERSION_RANK}
            or {
                self.primary_key.casefold(),
                self.original_label.casefold(),
                self.corrects.casefold(),
                self.recorded_at.casefold(),
                self.sequence.casefold(),
            }
            - names
        ):
            raise ValueError("Invalid table or columns for managed version selection")

    def instruction(self) -> str:
        return (
            f"For this request, use {RELATION} instead of raw "
            f"{_identifier(self.table)} in the final SQL. It contains one latest "
            f"version per original through the entire day {self.cutoff.isoformat()}, "
            f"using {_identifier(self.recorded_at)}. The relation already applies "
            "this version cutoff and chooses the latest eligible version. Do not "
            "repeat that cutoff or rank versions again. Apply any separate business "
            "date filters from the question or evidence to the relevant columns "
            "(such as the issue or transaction date), keeping their exact bounds "
            "and inclusivity. Keep any requested aggregation and rounding. "
            f"Use {ORIGINAL_ID} to join to keys that identify original records "
            f"and {ORIGINAL_LABEL} to show the original "
            f"{_identifier(self.original_label)}. Use the other columns for "
            "the selected version's values. Reference the relation "
            "unqualified; do not define it yourself. Other question and "
            "evidence requirements still apply."
        )

    def _ctes(self) -> list[exp.CTE]:
        table, key, label, corrects, recorded, sequence = map(
            _identifier,
            (
                self.table,
                self.primary_key,
                self.original_label,
                self.corrects,
                self.recorded_at,
                self.sequence,
            ),
        )
        columns = ", ".join(map(_identifier, self.columns))
        query = sqlglot.parse_one(
            f"""WITH {RANKED} AS (
                SELECT v.*, o.{key} AS {ORIGINAL_ID},
                    o.{label} AS {ORIGINAL_LABEL},
                    ROW_NUMBER() OVER (
                        PARTITION BY o.{key}
                        ORDER BY JULIANDAY(v.{recorded}) DESC,
                                 v.{sequence} DESC, v.{key} DESC
                    ) AS {VERSION_RANK}
                FROM {table} AS v
                JOIN {table} AS o ON o.{key} = COALESCE(v.{corrects}, v.{key})
                WHERE o.{corrects} IS NULL
                    AND DATE(v.{recorded}) <= '{self.cutoff.isoformat()}'
            ), {RELATION} AS (
                SELECT {columns}, {ORIGINAL_ID}, {ORIGINAL_LABEL}
                FROM {RANKED} WHERE {VERSION_RANK} = 1
            ) SELECT * FROM {RELATION}""",
            read="sqlite",
        )
        return list(query.args["with_"].expressions)

    def expand(self, sql: str, *, final: bool) -> str:
        """Inject the selection into managed queries; permit raw exploratory reads."""
        try:
            statements = sqlglot.parse(sql, read="sqlite")
        except SqlglotError as error:
            raise VersionSelectionError("Expected valid SQLite SQL") from error
        if len(statements) != 1 or not isinstance(statements[0], exp.Query):
            raise VersionSelectionError("Expected one SELECT query")
        tree = statements[0]
        for cte in tree.find_all(exp.CTE):
            if cte.alias.casefold() in _RESERVED_RELATIONS:
                raise VersionSelectionError(f"Do not redefine {RELATION}")
        references = list(tree.find_all(exp.Table))
        if not final and not any(t.name.casefold() == RELATION for t in references):
            return sql
        for table in references:
            name = table.name.casefold()
            if name in {self.table.casefold(), RANKED}:
                raise VersionSelectionError(f"Read {RELATION} instead of raw history")
            if name == RELATION and (table.db or table.catalog):
                raise VersionSelectionError(f"Do not qualify {RELATION}")
        try:
            scope = build_scope(tree)
            uses_selection = scope is not None and _uses_selection(scope, frozenset())
        except SqlglotError as error:
            raise VersionSelectionError(
                "Could not resolve the query's sources"
            ) from error
        if not uses_selection:
            raise VersionSelectionError(
                f"Read {RELATION} in the result's FROM/JOIN path"
            )
        if with_clause := tree.args.get("with_"):
            with_clause.set("expressions", self._ctes() + with_clause.expressions)
        else:
            tree.set("with_", exp.With(expressions=self._ctes()))
        return tree.sql(dialect="sqlite")


def _uses_selection(scope: Scope, seen: frozenset[int]) -> bool:
    if id(scope) in seen:
        return False
    seen = seen | {id(scope)}
    # SQLGlot renamed the scope list for UNION, INTERSECT, and EXCEPT.
    branches = getattr(scope, "set_operation_scopes", None)
    if branches is None:
        branches = scope.union_scopes
    if branches:
        return all(_uses_selection(child, seen) for child in branches)
    return any(
        (isinstance(source, exp.Table) and source.name.casefold() == RELATION)
        or (isinstance(source, Scope) and _uses_selection(source, seen))
        for _, source in scope.selected_sources.values()
    )
