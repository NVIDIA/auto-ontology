# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A bounded clarification for parallel declared keys with interchangeable labels."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlglot import exp
from sqlglot.errors import OptimizeError
from sqlglot.optimizer.scope import Scope, traverse_scope

if TYPE_CHECKING:
    from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
    from auto_ontology.retrieval.text_to_sql.react.run_sql import CatalogNames

_SLOT = re.compile(r"(.+)_(?:[a-z]|\d+)(_(?:id|key|ref|identifier))?", re.I)
_INCLUSIVE = re.compile(
    r"\b(?:either|both|any|all)\s+(?:of\s+)?(?:the\s+)?(?:two\s+)?(?:[\w-]+\s+){0,2}roles?\b|\b(?:regardless|irrespective) of (?:the |their )?role\b",
    re.I,
)


@dataclass(frozen=True)
class UnmappedPair:
    source_schema: str
    source: str
    target_schema: str
    target: str
    key: str
    columns: tuple[str, str]
    clarification: str


def anonymous_slots(names: list[str]) -> bool:
    """Party_a_id/party_b_id, not payer_id/payee_id or origin/destination."""
    if len(names) != 2:
        return False
    a, b = (_SLOT.fullmatch(n.casefold()) for n in names)
    return a is not None and b is not None and a.groups() == b.groups()


def _physical(
    column: exp.Expression, scope: Scope, catalog: CatalogNames | None
) -> exp.Table | None:
    if not isinstance(column, exp.Column):
        return None
    if column.table:
        alias = column.table.casefold()
        # A local derived alias shadows an outer table. Never assign it another's keys.
        while scope is not None:
            for name, (_, src) in scope.selected_sources.items():
                if name.casefold() == alias:
                    return src if isinstance(src, exp.Table) else None
            if not scope.can_be_correlated:
                break
            scope = scope.parent
        return None
    tables = [t for _, t in scope.selected_sources.values()]
    if not all(isinstance(t, exp.Table) for t in tables):
        return None
    if len(tables) == 1:
        return tables[0]
    # Unqualified columns need a unique local owner, not a preferred alias.
    if catalog is None:
        return None
    matches = []
    for t in tables:
        names = catalog.columns(t.name, t.db or None)
        if names is None:
            return None
        if column.name.casefold() in {n.casefold() for n in names}:
            matches.append(t)
    return matches[0] if len(matches) == 1 else None


def _touches_pair(
    statement: exp.Expression, pair: UnmappedPair, catalog: CatalogNames | None
) -> bool:
    scopes = traverse_scope(statement) or []
    by_expr = {id(s.expression): s for s in scopes}
    keys = {n.casefold() for n in pair.columns}

    def side(node: exp.Expression, scope: Scope) -> str:
        node = node.unnest()
        table = _physical(node, scope, catalog)
        if table is None or table.catalog:
            return ""

        def is_table(schema: str, name: str) -> bool:
            return table.name.casefold() == name.casefold() and (
                not table.db or table.db.casefold() == schema.casefold()
            )

        if is_table(pair.source_schema, pair.source) and node.name.casefold() in keys:
            return "fk"
        if (
            is_table(pair.target_schema, pair.target)
            and node.name.casefold() == pair.key.casefold()
        ):
            return "pk"
        return ""

    for scope in scopes:
        for p in scope.find_all(exp.EQ, exp.In):
            if not p.find_ancestor(exp.Join, exp.Where):
                continue
            lhs = side(p.this, scope)
            if not lhs:
                continue
            opposite = "pk" if lhs == "fk" else "fk"
            if isinstance(p, exp.EQ):
                if side(p.expression, scope) == opposite:
                    return True
            elif any(side(x, scope) == opposite for x in p.expressions):
                return True
            elif (query := p.args.get("query")) is not None:
                inner = query.unnest()
                branches = inner.flatten() if isinstance(inner, exp.Union) else (inner,)
                for b in branches:
                    sub = by_expr.get(id(b))
                    if (
                        sub is not None
                        and isinstance(b, exp.Select)
                        and len(b.expressions) == 1
                        and side(b.expressions[0].unalias(), sub) == opposite
                    ):
                        return True
    return False


def missing_binding(
    ctx: ToolContext,
    statement: exp.Expression | None,
    catalog: CatalogNames | None = None,
) -> str | None:
    """Ask only for an unresolved, physically identifiable FK/PK comparison.

    Supplied evidence, a retrieved definition or an explicitly inclusive request
    takes precedence. Don't infer the meaning of derived expressions or keys.
    """
    if (
        not ctx.unmapped_join_pairs
        or not ctx.information_answers
        or ctx.submit_sql is not None
        or ctx.evidence
        or ctx.join_definition_seen
        or _INCLUSIVE.search(ctx.question)
        or statement is None
    ):
        return None
    words = set(re.findall(r"[\w]+", ctx.question.casefold()))
    for pair in ctx.unmapped_join_pairs.values():
        if any(n.casefold() in words for n in pair.columns):
            continue
        try:
            if _touches_pair(statement, pair, catalog):
                return pair.clarification
        except OptimizeError:
            # An unresolved scope isn't evidence of a role binding.
            continue
    return None
