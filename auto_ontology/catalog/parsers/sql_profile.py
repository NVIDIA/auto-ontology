# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import sqlglot
from sqlglot import exp


@dataclass(frozen=True)
class SqlQueryProfile:
    """Structural facts about a SQL statement, derived from its AST."""

    operation: str
    patterns: tuple[str, ...]
    cte_count: int
    join_count: int
    union_count: int
    membership_count: int
    has_aggregation: bool
    source_tables: tuple[str, ...]
    target_tables: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "patterns": list(self.patterns),
            "cte_count": self.cte_count,
            "join_count": self.join_count,
            "union_count": self.union_count,
            "membership_count": self.membership_count,
            "has_aggregation": self.has_aggregation,
            "source_tables": list(self.source_tables),
            "target_tables": list(self.target_tables),
        }


_AGGREGATES = (
    exp.Count,
    exp.Sum,
    exp.Avg,
    exp.Min,
    exp.Max,
    exp.ArrayAgg,
    exp.GroupConcat,
)


def _table_name(table: exp.Table) -> str:
    """Render a table as schema.table when it has a schema prefix."""
    parts = [part for part in (table.catalog, table.db, table.name) if part]
    return ".".join(str(part) for part in parts)


def _table_names(
    statement: exp.Expression,
    *,
    exclude: set[str] | None = None,
) -> tuple[str, ...]:
    ctes = {cte.alias.lower() for cte in statement.find_all(exp.CTE)}
    excluded = exclude or set()
    return tuple(
        sorted(
            {
                table.name.lower()
                for table in statement.find_all(exp.Table)
                if table.name.lower() not in ctes and table.name.lower() not in excluded
            }
        )
    )


def _operation(statement: exp.Expression) -> str:
    if isinstance(statement, exp.Insert):
        if statement.expression is not None:
            return "INSERT_SELECT"
        return "INSERT"
    if isinstance(statement, exp.Update):
        return "UPDATE"
    if isinstance(statement, exp.Delete):
        return "DELETE"
    if isinstance(statement, exp.Create):
        return "CREATE"
    if isinstance(statement, (exp.Union, exp.Intersect, exp.Except)):
        return "SET_OPERATION"
    if isinstance(statement, exp.Select):
        return "SELECT"
    return type(statement).__name__.upper()


def _membership_count(statement: exp.Expression) -> int:
    return sum(1 for _ in statement.find_all(exp.In, exp.Exists))


def classify_sql(sql: str, dialects: list[str] | None = None) -> SqlQueryProfile | None:
    """Return deterministic structural categories for *sql*.

    Returns ``None`` when no configured dialect can parse the statement.
    """
    statement: exp.Expression | None = None
    for dialect in dialects or ["clickhouse"]:
        try:
            statement = sqlglot.parse_one(sql, dialect=dialect)
            break
        except Exception:
            continue
    if statement is None:
        return None

    try:
        joins = sum(
            len(select.args.get("joins") or [])
            for select in statement.find_all(exp.Select)
        )
        unions = sum(1 for _ in statement.find_all(exp.Union))
        ctes = len(tuple(statement.find_all(exp.CTE)))
        memberships = _membership_count(statement)
        has_aggregation = any(True for _ in statement.find_all(*_AGGREGATES))
        operation = _operation(statement)
        targets: tuple[str, ...] = ()
        target_names: set[str] = set()
        if isinstance(statement, exp.Insert) and isinstance(statement.this, exp.Table):
            targets = (_table_name(statement.this),)
            target_names = {statement.this.name.lower()}
        source_tables = _table_names(statement, exclude=target_names)

        patterns: list[str] = []
        if joins:
            patterns.append("DIRECT_JOIN")
        if memberships:
            patterns.append("MEMBERSHIP")
        if unions:
            patterns.append("UNION_COMPATIBLE")
        if operation in {"INSERT", "INSERT_SELECT", "UPDATE", "DELETE"}:
            patterns.append("LINEAGE_OR_MUTATION")
        if ctes:
            patterns.append("CTE_PIPELINE")
        if has_aggregation:
            patterns.append("AGGREGATION")
        if not patterns:
            patterns.append("TABLE_REFERENCE")
    except Exception:
        return None

    return SqlQueryProfile(
        operation=operation,
        patterns=tuple(patterns),
        cte_count=ctes,
        join_count=joins,
        union_count=unions,
        membership_count=memberships,
        has_aggregation=has_aggregation,
        source_tables=source_tables,
        target_tables=targets,
    )
