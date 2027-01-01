"""Reject final median SQL that has no median calculation in its output path."""

from __future__ import annotations

import re

from sqlglot import exp


_MEDIAN = re.compile(r"\bmedian\b", re.IGNORECASE)
_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
_GROUPED = re.compile(r"\b(?:per|by|for each)\b", re.IGNORECASE)
_REJECTION = (
    "Not accepted. The question asks for a median, but the final query does not "
    "show a median calculation. Use a native MEDIAN or PERCENTILE_CONT(0.5), "
    "or rank values within each group and average only the central one or two "
    "rows. A plain AVG and an uncorrelated scalar subquery are not medians."
)


def median_requires_sql(question: str) -> bool:
    return bool(_MEDIAN.search(question) and _DATE.search(question))


def _evaluate(
    expression: exp.Expression, values: dict[str, int], integer_division: bool
) -> int | bool:
    if isinstance(expression, exp.Paren):
        return _evaluate(expression.this, values, integer_division)
    if isinstance(expression, exp.Column):
        return values[expression.name.lower()]
    if isinstance(expression, exp.Literal) and expression.is_number:
        return int(expression.this)
    if isinstance(expression, exp.Abs):
        return abs(_evaluate(expression.this, values, integer_division))
    if isinstance(expression, exp.In):
        return _evaluate(expression.this, values, integer_division) in [
            _evaluate(item, values, integer_division) for item in expression.expressions
        ]
    if isinstance(expression, exp.Not):
        return not _evaluate(expression.this, values, integer_division)
    if isinstance(expression, exp.Binary):
        left = _evaluate(expression.this, values, integer_division)
        right = _evaluate(expression.expression, values, integer_division)
        if isinstance(expression, exp.Add):
            return left + right
        if isinstance(expression, exp.Sub):
            return left - right
        if isinstance(expression, exp.Div):
            if not integer_division:
                raise ValueError("division semantics are not verified for this dialect")
            return left // right
        if isinstance(expression, exp.EQ):
            return left == right
        if isinstance(expression, exp.NEQ):
            return left != right
        if isinstance(expression, exp.LT):
            return left < right
        if isinstance(expression, exp.LTE):
            return left <= right
        if isinstance(expression, exp.GT):
            return left > right
        if isinstance(expression, exp.GTE):
            return left >= right
        if isinstance(expression, exp.And):
            return bool(left and right)
        if isinstance(expression, exp.Or):
            return bool(left or right)
    raise ValueError("unsupported median rank predicate")


def _selects_center_rows(
    predicate: exp.Expression,
    row_ranks: dict[str, exp.Window],
    counts: dict[str, exp.Window],
    integer_division: bool,
) -> bool:
    try:
        for count in range(1, 33):
            selected = set()
            for row_number in range(1, count + 1):
                values = {name: count for name in counts}
                for name, window in row_ranks.items():
                    order = window.args.get("order")
                    if order is None or not order.expressions:
                        return False
                    descending = bool(order.expressions[0].args.get("desc"))
                    values[name] = count + 1 - row_number if descending else row_number
                if _evaluate(predicate, values, integer_division):
                    selected.add(row_number)
            middle = {(count + 1) // 2, (count + 2) // 2}
            if selected != middle:
                return False
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return False
    return True


def median_submission_problem(
    question: str, statement: exp.Expression | None, dialect: str | None = None
) -> str | None:
    if not _MEDIAN.search(question) or not isinstance(statement, exp.Select):
        return None
    dates = set(_DATE.findall(question))
    literals = {str(literal.this) for literal in statement.find_all(exp.Literal)}
    if dates and not dates.issubset(literals):
        return "Not accepted. The median query omits a date stated in the question."
    if (
        _GROUPED.search(question)
        and not statement.args.get("group")
        and not statement.args.get("distinct")
    ):
        return "Not accepted. The median question asks for groups, but the query does not return one row per group."
    projections = statement.expressions
    if any(projection.find(exp.Median) for projection in projections):
        return None
    for projection in projections:
        for percentile in projection.find_all(exp.PercentileCont, exp.PercentileDisc):
            quantile = percentile.this
            if isinstance(quantile, exp.Literal) and quantile.this == "0.5":
                return None
    source = statement.args.get("from_")
    source_table = source.this if source else None
    ctes = statement.args.get("with_")
    if not isinstance(source_table, exp.Table) or ctes is None:
        return _REJECTION
    ranked = next(
        (
            cte.this
            for cte in ctes.expressions
            if cte.alias_or_name.lower() == source_table.name.lower()
        ),
        None,
    )
    if not isinstance(ranked, exp.Select):
        return _REJECTION
    row_ranks: dict[str, exp.Window] = {}
    counts: dict[str, exp.Window] = {}
    for projection in ranked.expressions:
        if not isinstance(projection, exp.Alias) or not isinstance(
            projection.this, exp.Window
        ):
            continue
        window = projection.this
        if isinstance(window.this, exp.RowNumber):
            row_ranks[projection.alias.lower()] = window
        elif isinstance(window.this, exp.Count):
            counts[projection.alias.lower()] = window
    where = statement.args.get("where")
    if (
        not row_ranks
        or where is None
        or not any(projection.find(exp.Avg) for projection in projections)
    ):
        return _REJECTION
    integer_division = (dialect or "").lower() in {
        "sqlite",
        "postgres",
        "postgresql",
        "tsql",
    }
    if not _selects_center_rows(where.this, row_ranks, counts, integer_division):
        return _REJECTION
    group = statement.args.get("group")
    windows = [*row_ranks.values(), *counts.values()]
    partitions = [
        {column.name.lower() for column in window.args.get("partition_by") or []}
        for window in windows
    ]
    if group:
        groups = {
            column.name.lower()
            for column in group.expressions
            if isinstance(column, exp.Column)
        }
        if not groups or any(partition != groups for partition in partitions):
            return "Not accepted. The median ranks must partition by the output groups."
    elif any(partitions) and not statement.args.get("distinct"):
        return "Not accepted. The median query partitions values but does not return one row per group."
    return None
