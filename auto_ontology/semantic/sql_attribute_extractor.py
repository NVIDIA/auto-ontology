# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM extraction of derived business metrics (SqlAttributes) from table columns.

Gated by the ``table_sql_attributes_enabled`` feature flag (see
:func:`auto_ontology.infra.feature_flags.is_flag_enabled`).
"""

from __future__ import annotations

import json
import logging
import numbers
import re
from decimal import Decimal, InvalidOperation
from typing import Any

import sqlglot
from langchain_core.messages import HumanMessage, SystemMessage
from sqlglot import exp

from auto_ontology.semantic.models import (
    SqlAttributeExtractionResult,
    SqlAttributeProposal,
)
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    invoke_with_structured_output,
)
from auto_ontology.utils.sql_equivalence import SQL_ERRORS, sql_equivalence_key

logger = logging.getLogger(__name__)

_MAX_PROMPT_COLUMNS = 40
_MAX_PROMPT_SAMPLES = 5


class SqlAttributeExtractionFailed(RuntimeError):
    """The LLM call produced no result, as distinct from proposing zero metrics."""


_SYSTEM = """\
You are an analytics engineer building a semantic layer for a text-to-SQL system.

CONTEXT: You are given the columns that are semantically mapped to a specific \
business Term — these are the meaningful, non-key columns that describe the entity. \
Use them to propose derived business metrics.

PURPOSE: Metrics are stored in a semantic search index. When a business user asks \
a natural-language question, the system retrieves matching metrics to help generate \
SQL. For each metric you MUST provide a realistic example question a user would ask.

PRIMARY RULE: Only propose metrics that are recognised standard measures in global \
business ontologies and industry KPI frameworks (e.g. schema.org, FIBO, GS1, \
SCOR, financial reporting standards). Think: margin, utilisation, lead time, \
fill rate, cycle time, turnover, coverage ratio. If a metric would not appear in \
an industry ontology or standard KPI catalogue, do not propose it.

Quality over quantity — it is perfectly fine to return zero metrics.

Rules:
1. Each metric MUST combine at least two columns with an arithmetic operator, \
CASE expression, or function. NEVER propose a metric that simply renames or \
aliases a single column (e.g. SELECT col AS "Label" is forbidden unless it \
also has a WHERE clause that adds meaningful filtering).
2. NEVER use a literal value in a WHERE clause unless that exact value appears in \
the column's listed sample values. If no sample values are listed for a column, \
do not filter on it at all.
3. Audit and system columns (e.g. last_edited_by, created_when, row_version) are \
NOT business values — do not use them.
4. Record-versioning timestamp columns (valid_from, valid_to, validfrom, validto) \
track when a database row was valid, NOT a business event. Do NOT build metrics \
from them.
5. NEVER use string-length functions on text columns. Character counts are not \
business values.
6. NEVER divide by a year or month value (whether from EXTRACT or a column named \
"year" / "month"). Calendar ordinals are not meaningful divisors.
7. The SQL expression must be a valid SELECT ... FROM statement using fully \
qualified column names: schema.table.column.
8. Do NOT use aggregate functions (SUM, COUNT, AVG) that require GROUP BY — \
produce row-level expressions only.
9. Metric names must be user-friendly with spaces and MUST include the Term name \
to be specific.
10. NO DUPLICATES — every metric must have a unique formula.
11. Return an empty list when no ontology-standard metric can be derived.
12. When a metric divides one integer column by another, multiply the numerator
    by 1.0 (e.g. 1.0 * hits / NULLIF(atbats, 0)). SQLite and PostgreSQL truncate
    integer / integer to an integer, so a bare ratio comes out as 0.

Examples of GOOD metrics:
  GOOD: question="What is the gross margin per order line?"
        SELECT 1.0 * (unitprice - unitcost) / NULLIF(unitprice, 0) AS "Gross Margin" FROM ...
  GOOD: question="How many days until expected delivery?"
        SELECT expecteddeliverydate - orderdate AS "Lead Time Days" FROM ...
  GOOD: question="What is the inventory fill rate?"
        SELECT 1.0 * quantityshipped / NULLIF(quantityordered, 0) AS "Fill Rate" FROM ...

Examples of BAD metrics (do NOT propose):
  BAD: SELECT LENGTH(email) - LENGTH(phone)  — character counts, not in any ontology
  BAD: SELECT total_sales / year  — calendar year is not a divisor
  BAD: SELECT (validto - validfrom) AS "Duration"  — record versioning, not business
  BAD: SELECT amount WHERE status = 'ACTIVE'  — "ACTIVE" not in sample values"""


# ---------------------------------------------------------------------------
# Column formatting
# ---------------------------------------------------------------------------


def _sample_list(col: dict[str, Any]) -> list[Any]:
    """A column's sample values as a list, whether stored natively or as JSON."""
    raw = col.get("sample_values")
    if not raw:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    return list(raw) if isinstance(raw, (list, tuple)) else []


def _format_column_line(col: dict[str, Any]) -> str:
    """Format a single column for the LLM prompt, including sample values if present."""
    dtype = col.get("data_type") or "unknown"
    desc = col.get("description")
    line = f"  - {col['name']} ({dtype})"
    if desc:
        line += f" — {desc}"

    samples = _sample_list(col)
    if samples:
        rendered = ", ".join(repr(v) for v in samples[:_MAX_PROMPT_SAMPLES])
        line += f" [sample values: {rendered}]"

    return line


# ---------------------------------------------------------------------------
# Post-LLM heuristic filters
# ---------------------------------------------------------------------------

_DIVIDE_BY_YEAR_MONTH = re.compile(
    r"/\s*(?:"
    r"extract\s*\(\s*(?:year|month)\s+from\b"
    r"|(?:\w+\.)*\w*\.?\byear\b"
    r"|(?:\w+\.)*\w*\.?\bmonth\b"
    r")",
    re.IGNORECASE,
)

_LENGTH_ARITH = re.compile(
    r"(?:length|len|char_length)\s*\(.*?\)\s*[+\-*/]"
    r"|[+\-*/]\s*(?:length|len|char_length)\s*\(",
    re.IGNORECASE,
)

_VALIDFROM_TO = re.compile(
    r"\bvalid_?(?:from|to)\b",
    re.IGNORECASE,
)

# A SELECT of one bare column (no operators) with no WHERE clause:
# e.g. SELECT schema.table.col AS "Label" FROM ...
_SINGLE_COLUMN_ALIAS = re.compile(
    r"^\s*SELECT\s+(?:\w+\.)*\w+\s+AS\b(?!.*\bWHERE\b)",
    re.IGNORECASE | re.DOTALL,
)

_WHERE = re.compile(r"\bWHERE\b", re.IGNORECASE)


def _as_decimal(value: Any) -> Decimal | None:
    """A numeric sample as an exact Decimal; None for non-numbers and booleans."""
    if not isinstance(value, numbers.Number) or isinstance(value, bool):
        return None
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return None


def _literal_value(node: exp.Expression) -> tuple[exp.Literal, str | Decimal] | None:
    """A literal operand and its value, with a leading minus applied to numbers."""
    node = node.unnest()
    negate = isinstance(node, exp.Neg)
    literal = node.this.unnest() if negate else node
    if not isinstance(literal, exp.Literal) or (negate and literal.is_string):
        return None
    if literal.is_string:
        return literal, literal.this
    try:
        number = Decimal(literal.this)
    except InvalidOperation:
        return None
    return literal, -number if negate else number


def _value_in_samples(value: str | Decimal, samples: list[Any]) -> bool:
    """Exact match: strings by case-sensitive text, numbers by numeric value."""
    if isinstance(value, str):
        return any(isinstance(s, str) and s == value for s in samples)
    return any(_as_decimal(s) == value for s in samples)


def _compared_column(
    predicate: exp.Expression,
) -> tuple[exp.Column, list[exp.Expression]] | None:
    """The bare column and the operands an ``=``, ``<>`` or ``IN`` compares it with."""
    if isinstance(predicate, exp.In):
        column, others = predicate.this.unnest(), predicate.expressions
    elif isinstance(predicate.this.unnest(), exp.Column):
        column, others = predicate.this.unnest(), [predicate.expression]
    else:
        column, others = predicate.expression.unnest(), [predicate.this]
    if not isinstance(column, exp.Column):
        return None
    return column, others


def _where_literals_valid(expression: str, columns: list[dict[str, Any]]) -> bool:
    """Every WHERE literal compared with a column must be one of *its* samples.

    Covers WHERE clauses in subqueries too. String literals that cannot be tied
    to a known column by ``=``, ``<>`` or ``IN`` fail as well: the prompt only
    allows filtering on sampled values.
    """
    try:
        wheres = list(sqlglot.parse_one(expression).find_all(exp.Where))
    except SQL_ERRORS:
        return not _WHERE.search(expression)

    samples_by_column = {col["name"].lower(): _sample_list(col) for col in columns}
    checked: set[int] = set()
    for where in wheres:
        for predicate in where.find_all(exp.EQ, exp.NEQ, exp.In):
            pair = _compared_column(predicate)
            if pair is None:
                continue
            column, operands = pair
            samples = samples_by_column.get(column.name.lower())
            for operand in operands:
                found = _literal_value(operand)
                if found is None:
                    continue
                literal, value = found
                if not samples or not _value_in_samples(value, samples):
                    return False
                checked.add(id(literal))

    return all(
        id(lit) in checked
        for where in wheres
        for lit in where.find_all(exp.Literal)
        if lit.is_string
    )


def _uses_length_arithmetic(expression: str) -> bool:
    return bool(_LENGTH_ARITH.search(expression))


def _uses_year_month_divisor(expression: str) -> bool:
    return bool(_DIVIDE_BY_YEAR_MONTH.search(expression))


def _uses_validfrom_to(expression: str) -> bool:
    return bool(_VALIDFROM_TO.search(expression))


def _rejection_reason(expression: str, columns: list[dict[str, Any]]) -> str | None:
    """Why a proposal must be dropped, or None when it passes every filter."""
    if not _where_literals_valid(expression, columns):
        return "WHERE literal not in sample values"
    if _SINGLE_COLUMN_ALIAS.match(expression):
        return "single-column alias with no computation"
    if _uses_length_arithmetic(expression):
        return "uses LENGTH() in arithmetic"
    if _uses_year_month_divisor(expression):
        return "divides by year/month value"
    if _uses_validfrom_to(expression):
        return "uses validfrom/validto versioning columns"
    return None


# Declared types that store integers, spelled as the connectors report them
# (SQLite verbatim, Postgres information_schema, Snowflake NUMBER(38,0), ...).
# A scale-0 NUMBER/DECIMAL/NUMERIC is an integer; a bare one is not assumed.
_INTEGER_TYPE = re.compile(
    r"^(?:"
    r"u?(?:tiny|small|medium|big)?int(?:eger)?(?:2|4|8|16|32|64|128)?"
    r"|(?:small|big)?serial|byteint|short"
    r"|unsigned\s+big\s+int"
    r"|(?:number|decimal|numeric)\s*\(\s*\d+\s*,\s*0\s*\)"
    r")(?:\s*\(\s*\d+\s*\))?(?:\s+unsigned)?$",
    re.IGNORECASE,
)


def _is_integer_type(data_type: Any) -> bool:
    return isinstance(data_type, str) and bool(_INTEGER_TYPE.match(data_type.strip()))


def _is_integer_expression(
    node: exp.Expression, integer_columns: dict[str, set[str]]
) -> bool:
    """Whether *node* provably evaluates to an integer.

    Only shapes whose type follows from the Term's column types count;
    anything unknown (an unlisted column, an unmodelled function) is not
    integer, so its division is left exactly as the model wrote it.
    """
    node = node.unnest()
    if isinstance(node, exp.Column):
        exact = integer_columns.get(node.name.lower(), set())
        # A quoted identifier is case-sensitive where an unquoted one folds.
        return node.name in exact if node.this.args.get("quoted") else bool(exact)
    if isinstance(node, exp.Literal):
        return not node.is_string and not any(c in node.this for c in ".eE")
    if isinstance(node, (exp.Neg, exp.Abs)):
        return _is_integer_expression(node.this, integer_columns)
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Mod)):
        return _is_integer_expression(
            node.this, integer_columns
        ) and _is_integer_expression(node.expression, integer_columns)
    if isinstance(node, exp.Nullif):
        return _is_integer_expression(node.this, integer_columns)
    if isinstance(node, exp.Coalesce):
        operands = [node.this, *node.expressions]
        return all(_is_integer_expression(o, integer_columns) for o in operands)
    if isinstance(node, exp.Case):
        results = [branch.args.get("true") for branch in node.args.get("ifs") or []]
        if node.args.get("default") is not None:
            results.append(node.args["default"])
        return bool(results) and all(
            _is_integer_expression(r, integer_columns) for r in results
        )
    if isinstance(node, exp.Cast):
        return _is_integer_type(node.to.sql() if node.to else None)
    if isinstance(node, exp.Count):
        return True
    if isinstance(node, exp.Sum):
        return _is_integer_expression(node.this, integer_columns)
    return False


_NUMERIC_TYPE = re.compile(
    r"^(?:numeric|decimal|number|float|double|real|money|smallmoney)\b",
    re.IGNORECASE,
)


def _is_numeric_expression(
    node: exp.Expression,
    integer_columns: dict[str, set[str]],
    numeric_columns: set[str],
) -> bool:
    """Whether *node* provably evaluates to a number.

    Anything unknown is not numeric, so a division added to it (a date
    offset, say) keeps its truncating semantics: Postgres adds an integer
    to a date, not the numeric a rewrite would make.
    """
    node = node.unnest()
    if _is_integer_expression(node, integer_columns):
        return True
    if isinstance(node, exp.Column):
        return node.name.lower() in numeric_columns
    if isinstance(node, exp.Literal):
        return not node.is_string
    if isinstance(node, (exp.Neg, exp.Abs, exp.Window)):
        return _is_numeric_expression(node.this, integer_columns, numeric_columns)
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Mod)):
        return _is_numeric_expression(
            node.this, integer_columns, numeric_columns
        ) and _is_numeric_expression(node.expression, integer_columns, numeric_columns)
    if isinstance(node, (exp.Nullif, exp.Min, exp.Max, exp.Sum, exp.Avg)):
        return _is_numeric_expression(node.this, integer_columns, numeric_columns)
    if isinstance(node, exp.Coalesce):
        return all(
            _is_numeric_expression(o, integer_columns, numeric_columns)
            for o in [node.this, *node.expressions]
        )
    if isinstance(node, exp.Case):
        results = [b.args.get("true") for b in node.args.get("ifs") or []]
        if node.args.get("default") is not None:
            results.append(node.args["default"])
        return bool(results) and all(
            r is not None
            and _is_numeric_expression(r, integer_columns, numeric_columns)
            for r in results
        )
    if isinstance(node, exp.Cast):
        return bool(
            node.to
            and (_NUMERIC_TYPE.match(node.to.sql()) or _is_integer_type(node.to.sql()))
        )
    return False


def _fractional_divisions(
    node: exp.Expression,
    integer_columns: dict[str, set[str]],
    numeric_columns: set[str] | None = None,
) -> bool:
    """Rewrite integer / integer in a value position under *node* in place.

    Only the metric calculation is normalised: a division consumed by a
    predicate (a comparison, a CASE WHEN condition, a boolean operand)
    keeps its truncating semantics, so row selection does not change.
    Children first, so a nested division's numerator is already fractional
    when the outer division is considered. A division consumed as an
    integer (ROUND decimals, LAG/LEAD offset, a date offset) keeps its
    truncating semantics: Postgres adds an integer to a date, not the
    numeric a rewrite would make.
    """
    numeric_columns = numeric_columns or set()
    if isinstance(node, exp.Distinct):
        # Aggregate DISTINCT: the argument is the duplicate key, and an
        # aggregate ORDER BY must match it.
        return False
    if isinstance(node, exp.Cast) and node.to and _is_integer_type(node.to.sql()):
        # Casting a rewritten ratio to integer rounds where the original
        # truncated.
        return False
    if isinstance(
        node,
        (
            exp.Predicate,
            exp.And,
            exp.Or,
            exp.Not,
            exp.CountIf,
            exp.LogicalAnd,
            exp.LogicalOr,
        ),
    ):
        return False
    if isinstance(node, (exp.Select, exp.SetOperation, exp.Subquery)):
        return _fractional_divisions_in_projection(
            node, integer_columns, numeric_columns
        )
    if isinstance(node, exp.Case):
        # The operand and WHEN conditions are predicates; only the branch
        # results are values.
        rewritten = False
        for branch in node.args.get("ifs") or []:
            result = branch.args.get("true")
            if result is not None:
                rewritten |= _fractional_divisions(
                    result, integer_columns, numeric_columns
                )
        if node.args.get("default") is not None:
            rewritten |= _fractional_divisions(
                node.args["default"], integer_columns, numeric_columns
            )
        return rewritten
    if isinstance(node, exp.If):
        rewritten = False
        for key in ("true", "false"):
            if node.args.get(key) is not None:
                rewritten |= _fractional_divisions(
                    node.args[key], integer_columns, numeric_columns
                )
        return rewritten
    if isinstance(node, (exp.Window, exp.Filter, exp.Order)):
        # Partitioning, ordering and FILTER conditions select or group
        # rows; only the function value itself is the calculation.
        return (
            _fractional_divisions(node.this, integer_columns, numeric_columns)
            if node.this is not None
            else False
        )
    if isinstance(node, (exp.Add, exp.Sub)):
        # Only rewrite a side whose counterpart is provably numeric; the
        # other side may be a date the division offsets.
        rewritten = False
        if _is_numeric_expression(node.expression, integer_columns, numeric_columns):
            rewritten |= _fractional_divisions(
                node.this, integer_columns, numeric_columns
            )
        if _is_numeric_expression(node.this, integer_columns, numeric_columns):
            rewritten |= _fractional_divisions(
                node.expression, integer_columns, numeric_columns
            )
        return rewritten
    rewritten = False
    for key, value in node.args.items():
        if key in ("decimals", "offset"):
            continue
        for child in value if isinstance(value, list) else [value]:
            if isinstance(child, exp.Expression):
                rewritten |= _fractional_divisions(
                    child, integer_columns, numeric_columns
                )
    if (
        isinstance(node, exp.Div)
        and _is_integer_expression(node.this, integer_columns)
        and _is_integer_expression(node.expression, integer_columns)
    ):
        numerator = node.this.copy()
        if isinstance(numerator.unnest(), exp.Column):
            # Bare column, matching the prompt's spelling, so the two
            # proposals deduplicate instead of both surviving.
            numerator = numerator.unnest().copy()
        elif not isinstance(numerator, exp.Paren):
            numerator = exp.Paren(this=numerator)
        node.set(
            "this",
            exp.Mul(this=exp.Literal.number("1.0"), expression=numerator),
        )
        rewritten = True
    return rewritten


def _find_all(parts: list[Any], node_type: type[exp.Expression]) -> list[Any]:
    found: list[Any] = []
    for part in parts:
        if isinstance(part, list):
            found.extend(_find_all(part, node_type))
        elif isinstance(part, exp.Expression):
            found.extend(part.find_all(node_type))
    return found


def _division_key(node: exp.Div) -> str:
    """A division's shape with column qualification and parentheses removed."""
    # transform() does not descend into a replaced node, so strip
    # parentheses and qualification in alternating passes: one pass would
    # leave the column inside (b.h) qualified and the guard would miss it.
    normalised = node.copy()
    for paren in list(normalised.find_all(exp.Paren)):
        paren.replace(paren.this)
    normalised = normalised.transform(
        lambda child: (
            exp.column(child.name.lower()) if isinstance(child, exp.Column) else child
        )
    )
    return _squashed(normalised.sql())


def _projection_referenced_outside(
    query: exp.Select,
    projection: exp.Expression,
    index: int,
    integer_columns: dict[str, set[str]],
) -> bool:
    """Whether rewriting *projection* could change grouping or row selection.

    A projection referenced by alias or ordinal in a clause that selects
    or groups rows (SQLite allows aliases in WHERE; ORDER BY alias with
    LIMIT picks different rows), or whose division is repeated in GROUP
    BY / DISTINCT, is left as written: rewriting only the projection
    would change which rows match, or break Postgres expression matching
    for GROUP BY and SELECT DISTINCT ... ORDER BY.
    """
    alias = None
    expression = projection
    if isinstance(projection, exp.Alias):
        expression = projection.this
        if projection.args.get("alias") is not None:
            alias = projection.args["alias"].name
    limited = (
        query.args.get("limit") is not None or query.args.get("offset") is not None
    )
    distinct_node = query.args.get("distinct")
    distinct = distinct_node is not None
    if distinct and not distinct_node.args.get("on"):
        # Plain DISTINCT: the projection is the duplicate key, so changing
        # its values changes which rows are returned.
        return True
    # DISTINCT ON keeps the first row per group in ORDER BY order, so its
    # ordering selects rows even without LIMIT.
    order_sensitive = limited or distinct
    has_wildcard = any(
        isinstance(proj.unnest(), exp.Star)
        or (
            isinstance(proj.unnest(), exp.Column)
            and isinstance(proj.unnest().this, exp.Star)
        )
        for proj in query.args.get("expressions") or []
    )

    def parts(keys: tuple[str, ...]) -> list[Any]:
        return [query.args[key] for key in keys if query.args.get(key) is not None]

    if alias:
        alias_parts = parts(
            (
                "where",
                "having",
                "group",
                "qualify",
                "windows",
                "distinct",
                "prewhere",
                "connect",
                "pivots",
                "sort",
                "distribute",
                "cluster",
            )
        )
        alias_parts.extend(
            join.args.get("on") for join in query.args.get("joins") or []
        )
        if order_sensitive:
            alias_parts.append(query.args.get("order"))
        if any(
            not column.table and column.name.lower() == alias.lower()
            for column in _find_all(alias_parts, exp.Column)
        ):
            return True

    ordinal_parts = parts(("group", "distinct"))
    if order_sensitive:
        ordinal_parts.append(query.args.get("order"))
    for part in ordinal_parts:
        if part is None:
            continue
        items = list(part.args.get("expressions") or [])
        if isinstance(part, exp.Distinct):
            # DISTINCT ON (1, ...) carries its ordinals in a Tuple.
            for tuple_node in part.find_all(exp.Tuple):
                items.extend(tuple_node.expressions)
        for item in items:
            node = item.this if isinstance(item, exp.Ordered) else item
            if (
                isinstance(node, exp.Literal)
                and not node.is_string
                # A wildcard expands to several result columns, so an
                # ordinal cannot be mapped to a parsed projection.
                and (node.this == str(index) or has_wildcard)
            ):
                return True

    keys = {
        _division_key(division)
        for division in expression.find_all(exp.Div)
        if _is_integer_expression(division.this, integer_columns)
        and _is_integer_expression(division.expression, integer_columns)
    }
    if not keys:
        return False
    same_parts = parts(("group", "distinct"))
    if distinct:
        same_parts.append(query.args.get("order"))
    return any(
        _division_key(division) in keys for division in _find_all(same_parts, exp.Div)
    )


def _fractional_divisions_in_projection(
    query: exp.Expression,
    integer_columns: dict[str, set[str]],
    numeric_columns: set[str] | None = None,
) -> bool:
    """Rewrite integer divisions in *query*'s projection list only.

    WHERE, JOIN, GROUP BY, HAVING and ORDER BY keep the SQL as written, so
    normalising a ratio never changes which rows the metric selects. A
    projection referenced from those clauses is left alone entirely (see
    :func:`_projection_referenced_outside`), as are ratios defined inside
    a CTE or derived table, whose outer query may filter on them. A bare
    expression (no SELECT) is treated as the calculation itself.
    """
    if isinstance(query, exp.SetOperation):
        # Only UNION ALL preserves branch values as written: INTERSECT,
        # EXCEPT and duplicate-eliminating UNION compare them, and a
        # compound ORDER BY must match an output expression.
        if not isinstance(query, exp.Union) or query.args.get("distinct"):
            return False
        if query.args.get("order") is not None:
            return False
        rewritten = _fractional_divisions_in_projection(
            query.this, integer_columns, numeric_columns
        )
        if query.expression is not None:
            rewritten |= _fractional_divisions_in_projection(
                query.expression, integer_columns, numeric_columns
            )
        return rewritten
    if isinstance(query, exp.Subquery):
        return _fractional_divisions_in_projection(
            query.this, integer_columns, numeric_columns
        )
    if isinstance(query, exp.Select):
        rewritten = False
        for index, projection in enumerate(
            query.args.get("expressions") or [], start=1
        ):
            if _projection_referenced_outside(
                query, projection, index, integer_columns
            ):
                continue
            rewritten |= _fractional_divisions(
                projection, integer_columns, numeric_columns
            )
        return rewritten
    if isinstance(query, exp.Query):
        return False
    return _fractional_divisions(query, integer_columns, numeric_columns)


def _rewrite_integer_division(
    expression: str, columns: list[dict[str, Any]], dialect: str | None = None
) -> str:
    """Make integer-column ratios fractional before they are stored (#1111).

    SQLite and PostgreSQL truncate integer / integer, so a stored
    ``h / NULLIF(ab, 0)`` evaluates to 0 on almost every row. Multiplying the
    numerator by 1.0 is fractional in every supported dialect (unlike
    CAST AS REAL, which is float4 in PostgreSQL and not a BigQuery type).
    Expressions with no provable integer / integer division return
    byte-for-byte unchanged. Only divisions in the projection (the metric
    calculation itself) are rewritten; predicates keep the SQL as written
    so the metric selects the same rows.

    A rewrite reprints the whole expression, so it is parsed and printed in
    the warehouse *dialect*: the generic printer mangles Postgres ``->>``
    into a function Postgres does not have. With no dialect known, a rewrite
    is kept only when reprinting the unmodified expression reproduces it up
    to whitespace and case, so dialect SQL is never silently rewritten into
    different SQL.
    """
    integer_columns: dict[str, set[str]] = {}
    numeric_columns: set[str] = set()
    for col in columns:
        if not col.get("name"):
            continue
        if _is_integer_type(col.get("data_type")):
            integer_columns.setdefault(col["name"].lower(), set()).add(col["name"])
        if isinstance(col.get("data_type"), str) and _NUMERIC_TYPE.match(
            col["data_type"].strip()
        ):
            numeric_columns.add(col["name"].lower())
    if not integer_columns:
        return expression
    if dialect is not None and not _truncates_integer_division(dialect):
        # MySQL, Oracle, BigQuery and friends already divide to a fraction;
        # reprinting their SQL would only risk round-trip losses.
        return expression
    try:
        parsed = sqlglot.parse_one(expression, read=dialect or None)
        if parsed is None:
            return expression
        if dialect is None and _squashed(parsed.sql()) != _squashed(expression):
            logger.debug("Skipping integer-division rewrite for %r", expression)
            return expression
        if not _fractional_divisions_in_projection(
            parsed, integer_columns, numeric_columns
        ):
            return expression
        return parsed.sql(dialect=dialect or None)
    except Exception:  # noqa: BLE001 - an optional rewrite must not drop metrics
        logger.debug(
            "Integer-division rewrite failed for %r", expression, exc_info=True
        )
        return expression


def _truncates_integer_division(dialect: str) -> bool:
    """Whether *dialect* truncates integer / integer (SQLite, Postgres, ...)."""
    try:
        return bool(sqlglot.dialects.Dialect.get_or_raise(dialect).TYPED_DIVISION)
    except Exception:  # noqa: BLE001 - unknown dialect: assume it truncates
        logger.warning(
            "Unknown sqlglot dialect %r; integer-division rewrite is skipped",
            dialect,
        )
        return True


def _squashed(sql: str) -> str:
    """SQL with whitespace and case removed, for round-trip comparison."""
    return "".join(sql.split()).lower()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def extract_sql_attributes(
    table: dict[str, Any],
    columns: list[dict[str, Any]],
    schema_name: str | None,
    term: dict[str, Any],
    dialect: str | None = None,
) -> list[SqlAttributeProposal]:
    """Ask the LLM to propose derived metrics, filter them, return survivors.

    *columns* must already exclude PII-tagged columns: their names,
    descriptions, and sample values all go into the prompt.

    Raises :class:`SqlAttributeExtractionFailed` when the LLM returns nothing,
    so callers can tell a failed call from an empty proposal list.
    """
    if len(columns) < 2:
        return []

    table_name = table["name"]
    qualified_table = f"{schema_name}.{table_name}" if schema_name else table_name

    col_lines = "\n".join(
        _format_column_line(col) for col in columns[:_MAX_PROMPT_COLUMNS]
    )

    prompt = (
        f"Table: {qualified_table}\n"
        f"Business entity (Term): {term.get('name', '')}\n"
        f"Term description: {term.get('description', '')}\n"
        f"Columns (semantically mapped to this term):\n{col_lines}\n\n"
        f"Propose derived metrics using schema={schema_name or 'public'} "
        f"and table={table_name} for qualified references."
    )

    result = invoke_with_structured_output(
        get_llm_client(temperature=0.0),
        [SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)],
        SqlAttributeExtractionResult,
    )
    if result is None:
        raise SqlAttributeExtractionFailed(
            f"LLM returned no result for table {qualified_table}, "
            f"term {term.get('name', '')!r}"
        )

    accepted: list[SqlAttributeProposal] = []
    seen_expressions: set[str] = set()
    for proposal in result.metrics:
        reason = _rejection_reason(proposal.expression, columns)
        if reason is not None:
            logger.debug("Dropping proposal %r: %s", proposal.name, reason)
            continue

        rewritten = _rewrite_integer_division(proposal.expression, columns, dialect)
        if rewritten != proposal.expression:
            proposal = proposal.model_copy(update={"expression": rewritten})

        normalized = sql_equivalence_key(proposal.expression)
        if normalized in seen_expressions:
            logger.debug("Dropping duplicate proposal %r", proposal.name)
            continue
        seen_expressions.add(normalized)

        accepted.append(proposal)

    return accepted
