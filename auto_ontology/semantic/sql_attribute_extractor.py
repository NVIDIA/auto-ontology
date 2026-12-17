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


_SYSTEM_RULES = """\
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
"""

# Only sent for engines proven to truncate integer division (Postgres,
# SQLite): on engines with decimal scale rules such as Trino, 1.0 *
# numerator can round the ratio instead of making it fractional.
_INTEGER_DIVISION_RULE = """\
12. When a metric is a ratio, rate or share of two integer columns whose
    true value is fractional (e.g. hits per at-bat), multiply that ratio's
    numerator by 1.0 (e.g. 1.0 * hits / NULLIF(atbats, 0)); this engine
    truncates integer / integer, so a bare ratio comes out as 0. Do NOT
    add 1.0 anywhere a result must stay an integer: day offsets added to
    a date, bucket sizes, counts, positions, or function arguments that
    take an integer. A bare integer ratio is treated as fractional, so
    when an integer / integer quotient must be a whole number
    (complete packs, full
    weeks), spell it CAST(a / NULLIF(b, 0) AS INTEGER).
"""

_SYSTEM_EXAMPLES = """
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


def _system_prompt(dialect: str | None) -> str:
    if dialect is not None and dialect.lower() in ("postgres", "sqlite"):
        return _SYSTEM_RULES + _INTEGER_DIVISION_RULE + _SYSTEM_EXAMPLES
    return _SYSTEM_RULES + _SYSTEM_EXAMPLES.replace("1.0 * ", "")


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


# SQLite NUMERIC affinity: NUMERIC/DECIMAL/NUMBER with any precision or
# scale stores whole values as integers, so h / ab still truncates there
# (Lahman-style count columns). On Postgres the same spellings are true
# decimals and divide fractionally, scale 0 included.
_SQLITE_NUMERIC_AFFINITY = re.compile(
    r"^(?:numeric|decimal|number)(?:\s*\(\s*\d+\s*(?:,\s*\d+\s*)?\))?$",
    re.IGNORECASE,
)
_NUMERIC_FAMILY = re.compile(r"^(?:numeric|decimal|number)\b", re.IGNORECASE)


def _is_integer_type(data_type: Any, dialect: str | None = None) -> bool:
    if not isinstance(data_type, str):
        return False
    stripped = data_type.strip()
    if dialect and dialect.lower() == "sqlite":
        return bool(
            _INTEGER_TYPE.match(stripped) or _SQLITE_NUMERIC_AFFINITY.match(stripped)
        )
    if dialect and dialect.lower() == "postgres" and _NUMERIC_FAMILY.match(stripped):
        return False
    return bool(_INTEGER_TYPE.match(stripped))


def _identifier_key(identifier: exp.Identifier, dialect: str | None) -> str:
    """An identifier's identity under *dialect*'s case rules.

    Postgres folds unquoted names and keeps quoted names exact; SQLite
    folds both. Catalog names are stored names, so they key as quoted.
    """
    if dialect:
        # Only postgres/sqlite reach here (gated by the caller), so a
        # normalization failure is a bug: let it reach the rewrite's
        # outer handler, which returns the expression unchanged, rather
        # than silently matching names under fallback case rules.
        return (
            sqlglot.dialects.Dialect.get_or_raise(dialect)
            .normalize_identifier(identifier.copy())
            .name
        )
    return identifier.name if identifier.args.get("quoted") else identifier.name.lower()


def _catalog_key(name: str, dialect: str | None) -> str:
    return _identifier_key(exp.to_identifier(name, quoted=True), dialect)


def _column_resolver(
    columns: list[dict[str, Any]],
    qualifier_keys: set[str],
    schema_name: str | None = None,
    dialect: str | None = None,
) -> Any:
    """Resolve a column reference to its catalog data type, or None.

    A qualified reference is only known when its qualifier's identity
    (under the dialect's case rules) is the Term table or an alias bound
    to it, so a joined table's columns are never typed through this
    table's catalog: on Postgres a quoted ``"B"`` alias does not match an
    unquoted ``b`` naming another table, while SQLite folds both.
    Column identity goes through the same key: catalog names are
    stored names, so on Postgres an unquoted ``price`` binds the
    stored ``price`` and never a quoted ``"Price"`` (it may bind a
    joined table's column instead), a quoted name matches exactly,
    and SQLite folds both. A key whose catalog rows disagree in type
    is unknown.
    """
    by_key: dict[str, set[str]] = {}
    for col in columns:
        name = col.get("name")
        data_type = col.get("data_type")
        if not name or not isinstance(data_type, str):
            continue
        by_key.setdefault(_catalog_key(name, dialect), set()).add(
            data_type.strip().lower()
        )

    def resolve(node: exp.Column) -> str | None:
        table_id = node.args.get("table")
        if table_id is not None and _identifier_key(table_id, dialect) not in (
            qualifier_keys
        ):
            return None
        db_id = node.args.get("db")
        if db_id is not None and (
            not schema_name
            or _identifier_key(db_id, dialect) != _catalog_key(schema_name, dialect)
        ):
            return None
        types = by_key.get(_identifier_key(node.this, dialect))
        if not types or len(types) != 1:
            return None
        return next(iter(types))

    return resolve


def _is_integer_expression(
    node: exp.Expression, resolve: Any, dialect: str | None = None
) -> bool:
    """Whether *node* provably evaluates to an integer.

    Only shapes whose type follows from the Term's column types count;
    anything unknown (an unlisted column, an unmodelled function) is not
    integer, so its division is left exactly as the model wrote it.
    """
    node = node.unnest()
    if isinstance(node, exp.Column):
        return _is_integer_type(resolve(node), dialect)
    if isinstance(node, exp.Literal):
        return not node.is_string and not any(c in node.this for c in ".eE")
    if isinstance(node, (exp.Neg, exp.Abs, exp.Window, exp.Filter, exp.Min, exp.Max)):
        return node.this is not None and _is_integer_expression(
            node.this, resolve, dialect
        )
    # A truncating integer / integer is itself an integer, so a divisor
    # built from one still makes the outer division integer / integer.
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Mod, exp.Div)):
        return _is_integer_expression(
            node.this, resolve, dialect
        ) and _is_integer_expression(node.expression, resolve, dialect)
    if isinstance(node, exp.Nullif):
        return _is_integer_expression(node.this, resolve, dialect)
    if isinstance(node, exp.Coalesce):
        # One pass: any()+all() rechecked a nested first operand at
        # every level, exponential in the nesting depth.
        saw_integer = False
        for operand in [node.this, *node.expressions]:
            if isinstance(operand.unnest(), exp.Null):
                continue
            if not _is_integer_expression(operand, resolve, dialect):
                return False
            saw_integer = True
        return saw_integer
    if isinstance(node, exp.Case):
        results = [branch.args.get("true") for branch in node.args.get("ifs") or []]
        if node.args.get("default") is not None:
            results.append(node.args["default"])
        return bool(results) and all(
            r is not None
            and (
                isinstance(r.unnest(), exp.Null)
                or _is_integer_expression(r, resolve, dialect)
            )
            for r in results
        )
    if isinstance(node, exp.Cast):
        return _is_integer_type(node.to.sql() if node.to else None, dialect)
    if isinstance(node, exp.Count):
        return True
    if isinstance(node, exp.Sum):
        return _is_integer_expression(node.this, resolve, dialect)
    return False


_NUMERIC_TYPE = re.compile(
    r"^(?:numeric|decimal|number|float|double|real|money|smallmoney)\b",
    re.IGNORECASE,
)


def _is_numeric_expression(
    node: exp.Expression, resolve: Any, dialect: str | None = None
) -> bool:
    """Whether *node* provably evaluates to a number.

    Anything unknown is not numeric, so a division added to it (a date
    offset, say) keeps its truncating semantics: Postgres adds an integer
    to a date, not the numeric a rewrite would make.
    """
    node = node.unnest()
    if _is_integer_expression(node, resolve, dialect):
        return True
    if isinstance(node, exp.Column):
        data_type = resolve(node)
        return bool(data_type and _NUMERIC_TYPE.match(data_type))
    if isinstance(node, exp.Literal):
        return not node.is_string
    if isinstance(node, (exp.Neg, exp.Abs, exp.Window, exp.Filter)):
        return node.this is not None and _is_numeric_expression(
            node.this, resolve, dialect
        )
    if isinstance(node, (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Mod)):
        return _is_numeric_expression(
            node.this, resolve, dialect
        ) and _is_numeric_expression(node.expression, resolve, dialect)
    if isinstance(node, (exp.Nullif, exp.Min, exp.Max, exp.Sum, exp.Avg)):
        return _is_numeric_expression(node.this, resolve, dialect)
    if isinstance(node, exp.Coalesce):
        saw_numeric = False
        for operand in [node.this, *node.expressions]:
            if isinstance(operand.unnest(), exp.Null):
                continue
            if not _is_numeric_expression(operand, resolve, dialect):
                return False
            saw_numeric = True
        return saw_numeric
    if isinstance(node, exp.Case):
        results = [b.args.get("true") for b in node.args.get("ifs") or []]
        if node.args.get("default") is not None:
            results.append(node.args["default"])
        return bool(results) and all(
            r is not None and _numeric_or_null(r, resolve, dialect) for r in results
        )
    if isinstance(node, exp.Cast):
        return bool(
            node.to
            and (
                _NUMERIC_TYPE.match(node.to.sql())
                or _is_integer_type(node.to.sql(), dialect)
            )
        )
    return False


def _numeric_or_null(
    node: exp.Expression, resolve: Any, dialect: str | None = None
) -> bool:
    return isinstance(node.unnest(), exp.Null) or _is_numeric_expression(
        node, resolve, dialect
    )


_FRACTIONAL_TYPE = re.compile(
    r"^(?:float|double|real)\b"
    r"|^(?:numeric|decimal|number)\s*(?:\(\s*\d+\s*(?:,\s*([1-9]\d*)\s*)?\))?$",
    re.IGNORECASE,
)


def _is_fractional_type(data_type: str) -> bool:
    """Whether a cast target keeps a fraction (DECIMAL(10) does not)."""
    match = _FRACTIONAL_TYPE.match(data_type.strip())
    if not match:
        return False
    # A bare NUMERIC keeps any scale; NUMERIC(10) has scale 0.
    return (
        "(" not in data_type
        or match.group(1) is not None
        or bool(re.match(r"^(?:float|double|real)\b", data_type.strip(), re.IGNORECASE))
    )


# Node types whose ``this`` is a numeric value position. The traversal is
# default-deny: a node type that is not listed here (or handled below) is
# never entered, so integer-only arguments (NTILE, ROUND decimals, LAG
# offsets), comparison operands (NULLIF, predicates), bitwise operands
# and unknown functions keep the SQL exactly as written. MIN/MAX are
# absent on purpose: an ordinary MIN/MAX can choose which row bare
# columns come from (SQLite), and the prompt already asks for row-level
# expressions, so their arguments are never entered. Exact type
# matching keeps subclasses such as TryCast from inheriting permission.
_VALUE_THIS = (
    exp.Alias,
    exp.Paren,
    exp.Neg,
    exp.Abs,
    exp.Sum,
    exp.Avg,
    exp.Window,
    exp.Filter,
    exp.Round,
)


def _literal_number(node: exp.Expression) -> Decimal | None:
    """A numeric literal's exact value, through parentheses and unary minus."""
    node = node.unnest()
    sign = Decimal(1)
    if isinstance(node, exp.Neg):
        sign = Decimal(-1)
        node = node.this.unnest()
    if isinstance(node, exp.Literal) and not node.is_string:
        try:
            return sign * Decimal(node.this)
        except InvalidOperation:
            return None
    return None


def _product_entry_allowed(
    node: exp.Expression, side: exp.Expression, other: exp.Expression
) -> bool:
    """Whether a product side containing a division may be entered.

    A quotient multiplied by a column again is the bucketing /
    remainder idiom ((h / ab) * ab, in any spelling): truncation is
    intended, and deciding sameness by comparing divisor text or
    resolved identity turns this guard into an equivalence prover.
    So a product side is entered only when every factor of the other
    operand is a numeric literal, and neither a factor nor their
    product matches a literal divisor in the side (sign aside):
    ratio * 100 (a percentage) rewrites, (w / 10) * 10.0, (w / 10) *
    (5 * 2) and ratio * column stay as written, exactly as they did
    before this rewrite existed. Contrived spellings that split the
    multiplier across chain levels ((w / 10) * 5 * 2) still rewrite;
    they are not plausible model output and chasing them is how this
    guard grows back into an equivalence prover.
    """
    if type(node) is not exp.Mul:
        return True
    divisions = list(side.find_all(exp.Div))
    if not divisions:
        return True
    factors: list[exp.Expression] = []

    def flatten(factor: exp.Expression) -> None:
        factor = factor.unnest()
        if type(factor) is exp.Mul:
            flatten(factor.this)
            flatten(factor.expression)
        else:
            factors.append(factor)

    flatten(other)
    literal_divisors = {
        value
        for division in divisions
        if (value := _literal_number(division.expression)) is not None
    }
    values = [_literal_number(factor) for factor in factors]
    if any(value is None for value in values):
        return False
    product = Decimal(1)
    for value in values:
        product *= value  # type: ignore[operator]
    return all(
        abs(value) not in {abs(divisor) for divisor in literal_divisors}  # type: ignore[arg-type]
        for value in [*values, product]
    )


def _fractional_divisions(
    node: exp.Expression,
    resolve: Any,
    dialect: str | None = None,
) -> bool:
    """Rewrite integer / integer in a known value position, in place.

    Only positions known to accept any numeric result are entered, and
    only slots whose value flows to the output without branching on it:
    a divisor is never entered, because rewriting a nested ratio there
    could zero it and turn a result into an error or NULL. Arithmetic
    sides are entered only when the other side is provably numeric, so
    a date offset keeps its truncating semantics, and a product side
    only when every other factor is a numeric literal (see
    :func:`_product_entry_allowed`). Children first, so a nested
    division's numerator is already fractional when the outer division
    is considered.
    """
    if type(node) in _VALUE_THIS:
        return node.this is not None and _fractional_divisions(
            node.this, resolve, dialect
        )
    if type(node) is exp.Cast:
        if node.to and _is_fractional_type(node.to.sql()):
            return _fractional_divisions(node.this, resolve, dialect)
        return False
    if type(node) in (exp.Add, exp.Sub, exp.Mul, exp.Div):
        rewritten = False

        if _numeric_or_null(
            node.expression, resolve, dialect
        ) and _product_entry_allowed(node, node.this, node.expression):
            rewritten |= _fractional_divisions(node.this, resolve, dialect)
        # Never enter a divisor: its value decides NULL/error, not just
        # the output value.
        if (
            type(node) is not exp.Div
            and _numeric_or_null(node.this, resolve, dialect)
            and _product_entry_allowed(node, node.expression, node.this)
        ):
            rewritten |= _fractional_divisions(node.expression, resolve, dialect)
        if (
            type(node) is exp.Div
            and _is_integer_expression(node.this, resolve, dialect)
            and _is_integer_expression(node.expression, resolve, dialect)
        ):
            numerator = node.this.copy()
            if isinstance(numerator.unnest(), exp.Column):
                # Bare column, matching the prompt's spelling, so the
                # catalog's expression conflict recognises the pair.
                numerator = numerator.unnest().copy()
            elif not isinstance(numerator, exp.Paren):
                numerator = exp.Paren(this=numerator)
            node.set(
                "this",
                exp.Mul(this=exp.Literal.number("1.0"), expression=numerator),
            )
            rewritten = True
        return rewritten
    if type(node) is exp.Coalesce:
        operands = [node.this, *node.expressions]
        if not all(_numeric_or_null(o, resolve, dialect) for o in operands):
            return False
        rewritten = False
        for operand in operands:
            rewritten |= _fractional_divisions(operand, resolve, dialect)
        return rewritten
    if type(node) is exp.Case:
        # The operand and WHEN conditions are predicates; only the branch
        # results are values, and only when they unify as numeric.
        results = [b.args.get("true") for b in node.args.get("ifs") or []]
        if node.args.get("default") is not None:
            results.append(node.args["default"])
        if not results or not all(
            r is not None and _numeric_or_null(r, resolve, dialect) for r in results
        ):
            return False
        rewritten = False
        for result in results:
            rewritten |= _fractional_divisions(result, resolve, dialect)
        return rewritten
    if type(node) is exp.If:
        results = [node.args.get(key) for key in ("true", "false")]
        results = [r for r in results if r is not None]
        if not results or not all(
            _numeric_or_null(r, resolve, dialect) for r in results
        ):
            return False
        rewritten = False
        for result in results:
            rewritten |= _fractional_divisions(result, resolve, dialect)
        return rewritten
    return False


def _fractional_divisions_in_projection(
    query: exp.Expression,
    columns: list[dict[str, Any]],
    table_name: str | None = None,
    schema_name: str | None = None,
    dialect: str | None = None,
) -> bool:
    """Rewrite integer divisions in a bare expression or simple SELECT.

    The query shape is default-deny too: set operations, DISTINCT, CTEs,
    derived tables and subqueries are left as written, as is any SELECT
    whose GROUP BY or ORDER BY contains a division or an ordinal, since
    rewriting the projection could then change grouping, row selection
    or expression matching. A projection whose alias is referenced from
    another clause is left alone for the same reason. A projection
    with no explicit alias is left alone only when GROUP BY, ORDER BY
    or HAVING could reference its engine-chosen output name (``abs``,
    ``round``, ``?column?``, the expression text on SQLite), since
    modelling those names is not worth it; with no such clause an
    unaliased ratio still rewrites, as #1111 needs. WHERE, JOIN ON
    and HAVING predicates are never entered.
    """
    if type(query) is not exp.Select:
        if isinstance(query, exp.Query):
            return False
        qualifiers = {_catalog_key(table_name, dialect)} if table_name else set()
        return _fractional_divisions(
            query,
            _column_resolver(columns, qualifiers, schema_name, dialect),
            dialect,
        )

    if query.args.get("distinct") or query.args.get("with_"):
        return False
    if any(
        query.args.get(key)
        for key in (
            "qualify",
            "windows",
            "pivots",
            "connect",
            "prewhere",
            "sort",
            "distribute",
            "cluster",
        )
    ):
        return False

    sources: list[exp.Expression] = []
    from_clause = query.args.get("from_")
    if from_clause is not None and from_clause.this is not None:
        sources.append(from_clause.this)
    sources.extend(
        join.this for join in query.args.get("joins") or [] if join.this is not None
    )
    qualifiers: set[str] = set()
    if any(
        join.args.get("pivots")
        or join.args.get("using")
        or (join.args.get("method") or "").upper() == "NATURAL"
        for join in query.args.get("joins") or []
    ):
        # USING/NATURAL merge columns across sources, so a reference may
        # bind to the joined table's column, not the Term catalog's.
        return False
    for source in sources:
        if type(source) is not exp.Table or source.args.get("pivots"):
            return False
        alias = source.args.get("alias")
        if not isinstance(source.this, exp.Identifier) or (
            alias is not None and alias.args.get("columns")
        ):
            # A table function, or a positional column rename list such
            # as AS b(unused, price, h, ab): references bind by position,
            # not by catalog name.
            return False
        if not table_name:
            continue
        name_matches = _identifier_key(source.this, dialect) == _catalog_key(
            table_name, dialect
        )
        db_id = source.args.get("db")
        if db_id is not None:
            name_matches = (
                name_matches
                and bool(schema_name)
                and (
                    _identifier_key(db_id, dialect)
                    == _catalog_key(schema_name or "", dialect)
                )
            )
        if name_matches:
            if alias is not None and alias.this is not None:
                # An alias hides the table name as a qualifier.
                qualifiers.add(_identifier_key(alias.this, dialect))
            else:
                qualifiers.add(_identifier_key(source.this, dialect))
    if sources and table_name and not qualifiers:
        # The Term table is not a source, so its column types prove
        # nothing about this query's columns.
        return False

    for key in ("group", "order"):
        part = query.args.get(key)
        if part is None:
            continue
        if next(part.find_all(exp.Div), None) is not None:
            return False
        # Any integer literal may be a projection ordinal, including
        # inside ROLLUP, CUBE and GROUPING SETS.
        if any(
            not literal.is_string and not any(c in literal.this for c in ".eE")
            for literal in part.find_all(exp.Literal)
        ):
            return False

    outside: list[exp.Expression] = []
    for key in ("where", "having", "group", "order"):
        if query.args.get(key) is not None:
            outside.append(query.args[key])
    outside.extend(
        join.args["on"]
        for join in query.args.get("joins") or []
        if join.args.get("on") is not None
    )
    outside_aliases = {
        column.name.lower()
        for part in outside
        for column in part.find_all(exp.Column)
        if not column.table
    }

    resolve = _column_resolver(columns, qualifiers, schema_name, dialect)
    rewritten = False
    implicit_names_reachable = any(
        query.args.get(key) is not None for key in ("group", "order", "having")
    )
    for projection in query.args.get("expressions") or []:
        if implicit_names_reachable and not isinstance(projection, exp.Alias):
            continue
        alias = projection.args.get("alias")
        if alias is not None and alias.name.lower() in outside_aliases:
            continue
        rewritten |= _fractional_divisions(projection, resolve, dialect)
    return rewritten


def _rewrite_integer_division(
    expression: str,
    columns: list[dict[str, Any]],
    dialect: str | None = None,
    table_name: str | None = None,
    schema_name: str | None = None,
) -> str:
    """Make integer-column ratios fractional before they are stored (#1111).

    SQLite and PostgreSQL truncate integer / integer, so a stored
    ``h / NULLIF(ab, 0)`` evaluates to 0 on almost every row. Multiplying the
    numerator by 1.0 is fractional on Postgres and SQLite (unlike
    CAST AS REAL, which is float4 in PostgreSQL and not a BigQuery type).
    Expressions with no provable integer / integer division in a known
    numeric value position return byte-for-byte unchanged, as do query
    shapes the rewrite cannot prove safe (see
    :func:`_fractional_divisions_in_projection`).

    Only Postgres and SQLite are rewritten: ``1.0 *`` is proven fractional
    there, while decimal scale rules on engines such as Trino and T-SQL can
    round the ratio instead. A rewrite reprints the whole expression in the
    warehouse *dialect*, so dialect SQL such as Postgres ``->>`` survives it.
    """
    if not any(_is_integer_type(col.get("data_type"), dialect) for col in columns):
        return expression
    if dialect is None or dialect.lower() not in ("postgres", "sqlite"):
        if dialect is not None:
            try:
                sqlglot.dialects.Dialect.get_or_raise(dialect)
            except Exception:  # noqa: BLE001 - unknown dialect: skip the rewrite
                logger.warning(
                    "Unknown sqlglot dialect %r; integer-division rewrite is skipped",
                    dialect,
                )
        return expression
    try:
        parsed = sqlglot.parse_one(expression, read=dialect)
        if parsed is None:
            return expression
        if not _fractional_divisions_in_projection(
            parsed, columns, table_name, schema_name, dialect
        ):
            return expression
        return parsed.sql(dialect=dialect)
    except Exception:  # noqa: BLE001 - an optional rewrite must not drop metrics
        logger.debug(
            "Integer-division rewrite failed for %r", expression, exc_info=True
        )
        return expression


def _without_redundant_parens(parsed: exp.Expression) -> exp.Expression:
    """Drop parentheses that cannot change the value.

    The rewrite parenthesizes a function numerator (``1.0 * (SUM(h))``)
    while the prompt spelling and stored legacy text do not, and the
    catalog equivalence key keeps parentheses, so the candidate and
    the round-trip comparison are normalized through here.
    """
    for paren in list(parsed.find_all(exp.Paren)):
        if isinstance(
            paren.this, (exp.Column, exp.Func, exp.Literal, exp.Case, exp.Neg)
        ):
            paren.replace(paren.this.copy())
    # A product numerator keeps its parentheses in the rewrite spelling
    # (``1.0 * (h * w) / ab``) but not in the legacy or chain spelling.
    # Only those positions are redundant: ``100 * (h / ab)`` truncates
    # first, so a quotient on the right of a product keeps its parens.
    for paren in list(parsed.find_all(exp.Paren)):
        parent = paren.parent
        if isinstance(paren.this, (exp.Mul, exp.Div)) and (
            (isinstance(parent, (exp.Mul, exp.Div)) and paren.arg_key == "this")
            or (type(parent) is exp.Mul and type(paren.this) is exp.Mul)
        ):
            paren.replace(paren.this.copy())
    return parsed


def _truncating_forms(
    expression: str,
    columns: list[dict[str, Any]],
    dialect: str | None = None,
    table_name: str | None = None,
    schema_name: str | None = None,
) -> list[str]:
    """Truncating spellings *expression* is the fractional form of.

    A stored legacy attribute carrying one blocks the proposal on
    recompile, so the candidates must depend only on the final
    expression, not on who wrote the ``1.0 *`` promotion (the prompt
    asks the model to emit it, and the rewrite adds it otherwise).
    Stripping is deliberately naive; the round trip through
    :func:`_rewrite_integer_division` is the only filter, so a
    promotion counts exactly where the rewrite would have put it and
    nowhere else (divisors, fractional columns, other dialects).
    """
    if dialect is None or dialect.lower() not in ("postgres", "sqlite"):
        return []
    try:
        parsed = sqlglot.parse_one(expression, read=dialect)
        if parsed is None:
            return []
        stripped = False
        for div in list(parsed.find_all(exp.Div)):
            numerator = div.this
            if type(numerator) is exp.Paren:
                numerator = numerator.this
            # A leading 1.0 factor, alone or at the head of a product
            # chain (``1.0 * h * w`` parses left-associatively).
            factors: list[exp.Expression] = []
            node = numerator
            while type(node) is exp.Mul:
                factors.append(node.expression)
                node = node.this
            factors.append(node)
            factors.reverse()
            if (
                len(factors) > 1
                and type(factors[0]) is exp.Literal
                and not factors[0].is_string
                and factors[0].this == "1.0"
            ):
                rest = factors[1].copy()
                for factor in factors[2:]:
                    rest = exp.Mul(this=rest, expression=factor.copy())
                div.set("this", rest)
                stripped = True
        if not stripped:
            return []
        plain = parsed.sql(dialect=dialect)
        candidate = _without_redundant_parens(parsed).sql(dialect=dialect)
        rewritten = _rewrite_integer_division(
            candidate, columns, dialect, table_name, schema_name
        )
        reparsed = sqlglot.parse_one(rewritten, read=dialect)
        original = sqlglot.parse_one(expression, read=dialect)
        if reparsed is None or original is None:
            return []
        if sql_equivalence_key(
            _without_redundant_parens(reparsed).sql(dialect=dialect)
        ) != sql_equivalence_key(
            _without_redundant_parens(original).sql(dialect=dialect)
        ):
            return []
        candidates = [candidate]
        if sql_equivalence_key(plain) != sql_equivalence_key(candidate):
            candidates.append(plain)
        return candidates
    except Exception:  # noqa: BLE001 - an optional check must not drop metrics
        logger.debug(
            "Truncating-form derivation failed for %r", expression, exc_info=True
        )
        return []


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
        [SystemMessage(content=_system_prompt(dialect)), HumanMessage(content=prompt)],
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

        # Dedupe on the as-proposed text, exactly as before the rewrite
        # existed. Two spellings that rewrite to the same SQL both reach
        # persistence in order: the catalog's expression conflict drops
        # the second only if the first was actually created, so a name
        # conflict or the legacy preflight cannot lose the metric.
        key = sql_equivalence_key(proposal.expression)
        if key in seen_expressions:
            logger.debug("Dropping duplicate proposal %r", proposal.name)
            continue
        seen_expressions.add(key)

        rewritten = _rewrite_integer_division(
            proposal.expression, columns, dialect, table_name, schema_name
        )
        # A stored legacy attribute with a truncating spelling blocks
        # this proposal on recompile, whether the model or the rewrite
        # added the 1.0 promotion. The raw proposal is kept as a
        # candidate too, so a legacy row stored in the model's exact
        # spelling still matches.
        candidates = _truncating_forms(
            rewritten, columns, dialect, table_name, schema_name
        )
        if rewritten != proposal.expression:
            if sql_equivalence_key(proposal.expression) not in {
                sql_equivalence_key(candidate) for candidate in candidates
            }:
                candidates.append(proposal.expression)
            proposal = proposal.model_copy(update={"expression": rewritten})
        proposal._truncating_forms = candidates

        accepted.append(proposal)

    return accepted
