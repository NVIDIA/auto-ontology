# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hold back a 0-row answer from a filtered query until its filters are checked.

A filter literal that does not match how the value is stored returns 0 rows
just like a value that is absent: ``site_id = '1'`` on a SQLite column holding
the integer 1 matches nothing, and "no orders" reads as a fact. ``run_sql``
answers an empty result with a hint to check the literals; this gives
``submit`` the same check, with the evidence gathered for the model.

When a final query with a WHERE or HAVING clause returns no rows, each filter
that compares a table's column with a literal is run alone against that table
through :class:`ProbeExecutor`. One that matches nothing gets its stored
values: those equal to the literal as text ignoring case, or a sample, or the
stored range. The findings go back to the model as a rejected submission.

An aggregate over no rows is probed the same way. ``COUNT(*)`` returns one
row holding 0 and ``SUM`` one holding NULL, so a query whose every output is
an aggregate, with no GROUP BY, is probed when its one row holds only NULLs
and zero counts. A zero from anything but ``COUNT`` can come from rows, so it
does not count. Since a zero can be the right answer, the aggregate is held
back only when a filter matches no row on its own, the shape of a wrong
literal; when every filter matches rows alone, or the filters cannot be
checked, it is accepted without costing a turn.

A query that groups but returns only aggregates, as ``SELECT COUNT(*) ...
GROUP BY g HAVING COUNT(o.id) = 0`` does, returns one row per group that
qualifies, so none when no group does: not the one row holding 0 a question
asking for one number expects. The rejection says so as well.

It happens once per query. An empty result can be the right answer, and the
model that has seen the evidence and submits the same query again is
believed; a different query is checked on its own. When the
evidence cannot be gathered, the rejection says so instead of passing the
empty result as checked. Where queries are charged nothing is probed, since
the model decides what to spend. The episode's last answer attempt is accepted
without probing because the model would get no turn to use the evidence.
"""

from __future__ import annotations

import json
import numbers
import re
from dataclasses import dataclass
from typing import Any

from sqlglot import exp

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.infra.feature_flags import get_sql_query_timeout_seconds
from auto_ontology.retrieval.text_to_sql.agents.sql_execution import QueryResponse
from auto_ontology.retrieval.text_to_sql.db_probe import ProbeExecutor
from auto_ontology.retrieval.text_to_sql.react import config
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.run_sql import (
    CatalogNames,
    catalog_for,
    catalog_table,
)

_MAX_FILTERS = 4
# Each filter costs at most four probes: alone, values equal to it as text,
# values holding its words, then a sample or the range of its stored values.
_MAX_PROBES = 4 * _MAX_FILTERS
_SAMPLE_VALUES = 10
_MAX_VALUE_CHARS = 60

# Letters and digits; underscores, hyphens, slashes and spaces all separate.
_WORD = re.compile(r"[^\W_]+")
# A shorter word matches inside too many unrelated values to search by. It is
# still compared, once the longer words have found the candidates.
_MIN_SEARCHED_WORD_LEN = 2

_EQUALITY = (exp.EQ, exp.In)
_RANGE = (exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Between)
_PATTERN = (exp.Like, exp.ILike)
_NOT_PROBED_ALONE = (exp.AggFunc, exp.Window, exp.Subquery, exp.Select)


@dataclass
class _Filter:
    """A comparison of one table's columns with literal values."""

    predicate: exp.Expression
    subject: exp.Expression
    literals: list[exp.Expression]
    table: exp.Table | None


def is_empty_result(db_response: QueryResponse) -> bool:
    """Whether a query that ran returned no rows."""
    return bool(db_response.result) and all(
        (part or "").strip() in ("", "[]") for part in db_response.result
    )


def is_aggregate_over_nothing(
    statement: exp.Expression, db_response: QueryResponse
) -> bool:
    """Whether an all-aggregate query returned what it returns over no rows.

    That is one row, each value NULL or the 0 of a bare ``COUNT``.
    """
    if not isinstance(statement, exp.Select) or statement.args.get("group"):
        return False
    outputs = [e.unalias() for e in statement.expressions]
    if not outputs or not all(map(_aggregates_only, outputs)):
        return False
    try:
        rows = json.loads("".join(db_response.result or []))
    except (TypeError, ValueError):
        return False
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        return False
    values = list(rows[0].values())
    return len(values) == len(outputs) and all(
        value is None
        or (isinstance(_bare(output), exp.Count) and _is_number(value) and value == 0)
        for output, value in zip(outputs, values)
    )


def _bare(output: exp.Expression) -> exp.Expression:
    """*output* without parentheses, and the aggregate of ``AGG(...) FILTER (...)``."""
    output = output.unnest()
    return output.this.unnest() if isinstance(output, exp.Filter) else output


def _aggregates_only(output: exp.Expression) -> bool:
    """Whether *output* reads columns only through aggregates of this SELECT."""
    if output.find(exp.Window, exp.Subquery, exp.Select):
        return False
    return output.find(exp.AggFunc) is not None and all(
        # An aggregate's FILTER (WHERE ...) sits beside it, under exp.Filter.
        column.find_ancestor(exp.AggFunc, exp.Filter) is not None
        for column in output.find_all(exp.Column)
    )


def held_back_result(
    ctx: ToolContext, connector: SQLDatabase, statement: exp.Expression | None
) -> QueryResponse | None:
    """The result :func:`empty_result_rejection` held *statement* back with.

    The same query submitted again to the same database is answered with it
    rather than run again, which would cost another query, or be refused once
    the budget is spent. Routed to another database, it runs there.
    """
    if statement is None:
        return None
    held = ctx.empty_result_checked.get(statement.sql())
    if held is None or held[0] is not connector:
        return None
    return held[1]


def empty_result_rejection(
    ctx: ToolContext,
    connector: SQLDatabase,
    statement: exp.Expression | None,
    db_response: QueryResponse,
    resubmit: str = "submit this version",
) -> str | None:
    """Why an empty result from a filtered query is not accepted yet, or ``None``.

    ``None`` on the last answer attempt, for a result with rows, a query without
    WHERE or HAVING, and a query this already rejected once. An aggregate over
    no rows counts as an empty result when the query has a WHERE.
    """
    if not config.empty_result_check_enabled() or ctx.last_answer_attempt:
        return None
    if statement is None:
        return None
    if is_empty_result(db_response) and any(statement.find_all(exp.Where, exp.Having)):
        aggregate = False
    elif any(statement.find_all(exp.Where)) and is_aggregate_over_nothing(
        statement, db_response
    ):
        aggregate = True
    else:
        return None
    query = statement.sql()
    if query in ctx.empty_result_checked:
        return None
    rejection = _rejection(ctx, connector, statement, aggregate, resubmit)
    if rejection is not None:
        ctx.empty_result_checked[query] = (connector, db_response)
    return rejection


def _rejection(
    ctx: ToolContext,
    connector: SQLDatabase,
    statement: exp.Expression,
    aggregate: bool,
    resubmit: str,
) -> str | None:
    """The rejection of an empty result, or ``None`` for an aggregate accepted.

    A zero or NULL aggregate can be the answer ("how many orders were late?"),
    so it is held back only when a filter matches no row on its own, and
    accepted when the filters cannot be checked.
    """
    if aggregate:
        outcome = (
            "The query's aggregates returned only NULL or a zero count, as they "
            "do over 0 rows"
        )
        again = f"If that is the right answer, {resubmit} again."
    else:
        outcome = "The query returned 0 rows"
        again = f"If 0 rows is the right answer, {resubmit} again."
    dialect = getattr(connector, "dialect", None) or None
    again = _grouped_scalar_note(statement, dialect) + again
    if ctx.cost_status is not None or ctx.can_run_queries is not None:
        if aggregate:
            return None
        return _unchecked(outcome, "queries here are charged, so none were run", again)
    filters = literal_filters(statement, catalog_for(ctx, connector))
    probed = [f for f in filters if f.table is not None][:_MAX_FILTERS]
    not_checked = [
        f.predicate.sql(dialect=dialect)
        for f in filters
        if not any(f is p for p in probed)
    ]
    if not probed:
        if aggregate:
            return None
        reason = (
            "each filter reads a CTE, a subquery, an aggregate or more than one "
            f"table: {'; '.join(not_checked)}"
            if not_checked
            else "no filter compares a column with a value"
        )
        return _unchecked(outcome, reason, again)
    if getattr(connector, "supports_statement_timeout", False) is not True:
        if aggregate:
            return None
        return _unchecked(
            outcome,
            "the connector cannot cap probe statements in time",
            again,
        )
    executor = ProbeExecutor(
        connector,
        max_calls=_MAX_PROBES,
        max_rows=_SAMPLE_VALUES + 1,
        total_timeout_s=get_sql_query_timeout_seconds(),
    )
    lines = [_probe(executor, f, f.table, dialect) for f in probed if f.table]
    if not any(entry["ok"] for entry in executor.log):
        if aggregate:
            return None
        reason = next((e["error"] for e in executor.log if e["error"]), "no probe ran")
        return _unchecked(outcome, f"the probes failed: {reason}", again)
    if aggregate and not any(
        entry["purpose"] == "empty_result_filter_alone"
        and entry["ok"]
        and not entry["rows"]
        for entry in executor.log
    ):
        return None
    if not_checked:
        lines.append(f"- Not checked: {'; '.join(not_checked)}")
    return (
        f"Not accepted yet. {outcome}. A filter value that does not match how "
        "the data stores it also matches 0 rows, so each filter was run alone "
        "against its table:\n"
        + "\n".join(lines)
        + f"\nFix the query if a filter is wrong. {again}"
    )


def _grouped_scalar_note(statement: exp.Expression, dialect: str | None) -> str:
    """A sentence when *statement* groups but returns only aggregates, else ``""``."""
    if not isinstance(statement, exp.Select):
        return ""
    group = statement.args.get("group")
    outputs = [e.unalias() for e in statement.expressions]
    if group is None or not outputs or not all(map(_aggregates_only, outputs)):
        return ""
    keys = ", ".join(key.sql(dialect=dialect) for key in group.expressions)
    return (
        f"It groups by {keys} but returns only aggregates, so it returns one row "
        "per group that qualifies, and none when no group does. If the question "
        "asks for one number, compute it over the groups instead, for example "
        "SELECT COUNT(*) FROM (<this query>) AS g, which returns 0 here. "
    )


def _unchecked(outcome: str, reason: str, again: str) -> str:
    return (
        f"Not accepted yet. {outcome}, and its filter values could not be "
        f"checked against the stored values ({reason}). Check them with run_sql "
        f"(SELECT DISTINCT <column> ...). {again}"
    )


def literal_filters(statement: exp.Expression, catalog: CatalogNames) -> list[_Filter]:
    """The WHERE and HAVING comparisons of a column expression with literals.

    ``table`` is the one catalog table the column side reads, or ``None`` when
    it cannot be probed alone: it aggregates, reads a CTE or subquery, or its
    columns are not all in one table.
    """
    derived = {cte.alias_or_name.lower() for cte in statement.find_all(exp.CTE)}
    seen: set[int] = set()
    filters: list[_Filter] = []
    for clause in statement.find_all(exp.Where, exp.Having):
        for node in clause.find_all(*_EQUALITY, *_RANGE, *_PATTERN, bfs=False):
            if id(node) in seen or _negated(node):
                continue
            seen.add(id(node))
            sides = _split(node)
            if sides is None:
                continue
            subject, literals = sides
            table = None
            if not subject.find(*_NOT_PROBED_ALONE) and not _reads_output_alias(
                subject, node
            ):
                table = _table_of(subject, node, derived, catalog)
            filters.append(_Filter(node, subject, literals, table))
    return filters


def _negated(node: exp.Expression) -> bool:
    """Whether *node* is negated, itself or by a NOT around it in its clause."""
    if node.args.get("negate"):
        return True
    parent = node.parent
    while parent is not None and not isinstance(parent, (exp.Where, exp.Having)):
        if isinstance(parent, exp.Not):
            return True
        parent = parent.parent
    return False


def _reads_output_alias(subject: exp.Expression, predicate: exp.Expression) -> bool:
    """Whether *subject* names an output of its SELECT, as ``HAVING cnt > 5`` does.

    Such a name is not a column of any table, or not the same value as one, so
    it cannot be probed alone. ``status AS status`` is still the column.
    """
    select = predicate.find_ancestor(exp.Select)
    if select is None:
        return False
    outputs = {
        e.alias.lower()
        for e in select.expressions
        if e.alias
        and not (
            isinstance(e.this, exp.Column) and e.this.name.lower() == e.alias.lower()
        )
    }
    return any(
        not column.table and column.name.lower() in outputs
        for column in subject.find_all(exp.Column)
    )


def _is_value(node: exp.Expression | None) -> bool:
    """A side that reads nothing: a literal, or an expression of literals."""
    return node is not None and not node.find(exp.Column, *_NOT_PROBED_ALONE)


def _split(node: exp.Expression) -> tuple[exp.Expression, list[exp.Expression]] | None:
    """``(column side, literal side)`` of a comparison, or ``None``."""
    if isinstance(node, (exp.In, exp.Between)) and _is_value(node.this):
        return None
    if isinstance(node, exp.In):
        values = list(node.expressions or [])
        if node.args.get("query") or not values or not all(map(_is_value, values)):
            return None
        return node.this, values
    if isinstance(node, exp.Between):
        values = [node.args.get("low"), node.args.get("high")]
        return (node.this, values) if all(map(_is_value, values)) else None
    left, right = node.this, node.expression
    if _is_value(right) and not _is_value(left):
        return left, [right]
    if _is_value(left) and right is not None and not _is_value(right):
        return right, [left]
    return None


def _scope_tables(select: exp.Select | None) -> list[exp.Expression]:
    """The FROM and JOIN sources of *select*, not of its subqueries."""
    if select is None:
        return []
    from_ = select.args.get("from_") or select.args.get("from")
    sources = [from_.this] if from_ is not None else []
    return sources + [join.this for join in select.args.get("joins") or []]


def _table_of(
    subject: exp.Expression,
    predicate: exp.Expression,
    derived: set[str],
    catalog: CatalogNames,
) -> exp.Table | None:
    sources = _scope_tables(predicate.find_ancestor(exp.Select))
    tables = [
        s
        for s in sources
        if isinstance(s, exp.Table) and s.name and s.name.lower() not in derived
    ]
    by_name = {t.alias_or_name.lower(): t for t in tables}
    owners: set[int] = set()
    owner: exp.Table | None = None
    for column in subject.find_all(exp.Column):
        if column.table:
            found = by_name.get(column.table.lower())
        elif len(sources) == 1 and len(tables) == 1:
            found = tables[0]
        else:
            having = [t for t in tables if _has_column(t, column.name, catalog)]
            found = having[0] if len(having) == 1 else None
        if found is None:
            return None
        owners.add(id(found))
        owner = found
    return owner if len(owners) == 1 else None


def _has_column(table: exp.Table, column: str, catalog: CatalogNames) -> bool:
    schema = table.db or None
    columns = catalog.columns(catalog_table(table.name, schema, catalog), schema)
    return any(c.lower() == column.lower() for c in columns or [])


def _query(
    projection: list[exp.Expression],
    table: exp.Table,
    where: exp.Expression,
    limit: int,
    dialect: str | None,
    distinct: bool = False,
) -> str:
    select = exp.select(*projection).from_(table.copy()).where(where).limit(limit)
    if distinct:
        select = select.distinct()
    return select.sql(dialect=dialect)


def _probe(
    executor: ProbeExecutor, f: _Filter, table: exp.Table, dialect: str | None
) -> str:
    """One line on what *f* matches in *table* by itself; stored values if nothing."""
    shown = f.predicate.sql(dialect=dialect)
    alone = executor.run(
        _query([exp.Literal.number(1)], table, f.predicate.copy(), 1, dialect),
        purpose="empty_result_filter_alone",
    )
    if not alone["ok"]:
        return f"- {shown}: could not run it alone ({_first_line(alone['error'])})."
    if alone["rows"]:
        return (
            f"- {shown}: matches rows on its own, so the rows drop out where it "
            "meets the other filters or the joins."
        )
    head = f"- {shown}: matches no row of {table.name} on its own."
    subject = f.subject.copy()
    plain = all(isinstance(v, exp.Literal) for v in f.literals)
    if isinstance(f.predicate, _EQUALITY) and plain:
        texts = [exp.Literal.string(str(v.this).strip().lower()) for v in f.literals]
        as_text = exp.Lower(this=exp.Trim(this=exp.cast(subject.copy(), "TEXT")))
        found = executor.run(
            _query(
                [subject.as_("value")],
                table,
                exp.In(this=as_text, expressions=texts),
                _SAMPLE_VALUES + 1,
                dialect,
                distinct=True,
            ),
            purpose="empty_result_values_as_text",
        )
        values = _values(found)
        if values:
            return (
                f"{head} Stored values equal to it as text, ignoring case: "
                f"{_render(values)}.{_type_note(f.literals, values)}"
            )
        holding = _values_holding_words(executor, f, table, dialect)
        if holding:
            return (
                f"{head} No stored value equals it, but these hold all its "
                f"words: {_render(holding)}. Use the one the question means, "
                "exactly as stored."
            )
    if isinstance(f.predicate, _RANGE):
        entry = executor.run(
            _query(
                [
                    exp.Min(this=subject.copy()).as_("low"),
                    exp.Max(this=subject).as_("high"),
                ],
                table,
                exp.Not(this=exp.Is(this=f.subject.copy(), expression=exp.Null())),
                1,
                dialect,
            ),
            purpose="empty_result_range",
        )
        if not entry["ok"]:
            return f"{head} Its stored range could not be read."
        # By position: an engine may return the aliases in upper case.
        low, high = [*(entry["rows"] or [{}])[0].values(), None, None][:2]
        if low is None:
            return f"{head} It has no stored values."
        note = _type_note(f.literals, [low, high])
        return f"{head} Stored range: {_value(low)} to {_value(high)}.{note}"
    entry = executor.run(
        _query(
            [subject.as_("value")],
            table,
            exp.Not(this=exp.Is(this=f.subject.copy(), expression=exp.Null())),
            _SAMPLE_VALUES + 1,
            dialect,
            distinct=True,
        ),
        purpose="empty_result_sample",
    )
    if not entry["ok"]:
        return f"{head} Its stored values could not be read."
    values = _values(entry)
    if not values:
        return f"{head} It has no stored values."
    return f"{head} Stored values: {_render(values)}.{_type_note(f.literals, values)}"


def _words(value: Any) -> set[str]:
    return {w.casefold() for w in _WORD.findall(str(value))}


def _values_holding_words(
    executor: ProbeExecutor, f: _Filter, table: exp.Table, dialect: str | None
) -> list[Any]:
    """Stored values holding every word of *f*'s one string literal, shortest first.

    Catches what a case-insensitive comparison cannot: the model writes the
    name a person would say (``'Close'``, ``'USD/INR'``) while the column
    stores a code built from it (``'post-market_close'``, ``'usd_inr'``).

    One ``LIKE`` per word narrows the column to candidates; the same word test
    then drops those where a word only matched inside a longer one (``'usd'``
    in ``'usdx'``). Words are letters and digits only, so they need no
    ``LIKE`` escaping. A one-letter word is not searched by, as it is inside
    nearly every value, but it is compared: ``'Hepatitis C'`` does not hold the
    words of ``'Hepatitis B'``. A literal of one-letter words alone is not
    looked up. Only a single string literal is looked up: for ``IN``
    with several the words of each would have to be kept apart.
    """
    if len(f.literals) != 1 or not f.literals[0].is_string:
        return []
    used = str(f.literals[0].this)
    words = sorted(_words(used))
    searched = [w for w in words if len(w) >= _MIN_SEARCHED_WORD_LEN]
    if not searched:
        return []
    as_text = exp.Lower(this=exp.cast(f.subject.copy(), "TEXT"))
    condition = exp.and_(
        *(
            exp.Like(this=as_text.copy(), expression=exp.Literal.string(f"%{w}%"))
            for w in searched
        )
    )
    found = executor.run(
        _query(
            [f.subject.copy().as_("value")],
            table,
            condition,
            _SAMPLE_VALUES + 1,
            dialect,
            distinct=True,
        ),
        purpose="empty_result_values_with_words",
    )
    wanted = set(words)
    # Keyed by text: a jsonb cell arrives as a dict or a list, which no set holds.
    holding = {
        str(v): v for v in _values(found) if v is not None and wanted <= _words(v)
    }
    return sorted(holding.values(), key=lambda v: (len(str(v)), str(v)))


def _values(entry: dict[str, Any]) -> list[Any]:
    if not entry["ok"]:
        return []
    return [next(iter(row.values()), None) for row in entry["rows"] or []]


def _first_line(text: str | None) -> str:
    return (text or "unknown error").strip().splitlines()[0][:200]


def _value(value: Any) -> str:
    if isinstance(value, str):
        text = "'" + value.replace("'", "''") + "'"
    else:
        text = "NULL" if value is None else str(value)
    return text if len(text) <= _MAX_VALUE_CHARS else text[: _MAX_VALUE_CHARS - 1] + "…"


def _render(values: list[Any]) -> str:
    shown = ", ".join(_value(v) for v in values[:_SAMPLE_VALUES])
    return shown + (", …" if len(values) > _SAMPLE_VALUES else "")


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Number) and not isinstance(value, bool)


def _type_note(literals: list[exp.Expression], values: list[Any]) -> str:
    """A hint when the literals and the stored values differ in kind."""
    plain = [v for v in literals if isinstance(v, exp.Literal)]
    if not values or len(plain) != len(literals):
        return ""
    if all(v.is_string for v in plain) and all(map(_is_number, values)):
        return " They are stored as numbers: compare without quotes."
    if not any(v.is_string for v in plain) and all(isinstance(v, str) for v in values):
        return " They are stored as text: quote the value."
    return ""
