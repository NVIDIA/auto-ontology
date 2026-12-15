# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The attribute filters of global search: owners, dates, counts, and the rest.

:mod:`auto_ontology.dal.search` owns the text match and the tag and data
filters. Everything the Discovery panel adds beside them lives here, because
each one is the same shape: a question about a row that only *some* kinds of
object can answer.

**A filter that a kind cannot answer rules that kind out.** A Tag has no owner,
a Table has no last-modified date, a Term has no data type. Letting such a kind
through an active filter would return rows the filter says nothing about, so
:meth:`SearchNarrowing.rules_out` drops the kind from the search, the same
reading :func:`auto_ontology.dal.search._tag_filter_rules_out` gives the tag
filter. The table below says which kinds each filter reaches.

===============  =========================================================
filter           kinds it can answer for
===============  =========================================================
owners           Database, Schema, Table/View, Term, SqlAttribute,
                 CustomAnalysis, PqlAnalysis (own owner); Column (its
                 table's); ColumnAttribute (its term's)
modified         Term, ColumnAttribute, SqlAttribute, CustomAnalysis,
                 PqlAnalysis -- the kinds that record an edit
documentation    every kind with a description (all but Tag)
zones            Database, Schema, Table/View, Column
queries_count    Table/View, Column, SqlAttribute, CustomAnalysis -- the
                 kinds a stored SQL statement is linked to
data_types       Column
columns_count    Table/View
certification    Term, ColumnAttribute, SqlAttribute
attributes_count Term
conflicted       SqlAttribute
===============  =========================================================

Every filter is optional and ``None`` / empty narrows by nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import (
    ColumnElement,
    Text,
    and_,
    case,
    cast,
    false,
    func,
    literal,
    not_,
    or_,
    select,
)

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal import column_attribute_reviews as column_reviews
from auto_ontology.dal import schema as s
from auto_ontology.dal import sql_attribute_reviews as sql_reviews
from auto_ontology.semantic.constants import (
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_PQL_ANALYSIS,
    LABEL_SQL_ATTRIBUTE,
    LABEL_TERM,
    SEMANTIC_SOURCE,
)

#: ``zones`` entry meaning "in no zone at all", beside the zone ids. Same
#: spelling as the tag filter's ``(Blanks)``, for the same reason.
UNZONED_FILTER_VALUE = "(blanks)"

#: ``owners`` entry meaning "nobody owns it", beside the owner ids.
UNASSIGNED_FILTER_VALUE = "(blanks)"

MODIFIED_VALUES = ("never", "today", "week", "month", "year")
DOCUMENTATION_VALUES = ("documented", "undocumented")
DATA_TYPE_VALUES = (
    "text",
    "integer",
    "decimal",
    "datetime",
    "boolean",
    "unrecognized",
)
CERTIFICATION_VALUES = ("certified", "partial", "pending", "error")
COUNT_OPS = ("gt", "gte", "lt", "lte", "eq", "between")

#: ``date_trunc`` unit for each period; "this week" runs from Monday.
_MODIFIED_UNIT = {"today": "day", "week": "week", "month": "month", "year": "year"}


class NarrowingError(ValueError):
    """A filter value the search does not implement."""


@dataclass(frozen=True)
class CountFilter:
    """A numeric comparison: ``op`` against ``value`` (and ``value_to``)."""

    op: str
    value: int
    value_to: int | None = None


@dataclass(frozen=True)
class SearchNarrowing:
    """Every attribute filter of one search, already validated."""

    owners: tuple[str, ...] = ()
    modified: str | None = None
    documentation: str | None = None
    zones: tuple[str, ...] = ()
    queries_count: CountFilter | None = None
    data_types: tuple[str, ...] = ()
    columns_count: CountFilter | None = None
    certification: tuple[str, ...] = ()
    attributes_count: CountFilter | None = None
    conflicted: bool = False
    _active: tuple[str, ...] = field(init=False, repr=False, default=())

    def __post_init__(self) -> None:
        names = (
            "owners",
            "modified",
            "documentation",
            "zones",
            "queries_count",
            "data_types",
            "columns_count",
            "certification",
            "attributes_count",
            "conflicted",
        )
        object.__setattr__(
            self, "_active", tuple(name for name in names if getattr(self, name))
        )

    def rules_out(self, label: str) -> bool:
        """Whether an active filter has nothing to say about *label*."""
        return any(label not in _BUILDERS[name] for name in self._active)

    def where(self, label: str) -> ColumnElement[bool] | None:
        """This label's rows passing every active filter, or ``None``."""
        clauses = [_BUILDERS[name][label](self) for name in self._active]
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else and_(*clauses)

    @property
    def needs_review_join(self) -> bool:
        """Whether attribute statements must join their last review."""
        return "certification" in self._active


def _strings(raw: Any, name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)) or not all(isinstance(i, str) for i in raw):
        raise NarrowingError(f"filters.{name} must be a list of strings")
    return tuple(raw)


def _choice(raw: Any, name: str, allowed: tuple[str, ...]) -> str | None:
    if raw is None:
        return None
    if raw not in allowed:
        raise NarrowingError(
            f"Unsupported filters.{name} value {raw!r}; one of {', '.join(allowed)}"
        )
    return raw


def _choices(raw: Any, name: str, allowed: tuple[str, ...]) -> tuple[str, ...]:
    values = _strings(raw, name)
    unknown = sorted({v for v in values if v not in allowed})
    if unknown:
        raise NarrowingError(
            f"Unsupported filters.{name} value(s) {', '.join(unknown)}; "
            f"one of {', '.join(allowed)}"
        )
    return values


def _count(raw: Any, name: str) -> CountFilter | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise NarrowingError(f"filters.{name} must be an object")
    op = raw.get("op")
    value = raw.get("value")
    value_to = raw.get("value_to")
    if op not in COUNT_OPS:
        raise NarrowingError(f"Unsupported filters.{name}.op {op!r}")
    if not isinstance(value, int) or isinstance(value, bool):
        raise NarrowingError(f"filters.{name}.value must be an integer")
    if op == "between":
        if not isinstance(value_to, int) or isinstance(value_to, bool):
            raise NarrowingError(f"filters.{name}.value_to must be an integer")
        low, high = sorted((value, value_to))
        return CountFilter(op, low, high)
    return CountFilter(op, value)


def parse_narrowing(raw: Mapping[str, Any] | None) -> SearchNarrowing:
    """Validate the filter mapping of a request or a stored rule.

    Read with ``.get`` and the defaults the request model fills, so a rule
    saved before a filter existed replays as it always did.
    """
    raw = raw or {}
    return SearchNarrowing(
        owners=_strings(raw.get("owners"), "owners"),
        modified=_choice(raw.get("modified"), "modified", MODIFIED_VALUES),
        documentation=_choice(
            raw.get("documentation"), "documentation", DOCUMENTATION_VALUES
        ),
        zones=_strings(raw.get("zones"), "zones"),
        queries_count=_count(raw.get("queries_count"), "queries_count"),
        data_types=_choices(raw.get("data_types"), "data_types", DATA_TYPE_VALUES),
        columns_count=_count(raw.get("columns_count"), "columns_count"),
        certification=_choices(
            raw.get("certification"), "certification", CERTIFICATION_VALUES
        ),
        attributes_count=_count(raw.get("attributes_count"), "attributes_count"),
        conflicted=bool(raw.get("conflicted", False)),
    )


# ---------------------------------------------------------------------------
# Clause builders
# ---------------------------------------------------------------------------

Builder = Callable[[SearchNarrowing], ColumnElement[bool]]

_TABLES = {
    Labels.DB: s.catalog_database,
    Labels.SCHEMA: s.catalog_schema,
    Labels.TABLE: s.catalog_table,
    Labels.COLUMN: s.catalog_column,
    Labels.CUSTOM_ANALYSIS: s.custom_analysis,
    LABEL_TERM: s.term,
    LABEL_COLUMN_ATTRIBUTE: s.column_attribute,
    LABEL_SQL_ATTRIBUTE: s.sql_attribute,
    LABEL_PQL_ANALYSIS: s.pql_analysis,
}


def _compare(expr: Any, spec: CountFilter) -> ColumnElement[bool]:
    if spec.op == "gt":
        return expr > spec.value
    if spec.op == "gte":
        return expr >= spec.value
    if spec.op == "lt":
        return expr < spec.value
    if spec.op == "lte":
        return expr <= spec.value
    if spec.op == "eq":
        return expr == spec.value
    return and_(expr >= spec.value, expr <= spec.value_to)


# -- owners -----------------------------------------------------------------


def _owned_by(owner: Any, n: SearchNarrowing) -> ColumnElement[bool]:
    """*owner* is one of the chosen ids, or -- for the sentinel -- nobody.

    An empty write clears an owner, so "nobody" is null or empty. A deleted
    account leaves its id behind, which the page reads as unassigned but this
    cannot, as the directory is outside the schema; such an object is not
    matched by the sentinel.
    """
    ids = [o for o in n.owners if o != UNASSIGNED_FILTER_VALUE]
    clauses = []
    if ids:
        clauses.append(owner.in_(ids))
    if UNASSIGNED_FILTER_VALUE in n.owners:
        clauses.append(func.coalesce(owner, "") == "")
    return or_(*clauses) if len(clauses) > 1 else clauses[0]


def _own_owner(label: str) -> Builder:
    table = _TABLES[label]
    return lambda n: _owned_by(table.c.owner_id, n)


def _column_owner(n: SearchNarrowing) -> ColumnElement[bool]:
    # A column shows its table's owner and stores none of its own.
    owner = (
        select(s.catalog_table.c.owner_id)
        .where(s.catalog_table.c.id == s.catalog_column.c.table_id)
        .correlate(s.catalog_column)
        .scalar_subquery()
    )
    return _owned_by(owner, n)


def _term_is_visible() -> ColumnElement[bool]:
    """A semantic Term with at least one table representing it.

    Terms from other sources, and terms nothing points at, are real rows that
    the catalog UI has no page for -- returning them yields a result that opens
    onto nothing.
    """
    represented = (
        select(literal(1))
        .select_from(s.table__term)
        .where(s.table__term.c.term_id == s.term.c.id)
        .correlate(s.term)
        .exists()
    )
    return and_(s.term.c.source == SEMANTIC_SOURCE, represented)


def _attribute_owner(n: SearchNarrowing) -> ColumnElement[bool]:
    # A column attribute shows the owner of its lowest-id visible Term -- the same Term its
    # card names (``search._attribute_breadcrumbs``), so the filter and the card agree.
    owner = (
        select(s.term.c.owner_id)
        .select_from(
            s.column_attribute__term.join(
                s.term, s.term.c.id == s.column_attribute__term.c.term_id
            )
        )
        .where(
            s.column_attribute__term.c.attribute_id == s.column_attribute.c.id,
            _term_is_visible(),
        )
        .order_by(s.term.c.id)
        .limit(1)
        .correlate(s.column_attribute)
        .scalar_subquery()
    )
    return _owned_by(owner, n)


# -- last modified ----------------------------------------------------------


def _modified(label: str) -> Builder:
    column = _TABLES[label].c.modified

    def build(n: SearchNarrowing) -> ColumnElement[bool]:
        if n.modified == "never":
            return column.is_(None)
        return column >= func.date_trunc(_MODIFIED_UNIT[str(n.modified)], func.now())

    return build


# -- documentation ----------------------------------------------------------


def _documentation(label: str) -> Builder:
    description = _TABLES[label].c.description
    documented = and_(description.is_not(None), func.btrim(description) != "")
    return lambda n: documented if n.documentation == "documented" else not_(documented)


# -- zones ------------------------------------------------------------------


def _zone_clause(label: str, n: SearchNarrowing) -> ColumnElement[bool]:
    ids = [z for z in n.zones if z != UNZONED_FILTER_VALUE]
    blanks = UNZONED_FILTER_VALUE in n.zones
    zt = s.zone_target
    table = s.catalog_table.alias("zf_table")
    schema = s.catalog_schema.alias("zf_schema")

    def covered(*conditions: ColumnElement[bool], narrow: bool) -> Any:
        wanted = (zt.c.zone_id.in_(ids),) if narrow else ()
        return (
            select(literal(1)).select_from(zt).where(or_(*conditions), *wanted).exists()
        )

    if label == Labels.DB:
        conditions = [zt.c.database_id == s.catalog_database.c.id]
    elif label == Labels.SCHEMA:
        conditions = [
            zt.c.schema_id == s.catalog_schema.c.id,
            zt.c.database_id == s.catalog_schema.c.database_id,
        ]
    elif label == Labels.TABLE:
        conditions = [
            zt.c.table_id == s.catalog_table.c.id,
            zt.c.schema_id == s.catalog_table.c.schema_id,
            zt.c.database_id
            == select(s.catalog_schema.c.database_id)
            .where(s.catalog_schema.c.id == s.catalog_table.c.schema_id)
            .correlate(s.catalog_table)
            .scalar_subquery(),
        ]
    else:
        # A column sits in the zones of its table, schema and database.
        def column_covered(narrow: bool) -> Any:
            wanted = (zt.c.zone_id.in_(ids),) if narrow else ()
            return (
                select(literal(1))
                .select_from(
                    table.join(schema, schema.c.id == table.c.schema_id).join(
                        zt,
                        or_(
                            zt.c.table_id == table.c.id,
                            zt.c.schema_id == table.c.schema_id,
                            zt.c.database_id == schema.c.database_id,
                        ),
                    )
                )
                .where(table.c.id == s.catalog_column.c.table_id, *wanted)
                .correlate(s.catalog_column)
                .exists()
            )

        clauses = []
        if ids:
            clauses.append(column_covered(True))
        if blanks:
            clauses.append(not_(column_covered(False)))
        return or_(*clauses) if len(clauses) > 1 else clauses[0]

    clauses = []
    if ids:
        clauses.append(covered(*conditions, narrow=True))
    if blanks:
        clauses.append(not_(covered(*conditions, narrow=False)))
    return or_(*clauses) if len(clauses) > 1 else clauses[0]


def _zones(label: str) -> Builder:
    return lambda n: _zone_clause(label, n)


# -- counts -----------------------------------------------------------------


def _count_of(link, link_key, owner_id) -> Any:
    return (
        select(func.count())
        .select_from(link)
        .where(link_key == owner_id)
        .scalar_subquery()
    )


def _queries(label: str, link, key, owner) -> Builder:
    return lambda n: _compare(
        _count_of(link, key, owner).correlate(_TABLES[label]),
        n.queries_count,  # type: ignore[arg-type]
    )


def _columns_count(n: SearchNarrowing) -> ColumnElement[bool]:
    count = _count_of(
        s.catalog_column, s.catalog_column.c.table_id, s.catalog_table.c.id
    ).correlate(s.catalog_table)
    return _compare(count, n.columns_count)  # type: ignore[arg-type]


def _attributes_count(n: SearchNarrowing) -> ColumnElement[bool]:
    column_side = _count_of(
        s.column_attribute__term,
        s.column_attribute__term.c.term_id,
        s.term.c.id,
    ).correlate(s.term)
    sql_side = _count_of(
        s.sql_attribute__term, s.sql_attribute__term.c.term_id, s.term.c.id
    ).correlate(s.term)
    return _compare(column_side + sql_side, n.attributes_count)  # type: ignore[arg-type]


# -- data types -------------------------------------------------------------

#: Type-name tokens per family, as ``frontend/lib/data/column-type-icon.ts``
#: reads them -- the panel's six options are that file's families, with the
#: ones the design has no row for folded into Unrecognized.
_DATETIME = r"\y(date|time|timestamp|timestamptz|datetime|interval)\y"
_UNRECOGNIZED = (
    r"\y(json|jsonb|xml|variant|object|array|hstore|geometry|geography|point|"
    r"polygon|bytea|binary|varbinary|blob)\y"
)
_BOOLEAN = r"\y(boolean|bool|bit)\y"
_INTEGER = r"\y(int|integer|bigint|smallint|tinyint|mediumint|serial)\y"
_DECIMAL = r"\y(numeric|decimal|number|real|float|double|precision|money)\y"
_TEXT = (
    r"\y(char|character|varchar|nchar|nvarchar|text|ntext|string|citext|uuid|enum)\y"
)


def _data_type_family() -> ColumnElement[str]:
    kind = func.lower(func.coalesce(s.catalog_column.c.data_type, ""))
    return case(
        (kind.op("~")(_DATETIME), "datetime"),
        (kind.op("~")(_UNRECOGNIZED), "unrecognized"),
        (kind.op("~")(_BOOLEAN), "boolean"),
        (kind.op("~")(_INTEGER), "integer"),
        (kind.op("~")(_DECIMAL), "decimal"),
        (kind.op("~")(_TEXT), "text"),
        else_="unrecognized",
    )


def _data_types(n: SearchNarrowing) -> ColumnElement[bool]:
    return _data_type_family().in_(n.data_types)


# -- certification ----------------------------------------------------------


def _term_certification(n: SearchNarrowing) -> ColumnElement[bool]:
    both = and_(s.term.c.name_certified, s.term.c.description_certified)
    either = or_(s.term.c.name_certified, s.term.c.description_certified)
    state = case(
        (both, cast(literal("certified"), Text)),
        (either, cast(literal("partial"), Text)),
        else_=cast(literal("pending"), Text),
    )
    # A Term is never in error: that is a review outcome Terms do not have.
    wanted = [c for c in n.certification if c != "error"]
    return state.in_(wanted) if wanted else false()


def _attribute_certification(status) -> Builder:
    def build(n: SearchNarrowing) -> ColumnElement[bool]:
        wanted: list[str] = []
        if "certified" in n.certification:
            wanted += ["current", "untracked"]
        if "pending" in n.certification:
            wanted.append("pending")
        if "error" in n.certification:
            wanted.append("incompatible")
        # "Partially certified" is a Term's middle state; attributes are
        # certified or not.
        return status().in_(wanted) if wanted else false()

    return build


# -- conflicted -------------------------------------------------------------


def _conflicted(_: SearchNarrowing) -> ColumnElement[bool]:
    snippets = (
        select(func.count())
        .select_from(s.sql_attribute__sql)
        .where(s.sql_attribute__sql.c.attribute_id == s.sql_attribute.c.id)
        .correlate(s.sql_attribute)
        .scalar_subquery()
    )
    return snippets > 1


_OWNED_KINDS = (
    Labels.DB,
    Labels.SCHEMA,
    Labels.TABLE,
    LABEL_TERM,
    LABEL_SQL_ATTRIBUTE,
    Labels.CUSTOM_ANALYSIS,
    LABEL_PQL_ANALYSIS,
)
_MODIFIED_KINDS = (
    LABEL_TERM,
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_SQL_ATTRIBUTE,
    Labels.CUSTOM_ANALYSIS,
    LABEL_PQL_ANALYSIS,
)

#: filter name -> label -> clause builder. A label absent from a filter's
#: mapping is ruled out when that filter is active.
_BUILDERS: dict[str, dict[str, Builder]] = {
    "owners": {
        **{label: _own_owner(label) for label in _OWNED_KINDS},
        Labels.COLUMN: _column_owner,
        LABEL_COLUMN_ATTRIBUTE: _attribute_owner,
    },
    "modified": {label: _modified(label) for label in _MODIFIED_KINDS},
    "documentation": {label: _documentation(label) for label in _TABLES},
    "zones": {
        label: _zones(label)
        for label in (Labels.DB, Labels.SCHEMA, Labels.TABLE, Labels.COLUMN)
    },
    "queries_count": {
        Labels.TABLE: _queries(
            Labels.TABLE,
            s.sql_query__table,
            s.sql_query__table.c.table_id,
            s.catalog_table.c.id,
        ),
        Labels.COLUMN: _queries(
            Labels.COLUMN,
            s.sql_query__column,
            s.sql_query__column.c.column_id,
            s.catalog_column.c.id,
        ),
        LABEL_SQL_ATTRIBUTE: _queries(
            LABEL_SQL_ATTRIBUTE,
            s.sql_attribute__sql,
            s.sql_attribute__sql.c.attribute_id,
            s.sql_attribute.c.id,
        ),
        Labels.CUSTOM_ANALYSIS: _queries(
            Labels.CUSTOM_ANALYSIS,
            s.custom_analysis__sql,
            s.custom_analysis__sql.c.analysis_id,
            s.custom_analysis.c.id,
        ),
    },
    "data_types": {Labels.COLUMN: _data_types},
    "columns_count": {Labels.TABLE: _columns_count},
    "certification": {
        LABEL_TERM: _term_certification,
        LABEL_COLUMN_ATTRIBUTE: _attribute_certification(column_reviews.review_status),
        LABEL_SQL_ATTRIBUTE: _attribute_certification(sql_reviews.review_status),
    },
    "attributes_count": {LABEL_TERM: _attributes_count},
    "conflicted": {LABEL_SQL_ATTRIBUTE: _conflicted},
}

NO_NARROWING = SearchNarrowing()
