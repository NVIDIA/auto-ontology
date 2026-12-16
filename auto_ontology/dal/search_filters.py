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
owners           Database, Schema, Table/View, Term, CustomAnalysis,
                 PqlAnalysis (own owner); Column (its table's);
                 ColumnAttribute and SqlAttribute (their term's)
modified         Term, ColumnAttribute, SqlAttribute, CustomAnalysis,
                 PqlAnalysis, Tag -- the kinds that record an edit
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
from dataclasses import dataclass, field, replace
from typing import Any

from sqlalchemy import (
    ColumnElement,
    CompoundSelect,
    Select,
    and_,
    case,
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
from auto_ontology.dal.groups import owner_ids_select
from auto_ontology.dal.sql_attributes import has_stored_sql
from auto_ontology.dal.terms import term_certification_expr
from auto_ontology.semantic.constants import (
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_PQL_ANALYSIS,
    LABEL_SQL_ATTRIBUTE,
    LABEL_TERM,
    SEMANTIC_SOURCE,
)

# A Tag is a searchable settings object, not a catalog or semantic node.
LABEL_TAG = "Tag"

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
    _owner_directory: Select | CompoundSelect | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )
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

    def with_owner_directory(self) -> SearchNarrowing:
        """Resolve the directory once, and only for searches that ask for blanks."""
        if UNASSIGNED_FILTER_VALUE not in self.owners:
            return self
        return replace(self, _owner_directory=owner_ids_select())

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

# Shared with the search breadcrumbs: both attribute kinds use their visible Term.
ATTRIBUTE_TERM_LINKS = {
    LABEL_COLUMN_ATTRIBUTE: s.column_attribute__term,
    LABEL_SQL_ATTRIBUTE: s.sql_attribute__term,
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
    """Match chosen IDs or owners the picker can no longer resolve."""
    ids = [o for o in n.owners if o != UNASSIGNED_FILTER_VALUE]
    clauses = []
    if ids:
        clauses.append(owner.in_(ids))
    if UNASSIGNED_FILTER_VALUE in n.owners:
        directory = n._owner_directory
        if directory is None:
            directory = select(s.user_group.c.id)
        clauses.append(or_(owner.is_(None), owner == "", owner.not_in(directory)))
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


def _attribute_owner(label: str) -> Builder:
    # Both attributes show the owner of the visible Term named in their breadcrumb.
    attribute = _TABLES[label]
    link = ATTRIBUTE_TERM_LINKS[label]
    owner = (
        select(s.term.c.owner_id)
        .select_from(link.join(s.term, s.term.c.id == link.c.term_id))
        .where(link.c.attribute_id == attribute.c.id, _term_is_visible())
        .order_by(s.term.c.id)
        .limit(1)
        .correlate(attribute)
        .scalar_subquery()
    )
    return lambda n: _owned_by(owner, n)


# -- last modified ----------------------------------------------------------


def modified_search_expr(label: str) -> ColumnElement:
    """The last actual edit, not the creation time a new tag stores in modified."""
    table = MODIFIED_TABLES[label]
    if label == LABEL_TAG:
        return func.nullif(table.c.modified, table.c.created)
    return table.c.modified


def _modified(label: str) -> Builder:
    column = modified_search_expr(label)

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
    column_link = s.column_attribute__term
    column_side = (
        select(func.count())
        .select_from(column_link.join(s.column_attribute))
        .where(
            column_link.c.term_id == s.term.c.id,
            s.column_attribute.c.source == SEMANTIC_SOURCE,
        )
        .correlate(s.term)
        .scalar_subquery()
    )
    link = s.sql_attribute__term
    sql_side = (
        select(func.count())
        .select_from(link)
        .where(link.c.term_id == s.term.c.id, has_stored_sql(link.c.attribute_id))
        .correlate(s.term)
        .scalar_subquery()
    )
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
    states = [state for state in n.certification if state != "error"]
    return term_certification_expr().in_(states) if states else false()


def attribute_certification_expr(
    review_status: ColumnElement[str],
) -> ColumnElement[str]:
    """Map an attribute review to the states shared by Discovery filters and badges."""
    return case(
        {
            **dict.fromkeys(sorted(sql_reviews.CERTIFIED_STATUSES), "certified"),
            "incompatible": "error",
        },
        value=review_status,
        else_="pending",
    )


def _attribute_certification(status: Callable[[], ColumnElement[str]]) -> Builder:
    def build(n: SearchNarrowing) -> ColumnElement[bool]:
        states = [state for state in n.certification if state != "partial"]
        return attribute_certification_expr(status()).in_(states) if states else false()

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
    Labels.CUSTOM_ANALYSIS,
    LABEL_PQL_ANALYSIS,
)
# The same edit timestamp appears both in the filter and on the result card.
MODIFIED_TABLES = {
    LABEL_TERM: s.term,
    LABEL_COLUMN_ATTRIBUTE: s.column_attribute,
    LABEL_SQL_ATTRIBUTE: s.sql_attribute,
    Labels.CUSTOM_ANALYSIS: s.custom_analysis,
    LABEL_PQL_ANALYSIS: s.pql_analysis,
    LABEL_TAG: s.tag,
}

#: filter name -> label -> clause builder. A label absent from a filter's
#: mapping is ruled out when that filter is active.
_BUILDERS: dict[str, dict[str, Builder]] = {
    "owners": {
        **{label: _own_owner(label) for label in _OWNED_KINDS},
        Labels.COLUMN: _column_owner,
        **{label: _attribute_owner(label) for label in ATTRIBUTE_TERM_LINKS},
    },
    "modified": {label: _modified(label) for label in MODIFIED_TABLES},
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
