# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Starter questions for the empty chat, built from the connected semantic layer.

Four questions are produced, each shaped to read back as a different visual:

* ``trend``      -- a measure over time (a line chart)
* ``ranking``    -- the top entities by a measure (a bar chart)
* ``comparison`` -- a measure split by a small category and a second key
  (a grouped bar chart)
* ``kpi``        -- a single total (a KPI card)

Nothing here is sample text. Every measure, date and dimension is a
``ColumnAttribute`` of a Term that exists in the store, and a question is only
asked when the foreign-key graph connects the tables involved, so the text-to-SQL
agent has a join path to answer it. With no semantic layer there are no starters.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy import select

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store

StarterKind = Literal["trend", "ranking", "comparison", "kpi"]
KIND_ORDER: tuple[StarterKind, ...] = ("trend", "ranking", "comparison", "kpi")

# Attribute types come from the source catalog, not from the Postgres store,
# so each connector's own spelling arrives here: BigQuery's ``FLOAT64`` and
# ``STRING``, Snowflake's ``NUMBER(12,2)`` and ``TIMESTAMP_NTZ``, ClickHouse's
# ``Nullable(Decimal(18,2))``, Oracle's ``VARCHAR2``. Matching only the
# Postgres and MySQL spellings left those catalogs with few starters or none,
# with nothing saying why. ``_base_type`` reduces a spelling to the name in
# these sets; the sets hold the common spellings from the supported
# connectors.
_NUMERIC = {
    "numeric",
    "decimal",
    "number",
    "bignumeric",
    "double precision",
    "double",
    "float",
    "float64",
    "float32",
    "real",
    "money",
    "bigint",
    "integer",
    "int",
    "int64",
    "int32",
    "int16",
    "int8",
    "uint64",
    "uint32",
    "uint16",
    "uint8",
    "mediumint",
    "smallint",
    "tinyint",
    "serial",
    "bigserial",
    "smallserial",
}
_DATES = {
    "date",
    "date32",
    "datetime",
    "datetime2",
    "datetime64",
    "smalldatetime",
    "timestamp",
    "timestamp_ntz",
    "timestamp_ltz",
    "timestamp_tz",
    "timestamptz",
    "timestamp without time zone",
    "timestamp with time zone",
}
_TEXT = {
    "character varying",
    "varchar",
    "varchar2",
    "nvarchar",
    "nvarchar2",
    "character",
    "char",
    "nchar",
    "text",
    "tinytext",
    "mediumtext",
    "longtext",
    "string",
    "str",
    "citext",
    "clob",
    "nclob",
    "enum",
}


def _base_type(datatype: str) -> str:
    """The type name in *datatype*, without parameters or wrappers.

    ``decimal(18,2)`` and ``timestamp(3) with time zone`` lose their
    parameters, ClickHouse's ``Nullable(...)`` and ``LowCardinality(...)``
    wrappers come off, and an array or composite type has no base name here:
    a ``decimal[]`` column is not a measure and a ``string[]`` is not a label.
    """
    base = datatype.strip().lower()
    while base.startswith(("nullable(", "lowcardinality(")) and base.endswith(")"):
        base = base[base.index("(") + 1 : -1].strip()
    if re.search(r"\[\s*\d*\s*\]$", base) or base.startswith(
        ("array<", "struct<", "map<", "_")
    ):
        return ""
    base = base.partition("(")[0].strip()
    return base.removesuffix(" unsigned").strip()


def _family(datatype: str) -> str | None:
    """Which starter family *datatype* belongs to, if any."""
    base = _base_type(datatype)
    if base in _NUMERIC:
        return "numeric"
    if base in _DATES:
        return "date"
    if base in _TEXT:
        return "text"
    return None


# Attributes that are bookkeeping or ratios, not something to total or trend.
_NOT_A_MEASURE = re.compile(
    r"\b(id|rate|percentage|percent|ratio|number|code|days|position|"
    r"latitude|longitude|version|(?:sort|display|sequence)\s+order|unit|per|limit|"
    r"margin|weight|height|width|"
    r"depth|temperature|expected|average|lead|discount)\b",
    re.I,
)
_NOT_A_DATE = re.compile(
    r"(edited|valid|created|modified|updated|delivery|expected)", re.I
)
_LOOKUP_TERM = re.compile(r"(category|group|method|type|color|package|state)", re.I)
# How far (in joins) a dimension or date may sit from the table holding the measure.
_MAX_HOPS = 1


@dataclass(frozen=True)
class _Attr:
    term: str
    name: str
    datatype: str
    table_id: str
    column: str

    @property
    def phrase(self) -> str:
        """ "invoice line extended price": the term then the attribute, without
        repeating words the term already ends with ("customer transaction" +
        "transaction amount" reads "customer transaction amount")."""
        term_words = self.term.lower().split()
        name_words = self.name.lower().split()
        while name_words and name_words[0] in term_words[-1:]:
            name_words.pop(0)
        return " ".join(term_words + name_words)


@dataclass(frozen=True)
class StarterQuestion:
    kind: StarterKind
    text: str


def _is_entity_term(name: str) -> bool:
    """Skip archive copies, vendor-qualified duplicates and generated model terms."""
    return not (
        "(" in name
        or name.lower().startswith(("archived ", "m-"))
        or name.lower() == "system parameters"
    )


def _plural(noun: str) -> str:
    noun = noun.lower()
    if noun.endswith("y") and noun[-2:-1] not in "aeiou":
        return noun[:-1] + "ies"
    if noun.endswith(("s", "x", "ch", "sh")):
        return noun + "es"
    return noun + "s"


def _load() -> tuple[list[_Attr], dict[str, set[str]], dict[str, str]]:
    """Attributes of the real terms, the table-level foreign-key graph, and a
    table-to-term map, all read from Postgres."""
    db = store()
    attrs = [
        _Attr(
            term=r["term_name"],
            name=r["name"],
            datatype=(r["datatype"] or "").lower(),
            table_id=r["table_id"],
            column=r["source_column"],
        )
        for r in db.query_read(
            select(
                s.column_attribute.c.term_name,
                s.column_attribute.c.name,
                s.column_attribute.c.datatype,
                s.column_attribute.c.table_id,
                s.column_attribute.c.source_column,
            ).where(s.column_attribute.c.source == "semantic")
        )
        if _is_entity_term(r["term_name"])
    ]

    src = s.catalog_column.alias("src")
    dst = s.catalog_column.alias("dst")
    graph: dict[str, set[str]] = defaultdict(set)
    for r in db.query_read(
        select(src.c.table_id.label("a"), dst.c.table_id.label("b"))
        .select_from(
            s.column__foreign_key.join(
                src, src.c.id == s.column__foreign_key.c.source_column_id
            ).join(dst, dst.c.id == s.column__foreign_key.c.target_column_id)
        )
        # Audit keys (last edited by) link everything to people and say nothing
        # about how the business data relates.
        .where(~src.c.name.ilike("%edited%"))
        .distinct()
    ):
        if r["a"] != r["b"]:
            graph[r["a"]].add(r["b"])
            graph[r["b"]].add(r["a"])

    table_term = {a.table_id: a.term for a in attrs}
    return attrs, graph, table_term


def _distances(
    graph: dict[str, set[str]], start: str, max_hops: int = _MAX_HOPS
) -> dict[str, int]:
    seen = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if seen[node] >= max_hops:
            continue
        for nxt in graph.get(node, ()):
            if nxt not in seen:
                seen[nxt] = seen[node] + 1
                queue.append(nxt)
    return seen


def _words(name: str) -> str:
    """An attribute name with camelCase split into words ("salesRegionId" reads
    "sales Region Id"), so word-boundary checks see the "Id"."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)


def _measure_score(a: _Attr) -> int:
    """How much a number reads as an additive business value (0: not a measure).

    Only quantities that mean something when summed qualify: a unit or retail
    price does not, an extended price or an amount does.
    """
    name = _words(a.name)
    if _family(a.datatype) != "numeric" or _NOT_A_MEASURE.search(name):
        return 0
    if re.search(r"tax", name, re.I):
        return 1
    if re.search(r"(revenue|sales|extended|profit)", name, re.I):
        return 5
    if re.search(r"amount", name, re.I):
        return 4
    if re.search(r"(total|value|quantity|balance|cost)", name, re.I):
        return 3
    return 0


def build_starters(
    attrs: list[_Attr],
    graph: dict[str, set[str]],
) -> list[StarterQuestion]:
    """Pure core: pick up to one question per kind from the attributes and joins.

    Categories and entities are told apart by the name of their term and attribute.
    """
    by_table: dict[str, list[_Attr]] = defaultdict(list)
    for a in attrs:
        by_table[a.table_id].append(a)

    # A name to rank entities by: an attribute literally called "... Name", on a
    # term that is an entity (a customer), not a lookup (a package type).
    name_attrs = [
        a
        for a in attrs
        if _family(a.datatype) == "text"
        and re.search(r"\bname$", a.name, re.I)
        and not _LOOKUP_TERM.search(a.term)
    ]
    # A small category to split by: a "... Category/Type/Method/Group/Name" label
    # on a term other than the one being measured.
    category_attrs = [
        a
        for a in attrs
        if _family(a.datatype) == "text"
        and re.search(
            r"(category|type|method|group|status|color|region)$", a.name, re.I
        )
    ]
    # Terms that are themselves categories hold their label in a "Name"/"Category Name".
    category_attrs += [
        a
        for a in attrs
        if _family(a.datatype) == "text"
        and re.search(r"\bname$", a.name, re.I)
        and _LOOKUP_TERM.search(a.term)
    ]

    def has_date(a: _Attr) -> bool:
        return date_for(a) is not None

    def date_for(measure: _Attr) -> _Attr | None:
        # The measure's own row carries the date (a transaction, an order); a date
        # on a neighbour, such as a stock item's valid-from, is not "over time".
        dates = [
            a
            for a in by_table.get(measure.table_id, ())
            if _family(a.datatype) == "date" and not _NOT_A_DATE.search(a.name)
        ]
        dates.sort(key=lambda a: (_base_type(a.datatype) != "date", a.phrase))
        return dates[0] if dates else None

    def reachable(
        measure: _Attr, candidates: list[_Attr], hops: int = _MAX_HOPS
    ) -> list[_Attr]:
        dist = _distances(graph, measure.table_id, hops)
        found = [c for c in candidates if c.table_id in dist and c.term != measure.term]
        return sorted(found, key=lambda c: (dist[c.table_id], c.phrase))

    measures = [a for a in attrs if _measure_score(a)]
    by_value = sorted(
        measures,
        key=lambda a: (-_measure_score(a), -len(graph.get(a.table_id, ())), a.phrase),
    )
    # Ledgers (transactions) mix signed rows, so a trend prefers other dated facts.
    dated = sorted(
        (a for a in measures if has_date(a)),
        key=lambda a: (
            bool(re.search(r"transaction", a.term, re.I)),
            -_measure_score(a),
            -len(graph.get(a.table_id, ())),
            a.phrase,
        ),
    )

    questions: dict[StarterKind, StarterQuestion] = {}
    used: set[str] = set()

    def take(kind: StarterKind, pool: list[_Attr], make: Any) -> None:
        for measure in pool:
            if measure.phrase in used:
                continue
            text = make(measure)
            if text:
                questions[kind] = StarterQuestion(kind, text)
                used.add(measure.phrase)
                return

    def ranking(m: _Attr) -> str | None:
        ranked = reachable(m, name_attrs, 2)
        return (
            f"Top 10 {_plural(ranked[0].term)} by total {m.phrase}" if ranked else None
        )

    def trend(m: _Attr) -> str | None:
        phrase = m.phrase
        interval = (
            "" if re.search(r"\bmonthly\b", phrase.replace("_", " ")) else "monthly "
        )
        return f"Show {interval}{phrase} over time"

    def comparison(m: _Attr) -> str | None:
        # "By year" needs a date on the measure's row or a join or two away.
        near = _distances(graph, m.table_id, 2)
        dated_near = any(
            _family(a.datatype) == "date" and not _NOT_A_DATE.search(a.name)
            for tid in near
            for a in by_table.get(tid, ())
        )
        cats = reachable(m, category_attrs, 2)
        if not cats or not dated_near:
            return None
        # A lookup term (a package type) names its own category; an entity's
        # attribute (a customer's region) is the category, not the entity.
        label = (
            cats[0].term.lower()
            if _LOOKUP_TERM.search(cats[0].term)
            else cats[0].phrase
        )
        return f"Compare total {m.phrase} by {label} and year"

    take("ranking", by_value, ranking)
    take("trend", dated, trend)
    take("comparison", by_value, comparison)

    # A headline count of an entity not already ranked: one number, so a KPI card.
    ranked_term = (
        re.match(r"Top 10 (.+?) by", questions["ranking"].text)
        if "ranking" in questions
        else None
    )
    entities = sorted(
        {a.term: a for a in name_attrs}.values(),
        key=lambda a: (-len(graph.get(a.table_id, ())), a.term),
    )
    for entity in entities:
        if ranked_term and _plural(entity.term) == ranked_term.group(1):
            continue
        questions["kpi"] = StarterQuestion(
            "kpi", f"How many {_plural(entity.term)} are there?"
        )
        break

    return [questions[k] for k in KIND_ORDER if k in questions]


def fetch_starter_questions() -> list[StarterQuestion]:
    """Starter questions for the connected data; empty without a semantic layer."""
    attrs, graph, _ = _load()
    if not attrs:
        return []
    return build_starters(attrs, graph)


def as_payload(questions: list[StarterQuestion]) -> list[dict[str, Any]]:
    return [{"kind": q.kind, "text": q.text} for q in questions]
