# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Construct one unambiguous additive chat follow-up from current catalog facts.

Recognize a completed, unfiltered one-table grouped SUM followed by an
explicit request to retain its totals and append an unfiltered detail count.
Never execute a stored statement or reuse old result rows.
"""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")
_WORD = r"[A-Za-z][A-Za-z_0-9-]*"
_REQUEST = re.compile(
    r"\s*(?:please\s+)?(?:keep|retain|preserve)\s+"
    r"(?:those|these|(?:the\s+)?(?:same|previous|original|existing))\s+"
    rf"(?P<label>(?:{_WORD}\s+){{0,3}})(?:totals?|sums?)\s+(?:and\s+)?(?:add|append)\s+"
    r"(?:(?:a|one)\s+(?:third|new|additional)\s+column\s*[:,]\s*)?"
    rf"(?:(?:the|a)\s+)?(?:number|count)\s+of\s+(?:all\s+)?(?P<detail>{_WORD}(?:\s+{_WORD}){{0,3}}?)"
    rf"(?:\s+for\s+each\s+(?P<grain>{_WORD}(?:\s+{_WORD})?))?\s*[.!]?\s*"
    r"(?:(?:show|use|return)\s+(?:zero|0)\s+when\s+there\s+are\s+none[.!]?)?\s*",
    re.I,
)


def previous_sum(
    question: str, history: list[dict], database: str | None, dialect: str | None
) -> dict[str, str] | None:
    request = _REQUEST.fullmatch(question)
    if (
        not request
        or not database
        or dialect not in ("sqlite", "postgres")
        or not history
    ):
        return None
    last = history[-1]
    sql = (last.get("sql_code") or "").strip()
    if not sql or len(sql) >= 6000 or last.get("target_db") != database:
        return None
    try:
        statements = sqlglot.parse(sql, read=dialect)
    except sqlglot.errors.SqlglotError:
        return None
    if (
        len(statements) != 1
        or not isinstance(q := statements[0], exp.Select)
        or len(q.expressions) != 2
        or any(
            v
            for k, v in q.args.items()
            if k not in {"expressions", "from_", "group", "order"}
        )
    ):
        return None
    source = q.args.get("from_")
    t = source.this if source else None
    if (
        not isinstance(t, exp.Table)
        or not isinstance(t.this, exp.Identifier)
        or any(v for k, v in t.args.items() if k not in {"this", "db", "alias"})
        or t.alias_column_names
        or not _NAME.fullmatch(t.name)
    ):
        return None
    schema = t.db or ("main" if dialect == "sqlite" else "")
    if not _NAME.fullmatch(schema):
        return None
    g, s = (p.unalias() for p in q.expressions)
    if (
        not isinstance(g, exp.Column)
        or not isinstance(s, exp.Sum)
        or not isinstance(s.this, exp.Column)
    ):
        return None
    if any(
        c.db
        or c.catalog
        or not _NAME.fullmatch(c.name)
        or (c.table and c.table != t.alias_or_name)
        for c in (g, s.this)
    ):
        return None
    group = q.args.get("group")
    if (
        not group
        or len(group.expressions) != 1
        or any(v for k, v in group.args.items() if k != "expressions")
    ):
        return None
    by = group.expressions[0]
    if not (
        (
            isinstance(by, exp.Column)
            and by.name == g.name
            and not by.db
            and (not by.table or by.table == t.alias_or_name)
        )
        or (isinstance(by, exp.Literal) and by.is_int and by.this == "1")
    ):
        return None
    names = [q.expressions[0].alias or g.name, q.expressions[1].alias or "total"]
    if (
        not all(_NAME.fullmatch(n) for n in names)
        or len({n.casefold() for n in names}) != 2
    ):
        return None
    order = []
    for item in q.args["order"].expressions if q.args.get("order") else ():
        x = item.this
        if isinstance(x, exp.Literal) and x.is_int and x.this in ("1", "2"):
            pos = x.this
        elif (
            isinstance(x, exp.Column)
            and not x.db
            and (not x.table or x.table == t.alias_or_name)
        ):
            choices = {
                str(i + 1) for i, n in enumerate(names) if not x.table and x.name == n
            }
            if x.name == g.name:
                choices.add("1")
            if len(choices) != 1:
                return None
            pos = choices.pop()
        else:
            return None
        ordered = item.copy()
        ordered.set("this", exp.Literal.number(pos))
        order.append(ordered.sql(dialect=dialect))
    return dict(
        database=database,
        schema=schema,
        table=t.name,
        group=g.name,
        measure=s.this.name,
        group_alias=names[0],
        sum_alias=names[1],
        order=",".join(order),
        detail_phrase=request["detail"].casefold(),
        grain=(request["grain"] or "").casefold(),
        label=request["label"].strip().casefold(),
    )


def count_extension(
    b: dict[str, str], parent: dict, child: dict, edges: list[dict], dialect: str
) -> str | None:
    """Group amounts and detail counts independently, then align their groups."""
    if not b or dialect not in ("sqlite", "postgres") or not edges:
        return None
    if (
        parent.get("database_name") != b["database"]
        or child.get("database_name") != b["database"]
        or parent.get("schema_name") != b["schema"]
        or parent.get("name") != b["table"]
    ):
        return None
    par, det = parent["name"], child["name"]

    def tokens(n: str) -> str:
        return " ".join(n.casefold().replace("_", " ").split())

    phrase = tokens(b["detail_phrase"])
    pt = tokens(par)
    ct = tokens(det)
    if phrase not in {ct, pt + " " + ct, pt.removesuffix("s") + " " + ct}:
        return None
    visible = {c["name"]: c for c in parent["columns"] if not c.get("is_not_useful")}
    child_cols = {c["name"] for c in child["columns"] if not c.get("is_not_useful")}
    group = b["group"]
    measure = b["measure"]
    if group not in visible or measure not in visible:
        return None

    def words(*ss: str) -> set[str]:
        return {word for s in ss for word in re.findall("[a-z0-9]+", s.casefold())}

    if not words(b["grain"]) <= words(
        group, b["group_alias"], visible[group].get("description") or ""
    ) or not words(b["label"]) <= words(
        group,
        b["group_alias"],
        measure,
        b["sum_alias"],
        par,
        visible[measure].get("description") or "",
    ):
        return None
    pk = parent.get("pk") or []
    pairs = [(r["fk"], r["pk"]) for r in edges]
    if (
        not pk
        or len(pk) != len(pairs)
        or set(pk) != {p for _, p in pairs}
        or any(f not in child_cols or p not in visible for f, p in pairs)
        or len({f for f, _ in pairs}) != len(pairs)
    ):
        return None
    if len(pk) > 1:
        composites = [
            c
            for c in child.get("composite_fks") or []
            if c["referenced_table_id"] == parent["id"]
            and not any(p["shared"] for p in c["pairs"])
            and {(p["source_column"], p["target_column"]) for p in c["pairs"]}
            == set(pairs)
        ]
        if len(composites) != 1:
            return None

    def ident(name: str) -> str:
        return exp.to_identifier(name, quoted=True).sql(dialect=dialect)

    src = f"{ident(parent['schema_name'])}.{ident(par)}"
    detail = f"{ident(child['schema_name'])}.{ident(det)}"
    added = "detail_count"
    while added.casefold() in {b["group_alias"].casefold(), b["sum_alias"].casefold()}:
        added += "x"
    on = " AND ".join(f"p.{ident(p)} = d.{ident(f)}" for f, p in pairs)
    if b["order"] and not all(
        re.fullmatch(r"[12](?: (?:ASC|DESC))?(?: NULLS (?:FIRST|LAST))?", term)
        for term in b["order"].split(",")
    ):
        return None
    order = " ORDER BY " + b["order"] if b["order"] else ""
    null_safe = "IS" if dialect == "sqlite" else "IS NOT DISTINCT FROM"
    # The amount never sees the detail join. Both independently grouped sides
    # have at most one row per group; a NULL group must still match itself.
    return (
        f"SELECT totals.g AS {ident(b['group_alias'])}, totals.amount AS {ident(b['sum_alias'])}, COALESCE(counts.n,0) AS {ident(added)} "
        f"FROM (SELECT p.{ident(group)} AS g, SUM(p.{ident(measure)}) AS amount FROM {src} AS p GROUP BY p.{ident(group)}) AS totals "
        f"LEFT JOIN (SELECT p.{ident(group)} AS g, COUNT(*) AS n FROM {src} AS p JOIN {detail} AS d ON {on} GROUP BY p.{ident(group)}) AS counts "
        f"ON totals.g {null_safe} counts.g" + order
    )
