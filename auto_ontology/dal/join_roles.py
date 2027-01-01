# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Parallel declared references between tables in one catalog database."""

from collections import defaultdict
from typing import Any

from sqlalchemy import and_, func, or_, select

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store


def parallel_references(
    database: str, table_ids: list[str], *, named_tables: set[str] | None = None
) -> list[dict[str, Any]]:
    """Return complete, small groups pointing to the same single-column primary key.

    A pair of tables with any reference to another target column is not this
    shape: never present the components of a composite join as alternatives.
    """
    if not database or not (table_ids or named_tables):
        return []
    src, dst = (s.catalog_column.alias(k) for k in ("role_source", "role_target"))
    left, right = (s.catalog_table.alias(k) for k in ("role_left", "role_right"))
    ls, rs = (
        s.catalog_schema.alias(k) for k in ("role_left_schema", "role_right_schema")
    )
    keys = s.column__foreign_key
    rows = store().query_read(
        select(
            left.c.id.label("src"),
            right.c.id.label("dst"),
            src.c.name.label("col"),
            dst.c.name.label("key"),
            right.c.pk,
            src.c.is_not_useful.label("hide_col"),
            dst.c.is_not_useful.label("hide_key"),
        )
        .select_from(
            keys.join(src, src.c.id == keys.c.source_column_id)
            .join(dst, dst.c.id == keys.c.target_column_id)
            .join(left, left.c.id == src.c.table_id)
            .join(right, right.c.id == dst.c.table_id)
            .join(ls, ls.c.id == left.c.schema_id)
            .join(rs, rs.c.id == right.c.schema_id)
            .join(s.catalog_database, s.catalog_database.c.id == ls.c.database_id)
        )
        .where(
            s.catalog_database.c.name == database,
            ls.c.database_id == rs.c.database_id,
            left.c.id != right.c.id,
            (
                and_(
                    func.lower(left.c.name).in_(named_tables),
                    func.lower(right.c.name).in_(named_tables),
                )
                if named_tables
                else or_(left.c.id.in_(table_ids), right.c.id.in_(table_ids))
            ),
        )
        .order_by(left.c.id, right.c.id, src.c.ordinal_position, src.c.id)
        .limit(257)
    )
    # Never mistake a truncated group for the complete set of alternatives.
    return _groups(rows) if len(rows) <= 256 else []


def _groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["src"], row["dst"]].append(row)
    return [
        dict(
            source=left,
            target=right,
            target_key=group[0]["key"],
            columns=[r["col"] for r in group],
        )
        for (left, right), group in pairs.items()
        if 2 <= len(group) <= 4
        and all(
            r["pk"] == [group[0]["key"]]
            and r["key"] == group[0]["key"]
            and not (r["hide_col"] or r["hide_key"])
            for r in group
        )
    ]
