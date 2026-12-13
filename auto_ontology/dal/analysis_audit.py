# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordering, owner filtering and audit stamps shared by both analysis kinds.

``custom_analysis`` and ``pql_analysis`` carry the same five columns —
``owner_id``, ``created``, ``modified``, ``created_by``, ``modified_by`` — and
the Analyses page sorts and filters on them the same way, so the two DALs share
this instead of each growing its own copy.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import ARRAY, Table, Text, cast, func, literal, select, update

from auto_ontology.dal.session import store

#: What a list can be ordered by. ``modified`` falls back to ``created`` for an
#: analysis nobody has edited, so a fresh one is not sorted as if it were never
#: touched.
ANALYSIS_SORTS = ("name", "created", "modified", "created_by")


def audit_columns(table: Table) -> list:
    """The columns a list read adds to ``{id, name, description, ...}``."""
    return [
        table.c.owner_id,
        table.c.created,
        table.c.modified,
        table.c.created_by,
        table.c.modified_by,
    ]


def owner_matching(table: Table, owner_ids: list[str] | None) -> list:
    """The WHERE keeping analyses owned by any of *owner_ids*; none when empty."""
    return [table.c.owner_id.in_(list(owner_ids))] if owner_ids else []


def analysis_order(
    table: Table,
    sort_by: str,
    descending: bool,
    creator_order: list[str] | None = None,
) -> list:
    """The ORDER BY for *sort_by*.

    Dates put analyses without one last in either direction. Every order ends on
    name then id, so a page boundary can neither repeat a row nor skip one.

    ``created_by`` orders by where the creator's id sits in *creator_order*. The
    store holds ids and the people's names live with the accounts, so the caller
    sends the ids already ordered by name. An analysis with no creator, or one
    the list does not name, comes last either way. Without a list it falls back
    to the id itself, which groups an account's analyses but is not alphabetical.
    """
    if sort_by not in ANALYSIS_SORTS:
        raise ValueError(f"unknown analysis sort {sort_by!r}")
    tie_break = [func.lower(table.c.name), table.c.id]
    if sort_by == "name":
        key = func.lower(table.c.name)
        return [key.desc() if descending else key.asc(), table.c.id]
    if sort_by == "created_by":
        key = (
            func.array_position(
                cast(literal(list(creator_order)), ARRAY(Text)), table.c.created_by
            )
            if creator_order
            else table.c.created_by
        )
    elif sort_by == "modified":
        key = func.coalesce(table.c.modified, table.c.created)
    else:
        key = table.c.created
    return [
        key.desc().nulls_last() if descending else key.asc().nulls_last(),
        *tie_break,
    ]


def record_created(table: Table, analysis_id: str, created_by: str | None) -> None:
    """Stamp a new analysis with its creator, who also owns it.

    ``created`` is the column's own default. A request with no identity leaves
    both null, which the page reads as unassigned.
    """
    if created_by is None:
        return
    store().query_write(
        update(table)
        .where(table.c.id == analysis_id)
        .values(owner_id=created_by, created_by=created_by)
    )


def record_edited(table: Table, analysis_id: str, modified_by: str | None) -> None:
    """Stamp an analysis a person just saved."""
    store().query_write(
        update(table)
        .where(table.c.id == analysis_id)
        .values(modified=func.now(), modified_by=modified_by)
    )


def fetch_audit(table: Table, analysis_id: str) -> dict[str, Any]:
    """The audit columns of one analysis, for the row a write answers with."""
    rows = store().query_read(
        select(*audit_columns(table)).where(table.c.id == analysis_id).limit(1)
    )
    return dict(rows[0]) if rows else {}
