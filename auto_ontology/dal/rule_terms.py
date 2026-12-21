# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Business-rule Terms: reads and writes.

A rule Term carries one business rule of a database as its description. It is
linked to the tables the rule is about by REPRESENTS, like any Term, and to the
existing ColumnAttributes it constrains by APPLIES_TO
(``term__column_attribute``). It owns no attributes, and ``term.rule_key``
tells it apart from the Terms that stand for their tables.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import case, delete, func, literal, select, update
from sqlalchemy.dialects.postgresql import aggregate_order_by, insert

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.semantic.constants import SEMANTIC_SOURCE


def rule_key_prefix(database_name: str) -> str:
    """The prefix every rule key of *database_name* starts with."""
    # Escape '%' first so a literal '%3A' cannot collide with an encoded ':'.
    escaped_name = database_name.replace("%", "%25").replace(":", "%3A")
    return f"{escaped_name}:"


def fetch_rule_catalog(database_name: str) -> list[dict[str, Any]]:
    """One row per column of *database_name*, for resolving a rule's names.

    Rows carry ``table_id``, ``schema_name``, ``table_name``,
    ``table_description``, ``column_name``, ``column_description`` and
    ``attribute_ids``: the column's semantic ColumnAttributes, empty when it
    has none.
    """
    attribute_ids = (
        select(
            func.coalesce(
                func.array_agg(
                    aggregate_order_by(
                        s.column__has_attribute.c.attribute_id,
                        s.column__has_attribute.c.attribute_id,
                    )
                ),
                literal([]),
            )
        )
        .select_from(
            s.column__has_attribute.join(
                s.column_attribute,
                s.column_attribute.c.id == s.column__has_attribute.c.attribute_id,
            )
        )
        .where(
            s.column__has_attribute.c.column_id == s.catalog_column.c.id,
            s.column_attribute.c.source == SEMANTIC_SOURCE,
        )
        .correlate(s.catalog_column)
        .scalar_subquery()
    )
    statement = (
        select(
            s.catalog_table.c.id.label("table_id"),
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_table.c.name.label("table_name"),
            s.catalog_table.c.description.label("table_description"),
            s.catalog_column.c.name.label("column_name"),
            s.catalog_column.c.description.label("column_description"),
            attribute_ids.label("attribute_ids"),
        )
        .select_from(
            s.catalog_table.join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
            .outerjoin(
                s.catalog_column, s.catalog_column.c.table_id == s.catalog_table.c.id
            )
        )
        .where(s.catalog_database.c.name == database_name)
        .order_by(
            s.catalog_schema.c.name,
            s.catalog_table.c.name,
            s.catalog_column.c.ordinal_position,
        )
    )
    return [dict(row) for row in store().query_read(statement)]


def fetch_rule_term_names(database_name: str) -> dict[str, str]:
    """``{rule_key: name}`` for every rule Term of *database_name*."""
    rows = store().query_read(
        select(s.term.c.rule_key, s.term.c.name).where(
            s.term.c.rule_key.startswith(
                rule_key_prefix(database_name), autoescape=True
            )
        )
    )
    return {row["rule_key"]: row["name"] for row in rows}


def _name_taken(name: str, term_id: str | None) -> bool:
    statement = select(s.term.c.id).where(
        s.term.c.name == name, s.term.c.source == SEMANTIC_SOURCE
    )
    if term_id is not None:
        statement = statement.where(s.term.c.id != term_id)
    return bool(store().query_read(statement.limit(1)))


def upsert_rule_term(
    *,
    rule_key: str,
    name: str,
    description: str,
    table_ids: list[str],
    attribute_ids: list[str],
) -> dict[str, str]:
    """Write the Term of one rule and replace its links.

    Matched on *rule_key*, so a recompile updates the rule's Term in place. The
    name is qualified with the rule key when another Term holds it. A certified
    name is kept. A certified description is kept together with its table and
    attribute links. Returns the stored ``{id, name, description}``.
    """
    candidates = [name, f"{name} ({rule_key})"]
    with write_transaction():
        existing = store().query_read(
            select(s.term.c.id, s.term.c.name, s.term.c.name_certified).where(
                s.term.c.rule_key == rule_key
            )
        )
        if existing:
            term_id = existing[0]["id"]
            persisted = existing[0]["name"]
            if not existing[0]["name_certified"] and persisted not in candidates:
                persisted = next(
                    (c for c in candidates if not _name_taken(c, term_id)), persisted
                )
            stored = store().query_write(
                update(s.term)
                .where(s.term.c.id == term_id)
                .values(
                    name=persisted,
                    description=case(
                        (s.term.c.description_certified, s.term.c.description),
                        else_=literal(description),
                    ),
                    generation_status="generated",
                    generation_note=None,
                )
                .returning(s.term.c.description, s.term.c.description_certified)
            )
            description = stored[0]["description"] or ""
            # Use the certification state from the update itself so the choice
            # to preserve the description and its scope cannot diverge.
            if stored[0]["description_certified"]:
                return {"id": term_id, "name": persisted, "description": description}
        else:
            term_id = None
            persisted = name
            for candidate in candidates:
                inserted = store().query_write(
                    insert(s.term)
                    .values(
                        name=candidate,
                        source=SEMANTIC_SOURCE,
                        description=description,
                        synonyms=[],
                        rule_key=rule_key,
                    )
                    .on_conflict_do_nothing(constraint="uq_term_name_source")
                    .returning(s.term.c.id)
                )
                if inserted:
                    term_id, persisted = inserted[0]["id"], candidate
                    break
            if term_id is None:
                raise RuntimeError(
                    f"Could not allocate a Term name for rule {rule_key}"
                )

        store().query_write(
            delete(s.table__term).where(s.table__term.c.term_id == term_id)
        )
        if table_ids:
            store().query_write(
                insert(s.table__term).values(
                    [
                        {"table_id": t, "term_id": term_id}
                        for t in sorted(set(table_ids))
                    ]
                )
            )
        store().query_write(
            delete(s.term__column_attribute).where(
                s.term__column_attribute.c.term_id == term_id
            )
        )
        if attribute_ids:
            store().query_write(
                insert(s.term__column_attribute).values(
                    [
                        {"term_id": term_id, "attribute_id": a}
                        for a in sorted(set(attribute_ids))
                    ]
                )
            )
    return {"id": term_id, "name": persisted, "description": description}


def delete_rule_terms(database_name: str, keep_keys: set[str]) -> list[str]:
    """Delete the rule Terms of *database_name* whose key is not in *keep_keys*.

    Returns the deleted Terms' ids, whose vectors the caller removes.
    """
    statement = delete(s.term).where(
        s.term.c.rule_key.startswith(rule_key_prefix(database_name), autoescape=True)
    )
    if keep_keys:
        statement = statement.where(s.term.c.rule_key.notin_(sorted(keep_keys)))
    return [row["id"] for row in store().query_write(statement.returning(s.term.c.id))]


def fetch_rule_terms_for_tables(table_ids: list[str]) -> list[dict[str, Any]]:
    """The rule Terms linked to any of *table_ids*, ordered by name.

    Rows carry ``id``, ``name``, ``description``, ``description_certified``,
    ``table_ids`` (those of *table_ids* the rule is linked to) and ``columns``:
    ``schema.table.column`` for every column whose attribute the rule applies
    to.
    """
    if not table_ids:
        return []
    terms = store().query_read(
        select(
            s.term.c.id,
            s.term.c.name,
            s.term.c.description,
            s.term.c.description_certified,
            func.array_agg(
                aggregate_order_by(s.table__term.c.table_id, s.table__term.c.table_id)
            ).label("table_ids"),
        )
        .select_from(s.term.join(s.table__term, s.table__term.c.term_id == s.term.c.id))
        .where(
            s.term.c.rule_key.isnot(None),
            s.table__term.c.table_id.in_(table_ids),
        )
        .group_by(s.term.c.id)
        .order_by(s.term.c.name, s.term.c.id)
    )
    if not terms:
        return []
    columns = store().query_read(
        select(
            s.term__column_attribute.c.term_id,
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_table.c.name.label("table_name"),
            s.catalog_column.c.name.label("column_name"),
        )
        .select_from(
            s.term__column_attribute.join(
                s.column__has_attribute,
                s.column__has_attribute.c.attribute_id
                == s.term__column_attribute.c.attribute_id,
            )
            .join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
            .join(s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id)
            .join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
        )
        .where(s.term__column_attribute.c.term_id.in_([t["id"] for t in terms]))
        .distinct()
        .order_by(
            s.term__column_attribute.c.term_id,
            s.catalog_schema.c.name,
            s.catalog_table.c.name,
            s.catalog_column.c.name,
        )
    )
    by_term: dict[str, list[str]] = {}
    for row in columns:
        qualified = ".".join(
            part
            for part in (row["schema_name"], row["table_name"], row["column_name"])
            if part
        )
        by_term.setdefault(row["term_id"], []).append(qualified)
    return [{**dict(t), "columns": by_term.get(t["id"], [])} for t in terms]
