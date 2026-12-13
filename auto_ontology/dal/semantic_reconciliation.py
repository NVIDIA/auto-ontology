# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Durable semantic refresh work and retirement of obsolete generated bindings."""

from typing import Any
from uuid import uuid4

from sqlalchemy import ColumnElement, any_, func, literal, or_, select, tuple_
from sqlalchemy.dialects.postgresql import ARRAY, insert

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import IN_QUERY_BATCH, store, write_transaction
from auto_ontology.dal.sql_fragments import has_semantic_fk_to_column
from auto_ontology.semantic.constants import (
    SEMANTIC_SOURCE,
    SQL_ATTR_SOURCE_BRIDGE,
    SQL_ATTR_SOURCE_SQL,
    SQL_ATTR_SOURCE_TABLE,
)

_work = s.semantic_table_refresh
_table = s.catalog_table
_schema = s.catalog_schema
_column = s.catalog_column
_term = s.term
_attr = s.column_attribute
_binding = s.column__has_attribute
_semantic_fk = s.column__semantic_fk
_physical_fk = s.column__foreign_key
_sql_attr = s.sql_attribute


def _disposable_generated_sql() -> tuple:
    return (
        _sql_attr.c.source.in_(
            (SQL_ATTR_SOURCE_TABLE, SQL_ATTR_SOURCE_SQL, SQL_ATTR_SOURCE_BRIDGE)
        ),
        ~_sql_attr.c.certified,
        _sql_attr.c.created_by.is_(None),
        _sql_attr.c.modified.is_(None),
        _sql_attr.c.owner_id.is_(None),
        _sql_attr.c.imported_id.is_(None),
        ~select(1)
        .where(s.sql_attribute_review.c.attribute_id == _sql_attr.c.id)
        .exists(),
        # A user can curate a generated metric by tagging it without editing
        # its definition. Cascading the delete would lose that curation.
        ~select(1)
        .where(
            s.tag_target.c.sql_attribute_id == _sql_attr.c.id,
            s.tag_target.c.rule_id.is_(None),
        )
        .exists(),
    )


def snapshot_generated_sql(database_name: str) -> list[dict[str, Any]]:
    """Capture dependencies before dropping columns/tables cascades their links."""
    owner = (
        s.sql_attribute__term.join(
            s.table__term, s.table__term.c.term_id == s.sql_attribute__term.c.term_id
        )
        .join(_table, _table.c.id == s.table__term.c.table_id)
        .join(_schema, _schema.c.id == _table.c.schema_id)
        .join(s.catalog_database, s.catalog_database.c.id == _schema.c.database_id)
    )
    owner_tables = (
        select(func.array_agg(s.table__term.c.table_id))
        .select_from(owner)
        .where(s.sql_attribute__term.c.attribute_id == _sql_attr.c.id)
        .scalar_subquery()
    )
    link = s.sql_attribute__sql
    return store().query_read(
        select(
            _sql_attr.c.id,
            _sql_attr.c.expression,
            owner_tables.label("owner_tables"),
            *[
                select(func.array_agg(edge.c[key]))
                .select_from(
                    link.join(edge, link.c.sql_query_id == edge.c.sql_query_id)
                )
                .where(link.c.attribute_id == _sql_attr.c.id)
                .scalar_subquery()
                .label(key + "s")
                for edge, key in (
                    (s.sql_query__table, "table_id"),
                    (s.sql_query__column, "column_id"),
                )
            ],
        ).where(
            *_disposable_generated_sql(),
            select(1)
            .select_from(owner)
            .where(
                s.sql_attribute__term.c.attribute_id == _sql_attr.c.id,
                s.catalog_database.c.name == database_name,
            )
            .exists(),
            ~select(1)
            .select_from(owner)
            .where(
                s.sql_attribute__term.c.attribute_id == _sql_attr.c.id,
                s.catalog_database.c.name != database_name,
            )
            .exists(),
        )
    )


def retire_generated_sql(candidates: list[dict[str, Any]]) -> list[str]:
    """Retire only unchanged, uncurated generated definitions from the baseline."""
    retired = []
    if not candidates:
        return retired
    with write_transaction():
        for offset in range(0, len(candidates), IN_QUERY_BATCH):
            unchanged = tuple_(_sql_attr.c.id, _sql_attr.c.expression).in_(
                [
                    (row["id"], row["expression"])
                    for row in candidates[offset : offset + IN_QUERY_BATCH]
                ]
            )
            # An insert into tag_target takes a foreign-key lock on the
            # attribute. Wait for it here, then recheck tags in a new
            # statement so a successful manual assignment cannot cascade away.
            store().query_read(
                select(_sql_attr.c.id)
                .where(unchanged)
                .order_by(_sql_attr.c.id)
                .with_for_update()
            )
            retired.extend(
                row["id"]
                for row in store().query_write(
                    _sql_attr.delete()
                    .where(unchanged, *_disposable_generated_sql())
                    .returning(_sql_attr.c.id)
                )
            )
    return retired


def snapshot_inferred_edges(database_name: str) -> list[dict[str, Any]]:
    """Read both physical endpoints of model-derived edges before cascades."""
    target = _column.alias("target")
    return store().query_read(
        select(
            _semantic_fk.c.column_id,
            _semantic_fk.c.attribute_id,
            _column.c.table_id.label("source_table_id"),
            target.c.id.label("target_column_id"),
            target.c.table_id.label("target_table_id"),
        )
        .select_from(
            _semantic_fk.join(_column, _column.c.id == _semantic_fk.c.column_id)
            .join(_table, _table.c.id == _column.c.table_id)
            .join(_schema, _schema.c.id == _table.c.schema_id)
            .join(s.catalog_database, s.catalog_database.c.id == _schema.c.database_id)
            .outerjoin(_binding, _binding.c.attribute_id == _semantic_fk.c.attribute_id)
            .outerjoin(target, target.c.id == _binding.c.column_id)
        )
        .where(
            _semantic_fk.c.method != "declared",
            s.catalog_database.c.name == database_name,
        )
    )


def retire_inferred_edges(edges: set[tuple[str, str]]) -> list[dict[str, Any]]:
    """Clear stale evidence so the normal resolver can revisit the columns."""
    pairs = sorted(edges)
    retired = []
    for offset in range(0, len(pairs), IN_QUERY_BATCH):
        retired.extend(
            store().query_write(
                _semantic_fk.delete()
                .where(
                    _semantic_fk.c.method != "declared",
                    tuple_(_semantic_fk.c.column_id, _semantic_fk.c.attribute_id).in_(
                        pairs[offset : offset + IN_QUERY_BATCH]
                    ),
                )
                .returning(_semantic_fk.c.column_id, _semantic_fk.c.attribute_id)
            )
        )
    return retired


def enqueue_semantic_refreshes(
    database_name: str, changes: list[dict[str, Any]]
) -> None:
    """Keep the latest catalog fingerprint and any unfinished cleanup."""
    for start in range(0, len(changes), IN_QUERY_BATCH):
        statement = insert(_work).values(
            [
                {
                    "stale_vector_ids": [],
                    **change,
                    "database_name": database_name,
                    "revision": uuid4().hex,
                }
                for change in changes[start : start + IN_QUERY_BATCH]
            ]
        )
        store().query_write(
            statement.on_conflict_do_update(
                index_elements=[_work.c.table_id],
                set_={
                    "revision": statement.excluded.revision,
                    "fingerprint": statement.excluded.fingerprint,
                    "previous_term_ids": statement.excluded.previous_term_ids,
                    "stale_vector_ids": _work.c.stale_vector_ids.op("||")(
                        statement.excluded.stale_vector_ids
                    ),
                },
            )
        )


def pending_semantic_refreshes(database_name: str) -> list[dict[str, Any]]:
    """Read jobs with the compiler's live table shape, if the table still exists."""
    return store().query_read(
        select(
            _work,
            _work.c.table_id.label("id"),
            _table.c.name,
            _table.c.description,
            _table.c.pk,
            _schema.c.name.label("schema_name"),
        )
        .select_from(
            _work.outerjoin(_table, _work.c.table_id == _table.c.id).outerjoin(
                _schema, _table.c.schema_id == _schema.c.id
            )
        )
        .where(_work.c.database_name == database_name)
    )


def pending_declared_fk_sources(
    reconciled_table_ids: frozenset[str], deferred_target_ids: set[str]
) -> set[str]:
    """Sources that would lose declared FK eligibility if acknowledged now.

    A plain attribute only blocks unlinked columns outside reconciliation.
    Keep that exception available for an unresolved declared FK while its
    target still has a retry; unbound source columns do not need it.
    """
    if not reconciled_table_ids or not deferred_target_ids:
        return set()
    target = _column.alias("deferred_target")
    table_id_type = ARRAY(_column.c.table_id.type)
    sources = any_(literal(sorted(reconciled_table_ids), table_id_type))
    targets = any_(literal(sorted(deferred_target_ids), table_id_type))
    statement = (
        select(_column.c.table_id)
        .select_from(
            _physical_fk.join(
                _column, _column.c.id == _physical_fk.c.source_column_id
            ).join(target, target.c.id == _physical_fk.c.target_column_id)
        )
        .where(
            _column.c.table_id == sources,
            target.c.table_id == targets,
            _column.c.id != target.c.id,
            ~_column.c.is_not_useful,
            select(1).where(_binding.c.column_id == _column.c.id).exists(),
            ~has_semantic_fk_to_column(_column.c.id, target.c.id),
        )
        .distinct()
    )
    return {row["table_id"] for row in store().query_read(statement)}


def sole_private_term_name(table_id: str) -> str | None:
    """Find an unambiguous existing identity for a single-Term recompilation."""
    owned = s.table__term
    other = owned.alias("other_owner")
    rows = store().query_read(
        select(_term.c.name)
        .select_from(owned.join(_term, owned.c.term_id == _term.c.id))
        .where(owned.c.table_id == table_id, _term.c.source == SEMANTIC_SOURCE)
        .where(
            ~select(1)
            .where(other.c.term_id == owned.c.term_id, other.c.table_id != table_id)
            .correlate(owned)
            .exists()
        )
        .limit(2)
    )
    return rows[0]["name"] if len(rows) == 1 else None


def _retire_stale_edges(table_id: str) -> None:
    source_on_table = (
        select(1)
        .where(_column.c.id == _semantic_fk.c.column_id, _column.c.table_id == table_id)
        .correlate(_semantic_fk)
        .exists()
    )
    target_on_table = (
        select(1)
        .where(_attr.c.id == _semantic_fk.c.attribute_id, _attr.c.table_id == table_id)
        .correlate(_semantic_fk)
        .exists()
    )
    still_declared = (
        select(1)
        .select_from(
            _physical_fk.join(
                _binding, _physical_fk.c.target_column_id == _binding.c.column_id
            )
        )
        .where(
            _physical_fk.c.source_column_id == _semantic_fk.c.column_id,
            _binding.c.attribute_id == _semantic_fk.c.attribute_id,
        )
        .correlate(_semantic_fk)
        .exists()
    )
    now_declared = (
        select(1)
        .where(_physical_fk.c.source_column_id == _semantic_fk.c.column_id)
        .correlate(_semantic_fk)
        .exists()
    )
    has_target = (
        select(1)
        .where(_binding.c.attribute_id == _semantic_fk.c.attribute_id)
        .correlate(_semantic_fk)
        .exists()
    )
    store().query_write(
        _semantic_fk.delete().where(
            _semantic_fk.c.method.is_not(None),
            or_(source_on_table, target_on_table),
            ~has_target
            | (
                or_(_semantic_fk.c.method == "declared", now_declared) & ~still_declared
            ),
        )
    )


def _retire_stale_attributes(table_id: str) -> set[str]:
    has_binding = (
        select(1).where(_binding.c.attribute_id == _attr.c.id).correlate(_attr).exists()
    )
    # The compiler no longer maps source columns of declared FKs to a plain
    # ColumnAttribute. Keep an attribute if any other column still needs it.
    column_has_fk = (
        select(1)
        .where(_physical_fk.c.source_column_id == _column.c.id)
        .correlate(_column)
        .exists()
    )
    still_plain = (
        select(1)
        .select_from(_binding.join(_column, _column.c.id == _binding.c.column_id))
        .where(
            _binding.c.attribute_id == _attr.c.id,
            or_(_column.c.table_id != table_id, ~column_has_fk),
        )
        .correlate(_attr)
        .exists()
    )
    owned = (_attr.c.table_id == table_id, _attr.c.source == SEMANTIC_SOURCE)
    # Reviewed and manually edited/imported objects are still historical
    # semantic metadata. Detach their stale vector only if unbound.
    ids = {
        row["id"]
        for row in store().query_read(select(_attr.c.id).where(*owned, ~has_binding))
    }
    return ids | _delete_disposable_generated_columns(*owned, ~still_plain)


def _disposable_generated_columns() -> tuple:
    return (
        ~_attr.c.certified,
        _attr.c.modified.is_(None),
        _attr.c.imported_id.is_(None),
        ~select(1)
        .where(s.column_attribute_review.c.attribute_id == _attr.c.id)
        .correlate(_attr)
        .exists(),
        ~select(1)
        .where(s.tag_target.c.column_attribute_id == _attr.c.id)
        .correlate(_attr)
        .exists(),
        ~select(1)
        .where(
            _semantic_fk.c.attribute_id == _attr.c.id,
            _semantic_fk.c.method.is_(None),
        )
        .correlate(_attr)
        .exists(),
    )


def _delete_disposable_generated_columns(*candidates: ColumnElement[bool]) -> set[str]:
    # Inside the caller's transaction, wait for any foreign-key lock taken
    # by a concurrent tag assignment. Recheck curation in a new statement
    # after that assignment has committed, before a DELETE can cascade.
    store().query_read(
        select(_attr.c.id).where(*candidates).order_by(_attr.c.id).with_for_update()
    )
    return {
        row["id"]
        for row in store().query_write(
            _attr.delete()
            .where(*candidates, *_disposable_generated_columns())
            .returning(_attr.c.id)
        )
    }


def retire_superseded_table_bindings(
    table_id: str, term_ids: set[str], attribute_ids: set[str]
) -> list[str]:
    """Retire old generated mappings once their replacements are written.

    Called with the replacement writes in one transaction; persist vector
    cleanup with the graph in case the subsequent vector write is interrupted.
    """
    other_binding = (
        select(1)
        .select_from(_binding.join(_column, _column.c.id == _binding.c.column_id))
        .where(
            _binding.c.attribute_id == _attr.c.id,
            or_(
                _column.c.table_id != table_id, _column.c.name != _attr.c.source_column
            ),
        )
        .correlate(_attr)
        .exists()
    )
    removed = _delete_disposable_generated_columns(
        _attr.c.table_id == table_id,
        _attr.c.source == SEMANTIC_SOURCE,
        ~_attr.c.id.in_(sorted(attribute_ids)),
        ~other_binding,
    )
    owned = s.table__term
    other_owner = owned.alias("other_owner")
    unused_terms = (
        select(_term.c.id)
        .where(
            _term.c.source == SEMANTIC_SOURCE,
            ~_term.c.id.in_(sorted(term_ids)),
            select(1)
            .where(owned.c.term_id == _term.c.id, owned.c.table_id == table_id)
            .correlate(_term)
            .exists(),
            ~select(1)
            .where(
                other_owner.c.term_id == _term.c.id,
                other_owner.c.table_id != table_id,
            )
            .correlate(_term)
            .exists(),
        )
        .correlate(None)
    )
    store().query_read(unused_terms.order_by(_term.c.id).with_for_update())
    detached = store().query_write(
        owned.delete()
        .where(
            owned.c.table_id == table_id,
            owned.c.term_id.in_(unused_terms.where(*_disposable_generated_terms())),
        )
        .returning(owned.c.term_id)
    )
    removed.update(_retire_orphan_terms([row["term_id"] for row in detached]))
    stale = sorted(removed)
    if removed:
        store().query_write(
            _work.update()
            .where(_work.c.table_id == table_id)
            .values(stale_vector_ids=_work.c.stale_vector_ids.op("||")(stale))
        )
    return stale


def _disposable_generated_terms() -> tuple:
    return (
        ~_term.c.name_certified,
        ~_term.c.description_certified,
        _term.c.modified.is_(None),
        _term.c.imported_id.is_(None),
        _term.c.owner_id.is_(None),
        ~select(1)
        .where(s.column_attribute__term.c.term_id == _term.c.id)
        .correlate(_term)
        .exists(),
        ~select(1)
        .where(s.sql_attribute__term.c.term_id == _term.c.id)
        .correlate(_term)
        .exists(),
        ~select(1)
        .where(s.tag_target.c.term_id == _term.c.id)
        .correlate(_term)
        .exists(),
    )


def _retire_orphan_terms(term_ids: list[str]) -> set[str]:
    if not term_ids:
        return set()
    no_bindings = (
        ~select(1)
        .where(s.table__term.c.term_id == _term.c.id)
        .correlate(_term)
        .exists()
    )
    generated = (
        _term.c.id.in_(term_ids),
        _term.c.source == SEMANTIC_SOURCE,
    )
    # Wait for any concurrent tag or table binding to commit before deciding
    # which Terms are now orphans and which of those orphans can be deleted.
    store().query_read(
        select(_term.c.id).where(*generated).order_by(_term.c.id).with_for_update()
    )
    ids = {
        row["id"]
        for row in store().query_read(select(_term.c.id).where(*generated, no_bindings))
    }
    if ids:
        store().query_write(
            _term.delete().where(
                _term.c.id.in_(sorted(ids)), no_bindings, *_disposable_generated_terms()
            )
        )
    return ids


def prepare_semantic_refresh(job: dict[str, Any]) -> list[str]:
    """Retire invalid generated rows and durably record their vector IDs."""
    table_id = job["table_id"]
    with write_transaction():
        _retire_stale_edges(table_id)
        stale = _retire_stale_attributes(table_id)
        if job["name"] is None:
            stale.update(_retire_orphan_terms(job["previous_term_ids"]))
        stale.update(job["stale_vector_ids"])
        store().query_write(
            _work.update()
            .where(_work.c.table_id == table_id, _work.c.revision == job["revision"])
            .values(stale_vector_ids=sorted(stale))
        )
    return sorted(stale)


def complete_semantic_refreshes(jobs: list[dict[str, Any]]) -> None:
    """Acknowledge only the revisions processed by a successful compiler pass."""
    with write_transaction():
        for start in range(0, len(jobs), IN_QUERY_BATCH):
            store().query_write(
                _work.delete().where(
                    tuple_(_work.c.table_id, _work.c.revision).in_(
                        [
                            (job["table_id"], job["revision"])
                            for job in jobs[start : start + IN_QUERY_BATCH]
                        ]
                    )
                )
            )
