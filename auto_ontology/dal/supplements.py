# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supplements and what the semantic compile's digest makes of them.

A Supplement is a row of Prisma's ``frontend.prompts``, written on the Semantic
Input page. The digest (``auto_ontology.semantic.supplements``) reads the ones
a database has not digested yet, records each database's digest in the row's
``digests`` map, and stores the definitions it finds as ``supplement_note``
rows; nothing here decides what a Supplement means.

A Supplement whose ``database`` is set is about that database alone: no other
database digests it, and what it left in another one is removed as if it had
been deleted. One without ``database`` is about every database.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Text,
    cast,
    column,
    delete,
    false,
    func,
    insert,
    literal,
    not_,
    or_,
    select,
    table,
    update,
)
from sqlalchemy import Select
from sqlalchemy.dialects.postgresql import JSONB, aggregate_order_by
from sqlalchemy.exc import ProgrammingError

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.infra.postgres import FRONTEND_SCHEMA
from auto_ontology.semantic.constants import SEMANTIC_SOURCE

logger = logging.getLogger(__name__)

_PROMPTS = table(
    "prompts",
    column("id"),
    column("content", Text),
    column("digests", JSONB),
    column("database", Text),
    schema=FRONTEND_SCHEMA,
)

_COLUMNS = table(
    "columns",
    column("table_schema"),
    column("table_name"),
    column("column_name"),
    schema="information_schema",
)


def _prompts_has_column(name: str) -> bool:
    """Whether the frontend has created ``prompts`` with column *name*.

    Checked before a query names it: inside a transaction a failed query
    aborts it.
    """
    rows = store().query_read(
        select(func.count().label("n")).where(
            _COLUMNS.c.table_schema == FRONTEND_SCHEMA,
            _COLUMNS.c.table_name == "prompts",
            _COLUMNS.c.column_name == name,
        )
    )
    return bool(rows[0]["n"])


def fetch_undigested_supplements(database_name: str) -> list[dict[str, Any]]:
    """The Supplements *database_name* has not digested in their current text, oldest first.

    Rows carry ``id``, ``content`` and ``previous``: the ``digests`` entry for
    *database_name* — what a failed digest of this text left, or ``None``.
    Blank ones are left out, and so are those whose entry has
    ``digested_at`` and those scoped to another database. An instance whose
    frontend has not created the table or its ``digests`` column yet has
    nothing to digest.
    """
    digested = func.coalesce(
        _PROMPTS.c.digests[database_name].has_key("digested_at"), false()
    )
    conditions = [
        not_(digested),
        func.trim(func.coalesce(_PROMPTS.c.content, "")) != "",
    ]
    try:
        if _prompts_has_column("database"):
            conditions.append(
                or_(
                    _PROMPTS.c.database.is_(None),
                    _PROMPTS.c.database == database_name,
                )
            )
        return store().query_read(
            select(
                cast(_PROMPTS.c.id, Text).label("id"),
                _PROMPTS.c.content,
                _PROMPTS.c.digests[database_name].label("previous"),
            )
            .where(*conditions)
            .order_by(_PROMPTS.c.id)
        )
    except ProgrammingError:
        logger.warning(
            "Supplements unavailable (%s.prompts or its digests column missing); "
            "nothing to digest",
            FRONTEND_SCHEMA,
        )
        return []


def fetch_digested_supplements_with_missing_tables(
    database_name: str,
) -> list[dict[str, Any]]:
    """The Supplements *database_name* digested whose digest named tables it lacked.

    Rows carry ``id`` and ``missing_tables``, the names as the Supplement
    gave them (``result.missing_tables`` of the digest).
    """
    entry = _PROMPTS.c.digests[database_name]
    missing = entry["result"]["missing_tables"]
    try:
        return store().query_read(
            select(
                cast(_PROMPTS.c.id, Text).label("id"),
                missing.label("missing_tables"),
            )
            .where(
                func.coalesce(entry.has_key("digested_at"), false()),
                missing.is_not(None),
                missing != cast(literal("[]"), JSONB),
            )
            .order_by(_PROMPTS.c.id)
        )
    except ProgrammingError:
        return []


def clear_supplement_digest(prompt_id: str, database_name: str) -> bool:
    """Forget that *database_name* digested the Supplement, so the next digest takes it again."""
    entry = _PROMPTS.c.digests[database_name]
    rows = store().query_write(
        update(_PROMPTS)
        .where(
            cast(_PROMPTS.c.id, Text) == prompt_id,
            func.coalesce(entry.has_key("digested_at"), false()),
        )
        .values(
            digests=_PROMPTS.c.digests.op("-", return_type=JSONB)(
                literal(database_name, Text)
            )
        )
        .returning(_PROMPTS.c.id)
    )
    return bool(rows)


def clear_supplement_digests(database_name: str | None = None) -> int:
    """Forget what *database_name* digested, or every database when ``None``.

    A semantic reset deletes what the digests wrote; without their entries
    the next compile digests every Supplement again. Returns how many
    Supplements had an entry cleared.
    """
    if not _prompts_has_column("digests"):
        return 0
    if database_name is None:
        cleared = _PROMPTS.c.digests != cast(literal("{}"), JSONB)
        emptied = cast(literal("{}"), JSONB)
    else:
        cleared = _PROMPTS.c.digests.has_key(database_name)
        emptied = _PROMPTS.c.digests.op("-", return_type=JSONB)(
            literal(database_name, Text)
        )
    rows = store().query_write(
        update(_PROMPTS).where(cleared).values(digests=emptied).returning(_PROMPTS.c.id)
    )
    return len(rows)


def _record_digest(
    prompt_id: str, database_name: str, content: str, entry: dict[str, Any]
) -> bool:
    """Set ``digests[database_name]`` to *entry* while the text is still *content*."""
    rows = store().query_write(
        update(_PROMPTS)
        .where(
            cast(_PROMPTS.c.id, Text) == prompt_id,
            _PROMPTS.c.content == content,
        )
        .values(
            digests=func.coalesce(_PROMPTS.c.digests, cast(literal("{}"), JSONB)).op(
                "||", return_type=JSONB
            )(
                func.jsonb_build_object(
                    literal(database_name, Text),
                    cast(literal(json.dumps(entry, default=str)), JSONB),
                )
            )
        )
        .returning(_PROMPTS.c.id)
    )
    if not rows:
        logger.info(
            "Supplements: %s changed or was deleted during the digest; not recorded",
            prompt_id,
        )
    return bool(rows)


def mark_supplement_digested(
    prompt_id: str, database_name: str, content: str, result: dict[str, Any]
) -> bool:
    """Record that *database_name* digested the Supplement's *content*, and what it became.

    ``False``, recording nothing, when the Supplement's text is no longer
    *content* — edited during the digest — or it is gone.
    """
    return _record_digest(
        prompt_id,
        database_name,
        content,
        {"digested_at": datetime.now(timezone.utc).isoformat(), "result": result},
    )


def mark_supplement_failed(
    prompt_id: str,
    database_name: str,
    content: str,
    error: str,
    pending: dict[str, Any] | None = None,
) -> bool:
    """Record why *database_name*'s digest of *content* failed; the next compile retries it.

    *pending* is what the retry resumes from — the classification and what
    was already written — so it neither asks the model again nor writes
    twice. ``False``, recording nothing, when the text is no longer *content*.
    """
    entry: dict[str, Any] = {
        "failed_at": datetime.now(timezone.utc).isoformat(),
        "error": error,
    }
    if pending is not None:
        entry["pending"] = pending
    return _record_digest(prompt_id, database_name, content, entry)


def _live_prompts(prompt_ids: Iterable[str]) -> dict[str, str | None]:
    """Those of *prompt_ids* that still name a Supplement, each with the database it is scoped to.

    A blank one is as good as deleted; ``None`` scopes one to every database.
    """
    ids = list(prompt_ids)
    if not ids:
        return {}
    exists = store().query_read(
        select(func.to_regclass(f"{FRONTEND_SCHEMA}.prompts").is_not(None).label("ok"))
    )
    if not exists[0]["ok"]:
        return {}
    scope = (
        _PROMPTS.c.database if _prompts_has_column("database") else literal(None, Text)
    )
    rows = store().query_read(
        select(cast(_PROMPTS.c.id, Text).label("id"), scope.label("database")).where(
            cast(_PROMPTS.c.id, Text).in_(ids),
            func.trim(func.coalesce(_PROMPTS.c.content, "")) != "",
        )
    )
    return {row["id"]: row["database"] for row in rows}


def _orphaned(live: dict[str, str | None], prompt_id: str, database_name: str) -> bool:
    """Whether what *prompt_id* left in *database_name* no longer has a Supplement to say it."""
    if prompt_id not in live:
        return True
    scope = live[prompt_id]
    return scope is not None and scope != database_name


def delete_orphan_supplement_notes() -> list[str]:
    """Delete the notes of Supplements deleted or scoped to another database.

    Returns their table ids, one per note.
    """
    note = s.supplement_note
    rows = store().query_read(
        select(
            note.c.id, note.c.prompt_id, s.catalog_database.c.name.label("database")
        ).select_from(
            note.join(s.catalog_table, s.catalog_table.c.id == note.c.table_id)
            .join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
    )
    live = _live_prompts({row["prompt_id"] for row in rows})
    gone = [
        row["id"] for row in rows if _orphaned(live, row["prompt_id"], row["database"])
    ]
    if not gone:
        return []
    deleted = store().query_write(
        delete(note).where(note.c.id.in_(gone)).returning(note.c.table_id)
    )
    return [row["table_id"] for row in deleted]


def link_supplement_sql_attribute(
    prompt_id: str, database_name: str, attribute_id: str
) -> None:
    """Record that the Supplement's digest for *database_name* wrote the SqlAttribute."""
    store().query_write(
        insert(s.supplement_sql_attribute).values(
            prompt_id=prompt_id, database_name=database_name, attribute_id=attribute_id
        )
    )


def _curated_sql_attributes() -> Select:
    """Ids of the SqlAttributes a person certified or edited."""
    attr = s.sql_attribute
    return select(attr.c.id).where(
        or_(attr.c.certified.is_(True), attr.c.modified.is_not(None))
    )


def unlink_curated_supplement_sql_attributes() -> int:
    """Release the SqlAttributes a person certified or edited from their Supplements.

    No digest deletes them after that: a curated attribute outlives a change
    to, or the deletion of, the text it was drafted from. Returns how many.
    """
    link = s.supplement_sql_attribute
    rows = store().query_write(
        delete(link)
        .where(link.c.attribute_id.in_(_curated_sql_attributes()))
        .returning(link.c.attribute_id)
    )
    return len(rows)


def lock_uncurated_sql_attribute(attribute_id: str) -> bool:
    """Lock the SqlAttribute for the transaction, unless a person certified or edited it.

    ``False`` when it is curated or gone. Held, the lock keeps a person from
    curating it before the transaction deletes it.
    """
    attr = s.sql_attribute
    return bool(
        store().query_write(
            select(attr.c.id)
            .where(
                attr.c.id == attribute_id,
                attr.c.certified.is_not(True),
                attr.c.modified.is_(None),
            )
            .with_for_update()
        )
    )


def fetch_supplement_sql_attributes(prompt_id: str, database_name: str) -> list[str]:
    """Ids of the uncurated SqlAttributes the Supplement's digests for *database_name* wrote."""
    link = s.supplement_sql_attribute
    return [
        row["attribute_id"]
        for row in store().query_read(
            select(link.c.attribute_id).where(
                link.c.prompt_id == prompt_id,
                link.c.database_name == database_name,
                link.c.attribute_id.not_in(_curated_sql_attributes()),
            )
        )
    ]


def fetch_orphan_supplement_sql_attributes() -> list[str]:
    """Ids of the uncurated SqlAttributes of Supplements deleted or scoped to another database."""
    link = s.supplement_sql_attribute
    rows = store().query_read(
        select(link.c.prompt_id, link.c.database_name, link.c.attribute_id).where(
            link.c.attribute_id.not_in(_curated_sql_attributes())
        )
    )
    live = _live_prompts({row["prompt_id"] for row in rows})
    return [
        row["attribute_id"]
        for row in rows
        if _orphaned(live, row["prompt_id"], row["database_name"])
    ]


def fetch_supplement_catalog(database_name: str) -> list[dict[str, Any]]:
    """One row per column of *database_name*, for resolving a Supplement's names.

    Rows carry ``table_id``, ``schema_name``, ``table_name``,
    ``table_description``, ``column_id``, ``column_name``,
    ``column_description`` and ``attribute_ids``: the column's semantic
    ColumnAttributes, empty when it has none. A table with no columns has one
    row with the column fields null.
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
    return store().query_read(
        select(
            s.catalog_table.c.id.label("table_id"),
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_table.c.name.label("table_name"),
            s.catalog_table.c.description.label("table_description"),
            s.catalog_column.c.id.label("column_id"),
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


def fetch_table_terms(table_ids: Iterable[str]) -> list[dict[str, Any]]:
    """The semantic Terms of *table_ids*.

    Rows carry ``table_id``, ``term_id``, ``term_name``, ``term_description``,
    ``description_certified`` and ``edited`` (a person saved the Term).
    """
    ids = list(table_ids)
    if not ids:
        return []
    return store().query_read(
        select(
            s.table__term.c.table_id,
            s.term.c.id.label("term_id"),
            s.term.c.name.label("term_name"),
            s.term.c.description.label("term_description"),
            s.term.c.description_certified,
            s.term.c.modified.is_not(None).label("edited"),
        )
        .join(s.term, s.term.c.id == s.table__term.c.term_id)
        .where(
            s.table__term.c.table_id.in_(ids),
            s.term.c.source == SEMANTIC_SOURCE,
        )
        .order_by(s.table__term.c.table_id, s.term.c.name)
    )


def fetch_attribute_terms(attribute_ids: Iterable[str]) -> dict[str, str]:
    """``{attribute_id: term_id}`` for those of *attribute_ids* linked to a Term."""
    ids = list(attribute_ids)
    if not ids:
        return {}
    rows = store().query_read(
        select(
            s.column_attribute__term.c.attribute_id,
            s.column_attribute__term.c.term_id,
        ).where(s.column_attribute__term.c.attribute_id.in_(ids))
    )
    return {row["attribute_id"]: row["term_id"] for row in rows}


def replace_supplement_notes(
    prompt_id: str,
    table_ids: Iterable[str],
    notes: list[dict[str, Any]],
    content: str | None = None,
) -> set[str]:
    """Replace a Supplement's notes on *table_ids* with *notes*.

    *table_ids* are the tables of the database being compiled, so a digest
    for one database leaves the Supplement's notes on another alone. Each note
    carries ``table_id``, ``column_id`` (``None`` for a table note) and
    ``text``. With *content*, the notes are replaced only while the
    Supplement's text is still *content*, checked under a lock on it, so a
    digest of an older text never overwrites a newer one's. Returns the ids
    of the tables whose notes were deleted or written.
    """
    ids = list(table_ids)
    touched: set[str] = set()
    with write_transaction():
        if content is not None and not store().query_write(
            select(_PROMPTS.c.id)
            .where(
                cast(_PROMPTS.c.id, Text) == prompt_id, _PROMPTS.c.content == content
            )
            .with_for_update()
        ):
            logger.info(
                "Supplements: %s changed or was deleted during the digest; its "
                "notes are left to the next one",
                prompt_id,
            )
            return touched
        if ids:
            touched = {
                row["table_id"]
                for row in store().query_write(
                    delete(s.supplement_note)
                    .where(
                        s.supplement_note.c.prompt_id == prompt_id,
                        s.supplement_note.c.table_id.in_(ids),
                    )
                    .returning(s.supplement_note.c.table_id)
                )
            }
        if notes:
            store().query_write(
                insert(s.supplement_note).values(
                    [
                        {
                            "prompt_id": prompt_id,
                            "table_id": note["table_id"],
                            "column_id": note.get("column_id"),
                            "text": note["text"],
                        }
                        for note in notes
                    ]
                )
            )
    return touched | {note["table_id"] for note in notes}


def fetch_notes_for_tables(table_ids: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    """The notes on *table_ids* and their columns, by table id.

    Each note carries ``column_id`` and ``column_name`` (both ``None`` for a
    table note) and ``text``; table notes come first. The notes of a deleted
    Supplement are read until the next compile removes them
    (:func:`delete_orphan_supplement_notes`); checking each read against
    ``frontend.prompts`` would cost two more queries on a hot path.
    """
    ids = list(table_ids)
    if not ids:
        return {}
    rows = store().query_read(
        select(
            s.supplement_note.c.table_id,
            s.supplement_note.c.column_id,
            s.catalog_column.c.name.label("column_name"),
            s.supplement_note.c.text,
        )
        .select_from(
            s.supplement_note.outerjoin(
                s.catalog_column,
                s.catalog_column.c.id == s.supplement_note.c.column_id,
            )
        )
        .where(s.supplement_note.c.table_id.in_(ids))
        .order_by(
            s.supplement_note.c.table_id,
            s.supplement_note.c.column_id.is_not(None),
            s.catalog_column.c.ordinal_position,
            s.supplement_note.c.id,
        )
    )
    notes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        notes[row["table_id"]].append(
            {
                "column_id": row["column_id"],
                "column_name": row["column_name"],
                "text": row["text"],
            }
        )
    return dict(notes)


def fetch_notes_for_terms(term_ids: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    """The table notes on the tables of *term_ids*, by Term id.

    Each note carries ``column_id`` and ``column_name`` (both ``None``) and
    ``text``. A Term on several tables has the notes of each.
    """
    ids = [str(term_id) for term_id in term_ids if term_id]
    if not ids:
        return {}
    rows = store().query_read(
        select(
            s.table__term.c.term_id,
            s.supplement_note.c.text,
        )
        .join(
            s.table__term,
            s.table__term.c.table_id == s.supplement_note.c.table_id,
        )
        .where(
            s.table__term.c.term_id.in_(ids),
            s.supplement_note.c.column_id.is_(None),
        )
        .order_by(s.table__term.c.term_id, s.supplement_note.c.id)
    )
    notes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        notes[row["term_id"]].append(
            {"column_id": None, "column_name": None, "text": row["text"]}
        )
    return dict(notes)


def fetch_notes_for_columns(
    column_ids: Iterable[str],
) -> dict[str, list[dict[str, Any]]]:
    """The notes on *column_ids*, by column id, shaped as in :func:`fetch_notes_for_tables`."""
    ids = [str(column_id) for column_id in column_ids if column_id]
    if not ids:
        return {}
    rows = store().query_read(
        select(
            s.supplement_note.c.column_id,
            s.catalog_column.c.name.label("column_name"),
            s.supplement_note.c.text,
        )
        .join(
            s.catalog_column,
            s.catalog_column.c.id == s.supplement_note.c.column_id,
        )
        .where(s.supplement_note.c.column_id.in_(ids))
        .order_by(s.supplement_note.c.column_id, s.supplement_note.c.id)
    )
    notes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        notes[row["column_id"]].append(
            {
                "column_id": row["column_id"],
                "column_name": row["column_name"],
                "text": row["text"],
            }
        )
    return dict(notes)


def fetch_curated_attributes_of_columns(
    column_ids: Iterable[str],
) -> list[dict[str, Any]]:
    """The described semantic ColumnAttributes of *column_ids* a person certified or edited.

    Rows carry ``attribute_id``, ``attribute_name``, ``description``,
    ``certified``, ``edited`` (a person saved the attribute), ``column_id``,
    ``column_name``, ``table_id``, ``table_name``, ``term_name`` and
    ``term_description``.
    """
    ids = list(column_ids)
    if not ids:
        return []
    return store().query_read(
        select(
            s.column_attribute.c.id.label("attribute_id"),
            s.column_attribute.c.name.label("attribute_name"),
            s.column_attribute.c.description,
            s.column_attribute.c.certified,
            s.column_attribute.c.modified.is_not(None).label("edited"),
            s.catalog_column.c.id.label("column_id"),
            s.catalog_column.c.name.label("column_name"),
            s.catalog_table.c.id.label("table_id"),
            s.catalog_table.c.name.label("table_name"),
            s.term.c.name.label("term_name"),
            s.term.c.description.label("term_description"),
        )
        .select_from(
            s.column_attribute.join(
                s.column__has_attribute,
                s.column__has_attribute.c.attribute_id == s.column_attribute.c.id,
            )
            .join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
            .join(s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id)
            .outerjoin(
                s.column_attribute__term,
                s.column_attribute__term.c.attribute_id == s.column_attribute.c.id,
            )
            .outerjoin(s.term, s.term.c.id == s.column_attribute__term.c.term_id)
        )
        .where(
            s.catalog_column.c.id.in_(ids),
            s.column_attribute.c.source == SEMANTIC_SOURCE,
            func.trim(func.coalesce(s.column_attribute.c.description, "")) != "",
            or_(
                s.column_attribute.c.certified.is_(True),
                s.column_attribute.c.modified.is_not(None),
            ),
        )
        .order_by(s.catalog_table.c.name, s.catalog_column.c.ordinal_position)
    )
