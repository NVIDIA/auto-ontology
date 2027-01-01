# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supplements and what the semantic compile's digest makes of them.

A Supplement is a row of Prisma's ``frontend.acronyms``, written in the
Supplements list of the Semantic Input page; its text is ``name: description``.
The digest (``auto_ontology.semantic.supplements``) reads the ones a database
has not digested yet, records each database's digest in the row's ``digests``
map, and stores the definitions it finds as ``supplement_note`` rows; nothing
here decides what a Supplement means.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

import psycopg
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
from sqlalchemy.dialects.postgresql import JSONB, JSONPATH, aggregate_order_by
from sqlalchemy.exc import ProgrammingError

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import get_engine, store, write_transaction
from auto_ontology.infra.postgres import (
    FRONTEND_SCHEMA,
    get_postgres_connection_string,
)
from auto_ontology.semantic.constants import SEMANTIC_SOURCE

logger = logging.getLogger(__name__)

_SUPPLEMENTS = table(
    "acronyms",
    column("id"),
    column("name", Text),
    column("description", Text),
    column("digests", JSONB),
    schema=FRONTEND_SCHEMA,
)
# What the digest reads and records as the Supplement's text: a change to
# either field is a new text. One with no description says nothing.
_CONTENT = func.concat(
    _SUPPLEMENTS.c.name, literal(": ", Text), _SUPPLEMENTS.c.description
)
_HAS_TEXT = func.trim(func.coalesce(_SUPPLEMENTS.c.description, "")) != ""

_COLUMNS = table(
    "columns",
    column("table_schema"),
    column("table_name"),
    column("column_name"),
    schema="information_schema",
)


def fetch_undigested_supplements(database_name: str) -> list[dict[str, Any]]:
    """The Supplements *database_name* has not digested in their current text, oldest first.

    Rows carry ``id``, ``content`` and ``previous``: the ``digests`` entry for
    *database_name* — what a failed digest of this text left, or ``None``.
    Those with no description are left out, and so are those whose entry has
    ``digested_at``. An instance whose frontend has not created the table or
    its ``digests`` column yet has nothing to digest.
    """
    digested = func.coalesce(
        _SUPPLEMENTS.c.digests[database_name].has_key("digested_at"), false()
    )
    try:
        return store().query_read(
            select(
                cast(_SUPPLEMENTS.c.id, Text).label("id"),
                _CONTENT.label("content"),
                _SUPPLEMENTS.c.digests[database_name].label("previous"),
            )
            .where(not_(digested), _HAS_TEXT)
            .order_by(_SUPPLEMENTS.c.id)
        )
    except ProgrammingError:
        logger.warning(
            "Supplements unavailable (%s.acronyms or its digests column missing); "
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
    entry = _SUPPLEMENTS.c.digests[database_name]
    missing = entry["result"]["missing_tables"]
    try:
        return store().query_read(
            select(
                cast(_SUPPLEMENTS.c.id, Text).label("id"),
                missing.label("missing_tables"),
            )
            .where(
                func.coalesce(entry.has_key("digested_at"), false()),
                missing.is_not(None),
                missing != cast(literal("[]"), JSONB),
            )
            .order_by(_SUPPLEMENTS.c.id)
        )
    except ProgrammingError:
        return []


def clear_supplement_digest(prompt_id: str, database_name: str) -> bool:
    """Forget that *database_name* digested the Supplement, so the next digest takes it again."""
    entry = _SUPPLEMENTS.c.digests[database_name]
    rows = store().query_write(
        update(_SUPPLEMENTS)
        .where(
            cast(_SUPPLEMENTS.c.id, Text) == prompt_id,
            func.coalesce(entry.has_key("digested_at"), false()),
        )
        .values(
            digests=_SUPPLEMENTS.c.digests.op("-", return_type=JSONB)(
                literal(database_name, Text)
            )
        )
        .returning(_SUPPLEMENTS.c.id)
    )
    return bool(rows)


def clear_supplement_digests(database_name: str | None = None) -> int:
    """Forget what *database_name* digested, or every database when ``None``.

    A semantic reset deletes what the digests wrote; without their entries
    the next compile digests every Supplement again. Returns how many
    Supplements had an entry cleared.
    """
    # Checked first: inside the reset's transaction a failed query aborts it.
    has_digests = store().query_read(
        select(func.count().label("n")).where(
            _COLUMNS.c.table_schema == FRONTEND_SCHEMA,
            _COLUMNS.c.table_name == "acronyms",
            _COLUMNS.c.column_name == "digests",
        )
    )
    if not has_digests[0]["n"]:
        return 0
    if database_name is None:
        cleared = _SUPPLEMENTS.c.digests != cast(literal("{}"), JSONB)
        emptied = cast(literal("{}"), JSONB)
    else:
        cleared = _SUPPLEMENTS.c.digests.has_key(database_name)
        emptied = _SUPPLEMENTS.c.digests.op("-", return_type=JSONB)(
            literal(database_name, Text)
        )
    rows = store().query_write(
        update(_SUPPLEMENTS)
        .where(cleared)
        .values(digests=emptied)
        .returning(_SUPPLEMENTS.c.id)
    )
    return len(rows)


def _record_digest(
    prompt_id: str, database_name: str, content: str, entry: dict[str, Any]
) -> bool:
    """Set ``digests[database_name]`` to *entry* while the text is still *content*."""
    rows = store().query_write(
        update(_SUPPLEMENTS)
        .where(cast(_SUPPLEMENTS.c.id, Text) == prompt_id, _CONTENT == content)
        .values(
            digests=func.coalesce(
                _SUPPLEMENTS.c.digests, cast(literal("{}"), JSONB)
            ).op("||", return_type=JSONB)(
                func.jsonb_build_object(
                    literal(database_name, Text),
                    cast(literal(json.dumps(entry, default=str)), JSONB),
                )
            )
        )
        .returning(_SUPPLEMENTS.c.id)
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


def _live_prompt_ids(prompt_ids: Iterable[str]) -> set[str]:
    """Those of *prompt_ids* that still name a Supplement; one with no description is as good as deleted."""
    ids = list(prompt_ids)
    if not ids:
        return set()
    exists = store().query_read(
        select(func.to_regclass(f"{FRONTEND_SCHEMA}.acronyms").is_not(None).label("ok"))
    )
    if not exists[0]["ok"]:
        return set()
    rows = store().query_read(
        select(cast(_SUPPLEMENTS.c.id, Text).label("id")).where(
            cast(_SUPPLEMENTS.c.id, Text).in_(ids), _HAS_TEXT
        )
    )
    return {row["id"] for row in rows}


def delete_orphan_supplement_notes() -> list[str]:
    """Delete the notes of Supplements that were deleted; returns their table ids, one per note."""
    prompt_ids = {
        row["prompt_id"]
        for row in store().query_read(select(s.supplement_note.c.prompt_id).distinct())
    }
    gone = prompt_ids - _live_prompt_ids(prompt_ids)
    if not gone:
        return []
    rows = store().query_write(
        delete(s.supplement_note)
        .where(s.supplement_note.c.prompt_id.in_(gone))
        .returning(s.supplement_note.c.table_id)
    )
    return [row["table_id"] for row in rows]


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
    """Ids of the uncurated SqlAttributes written for Supplements that were deleted."""
    link = s.supplement_sql_attribute
    rows = store().query_read(
        select(link.c.prompt_id, link.c.attribute_id).where(
            link.c.attribute_id.not_in(_curated_sql_attributes())
        )
    )
    gone = {row["prompt_id"] for row in rows} - _live_prompt_ids(
        row["prompt_id"] for row in rows
    )
    return [row["attribute_id"] for row in rows if row["prompt_id"] in gone]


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
            select(_SUPPLEMENTS.c.id)
            .where(cast(_SUPPLEMENTS.c.id, Text) == prompt_id, _CONTENT == content)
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
    ``frontend.acronyms`` would cost two more queries on a hot path.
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
    ``text``. A Term on several tables has the notes of each, but not one a
    person removed from the Term's page.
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
            _shown_on(s.table__term.c.term_id),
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


# --------------------------------------------------------------------------
# What the pages show of the digest
# --------------------------------------------------------------------------


def _supplement_names(supplement_ids: Iterable[str]) -> dict[str, str]:
    """``{id: name}`` for those of *supplement_ids* still in the Supplements list."""
    ids = list(set(supplement_ids))
    if not ids:
        return {}
    try:
        rows = store().query_read(
            select(
                cast(_SUPPLEMENTS.c.id, Text).label("id"), _SUPPLEMENTS.c.name
            ).where(cast(_SUPPLEMENTS.c.id, Text).in_(ids))
        )
    except ProgrammingError:
        return {}
    return {row["id"]: row["name"] for row in rows}


def _named(notes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """*notes* with ``supplement_name`` added: ``None`` once the Supplement is deleted."""
    names = _supplement_names(note["supplement_id"] for note in notes)
    return [
        {**note, "supplement_name": names.get(note["supplement_id"])} for note in notes
    ]


def _shown_on(page_id: Any) -> Any:
    """The notes not removed from the page of *page_id* (a column or a literal)."""
    hidden = s.supplement_note_hidden
    return not_(
        select(hidden.c.note_id)
        .where(
            hidden.c.note_id == s.supplement_note.c.id,
            hidden.c.page_id == page_id,
        )
        .exists()
    )


def fetch_supplement_notes_of_term(term_id: str) -> list[dict[str, Any]]:
    """The table notes on the tables of the Term, as its page shows them.

    Rows carry ``id``, ``supplement_id``, ``supplement_name``, ``table_name``
    and ``text``, ordered by table; a note removed from the Term's page is
    left out. They are the notes :func:`fetch_notes_for_terms` puts beside
    the Term's description wherever it is embedded.
    """
    rows = store().query_read(
        select(
            s.supplement_note.c.id,
            s.supplement_note.c.prompt_id.label("supplement_id"),
            s.catalog_table.c.name.label("table_name"),
            s.supplement_note.c.text,
        )
        .join(s.table__term, s.table__term.c.table_id == s.supplement_note.c.table_id)
        .join(s.catalog_table, s.catalog_table.c.id == s.supplement_note.c.table_id)
        .where(
            s.table__term.c.term_id == term_id,
            s.supplement_note.c.column_id.is_(None),
            _shown_on(literal(term_id, Text)),
        )
        .order_by(s.catalog_table.c.name, s.supplement_note.c.id)
    )
    return _named(rows)


def fetch_supplement_notes_of_attributes(
    attribute_columns: dict[str, str | None],
) -> dict[str, list[dict[str, Any]]]:
    """The notes on each attribute's column, by attribute id, as its page shows them.

    *attribute_columns* maps a ColumnAttribute's id to its primary column's.
    Each note carries ``id``, ``supplement_id``, ``supplement_name`` and
    ``text``; a note removed from the attribute's page is left out.
    """
    column_ids = {c for c in attribute_columns.values() if c}
    if not column_ids:
        return {}
    rows = store().query_read(
        select(
            s.supplement_note.c.column_id,
            s.supplement_note.c.id,
            s.supplement_note.c.prompt_id.label("supplement_id"),
            s.supplement_note.c.text,
        )
        .where(s.supplement_note.c.column_id.in_(column_ids))
        .order_by(s.supplement_note.c.column_id, s.supplement_note.c.id)
    )
    hidden = _hidden_pages(row["id"] for row in rows)
    by_column: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _named(rows):
        by_column[row.pop("column_id")].append(row)
    notes = {
        attribute_id: [
            note
            for note in by_column.get(column_id or "", [])
            if attribute_id not in hidden.get(note["id"], set())
        ]
        for attribute_id, column_id in attribute_columns.items()
    }
    return {attribute_id: found for attribute_id, found in notes.items() if found}


def fetch_supplement_notes_of_column(column_id: str) -> list[dict[str, Any]]:
    """The notes on *column_id*, as its catalog page shows them.

    Rows carry ``id``, ``supplement_id``, ``supplement_name`` and ``text``;
    a note removed from the column's page is left out.
    """
    rows = store().query_read(
        select(
            s.supplement_note.c.id,
            s.supplement_note.c.prompt_id.label("supplement_id"),
            s.supplement_note.c.text,
        )
        .where(
            s.supplement_note.c.column_id == column_id,
            _shown_on(literal(column_id, Text)),
        )
        .order_by(s.supplement_note.c.id)
    )
    return _named(rows)


def fetch_supplement_notes_of_table(table_id: str) -> list[dict[str, Any]]:
    """The notes on *table_id* and its columns, as its catalog page shows them.

    Rows carry ``id``, ``supplement_id``, ``supplement_name``,
    ``column_name`` (``None`` for a note on the table itself) and ``text``;
    the table's own notes come first, then its columns' in column order. A
    note removed from the table's page is left out.
    """
    rows = store().query_read(
        select(
            s.supplement_note.c.id,
            s.supplement_note.c.prompt_id.label("supplement_id"),
            s.catalog_column.c.name.label("column_name"),
            s.supplement_note.c.text,
        )
        .select_from(
            s.supplement_note.outerjoin(
                s.catalog_column,
                s.catalog_column.c.id == s.supplement_note.c.column_id,
            )
        )
        .where(
            s.supplement_note.c.table_id == table_id,
            _shown_on(literal(table_id, Text)),
        )
        .order_by(
            s.supplement_note.c.column_id.is_not(None),
            s.catalog_column.c.ordinal_position,
            s.supplement_note.c.id,
        )
    )
    return _named(rows)


def _hidden_pages(note_ids: Iterable[str]) -> dict[str, set[str]]:
    """``{note_id: page ids}`` of the pages each of *note_ids* was removed from."""
    ids = list(set(note_ids))
    if not ids:
        return {}
    hidden: dict[str, set[str]] = defaultdict(set)
    for row in store().query_read(
        select(
            s.supplement_note_hidden.c.note_id, s.supplement_note_hidden.c.page_id
        ).where(s.supplement_note_hidden.c.note_id.in_(ids))
    ):
        hidden[row["note_id"]].add(row["page_id"])
    return dict(hidden)


def _note_pages(table_id: str, column_id: str | None) -> set[str]:
    """The pages a note shows on, by the id of the node each shows.

    A table note: its table's and those of the table's Terms. A column note:
    its table's, its column's and those of the column's ColumnAttributes that
    belong to a Term, the only ones with a page.
    """
    if column_id is None:
        rows = store().query_read(
            select(s.table__term.c.term_id.label("id")).where(
                s.table__term.c.table_id == table_id
            )
        )
        return {table_id} | {row["id"] for row in rows}
    rows = store().query_read(
        select(s.column__has_attribute.c.attribute_id.label("id"))
        .join(
            s.column_attribute__term,
            s.column_attribute__term.c.attribute_id
            == s.column__has_attribute.c.attribute_id,
        )
        .where(s.column__has_attribute.c.column_id == column_id)
    )
    return {table_id, column_id} | {row["id"] for row in rows}


def hide_supplement_note(note_id: str, page_id: str) -> dict[str, Any] | None:
    """Remove a note from the page of *page_id*, leaving it on its other pages.

    Removed from the last of its pages, the note is deleted. Returns
    ``table_id`` (the table it is on) and ``deleted``, or ``None`` when there
    is no such note. Raises ``ValueError`` when the note does not show on
    that page. Either way it stays removed until its Supplement's text
    changes: only a new digest of that text writes its notes again.
    """
    with write_transaction():
        rows = store().query_write(
            select(s.supplement_note.c.table_id, s.supplement_note.c.column_id)
            .where(s.supplement_note.c.id == note_id)
            .with_for_update()
        )
        if not rows:
            return None
        table_id, column_id = rows[0]["table_id"], rows[0]["column_id"]
        pages = _note_pages(table_id, column_id)
        if page_id not in pages:
            raise ValueError(f"Note {note_id!r} does not show on page {page_id!r}")
        hidden = _hidden_pages([note_id]).get(note_id, set())
        if pages <= hidden | {page_id}:
            delete_supplement_note(note_id)
            return {"table_id": table_id, "deleted": True}
        if page_id not in hidden:
            store().query_write(
                insert(s.supplement_note_hidden).values(
                    note_id=note_id, page_id=page_id
                )
            )
    return {"table_id": table_id, "deleted": False}


def delete_supplement_note(note_id: str) -> str | None:
    """Delete one note; returns the id of the table it was on, or ``None`` when there was none."""
    rows = store().query_write(
        delete(s.supplement_note)
        .where(s.supplement_note.c.id == note_id)
        .returning(s.supplement_note.c.table_id)
    )
    return rows[0]["table_id"] if rows else None


def fetch_supplement_of_sql_attribute(attribute_id: str) -> dict[str, Any] | None:
    """The Supplement whose digest wrote the SqlAttribute, or ``None``.

    Carries ``id`` and ``name``, ``None`` once the Supplement is deleted. A
    SqlAttribute a person certified or edited is released from its Supplement
    (:func:`unlink_curated_supplement_sql_attributes`) and so has none.
    """
    link = s.supplement_sql_attribute
    rows = store().query_read(
        select(link.c.prompt_id).where(link.c.attribute_id == attribute_id).limit(1)
    )
    if not rows:
        return None
    supplement_id = rows[0]["prompt_id"]
    return {
        "id": supplement_id,
        "name": _supplement_names([supplement_id]).get(supplement_id),
    }


def _digested_supplement_ids() -> list[str]:
    """The Supplements some database digested in their current text."""
    try:
        rows = store().query_read(
            select(cast(_SUPPLEMENTS.c.id, Text).label("id")).where(
                func.jsonb_path_exists(
                    _SUPPLEMENTS.c.digests,
                    cast(literal("$.*.digested_at"), JSONPATH),
                )
            )
        )
    except ProgrammingError:
        return []
    return [row["id"] for row in rows]


def fetch_supplement_enrichments() -> list[dict[str, Any]]:
    """What each Supplement's digest added to the layer, for links to those pages.

    One row per Supplement with notes or SQL attributes, or digested in its
    current text — whose lists are empty when the digest added nothing or a
    person removed all it added — carrying ``supplement_id`` and, each ordered
    by name:

    - ``tables`` and ``columns`` it noted, with the catalog ids their pages
      are addressed by (``database_id``, ``schema_id``, and ``table_id`` and
      ``table_name`` for a column); a table's page shows its columns' notes
      too;
    - ``terms``: the Terms of the tables it gave a table note, whose pages
      show that note;
    - ``column_attributes``: those of the columns it noted, whose pages show
      the note, with their ``term_id``;
    - ``sql_attributes``: those its digests wrote, with their ``term_id``.

    An attribute that belongs to no Term has no page and is left out, and so
    is a page a person removed the note from.
    """
    note_rows = store().query_read(
        select(
            s.supplement_note.c.id,
            s.supplement_note.c.prompt_id.label("supplement_id"),
            s.supplement_note.c.table_id,
            s.catalog_table.c.name.label("table_name"),
            s.catalog_table.c.schema_id,
            s.catalog_schema.c.database_id,
            s.supplement_note.c.column_id,
            s.catalog_column.c.name.label("column_name"),
        ).select_from(
            s.supplement_note.join(
                s.catalog_table, s.catalog_table.c.id == s.supplement_note.c.table_id
            )
            .join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .outerjoin(
                s.catalog_column, s.catalog_column.c.id == s.supplement_note.c.column_id
            )
        )
    )
    noted_tables = {r["table_id"] for r in note_rows if r["column_id"] is None}
    noted_columns = {r["column_id"] for r in note_rows if r["column_id"] is not None}
    terms_of_table: dict[str, list[dict[str, str]]] = defaultdict(list)
    if noted_tables:
        for row in store().query_read(
            select(s.table__term.c.table_id, s.term.c.id, s.term.c.name)
            .join(s.term, s.term.c.id == s.table__term.c.term_id)
            .where(s.table__term.c.table_id.in_(noted_tables))
        ):
            terms_of_table[row["table_id"]].append(
                {"id": row["id"], "name": row["name"]}
            )
    attributes_of_column: dict[str, list[dict[str, str]]] = defaultdict(list)
    if noted_columns:
        for row in store().query_read(
            select(
                s.column__has_attribute.c.column_id,
                s.column_attribute.c.id,
                s.column_attribute.c.name,
                s.column_attribute__term.c.term_id,
            )
            .join(
                s.column_attribute,
                s.column_attribute.c.id == s.column__has_attribute.c.attribute_id,
            )
            .join(
                s.column_attribute__term,
                s.column_attribute__term.c.attribute_id == s.column_attribute.c.id,
            )
            .where(s.column__has_attribute.c.column_id.in_(noted_columns))
        ):
            attributes_of_column[row["column_id"]].append(
                {"id": row["id"], "name": row["name"], "term_id": row["term_id"]}
            )
    link = s.supplement_sql_attribute
    sql_rows = store().query_read(
        select(
            link.c.prompt_id.label("supplement_id"),
            s.sql_attribute.c.id,
            s.sql_attribute.c.name,
            s.sql_attribute__term.c.term_id,
        )
        .join(s.sql_attribute, s.sql_attribute.c.id == link.c.attribute_id)
        .join(
            s.sql_attribute__term,
            s.sql_attribute__term.c.attribute_id == s.sql_attribute.c.id,
        )
    )

    hidden = _hidden_pages(row["id"] for row in note_rows)

    found: dict[str, dict[str, dict[str, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in note_rows:
        kinds = found[row["supplement_id"]]
        removed_from = hidden.get(row["id"], set())
        if row["table_id"] not in removed_from:
            kinds["tables"][row["table_id"]] = {
                "id": row["table_id"],
                "name": row["table_name"],
                "schema_id": row["schema_id"],
                "database_id": row["database_id"],
            }
        if row["column_id"] is None:
            for term in terms_of_table[row["table_id"]]:
                if term["id"] not in removed_from:
                    kinds["terms"][term["id"]] = term
            continue
        if row["column_id"] not in removed_from:
            kinds["columns"][row["column_id"]] = {
                "id": row["column_id"],
                "name": row["column_name"],
                "table_id": row["table_id"],
                "table_name": row["table_name"],
                "schema_id": row["schema_id"],
                "database_id": row["database_id"],
            }
        for attribute in attributes_of_column[row["column_id"]]:
            if attribute["id"] not in removed_from:
                kinds["column_attributes"][attribute["id"]] = attribute
    for row in sql_rows:
        found[row["supplement_id"]]["sql_attributes"][row["id"]] = {
            "id": row["id"],
            "name": row["name"],
            "term_id": row["term_id"],
        }

    for supplement_id in _digested_supplement_ids():
        found.setdefault(supplement_id, defaultdict(dict))

    def by_name(items: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(items.values(), key=lambda item: (item["name"] or "", item["id"]))

    return [
        {
            "supplement_id": supplement_id,
            **{
                kind: by_name(kinds.get(kind, {}))
                for kind in (
                    "terms",
                    "column_attributes",
                    "sql_attributes",
                    "tables",
                    "columns",
                )
            },
        }
        for supplement_id, kinds in sorted(found.items())
    ]


@contextmanager
def term_reembed_lock(term_id: str) -> Iterator[None]:
    """Hold a Term while its notes are read, embedded and written.

    Its rows are upserted under ids derived from its own, so the last write
    wins: two re-embeds that overlap, each after a note was removed, would
    otherwise let the one that read the notes first write last, putting the
    removed note back in the Term's vector.
    """
    if get_engine().dialect.name != "postgresql":
        yield
        return
    with psycopg.connect(
        get_postgres_connection_string(), autocommit=True, connect_timeout=3
    ) as conn:
        conn.execute(
            "SELECT pg_advisory_lock(hashtextextended(%s, 0))",
            (f"auto_ontology.term_reembed:{term_id}",),
        )
        # Closing the connection releases the lock.
        yield
