# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The distinct values columns store, and the search over them.

Written once per table by profiling, for the tables it could read in full.
Read on every question, scoped to the tables retrieval kept, to find which of
the question's words are stored values and how each is actually spelled.

These are column values, so the PII rules hold here as they do for
``catalog_column.sample_values``: profiling never reads a PII-tagged column,
tagging one deletes its rows, and every search below skips tagged columns as
well, so a row left over from before the tag is never returned.

A refresh reads the warehouse long before it writes here, and a column can be
tagged in between. So the write and the cleanup that follows a tag take the
same row locks on ``catalog_column`` (see :func:`store_column_values`), which
orders them: whichever runs second sees what the first committed.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import and_, case, delete, func, literal, not_, select
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import IN_QUERY_BATCH, store, write_transaction
from auto_ontology.dal.tags import PII_TAG_NAME

logger = logging.getLogger(__name__)

# Rows returned by one search. A question names a handful of values; anything
# near this many matches is a column of common words, and the caller keeps only
# a few anchors per column anyway.
_MATCH_LIMIT = 200
# The word search is looser, so more of what it returns is discarded by the
# caller; it needs more rows to be left with the same handful.
_WORD_MATCH_LIMIT = 1000


def store_column_values(table_id: str, values: dict[str, list[str]]) -> int:
    """Replace the stored values of every column of a table; return the count.

    Replaces rather than adds, across the whole table and not only the columns
    named: a value deleted at the source must stop matching, and a table that
    outgrew full profiling is passed ``{}`` so that its stale list goes too.
    A name with no catalog column is skipped.

    So is a column tagged ``PII``, whatever the caller passed: the caller read
    the tags before it read the warehouse, and the column may have been tagged
    since. Its values are deleted and none are written.

    The table's column rows are locked first and held to the commit. Two
    refreshes of one table therefore run one after the other, and the later one
    replaces the earlier instead of both sets being kept. The cleanup after a
    tag (:func:`~auto_ontology.dal.pii.clear_values_of_pii_columns`) takes the
    same locks, so it either finishes before the tags are read here, and the
    column is skipped, or waits for this commit and deletes what was written.
    """
    with write_transaction():
        # Locked in id order, as the cleanup does, so the two cannot deadlock.
        # NO KEY UPDATE is the lock an UPDATE of the profile fields takes; it
        # does not hold up inserts that only reference the column.
        locked = store().query_read(
            select(s.catalog_column.c.id, s.catalog_column.c.name)
            .where(s.catalog_column.c.table_id == table_id)
            .order_by(s.catalog_column.c.id)
            .with_for_update(key_share=True)
        )
        if not locked:
            return 0
        all_ids = [row["id"] for row in locked]
        # Read after the locks are held, in its own statement, so it sees every
        # tag committed up to now and not the ones the lock query started with.
        tagged = {
            row["id"]
            for row in store().query_read(
                select(s.catalog_column.c.id).where(
                    s.catalog_column.c.id.in_(all_ids), _pii_tagged()
                )
            )
        }
        column_ids = {
            row["name"]: row["id"] for row in locked if row["id"] not in tagged
        }
        store().query_write(
            delete(s.catalog_column_value).where(
                s.catalog_column_value.c.column_id.in_(all_ids)
            )
        )
        rows = [
            {"column_id": column_ids[name], "value": value}
            for name, column_values in values.items()
            if name in column_ids
            for value in dict.fromkeys(column_values)
        ]
        for offset in range(0, len(rows), IN_QUERY_BATCH):
            store().query_write(
                insert(s.catalog_column_value).values(
                    rows[offset : offset + IN_QUERY_BATCH]
                )
            )
        return len(rows)


def fetch_tables_with_column_types(database_name: str) -> list[dict[str, Any]]:
    """Every table of a database with the name and declared type of its columns.

    What profiling needs to read a table and decide which of its columns hold
    text: ``{id, name, schema_name, columns: [{id, name, data_type}]}`` per table,
    in schema and table order. Each column carries its ``id`` too,
    which is how its PII tag is found. The database name is matched without regard to
    case, as connectors are.
    """
    rows = store().query_read(
        select(
            s.catalog_table.c.id,
            s.catalog_table.c.name,
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_column.c.id.label("column_id"),
            s.catalog_column.c.name.label("column_name"),
            s.catalog_column.c.data_type,
        )
        .select_from(
            s.catalog_database.join(
                s.catalog_schema,
                s.catalog_schema.c.database_id == s.catalog_database.c.id,
            )
            .join(s.catalog_table, s.catalog_table.c.schema_id == s.catalog_schema.c.id)
            .join(s.catalog_column, s.catalog_column.c.table_id == s.catalog_table.c.id)
        )
        .where(func.lower(s.catalog_database.c.name) == database_name.lower())
        .order_by(
            s.catalog_schema.c.name,
            s.catalog_table.c.name,
            s.catalog_column.c.ordinal_position,
        )
    )
    tables: dict[str, dict[str, Any]] = {}
    for row in rows:
        table = tables.setdefault(
            row["id"],
            {
                "id": row["id"],
                "name": row["name"],
                "schema_name": row["schema_name"],
                "columns": [],
            },
        )
        table["columns"].append(
            {
                "id": row["column_id"],
                "name": row["column_name"],
                "data_type": row["data_type"],
            }
        )
    return list(tables.values())


def _pii_tagged() -> Any:
    """Whether the ``catalog_column`` in the outer query carries the PII tag."""
    return (
        select(literal(1))
        .select_from(s.tag_target.join(s.tag, s.tag.c.id == s.tag_target.c.tag_id))
        .where(
            s.tag_target.c.column_id == s.catalog_column.c.id,
            func.lower(func.trim(s.tag.c.name)) == PII_TAG_NAME.lower(),
        )
        .exists()
    )


def _matches(table_ids: list[str], *conditions: Any) -> Any:
    """Stored values of *table_ids*' searchable columns that meet *conditions*.

    Not the PII-tagged columns, and not the ones flagged ``is_not_useful``:
    such a column is left out of the table shown to the model, and a value
    naming it would invite the very filter the flag is there to prevent.
    """
    return (
        select(
            s.catalog_table.c.id.label("table_id"),
            s.catalog_table.c.name.label("table_name"),
            s.catalog_column.c.name.label("column_name"),
            s.catalog_column_value.c.value,
        )
        .select_from(
            s.catalog_column_value.join(
                s.catalog_column,
                s.catalog_column.c.id == s.catalog_column_value.c.column_id,
            ).join(
                s.catalog_table,
                s.catalog_table.c.id == s.catalog_column.c.table_id,
            )
        )
        .where(
            and_(
                s.catalog_column.c.table_id.in_(table_ids),
                not_(_pii_tagged()),
                not_(s.catalog_column.c.is_not_useful),
                *conditions,
            )
        )
    )


def find_column_values_in_text(table_ids: list[str], text: str) -> list[dict[str, Any]]:
    """Stored values of *table_ids*' columns that occur inside *text*.

    Case is ignored and nothing else is: the value has to appear in the text
    letter for letter. Whether it appears as whole words is the caller's to
    judge, since that depends on what the text is.

    Each row is ``{table_id, table_name, column_name, value}``. Returns ``[]`` if the
    query fails: this decorates a prompt, and a question answered without the
    decoration beats one not answered.
    """
    if not table_ids or not text.strip():
        return []
    value = s.catalog_column_value.c.value
    try:
        return store().query_read(
            _matches(
                table_ids,
                func.strpos(func.lower(literal(text)), func.lower(value)) > 0,
            )
            .order_by(func.length(value).desc(), value)
            .limit(_MATCH_LIMIT)
        )
    except Exception:
        logger.warning("find_column_values_in_text: query failed", exc_info=True)
        return []


def find_column_values_resembling_text(
    table_ids: list[str], text: str, threshold: float
) -> list[dict[str, Any]]:
    """Stored values close to some run of whole words in *text*, best first.

    For what an exact search cannot use: 'airports' against a stored 'AIRPORT',
    'Asian' against 'ASIA'. Closeness is ``pg_trgm``'s strict word similarity,
    which compares the value with word-bounded stretches of the text, so a
    value scores on the words it resembles and not on being short.

    A value the text spells out whole scores 1.0 and is returned too; telling
    it from a near miss is the caller's, which already has to judge word
    boundaries for :func:`find_column_values_in_text`.

    Each row is ``{table_id, table_name, column_name, value, score}``. Returns ``[]`` if
    the query fails.
    """
    if not table_ids or not text.strip():
        return []
    value = s.catalog_column_value.c.value
    score = func.strict_word_similarity(value, literal(text))
    try:
        return store().query_read(
            _matches(table_ids, score >= threshold)
            .add_columns(score.label("score"))
            .order_by(score.desc(), value)
            .limit(_MATCH_LIMIT)
        )
    except Exception:
        logger.warning(
            "find_column_values_resembling_text: query failed", exc_info=True
        )
        return []


def _word_pattern(words: list[str]) -> str:
    """A regular expression matching any of *words* as a whole word."""
    return r"\m(" + "|".join(words) + r")\M"


def find_column_values_with_words(
    table_ids: list[str], words: list[str], prefixes: list[str]
) -> list[dict[str, Any]]:
    """Stored values of *table_ids*' columns holding a given word.

    A word here is a whole run of letters and digits inside the value, so
    ``box`` finds 'MED BOX' and '1-BOX' and not 'BOXES'. Case is ignored. A
    value is returned when it holds any of *words* or *prefixes* — the latter
    being how a caller reaches an abbreviation, 'MED' from "medium".

    Values holding the most of *words* come first, then the shortest. That is
    the order of interest when the limit cuts in: a series name sharing four
    words with the question before the thousand that share one, and a code
    before a sentence that mentions the word.

    Each row is ``{table_id, table_name, column_name, value}``. Entries that are not
    purely letters and digits are ignored. Returns ``[]`` if the query fails.
    """
    words = sorted({word.lower() for word in words if word.isalnum()})
    either = sorted(
        set(words) | {prefix.lower() for prefix in prefixes if prefix.isalnum()}
    )
    if not table_ids or not either:
        return []
    value = s.catalog_column_value.c.value
    shared = sum(
        (
            case((value.op("~*")(literal(_word_pattern([word]))), 1), else_=0)
            for word in words
        ),
        literal(0),
    )
    try:
        return store().query_read(
            _matches(table_ids, value.op("~*")(literal(_word_pattern(either))))
            .order_by(shared.desc(), func.length(value), value)
            .limit(_WORD_MATCH_LIMIT)
        )
    except Exception:
        logger.warning("find_column_values_with_words: query failed", exc_info=True)
        return []
