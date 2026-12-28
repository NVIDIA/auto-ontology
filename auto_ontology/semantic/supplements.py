# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Digest Supplements into the semantic layer — the last stage of a compile.

A Supplement is a statement a data owner wrote on the Semantic Input page
(``frontend.prompts``). The chat agent reads every Supplement verbatim; the
digest turns the ones not yet digested into what the layer stores:

- **SQL attributes** — a value the statement defines (a measure or a ratio
  over the values it groups), written as a query over the tables it
  needs — joined when it needs several — and linked to a Term of the table
  whose rows it measures;
- **notes** — what the statement says a table or column means. They are
  stored as ``supplement_note`` rows; the digest rewrites the descriptions
  they change, and every later prompt that writes a Term or ColumnAttribute
  description reads them, so a table compiled again states them too.

:func:`digest_supplements` runs once the rest of the compile is done, so
every table has its Terms, descriptions and embeddings. It finds what a
Supplement is about the way the SQL agent would, through the information
view of ``retrieve``, and works in two phases. The first classifies each
Supplement, stores its notes and rewrites the descriptions they change. The
second writes each Supplement's SQL attributes over what the catalog shows
after that, with every Supplement's notes on the tables involved, so one
Supplement's definitions (which tiers are paid, a table's grain) reach the
queries another one defines. Then each Supplement is recorded as digested
by this database.

Each database digests a Supplement once per text, so one naming tables of
two databases is digested by the compile of each. The digest of a new text
first removes the SQL attributes the old one wrote in that database, before
it searches the catalog, and the next digest removes those of a deleted
Supplement; one a person certified or edited is kept. A Supplement whose digest
left something undone — an SQL attribute whose table has no Term, a
description rewrite that failed — is recorded as failed instead, with its classification and what it
finished, and the next compile resumes from there: it asks the model nothing
and redoes only what was left undone.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import sqlglot
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from sqlglot import exp

from auto_ontology.dal.attributes import fetch_semantic_fk_ends
from auto_ontology.dal.session import write_transaction
from auto_ontology.dal.sql_attributes import delete_sql_attribute_node
from auto_ontology.dal.supplements import (
    delete_orphan_supplement_notes,
    fetch_attribute_terms,
    fetch_attributes_of_columns,
    fetch_notes_for_tables,
    fetch_orphan_supplement_sql_attributes,
    fetch_supplement_catalog,
    fetch_supplement_sql_attributes,
    fetch_table_terms,
    fetch_undigested_supplements,
    link_supplement_sql_attribute,
    lock_uncurated_sql_attribute,
    mark_supplement_digested,
    mark_supplement_failed,
    replace_supplement_notes,
    set_attribute_description,
    set_attribute_description_suggestion,
    set_term_description,
    unlink_curated_supplement_sql_attributes,
)
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.information import information
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.constants import SQL_ATTR_SOURCE_SUPPLEMENT
from auto_ontology.semantic.supplement_notes import note_line
from auto_ontology.server.sql_attributes.service import (
    SqlAttributeExpressionConflict,
    SqlAttributeNameConflict,
    SqlAttributeSqlError,
    create_sql_attribute,
)
from auto_ontology.server.terms.service import refresh_term_embeddings
from auto_ontology.utils.sql_equivalence import SQL_ERRORS
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    invoke_with_structured_output,
)
from auto_ontology.vdb import get_semantic_vdb

logger = logging.getLogger(__name__)

_MAX_WORKERS = 4
_MAX_PROMPT_TABLES = 200
_MAX_PROMPT_COLUMNS = 60
_MAX_PROMPT_DESCRIPTION_CHARS = 200
#: What the information view shows a Supplement, all searches together.
_MAX_LOOKUP_CHARS = 12000
_WORD_RE = re.compile(r"\w+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
#: A column name no English word spells: an underscore or an inner capital.
_IDENTIFIER_RE = re.compile(r"_|[a-z][A-Z]")
#: A query that only selects rows: what it computes is the filter, a note's job.
_ROW_FILTER_RE = re.compile(r"^\s*select\s+(distinct\s+)?(\w+\.)?\*\s+from\b", re.I)

_CLASSIFY_SYSTEM = """\
You turn a statement a data owner wrote about their database into what a \
semantic layer stores. You are given the statement, what a search of the \
semantic layer found for it (Terms — business concepts — with their \
attributes and definitions, tables, columns), and the tables it may concern, \
each with its columns and the Terms already made from it. Return two lists:

- sql_attributes: each value the statement defines that one SQL query over \
the listed tables can compute — a measure or a ratio, per row or \
aggregated, restricted to the values the statement groups (for example the \
seats of the tiers it calls paid). A filter alone, a SELECT * with a WHERE, \
is not one: say which values form the group in a note. Write each value \
once, at the grain the statement gives; an hourly or daily variant, or a \
comparison with other days, only when the statement defines that value \
itself, not when it says to compare or to check something. Write the \
query as a complete SELECT using only listed tables and \
columns; when the computation needs several tables, join them on the columns \
that relate them (a listed reference, or the key columns they share). Give it \
a short name of a few words and a one-sentence description. Name in table the \
table whose rows it measures, as schema.table, and in other_tables every \
other table the query reads; name the Term it belongs to exactly as listed \
under its table (empty when none fits).
- notes: what the statement says a table or column means or how to read it — \
definitions, units, caveats, what a value stands for. Name the table as \
schema.table and the column exactly as listed, or leave the column empty for \
a note on the whole table. Keep the owner's wording; one note per table or \
column.

One statement can give several items: a definition that is also a \
computation gives both a note and an SQL attribute. Only use names from the \
list of tables. Return empty lists when the statement states nothing of a \
kind."""

_DEFINE_SYSTEM = """\
You write the SQL attributes a statement from a data owner defines: each \
value one SQL query over the listed tables can compute — a measure or a \
ratio, per row or aggregated, restricted to the values the statement \
groups. A filter alone (a SELECT * with a WHERE) is not one, and each value \
is written once, at the grain the statement gives: an hourly or daily \
variant, or a comparison with other days, only when the statement defines \
that value itself, not when it says to compare or to check. You are given \
the statement, what a search of the semantic layer found for it (including \
definitions that already exist, with their SQL), the data owner's notes on \
the tables involved — from this statement and others — the tables with \
their columns, Terms and references, and drafts from a first reading of the \
statement (possibly none).

Return the final list. Correct each draft so it agrees with the statement \
and with the notes: use the values the notes give for a group (which tiers \
are paid, for example) and the grain they give for a table (a sum over a \
table with one row per snapshot counts each thing once per snapshot unless \
grouped by it). Leave out a draft that repeats a definition the search found \
or another draft, or that the statement does not define, and add a value the statement defines \
that the drafts missed — including one computed from several tables \
together, joined on the columns that relate them (a listed reference, or the \
key columns they share). Write each query as a complete SELECT using only \
listed tables and columns; give it a short name of a few words and a \
one-sentence description; name in table the table whose rows it measures \
and in other_tables every other table it reads, as schema.table, and the \
Term it belongs to exactly as listed under its table (empty when none fits). \
A statement that only says what to check or how to read a table defines no \
query: return an empty list then, as you should whenever in doubt."""

_TERM_SYSTEM = """\
You rewrite the description of a Term (a business concept) in a semantic \
layer so that it states the data owner's definitions. Keep what the current \
description says unless a definition contradicts it, and add what the \
definitions say about the Term's table and the columns it is defined by. At \
most three sentences; nothing beyond the description and the definitions."""

_ATTRIBUTE_SYSTEM = """\
You rewrite the description of a column in a semantic layer so that it \
states the data owner's definitions of it. Keep what the current description \
says unless a definition contradicts it. One sentence of at most 30 words; \
nothing beyond the description and the definitions."""

_TABLE_ATTRIBUTES_SYSTEM = """\
You are given the data owner's definitions for a whole table in a semantic \
layer, and the current description of each of its columns. Return a new \
description only for each column whose description a definition changes \
(for example a unit, a currency, or what a value stands for); leave the \
others out, and return an empty list when no definition applies to any \
column. Keep what a current description says unless a definition \
contradicts it. One sentence of at most 30 words each; nothing beyond the \
description and the definitions."""


class _SqlAttribute(BaseModel):
    name: str = Field(description="Short name of a few words")
    description: str = Field(description="One sentence saying what it computes")
    expression: str = Field(description="A complete SELECT over the listed tables")
    table: str = Field(description="The table whose rows it measures, as schema.table")
    other_tables: list[str] = Field(
        default_factory=list,
        description="Every other table the query reads, as schema.table",
    )
    term: str = Field(default="", description="A Term listed under table, or empty")


class _Note(BaseModel):
    table: str = Field(description="schema.table")
    column: str = Field(default="", description="A column of that table, or empty")
    text: str


class _Classification(BaseModel):
    sql_attributes: list[_SqlAttribute] = Field(default_factory=list)
    notes: list[_Note] = Field(default_factory=list)


class _Description(BaseModel):
    description: str


class _Definitions(BaseModel):
    sql_attributes: list[_SqlAttribute] = Field(default_factory=list)


class _AttributeRewrite(BaseModel):
    attribute: str = Field(description="The attribute's name, exactly as listed")
    description: str


class _AttributeRewrites(BaseModel):
    rewrites: list[_AttributeRewrite] = Field(default_factory=list)


@dataclass
class _Column:
    id: str
    name: str
    attribute_ids: list[str]


@dataclass
class _Table:
    id: str
    schema_name: str
    name: str
    description: str
    columns: dict[str, _Column] = field(default_factory=dict)
    terms: list[dict[str, Any]] = field(default_factory=list)
    #: ``column -> table.column`` for each known reference out of the table.
    references: list[str] = field(default_factory=list)

    @property
    def qualified(self) -> str:
        return f"{self.schema_name}.{self.name}" if self.schema_name else self.name


class _Catalog:
    """The tables, columns and Terms of one database, looked up case-insensitively."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        terms: list[dict[str, Any]],
        fk_ends: Iterable[dict[str, Any]] = (),
    ) -> None:
        self.tables: dict[str, _Table] = {}
        for row in rows:
            table = self.tables.get(row["table_id"])
            if table is None:
                table = self.tables[row["table_id"]] = _Table(
                    id=row["table_id"],
                    schema_name=row.get("schema_name") or "",
                    name=row["table_name"],
                    description=row.get("table_description") or "",
                )
            if row.get("column_name"):
                table.columns[row["column_name"].lower()] = _Column(
                    row["column_id"],
                    row["column_name"],
                    list(row.get("attribute_ids") or []),
                )
        for term in terms:
            if term["table_id"] in self.tables:
                self.tables[term["table_id"]].terms.append(term)
        owner = {
            column.id: table
            for table in self.tables.values()
            for column in table.columns.values()
        }
        for end in fk_ends:
            if table := owner.get(end["source_column_id"]):
                table.references.append(
                    f"{end['source_column_name']} -> "
                    f"{end['target_table_name']}.{end['target_column_name']}"
                )
        self._by_name: dict[str, list[_Table]] = {}
        for table in self.tables.values():
            for key in {table.name.lower(), table.qualified.lower()}:
                self._by_name.setdefault(key, []).append(table)

    @classmethod
    def load(cls, database_name: str) -> _Catalog:
        rows = fetch_supplement_catalog(database_name)
        return cls(
            rows,
            fetch_table_terms({row["table_id"] for row in rows}),
            fetch_semantic_fk_ends(database_name),
        )

    def table(self, name: str) -> _Table | None:
        """The table named ``[schema.]table``; ``None`` when unknown or ambiguous."""
        matches = self._by_name.get(name.strip().strip('"`').lower(), [])
        return matches[0] if len(matches) == 1 else None

    def column(self, name: str) -> tuple[_Table, _Column] | None:
        """The table and column named ``[schema.]table.column``."""
        table_part, _, column_part = name.strip().rpartition(".")
        table = self.table(table_part) if table_part else None
        if table is None:
            return None
        column = table.columns.get(column_part.strip('"`').lower())
        return (table, column) if column else None

    def mentioned(self, text: str) -> set[str]:
        """Ids of the tables *text* names, or names a column only that table has.

        Only a column name that reads as an identifier counts: one like
        ``Capacity`` is as likely the English word.
        """
        words = {w.lower() for w in _WORD_RE.findall(text)}
        owners: dict[str, set[str]] = {}
        identifiers: set[str] = set()
        for table in self.tables.values():
            for name, column in table.columns.items():
                owners.setdefault(name, set()).add(table.id)
                if _IDENTIFIER_RE.search(column.name):
                    identifiers.add(name)
        named = {t.id for t in self.tables.values() if t.name.lower() in words}
        return named | {
            next(iter(ids))
            for name, ids in owners.items()
            if len(ids) == 1 and name in words and name in identifiers
        }

    def named_in(self, text: str) -> set[str]:
        """Ids of the tables *text* writes as ``schema.table``, alone or before a column."""
        lowered = text.lower()
        return {
            table.id
            for table in self.tables.values()
            if re.search(
                rf"(?<![\w.]){re.escape(table.qualified.lower())}(?!\w)", lowered
            )
        }

    def prompt(self, text: str, only: set[str] | None = None) -> str:
        """The catalog as the classifier reads it, tables and columns *text* names first.

        With *only*, just the tables of those ids.
        """
        words = {w.lower() for w in _WORD_RE.findall(text)}
        ordered = sorted(
            (t for t in self.tables.values() if only is None or t.id in only),
            key=lambda t: t.name.lower() not in words,
        )
        if len(ordered) > _MAX_PROMPT_TABLES:
            logger.warning(
                "Supplements: the classifier is shown %d of %d tables; tables "
                "the text names only through their columns may be among those "
                "left out",
                _MAX_PROMPT_TABLES,
                len(ordered),
            )
        lines = []
        for table in ordered[:_MAX_PROMPT_TABLES]:
            line = table.qualified
            if table.description:
                line += f" — {table.description[:_MAX_PROMPT_DESCRIPTION_CHARS]}"
            lines.append(line)
            names = sorted(
                (c.name for c in table.columns.values()),
                key=lambda name: name.lower() not in words,
            )[:_MAX_PROMPT_COLUMNS]
            if names:
                lines.append(f"  columns: {', '.join(names)}")
            if table.terms:
                lines.append(
                    f"  Terms: {', '.join(t['term_name'] for t in table.terms)}"
                )
            if table.references:
                lines.append(f"  references: {', '.join(table.references)}")
        return "\n".join(lines)


@dataclass
class _Pending:
    """One classified Supplement, waiting to be written.

    A Supplement resumed from a failed digest carries what that digest
    finished: the entry of each item it wrote or refused (``None`` for one
    to redo), the descriptions it rewrote, and in ``redo`` the table and
    column ids whose rewrite is still to do. A fresh one does everything.
    """

    prompt_id: str
    #: The text classified: the record applies only while it is still the text.
    content: str
    sql_attributes: list[_SqlAttribute]
    notes: list[dict[str, Any]]
    dropped: list[str]
    sql_done: list[dict[str, Any] | None] = field(default_factory=list)
    redescribed_before: list[str] = field(default_factory=list)
    redo: set[str] | None = None

    def __post_init__(self) -> None:
        self.sql_done += [None] * (len(self.sql_attributes) - len(self.sql_done))

    def note_keys(self) -> set[str]:
        """What its notes make rewrite, each by its key.

        A table id stands for the table's Terms, a column id for that column's
        attributes, and :func:`_attributes_key` of a table with a note on the
        whole table for the attributes of its other columns.
        """
        keys = {
            key
            for n in self.notes
            for key in (n["table_id"], n.get("column_id"))
            if key
        }
        return keys | {
            _attributes_key(n["table_id"]) for n in self.notes if not n.get("column_id")
        }

    def rewrite_keys(self) -> set[str]:
        """The table and column ids whose descriptions are still to rewrite."""
        return self.note_keys() if self.redo is None else self.redo & self.note_keys()


def _attributes_key(table_id: str) -> str:
    return f"attributes:{table_id}"


@dataclass
class SupplementDigestCounts:
    supplements: int = 0
    notes: int = 0
    sql_attributes: int = 0
    redescribed: int = 0


def remove_stale_supplements(database_name: str) -> None:
    """Remove what no Supplement's current text says, before the stages read the notes.

    That is everything of a deleted Supplement (:func:`remove_deleted_supplements`)
    and the notes in *database_name* of one whose current text it has not
    classified yet: they say what the old text did. A digest that failed after
    classifying keeps its notes, which are already the new text's.
    """
    remove_deleted_supplements()
    stale = [
        supplement["id"]
        for supplement in fetch_undigested_supplements(database_name)
        if (supplement.get("previous") or {}).get("pending") is None
    ]
    if not stale:
        return
    tables = {row["table_id"] for row in fetch_supplement_catalog(database_name)}
    for prompt_id in stale:
        replace_supplement_notes(prompt_id, tables, [])
    logger.info(
        "Supplements: cleared the notes of %d edited Supplement(s) in %r until "
        "their digest",
        len(stale),
        database_name,
    )


def remove_deleted_supplements() -> None:
    """Remove the notes and SqlAttributes of Supplements that were deleted.

    A SqlAttribute a person certified or edited is released from its
    Supplement first, and kept.
    """
    if released := unlink_curated_supplement_sql_attributes():
        logger.info(
            "Supplements: kept %d certified or edited SqlAttribute(s) apart from "
            "their Supplements",
            released,
        )
    if removed := delete_orphan_supplement_notes():
        logger.info("Supplements: removed %d note(s) of deleted Supplements", removed)
    orphans = fetch_orphan_supplement_sql_attributes()
    if removed := len(orphans) - len(_delete_sql_attributes(orphans)):
        logger.info(
            "Supplements: removed %d SqlAttribute(s) of deleted Supplements", removed
        )


def digest_supplements(database_name: str) -> SupplementDigestCounts:
    """Digest the Supplements *database_name* has not digested, and record each one.

    One whose last digest here failed after its classification resumes from
    it, without asking the model again.
    """
    counts = SupplementDigestCounts()
    remove_deleted_supplements()
    supplements = fetch_undigested_supplements(database_name)
    if not supplements:
        logger.info("Supplements: none to digest")
        return counts
    catalog = _Catalog.load(database_name)
    if not catalog.tables:
        logger.info("Supplements: %r has no tables yet", database_name)
        return counts
    logger.info("Supplements: digesting %d into %r", len(supplements), database_name)

    def classify(supplement: dict[str, Any]) -> _Pending | None:
        if is_cancelled():
            return None
        state = (supplement.get("previous") or {}).get("pending")
        try:
            if state is not None:
                return _resume(supplement, state, catalog)
            # Before the searches: they would show the old text's SQL
            # attributes as definitions, which the new drafts must not repeat.
            if failed := _delete_sql_attributes(
                fetch_supplement_sql_attributes(supplement["id"], database_name)
            ):
                mark_supplement_failed(
                    supplement["id"],
                    database_name,
                    supplement["content"],
                    "removing the SQL attributes of its earlier text failed: "
                    + ", ".join(failed),
                )
                return None
            return _classify(supplement, catalog, database_name)
        except Exception as exc:
            logger.exception("Supplements: classifying %s failed", supplement["id"])
            mark_supplement_failed(
                supplement["id"],
                database_name,
                supplement["content"],
                f"classification failed: {exc}",
            )
            return None

    pendings = [p for p in _map(classify, supplements) if p is not None]
    for pending in pendings:
        replace_supplement_notes(
            pending.prompt_id, catalog.tables, pending.notes, pending.content
        )
    if not pendings or is_cancelled():
        return counts
    redescribed, not_redescribed = _redescribe(pendings, catalog)

    def define(pending: _Pending) -> _Pending | None:
        if pending.redo is not None or is_cancelled():
            return pending
        if not pending.sql_attributes and len(_touched(pending, catalog)) < 2:
            return pending
        try:
            return _define(pending, catalog, database_name)
        except Exception as exc:
            logger.exception("Supplements: defining %s failed", pending.prompt_id)
            mark_supplement_failed(
                pending.prompt_id,
                database_name,
                pending.content,
                f"writing its SQL attributes failed: {exc}",
            )
            return None

    pendings = [p for p in _map(define, pendings) if p is not None]
    attribute_terms = fetch_attribute_terms(
        aid
        for table in catalog.tables.values()
        for column in table.columns.values()
        for aid in column.attribute_ids
    )

    written: set[str] = set()
    for pending in pendings:
        if is_cancelled():
            break
        sql_entries = []
        for attr, done in zip(pending.sql_attributes, pending.sql_done):
            query = _query_key(attr.expression)
            if done:
                entry = done
            elif query in written:
                entry = {
                    "name": attr.name,
                    "expression": attr.expression,
                    "error": "another Supplement's SQL attribute has this query",
                }
            else:
                entry = _attempt(
                    {"name": attr.name, "expression": attr.expression},
                    lambda attr=attr, pending=pending: _write_and_link(
                        attr, pending.prompt_id, catalog, attribute_terms, database_name
                    ),
                )
            if entry.get("id"):
                written.add(query)
            sql_entries.append(entry)
        names = set(pending.redescribed_before) | {
            name for key in pending.note_keys() for name in redescribed.get(key, [])
        }
        rewrites_left = pending.rewrite_keys() & not_redescribed
        undone = _undone(sql_entries, rewrites_left)
        if undone:
            mark_supplement_failed(
                pending.prompt_id,
                database_name,
                pending.content,
                "left undone, retried next compile: " + "; ".join(undone),
                _pending_state(pending, sql_entries, names, rewrites_left),
            )
            continue
        result: dict[str, Any] = {
            "database": database_name,
            "notes": [
                {
                    "table": catalog.tables[n["table_id"]].qualified,
                    "column": n.get("column_name"),
                    "text": n["text"],
                }
                for n in pending.notes
                if n["table_id"] in catalog.tables
            ],
            "sql_attributes": sql_entries,
            "redescribed": sorted(names),
            "dropped": pending.dropped,
        }
        if not mark_supplement_digested(
            pending.prompt_id, database_name, pending.content, result
        ):
            continue
        counts.supplements += 1
        counts.notes += len(result["notes"])
        counts.sql_attributes += sum(
            1
            for entry, done in zip(sql_entries, pending.sql_done)
            if done is None and entry.get("id")
        )
    counts.redescribed = len({name for names in redescribed.values() for name in names})
    logger.info(
        "Supplements digested: %d — %d note(s), %d SqlAttribute(s), "
        "%d description(s) rewritten",
        counts.supplements,
        counts.notes,
        counts.sql_attributes,
        counts.redescribed,
    )
    return counts


def _attempt(
    base: dict[str, Any], write: Callable[[], dict[str, Any]]
) -> dict[str, Any]:
    """The entry *write* returns; *base* marked for retry when it raises."""
    try:
        return write()
    except Exception as exc:
        logger.exception("Supplements: writing %s failed", base)
        return {**base, "error": f"writing failed: {exc}", "retry": True}


def _write_and_link(
    attr: _SqlAttribute,
    prompt_id: str,
    catalog: _Catalog,
    attribute_terms: dict[str, str],
    database_name: str,
) -> dict[str, Any]:
    """Write the SqlAttribute and link it to its Supplement, or neither.

    The embedding is written by another engine, so a failed link deletes it
    before the transaction rolls the attribute back.
    """
    with write_transaction():
        entry = _write_sql_attribute(attr, catalog, attribute_terms, database_name)
        if entry.get("id"):
            try:
                link_supplement_sql_attribute(prompt_id, database_name, entry["id"])
            except Exception:
                get_semantic_vdb().delete_by_id(entry["id"])
                raise
    return entry


def _delete_sql_attributes(attribute_ids: list[str]) -> list[str]:
    """Delete the SqlAttributes, with their embeddings; returns the ids that failed.

    One a person curated meanwhile is kept. The embedding goes first: should
    the row then stay, its link to the Supplement stays too, and a later
    digest retries.
    """
    failed = []
    for attribute_id in attribute_ids:
        try:
            with write_transaction():
                if lock_uncurated_sql_attribute(attribute_id):
                    get_semantic_vdb().delete_by_id(attribute_id)
                    delete_sql_attribute_node(attribute_id)
        except Exception:
            logger.exception(
                "Supplements: deleting SqlAttribute %s failed", attribute_id
            )
            failed.append(attribute_id)
    return failed


def _query_key(expression: str) -> str:
    """*expression* without its output aliases, formatting, or keyword and identifier case.

    String literals and cast types are kept: ``zone = 'US'`` and ``zone =
    'us'`` are different queries. Only the outer query's aliases go; those of
    a subquery name the columns the outer one reads. SQL that does not parse
    only loses its spacing.
    """
    try:
        tree = sqlglot.parse_one(expression)
    except SQL_ERRORS:
        return " ".join(expression.split())
    if isinstance(tree, exp.Select):
        tree = tree.copy()
        tree.set(
            "expressions",
            [e.this if isinstance(e, exp.Alias) else e for e in tree.expressions],
        )
    return tree.sql(normalize=True)


def _undone(sql_entries: list[dict[str, Any]], rewrites_left: set[str]) -> list[str]:
    """What the digest could not do yet and a later compile may."""
    undone = [
        f"SQL attribute {a['name']!r}: {a['error']}"
        for a in sql_entries
        if a.get("retry")
    ]
    if rewrites_left:
        undone.append("a description rewrite failed")
    return undone


def _pending_state(
    pending: _Pending,
    sql_entries: list[dict[str, Any]],
    redescribed: set[str],
    rewrites_left: set[str],
) -> dict[str, Any]:
    """What a retry of *pending* resumes from; see :func:`_resume`."""

    def finished(entry: dict[str, Any]) -> dict[str, Any] | None:
        return None if entry.get("retry") else entry

    return {
        "notes": pending.notes,
        "dropped": pending.dropped,
        "sql_attributes": [
            {"item": attr.model_dump(), "entry": finished(entry)}
            for attr, entry in zip(pending.sql_attributes, sql_entries)
        ],
        "redescribed": sorted(redescribed),
        "redo": sorted(rewrites_left),
    }


def _resume(
    supplement: dict[str, Any], state: dict[str, Any], catalog: _Catalog
) -> _Pending:
    """Rebuild a failed digest's :class:`_Pending` from what :func:`_pending_state` saved.

    Notes on a table or column no longer in the catalog are dropped.
    """
    column_ids = {
        column.id
        for table in catalog.tables.values()
        for column in table.columns.values()
    }
    notes, dropped = [], list(state.get("dropped", []))
    for note in state.get("notes", []):
        if note["table_id"] in catalog.tables and (
            not note.get("column_id") or note["column_id"] in column_ids
        ):
            notes.append(note)
        else:
            dropped.append(f"note on {note.get('column_name') or note['table_id']}")
    sql = state.get("sql_attributes", [])
    return _Pending(
        supplement["id"],
        supplement["content"],
        [_SqlAttribute.model_validate(s["item"]) for s in sql],
        notes,
        dropped,
        sql_done=[s.get("entry") for s in sql],
        redescribed_before=list(state.get("redescribed", [])),
        redo=set(state.get("redo", [])),
    )


def _map(work: Callable[[Any], Any], items: list[Any]) -> list[Any]:
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(items))) as pool:
        return list(pool.map(work, items))


def _look_up(text: str, database_name: str) -> str:
    """What the information view of ``retrieve`` shows for *text*.

    Searched whole and then sentence by sentence — one search over a
    paragraph blurs what each sentence is about — with the repeats left out
    and the whole cut to :data:`_MAX_LOOKUP_CHARS`.
    """
    ctx = ToolContext(
        connectors=[],
        database_name=database_name,
        calculation_answers=False,
        question=text,
    )
    sentences = [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]
    blocks: list[str] = []
    for query in dict.fromkeys([text, *sentences]):
        found = information(ctx, query)
        if found.startswith("No matches"):
            continue
        for block in found.split("\n\n"):
            if block not in blocks and not block.startswith("… "):
                blocks.append(block)
    shown = "\n\n".join(blocks)
    if len(shown) > _MAX_LOOKUP_CHARS:
        shown = shown[: shown.rfind("\n\n", 0, _MAX_LOOKUP_CHARS)] + "\n\n…"
    return shown


def _ask(system: str, sections: dict[str, str], schema: type[BaseModel]) -> Any:
    result = invoke_with_structured_output(
        get_llm_client(temperature=0.0, max_tokens=4096),
        [
            SystemMessage(content=system),
            HumanMessage(
                content="\n\n".join(
                    f"{title}:\n{body}" for title, body in sections.items()
                )
            ),
        ],
        schema,
    )
    if result is None:
        raise RuntimeError("the model returned no structured result")
    return result


def _classify(
    supplement: dict[str, Any], catalog: _Catalog, database_name: str
) -> _Pending:
    """The first phase: what the Supplement says, read against what the catalog shows for it."""
    text = supplement["content"].strip()
    found = _look_up(text, database_name)
    tables = catalog.mentioned(text) | catalog.named_in(found)
    result = _ask(
        _CLASSIFY_SYSTEM,
        {
            "Statement": text,
            "What a search of the semantic layer found": found or "(nothing)",
            "Tables": catalog.prompt(text, tables or None),
        },
        _Classification,
    )
    return _resolve(supplement, result, catalog)


def _define(pending: _Pending, catalog: _Catalog, database_name: str) -> _Pending:
    """The second phase: the Supplement's SQL attributes, over every note stored now.

    Asked for a Supplement whose first phase drafted a query or that is about
    several tables, where a computation across them is easily read as
    guidance. The search runs again: the first phase rewrote descriptions.
    """
    text = pending.content.strip()
    found = _look_up(text, database_name)
    tables = catalog.named_in(found) | _touched(pending, catalog)
    notes = fetch_notes_for_tables(tables)
    result = _ask(
        _DEFINE_SYSTEM,
        {
            "Statement": text,
            "What a search of the semantic layer found": found or "(nothing)",
            "Notes from the data owner": "\n".join(
                f"{catalog.tables[table_id].qualified} {note_line(note)}"
                for table_id, table_notes in sorted(notes.items())
                if table_id in catalog.tables
                for note in table_notes
            )
            or "(none)",
            "Tables": catalog.prompt(text, tables),
            "Drafts": "\n".join(
                json.dumps(attr.model_dump()) for attr in pending.sql_attributes
            )
            or "(none)",
        },
        _Definitions,
    )
    kept, dropped = _resolve_sql(result.sql_attributes, catalog)
    return dataclasses.replace(
        pending,
        sql_attributes=kept,
        sql_done=[],
        dropped=pending.dropped + dropped,
    )


def _parsed(expression: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(expression)
    except SQL_ERRORS:
        return None


def _tables_read(attr: _SqlAttribute, catalog: _Catalog) -> set[str]:
    """Ids of the tables the attribute names and those its SQL reads."""
    names = [attr.table, *attr.other_tables]
    if (tree := _parsed(attr.expression)) is not None:
        ctes = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
        names += [
            f"{t.db}.{t.name}" if t.db else t.name
            for t in tree.find_all(exp.Table)
            if t.name.lower() not in ctes
        ]
    return {table.id for name in names if (table := catalog.table(name))}


def _columns_read(expression: str) -> set[str]:
    """The column names *expression* reads, lowercased; its words when it does not parse."""
    if (tree := _parsed(expression)) is None:
        return {w.lower() for w in _WORD_RE.findall(expression)}
    return {column.name.lower() for column in tree.find_all(exp.Column)}


def _touched(pending: _Pending, catalog: _Catalog) -> set[str]:
    """Ids of the tables a Supplement is about: those it names and those its items are on."""
    touched = catalog.mentioned(pending.content) | {
        n["table_id"] for n in pending.notes
    }
    for attr in pending.sql_attributes:
        touched |= _tables_read(attr, catalog)
    return touched


def _resolve(
    supplement: dict[str, Any], result: _Classification, catalog: _Catalog
) -> _Pending:
    """Keep the items whose names are in *catalog*; list the others in ``dropped``."""
    dropped: list[str] = []

    notes: dict[tuple[str, str | None], dict[str, Any]] = {}
    for note in result.notes:
        text = note.text.strip()
        table = catalog.table(note.table)
        column = table.columns.get(note.column.strip('"`').lower()) if table else None
        if not text:
            continue
        if table is None or (note.column.strip() and column is None):
            dropped.append(f"note on {note.table}.{note.column}".rstrip("."))
            continue
        key = (table.id, column.id if column else None)
        if key in notes:
            notes[key]["text"] += " " + text
        else:
            notes[key] = {
                "table_id": table.id,
                "column_id": column.id if column else None,
                "column_name": column.name if column else None,
                "text": text,
            }

    sql_attributes, sql_dropped = _resolve_sql(result.sql_attributes, catalog)
    dropped += sql_dropped

    return _Pending(
        supplement["id"],
        supplement["content"],
        sql_attributes,
        list(notes.values()),
        dropped,
    )


def _resolve_sql(
    attrs: list[_SqlAttribute], catalog: _Catalog
) -> tuple[list[_SqlAttribute], list[str]]:
    """The SQL attributes worth writing, and the others as dropped.

    Dropped are a query reading a table not in *catalog*, one that only
    selects rows, and one with the name of an earlier one.
    """
    kept, dropped, names = [], [], set()
    for attr in attrs:
        tables = [attr.table, *attr.other_tables]
        name = attr.name.strip().lower()
        if not attr.expression.strip() or any(catalog.table(t) is None for t in tables):
            dropped.append(f"SQL attribute {attr.name!r} on {', '.join(tables)}")
        elif _ROW_FILTER_RE.match(attr.expression):
            dropped.append(f"SQL attribute {attr.name!r}: a filter, not a value")
        elif name in names:
            dropped.append(f"SQL attribute {attr.name!r}: repeated")
        else:
            names.add(name)
            kept.append(attr)
    return kept, dropped


def _term_for(
    attr: _SqlAttribute, table: _Table, attribute_terms: dict[str, str]
) -> dict[str, Any] | None:
    """The named Term, else the table's Term owning most of the columns the query reads."""
    if not table.terms:
        return None
    named = attr.term.strip().lower()
    for term in table.terms:
        if named and term["term_name"].lower() == named:
            return term
    owned = {term["term_id"] for term in table.terms}
    read = Counter(
        attribute_terms[aid]
        for name in _columns_read(attr.expression)
        if (column := table.columns.get(name))
        for aid in column.attribute_ids
        if attribute_terms.get(aid) in owned
    )
    if read:
        best = read.most_common(1)[0][0]
        return next(term for term in table.terms if term["term_id"] == best)
    return table.terms[0]


def _write_sql_attribute(
    attr: _SqlAttribute,
    catalog: _Catalog,
    attribute_terms: dict[str, str],
    database_name: str,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": attr.name,
        "expression": attr.expression,
        "tables": sorted(
            catalog.tables[table_id].qualified
            for table_id in _tables_read(attr, catalog)
        ),
    }
    table = catalog.table(attr.table)
    if table is None:
        entry["error"] = f"{attr.table} is no longer in the catalog"
        return entry
    term = _term_for(attr, table, attribute_terms)
    if term is None:
        entry["error"] = f"{attr.table} has no Term"
        entry["retry"] = True
        return entry
    entry["term"] = term["term_name"]
    try:
        created = create_sql_attribute(
            name=attr.name,
            description=attr.description,
            expression=attr.expression,
            term_id=term["term_id"],
            connector=database_name,
            source=SQL_ATTR_SOURCE_SUPPLEMENT,
        )
    except (
        SqlAttributeNameConflict,
        SqlAttributeExpressionConflict,
        SqlAttributeSqlError,
    ) as exc:
        logger.info("Supplements: SqlAttribute %r not written: %s", attr.name, exc)
        entry["error"] = str(exc)
        return entry
    entry["id"] = created["id"]
    return entry


def _redescribe(
    pendings: list[_Pending], catalog: _Catalog
) -> tuple[dict[str, list[str]], set[str]]:
    """Rewrite the descriptions the compile wrote without the notes.

    Those are the Terms of noted tables, the
    described attributes of noted columns, and — for a note on a whole table —
    the described attributes of the table's other columns, rewritten in
    batches of :data:`_MAX_PROMPT_COLUMNS` where the note changes them. A
    certified or person-edited attribute gets a suggestion instead; such a
    Term is left alone. Returns the names rewritten, by the key (see
    :meth:`_Pending.note_keys`) of what caused it, and the keys whose rewrite
    failed or was cancelled. A Supplement resumed from a failed digest only
    redoes what failed.
    """
    keys = set().union(*(p.rewrite_keys() for p in pendings))
    if not keys:
        return {}, set()
    all_noted_columns = {
        n["column_id"] for p in pendings for n in p.notes if n.get("column_id")
    }
    noted_tables = keys & catalog.tables.keys()
    noted_columns = keys & all_noted_columns
    whole_tables = [t for t in catalog.tables if _attributes_key(t) in keys]
    notes = fetch_notes_for_tables({n["table_id"] for p in pendings for n in p.notes})
    jobs: list[tuple[str, str, Any]] = [
        ("term", table_id, term)
        for table_id in noted_tables
        for term in catalog.tables[table_id].terms
    ]
    jobs += [
        ("attribute", attr["column_id"], attr)
        for attr in fetch_attributes_of_columns(noted_columns)
    ]
    for table_id in whole_tables:
        others = [
            attr
            for attr in fetch_attributes_of_columns(
                c.id for c in catalog.tables[table_id].columns.values()
            )
            if attr["column_id"] not in noted_columns
        ]
        jobs += [
            (
                "attributes",
                _attributes_key(table_id),
                others[i : i + _MAX_PROMPT_COLUMNS],
            )
            for i in range(0, len(others), _MAX_PROMPT_COLUMNS)
        ]
    if not jobs:
        return {}, set()

    def run(job: tuple[str, str, Any]) -> tuple[str, list[str], bool]:
        """The job's key, the names rewritten, and whether it finished."""
        kind, key, item = job
        if is_cancelled():
            return key, [], False
        try:
            if kind == "term":
                name = _redescribe_term(item, catalog.tables[key], notes.get(key, []))
                names = [name] if name else []
            elif kind == "attribute":
                name = _redescribe_attribute(item, notes.get(item["table_id"], []))
                names = [name] if name else []
            else:
                table = catalog.tables[item[0]["table_id"]]
                names = _redescribe_table_attributes(
                    item, table, notes.get(table.id, [])
                )
        except Exception:
            logger.exception("Supplements: rewriting a %s description failed", kind)
            return key, [], False
        return key, names, True

    rewritten: dict[str, list[str]] = {}
    failed: set[str] = set()
    with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(jobs))) as pool:
        for key, names, finished in pool.map(run, jobs):
            if not finished:
                failed.add(key)
            elif names:
                rewritten.setdefault(key, []).extend(names)
    return rewritten, failed


class _NoRewrite(RuntimeError):
    """The model returned no description."""


def _redescribe_term(
    term: dict[str, Any], table: _Table, notes: list[dict[str, Any]]
) -> str | None:
    if term.get("description_certified") or term.get("edited"):
        logger.info(
            "Supplements: Term %r has a certified or edited description; not rewritten",
            term["term_name"],
        )
        return None
    text = _rewrite(
        _TERM_SYSTEM,
        f"Term: {term['term_name']}\nTable: {table.qualified}\n"
        f"Current description: {term.get('term_description') or '(none)'}\n"
        "Definitions from the data owner:\n" + "\n".join(note_line(n) for n in notes),
    )
    if not set_term_description(term["term_id"], text):
        logger.info(
            "Supplements: Term %r was certified or edited meanwhile; not rewritten",
            term["term_name"],
        )
        return None
    refresh_term_embeddings(term["term_id"], refresh_dependent_attrs=False)
    return term["term_name"]


def _redescribe_attribute(
    attr: dict[str, Any], notes: list[dict[str, Any]]
) -> str | None:
    own = [
        n
        for n in notes
        if not n.get("column_id") or n["column_id"] == attr["column_id"]
    ]
    text = _rewrite(
        _ATTRIBUTE_SYSTEM,
        f"Column: {attr['table_name']}.{attr['column_name']}"
        + (f" (Term {attr['term_name']})" if attr.get("term_name") else "")
        + f"\nCurrent description: {attr['description']}\n"
        "Definitions from the data owner:\n" + "\n".join(note_line(n) for n in own),
    )
    if (
        attr.get("certified")
        or attr.get("edited")
        or not set_attribute_description(attr["attribute_id"], text)
    ):
        set_attribute_description_suggestion(attr["attribute_id"], text)
        return None
    return attr["attribute_name"]


def _redescribe_table_attributes(
    attrs: list[dict[str, Any]], table: _Table, notes: list[dict[str, Any]]
) -> list[str]:
    """Rewrite the descriptions of *attrs* that the notes on the whole *table* change.

    One model call for all of them; returns the names rewritten. A certified
    or person-edited attribute gets a suggestion instead.
    """
    table_notes = [n for n in notes if not n.get("column_id")]
    by_name = {attr["attribute_name"]: attr for attr in attrs}
    result = invoke_with_structured_output(
        get_llm_client(temperature=0.0, max_tokens=4096),
        [
            SystemMessage(content=_TABLE_ATTRIBUTES_SYSTEM),
            HumanMessage(
                content=f"Table: {table.qualified}\n"
                "Definitions from the data owner:\n"
                + "\n".join(note_line(n) for n in table_notes)
                + "\n\nColumns:\n"
                + "\n".join(
                    f"- {attr['attribute_name']} ({attr['column_name']}): "
                    f"{attr['description']}"
                    for attr in attrs
                )
            ),
        ],
        _AttributeRewrites,
    )
    if result is None:
        raise _NoRewrite
    names = []
    for rewrite in result.rewrites:
        attr = by_name.get(rewrite.attribute.strip())
        text = rewrite.description.strip()
        if attr is None or not text or text == attr["description"]:
            continue
        if (
            attr.get("certified")
            or attr.get("edited")
            or not set_attribute_description(attr["attribute_id"], text)
        ):
            set_attribute_description_suggestion(attr["attribute_id"], text)
            continue
        names.append(attr["attribute_name"])
    return names


def _rewrite(system: str, prompt: str) -> str:
    """The rewritten description; raises :class:`_NoRewrite` when the model gave none."""
    result = invoke_with_structured_output(
        get_llm_client(temperature=0.0, max_tokens=1024),
        [SystemMessage(content=system), HumanMessage(content=prompt)],
        _Description,
    )
    text = (result.description if result else "").strip()
    if not text:
        raise _NoRewrite
    return text
