# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Digest Supplements into the semantic layer — the last stage of a compile.

A Supplement is a name and a definition a data owner wrote in the Supplements
list of the Semantic Input page (``frontend.acronyms``), read as the statement
``name: description``. The chat agent reads every Supplement verbatim; the
digest turns the ones not yet digested into what the layer stores:

- **SQL attributes** — a value the statement defines (a measure or a ratio
  over the values it groups), written as a query over the tables it
  needs — joined when it needs several — and linked to a Term of the table
  whose rows it measures;
- **notes** — what the statement says a table or column means. They are
  stored as ``supplement_note`` rows and never rewrite a description: they
  are shown beside it wherever it is embedded or shown to the SQL agent
  (:func:`auto_ontology.semantic.supplement_notes.with_notes`). A note that
  contradicts a description a person certified or edited is not stored.

:func:`digest_supplements` runs once the rest of the compile is done, so
every table has its Terms, descriptions and embeddings. It finds what a
Supplement is about the way the SQL agent would, through the information
view of ``retrieve``, and works in two phases. The first classifies each
Supplement, checks its notes against the curated descriptions, stores them
and re-embeds the Terms of the tables they are on. The second writes each Supplement's SQL attributes over what the catalog shows
after that, with every Supplement's notes on the tables involved, so one
Supplement's definitions (which tiers are paid, a table's grain) reach the
queries another one defines. Then each Supplement is recorded as digested
by this database.

Each database digests a Supplement once per text, so one naming tables of
two databases is digested by the compile of each. A digest records the
tables the Supplement named that the catalog lacked; once one of them is in
the catalog, the database digests the Supplement again. The digest of a new text
first removes the SQL attributes the old one wrote in that database, before
it searches the catalog, and the next digest removes those of a deleted
Supplement; one a person certified or edited is kept. Deleting a Supplement
deletes its notes at the next compile. A Supplement whose digest left
something undone — an SQL attribute whose table has no Term, a contradiction
check that failed — is recorded as failed instead, with its classification
and what it finished, and the next compile resumes from there: it asks the
model nothing but what was left undone.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
from collections import Counter, defaultdict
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
    clear_supplement_digest,
    delete_orphan_supplement_notes,
    fetch_attribute_terms,
    fetch_curated_attributes_of_columns,
    fetch_digested_supplements_with_missing_tables,
    fetch_notes_for_tables,
    fetch_orphan_supplement_sql_attributes,
    fetch_supplement_catalog,
    fetch_supplement_sql_attributes,
    fetch_table_terms,
    fetch_undigested_supplements,
    hide_supplement_note,
    link_supplement_sql_attribute,
    lock_uncurated_sql_attribute,
    mark_supplement_digested,
    mark_supplement_failed,
    replace_supplement_notes,
    term_reembed_lock,
    unlink_curated_supplement_sql_attributes,
)
from auto_ontology.dal.terms import fetch_term_and_column_attributes_for_embedding
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.information import information
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.constants import (
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_TERM,
    SQL_ATTR_SOURCE_SUPPLEMENT,
)
from auto_ontology.semantic.embed import SemanticEmbedder, build_semantic_embedder
from auto_ontology.semantic.supplement_notes import note_line
from auto_ontology.server.sql_attributes.service import (
    SqlAttributeExpressionConflict,
    SqlAttributeNameConflict,
    SqlAttributeSqlError,
    create_sql_attribute,
)
from auto_ontology.utils.sql_equivalence import SQL_ERRORS
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    invoke_with_structured_output,
)
from auto_ontology.vdb import get_semantic_vdb
from auto_ontology.vdb.records import to_vdb_records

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

_CONTRADICTION_SYSTEM = """\
You check definitions a data owner wrote against descriptions a person \
certified or wrote in a semantic layer. Each definition is numbered and \
listed with the descriptions of what it is about. Return the numbers of \
the definitions that contradict one of their descriptions: that say the \
opposite, or give the same thing another meaning, unit or value. A \
definition that adds to a description, narrows it, or speaks of what the \
description does not mention does not contradict it. Return an empty list \
when none does."""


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


class _Definitions(BaseModel):
    sql_attributes: list[_SqlAttribute] = Field(default_factory=list)


class _Contradictions(BaseModel):
    notes: list[int] = Field(
        default_factory=list,
        description="The numbers of the definitions that contradict a description",
    )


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
    finished: whether its notes were checked against the curated descriptions
    and stored, its SQL attributes defined, and the entry of each item it
    wrote or refused (``None`` for one to redo). A fresh one does everything.
    """

    prompt_id: str
    #: The text classified: the record applies only while it is still the text.
    content: str
    sql_attributes: list[_SqlAttribute]
    notes: list[dict[str, Any]]
    dropped: list[str]
    sql_done: list[dict[str, Any] | None] = field(default_factory=list)
    checked: bool = False
    #: Stored notes are left as they are: rewriting them would bring a note
    #: back on the pages a person removed it from.
    notes_stored: bool = False
    defined: bool = False
    #: Tables the Supplement names that the catalog lacks, as it names them.
    missing_tables: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.sql_done += [None] * (len(self.sql_attributes) - len(self.sql_done))


@dataclass
class SupplementDigestCounts:
    supplements: int = 0
    notes: int = 0
    sql_attributes: int = 0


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
    touched: set[str] = set()
    for prompt_id in stale:
        touched |= replace_supplement_notes(prompt_id, tables, [])
    reembed_tables(touched)
    logger.info(
        "Supplements: cleared the notes of %d edited Supplement(s) in %r until "
        "their digest",
        len(stale),
        database_name,
    )


def remove_supplement_note(note_id: str, page_id: str) -> dict[str, Any] | None:
    """Remove a note a person rejected from one page; ``None`` when there is no such note.

    Returns ``table_id`` and ``deleted``: removed from the last of its pages,
    the note is deleted, and the Terms of its table, which embed its notes,
    need :func:`reembed_tables`. Raises ``ValueError`` when the note does not
    show on that page.
    """
    removed = hide_supplement_note(note_id, page_id)
    if removed is not None:
        logger.info(
            "Supplements: removed note %s from page %s%s",
            note_id,
            page_id,
            ", its last; deleted it" if removed["deleted"] else "",
        )
    return removed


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
        logger.info(
            "Supplements: removed %d note(s) of deleted Supplements", len(removed)
        )
        reembed_tables(removed)
    orphans = fetch_orphan_supplement_sql_attributes()
    if removed := len(orphans) - len(_delete_sql_attributes(orphans)):
        logger.info(
            "Supplements: removed %d SqlAttribute(s) of deleted Supplements", removed
        )


def _redigest_where_tables_appeared(database_name: str) -> None:
    """Digest again each Supplement whose digest here named a table the catalog lacked and now has.

    Its record for *database_name* is cleared, so the digest takes it as a
    new text: what it wrote here is replaced.
    """
    waiting = fetch_digested_supplements_with_missing_tables(database_name)
    if not waiting:
        return
    catalog = _Catalog.load(database_name)
    for row in waiting:
        found = [name for name in row["missing_tables"] if catalog.table(name)]
        if found and clear_supplement_digest(row["id"], database_name):
            logger.info(
                "Supplements: %s named %s, now in %r; digesting it again",
                row["id"],
                ", ".join(found),
                database_name,
            )


def digest_supplements(database_name: str) -> SupplementDigestCounts:
    """Digest the Supplements *database_name* has not digested, and record each one.

    One whose last digest here failed after its classification resumes from
    it, without asking the model again.
    """
    counts = SupplementDigestCounts()
    remove_deleted_supplements()
    _redigest_where_tables_appeared(database_name)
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
                pending = _resume(supplement, state, catalog)
            # Before the searches: they would show the old text's SQL
            # attributes as definitions, which the new drafts must not repeat.
            elif failed := _delete_sql_attributes(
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
            else:
                pending = _classify(supplement, catalog, database_name)
        except Exception as exc:
            logger.exception("Supplements: classifying %s failed", supplement["id"])
            mark_supplement_failed(
                supplement["id"],
                database_name,
                supplement["content"],
                f"classification failed: {exc}",
            )
            return None
        if pending.checked:
            return pending
        try:
            return _drop_contradictions(pending, catalog)
        except Exception as exc:
            logger.exception(
                "Supplements: checking the notes of %s failed", pending.prompt_id
            )
            # The notes of an earlier text must not stay shown meanwhile.
            reembed_tables(
                replace_supplement_notes(
                    pending.prompt_id, catalog.tables, [], pending.content
                )
            )
            mark_supplement_failed(
                pending.prompt_id,
                database_name,
                pending.content,
                f"checking its notes against the curated descriptions failed: {exc}",
                _pending_state(pending, pending.sql_done),
            )
            return None

    pendings = [p for p in _map(classify, supplements) if p is not None]
    touched: set[str] = set()
    for pending in pendings:
        if not pending.notes_stored:
            touched |= replace_supplement_notes(
                pending.prompt_id, catalog.tables, pending.notes, pending.content
            )
    reembed_tables(touched)
    pendings = [dataclasses.replace(p, notes_stored=True) for p in pendings]
    if not pendings or is_cancelled():
        return counts

    def define(pending: _Pending) -> _Pending | None:
        if pending.defined or is_cancelled():
            return pending
        if not pending.sql_attributes and len(_touched(pending, catalog)) < 2:
            return dataclasses.replace(pending, defined=True)
        try:
            return dataclasses.replace(
                _define(pending, catalog, database_name), defined=True
            )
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
        undone = _undone(sql_entries)
        if undone:
            mark_supplement_failed(
                pending.prompt_id,
                database_name,
                pending.content,
                "left undone, retried next compile: " + "; ".join(undone),
                _pending_state(pending, sql_entries),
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
            "dropped": pending.dropped,
        }
        if pending.missing_tables:
            result["missing_tables"] = pending.missing_tables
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
    logger.info(
        "Supplements digested: %d — %d note(s), %d SqlAttribute(s)",
        counts.supplements,
        counts.notes,
        counts.sql_attributes,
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


def _undone(sql_entries: list[dict[str, Any]]) -> list[str]:
    """What the digest could not do yet and a later compile may."""
    return [
        f"SQL attribute {a['name']!r}: {a['error']}"
        for a in sql_entries
        if a.get("retry")
    ]


def _pending_state(
    pending: _Pending, sql_entries: list[dict[str, Any] | None]
) -> dict[str, Any]:
    """What a retry of *pending* resumes from; see :func:`_resume`."""

    def finished(entry: dict[str, Any] | None) -> dict[str, Any] | None:
        return None if entry is None or entry.get("retry") else entry

    return {
        "notes": pending.notes,
        "dropped": pending.dropped,
        "sql_attributes": [
            {"item": attr.model_dump(), "entry": finished(entry)}
            for attr, entry in zip(pending.sql_attributes, sql_entries)
        ],
        "checked": pending.checked,
        "notes_stored": pending.notes_stored,
        "defined": pending.defined,
        "missing_tables": pending.missing_tables,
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
        checked=state.get("checked", True),
        notes_stored=state.get("notes_stored", False),
        defined=state.get("defined", True),
        missing_tables=list(state.get("missing_tables", [])),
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
    guidance. The search runs again: the first phase stored notes.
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
    kept, dropped, missing = _resolve_sql(result.sql_attributes, catalog)
    return dataclasses.replace(
        pending,
        sql_attributes=kept,
        sql_done=[],
        dropped=pending.dropped + dropped,
        missing_tables=_unique(pending.missing_tables + missing),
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
    missing: list[str] = []

    notes: dict[tuple[str, str | None], dict[str, Any]] = {}
    for note in result.notes:
        text = note.text.strip()
        table = catalog.table(note.table)
        column = table.columns.get(note.column.strip('"`').lower()) if table else None
        if not text:
            continue
        if table is None:
            missing.append(note.table)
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

    sql_attributes, sql_dropped, sql_missing = _resolve_sql(
        result.sql_attributes, catalog
    )
    dropped += sql_dropped

    return _Pending(
        supplement["id"],
        supplement["content"],
        sql_attributes,
        list(notes.values()),
        dropped,
        missing_tables=_unique(missing + sql_missing),
    )


def _unique(names: list[str]) -> list[str]:
    """*names* stripped, without repeats in any case, in order."""
    seen: dict[str, str] = {}
    for name in names:
        if (name := name.strip()) and name.lower() not in seen:
            seen[name.lower()] = name
    return list(seen.values())


def _resolve_sql(
    attrs: list[_SqlAttribute], catalog: _Catalog
) -> tuple[list[_SqlAttribute], list[str], list[str]]:
    """The SQL attributes worth writing, the others as dropped, and the tables missing.

    Dropped are a query reading a table not in *catalog* (the table is then
    missing), one that only selects rows, and one with the name of an
    earlier one.
    """
    kept, dropped, missing, names = [], [], [], set()
    for attr in attrs:
        tables = [attr.table, *attr.other_tables]
        name = attr.name.strip().lower()
        absent = [t for t in tables if catalog.table(t) is None]
        missing += absent
        if not attr.expression.strip() or absent:
            dropped.append(f"SQL attribute {attr.name!r} on {', '.join(tables)}")
        elif _ROW_FILTER_RE.match(attr.expression):
            dropped.append(f"SQL attribute {attr.name!r}: a filter, not a value")
        elif name in names:
            dropped.append(f"SQL attribute {attr.name!r}: repeated")
        else:
            names.add(name)
            kept.append(attr)
    return kept, dropped, missing


def _curated_descriptions(pending: _Pending, catalog: _Catalog) -> list[list[str]]:
    """For each note, the descriptions a person certified or edited of what it is on.

    A table note is on the table's Terms, a column note on the column's
    attributes.
    """
    attributes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for attr in fetch_curated_attributes_of_columns(
        {n["column_id"] for n in pending.notes if n.get("column_id")}
    ):
        attributes[attr["column_id"]].append(attr)
    described = []
    for note in pending.notes:
        if note.get("column_id"):
            described.append(
                [
                    f"attribute {a['attribute_name']}: {a['description']}"
                    for a in attributes.get(note["column_id"], [])
                ]
            )
        else:
            described.append(
                [
                    f"Term {term['term_name']}: {term['term_description']}"
                    for term in catalog.tables[note["table_id"]].terms
                    if (term.get("description_certified") or term.get("edited"))
                    and (term.get("term_description") or "").strip()
                ]
            )
    return described


def _note_place(note: dict[str, Any], catalog: _Catalog) -> str:
    table = catalog.tables[note["table_id"]].qualified
    return f"{table}.{note['column_name']}" if note.get("column_name") else table


def _drop_contradictions(pending: _Pending, catalog: _Catalog) -> _Pending:
    """*pending* without the notes that contradict a description a person certified or edited.

    One model call for all the notes, none when no note is on anything curated.
    """
    described = _curated_descriptions(pending, catalog)
    asked = [i for i, descriptions in enumerate(described, 1) if descriptions]
    contradicting: set[int] = set()
    if asked:
        result = _ask(
            _CONTRADICTION_SYSTEM,
            {
                "Definitions": "\n\n".join(
                    f"{i}. On {_note_place(pending.notes[i - 1], catalog)}: "
                    f"{pending.notes[i - 1]['text']}\n"
                    + "\n".join(f"   - {d}" for d in described[i - 1])
                    for i in asked
                )
            },
            _Contradictions,
        )
        contradicting = set(result.notes) & set(asked)
    notes, dropped = [], list(pending.dropped)
    for i, note in enumerate(pending.notes, 1):
        if i in contradicting:
            dropped.append(
                f"note on {_note_place(note, catalog)}: contradicts a certified "
                "or edited description"
            )
        else:
            notes.append(note)
    return dataclasses.replace(pending, notes=notes, dropped=dropped, checked=True)


def reembed_tables(table_ids: Iterable[str]) -> None:
    """Re-embed the Terms of *table_ids* with their attributes: their text shows the tables' notes.

    The new rows are written before the old ones go, and only the old copies
    of the rows written go, so a row that failed to embed or to write keeps
    its old vector. Best effort, as every re-embed after an edit: a failure
    is logged.
    """
    term_ids = sorted({row["term_id"] for row in fetch_table_terms(set(table_ids))})
    embedders: dict[str, SemanticEmbedder | None] = {}
    stored: dict[str, dict[str, list[tuple[str, str | None, str]]]] = {}
    for term_id in term_ids:
        try:
            with term_reembed_lock(term_id):
                term, attrs = fetch_term_and_column_attributes_for_embedding(term_id)
                if term is None:
                    continue
                database = term.get("database_name") or ""
                if database not in embedders:
                    embedders[database] = build_semantic_embedder(database)
                if (embedder := embedders[database]) is None:
                    continue
                if database not in stored:
                    stored[database] = embedder.vdb.fetch_rows_for_diff(
                        database, [LABEL_TERM, LABEL_COLUMN_ATTRIBUTE]
                    )
                rows = embedder.embed_term_rows(term, attrs)
                records = to_vdb_records(rows)
                if not records:
                    continue
                embedder.vdb.run(records, upsert=True)
                written = {
                    str(r["metadata"]["id"]) for r in rows if r["metadata"].get("id")
                }
                embedder.vdb.delete_superseded(
                    {
                        node_id: [
                            row_id
                            for *_, row_id in stored[database].get(node_id, [])
                        ]
                        for node_id in written
                    }
                )
        except Exception:
            logger.exception("Supplements: re-embedding Term %s failed", term_id)
    if term_ids:
        logger.info(
            "Supplements: re-embedded %d Term(s) whose notes changed", len(term_ids)
        )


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
