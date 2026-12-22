# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Digest Supplements into the semantic layer — the first stage of a compile.

A Supplement is a statement a data owner wrote on the Semantic Input page
(``frontend.prompts``). The chat agent reads every Supplement verbatim; the
digest turns the ones not yet digested into what the layer stores:

- **SQL attributes** — a computation the statement defines (a measure, a
  filter, which values form a group), written as a query over its table and
  linked to the Term of the columns it reads;
- **notes** — what the statement says a table or column means. They are
  stored as ``supplement_note`` rows and handed to every prompt that writes a
  Term or ColumnAttribute description, so a Term made later states them too;
- **foreign keys** — a column the statement says refers to another table's
  column, stored as a semantic FK when the target holds the column's values.

:func:`start_supplement_digest` runs before the table stage: it classifies
each Supplement against the database's catalog and stores its notes, so the
Terms the table stage writes read them. :func:`finish_supplement_digest` runs
right after the table stage, when every table has its Terms and attributes:
it writes the SQL attributes and foreign keys, rewrites the descriptions the
table stage wrote before the notes existed, and stamps each Supplement.

A Supplement none of whose names is in this database stays undigested — it
may be about another one — with the reason in ``digest_error``.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from auto_ontology.dal.attributes import SemanticFkEvidence, merge_semantic_fk
from auto_ontology.dal.supplements import (
    fetch_attribute_terms,
    fetch_attributes_of_columns,
    fetch_notes_for_tables,
    fetch_supplement_catalog,
    fetch_table_terms,
    fetch_undigested_supplements,
    mark_supplement_digested,
    mark_supplement_failed,
    replace_supplement_notes,
    set_attribute_description,
    set_attribute_description_suggestion,
)
from auto_ontology.dal.terms import update_term
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.constants import SQL_ATTR_SOURCE_SUPPLEMENT
from auto_ontology.semantic.fk_values import MIN_CONTAINMENT
from auto_ontology.semantic.semantic_fk import stated_fk_containment
from auto_ontology.semantic.supplement_notes import note_line
from auto_ontology.server.sql_attributes.service import (
    SqlAttributeExpressionConflict,
    SqlAttributeNameConflict,
    SqlAttributeSqlError,
    create_sql_attribute,
)
from auto_ontology.server.terms.service import refresh_term_embeddings
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    invoke_with_structured_output,
)

logger = logging.getLogger(__name__)

_MAX_WORKERS = 4
_MAX_PROMPT_TABLES = 200
_MAX_PROMPT_COLUMNS = 60
_MAX_PROMPT_DESCRIPTION_CHARS = 200
_WORD_RE = re.compile(r"\w+")

_CLASSIFY_SYSTEM = """\
You turn a statement a data owner wrote about their database into what a \
semantic layer stores. You are given the statement and the database's tables, \
each with its columns and the Terms (business concepts) already made from it. \
Return three lists:

- sql_attributes: each computation the statement defines that one SQL query \
over a listed table can express — a measure, a ratio, a filter, or which \
values form a group (for example which tiers count as paid). Write the query \
as a complete SELECT ... FROM schema.table using only listed columns, give it \
a short name of a few words and a one-sentence description, name the table it \
reads as schema.table, and name the Term it belongs to exactly as listed under \
that table (empty when none fits).
- notes: what the statement says a table or column means or how to read it — \
definitions, units, caveats, what a value stands for. Name the table as \
schema.table and the column exactly as listed, or leave the column empty for \
a note on the whole table. Keep the owner's wording; one note per table or \
column.
- foreign_keys: each column the statement says refers to another table's \
column (holds its values), both written as schema.table.column.

One statement can give several items: a definition that is also a \
computation gives both a note and an SQL attribute. Only use names from the \
list. Return empty lists when the statement states nothing of a kind."""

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


class _SqlAttribute(BaseModel):
    name: str = Field(description="Short name of a few words")
    description: str = Field(description="One sentence saying what it computes")
    expression: str = Field(description="A complete SELECT ... FROM schema.table")
    table: str = Field(description="The table it reads, as schema.table")
    term: str = Field(
        default="", description="A Term listed under that table, or empty"
    )


class _Note(BaseModel):
    table: str = Field(description="schema.table")
    column: str = Field(default="", description="A column of that table, or empty")
    text: str


class _ForeignKey(BaseModel):
    column: str = Field(description="The referring column, as schema.table.column")
    references: str = Field(description="The referenced column, as schema.table.column")


class _Classification(BaseModel):
    sql_attributes: list[_SqlAttribute] = Field(default_factory=list)
    notes: list[_Note] = Field(default_factory=list)
    foreign_keys: list[_ForeignKey] = Field(default_factory=list)


class _Description(BaseModel):
    description: str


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

    @property
    def qualified(self) -> str:
        return f"{self.schema_name}.{self.name}" if self.schema_name else self.name


class _Catalog:
    """The tables, columns and Terms of one database, looked up case-insensitively."""

    def __init__(self, rows: list[dict[str, Any]], terms: list[dict[str, Any]]) -> None:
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
        self._by_name: dict[str, list[_Table]] = {}
        for table in self.tables.values():
            for key in {table.name.lower(), table.qualified.lower()}:
                self._by_name.setdefault(key, []).append(table)

    @classmethod
    def load(cls, database_name: str) -> _Catalog:
        rows = fetch_supplement_catalog(database_name)
        return cls(rows, fetch_table_terms({row["table_id"] for row in rows}))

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

    def prompt(self, text: str) -> str:
        """The catalog as the classifier reads it, tables *text* names first."""
        words = {w.lower() for w in _WORD_RE.findall(text)}
        ordered = sorted(
            self.tables.values(), key=lambda t: t.name.lower() not in words
        )
        lines = []
        for table in ordered[:_MAX_PROMPT_TABLES]:
            line = table.qualified
            if table.description:
                line += f" — {table.description[:_MAX_PROMPT_DESCRIPTION_CHARS]}"
            lines.append(line)
            names = [c.name for c in table.columns.values()][:_MAX_PROMPT_COLUMNS]
            if names:
                lines.append(f"  columns: {', '.join(names)}")
            if table.terms:
                lines.append(
                    f"  Terms: {', '.join(t['term_name'] for t in table.terms)}"
                )
        return "\n".join(lines)


@dataclass
class _Pending:
    """One classified Supplement, waiting for the table stage."""

    prompt_id: str
    sql_attributes: list[_SqlAttribute]
    notes: list[dict[str, Any]]
    foreign_keys: list[_ForeignKey]
    dropped: list[str]


@dataclass
class SupplementDigest:
    """What :func:`start_supplement_digest` hands :func:`finish_supplement_digest`."""

    database_name: str
    pending: list[_Pending] = field(default_factory=list)
    #: Terms that existed before the table stage, by table id: the table
    #: stage does not revisit their tables, so the notes never reached them.
    terms_before: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


@dataclass
class SupplementDigestCounts:
    supplements: int = 0
    notes: int = 0
    sql_attributes: int = 0
    foreign_keys: int = 0
    redescribed: int = 0


def start_supplement_digest(database_name: str) -> SupplementDigest:
    """Classify the undigested Supplements against *database_name* and store their notes."""
    digest = SupplementDigest(database_name)
    supplements = fetch_undigested_supplements()
    if not supplements:
        logger.info("Supplements: none to digest")
        return digest
    catalog = _Catalog.load(database_name)
    if not catalog.tables:
        logger.info("Supplements: %r has no tables yet", database_name)
        return digest
    digest.terms_before = {
        table.id: list(table.terms) for table in catalog.tables.values() if table.terms
    }
    logger.info("Supplements: digesting %d into %r", len(supplements), database_name)

    def classify(supplement: dict[str, Any]) -> _Pending | None:
        if is_cancelled():
            return None
        try:
            return _classify(supplement, catalog)
        except Exception as exc:
            logger.exception("Supplements: classifying %s failed", supplement["id"])
            mark_supplement_failed(supplement["id"], f"classification failed: {exc}")
            return None

    with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(supplements))) as pool:
        classified = list(pool.map(classify, supplements))

    for pending in classified:
        if pending is None:
            continue
        replace_supplement_notes(pending.prompt_id, catalog.tables, pending.notes)
        if pending.dropped and not (
            pending.notes or pending.sql_attributes or pending.foreign_keys
        ):
            mark_supplement_failed(
                pending.prompt_id,
                f"names nothing in {database_name}: {'; '.join(pending.dropped)}",
            )
            continue
        digest.pending.append(pending)
    return digest


def finish_supplement_digest(digest: SupplementDigest) -> SupplementDigestCounts:
    """Write what the classified Supplements state, then stamp each one."""
    counts = SupplementDigestCounts()
    if not digest.pending or is_cancelled():
        return counts
    database_name = digest.database_name
    catalog = _Catalog.load(database_name)
    attribute_terms = fetch_attribute_terms(
        aid
        for table in catalog.tables.values()
        for column in table.columns.values()
        for aid in column.attribute_ids
    )
    redescribed = _redescribe(digest, catalog)

    for pending in digest.pending:
        try:
            result: dict[str, Any] = {
                "database": database_name,
                "notes": [
                    {
                        "table": catalog.tables[n["table_id"]].qualified,
                        "column": n.get("column_name"),
                        "text": n["text"],
                    }
                    for n in pending.notes
                ],
                "sql_attributes": [
                    _write_sql_attribute(attr, catalog, attribute_terms, database_name)
                    for attr in pending.sql_attributes
                ],
                "foreign_keys": [
                    _write_foreign_key(fk, catalog, database_name)
                    for fk in pending.foreign_keys
                ],
                "redescribed": sorted(
                    {
                        name
                        for n in pending.notes
                        for key in (n["table_id"], n.get("column_id"))
                        for name in redescribed.get(key or "", [])
                    }
                ),
                "dropped": pending.dropped,
            }
        except Exception as exc:
            logger.exception("Supplements: writing %s failed", pending.prompt_id)
            mark_supplement_failed(pending.prompt_id, f"writing failed: {exc}")
            continue
        mark_supplement_digested(pending.prompt_id, result)
        counts.supplements += 1
        counts.notes += len(result["notes"])
        counts.sql_attributes += sum(1 for a in result["sql_attributes"] if a.get("id"))
        counts.foreign_keys += sum(1 for f in result["foreign_keys"] if f["written"])
    counts.redescribed = len({name for names in redescribed.values() for name in names})
    logger.info(
        "Supplements digested: %d — %d note(s), %d SqlAttribute(s), "
        "%d semantic FK(s), %d description(s) rewritten",
        counts.supplements,
        counts.notes,
        counts.sql_attributes,
        counts.foreign_keys,
        counts.redescribed,
    )
    return counts


def _classify(supplement: dict[str, Any], catalog: _Catalog) -> _Pending:
    text = supplement["content"].strip()
    result = invoke_with_structured_output(
        get_llm_client(temperature=0.0, max_tokens=4096),
        [
            SystemMessage(content=_CLASSIFY_SYSTEM),
            HumanMessage(
                content=f"Statement:\n{text}\n\nTables:\n{catalog.prompt(text)}"
            ),
        ],
        _Classification,
    )
    if result is None:
        raise RuntimeError("the model returned no structured result")
    return _resolve(supplement["id"], result, catalog)


def _resolve(prompt_id: str, result: _Classification, catalog: _Catalog) -> _Pending:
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

    sql_attributes = []
    for attr in result.sql_attributes:
        if catalog.table(attr.table) is None or not attr.expression.strip():
            dropped.append(f"SQL attribute {attr.name!r} on {attr.table}")
        else:
            sql_attributes.append(attr)

    foreign_keys = []
    for fk in result.foreign_keys:
        if catalog.column(fk.column) is None or catalog.column(fk.references) is None:
            dropped.append(f"foreign key {fk.column} -> {fk.references}")
        else:
            foreign_keys.append(fk)

    return _Pending(
        prompt_id, sql_attributes, list(notes.values()), foreign_keys, dropped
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
        for word in {w.lower() for w in _WORD_RE.findall(attr.expression)}
        if (column := table.columns.get(word))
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
    entry: dict[str, Any] = {"name": attr.name, "expression": attr.expression}
    table = catalog.table(attr.table)
    term = _term_for(attr, table, attribute_terms) if table else None
    if term is None:
        entry["error"] = f"{attr.table} has no Term"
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
        ValueError,
    ) as exc:
        logger.info("Supplements: SqlAttribute %r not written: %s", attr.name, exc)
        entry["error"] = str(exc)
        return entry
    entry["id"] = created["id"]
    return entry


def _write_foreign_key(
    fk: _ForeignKey, catalog: _Catalog, database_name: str
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "column": fk.column,
        "references": fk.references,
        "written": False,
    }
    source = catalog.column(fk.column)
    target = catalog.column(fk.references)
    if source is None or target is None:
        entry["reason"] = "not in the catalog"
        return entry
    (source_table, source_column), (_, target_column) = source, target
    if not target_column.attribute_ids:
        entry["reason"] = "the referenced column has no attribute"
        return entry
    attribute_id = target_column.attribute_ids[0]
    containment = stated_fk_containment(
        database_name,
        {
            "name": source_column.name,
            "table_name": source_table.name,
            "schema_name": source_table.schema_name,
        },
        attribute_id,
    )
    entry["containment"] = containment
    if containment is None or containment < MIN_CONTAINMENT:
        entry["reason"] = (
            "values could not be compared"
            if containment is None
            else f"the referenced column holds {containment:.0%} of the values"
        )
        return entry
    entry["written"] = merge_semantic_fk(
        source_column.id,
        attribute_id,
        SemanticFkEvidence(method="supplement", containment=containment),
    )
    if not entry["written"]:
        entry["reason"] = "refused: the columns are in different databases"
    return entry


def _redescribe(digest: SupplementDigest, catalog: _Catalog) -> dict[str, list[str]]:
    """Rewrite the descriptions written before the notes existed.

    Those are the Terms of tables the table stage did not revisit and the
    described attributes of noted columns; a certified attribute gets a
    suggestion instead, a certified Term is left alone. Returns the names
    rewritten, by the table id (for a Term) or column id (for an attribute)
    whose note caused it.
    """
    noted_tables = {n["table_id"] for p in digest.pending for n in p.notes}
    noted_columns = {
        n["column_id"] for p in digest.pending for n in p.notes if n.get("column_id")
    }
    if not noted_tables:
        return {}
    notes = fetch_notes_for_tables(noted_tables)
    jobs: list[tuple[str, str, Any]] = [
        ("term", table_id, term)
        for table_id in noted_tables & digest.terms_before.keys()
        for term in digest.terms_before[table_id]
    ]
    jobs += [
        ("attribute", attr["column_id"], attr)
        for attr in fetch_attributes_of_columns(noted_columns)
    ]
    if not jobs:
        return {}

    def run(job: tuple[str, str, Any]) -> tuple[str, str] | None:
        kind, key, item = job
        if is_cancelled():
            return None
        try:
            if kind == "term":
                name = _redescribe_term(item, catalog.tables[key], notes.get(key, []))
            else:
                name = _redescribe_attribute(item, notes.get(item["table_id"], []))
        except Exception:
            logger.exception("Supplements: rewriting a %s description failed", kind)
            return None
        return (key, name) if name else None

    rewritten: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(jobs))) as pool:
        for done in pool.map(run, jobs):
            if done:
                rewritten.setdefault(done[0], []).append(done[1])
    return rewritten


def _redescribe_term(
    term: dict[str, Any], table: _Table, notes: list[dict[str, Any]]
) -> str | None:
    if term.get("description_certified"):
        logger.info(
            "Supplements: Term %r has a certified description; not rewritten",
            term["term_name"],
        )
        return None
    text = _rewrite(
        _TERM_SYSTEM,
        f"Term: {term['term_name']}\nTable: {table.qualified}\n"
        f"Current description: {term.get('term_description') or '(none)'}\n"
        "Definitions from the data owner:\n" + "\n".join(note_line(n) for n in notes),
    )
    if not text:
        return None
    update_term(term["term_id"], description=text)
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
    if not text:
        return None
    if attr.get("certified") or not set_attribute_description(
        attr["attribute_id"], text
    ):
        set_attribute_description_suggestion(attr["attribute_id"], text)
        return None
    return attr["attribute_name"]


def _rewrite(system: str, prompt: str) -> str:
    result = invoke_with_structured_output(
        get_llm_client(temperature=0.0, max_tokens=1024),
        [SystemMessage(content=system), HumanMessage(content=prompt)],
        _Description,
    )
    return (result.description if result else "").strip()
