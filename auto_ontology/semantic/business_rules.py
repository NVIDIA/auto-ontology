# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile a database's business rules into Terms.

Each rule of the domain summary becomes one Term whose description is the rule
text, verbatim. The Term is linked to the tables the rule is about and to the
existing ColumnAttributes of the columns it names; it owns no attributes.

The tables and columns come from the rule when it names them. A rule that names
neither is linked by the model, which picks from the database's catalog; a name
the catalog does not hold is dropped, whichever side wrote it. Either way, the
columns of the rule's tables that its text names are linked too, so a rule that
lists one column but explains three links all three. A rule left with no table
is not stored, since a Term reached by no table is never shown.

Rules are keyed by ``{escaped_database_name}:{rule_id}``, so a recompile
updates each rule's Term in place and removes the Terms of rules no longer
in the summary.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from auto_ontology.dal.rule_terms import (
    delete_rule_terms,
    fetch_rule_catalog,
    fetch_rule_term_names,
    rule_key_prefix,
    upsert_rule_term,
)
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.domain import BusinessRule, DomainSummary
from auto_ontology.semantic.embed import SemanticEmbedder
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    invoke_with_structured_output,
)
from auto_ontology.vdb.records import write_embedded_rows

logger = logging.getLogger(__name__)

_MAX_PROMPT_TABLES = 200
_MAX_PROMPT_COLUMNS = 60
_MAX_PROMPT_DESCRIPTION_CHARS = 200
_MAX_FALLBACK_NAME_CHARS = 60
# A name in backticks or double quotes, else a bare word, either optionally
# qualified with its table and schema.
_NAME_RE = re.compile(r'[`"]([\w.]+)[`"]|(\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*){0,2})')
# Written like an identifier rather than an English word.
_IDENTIFIER_RE = re.compile(r"^(?=.*[_\d]|.+[A-Z]).+$")

_SYSTEM = (
    "You link a business rule to the database objects it is about. You are "
    "given the rule and the database's tables with their columns. Return a "
    "short human-readable name for the rule (a few words, spaces between "
    "words), the tables the rule constrains or explains, and the columns it "
    "names or depends on. Write tables as schema.table and columns as "
    "schema.table.column, exactly as listed. Only use names from the list; "
    "return empty lists when nothing in the list fits."
)


class _RuleLinks(BaseModel):
    name: str = Field(description="Short human-readable name for the rule")
    tables: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)


@dataclass
class _Table:
    id: str
    schema_name: str
    name: str
    description: str
    columns: dict[str, list[str]] = field(default_factory=dict)
    column_names: list[str] = field(default_factory=list)

    @property
    def qualified(self) -> str:
        return f"{self.schema_name}.{self.name}" if self.schema_name else self.name


class _Catalog:
    """The tables and columns of one database, looked up case-insensitively."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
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
                table.columns[row["column_name"].lower()] = list(
                    row.get("attribute_ids") or []
                )
                table.column_names.append(row["column_name"])
        self._by_name: dict[str, list[_Table]] = defaultdict(list)
        for table in self.tables.values():
            self._by_name[table.name.lower()].append(table)
            if table.schema_name:
                self._by_name[table.qualified.lower()].append(table)

    def table(self, name: str) -> _Table | None:
        matches = self._by_name.get(name.strip().strip('"`').lower(), [])
        if len(matches) > 1:
            logger.warning(
                "business rule: table name %r is in several schemas; qualify it", name
            )
            return None
        return matches[0] if matches else None

    def column(self, name: str) -> tuple[_Table, list[str]] | None:
        """The column's table and its attribute ids, for ``[schema.]table.column``."""
        table_part, _, column_part = name.strip().rpartition(".")
        if not table_part:
            return None
        table = self.table(table_part)
        if table is None:
            return None
        attribute_ids = table.columns.get(column_part.strip('"`').lower())
        if attribute_ids is None:
            return None
        return table, attribute_ids

    def prompt(self) -> str:
        lines = []
        for table in list(self.tables.values())[:_MAX_PROMPT_TABLES]:
            line = table.qualified
            if table.description:
                line += f" — {table.description[:_MAX_PROMPT_DESCRIPTION_CHARS]}"
            lines.append(line)
            shown = table.column_names[:_MAX_PROMPT_COLUMNS]
            if shown:
                lines.append(f"  columns: {', '.join(shown)}")
        return "\n".join(lines)


@dataclass
class _Resolved:
    name: str
    table_ids: list[str]
    attribute_ids: list[str]
    schema_names: list[str]


def compile_business_rule_terms(
    database_name: str,
    summary: DomainSummary | None,
    embedder: SemanticEmbedder | None = None,
) -> int:
    """Write one Term per business rule of *summary*; return how many were written.

    Rule Terms of *database_name* whose rule left the summary are deleted. A
    rule whose links could not be worked out this pass keeps its earlier Term.
    With no summary at all -- none stored, or one that failed to load --
    nothing is written or deleted.
    """
    if summary is None:
        logger.info("compile_business_rule_terms: no domain summary")
        return 0
    rules = summary.business_rules
    catalog = _Catalog(fetch_rule_catalog(database_name) if rules else [])
    prefix = rule_key_prefix(database_name)
    # A rule the summary does not name keeps the name it was given first, so
    # a recompile does not rename (and re-embed) it on the model's whim.
    stored_names = fetch_rule_term_names(database_name) if rules else {}

    kept_keys: set[str] = set()
    written: list[tuple[dict[str, str], list[str]]] = []
    for rule in rules:
        if is_cancelled():
            # Removing stale rules needs the whole list, which this pass did
            # not get through.
            logger.info("compile_business_rule_terms: cancelled")
            return len(written)
        rule_key = prefix + rule.rule_id
        if rule_key in kept_keys:
            logger.warning(
                "business rule %r appears twice in the summary; keeping the first",
                rule.rule_id,
            )
            continue
        try:
            resolved = _resolve(rule, catalog, stored_names.get(rule_key))
        except Exception:
            logger.exception("business rule %r: linking failed", rule.rule_id)
            kept_keys.add(rule_key)
            continue
        if resolved is None:
            kept_keys.add(rule_key)
            continue
        if not resolved.table_ids:
            logger.warning(
                "business rule %r names no table of %r; not stored",
                rule.rule_id,
                database_name,
            )
            continue
        kept_keys.add(rule_key)
        term = upsert_rule_term(
            rule_key=rule_key,
            name=resolved.name,
            description=rule.rule.strip(),
            table_ids=resolved.table_ids,
            attribute_ids=resolved.attribute_ids,
        )
        written.append((term, resolved.schema_names))
        logger.info(
            "business rule %r → Term %r on %d table(s), %d attribute(s)",
            rule.rule_id,
            term["name"],
            len(resolved.table_ids),
            len(resolved.attribute_ids),
        )

    deleted = delete_rule_terms(database_name, kept_keys)
    if deleted:
        logger.info(
            "Removed %d Term(s) of rules no longer in the summary", len(deleted)
        )
    if embedder is not None:
        _embed(embedder, written, deleted)
    return len(written)


def _resolve(
    rule: BusinessRule, catalog: _Catalog, stored_name: str | None = None
) -> _Resolved | None:
    """The rule's name and links, or ``None`` when the model gave no answer."""
    name = (rule.name or "").strip() or (stored_name or "")
    tables, columns = list(rule.tables), list(rule.columns)
    if not name or not (tables or columns):
        links = invoke_with_structured_output(
            get_llm_client(temperature=0.0, max_tokens=2048),
            [
                SystemMessage(content=_SYSTEM),
                HumanMessage(
                    content=f"Rule: {rule.rule.strip()}\n\nTables:\n{catalog.prompt()}"
                ),
            ],
            _RuleLinks,
        )
        if links is None:
            if not (tables or columns):
                logger.warning(
                    "business rule %r: the model returned no links", rule.rule_id
                )
                return None
        else:
            name = name or links.name.strip()
            if not (tables or columns):
                tables, columns = links.tables, links.columns
    name = name or _fallback_name(rule.rule)

    table_ids: list[str] = []
    attribute_ids: list[str] = []
    schema_names: list[str] = []

    def add_table(table: _Table) -> None:
        if table.id not in table_ids:
            table_ids.append(table.id)
            if table.schema_name and table.schema_name not in schema_names:
                schema_names.append(table.schema_name)

    for table_name in tables:
        table = catalog.table(table_name)
        if table is None:
            logger.warning(
                "business rule %r: no table %r; skipped", rule.rule_id, table_name
            )
            continue
        add_table(table)
    for column_name in columns:
        found = catalog.column(column_name)
        if found is None:
            logger.warning(
                "business rule %r: no column %r; skipped", rule.rule_id, column_name
            )
            continue
        table, ids = found
        add_table(table)
        if not ids:
            logger.info(
                "business rule %r: column %r has no ColumnAttribute to link",
                rule.rule_id,
                column_name,
            )
        attribute_ids += [a for a in ids if a not in attribute_ids]
    for column_name, ids in _columns_in_text(
        rule.rule, [catalog.tables[t] for t in table_ids]
    ):
        added = [a for a in ids if a not in attribute_ids]
        if added:
            logger.info(
                "business rule %r: linked column %r named in its text",
                rule.rule_id,
                column_name,
            )
        attribute_ids += added
    return _Resolved(name, table_ids, attribute_ids, schema_names)


def _columns_in_text(text: str, tables: list[_Table]) -> list[tuple[str, list[str]]]:
    """The columns of *tables* that *text* names, with their attribute ids.

    A word counts as a column name only when it is written like one -- with an
    underscore, a digit or a capital inside it, quoted, or qualified with its
    table -- so that prose such as "status" or "date" links nothing. A name held by several of *tables*
    must be qualified as ``table.column`` in the text.
    """
    found: list[tuple[str, list[str]]] = []
    for match in _NAME_RE.finditer(text):
        quoted = match.group(1) is not None
        word = match.group(1) or match.group(2)
        table_part, _, column_part = word.rpartition(".")
        if not (quoted or table_part or _IDENTIFIER_RE.match(column_part)):
            continue
        owners = [
            t
            for t in tables
            if column_part.lower() in t.columns
            and (
                not table_part
                or table_part.lower() in (t.name.lower(), t.qualified.lower())
            )
        ]
        if len(owners) != 1:
            continue
        qualified = f"{owners[0].qualified}.{column_part}"
        if all(q.lower() != qualified.lower() for q, _ in found):
            found.append((qualified, owners[0].columns[column_part.lower()]))
    return found


def _fallback_name(rule_text: str) -> str:
    text = " ".join(rule_text.split())
    if len(text) <= _MAX_FALLBACK_NAME_CHARS:
        return text
    return text[:_MAX_FALLBACK_NAME_CHARS].rsplit(" ", 1)[0] + "…"


def _embed(
    embedder: SemanticEmbedder,
    written: list[tuple[dict[str, str], list[str]]],
    deleted: list[str],
) -> None:
    try:
        rows = [
            row
            for term, schema_names in written
            for row in embedder.embed_term_rows(
                {**term, "schema_names": schema_names}, []
            )
        ]
        # The VDB appends and has no transaction, so replacements are embedded
        # first and only a Term that has one loses its old row.
        replaced = {row["metadata"]["id"] for row in rows if row["metadata"].get("id")}
        stale = sorted(replaced | set(deleted))
        if stale:
            embedder.vdb.delete_by_ids(stale)
        if rows:
            write_embedded_rows(embedder.vdb, rows)
    except Exception:
        logger.warning("re-embedding business-rule Terms failed", exc_info=True)
