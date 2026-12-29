# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM Term extraction — names and column display-name assignments only."""

from __future__ import annotations

import logging
import os
import unicodedata
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.deterministic import _is_word_char, to_term_name
from auto_ontology.semantic.domain import DomainSummary
from auto_ontology.semantic.supplement_notes import notes_block
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    invoke_with_structured_output,
)
from pydantic import BaseModel, ConfigDict, Field

from auto_ontology.semantic.models import (
    ColumnAttributeSpec,
    RawColumnAssignments,
    RawTableTermsResult,
    TableTermsResult,
    TermAttributeAssignment,
    TermProposal,
)

logger = logging.getLogger(__name__)

_INVALID = {"unnamed", "unknown", "none", ""}


def _env_int(name: str, default: int, *, low: int, high: int) -> int:
    """Whole-number setting from the environment, *default* when unset or invalid."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not a whole number; using %d", name, raw, default)
        return default
    if not low <= value <= high:
        logger.warning(
            "%s=%d is outside %d-%d; using %d", name, value, low, high, default
        )
        return default
    return value


# Candidate columns one Term call sees. The first call proposes the Terms from
# the first batch; each further batch goes to a follow-up call that assigns its
# columns to those Terms, so wide tables get labels for every column rather
# than only the first batch.
TERM_COLUMN_BATCH_SIZE = _env_int("TERM_COLUMN_BATCH_SIZE", 40, low=5, high=200)
# Output cap for the Term, follow-up and synonym calls. A reasoning model spends
# part of it thinking, so wide tables can need more than the default.
TERM_MAX_TOKENS = _env_int("TERM_MAX_TOKENS", 4096, low=1024, high=65536)


def _is_display_label(label: str) -> bool:
    """Words of letters, digits and marks in any script, single-spaced, each
    starting with a letter, and the first not lowercase.

    For ASCII this is the old ``^[A-Z][A-Za-z0-9]*( [A-Za-z][A-Za-z0-9]*)*$``.
    It also accepts ``Numéro Client`` and ``受注``, which that pattern threw
    away. Scripts without letter case pass the capitalisation rule because
    their letters are never lowercase.
    """
    words = label.split(" ")
    return (
        all(word and word[0].isalpha() for word in words)
        and all(_is_word_char(char) for word in words for char in word)
        and not words[0][0].islower()
    )


_SYSTEM = """\
You propose business Terms for a relational table and assign candidate columns \
to each Term with user-friendly display labels.

Rules:
1. Strongly prefer ONE Term per table. A second Term is warranted ONLY when the \
table is a true junction between two unrelated entities. Never split a single \
entity into separate Terms for its core fields versus its metadata, lifecycle, \
or audit fields — those all belong to the same Term. If in doubt, use one Term.
2. Term names must be user-friendly with spaces between words (e.g. Purchase Order, \
not purchase_orders or PurchaseOrder).
3. Assign EVERY candidate column to exactly one Term. For each assignment return \
source_column exactly as given and a display_name — a user-friendly ColumnAttribute \
label with spaces between words (e.g. Order Date, Total Amount).
4. Do not propose IS_A, PART_OF, or ROLE relationships.
5. If the table name contains a word that indicates it is a variant of another table \
(e.g. ARC, ARCHIVE, HIST, HISTORY, STAGING, DELETED, TEMP), prefix every display_name \
with a qualifying word derived from that suffix \
(e.g. PEOPLE_ARC → "Archived Is Sales Person", ORDERS_HIST → "Historical Total Amount").
6. Write each Term description in the same language as the table and column \
comments."""


_CONTINUE_SYSTEM = """\
The business Terms of a relational table have already been proposed. Assign \
further candidate columns of the same table to those Terms with user-friendly \
display labels.

Rules:
1. Use only the Term names listed, written exactly as listed. If unsure, use the \
first Term.
2. Assign EVERY candidate column to exactly one Term. For each assignment return \
source_column exactly as given and a display_name — a user-friendly ColumnAttribute \
label with spaces between words (e.g. Order Date, Total Amount).
3. If the table name contains a word that indicates it is a variant of another table \
(e.g. ARC, ARCHIVE, HIST, HISTORY, STAGING, DELETED, TEMP), prefix every display_name \
with a qualifying word derived from that suffix."""


class _SynonymExtractionModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    synonyms: list[str] = Field(
        default_factory=list,
        description=(
            "Abbreviations, acronyms, or alternate names explicitly written in the "
            "description. Empty list if none are stated."
        ),
    )


_SYNONYM_SYSTEM = """\
Your only task is to extract alternate names for a business entity from a table description.

Look for abbreviations, acronyms, or aliases that are explicitly written — for example \
through phrases like "also referred to as", "also known as", "abbreviated as", \
"short for", "stands for", or a parenthetical directly after the entity name such as \
"business unit (BU)".

Return each alternate name verbatim as a separate entry in synonyms.
Example: "business unit (BU)" → synonyms: ["BU"]

Return an empty list if no alternate names are explicitly stated. \
Do NOT infer, guess, or add any name that is not directly written in the description."""


def _normalize_label(name: str, *, fallback: str) -> str:
    cleaned = unicodedata.normalize("NFC", name.strip())
    if cleaned.lower() in _INVALID or not _is_display_label(cleaned):
        return fallback
    return to_term_name(cleaned)


def _format_spec_line(spec: ColumnAttributeSpec) -> str:
    desc = f" — {spec.column_description}" if spec.column_description else ""
    return f"  - source_column={spec.source_column} ({spec.datatype}){desc}"


# Enough of a later column's description to hint at its entity while keeping
# the Term call of a 200-column table small.
_SHORT_DESCRIPTION_CHARS = 60


def _short_spec_line(spec: ColumnAttributeSpec) -> str:
    line = f"  - {spec.source_column} ({spec.datatype})"
    description = " ".join((spec.column_description or "").split())
    if not description:
        return line
    if len(description) > _SHORT_DESCRIPTION_CHARS:
        description = description[: _SHORT_DESCRIPTION_CHARS - 1].rstrip() + "…"
    return f"{line} — {description}"


def apply_display_names_to_specs(
    table_result: TableTermsResult,
    specs: list[ColumnAttributeSpec],
) -> None:
    """Write LLM display labels back onto column specs for downstream merges."""
    by_column = {spec.source_column: spec for spec in specs}
    for term in table_result.terms:
        for attr in term.attributes:
            spec = by_column.get(attr.source_column)
            if spec is not None:
                spec.display_name = attr.display_name
    for spec in specs:
        if not spec.display_name:
            spec.display_name = spec.name


def _fallback_result(
    table: dict[str, Any],
    specs: list[ColumnAttributeSpec],
    reason: str,
) -> TableTermsResult:
    """One Term named after the table, holding every candidate column.

    A placeholder, not meaning: the result carries *reason* so the Term is
    stored as a fallback rather than passed off as the model's proposal.
    """
    logger.warning(
        "Term extraction for table %s fell back to a placeholder Term: %s",
        table["name"],
        reason,
    )
    name = to_term_name(table["name"])
    attributes = [
        TermAttributeAssignment(
            source_column=spec.source_column,
            display_name=spec.name,
        )
        for spec in specs
    ]
    result = TableTermsResult(
        terms=[
            TermProposal(
                name=name,
                description=f"Business entity represented by table {table['name']}",
                attributes=attributes,
            )
        ],
        fallback_reason=reason,
    )
    apply_display_names_to_specs(result, specs)
    return result


def _sanitize_result(
    result: RawTableTermsResult,
    *,
    table: dict[str, Any],
    specs: list[ColumnAttributeSpec],
) -> TableTermsResult:
    spec_by_column = {spec.source_column: spec for spec in specs}
    allowed_columns = set(spec_by_column)
    default_term = to_term_name(table["name"])

    sanitized_terms: list[TermProposal] = []
    seen_term_names: set[str] = set()
    assigned_columns: set[str] = set()

    for raw_term in result.terms:
        term_name = _normalize_label(raw_term.name, fallback=default_term)
        if term_name in seen_term_names:
            continue
        seen_term_names.add(term_name)

        attributes: list[TermAttributeAssignment] = []
        for raw_attr in raw_term.attributes:
            source_column = raw_attr.source_column.strip()
            if (
                not source_column
                or source_column not in allowed_columns
                or source_column in assigned_columns
            ):
                continue
            spec = spec_by_column[source_column]
            attributes.append(
                TermAttributeAssignment(
                    source_column=source_column,
                    display_name=_normalize_label(
                        raw_attr.display_name,
                        fallback=spec.name,
                    ),
                )
            )
            assigned_columns.add(source_column)

        sanitized_terms.append(
            TermProposal(
                name=term_name,
                description=raw_term.description.strip(),
                attributes=attributes,
            )
        )

    if not sanitized_terms:
        return _fallback_result(table, specs, "no proposed Term survived validation")

    # Any unassigned columns fall back to the first Term.
    primary = sanitized_terms[0]
    for spec in specs:
        if spec.source_column not in assigned_columns:
            primary.attributes.append(
                TermAttributeAssignment(
                    source_column=spec.source_column,
                    display_name=spec.name,
                )
            )
            assigned_columns.add(spec.source_column)

    table_result = TableTermsResult(terms=sanitized_terms)
    apply_display_names_to_specs(table_result, specs)
    return table_result


def _extract_synonyms(description: str) -> list[str]:
    """Dedicated LLM call to extract alternate names from a table description."""
    if not description:
        return []
    result = invoke_with_structured_output(
        get_llm_client(temperature=0.0, max_tokens=TERM_MAX_TOKENS),
        [
            SystemMessage(content=_SYNONYM_SYSTEM),
            HumanMessage(content=f"Description: {description}"),
        ],
        _SynonymExtractionModel,
    )
    if result is None:
        return []
    return [s.strip() for s in result.synonyms if s.strip()]


def _label_remaining_columns(
    table_result: TableTermsResult,
    *,
    table: dict[str, Any],
    description: str,
    specs: list[ColumnAttributeSpec],
    domain_block: str,
    notes: str = "",
) -> int:
    """Label the columns past the first batch with follow-up calls.

    ``_sanitize_result`` has already put every such column on the first Term
    under its column name. Each follow-up call sees one batch and the proposed
    Terms; a column it labels moves to the Term it names (the first Term when
    the name matches none) with the label it gives. Columns are matched by name,
    so their order does not matter. A column keeps its column name when its
    batch's call fails, when the call leaves it out or gives it no usable label,
    or when the pass is cancelled before its batch; it is listed in
    ``unlabelled_columns`` and the other assignments stand. Returns how many
    columns were labelled.
    """
    terms_by_name = {term.name: term for term in table_result.terms}
    owner = {
        attr.source_column: term
        for term in table_result.terms
        for attr in term.attributes
    }
    term_lines = "\n".join(
        f"  - {term.name}" + (f" — {term.description}" if term.description else "")
        for term in table_result.terms
    )
    labelled = 0
    failed_batches = 0
    cancelled = False
    for start in range(0, len(specs), TERM_COLUMN_BATCH_SIZE):
        batch = specs[start : start + TERM_COLUMN_BATCH_SIZE]
        # A stop request ends the follow-ups here rather than after the last
        # one, so a wide table holds a reset no longer than the first call did.
        if cancelled or is_cancelled():
            cancelled = True
            table_result.unlabelled_columns.extend(s.source_column for s in batch)
            continue
        done: set[str] = set()
        pending = batch
        # The call itself already retries on errors; a reply that parses but
        # skips columns or labels them "unknown" is asked once more for those.
        for attempt in range(2):
            prompt = (
                f"Table: {table['name']}\n"
                f"Description: {description}\n"
                f"Terms:\n{term_lines}\n"
                f"Candidate columns (assign each to exactly one Term above with a "
                f"display_name):\n"
                + "\n".join(_format_spec_line(spec) for spec in pending)
                + f"\n{domain_block}{notes}"
            )
            result = invoke_with_structured_output(
                get_llm_client(temperature=0.0, max_tokens=TERM_MAX_TOKENS),
                [SystemMessage(content=_CONTINUE_SYSTEM), HumanMessage(content=prompt)],
                RawColumnAssignments,
            )
            if result is None:
                failed_batches += attempt == 0
                break
            by_column = {spec.source_column: spec for spec in pending}
            for raw in result.assignments:
                column = raw.source_column.strip()
                current = owner.get(column)
                if column not in by_column or column in done or current is None:
                    continue
                # A label the model left unusable ("unknown", empty) is no label:
                # the column keeps its name and Term and is reported as unlabelled.
                label = _normalize_label(raw.display_name, fallback="")
                if not label:
                    continue
                done.add(column)
                target = terms_by_name.get(
                    _normalize_label(raw.term, fallback=""), table_result.terms[0]
                )
                attr = next(a for a in current.attributes if a.source_column == column)
                attr.display_name = label
                if target is not current:
                    current.attributes.remove(attr)
                    target.attributes.append(attr)
                    owner[column] = target
                labelled += 1
            pending = [s for s in pending if s.source_column not in done]
            if not pending or is_cancelled():
                break
        table_result.unlabelled_columns.extend(
            s.source_column for s in batch if s.source_column not in done
        )
    if table_result.unlabelled_columns:
        logger.warning(
            "Term extraction for table %s: %d column(s) past the first %d keep "
            "their column names (%d of %d follow-up call(s) failed%s)",
            table["name"],
            len(table_result.unlabelled_columns),
            TERM_COLUMN_BATCH_SIZE,
            failed_batches,
            -(-len(specs) // TERM_COLUMN_BATCH_SIZE),
            ", the rest stopped by cancellation" if cancelled else "",
        )
    logger.info(
        "Term extraction for table %s: labelled %d of %d column(s) past the first %d",
        table["name"],
        labelled,
        len(specs),
        TERM_COLUMN_BATCH_SIZE,
    )
    return labelled


def extract_term(
    table: dict[str, Any],
    ctx: dict[str, Any],
    specs: list[ColumnAttributeSpec],
    *,
    domain_summary: DomainSummary | None = None,
) -> TableTermsResult:
    """Propose one or more Terms and assign candidate column attributes to each."""
    if not specs:
        return _fallback_result(table, specs, "no candidate columns")

    description = table.get("description") or ""

    spec_lines = "\n".join(
        _format_spec_line(spec) for spec in specs[:TERM_COLUMN_BATCH_SIZE]
    )
    domain_block = ""
    if domain_summary:
        domain_block = (
            f"\nDomains: {', '.join(domain_summary.domains[:8])}\n"
            f"Core entities: {', '.join(domain_summary.core_entities[:12])}\n"
        )
    remaining = specs[TERM_COLUMN_BATCH_SIZE:]
    # Terms are chosen once, here, so this call must see what the later
    # columns are even though only the first batch is labelled in it.
    later_block = ""
    if remaining:
        later_block = (
            "\nFurther columns of this table, labelled in a later step. Consider "
            "them when choosing the Terms; you need not assign them here:\n"
            + "\n".join(_short_spec_line(s) for s in remaining)
            + "\n"
        )
    notes = notes_block(ctx.get("notes", []))
    prompt = (
        f"Table: {table['name']}\n"
        f"Description: {description}\n"
        f"Candidate columns (assign each to exactly one Term with a display_name):\n"
        f"{spec_lines}\n"
        f"{later_block}"
        f"{domain_block}"
        f"{notes}"
    )
    result = invoke_with_structured_output(
        get_llm_client(temperature=0.0, max_tokens=TERM_MAX_TOKENS),
        [SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)],
        RawTableTermsResult,
    )
    if result is None:
        return _fallback_result(table, specs, "the model returned no structured result")

    table_result = _sanitize_result(result, table=table, specs=specs)
    # The first call may already label a later column; that label stands, and
    # the column is neither sent again nor reported as unlabelled.
    names = {spec.source_column: spec.name for spec in specs}
    labelled_first = {
        attr.source_column
        for term in table_result.terms
        for attr in term.attributes
        if attr.display_name != names[attr.source_column]
    }
    remaining = [s for s in remaining if s.source_column not in labelled_first]
    if remaining and not table_result.fallback_reason:
        _label_remaining_columns(
            table_result,
            table=table,
            description=description,
            specs=remaining,
            domain_block=domain_block,
            notes=notes,
        )
        # A Term proposed for later columns whose follow-up then failed holds
        # nothing; those columns are still on the first Term.
        table_result.terms = [
            term
            for i, term in enumerate(table_result.terms)
            if i == 0 or term.attributes
        ]
        apply_display_names_to_specs(table_result, specs)

    synonyms = _extract_synonyms(description)
    if synonyms:
        for term in table_result.terms:
            term.synonyms = synonyms

    return table_result
