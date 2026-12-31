# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Describe every ColumnAttribute once the rest of the semantic layer exists.

The table pass writes attributes without a description: what an attribute
means depends on what it is linked to, and the links — semantic FKs, term
families — are only known after every table was visited. This last stage
writes one sentence per undescribed attribute from its Term, table and column,
its type, samples and format, the FKs at either end of it, and its family.
An explicit scale is kept in the owning column's words.

The Column keeps its own short description, and the attribute's embedding is
built from that, so nothing is re-embedded here.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from auto_ontology.dal.attributes import (
    fetch_attributes_to_describe,
    fetch_semantic_fk_ends,
    store_attribute_descriptions,
)
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.date_format import is_date_type
from auto_ontology.semantic.deterministic import describe_columns
from auto_ontology.semantic.value_notes import EVIDENCE_RULES, prompt_note
from auto_ontology.utils.sample_values import (
    parse_sample_values,
    stringify_sample_values,
)
from auto_ontology.utils.scale_rules import SCALE_RULE

logger = logging.getLogger(__name__)

_BATCH_SIZE = 15
_MAX_WORKERS = 4
_MAX_SAMPLES = 5
_MAX_SAMPLE_LEN = 30
_MAX_FINITE_VALUES = 25
_MAX_SAMPLE_CHARS = _MAX_SAMPLES * _MAX_SAMPLE_LEN
_MAX_REFERRERS = 5

_SYSTEM = (
    """\
You are writing the business glossary of a semantic layer. For every column \
you are given, write ONE sentence of at most 30 words saying what the \
attribute means in business terms.

Use all the evidence given: the Term and table the attribute belongs to, the \
column's own description, its data type, sample values, value format and \
notes, the columns it references or that reference it, and the table family.

Rules:
- Write a new sentence; never copy the column, table or Term description.
- State a reference as a business relationship ("identifies the customer who \
placed the order"), not as a table and column name.
- When a value format is given, state it.
- Keep units, thresholds and direction with the measure they describe. Leave \
relationships between scales open when the evidence is missing or conflicting.
- Only what the evidence supports — no speculation.
"""
    + EVIDENCE_RULES
    + """
- Return exactly one entry per column, using the physical column name."""
)


def describe_column_attributes(database_name: str) -> int:
    """Write a description onto every undescribed attribute of *database_name*.

    Returns the number of attributes written.
    """
    rows = fetch_attributes_to_describe(database_name)
    if not rows:
        logger.info("describe_column_attributes: every attribute is described")
        return 0

    references: dict[str, list[str]] = defaultdict(list)
    referrers: dict[str, list[str]] = defaultdict(list)
    for end in fetch_semantic_fk_ends(database_name):
        references[end["source_column_id"]].append(
            f"{end['target_table_name']}.{end['target_column_name']}"
        )
        referrers[end["target_attribute_id"]].append(
            f"{end['source_table_name']}.{end['source_column_name']}"
        )

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["table_id"], row["term_name"])].append(row)
    batches = [
        group[i : i + _BATCH_SIZE]
        for group in groups.values()
        for i in range(0, len(group), _BATCH_SIZE)
    ]

    def describe(batch: list[dict[str, Any]]) -> int:
        if is_cancelled():
            return 0
        try:
            return _describe_batch(batch, references, referrers)
        except Exception:
            logger.exception(
                "describe_column_attributes: failed for table %s",
                batch[0]["table_name"],
            )
            return 0

    with ThreadPoolExecutor(max_workers=min(_MAX_WORKERS, len(batches))) as pool:
        written = sum(pool.map(describe, batches))
    if is_cancelled():
        logger.info("describe_column_attributes: cancelled")
    return written


def _describe_batch(
    batch: list[dict[str, Any]],
    references: dict[str, list[str]],
    referrers: dict[str, list[str]],
) -> int:
    return sum(
        _describe_round(rows, references, referrers)
        for rows in _rounds(batch, referrers)
    )


def _rounds(
    batch: list[dict[str, Any]], referrers: dict[str, list[str]]
) -> list[list[dict[str, Any]]]:
    """Split a batch so each request names a physical column at most once.

    Several attributes can share one physical column (after a model import).
    A reply carries one description per column name, so attributes on one
    column are asked about together only when they have the same relationship
    evidence; otherwise the text could describe one attribute's relationships
    and be stored on another. Without shared columns this is a single round.
    """
    groups: dict[str, dict[tuple[str, ...], list[dict[str, Any]]]] = {}
    for row in batch:
        evidence = tuple(referrers.get(row["attribute_id"], []))
        groups.setdefault(row["column_name"], {}).setdefault(evidence, []).append(row)
    rounds: list[list[dict[str, Any]]] = []
    for by_evidence in groups.values():
        for i, rows in enumerate(by_evidence.values()):
            if i == len(rounds):
                rounds.append([])
            rounds[i].extend(rows)
    return rounds


def _describe_round(
    batch: list[dict[str, Any]],
    references: dict[str, list[str]],
    referrers: dict[str, list[str]],
) -> int:
    """Describe the columns of one round; attributes on a column share the text."""
    by_column: dict[str, list[dict[str, Any]]] = {}
    for row in batch:
        by_column.setdefault(row["column_name"], []).append(row)

    def prompt_for(names: set[str]) -> str | None:
        if is_cancelled():
            return None
        return _prompt(
            [rows[0] for name, rows in by_column.items() if name in names],
            references,
            referrers,
        )

    generated = describe_columns(
        _SYSTEM,
        _prompt([rows[0] for rows in by_column.values()], references, referrers),
        {
            name: rows[0].get("data_type") or "unknown"
            for name, rows in by_column.items()
        },
        reask_prompt=prompt_for,
    )
    descriptions: dict[str, str] = {}
    scale_sources: dict[str, dict[str, Any]] = {}
    for name, text in generated.items():
        for row in by_column[name]:
            source = _distinct(_text(row.get("column_description")), name)
            source_scale = SCALE_RULE.search(source)
            description = text
            if source_scale or SCALE_RULE.search(text):
                # Discard the whole draft when its rule has no source. Even
                # unlabelled fallback text is specific to the physical owner.
                if not source:
                    continue
                description = source
                scale_sources[row["attribute_id"]] = row
            if source_scale:
                # A referencing FK may inherit this text. Name the owner of
                # the scale even when the target has no physical format.
                owner = f"{row['table_name']}.{name}"
                prefix = ""
                if value_format := _text(row.get("format")):
                    marker = f"Format: {value_format}."
                    source = source.removeprefix(marker + " ").removesuffix(
                        " " + marker
                    )
                    prefix = f"Format of {owner}: {value_format}. "
                if referrers.get(row["attribute_id"]):
                    prefix += f"Scale of {owner}: "
                description = prefix + source
            if description:
                descriptions[row["attribute_id"]] = description
    if scale_sources:
        return store_attribute_descriptions(descriptions, scale_sources=scale_sources)
    return store_attribute_descriptions(descriptions)


def _prompt(
    batch: list[dict[str, Any]],
    references: dict[str, list[str]],
    referrers: dict[str, list[str]],
) -> str:
    first = batch[0]
    term_description = _text(first.get("term_description"))
    table_description = _text(first.get("table_description"))
    lines = [f"Term: {first['term_name']}" + _dash(term_description)]
    lines.append(
        f"Table: {first['table_name']}"
        + _dash(_distinct(table_description, term_description))
    )
    if first.get("family_prefix"):
        lines.append(
            f"Family: {first['family_prefix']} — the table is one copy of a set "
            "of tables repeated under several prefixes"
        )
    lines.append("Columns:")
    for row in batch:
        lines.append(
            _column_line(
                row,
                references.get(row["column_id"], []),
                referrers.get(row["attribute_id"], []),
                (term_description, table_description),
            )
        )
    return "\n".join(lines)


def _column_line(
    row: dict[str, Any],
    references: list[str],
    referrers: list[str],
    seen: tuple[str, str],
) -> str:
    name = row["column_name"]
    facts: list[str] = []
    description = _distinct(_text(row.get("column_description")), name, *seen)
    if description:
        facts.append(f"description: {description}")
    if not is_date_type(row.get("data_type")):
        samples = _samples(row)
        if samples:
            facts.append(f"samples: {', '.join(samples)}")
    if row.get("format"):
        facts.append(f"format: {row['format']}")
    if row.get("value_notes"):
        facts.append(f"notes: {prompt_note(row['value_notes'])}")
    if references:
        facts.append(f"references: {', '.join(sorted(references))}")
    if referrers:
        shown = sorted(referrers)[:_MAX_REFERRERS]
        more = len(referrers) - len(shown)
        facts.append(
            f"referenced by: {', '.join(shown)}" + (f" and {more} more" if more else "")
        )
    line = f"  - {name} ({row.get('data_type') or 'unknown'})"
    return f"{line} — {'; '.join(facts)}" if facts else line


def _samples(row: dict[str, Any]) -> list[str]:
    """Keep short complete sets only when they fit the old sample text budget.

    Completeness alone does not make long strings safe prompt evidence. Never
    relax the per-value limit, and leave incomplete/oversized profiles on the
    existing five-sample path. No warehouse reads or stored-value changes.
    """
    raw = row.get("sample_values")
    if row.get("sample_values_complete") is True:
        values = parse_sample_values(raw)
        if (
            values
            and len(values) <= _MAX_FINITE_VALUES
            and all(isinstance(value, str) for value in values)
            and all(len(value) <= _MAX_SAMPLE_LEN for value in values)
            and len(", ".join(values)) <= _MAX_SAMPLE_CHARS
        ):
            return values
    return (stringify_sample_values(raw, max_len=_MAX_SAMPLE_LEN) or [])[:_MAX_SAMPLES]


def _text(value: Any) -> str:
    return (value or "").strip()


def _distinct(text: str, *others: str) -> str:
    """*text*, or ``""`` when it only repeats one of *others* (case-insensitively)."""
    folded = text.casefold()
    return "" if any(folded == other.casefold() for other in others) else text


def _dash(text: str) -> str:
    return f" — {text}" if text else ""
