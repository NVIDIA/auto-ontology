# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic column mapping — exclude FK columns."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from auto_ontology.dal.datasources import store_column_descriptions
from auto_ontology.infra.postgres import is_postgres_unreachable
from auto_ontology.semantic.date_format import is_date_type
from auto_ontology.semantic.models import ColumnAttributeSpec, ColumnDescriptionResult
from auto_ontology.semantic.value_notes import EVIDENCE_RULES, prompt_note
from auto_ontology.utils.catalog_reembed import refresh_catalog_embeddings
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    invoke_with_structured_output,
)

logger = logging.getLogger(__name__)

# Wide tables make the model emit one JSON object per column in a single
# structured-output response; large batches generate too many tokens and time
# out. Bucket columns into small batches and describe them concurrently so one
# slow/failed batch never wipes out the whole table's descriptions.
_DESCRIPTION_BATCH_SIZE = 15
_DESCRIPTION_MAX_WORKERS = 1

_DESCRIPTION_SYSTEM = (
    """\
You are a data analyst documenting the columns of a relational table for a \
semantic layer. For every column you are given, write ONE concise sentence \
describing what the column represents in business terms.

Rules:
- Use the column name, data type, and sample values as evidence.
- Keep each description to a single, factual sentence — no speculation.
- For a column that references another table, state the role the reference \
plays in this row ("the customer the order is shipped to"), not only what the \
referenced entity is.
"""
    + EVIDENCE_RULES
    + """
- Return exactly one entry per column provided, using the physical column name."""
)


def _is_word_char(char: str) -> bool:
    """Letters, digits and combining marks in any script.

    Marks count so that Devanagari vowel signs or a decomposed accent stay
    inside their word; Python's ``\\w`` leaves them out.
    """
    return char.isalnum() or unicodedata.category(char).startswith("M")


def _words(text: str) -> list[str]:
    words: list[str] = []
    current: list[str] = []
    for char in text:
        if _is_word_char(char):
            current.append(char)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def to_term_name(table_name: str) -> str:
    """Return a human-readable fallback Term name from a physical table name.

    Words in any script are kept: ``고객`` stays ``고객`` and ``Société_Générale``
    becomes ``Société Générale``. An ASCII-only split used to turn non-Latin
    names into ``""``, a Term that is never embedded and so never retrieved.
    If nothing word-like remains, the stripped table name itself is returned,
    never an empty name.
    """
    stripped = unicodedata.normalize("NFC", table_name.strip())
    separated = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", stripped)
    separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", separated)
    name = " ".join(
        part if part.isupper() else part.capitalize() for part in _words(separated)
    )
    return name or stripped


def fk_source_columns(fks: list[dict[str, Any]]) -> set[str]:
    return {fk["source_column"] for fk in fks if fk.get("source_column")}


def _get_column_samples(
    col: dict[str, Any],
    columns_profiling_samples: dict[str, dict[str, Any]],
) -> list[str]:
    """Profiled sample values for a column.

    Date/time columns are excluded — concrete dates add no business meaning
    (to an LLM description prompt, or as a stand-in when no description
    needed to be generated).
    """
    if is_date_type(col.get("data_type")):
        return []
    name = col.get("name", "")
    samples = (columns_profiling_samples.get(name) or {}).get("sample_values") or []
    return [str(s) for s in samples]


def _describe_column_batch(
    columns: list[dict[str, Any]],
    columns_profiling_samples: dict[str, dict[str, Any]],
    *,
    context: str = "",
    references: dict[str, str] | None = None,
) -> dict[str, str]:
    """Ask the LLM for a business description of a single batch of columns.

    Returns a ``{column_name: description}`` map; empty when the call fails.
    Columns the reply leaves out are asked for once more (see
    :func:`describe_columns`).
    """

    def prompt_for(names: set[str]) -> str:
        lines = []
        for col in columns:
            name = col.get("name", "")
            if name not in names:
                continue
            data_type = col.get("data_type") or "unknown"
            line = f"  - {name} ({data_type})"
            if target := (references or {}).get(name):
                line += f" — references {target}"
            if samples := _get_column_samples(col, columns_profiling_samples):
                line += f" — samples: {', '.join(samples)}"
            if notes := (columns_profiling_samples.get(name) or {}).get("value_notes"):
                line += f" — notes: {prompt_note(notes)}"
            lines.append(line)
        return context + "Columns:\n" + "\n".join(lines)

    requested = {
        c["name"]: c.get("data_type") or "unknown" for c in columns if c.get("name")
    }
    return describe_columns(
        _DESCRIPTION_SYSTEM,
        prompt_for(set(requested)),
        requested,
        reask_prompt=prompt_for,
    )


def describe_columns(
    system_prompt: str,
    prompt: str,
    requested_types: dict[str, str],
    reask_prompt: Callable[[set[str]], str | None] | None = None,
) -> dict[str, str]:
    """Run one column-description prompt and key its answers by column name.

    Returns a ``{column_name: description}`` map; empty when the call fails.

    A reply can parse and still leave a requested column out, give it an empty
    description, or name it in a way that matches no requested column. When
    *reask_prompt* is given and the first call succeeded, those columns are
    asked for once more with ``reask_prompt(missing_names)``; it may return
    ``None`` to skip the re-ask (for example, when the job was cancelled).
    Whatever is still
    undescribed after that is logged by name.
    """
    out = _request_descriptions(system_prompt, prompt, requested_types)
    if out is None:
        return {}
    missing = [name for name in requested_types if name not in out]
    retry_prompt = reask_prompt(set(missing)) if missing and reask_prompt else None
    if retry_prompt is not None:
        logger.info(
            "column descriptions missing for %d of %d columns — asking again: %s",
            len(missing),
            len(requested_types),
            _names_for_log(missing),
        )
        # Match against every requested name, not just the missing ones, so
        # the ambiguity checks still see the real physical columns. Keep only
        # what was missing; the rest is already settled.
        retried = _request_descriptions(
            system_prompt, retry_prompt, requested_types, attempt="re-ask"
        )
        out.update({n: retried[n] for n in missing if retried and n in retried})
        missing = [name for name in requested_types if name not in out]
    if missing:
        logger.warning(
            "no description for %d of %d requested columns: %s",
            len(missing),
            len(requested_types),
            _names_for_log(missing),
        )
    return out


def _names_for_log(names: list[str], limit: int = 20) -> str:
    shown = ", ".join(repr(n) for n in names[:limit])
    return shown + (f" (+{len(names) - limit} more)" if len(names) > limit else "")


def _request_descriptions(
    system_prompt: str,
    prompt: str,
    requested_types: dict[str, str],
    attempt: str = "first call",
) -> dict[str, str] | None:
    """One LLM call, matched to requested names; ``None`` when the call fails."""
    try:
        result = invoke_with_structured_output(
            get_llm_client(temperature=0.0),
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt),
            ],
            ColumnDescriptionResult,
        )
    except Exception:
        logger.warning(
            "column description batch errored (%s) — proceeding without them",
            attempt,
            exc_info=True,
        )
        return None
    if result is None:
        logger.warning(
            "column description batch failed (%s) — proceeding without them", attempt
        )
        return None

    # The prompt annotates each column as "<name> (<dtype>)". When a column name
    # contains spaces or parentheses, the model sometimes echoes the annotation back as
    # the column_name (e.g. "Academic Year (TEXT)"). Accept only the physical
    # name or the complete annotation shown in the prompt. A prefix match can
    # attach an unrequested column's description to a different physical column.
    # Match the name exactly even in an annotation; only its type is allowed to
    # change case. A non-exact spelling of a real physical name is ambiguous.
    annotated = [
        (name, f"{name} (", f"{dtype})".casefold())
        for name, dtype in requested_types.items()
    ]
    folded_names = {name.casefold() for name in requested_types}
    out: dict[str, str] = {}
    exact: dict[str, str] = {}
    for d in result.descriptions:
        raw = d.column_name or ""
        desc = (d.description or "").strip()
        if not desc:
            continue
        if raw in requested_types:
            exact.setdefault(raw, desc)
            continue
        candidates = (
            []
            if raw.casefold() in folded_names
            else [
                name
                for name, prefix, suffix in annotated
                if raw.startswith(prefix) and raw[len(prefix) :].casefold() == suffix
            ]
        )
        if len(candidates) == 1:
            out.setdefault(candidates[0], desc)
        else:
            logger.debug("column description label %r matches no requested column", raw)
    # An exact name is stronger evidence than the prompt annotation, even
    # when the model emits the alias first. Keep the first hit within each rank.
    out.update(exact)
    return out


def _table_context(
    table: dict[str, Any] | None, columns: list[dict[str, Any]], described: int
) -> str:
    """The table a batch of columns belongs to, for the description prompt.

    The column list is added when a batch would not show every column: the
    table has more than one batch, or more columns than are being described.
    """
    lines = []
    if table and table.get("name"):
        lines.append(f"Table: {table['name']}")
        if description := (table.get("description") or "").strip():
            lines.append(f"Table description: {description}")
    names = [col["name"] for col in columns if col.get("name")]
    if len(names) > min(described, _DESCRIPTION_BATCH_SIZE):
        lines.append(f"All columns of the table: {', '.join(names)}")
    return "\n".join(lines) + "\n" if lines else ""


def _generate_column_descriptions(
    columns: list[dict[str, Any]],
    columns_profiling_samples: dict[str, dict[str, Any]] | None,
    *,
    context: str = "",
    references: dict[str, str] | None = None,
) -> dict[str, str]:
    """Ask the LLM for a business description of each column.

    Columns are bucketed into small batches described concurrently, so wide
    tables don't overflow a single structured-output response (which times out).

    Returns a ``{column_name: description}`` map; empty when no columns are
    provided. Batches that fail are simply skipped.
    """
    if not columns:
        return {}

    profiling = columns_profiling_samples or {}
    batches = [
        columns[i : i + _DESCRIPTION_BATCH_SIZE]
        for i in range(0, len(columns), _DESCRIPTION_BATCH_SIZE)
    ]

    descriptions: dict[str, str] = {}
    if len(batches) == 1:
        return _describe_column_batch(
            batches[0], profiling, context=context, references=references
        )

    max_workers = min(len(batches), _DESCRIPTION_MAX_WORKERS)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                _describe_column_batch,
                batch,
                profiling,
                context=context,
                references=references,
            )
            for batch in batches
        ]
        for future in as_completed(futures):
            descriptions.update(future.result())

    return descriptions


def _own_description(col: dict[str, Any]) -> str:
    """The column's own description, not one borrowed from its attributes."""
    raw = col["own_description"] if "own_description" in col else col.get("description")
    return (raw or "").strip()


def lacks_description(col: dict[str, Any]) -> bool:
    """Whether a column's own description is blank or merely repeats its name."""
    description = _own_description(col)
    return not description or description.casefold() == col.get("name", "").casefold()


def fill_missing_column_descriptions(
    table_id: str,
    columns: list[dict[str, Any]],
    columns_profiling_samples: dict[str, dict[str, Any]] | None = None,
    table: dict[str, Any] | None = None,
    all_columns: list[dict[str, Any]] | None = None,
    references: dict[str, str] | None = None,
) -> list[str]:
    """Give each of *columns* lacking a description a short generated one.

    The description is stored on the Column itself, and each written column
    dict is updated in place so the caller's prompts see it. The Column and
    Table rows of the data VDB embed that text, so they are refreshed.
    Every batch is told *table*'s name and description and the names of
    *all_columns* (the whole table, keys included; *columns* when not given),
    so a column is read alongside its neighbours, not only its batch.
    *references* maps a foreign-key column to the ``table.column`` it points
    at, so its description can say which role the reference plays.
    Returns the names of the columns written.
    """
    undocumented = [
        col for col in columns if col.get("name") and lacks_description(col)
    ]
    generated = _generate_column_descriptions(
        undocumented,
        columns_profiling_samples,
        context=_table_context(table, all_columns or columns, len(undocumented)),
        references=references,
    )
    if not generated:
        return []
    written_ids = store_column_descriptions(table_id, generated)
    written: list[str] = []
    for col in undocumented:
        if col.get("id") in written_ids:
            col["description"] = col["own_description"] = generated[col["name"]]
            written.append(col["name"])
    if written_ids:
        try:
            refresh_catalog_embeddings([*written_ids, table_id])
        except Exception as exc:
            if is_postgres_unreachable(exc):
                raise
            logger.warning(
                "data VDB refresh after describing columns of table %s failed",
                table_id,
                exc_info=True,
            )
    return written


def column_attribute_specs(
    columns: list[dict[str, Any]],
    fks: list[dict[str, Any]],
    suggested_fk_columns: set[str] | None = None,
) -> list[ColumnAttributeSpec]:
    """Non-FK columns mapped 1:1 to ColumnAttribute candidates.

    A spec carries the column's own description as evidence for the Term
    prompt only; the attribute's description is written after FK resolution.
    """
    fk_cols = fk_source_columns(fks)
    if suggested_fk_columns:
        fk_cols |= suggested_fk_columns
    return [
        ColumnAttributeSpec(
            source_column=name,
            name=_column_to_attr_name(name),
            datatype=str(col.get("data_type") or ""),
            column_description=None
            if lacks_description(col)
            else _own_description(col),
        )
        for col in columns
        if (name := col.get("name", "")) and name not in fk_cols
    ]


def fk_target_table_names(fks: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for fk in fks:
        tgt = fk.get("target_table")
        if tgt and tgt not in seen:
            seen.add(tgt)
            out.append(tgt)
    return out


def _column_to_attr_name(column_name: str) -> str:
    parts = re.split(r"[_\s]+", column_name.strip())
    if not parts:
        return column_name
    return parts[0].lower() + "".join(p.capitalize() for p in parts[1:] if p)
