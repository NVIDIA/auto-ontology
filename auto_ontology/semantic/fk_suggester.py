# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM inference for columns that look like foreign keys."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from auto_ontology.semantic.deterministic import fk_source_columns
from auto_ontology.utils.column_types import is_string_type
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    invoke_with_structured_output,
)
from auto_ontology.utils.sample_values import stringify_sample_values
from auto_ontology.semantic.models import (
    DescriptionValues,
    FkAndPkResult,
    FkAndPkWithValuesResult,
    PotentialFkResult,
    PotentialFkSuggestion,
)

logger = logging.getLogger(__name__)

_SYSTEM = """\
You review relational table metadata and produce four outputs:

1. fk_suggestions — columns that are likely foreign keys but are not already declared as
   FOREIGN_KEY columns or as the table's single-column primary key. A column that is one part
   of a composite primary key can still be a foreign key (e.g. race_id in
   lap_times(race_id, driver_id, lap)).

   A likely foreign key typically:
   - ends with _id or Id and has a meaningful prefix naming a different entity (e.g. customer_id,
     orderId) — NOT a bare "id"/"_id"/"Id" column or one whose prefix matches the table name,
     unless it is marked is_unique: false
   - has a description that contains words like "references", "identifier of", or names another table
   - has an integer or string type consistent with identifiers
   - semantically points to a row in another table
   - is UUID-typed and is not the table's own primary key

   Omit columns that are measures, physical measurements/dimensions (e.g.
   weight, height, length, width, size, volume), name/label columns (e.g.
   name, title, label, description), timestamps, free text, flags, or
   otherwise unlikely to reference another table. Return an empty list when
   none qualify.

2. pk_column_names — columns that appear to be the table's own primary key even if not
   explicitly declared as such. These are typically a bare "id", "uuid", or "<table_name>_id"
   column of integer or UUID type whose description or name conveys it identifies the table's
   own records. Usually empty or one entry. Only list columns from the candidate list.

3. is_junction_table and junction_table_rationale — classify the table's row grain.
   Set is_junction_table true ONLY when each row represents an association between at least
   two entity roles. At least two columns must be foreign-key roles; two distinct roles may
   point to the same entity. Extra columns may be a surrogate key or relationship properties
   such as role, quantity, ordering, status, or effective dates, but they must describe the
   association rather than establish an independent entity grain.

   Set it false for:
   - an entity table that merely contains ordinary foreign keys
   - a satellite, extension, or detail table with one parent FK plus descriptive attributes
   - lookup/reference tables
   - self-hierarchies with only one relationship role (for example id + parent_id)
   - event or transaction tables whose rows have their own business identity or lifecycle

   Be conservative. Multiple foreign keys alone do not make a table a junction table.

4. not_useful_column_names — columns from "All table columns" whose provided description
   explicitly states that the column carries no useful information, in any wording: for
   example "not useful", "useless", "irrelevant", "meaningless", "no meaning", "ignore this
   column". Decide from the description text only — never from the column name, type, or
   sample values, and never because a description is short, vague, or missing. Usually empty.

The is_unique marker comes from sampled column profiling. A column marked is_unique: false
contains repeated values, so it cannot be the table's own primary key. Never include it in
pk_column_names. If it is identifier-like, including a bare "id", evaluate it as a possible
foreign key using its name, type, description, and samples. Non-uniqueness alone does not prove
that a non-identifier attribute is a foreign key."""

_DESCRIPTION_VALUES_TASK = """

5. description_values — every column in "All table columns" whose description lists values
   the column holds, under any label: possible values, allowed values, examples, sample
   values (e.g. "Possible values: Minor, Moderate, Severe.", "Example: 13 Sep 2024."). For
   each, return:
   - column_name, exactly as given
   - values: each listed value verbatim, in order, without duplicates
   - value_text: every passage that lists the values, copied character for character from
     the description, label and trailing period included. A passage repeated in the
     description is returned once.
   Leave out values mentioned inside an explanatory sentence (e.g. "Type of the robot (e.g.,
   industrial, collaborative)", "NULL means not recorded") and JSON columns whose
   description documents nested keys. Empty when no description lists values."""


# A key column named after another table: ``account_id``, ``raceId``,
# ``CustomerID``. The suffix must be separated from the stem, by an underscore
# or a case change, so ``paid`` or ``valid`` never match.
_ID_SUFFIX = re.compile(r"(?:_[iI][dD]|(?<=[a-z0-9])I[dD])$")

#: Normalized table name -> the (schema, table) pairs that carry it.
KeyTableIndex = Mapping[str, list[tuple[str, str]]]


def _normalize_name(name: str) -> str:
    return name.replace("_", "").lower()


def build_key_table_index(
    rows: Iterable[dict[str, Any]],
) -> dict[str, list[tuple[str, str]]]:
    """Index the tables keyed by exactly one column, by normalized name.

    *rows* carry ``name``, ``pk`` and ``schema_name``, as
    :func:`~auto_ontology.dal.datasources.fetch_table_keys` returns them. A
    table with a composite key or none is left out: a column can only name a
    row of a table whose rows one value identifies.
    """
    index: dict[str, list[tuple[str, str]]] = {}
    for row in rows:
        name = row.get("name")
        if not name or len(declared_pk_column_names(row)) != 1:
            continue
        index.setdefault(_normalize_name(name), []).append(
            (row.get("schema_name") or "", name)
        )
    return index


def name_rule_target(
    column_name: str, table: dict[str, Any], key_tables: KeyTableIndex
) -> str | None:
    """The table *column_name* is named after, when that names exactly one.

    ``<table>_id`` / ``<table>Id`` / ``<table>ID``, with the table name in
    singular or plural, compared without case or underscores. The table's own
    name never counts, and when several schemas hold a matching table only one
    in this table's schema is taken.
    """
    if not _ID_SUFFIX.search(column_name):
        return None
    stem = _normalize_name(_ID_SUFFIX.sub("", column_name))
    if not stem:
        return None
    forms = {stem, f"{stem}s", f"{stem}es"}
    if stem.endswith("y"):
        forms.add(f"{stem[:-1]}ies")
    # Reverse the simple plural spellings too, without treating common
    # singular endings (business, status, analysis) as a trailing plural s.
    if stem.endswith("ies") and len(stem) > 3:
        forms.add(f"{stem[:-3]}y")
    if stem.endswith(("ches", "shes", "xes", "zes", "sses", "uses")):
        forms.add(stem[:-2])
    if stem.endswith("s") and not stem.endswith(("ss", "us", "is")):
        forms.add(stem[:-1])
    own = (table.get("schema_name") or "", table.get("name") or "")
    matches = sorted(
        {match for form in forms for match in key_tables.get(form, []) if match != own}
    )
    if len(matches) > 1:
        matches = [match for match in matches if match[0] == own[0]]
    if len(matches) != 1:
        return None
    schema, name = matches[0]
    return f"{schema}.{name}" if schema else name


#: Column name -> the (schema, table) pairs that have a column of that name.
ColumnTableIndex = Mapping[str, set[tuple[str, str]]]
# (schema, table, column) -> whether the column holds each value once.
KeyCheck = Callable[[str, str, str], bool | None]


def build_column_table_index(
    rows: Iterable[dict[str, Any]],
) -> dict[str, set[tuple[str, str]]]:
    """Index every table of a database by the names of its columns.

    *rows* carry ``name``, ``schema_name`` and ``columns``, as
    :func:`~auto_ontology.dal.datasources.fetch_table_column_names` returns
    them.
    """
    index: dict[str, set[tuple[str, str]]] = {}
    for row in rows:
        table = (row.get("schema_name") or "", row.get("name") or "")
        for column in row.get("columns") or []:
            if column:
                index.setdefault(column, set()).add(table)
    return index


def same_name_rule_tables(
    column: dict[str, Any],
    table: dict[str, Any],
    column_tables: ColumnTableIndex,
    *,
    is_unique: bool | None,
    is_key: KeyCheck | None = None,
) -> list[str]:
    """The other tables with a column named like *column*, when it is a text
    column that repeats its values.

    ``sessions_v.ZoneName`` holding ``eu-west`` once per session names a row
    of ``zone_v``, whose ``ZoneName`` lists each zone once. The model reads
    such a label as a description, so it is never nominated, and a column
    with an attribute is never resolved. A unique column is left out: it is
    the key others refer to. So is one whose uniqueness is unknown.

    Only tables whose same-named column *is_key* confirms to hold each value
    once count, so a ``status`` repeated in every table nominates nothing.
    Without *is_key* nothing is nominated.
    """
    name = column.get("name") or ""
    if is_unique is not False or not is_string_type(column.get("data_type")):
        return []
    own = (table.get("schema_name") or "", table.get("name") or "")
    if is_key is None:
        return []
    return sorted(
        f"{schema}.{other}" if schema else other
        for schema, other in column_tables.get(name, set()) - {own}
        if is_key(schema, other, name)
    )


def declared_pk_column_names(table: dict[str, Any]) -> set[str]:
    pk = table.get("pk") or []
    if isinstance(pk, str):
        return {pk} if pk else set()
    return {str(name) for name in pk if name}


def _candidate_columns(
    columns: list[dict[str, Any]],
    *,
    excluded: set[str],
) -> list[dict[str, Any]]:
    return [
        col
        for col in columns
        if (name := col.get("name"))
        and name not in excluded
        and not col.get("is_foreign_key_target")
    ]


def _format_sample_values(raw: Any) -> str:
    """Return a 'samples: ...' string filtered to ≤30-char values, or empty."""
    values = stringify_sample_values(raw, max_len=30)
    if not values:
        return ""
    return "samples: " + ", ".join(values)


def _format_column_line(col: dict[str, Any], is_unique: bool | None = None) -> str:
    desc = col.get("description") or ""
    suffix = f" — {desc}" if desc else ""
    sample_str = _format_sample_values(col.get("sample_values"))
    if sample_str:
        suffix += f" [{sample_str}]"
    if is_unique is not None:
        suffix += f" [is_unique: {str(is_unique).lower()}]"
    return f"  - {col['name']} ({col.get('data_type', '')}){suffix}"


def _sanitize_description_values(
    raw: list[DescriptionValues], descriptions: dict[str, str]
) -> list[DescriptionValues]:
    """The model's entries for known columns, one per column, with values to store.

    Only values occurring in the column's description (ignoring case) are kept,
    since stored samples steer the SQL literals text-to-SQL writes.
    """
    kept: list[DescriptionValues] = []
    seen: set[str] = set()
    for item in raw:
        name = item.column_name.strip()
        if name not in descriptions or name in seen:
            continue
        description = descriptions[name].casefold()
        values = list(
            dict.fromkeys(
                value
                for v in item.values
                if (value := v.strip()) and value.casefold() in description
            )
        )
        if not values:
            continue
        seen.add(name)
        kept.append(
            DescriptionValues(
                column_name=name,
                values=values,
                value_text=[t for t in item.value_text if t.strip()],
            )
        )
    return kept


def suggest_potential_foreign_keys(
    table: dict[str, Any],
    ctx: dict[str, Any],
    columns_profiling_samples: dict[str, dict[str, Any]] | None = None,
    *,
    extract_description_values: bool = False,
    key_tables: KeyTableIndex | None = None,
    column_tables: ColumnTableIndex | None = None,
    is_same_name_key: KeyCheck | None = None,
) -> PotentialFkResult:
    """Ask the LLM which undeclared columns may be foreign keys.

    *columns_profiling_samples* maps each column to its profiling data
    (``{"sample_values": [...], "is_unique": bool}``) when a live sample was
    available. Columns referenced by declared foreign keys are not candidates:
    they identify rows in this table rather than referencing another table.
    Neither is a single-column primary key, but the parts of a composite one
    are: in ``lap_times(race_id, driver_id, lap)`` two of them reference
    other tables.

    *extract_description_values* also asks, in the same call, which columns'
    descriptions list the values they hold (``Possible values: …``,
    ``Example: …``), returned as ``description_values``.
    """
    columns = ctx.get("columns", [])
    fks = ctx.get("fks", [])
    pk_names = declared_pk_column_names(table)
    known_fk_names = fk_source_columns(fks)
    # Only a one-column key identifies this table's rows by itself; each part
    # of a composite key may reference another table (#1114).
    own_key = pk_names if len(pk_names) == 1 else set()
    excluded = own_key | known_fk_names
    candidates = _candidate_columns(columns, excluded=excluded)

    # A payload-bearing junction can have no FK-suggestion candidates because
    # all of its key columns are already declared. Tables wider than two
    # columns still need the table-grain decision from this same LLM call.
    if not candidates and len(columns) <= 2 and not extract_description_values:
        return PotentialFkResult()

    schema_name = table.get("schema_name") or ""
    table_header = f"{schema_name}.{table['name']}" if schema_name else table["name"]
    known_fk_block = ", ".join(sorted(known_fk_names)) if known_fk_names else "(none)"
    if len(pk_names) > 1:
        pk_line = (
            "Primary key columns (composite; a part may still be a foreign key): "
            + ", ".join(sorted(pk_names))
        )
    else:
        pk_line = "Primary key columns (exclude from suggestions): " + (
            ", ".join(sorted(pk_names)) if pk_names else "(none)"
        )
    profiling = columns_profiling_samples or {}
    all_column_lines = "\n".join(
        _format_column_line(col, (profiling.get(col["name"]) or {}).get("is_unique"))
        for col in columns
        if col.get("name")
    )
    candidate_lines = (
        "\n".join(
            _format_column_line(
                col, (profiling.get(col["name"]) or {}).get("is_unique")
            )
            for col in candidates
        )
        or "  (none)"
    )
    known_fk_lines = (
        "\n".join(
            (
                f"  - {fk.get('source_column')} -> "
                f"{fk.get('target_table') or fk.get('target_table_id') or '(unknown target)'}"
            )
            for fk in fks
            if fk.get("source_column")
        )
        or "  (none)"
    )

    prompt = (
        f"Table: {table_header}\n"
        f"Description: {table.get('description') or ''}\n"
        f"{pk_line}\n"
        f"Known foreign key columns (exclude from suggestions): {known_fk_block}\n"
        f"Known foreign key roles:\n{known_fk_lines}\n"
        f"All table columns:\n{all_column_lines}\n"
        f"Candidate columns:\n{candidate_lines}\n"
    )

    system = _SYSTEM
    output_model: type[FkAndPkResult] = FkAndPkResult
    if extract_description_values:
        system = (
            _SYSTEM.replace("produce four outputs", "produce five outputs", 1)
            + _DESCRIPTION_VALUES_TASK
        )
        output_model = FkAndPkWithValuesResult
    result = invoke_with_structured_output(
        get_llm_client(temperature=0.0),
        [SystemMessage(content=system), HumanMessage(content=prompt)],
        output_model,
    )
    if result is None:
        # Unknown, not "no foreign keys": callers report it (#1112).
        return PotentialFkResult(detection_failed=True)

    column_names = {col.get("name") for col in columns}
    descriptions = {
        col["name"]: col.get("description") or "" for col in columns if col.get("name")
    }
    description_values = (
        _sanitize_description_values(result.description_values, descriptions)
        if isinstance(result, FkAndPkWithValuesResult)
        else []
    )
    # A declared key is a join the catalog already knows; flagging it would
    # cut every table that references it off from this one.
    declared_keys = (
        pk_names
        | known_fk_names
        | {col.get("name") for col in columns if col.get("is_foreign_key_target")}
    )
    not_useful = {
        name
        for raw_name in result.not_useful_column_names
        if (name := raw_name.strip()) in column_names and name not in declared_keys
    }
    llm_pk_names = {
        name
        for raw_name in result.pk_column_names
        if (name := raw_name.strip())
        and (profiling.get(name) or {}).get("is_unique") is not False
    } - not_useful
    allowed = {col["name"] for col in candidates} - not_useful
    filtered: list[PotentialFkSuggestion] = []
    seen: set[str] = set()
    for item in result.fk_suggestions:
        name = item.column_name.strip()
        if not name or name in seen or name not in allowed:
            continue
        seen.add(name)
        filtered.append(
            PotentialFkSuggestion(column_name=name, rationale=item.rationale.strip())
        )
    for col in candidates:
        name = col.get("name", "")
        if name in seen or name in not_useful:
            continue
        is_unique = (profiling.get(name) or {}).get("is_unique")
        if (
            (col.get("data_type") or "").lower() == "uuid"
            # Composite parts remain eligible for explicit LLM nomination,
            # but repetition alone is not evidence that a declared key is an FK.
            and name not in pk_names
            and name not in llm_pk_names
            and is_unique is False
        ):
            seen.add(name)
            filtered.append(
                PotentialFkSuggestion(
                    column_name=name,
                    rationale=(
                        "uuid type, not a declared or inferred primary key — "
                        "almost certainly references another entity"
                    ),
                )
            )

    # *key_tables* (see build_key_table_index) adds a candidate the model left
    # out when its name is another table's name plus an id suffix (#1114). Like
    # the model's picks it is only a nomination: FK resolution still has to
    # find and confirm a target.
    name_only: set[str] = set()
    for col in candidates:
        name = col.get("name", "")
        if name in seen or name in not_useful or not key_tables:
            continue
        target = name_rule_target(name, table, key_tables)
        if target is None:
            continue
        seen.add(name)
        name_only.add(name)
        filtered.append(
            PotentialFkSuggestion(
                column_name=name,
                rationale=f"named after table {target}, which a single column keys",
            )
        )

    # *column_tables* (see build_column_table_index) adds a repeating text
    # column that shares its name with a column of another table, such as
    # sessions_v.ZoneName and zone_v.ZoneName. Also only a nomination.
    for col in candidates:
        name = col.get("name", "")
        if name in seen or name in not_useful or not column_tables:
            continue
        others = same_name_rule_tables(
            col,
            table,
            column_tables,
            is_unique=(profiling.get(name) or {}).get("is_unique"),
            is_key=is_same_name_key,
        )
        if not others:
            continue
        seen.add(name)
        name_only.add(name)
        shown = ", ".join(others[:3]) + (", …" if len(others) > 3 else "")
        filtered.append(
            PotentialFkSuggestion(
                column_name=name,
                rationale=f"repeating text column named like a column of {shown}",
            )
        )

    return PotentialFkResult(
        suggestions=filtered,
        name_rule_only=name_only,
        pk_column_names=sorted(
            name for name in llm_pk_names if name in column_names and name not in seen
        ),
        is_junction_table=result.is_junction_table,
        junction_table_rationale=result.junction_table_rationale.strip(),
        not_useful_column_names=sorted(not_useful),
        description_values=description_values,
    )
