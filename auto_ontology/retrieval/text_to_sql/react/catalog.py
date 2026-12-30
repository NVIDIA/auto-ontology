# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Free-text search of the catalog, for ``retrieve``'s two schema purposes.

The catalog is the database as described: its tables and columns, and the
Terms and ColumnAttributes laid over them. ``purpose="sql"`` is answered from
here directly and ``purpose="information"`` through :mod:`information`, which
renders these same hits as prose. The third purpose, ``conversation``, is not
the catalog and lives in :mod:`conversation`.

The fixed pipeline searches once, on entities an LLM extracted from the
question, and then filters the hits with more LLM calls. This tool takes the
opposite position: the model writes the query — the question, a follow-up such
as "how is customer ID calculated", or a bare column name — and the tool runs
the same searches the pipeline runs, with no LLM inside. What to look for, and
whether what came back is relevant, are the policy's decisions, so they are the
ones training can improve.

One call does three things, all through existing data-access functions:

1. **Search by meaning** — :func:`_get_candidates_information` over the
   semantic layer: Terms stand for tables and ColumnAttributes for columns,
   since their text is the processed, natural-language description of the
   data; definitions and analyses are searched as themselves. Tables and
   columns the semantic layer has no row for — foreign keys, all-key link
   tables — are searched in the data collection instead.
2. **Search by name** — :func:`fetch_global_search`, the catalog's substring
   search, which finds codes an embedding misses (``CDSCode``, ``T-BIL``). A
   word that looks copied from a schema is also matched against physical table
   and column names, which attribute display names do not carry. A name in
   backticks or double quotes — in the query, or in the question and its
   evidence — is matched whole.
3. **Expand one step along the graph** — a term's tables
   (:func:`fetch_term_table_pairs`) and an attribute's owning column
   (:func:`fetch_attr_column_contexts`), each table with its columns, stored
   values and semantic FKs (:func:`fetch_tables_by_ids`), the join route from
   every new table to the tables earlier calls already showed
   (:func:`find_join_path`), and the near-copies of every new table
   (:mod:`.siblings`).

The model sees only tables and columns, with their descriptions.

The result is rendered as text and capped in size. The same query against the
same catalog returns the same text.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from typing import Any, NamedTuple

import sqlglot
from sqlglot import exp

from auto_ontology.catalog.constants import Labels
from auto_ontology.dal.attributes import (
    fetch_attr_column_contexts,
    find_join_path,
    semantic_fk_is_data_backed,
)
from auto_ontology.dal.candidates import expand_info
from auto_ontology.dal.datasources import (
    fetch_composite_foreign_keys,
    fetch_schema_ids_for_database,
    fetch_tables_by_ids,
)
from auto_ontology.dal.search import fetch_global_search, search_tokens
from auto_ontology.dal.supplements import fetch_notes_for_tables
from auto_ontology.dal.terms import fetch_semantic_coverage, fetch_term_table_pairs
from auto_ontology.infra.feature_flags import is_flag_enabled
from auto_ontology.retrieval.data_access.candidates import _get_candidates_information
from auto_ontology.retrieval.text_to_sql.react import config, grounding, jsonb_render
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.siblings import sibling_lines
from auto_ontology.semantic.supplement_notes import with_notes
from auto_ontology.utils.column_types import is_string_type
from auto_ontology.utils.sql_identifiers import quoted_identifier
from auto_ontology.utils.retriever import (
    get_data_objects_retriever,
    get_semantic_objects_retriever,
)
from auto_ontology.semantic.constants import (
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_SQL_ATTRIBUTE,
    LABEL_TERM,
    REL_REPRESENTS,
)

logger = logging.getLogger(__name__)

#: What the model may narrow a search to, and the semantic labels each covers.
KIND_LABELS: dict[str, list[str]] = {
    "term": [LABEL_TERM],
    "attribute": [LABEL_COLUMN_ATTRIBUTE],
    "definition": [LABEL_SQL_ATTRIBUTE],
    "analysis": [Labels.CUSTOM_ANALYSIS],
}

#: The physical names an identifier-like word is also matched against.
_PHYSICAL_LABELS: dict[str, str] = {
    LABEL_TERM: Labels.TABLE,
    LABEL_COLUMN_ATTRIBUTE: Labels.COLUMN,
}

#: Hits kept per label from the meaning search. Attributes get the most because
#: columns are what a query is written from; definitions are few and long.
_PER_LABEL_K: dict[str, int] = {
    LABEL_TERM: 8,
    LABEL_COLUMN_ATTRIBUTE: 15,
    LABEL_SQL_ATTRIBUTE: 3,
    Labels.CUSTOM_ANALYSIS: 3,
}

#: Physical rows searched, then kept, for what the semantic layer leaves out.
#: More are searched than kept because covered rows are dropped after ranking,
#: and would otherwise crowd an uncovered one out of a small top k.
_PHYSICAL_SEARCH_K: dict[str, int] = {Labels.TABLE: 10, Labels.COLUMN: 20}
_PHYSICAL_KEEP: dict[str, int] = {Labels.TABLE: 3, Labels.COLUMN: 5}

_NAME_SEARCH_LIMIT = 10
_TERM_TABLE_LIMIT = 3
_JOIN_PAIRS_PER_CALL = 10
_MAX_DEFINITION_CHARS = 500
_MAX_SAMPLE_VALUES = 5
# A word the model most likely copied from a schema rather than wrote in
# English: it has an underscore, a hyphen, a digit, or a capital inside it.
_IDENTIFIER_RE = re.compile(r"^(?=.*[_\-\d]|.+[A-Z]).+$")

# A name quoted the way SQL quotes an identifier, in backticks or double quotes.
_QUOTED_RE = re.compile(r"`([^`]+)`|\"([^\"]+)\"")

#: What a name quoted in the question or its evidence is searched against.
_QUOTED_NAME_TYPES = {LABEL_TERM, LABEL_COLUMN_ATTRIBUTE, *_PHYSICAL_LABELS.values()}

#: A word with a piece shorter than this is never searched in pieces: a piece
#: that short is in most of the catalog's names.
_MIN_PIECE_CHARS = 2


def resolve_kinds(kinds: list[str] | None) -> list[str]:
    """Labels to search for *kinds*; every label when none or none are known.

    Saved custom analyses are left out while ``custom_analysis_enabled`` is off,
    so the agent is never shown one (asking for ``analysis`` alone falls back to
    everything else).
    """
    labels = [
        label for kind in (kinds or []) for label in KIND_LABELS.get(kind.lower(), [])
    ]
    everything = [label for labels in KIND_LABELS.values() for label in labels]
    if is_flag_enabled("custom_analysis_enabled"):
        return labels or everything
    labels = [label for label in labels if label != Labels.CUSTOM_ANALYSIS]
    return labels or [label for label in everything if label != Labels.CUSTOM_ANALYSIS]


def _quoted_names(text: str) -> list[str]:
    """The names *text* quotes in backticks or double quotes, as written."""
    names = (m.group(1) or m.group(2) for m in _QUOTED_RE.finditer(text))
    return list(dict.fromkeys(n.strip() for n in names if n.strip()))


def _identifier_words(query: str) -> list[str]:
    """Words outside quotes to search as names: those that look copied from a schema.

    A query of one word is that word alone, with no sentence around it to tell
    it from English, so it is searched as a name too: ``custref`` has no
    underscore, digit or capital, and would otherwise never reach a column.
    """
    rest = _QUOTED_RE.sub(" ", query)
    words = [w for w in (w.strip("\"'`.,;:()[]?") for w in rest.split()) if w]
    if len(words) > 1 or _quoted_names(query):
        words = [w for w in words if _IDENTIFIER_RE.match(w)]
    return list(dict.fromkeys(words))


def _word_token_lists(word: str) -> list[list[str]]:
    """Token lists to search *word* by, each tried only when the one before found nothing.

    The word whole first, separators included. Then split at its separators,
    so the same name written with another separator is still found -- unless a
    piece is too short to mean anything alone.
    """
    whole = [word.lower()]
    pieces = search_tokens(word)
    if not pieces or pieces == whole or min(map(len, pieces)) < _MIN_PIECE_CHARS:
        return [whole]
    return [whole, pieces]


def _meaning_hits(ctx: ToolContext, query: str, labels: list[str]) -> list[dict]:
    return list(
        _get_candidates_information(
            get_semantic_objects_retriever(),
            query,
            list_of_semantic=labels,
            database_name=ctx.database_name,
            per_label_k={label: _PER_LABEL_K.get(label, 5) for label in labels},
        )
    )


def _uncovered_physical_hits(
    ctx: ToolContext, query: str, labels: list[str]
) -> list[dict]:
    """Tables and columns by meaning that no Term or ColumnAttribute stands for.

    Foreign-key columns get no attribute and all-key link tables no Term, so
    the semantic search alone could never land on them.
    """
    physical = [_PHYSICAL_LABELS[lb] for lb in labels if lb in _PHYSICAL_LABELS]
    if not physical:
        return []
    hits = list(
        _get_candidates_information(
            get_data_objects_retriever(),
            query,
            list_of_semantic=physical,
            database_name=ctx.database_name,
            per_label_k={label: _PHYSICAL_SEARCH_K[label] for label in physical},
        )
    )
    covered_columns, covered_tables = fetch_semantic_coverage(
        [str(h["id"]) for h in hits if h.get("label") == Labels.COLUMN],
        [str(h["id"]) for h in hits if h.get("label") == Labels.TABLE],
    )
    covered = {Labels.COLUMN: covered_columns, Labels.TABLE: covered_tables}
    kept: list[dict] = []
    counts = dict.fromkeys(physical, 0)
    for hit in hits:
        label = hit.get("label")
        if label not in counts or str(hit.get("id")) in covered[label]:
            continue
        if counts[label] < _PHYSICAL_KEEP[label]:
            counts[label] += 1
            kept.append(hit)
    return kept


def _name_scopes(
    object_types: set[str], schema_ids: list[str]
) -> list[tuple[set[str], list[str] | None]]:
    """*object_types* split into the physical ones, under *schema_ids*, and the rest."""
    if not schema_ids:
        return [(object_types, None)]
    physical = object_types & set(_PHYSICAL_LABELS.values())
    rest = object_types - physical
    return [
        (types, ids) for types, ids in ((physical, schema_ids), (rest, None)) if types
    ]


def _names_found(
    tokens: list[str],
    object_types: set[str],
    schema_ids: list[str],
    *,
    include_description: bool,
) -> list[dict]:
    if not tokens:
        return []
    return [
        row
        for types, data_ids in _name_scopes(object_types, schema_ids)
        for row in fetch_global_search(
            tokens,
            types,
            include_description=include_description,
            data_ids=data_ids,
            limit=_NAME_SEARCH_LIMIT,
        )
    ]


def _name_hits(ctx: ToolContext, query: str, labels: list[str]) -> list[dict]:
    """Substring hits on names: the whole query, then each name in it.

    The whole query has to match every token in one name or one description,
    which a sentence rarely does — so a name the query quotes, and a word that
    looks copied from a schema, is also searched alone, by name only, and
    against physical names too. A quoted name is matched whole, and so are the
    names the question and its evidence quote, on the episode's first call. A
    word inside a name quoted in the same call is not searched alone: it would
    add every name sharing that word to the one the quote names exactly.

    Physical names are searched in the target database only: the search keeps
    its first rows across the whole catalog, and with many databases sharing a
    table or column name the target's copy can fall outside them. Terms and
    attributes do not live under a schema, which the scope would rule out
    entirely; their tables are narrowed to the database when they are resolved.
    """
    semantic = set(labels)
    physical = semantic | {
        _PHYSICAL_LABELS[lb] for lb in labels if lb in _PHYSICAL_LABELS
    }
    query_quoted = [name.lower() for name in _quoted_names(query)]
    episode_quoted: list[str] = []
    if not ctx.quoted_names_searched:
        ctx.quoted_names_searched = True
        episode_quoted = [
            name.lower() for name in _quoted_names(f"{ctx.question}\n{ctx.evidence}")
        ]
    quoted = query_quoted + episode_quoted
    searches = [([search_tokens(query)], True, semantic)]
    searches += [([[name]], False, physical) for name in query_quoted]
    searches += [
        (_word_token_lists(word), False, physical)
        for word in _identifier_words(query)
        if not any(word.lower() in name for name in quoted)
    ]
    searches += [([[name]], False, _QUOTED_NAME_TYPES) for name in episode_quoted]
    schema_ids = (
        fetch_schema_ids_for_database(ctx.database_name) if ctx.database_name else []
    )

    raw: list[dict] = []
    for token_lists, include_description, object_types in searches:
        for tokens in token_lists:
            found = _names_found(
                tokens,
                object_types,
                schema_ids,
                include_description=include_description,
            )
            raw += found
            if found:
                break
    hits = [{"id": h["id"], "label": h["label"], "name": h.get("name")} for h in raw]
    extra = expand_info([{"id": h["id"], "label": h["label"]} for h in hits])
    enriched: list[dict] = []
    for hit in hits:
        fields = extra.get(hit["id"]) or extra.get(str(hit["id"]))
        if hit["label"] == LABEL_SQL_ATTRIBUTE and not fields:
            continue
        hit.update(fields or {})
        enriched.append(hit)
    return enriched


def _merge_hits(*searches: list[dict]) -> list[dict]:
    """Hits in search order, each once."""
    merged: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for hit in [h for hits in searches for h in hits]:
        if hit.get("id") is None:
            continue
        key = (str(hit.get("label")), str(hit["id"]))
        if key in seen:
            continue
        seen.add(key)
        merged.append(hit)
    return merged


def _hit_table_ids(hit: dict) -> list[str]:
    return [
        str(table["id"])
        for table in hit.get("relevant_tables") or []
        if isinstance(table, dict) and table.get("id") is not None
    ]


def _resolve_tables(
    ctx: ToolContext, hits: list[dict]
) -> tuple[list[str], dict[str, set[str]]]:
    """Tables the hits live on, in hit order, plus which columns each matched.

    A term stands for the tables it represents, not the ones that merely
    reference it, and an attribute for the column that owns it.
    """
    table_ids: list[str] = []
    matched: dict[str, set[str]] = {}
    for _hit, ids, column in _hit_targets(ctx, hits):
        if ids and column:
            matched.setdefault(ids[0], set()).add(column)
        table_ids += [tid for tid in ids if tid not in table_ids]
    return table_ids, matched


def _hit_targets(
    ctx: ToolContext, hits: list[dict]
) -> list[tuple[dict, list[str], str | None]]:
    """Each hit with the tables it stands for and the column it names, if one."""
    attr_ids = [str(h["id"]) for h in hits if h.get("label") == LABEL_COLUMN_ATTRIBUTE]
    attr_contexts = (
        fetch_attr_column_contexts(attr_ids, database_name=ctx.database_name)
        if attr_ids
        else {}
    )
    term_ids = [str(h["id"]) for h in hits if h.get("label") == LABEL_TERM]
    term_tables: dict[str, list[str]] = {}
    if term_ids:
        for pair in fetch_term_table_pairs(
            term_ids=term_ids, database_name=ctx.database_name
        ):
            if pair.get("path") != REL_REPRESENTS:
                continue
            tables = term_tables.setdefault(str(pair["term_id"]), [])
            if len(tables) < _TERM_TABLE_LIMIT and str(pair["table_id"]) not in tables:
                tables.append(str(pair["table_id"]))

    targets: list[tuple[dict, list[str], str | None]] = []
    for hit in hits:
        label = hit.get("label")
        hit_id = str(hit["id"])
        column: str | None = None
        if label == Labels.TABLE:
            ids = [hit_id]
        elif label == LABEL_COLUMN_ATTRIBUTE:
            context = attr_contexts.get(hit_id) or {}
            ids = [str(context["table_id"])] if context.get("table_id") else []
            column = context.get("col_name") or None
        elif label == LABEL_TERM:
            ids = term_tables.get(hit_id, [])
        else:
            ids = _hit_table_ids(hit)
            if label == Labels.COLUMN and hit.get("name"):
                column = str(hit["name"])
        targets.append((hit, ids, column))
    return targets


def _in_database(ctx: ToolContext, table: dict) -> bool:
    """Whether *table* is one the episode can query.

    The catalog can still hold a database whose connection is gone; its tables
    would send the model after SQL that has nowhere to run.
    """
    database_name = table.get("database_name")
    if ctx.database_name:
        return database_name == ctx.database_name
    if not database_name or not ctx.connectors:
        return True
    return any(
        getattr(c, "database_name", None) == database_name for c in ctx.connectors
    )


def _without_flagged_columns(table: dict) -> dict:
    """*table* without the columns flagged not useful, except its partition columns.

    The flag says a column carries nothing a question needs; shown, it still
    invites a filter, and the answer then drops rows the question wanted. A
    partition column stays even when flagged, so the partition columns take
    precedence over the flag: the table line names them, and a question that
    bounds one needs the column for its filter.
    """
    columns = table.get("columns") or []
    partition = _partition_lowered(table)
    return {
        **table,
        "columns": [
            c
            for c in columns
            if not c.get("is_not_useful")
            or str(c.get("name") or "").lower() in partition
        ],
    }


def _with_own_descriptions(table: dict) -> dict:
    """*table* with each column described by its catalog description alone.

    Unless :func:`config.attribute_descriptions_enabled`, in which case the
    description already chosen between the column's and its attribute's stays.
    """
    if config.attribute_descriptions_enabled():
        return table
    columns = [
        {
            **c,
            "description": c.get("own_description"),
            "description_certified": bool(c.get("own_description_certified")),
        }
        for c in table.get("columns") or []
    ]
    return {**table, "columns": columns}


def _with_notes(table: dict, notes: list[dict]) -> dict:
    """*table* with its and its columns' Supplement notes, as ``supplement_notes``."""

    def of(column: dict) -> list[dict]:
        if column.get("id"):
            return [n for n in notes if str(n.get("column_id")) == str(column["id"])]
        return [n for n in notes if n.get("column_name") == column.get("name")]

    return {
        **table,
        "supplement_notes": [n for n in notes if not n.get("column_id")],
        "columns": [
            {**c, "supplement_notes": of(c)} for c in table.get("columns") or []
        ],
    }


def _holds_no_value(column: dict) -> bool:
    """Whether profiling proved *column* NULL in every row (``sample_values`` of ``[]``)."""
    return column.get("sample_values") == []


def _without_sample_values(table: dict) -> dict:
    """*table* without its sample values; a column's "no value" mark is not one."""
    columns = [
        {**c, "sample_values": [] if _holds_no_value(c) else None}
        for c in table.get("columns") or []
    ]
    return {**table, "columns": columns}


def _qualified(table: dict) -> str:
    return ".".join(p for p in (table.get("schema_name"), table.get("name")) if p)


def _partition_names(table: dict) -> list[str]:
    """The table's recorded partition columns that are still its columns.

    Empty when nothing is recorded. A recorded name the table no longer has is
    left out everywhere: the record can be older than the columns, and a
    filter on a column that is gone is not a query.
    """
    names = table.get("partition_columns")
    if not isinstance(names, (list, tuple)):
        return []
    current = {str(c.get("name") or "").lower() for c in table.get("columns") or []}
    return [str(name) for name in names if name and str(name).lower() in current]


def _partition_lowered(table: dict) -> frozenset[str]:
    return frozenset(name.lower() for name in _partition_names(table))


def _compact_partition_note(table: dict) -> str:
    """The short form of :func:`_partition_note`, for a table already explained."""
    names = _partition_names(table)
    return f" [partitioned by: {', '.join(names)}]" if names else ""


def _partition_note(table: dict) -> str:
    """What the table line says about partitioning; empty when nothing is recorded.

    Rendered from the stored field, not written into a description, so it is
    never clipped and its wording can change without a new ingest. It invites
    a filter only where the question itself bounds the column's own values: a
    filter the question did not ask for, or a guessed value, drops rows it
    wanted.
    """
    names = _partition_names(table)
    if not names:
        return ""
    if len(names) == 1:
        return (
            f" [partition column: {names[0]} — filter on it only when the question "
            "bounds this column's own values; never invent a filter or guess a "
            "value]"
        )
    return (
        f" [partition columns: {', '.join(names)} — filter on one only when the "
        "question bounds that column's own values; never invent a filter or "
        "guess a value]"
    )


def _clip(text: Any, limit: int) -> str:
    collapsed = " ".join(str(text or "").split())
    if not config.catalog_clipping_enabled() or len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1] + "…"


def sample_values_complete(column: dict) -> bool | None:
    """Whether *column*'s stored values are all it holds; ``None`` if not known.

    A JSON column's values are its key names, capped, so never all of it: a
    flag stored while the column was still text does not carry over.
    """
    complete = column.get("sample_values_complete")
    if complete is True and jsonb_render.is_json_type(column.get("data_type")):
        return False
    return complete


def _sample_values(values: Any, complete: bool | None = None) -> str:
    """*values* as the column line shows them, or ``""`` when there are none.

    *complete* is whether they are all the column's values. A full list is
    shown whole and says so; a partial one says it holds examples, so the model
    looks a value up rather than conclude one it was not shown does not exist.
    A full list says when it was full, since rows added after profiling can
    hold new values. ``None`` (not known) shows the values unlabelled.
    """
    if not values:
        return ""
    if isinstance(values, str):
        values = [values]
    if config.catalog_clipping_enabled() and not complete:
        values = list(values)[:_MAX_SAMPLE_VALUES]
    shown = ", ".join(repr(v) for v in values)
    if complete is None:
        return f"values: {shown}"
    label = "all when profiled" if complete else "examples, not all"
    return f"values ({label}): {shown}"


#: Tags a column the search matched, so a table that shows every column still
#: says which of them the question is about -- opaque names give no other hint.
_MATCH_MARK = " ← matches the query"


#: Says a column held no value when it was profiled. It is a snapshot from
#: compile time: a table loaded afterwards may fill the column, so the line is
#: a hint to prefer another column and no ban on this one.
_EMPTY_COLUMN_MARK = (
    "no values when profiled at compile time; "
    "prefer another column unless the question needs this one"
)


#: Marks a description or definition a person certified. The model is told to
#: prefer these over uncertified ones that compete.
_CERTIFIED_MARK = "[certified]"


def _described(text: Any, certified: Any) -> str:
    """*text* clipped for display, marked when it is certified."""
    clipped = _clip(text, config.max_description_chars())
    return f"{_CERTIFIED_MARK} {clipped}" if certified else clipped


def _key_marks(table: dict) -> dict[str, str]:
    """The mark *table*'s primary key column gets, by lowercase name.

    Only a single-column key is marked. A key of several columns is not: named
    on its columns, it reads as "many rows per entity" and invites a
    ``COUNT(DISTINCT ...)`` where the question counts rows; and marking any one
    of them alone would claim it identifies a row.
    """
    keys = [str(k) for k in table.get("pk") or []]
    return {keys[0].lower(): " PRIMARY KEY"} if len(keys) == 1 else {}


_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _sql_name(*parts: str | None, dialect: str = "") -> str:
    """*parts* joined by dots, each quoted only when it is not a plain name.

    Join text is copied into queries, where ``Order ID`` unquoted does not
    parse; a plain name stays bare, as the rest of the catalog shows it.
    """
    return ".".join(
        p if _PLAIN_NAME.fullmatch(p) else quoted_identifier(p, dialect or None)
        for p in (str(part) for part in parts if part)
    )


def _composite_key_lines(table: dict, dialect: str = "") -> list[str]:
    """*table*'s declared keys of more than one column, one line each.

    Each column of such a key is marked on its own line at most as referencing
    one table; this line says the columns are a key only together, so a join
    on one of them alone is not taken for the key.
    """
    lines = []

    def names(columns: Iterable[str]) -> str:
        return ", ".join(_sql_name(c, dialect=dialect) for c in columns)

    keys = [str(k) for k in table.get("pk") or []]
    if len(keys) > 1:
        lines.append(f"  PRIMARY KEY ({names(keys)})")
    for key in table.get("composite_fks") or []:
        pairs = key.get("pairs") or []
        referenced = _sql_name(
            key.get("referenced_schema"), key.get("referenced_table"), dialect=dialect
        )
        lines.append(
            f"  FOREIGN KEY ({names(p['source_column'] for p in pairs)}) "
            f"REFERENCES {referenced} "
            f"({names(p['target_column'] for p in pairs)})"
        )
    return lines


def _column_head(column: dict, key_marks: dict[str, str]) -> str:
    head = f"  {column.get('name')} {column.get('data_type') or ''}".rstrip()
    return head + key_marks.get(str(column.get("name") or "").lower(), "")


def _column_line(
    column: dict,
    key_marks: dict[str, str],
    matched: set[str] | frozenset[str] = frozenset(),
    partition: frozenset[str] = frozenset(),
) -> str:
    """One column; *matched* is the lowercase names the search matched.

    A JSON column whose description documents its keys gets one more line per
    key, with the expression that reads it (:mod:`.jsonb_render`).

    *partition* is the lowercase names of the table's partition columns.
    """
    parts = [_column_head(column, key_marks)]
    if str(column.get("name") or "").lower() in matched:
        parts.append(_MATCH_MARK)
    json_keys = jsonb_render.parse(column.get("description"), column.get("data_type"))
    details = []
    if _holds_no_value(column):
        details.append(_EMPTY_COLUMN_MARK)
    if str(column.get("name") or "").lower() in partition:
        details.append("partition column")
    if json_keys is not None:
        details.append(
            _described(json_keys.summary, column.get("description_certified"))
        )
    elif column.get("description"):
        details.append(
            _described(column["description"], column.get("description_certified"))
        )
    if samples := _sample_values(
        column.get("sample_values"), sample_values_complete(column)
    ):
        details.append(samples)
    if column.get("format"):
        details.append(f"format: {column['format']}")
    if column.get("value_notes"):
        details.append(
            f"notes: {_clip(column['value_notes'], config.max_description_chars())}"
        )
    if column.get("semantic_fk"):
        details.append(f"references {column['semantic_fk']}")
    if details:
        parts.append(" — " + "; ".join(details))
    line = with_notes("".join(parts), column.get("supplement_notes") or [], "    ")
    if json_keys is None:
        return line
    keys = jsonb_render.key_lines(
        str(column.get("name") or ""),
        column.get("data_type"),
        json_keys,
        lambda text: _clip(text, config.max_description_chars()),
    )
    return "\n".join([line, *keys])


def _is_partition(column: dict, partition: frozenset[str]) -> bool:
    return str(column.get("name") or "").lower() in partition


def _shown_columns(table: dict, matched: set[str]) -> tuple[list[dict], int]:
    """Columns to render for *table*, and how many were left out.

    A table at or under the column cap shows every column. A wider one shows
    the columns a query is most likely to need, up to the cap, taken in this
    order: the columns the search matched, the key, the partition columns up
    to half the cap, the columns that reference another table, then the
    remaining partition columns. The partition columns thus cannot push out a
    match, the key or a reference, and the table line names every one of them
    whether shown or not.
    """
    columns = list(table.get("columns") or [])
    cap = config.max_columns_per_table()
    if len(columns) <= cap:
        return columns, 0
    keys = {str(k) for k in table.get("pk") or []}
    lowered = {m.lower() for m in matched}
    partition = _partition_lowered(table)

    def priority(column: dict) -> int:
        name = str(column.get("name") or "")
        if name.lower() in lowered:
            return 0
        if name in keys or name.lower() in partition:
            return 1
        return 2 if column.get("semantic_fk") else 3

    ranked = sorted((c for c in columns if priority(c) < 3), key=priority)
    kept: set[int] = set()

    def take(group: list[dict], most: int = cap) -> None:
        added = 0
        for column in group:
            if len(kept) >= cap or added >= most:
                return
            if id(column) not in kept:
                kept.add(id(column))
                added += 1

    partition_columns = [c for c in ranked if _is_partition(c, partition)]
    take([c for c in ranked if priority(c) == 0])
    take([c for c in ranked if str(c.get("name") or "") in keys])
    take(partition_columns, max(1, cap // 2))
    take([c for c in ranked if c.get("semantic_fk")])
    take(partition_columns)
    chosen = [c for c in ranked if id(c) in kept]
    return chosen, len(columns) - len(chosen)


def _table_block(
    table: dict, matched: set[str], seen_before: bool, *, dialect: str = ""
) -> str:
    note = _compact_partition_note(table) if seen_before else _partition_note(table)
    header = f"TABLE {_qualified(table)}{note}"
    if table.get("description"):
        header += (
            f" — {_described(table['description'], table.get('description_certified'))}"
        )
    key_marks = _key_marks(table)
    partition = _partition_lowered(table)
    if seen_before:
        lowered = {m.lower() for m in matched}
        columns = [
            c
            for c in table.get("columns") or []
            if str(c.get("name")).lower() in lowered
        ]
        lines = [header + " (shown earlier; matched columns only)"]
        return "\n".join(
            lines + [_column_line(c, key_marks, partition=partition) for c in columns]
        )
    columns, hidden = _shown_columns(table, matched)
    lowered = {m.lower() for m in matched}
    lines = [with_notes(header, table.get("supplement_notes") or [], "  ")]
    lines += [_column_line(c, key_marks, lowered, partition) for c in columns]
    lines += _composite_key_lines(table, dialect)
    if hidden:
        lines.append(
            f"  … {hidden} more columns not shown; retrieve with a narrower query "
            "to see them"
        )
    return "\n".join(lines)


def _short_table_block(table: dict, matched: set[str], *, dialect: str = "") -> str:
    """*table* in a few lines, for when its full block does not fit.

    Keeps the description and the columns a query most likely needs -- the
    matched ones, the key, the partition columns and the foreign keys -- without
    their descriptions, and says how to see the rest.
    """
    header = f"TABLE {_qualified(table)}{_compact_partition_note(table)}"
    if table.get("description"):
        header += (
            f" — {_described(table['description'], table.get('description_certified'))}"
        )
    keys = {str(k) for k in table.get("pk") or []}
    key_marks = _key_marks(table)
    lowered = {m.lower() for m in matched}
    columns = list(table.get("columns") or [])
    partition = _partition_lowered(table)

    def priority(column: dict) -> int:
        name = str(column.get("name") or "")
        if name.lower() in lowered:
            return 0
        if name in keys or name.lower() in partition:
            return 1
        return 2 if column.get("semantic_fk") else 3

    cap = config.max_columns_per_table()
    # Priority picks which columns survive the cap; they still print in table
    # order, as the full block does.
    ranked = sorted((c for c in columns if priority(c) < 3), key=priority)
    chosen = {id(c) for c in ranked[:cap]}
    kept = [c for c in columns if id(c) in chosen]
    lines = [
        with_notes(
            header + " (shortened to fit)", table.get("supplement_notes") or [], "  "
        )
    ]
    for column in kept:
        line = _column_head(column, key_marks)
        if str(column.get("name") or "").lower() in lowered:
            line += _MATCH_MARK
        if column.get("semantic_fk"):
            line += f" — references {column['semantic_fk']}"
        if _holds_no_value(column):
            line += f" — {_EMPTY_COLUMN_MARK}"
        lines.append(line)
    lines += _composite_key_lines(table, dialect)
    tail = []
    if hidden := len(columns) - len(kept):
        tail.append(
            f"  … {hidden} more columns not shown; retrieve {_qualified(table)} "
            "to see all of them"
        )
    # The key lists are the only part that can grow without bound, so they get
    # whatever room the table and column lines leave under the observation limit
    # (less the separator _cap adds); otherwise _cap would drop the whole table.
    room = config.max_observation_chars() - 2 - len("\n".join(lines + tail))
    for column in kept:
        json_keys = jsonb_render.parse(
            column.get("description"), column.get("data_type")
        )
        if json_keys is None:
            continue
        name = str(column.get("name") or "")
        line = f"  {name} keys: " + jsonb_render.key_names(
            name, column.get("data_type"), json_keys
        )
        if len(line) + 1 > room:
            if room - 1 > len(f"  {name} keys: ") + 1:
                lines.append(line[: room - 2] + "…")
            break
        lines.append(line)
        room -= len(line) + 1
    return "\n".join(lines + tail)


def _definition_block(hit: dict) -> str | None:
    """A line for a hit that carries meaning beyond a table: a definition."""
    label = hit.get("label")
    name = hit.get("name") or hit.get("text") or ""
    description = _clip(hit.get("description"), config.max_description_chars())
    if label == LABEL_SQL_ATTRIBUTE:
        line = f"ATTRIBUTE {name}"
        if hit.get("term_name"):
            line += f" (of {hit['term_name']})"
        # After the dash: the text before it is read back as the name.
        detail = " ".join(
            part
            for part in (_CERTIFIED_MARK if hit.get("certified") else "", description)
            if part
        )
        if detail:
            line += f" — {detail}"
        if hit.get("sql"):
            line += f"\n  SQL: {_clip(hit['sql'], _MAX_DEFINITION_CHARS)}"
        return line
    if label == Labels.CUSTOM_ANALYSIS:
        line = f"ANALYSIS {name}" + (f" — {description}" if description else "")
        if hit.get("sql"):
            line += f"\n  SQL: {_clip(hit['sql'], _MAX_DEFINITION_CHARS)}"
        return line
    return None


def _anchor_column_id(table: dict) -> str | None:
    """Use a catalog column ID from this exact table as its join anchor."""
    columns = table.get("columns") or []
    return columns[0].get("id") if columns else None


def _dialect(ctx: ToolContext, database_name: str | None) -> str:
    """The sqlglot dialect of *database_name*'s connector; generic when unknown."""
    for connector in ctx.connectors:
        if (
            not database_name
            or getattr(connector, "database_name", None) == database_name
        ):
            return getattr(connector, "dialect", None) or ""
    return ""


def _join_operand(
    column: str, data_type: str, other_type: str, *, trim: bool, dialect: str
) -> str:
    """*column* as one side of a join compares it, the way ``resolve_semantic_fks``
    confirmed the edge.

    A text column compared with one of another type is compared as text, so the
    other side is cast: Postgres and its kin refuse ``text = integer``. Only a
    text column is trimmed, as ``TRIM`` takes no other type; a column whose type
    the catalog does not know may be text, so it is trimmed too.
    """
    if data_type and not is_string_type(data_type) and is_string_type(other_type):
        return exp.Cast(this=exp.var(column), to=exp.DataType.build("TEXT")).sql(
            dialect=dialect
        )
    if trim and (not data_type or is_string_type(data_type)):
        return f"TRIM({column})"
    return column


def _hop_text(hop: dict, dialect: str = "") -> str:
    """One join crossing; marked ``/* unverified */`` when its edge was found
    by a method the data does not back. The mark is a SQL comment so a
    condition copied into a query still runs. A hop with no method is not
    marked: edges stored before methods were recorded carry none, declared
    keys included."""

    def left(column: str | None) -> str:
        return _sql_name(
            hop.get("source_schema"), hop.get("source_table"), column, dialect=dialect
        )

    def right(column: str | None) -> str:
        return _sql_name(
            hop.get("target_schema"), hop.get("target_table"), column, dialect=dialect
        )

    source_type = hop.get("source_type") or ""
    target_type = hop.get("target_type") or ""
    trim = bool(hop.get("trim"))
    source = _join_operand(
        left(hop.get("source_column")),
        source_type,
        target_type,
        trim=trim,
        dialect=dialect,
    )
    target = _join_operand(
        right(hop.get("target_column")),
        target_type,
        source_type,
        trim=trim,
        dialect=dialect,
    )
    condition = f"{source} = {target}"
    # A declared composite key is joined on all its columns; one alone matches
    # rows the key does not.
    for pair in hop.get("also") or []:
        other_source = _join_operand(
            left(pair.get("source_column")),
            pair.get("source_type") or "",
            pair.get("target_type") or "",
            trim=bool(pair.get("trim")),
            dialect=dialect,
        )
        other_target = _join_operand(
            right(pair.get("target_column")),
            pair.get("target_type") or "",
            pair.get("source_type") or "",
            trim=bool(pair.get("trim")),
            dialect=dialect,
        )
        condition += f" AND {other_source} = {other_target}"
    method = hop.get("method")
    if method is not None and not semantic_fk_is_data_backed(method):
        return f"{condition} /* unverified */"
    return condition


def _hop_tables(hops: list[dict]) -> set[tuple[str | None, str | None]]:
    return {
        (hop.get(f"{side}_schema"), hop.get(f"{side}_table"))
        for hop in hops
        for side in ("source", "target")
    }


def _sql_tables(sql: str | None) -> set[tuple[str | None, str | None]]:
    """Tables a definition's SQL names; none when it does not parse."""
    if not sql:
        return set()
    try:
        statements = sqlglot.parse(sql)
    except sqlglot.errors.SqlglotError:
        return set()
    return {
        (table.db or None, table.name)
        for statement in statements
        if statement is not None
        for table in statement.find_all(exp.Table)
    }


def _tables_in_view(sql: str | None) -> set[tuple[str | None, str | None]]:
    """The tables a definition's SQL names *and* the model is shown.

    The SQL may be clipped for display (see :func:`_definition_block`), so a
    table named only past the cut was never seen and must not count as in view.
    """
    shown = _clip(sql, _MAX_DEFINITION_CHARS).lower()
    return {
        (schema, name)
        for schema, name in _sql_tables(sql)
        if name and re.search(rf"(?<![\w$]){re.escape(name.lower())}(?![\w$])", shown)
    }


class _JoinRoute(NamedTuple):
    pair: frozenset[str]
    line: str
    hops: list[dict]


def _join_lines(
    ctx: ToolContext, new_tables: list[dict], table_ids: list[str]
) -> list[_JoinRoute]:
    """Find routes involving a result table and another visible or new table."""
    lines: list[_JoinRoute] = []
    candidates: dict[frozenset[str], tuple[dict, dict]] = {}
    others = list(ctx.seen_tables.values()) + new_tables
    # A later search can retry a clipped route by finding either endpoint.
    revisit = [ctx.seen_tables[tid] for tid in table_ids if tid in ctx.seen_tables]
    for table in new_tables + revisit:
        for other in others:
            pair = frozenset((str(table["id"]), str(other["id"])))
            if len(pair) == 2 and pair not in ctx.joined_pairs:
                candidates.setdefault(pair, (table, other))
    # Prefer untried pairs, then the least-retried clipped pairs. An oversized
    # prefix must not consume the lookup budget on every search.
    pairs = sorted(candidates, key=lambda pair: ctx.deferred_join_pairs.get(pair, 0))
    for pair in pairs[:_JOIN_PAIRS_PER_CALL]:
        table, other = candidates[pair]
        anchor = _anchor_column_id(table)
        dest = _anchor_column_id(other)
        hops = find_join_path(anchor, dest) if anchor and dest else []
        if not hops:
            ctx.joined_pairs.add(pair)
            ctx.deferred_join_pairs.pop(pair, None)
            continue
        dialect = _dialect(ctx, table.get("database_name") or ctx.database_name)
        line = f"JOIN {_qualified(table)} ↔ {_qualified(other)}: " + " → ".join(
            _hop_text(h, dialect) for h in hops
        )
        lines.append(_JoinRoute(pair, line, hops))
    return lines


def _cap(
    blocks: list[str],
    shorter: dict[str, str] | None = None,
    names: dict[str, str] | None = None,
    also_found: list[str] | None = None,
    quiet: set[str] | None = None,
) -> tuple[str, dict[str, str]]:
    """Join *blocks* in order within the observation limit, dropping repeats.

    Returns the text and, for each block that made it in, what was written for it:
    the block itself, or its *shorter* form. Callers use this, not a substring
    search of the text, to tell what was shown: a name in the last line can repeat
    a dropped block's first line.

    A block that does not fit is replaced by its entry in *shorter* when that
    fits, and skipped otherwise rather than ending the result, so the short
    lines after a large table still use the room that is left. Every skipped
    block with an entry in *names*, and every name in *also_found*, is listed
    on a last line, so nothing the search found goes unmentioned; a skipped
    block in *quiet* is left out without a mention. The last line counts
    against the limit: blocks are dropped from the end to make room for it, and
    when it alone is longer than the limit it is cut to fit, so the result
    never exceeds the limit.
    """
    limit = config.max_observation_chars()
    shorter = shorter or {}
    names = names or {}
    quiet = quiet or set()
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    used = 0
    missed = list(also_found or [])
    unnamed = 0

    def miss(block: str) -> None:
        nonlocal unnamed
        if block in quiet:
            return
        if names.get(block):
            missed.append(names[block])
        else:
            unnamed += 1

    # Room the short forms of the blocks still to come need, so one block shown
    # in full cannot leave the ones after it no room even for a short form.
    reserve: list[int] = []
    owed = 0
    for block in reversed(blocks):
        reserve.append(owed)
        if block in shorter:
            owed += len(shorter[block]) + 2
    reserve.reverse()

    for index, block in enumerate(blocks):
        if block in seen:
            continue
        seen.add(block)
        shown = block
        if used + len(block) + 2 > limit or (
            block in shorter and used + len(block) + 2 + reserve[index] > limit
        ):
            shown = shorter.get(block, "")
            if not shown or used + len(shown) + 2 > limit:
                miss(block)
                continue
        out.append((shown, block))
        used += len(shown) + 2
    while out and used + len(_missed_line(missed, unnamed)) > limit:
        shown, block = out.pop()
        used -= len(shown) + 2
        miss(block)
    note = _truncate_note(_missed_line(missed, unnamed), limit)
    text = "\n\n".join([shown for shown, _ in out] + ([note] if note else []))
    return text, {block: shown for shown, block in out}


def _truncate_note(note: str, limit: int) -> str:
    """*note* cut to *limit* characters, at a name boundary when it can be."""
    if len(note) <= limit:
        return note
    kept = note[: max(limit - 1, 0)]
    if ", " in kept:
        kept = kept[: kept.rindex(", ")]
    return kept.rstrip() + "…"


def _missed_line(missed: list[str], unnamed: int) -> str:
    """The last line of a result, naming what did not fit; empty if all did."""
    if missed:
        line = (
            "ALSO FOUND, not shown for space — retrieve one by name to see it: "
            + ", ".join(dict.fromkeys(missed))
        )
        return line + (f"; and {unnamed} join or similar lines" if unnamed else "")
    if unnamed:
        return (
            f"… {unnamed} join or similar lines not shown; narrow the query to see them"
        )
    return ""


#: A second column whose match scores within this factor of the best one makes
#: a phrase ambiguous. Scores are distances: lower is closer.
_AMBIGUOUS_MARGIN = 1.05

_DEFINITION_LABELS = {LABEL_SQL_ATTRIBUTE, Labels.CUSTOM_ANALYSIS}


class _GroundingBlock(NamedTuple):
    rendered: grounding.Rendered
    tables: set[tuple[str | None, str | None]]
    join_keys: list[tuple[frozenset[str], list[dict]]]


class _Option(NamedTuple):
    candidate: grounding.Candidate
    table_id: str
    score: float | None
    preferred: bool


def _phrase_hits(
    ctx: ToolContext, phrase: str
) -> tuple[list[dict], set[tuple[str, str]]]:
    """The hits for *phrase*, as ``retrieve`` searches a query, and which came by name."""
    labels = resolve_kinds(None)
    searched = ctx.quoted_names_searched
    # The names the question quotes are searched on the model's own first
    # call; grounding the question's phrases must not use that search up.
    ctx.quoted_names_searched = True
    try:
        by_name = _name_hits(ctx, phrase, labels)
    finally:
        ctx.quoted_names_searched = searched
    hits = _merge_hits(
        _meaning_hits(ctx, phrase, labels),
        _uncovered_physical_hits(ctx, phrase, labels),
        by_name,
    )
    names = {(str(h.get("label")), str(h["id"])) for h in by_name if h.get("id")}
    return hits, names


def _match_source(
    hit: dict, by_name: set[tuple[str, str]], phrase: str, column: str | None
) -> str:
    """What backs a hit: a certification, its name, its description, or similarity."""
    if hit.get("certified"):
        return "certified"
    if (str(hit.get("label")), str(hit.get("id"))) not in by_name:
        return "inferred"
    names = grounding.normalized(f"{hit.get('name') or ''} {column or ''}")
    words = grounding.normalized(phrase).split()
    return "name" if all(word in names for word in words) else "description"


def _score(hit: dict) -> float | None:
    try:
        return float(hit["score"]) if hit.get("score") is not None else None
    except (TypeError, ValueError):
        return None


def _resolve_phrase(
    phrase: grounding.QuestionPhrase,
    targets: list[tuple[dict, list[str], str | None]],
    tables: dict[str, dict],
    by_name: set[tuple[str, str]],
) -> tuple[grounding.Resolution, list[str]]:
    """What a non-value phrase names, and the tables that holds, best first.

    An entity names a table, so a term or table hit leads; any other phrase
    names a column. A second column scoring nearly as well as the first is
    kept beside it, and the phrase reads as ambiguous.
    """
    resolution = grounding.Resolution(phrase.phrase, phrase.role)
    options: list[_Option] = []
    for hit, ids, column in targets:
        if hit.get("label") in _DEFINITION_LABELS:
            block = _definition_block(hit)
            if block and phrase.role in ("measure", "condition"):
                if not resolution.definitions:
                    resolution.definitions.append(" ".join(block.split()))
            continue
        for table_id in ids[:1]:
            table = tables.get(table_id)
            if table is None:
                continue
            column_name = None if phrase.role == "entity" else column
            source = _match_source(hit, by_name, phrase.phrase, column)
            options.append(
                _Option(
                    grounding.Candidate(
                        grounding.qualified(table), column_name, None, source
                    ),
                    table_id,
                    _score(hit),
                    (column is None) == (phrase.role == "entity"),
                )
            )
    if not options:
        return resolution, []
    ranked = [o for o in options if o.preferred] + [
        o for o in options if not o.preferred
    ]
    best = ranked[0]
    picked = [best]
    for other in ranked[1:]:
        if other.preferred != best.preferred:
            break
        same = (other.candidate.table, other.candidate.column) == (
            best.candidate.table,
            best.candidate.column,
        )
        if same:
            continue
        if (
            best.score is not None
            and other.score is not None
            and other.score <= best.score * _AMBIGUOUS_MARGIN
        ):
            picked.append(other)
        break
    resolution.candidates = [o.candidate for o in picked]
    return resolution, [o.table_id for o in picked]


def _resolve_value(
    ctx: ToolContext,
    phrase: grounding.QuestionPhrase,
    targets: list[tuple[dict, list[str], str | None]],
    tables: dict[str, dict],
    grounded: list[str],
    by_name: set[tuple[str, str]],
) -> tuple[grounding.Resolution, list[str]]:
    """Where *phrase* is stored: the phrase's own tables first, then the rest grounded.

    A value seldom matches its column by meaning -- "RESEARCH CENTER" is a
    label, not a description -- so the tables the other phrases resolved to
    are searched too, then any other table a phrase's search found. With no
    stored value found, the column the phrase matched best is named, saying so.
    """
    own = [tid for _, ids, _ in targets for tid in ids[:1] if tid in tables]
    order = list(dict.fromkeys(own + grounded + list(tables)))[
        : config.max_tables_per_retrieve()
    ]
    candidates = grounding.catalog_values(phrase.phrase, [tables[t] for t in order])
    if not candidates:
        candidates = grounding.probe_values(
            ctx, phrase.phrase, [tables[t] for t in order]
        )
    resolution = grounding.Resolution(phrase.phrase, phrase.role, candidates)
    if candidates:
        by_qualified = {grounding.qualified(tables[t]): t for t in order}
        return resolution, [by_qualified[c.table] for c in candidates]
    for hit, ids, column in targets:
        if column and ids and ids[0] in tables:
            source = _match_source(hit, by_name, phrase.phrase, column)
            resolution.candidates = [
                grounding.Candidate(
                    grounding.qualified(tables[ids[0]]),
                    column,
                    None,
                    source,
                    "stored value not found",
                )
            ]
            return resolution, [ids[0]]
    return resolution, []


class _Found(NamedTuple):
    """What one ``retrieve`` search found: its new tables, join routes and hits,
    and the *candidates*, tables it does not show that grounding may keep."""

    tables: list[dict]
    routes: list[_JoinRoute]
    hits: list[dict]
    candidates: Sequence[dict] = ()


#: Stored values one column line shows.
_FOUND_VALUES = 5
_FOUND_DEFINITION_CHARS = 300
_FOUND_TABLE_NOTE_CHARS = 150


_EVIDENCE_TABLES_RE = re.compile(r"^\s*Tables:\s*(.+)$", re.M | re.I)
_MAPPING_RE = re.compile(r'^\s*(?:-\s*)?"([^"]+)"\s*:\s*(.+)$', re.M)
_COLUMN_REF_RE = re.compile(r"\b(?:[A-Za-z_]\w*\.)+([A-Za-z_]\w*)")
#: A column compared with a value; ``A.X = B.Y`` is a join, not a filter.
_CONDITION = (
    r"\b{}\s*(?:(?:=|<>|!=|<=|>=|<|>)\s*(?![\s=>]|[A-Za-z_]\w*\.[A-Za-z_])"
    r"|(?:NOT\s+)?(?:IN|LIKE|BETWEEN)\b|IS\b)"
)


def _evidence_columns(table: dict, evidence: str) -> list[dict]:
    """The columns of *table* the evidence names, as a word."""
    words = set(re.findall(r"[a-z_][a-z0-9_]*", evidence.lower()))
    return [
        c
        for c in table.get("columns") or []
        if str(c.get("name") or "").lower() in words
    ]


def _filter_columns(table: dict, evidence: str) -> list[dict]:
    """The columns of *table* the evidence filters on, whose stored values matter.

    A column counts when the evidence compares it with a value, or maps to it a
    phrase that reads as a value — one with a capital or a digit, such as
    "Mathematics" or "Course 18" — and when it holds text or carries notes. The
    values of a column that is only selected, summed or joined on spell out
    nothing the query needs, and a short sample of one reads as its whole range.
    """
    mapped = {
        name.lower()
        for phrase, target in _MAPPING_RE.findall(evidence)
        if phrase != phrase.lower() or any(ch.isdigit() for ch in phrase)
        for name in _COLUMN_REF_RE.findall(target)
    }

    def filtered(name: str) -> bool:
        if name.lower() in mapped:
            return True
        return re.search(_CONDITION.format(re.escape(name)), evidence, re.I) is not None

    return [
        c
        for c in _evidence_columns(table, evidence)
        if filtered(str(c.get("name")))
        and (
            grounding.notes_text(c)
            or not c.get("data_type")
            or is_string_type(str(c.get("data_type")))
        )
    ]


#: Shorter stored values match too many questions by chance ("1", "Y").
_MIN_QUESTION_VALUE_CHARS = 3


def _named_values(column: dict, question: str) -> list[str]:
    """The stored sample values of *column* the question names, as whole words."""
    values = column.get("sample_values")
    if isinstance(values, str):
        values = [values]
    lowered = question.lower()
    return [
        str(v)
        for v in values or []
        if len(str(v).strip()) >= _MIN_QUESTION_VALUE_CHARS
        and re.search(rf"(?<!\w){re.escape(str(v).strip().lower())}(?!\w)", lowered)
    ]


def _question_value_columns(table: dict, question: str) -> list[dict]:
    """The text columns of *table* holding a value the question names."""
    return [
        c
        for c in table.get("columns") or []
        if is_string_type(str(c.get("data_type") or "")) and _named_values(c, question)
    ]


def _evidence_table_ids(ctx: ToolContext) -> list[str]:
    """The tables the evidence's ``Tables:`` line names, found by exact name."""
    line = _EVIDENCE_TABLES_RE.search(ctx.evidence or "")
    if not line:
        return []
    return _table_ids_named(ctx, line.group(1).split(","))


def _table_ids_named(ctx: ToolContext, names: Iterable[str]) -> list[str]:
    """The tables of this database with exactly *names*, schema-qualified or not."""
    schema_ids = (
        fetch_schema_ids_for_database(ctx.database_name) if ctx.database_name else []
    )
    ids: list[str] = []
    for raw in names:
        name = raw.strip().strip("`\"'").split(".")[-1].lower()
        if not name:
            continue
        for row in _names_found(
            [name], {Labels.TABLE}, schema_ids, include_description=False
        ):
            if str(row.get("name") or "").lower() == name and str(row["id"]) not in ids:
                ids.append(str(row["id"]))
    return ids


def _key(table: dict) -> tuple[str | None, str]:
    return (table.get("schema_name"), str(table.get("name")))


def _table_note(table: dict) -> str:
    note = " ".join(str(table.get("description") or "").split())
    if len(note) <= _FOUND_TABLE_NOTE_CHARS:
        return note
    return note[: _FOUND_TABLE_NOTE_CHARS - 1] + "…"


def _found_grounding(ctx: ToolContext, found: _Found | None) -> grounding.Grounding:
    """*found* as GROUNDING lines: its tables, join routes, definitions, and the
    stored values of the columns the evidence filters on — or, without
    evidence, of the columns holding a value the question names, that value
    first."""
    dialect = _dialect(ctx, ctx.database_name)
    if found is None:
        return grounding.Grounding(dialect=dialect)
    evidence = (ctx.evidence or "").strip()
    tables = [*found.tables, *found.candidates]
    resolutions: list[grounding.Resolution] = []
    for table in tables:
        name = grounding.qualified(table)
        columns = (
            _filter_columns(table, evidence)
            if evidence
            else _question_value_columns(table, ctx.question or "")
        )
        for column in columns:
            values = column.get("sample_values")
            if isinstance(values, str):
                values = [values]
            if not evidence and values:
                named = _named_values(column, ctx.question or "")
                values = named + [str(v) for v in values if str(v) not in named]
            notes = grounding.notes_text(column)
            if not values and not notes:
                continue
            parts = []
            if values:
                shown = ", ".join(repr(str(v)) for v in values[:_FOUND_VALUES])
                parts.append(f"values: {shown}")
            if notes:
                parts.append(grounding.clipped(notes))
            source = grounding.sample_source(column) if values else "value notes"
            resolutions.append(
                grounding.Resolution(
                    str(column.get("name")),
                    "value",
                    [
                        grounding.Candidate(
                            name,
                            str(column.get("name")),
                            None,
                            source,
                            "; ".join(parts),
                        )
                    ],
                )
            )
    for hit in found.hits:
        if hit.get("label") in _DEFINITION_LABELS and (block := _definition_block(hit)):
            text = " ".join(block.split())[:_FOUND_DEFINITION_CHARS]
            resolutions.append(
                grounding.Resolution(
                    str(hit.get("name") or hit.get("text") or ""), "measure", [], [text]
                )
            )
    return grounding.Grounding(
        resolutions=resolutions,
        tables=[_key(t) for t in tables],
        table_notes={_key(t): _table_note(t) for t in tables if t.get("description")},
        join_keys=[
            (
                route.pair,
                " → ".join(_hop_text(h, dialect) for h in route.hops),
                route.hops,
            )
            for route in found.routes
        ],
        dialect=dialect,
    )


def _candidate_routes(
    found: _Found, merged: grounding.Grounding
) -> list[tuple[frozenset[str], str, list[dict]]]:
    """A join route from each candidate the merge kept to another kept table.

    The search's routes join only the tables it shows, so a kept candidate
    would otherwise reach the block with no way to join it.
    """
    by_key = {_key(t): t for t in [*found.tables, *found.candidates]}
    kept = [by_key[k] for k in merged.tables if k in by_key]
    shown = {str(t["id"]) for t in found.tables}
    routes: list[tuple[frozenset[str], str, list[dict]]] = []
    tries = 0
    for table in kept:
        if str(table["id"]) in shown:
            continue
        anchor = _anchor_column_id(table)
        for other in kept:
            if other is table or not anchor or tries >= _JOIN_PAIRS_PER_CALL:
                continue
            dest = _anchor_column_id(other)
            if not dest:
                continue
            tries += 1
            if hops := find_join_path(anchor, dest):
                line = " → ".join(_hop_text(h, merged.dialect) for h in hops)
                routes.append(
                    (frozenset((str(table["id"]), str(other["id"]))), line, hops)
                )
                break
    return routes


def _ground(ctx: ToolContext, found: _Found | None = None) -> grounding.Grounding:
    """What the question maps to in this database; once per episode.

    Built from what this ``retrieve`` search *found*: merged with the evidence
    where the question comes with some, and narrowed to what the question needs
    where it does not (:func:`grounding.merge_evidence`). The question's phrases
    are not extracted and searched one by one by default: those searches were
    most of the episode's time. Only a phrase the merge finds nothing for is
    searched, and its lines join the block. With the merge off, every phrase
    is resolved against the catalog.
    """
    if config.grounding_merge_evidence_enabled():
        searched = _found_grounding(ctx, found)
        merged = grounding.merge_evidence(
            ctx.prediction_llm, ctx.question, ctx.evidence, searched
        )
        # Unmerged, the search's lines only repeat the tables shown below.
        if merged is searched:
            return grounding.Grounding(dialect=searched.dialect)
        if found is not None:
            merged.join_keys += _candidate_routes(found, merged)
        if merged.lookups:
            extra = _ground_phrases(ctx, merged.lookups)
            merged.resolutions += extra.resolutions
            merged.tables += [t for t in extra.tables if t not in merged.tables]
            pairs = {pair for pair, _, _ in merged.join_keys}
            merged.join_keys += [k for k in extra.join_keys if k[0] not in pairs]
        return merged
    return _ground_phrases(ctx)


def _ground_phrases(
    ctx: ToolContext, phrases: list[grounding.QuestionPhrase] | None = None
) -> grounding.Grounding:
    """What the question's own phrases, or just *phrases*, resolve to in the catalog."""
    if phrases is None:
        phrases = grounding.extract_phrases(ctx.prediction_llm, ctx.question)
    if not phrases:
        return grounding.Grounding(dialect=_dialect(ctx, ctx.database_name))
    searched = [(p, *_phrase_hits(ctx, p.phrase)) for p in phrases]
    targets = [_hit_targets(ctx, hits) for _, hits, _ in searched]
    ids = list(
        dict.fromkeys(tid for found in targets for _, tids, _ in found for tid in tids)
    )
    tables = {
        str(t["id"]): _without_flagged_columns(t)
        for t in (fetch_tables_by_ids(ids) if ids else [])
        if _in_database(ctx, t)
    }
    for table_id, notes in (
        fetch_notes_for_tables(list(tables)) if tables else {}
    ).items():
        if str(table_id) in tables:
            tables[str(table_id)] = _with_notes(tables[str(table_id)], notes)

    resolutions: dict[int, grounding.Resolution] = {}
    grounded: list[str] = []
    for index, (phrase, _hits, by_name) in enumerate(searched):
        if phrase.role == "value":
            continue
        resolutions[index], used = _resolve_phrase(
            phrase, targets[index], tables, by_name
        )
        grounded += [t for t in used if t not in grounded]
    for index, (phrase, _hits, by_name) in enumerate(searched):
        if phrase.role != "value":
            continue
        resolutions[index], used = _resolve_value(
            ctx, phrase, targets[index], tables, grounded, by_name
        )
        grounded += [t for t in used if t not in grounded]

    grounded = grounded[: config.max_tables_per_retrieve()]
    dialect = _dialect(ctx, ctx.database_name)
    join_keys: list[tuple[frozenset[str], str, list[dict]]] = []
    lines: set[str] = set()
    pairs = [
        (a, b)
        for i, a in enumerate(grounded)
        for b in grounded[i + 1 :]
        if frozenset((a, b)) not in ctx.joined_pairs
    ]
    for a, b in pairs[:_JOIN_PAIRS_PER_CALL]:
        anchor = _anchor_column_id(tables[a])
        dest = _anchor_column_id(tables[b])
        hops = find_join_path(anchor, dest) if anchor and dest else []
        if not hops:
            continue
        line = " → ".join(_hop_text(h, dialect) for h in hops)
        if line not in lines:
            lines.add(line)
            join_keys.append((frozenset((a, b)), line, hops))
    return grounding.Grounding(
        resolutions=[resolutions[i] for i in sorted(resolutions)],
        tables=[
            (tables[t].get("schema_name"), str(tables[t].get("name"))) for t in grounded
        ],
        join_keys=join_keys,
        dialect=dialect,
    )


def _grounds(ctx: ToolContext) -> bool:
    """Whether ``retrieve`` opens with a GROUNDING block in this episode."""
    return bool(
        config.grounding_enabled()
        and ctx.calculation_answers
        and (ctx.question or "").strip()
    )


def _grounds_on_evidence(ctx: ToolContext) -> bool:
    """Whether this call builds the episode's grounding from its evidence."""
    return (
        ctx.grounding is None
        and _grounds(ctx)
        and config.grounding_merge_evidence_enabled()
        and bool((ctx.evidence or "").strip())
    )


def _grounding_block(
    ctx: ToolContext, query: str, found: _Found | None = None
) -> _GroundingBlock | None:
    """The GROUNDING lines this ``retrieve`` call has not shown yet; ``None`` if none.

    Built on the first call, from what that call's search *found*.
    """
    if not _grounds(ctx):
        return None
    if ctx.grounding is None:
        try:
            ctx.grounding = _ground(ctx, found)
        except Exception:  # noqa: BLE001 — grounding must not cost the search its result
            logger.warning(
                "ReAct grounding failed; retrieve goes on without it", exc_info=True
            )
            ctx.grounding = grounding.Grounding()
    rendered = grounding.render(ctx.grounding, ctx.grounding_shown, query)
    if not rendered.full:
        return None
    join_keys = [
        (pair, hops)
        for pair, line, hops in ctx.grounding.join_keys
        if f"Join keys: {line}" in rendered.full_keys
    ]
    return _GroundingBlock(rendered, set(ctx.grounding.tables), join_keys)


def _offers_candidates(ctx: ToolContext) -> bool:
    """Whether this call builds the grounding and offers it tables it does not show."""
    return (
        ctx.grounding is None
        and _grounds(ctx)
        and config.grounding_merge_evidence_enabled()
        and config.grounding_candidate_tables() > 0
    )


def _question_hits(ctx: ToolContext, labels: list[str]) -> list[dict]:
    """What a search of the question itself finds, by meaning."""
    try:
        return _merge_hits(
            _meaning_hits(ctx, ctx.question or "", labels),
            _uncovered_physical_hits(ctx, ctx.question or "", labels),
        )
    except Exception:  # noqa: BLE001 — the query's own search must still answer
        logger.warning("Searching the question for grounding failed", exc_info=True)
        return []


def _interleaved(*rankings: list[dict]) -> list[dict]:
    """The tables of *rankings*, best of each first, each once."""
    merged: list[dict] = []
    for row in zip_longest(*rankings):
        for table in row:
            if table is not None and all(table["id"] != t["id"] for t in merged):
                merged.append(table)
    return merged


def _route_tables(
    ctx: ToolContext, routes: list[_JoinRoute], known: list[dict]
) -> list[dict]:
    """The tables *routes* cross that are not *known*: the ones that join the
    shown tables, which the question often names (a department, a term)."""
    known_names = {str(t.get("name")).lower() for t in known}
    known_names |= {str(t.get("name")).lower() for t in ctx.seen_tables.values()}
    names = [
        name
        for route in routes
        for _schema, name in sorted(_hop_tables(route.hops), key=str)
        if name and name.lower() not in known_names
    ]
    ids = _table_ids_named(ctx, list(dict.fromkeys(names))) if names else []
    fetched = _fetched(ctx, ids) if ids else {}
    return [
        fetched[tid]
        for tid in ids
        if tid in fetched and _in_database(ctx, fetched[tid])
    ]


def _fetched(ctx: ToolContext, ids: list[str]) -> dict[str, dict]:
    """The tables *ids* as ``retrieve`` shows them, by id."""
    fetched = {
        str(t["id"]): _with_own_descriptions(_without_flagged_columns(t))
        for t in fetch_tables_by_ids(ids)
    }
    for key in fetch_composite_foreign_keys(list(fetched)) if fetched else []:
        if (owner := fetched.get(str(key["table_id"]))) is not None:
            owner.setdefault("composite_fks", []).append(key)
    for table_id, notes in (
        fetch_notes_for_tables(list(fetched)) if fetched else {}
    ).items():
        if str(table_id) in fetched:
            fetched[str(table_id)] = _with_notes(fetched[str(table_id)], notes)
    if ctx.value_anchors_shown:
        fetched = {tid: _without_sample_values(t) for tid, t in fetched.items()}
    return fetched


def retrieve(ctx: ToolContext, query: str, kinds: list[str] | None = None) -> str:
    """Search the ontology for *query* and render what was found."""
    query = (query or "").strip()
    if not query:
        return "Error: query is empty. Say what you are looking for."
    labels = resolve_kinds(kinds)
    offers = _offers_candidates(ctx)
    # The question is searched beside the query, for the grounding call to
    # pick from what the model's own words missed.
    executor = ThreadPoolExecutor(max_workers=1) if offers else None
    try:
        asked = executor.submit(_question_hits, ctx, labels) if executor else None
        hits = _merge_hits(
            _meaning_hits(ctx, query, labels),
            _uncovered_physical_hits(ctx, query, labels),
            _name_hits(ctx, query, labels),
        )
        question_hits = asked.result() if asked else []
    finally:
        if executor:
            executor.shutdown(wait=False)

    table_ids, matched = _resolve_tables(ctx, hits)
    # The tables the evidence names lead the first call, ahead of what the
    # search ranked higher: otherwise the limit leaves them "also found" and
    # the model spends a call on each.
    given_ids = _evidence_table_ids(ctx) if _grounds_on_evidence(ctx) else []
    table_ids = given_ids + [tid for tid in table_ids if tid not in given_ids]
    new_ids = [tid for tid in table_ids if tid not in ctx.seen_tables]
    asked_ids, asked_matched = _resolve_tables(ctx, question_hits)
    asked_ids = [
        tid for tid in asked_ids if tid not in table_ids and tid not in ctx.seen_tables
    ]
    # Filtered before the limit, so a table from another database never takes
    # the place of one from this database.
    fetched = _fetched(ctx, new_ids + asked_ids)
    for tid in given_ids:
        if tid in fetched:
            matched.setdefault(tid, set()).update(
                str(c.get("name"))
                for c in _evidence_columns(fetched[tid], ctx.evidence or "")
            )
    found = [
        fetched[tid]
        for tid in new_ids
        if tid in fetched and _in_database(ctx, fetched[tid])
    ]
    limit = config.max_tables_per_retrieve()
    new_tables = found[:limit]
    candidates = (
        _interleaved(
            found[limit:],
            [
                fetched[tid]
                for tid in asked_ids
                if tid in fetched and _in_database(ctx, fetched[tid])
            ],
        )
        if offers
        else []
    )
    routes = _join_lines(ctx, new_tables, table_ids)
    if offers:
        candidates = (_route_tables(ctx, routes, new_tables + candidates) + candidates)[
            : config.grounding_candidate_tables()
        ]
    # The question's grounding leads everything: it is what the rest is for.
    ground = _grounding_block(ctx, query, _Found(new_tables, routes, hits, candidates))
    grounded = set(ctx.grounding.tables) if ctx.grounding else set()
    promoted = [t for t in candidates if _key(t) in grounded]
    if promoted:
        # A candidate the grounding kept is shown in full, and the grounded
        # tables lead: the limit sends the others to "also found".
        for t in promoted:
            matched.setdefault(str(t["id"]), set()).update(
                asked_matched.get(str(t["id"]), set())
            )
        lead = [t for t in new_tables if _key(t) in grounded] + promoted
        rest = [t for t in new_tables if _key(t) not in grounded]
        new_tables = (lead + rest)[: max(limit, len(lead))]
        shown_ids = {str(t["id"]) for t in new_tables}
        routes = [
            route
            for route in routes
            if all(tid in shown_ids or tid in ctx.seen_tables for tid in route.pair)
        ]
        found = new_tables + [
            t for t in rest + found[limit:] if str(t["id"]) not in shown_ids
        ]
    # A table the model was already shown, shortened or named on a join route, is
    # not "also found": it is not in ``seen_tables`` (that holds tables shown in
    # full), but listing it again would tell the model it has not met it.
    past_limit = [
        _qualified(t)
        for t in found[len(new_tables) :]
        if not ctx.was_shown(t.get("schema_name"), str(t.get("name")))
    ]
    revisited = [
        ctx.seen_tables[tid]
        for tid in table_ids
        if tid in ctx.seen_tables and matched.get(tid)
    ]

    def own(table: dict) -> set[tuple[str | None, str | None]]:
        return {(table.get("schema_name"), table.get("name"))}

    def dialect_of(table: dict) -> str:
        return _dialect(ctx, table.get("database_name") or ctx.database_name)

    # Most useful first, since the limit shortens or only names what comes
    # last: certified definitions, new tables, how they join, other
    # definitions that carry SQL, then tables seen before. Each block carries
    # the tables it names.
    new_blocks = {
        str(t["id"]): _table_block(
            t, matched.get(str(t["id"]), set()), False, dialect=dialect_of(t)
        )
        for t in new_tables
    }
    # Certified definitions lead, ahead of the tables. They are short, and they
    # are the deployment's reviewed answer to how a measure is calculated:
    # placed after the tables, the limit cuts them on any catalog wide enough
    # to fill it. Uncertified definitions keep their place, so a catalog with
    # nothing certified reads as before.
    definitions: list[tuple[str, set[tuple[str | None, str | None]]]] = []
    certified: list[tuple[str, set[tuple[str | None, str | None]]]] = []
    for hit in hits:
        if (block := _definition_block(hit)) is not None:
            entry = (block, _tables_in_view(hit.get("sql")))
            (certified if hit.get("certified") else definitions).append(entry)
    named: list[tuple[str, set[tuple[str | None, str | None]]]] = (
        [(ground.rendered.full, ground.tables)] if ground else []
    )
    named += certified
    named += [(new_blocks[str(t["id"])], own(t)) for t in new_tables]
    grounded_pairs = {pair for pair, _ in ground.join_keys} if ground else set()
    join_routes = [route for route in routes if route.pair not in grounded_pairs]
    named += [(route.line, _hop_tables(route.hops)) for route in join_routes]
    sibling_warnings = (
        sibling_lines(
            ctx,
            new_tables
            + [ctx.seen_tables[tid] for tid in table_ids if tid in ctx.seen_tables],
        )
        if config.siblings_enabled()
        else []
    )
    named += [
        (warning.line, set().union(*(own(t) for t in warning.tables)))
        for warning in sibling_warnings
    ]
    named += definitions
    definitions = certified + definitions
    analysis_by_block = {
        block: hit
        for hit in hits
        if hit.get("label") == Labels.CUSTOM_ANALYSIS
        and hit.get("id")
        and (block := _definition_block(hit)) is not None
    }
    earlier = [
        (_table_block(t, matched[str(t["id"])], True, dialect=dialect_of(t)), t)
        for t in revisited
    ]
    named += [(block, own(t)) for block, t in earlier]
    block_names = {
        **{new_blocks[str(t["id"])]: _qualified(t) for t in new_tables},
        **{block: block.split("\n")[0].split(" — ")[0] for block, _ in definitions},
    }
    if not named:
        return (
            f"No matches for {query!r}. Try other words, an exact column or table "
            "name, or a broader query."
        )
    short_blocks = {
        new_blocks[str(t["id"])]: _short_table_block(
            t, matched.get(str(t["id"]), set()), dialect=dialect_of(t)
        )
        for t in new_tables
    }
    if ground and ground.rendered.short:
        short_blocks[ground.rendered.full] = ground.rendered.short
    quiet = {block for block, _ in earlier}
    if ground:
        quiet.add(ground.rendered.full)
    result, kept = _cap(
        [block for block, _ in named],
        short_blocks,
        block_names,
        past_limit,
        quiet=quiet,
    )
    if ground:
        written = kept.get(ground.rendered.full)
        if written == ground.rendered.full:
            ctx.grounding_shown |= ground.rendered.full_keys
            for pair, hops in ground.join_keys:
                ctx.joined_pairs.add(pair)
                ctx.deferred_join_pairs.pop(pair, None)
                ctx.join_paths.append({"path": hops})
                for schema, name in _hop_tables(hops):
                    ctx.show_table(schema, name)
        elif written:
            ctx.grounding_shown |= ground.rendered.short_keys
    # Only a table shown in full counts as seen; one the limit cut or shortened
    # must come back in full when a later search finds it again.
    ctx.seen_tables.update(
        {
            str(t["id"]): t
            for t in new_tables
            if kept.get(new_blocks[str(t["id"])]) == new_blocks[str(t["id"])]
        }
    )
    for route in join_routes:
        if route.line in kept:
            ctx.joined_pairs.add(route.pair)
            ctx.deferred_join_pairs.pop(route.pair, None)
            ctx.join_paths.append({"path": route.hops})
        else:
            ctx.deferred_join_pairs[route.pair] = (
                ctx.deferred_join_pairs.get(route.pair, 0) + 1
            )
    ctx.sibling_pairs.update(
        warning.pair for warning in sibling_warnings if warning.line in kept
    )
    for block, hit in analysis_by_block.items():
        if kept.get(block) == block:
            ctx.shown_analyses[str(hit["id"])] = {
                "id": str(hit["id"]),
                "name": hit.get("name") or hit.get("text") or "",
                "sql": hit.get("sql") or "",
            }
    for block, tables in named:
        if block in kept:
            for schema, name in tables:
                ctx.show_table(schema, name)
    return result
