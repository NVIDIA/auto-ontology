# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inline per-Term embedder used during `visit_enter`."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from auto_ontology.dal.supplements import fetch_notes_for_tables, fetch_notes_for_terms
from auto_ontology.semantic.supplement_notes import with_notes
from auto_ontology.utils.embedding import EmbedParams, batch_embed, stamp_embed_model
from auto_ontology.utils.model_config import resolve
from auto_ontology.utils.sample_values import stringify_sample_values
from auto_ontology.vdb import get_semantic_vdb
from auto_ontology.vdb.postgres import PostgresVDB
from auto_ontology.vdb.records import write_embedded_rows

logger = logging.getLogger(__name__)

# Max length of one already-formatted sample_values list entry kept in a
# non-JSON ColumnAttribute's embedding text. Matches visit_enter's
# _MAX_REPEATED_SAMPLE_VALUE_LEN: profiling already decides which long values
# are worth keeping, so this only stops a blob, and must not drop again what
# profiling kept.
_MAX_EMBEDDED_SAMPLE_LEN = 200

#: Opens the sample values in a ColumnAttribute's vector text. Searched for by
#: ``auto_ontology.semantic.pii_values`` to find vectors still holding values.
SAMPLE_VALUES_MARKER = "Sample values:"

# Same idea, but for JSONB columns specifically: their sample_values entries
# are visit_enter.py's formatted `key [e.g. 'value']` strings (brackets and
# quotes included), which need more headroom than a bare value does — using
# the plain 30-char cutoff on those would routinely drop the entry whole,
# including the key name itself. Scoped to JSON-typed columns only (via the
# ``data_type`` param below) so ordinary columns are unaffected.
_MAX_EMBEDDED_JSON_SAMPLE_LEN = 60


@dataclass
class SemanticEmbedder:
    """Embeds one Term + its ColumnAttributes into the semantic VDB per call."""

    database_name: str
    embed_params: EmbedParams
    vdb: PostgresVDB

    def embed_term(
        self,
        term: dict[str, Any],
        attrs: list[dict[str, Any]],
    ) -> int:
        """Embed and ingest one Term and its attribute rows in a single batch.

        ``term`` entries: ``{"name", "description", "id"}``.
        ``attrs`` entries include ``name``, ``term_name``, ``source_column``,
        ``column_description``, ``family_prefix``, ``id``, and the owning table
        metadata.
        ``id`` is the catalog ``id`` (UUID) and, when present, lands
        in the embedded row's metadata.
        Returns the number of rows actually written to the VDB.
        """
        with_embeddings = self.embed_term_rows(term, attrs)
        if with_embeddings:
            write_embedded_rows(self.vdb, with_embeddings)
        return len(with_embeddings)

    def embed_term_rows(
        self,
        term: dict[str, Any],
        attrs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """The rows :meth:`embed_term` would write, embedded but not written."""
        rows = _build_rows(self.database_name, term, attrs, _fetch_notes([term], attrs))
        if not rows:
            return []

        stamp_embed_model(rows, self.embed_params)
        embedded_df = batch_embed(rows, self.embed_params)
        if embedded_df is None or embedded_df.empty:
            logger.warning(
                "Inline embed produced no rows for Term %s", term.get("name")
            )
            return []

        with_embeddings = [
            row
            for row in embedded_df.to_dict(orient="records")
            if (row.get("metadata") or {}).get("embedding")
        ]
        if not with_embeddings:
            logger.warning(
                "Inline embed produced 0/%d rows with embeddings for Term %s",
                len(rows),
                term.get("name"),
            )
        return with_embeddings

    def embed_column_attributes(self, attrs: list[dict[str, Any]]) -> int:
        """Embed only ColumnAttribute rows, without rewriting the parent Term row."""
        return self.embed_term({}, attrs)


def build_semantic_embedder(
    database_name: str,
) -> SemanticEmbedder | None:
    """Construct an embedder bound to the semantic VDB, or None when disabled."""
    api_key = resolve("EMBED", "API_KEY")
    if not api_key:
        logger.warning(
            "EMBED_API_KEY / DEFAULT_MODELS_API_KEY not set — "
            "semantic VDB embedding disabled"
        )
        return None

    embed_params = EmbedParams(
        embed_invoke_url=resolve("EMBED", "ENDPOINT"),
        model_name=resolve("EMBED", "MODEL"),
        api_key=api_key,
    )
    vdb = get_semantic_vdb()
    return SemanticEmbedder(
        database_name=database_name,
        embed_params=embed_params,
        vdb=vdb,
    )


def embed_all_semantic_nodes(
    embedder: SemanticEmbedder,
) -> int:
    """Embed every Term + ColumnAttribute currently in the store in a single batch.

    Fetches all semantic nodes, builds one combined DataFrame, makes a single
    HTTP call to the embed endpoint, and writes all results to the VDB in one
    pass.  Returns the total number of rows written.
    """
    from collections import defaultdict

    from auto_ontology.dal.terms import fetch_all_terms_and_attributes

    terms, attrs = fetch_all_terms_and_attributes()
    if not terms and not attrs:
        logger.info("embed_all_semantic_nodes: nothing to embed")
        return 0

    attrs_by_term: dict[str, list[dict]] = defaultdict(list)
    for attr in attrs:
        term_name = attr.get("term_name") or ""
        if term_name:
            attrs_by_term[term_name].append(attr)

    notes = _fetch_notes(terms, attrs)
    all_rows: list[dict] = []
    for term in terms:
        term_name = term.get("name") or ""
        if not term_name:
            continue
        all_rows.extend(
            _build_rows(
                embedder.database_name,
                {
                    "name": term_name,
                    "description": term.get("description") or "",
                    "synonyms": term.get("synonyms") or [],
                    "id": term.get("id"),
                    "schema_names": term.get("schema_names") or [],
                },
                attrs_by_term.get(term_name, []),
                notes,
            )
        )

    if not all_rows:
        logger.info("embed_all_semantic_nodes: no rows to embed")
        return 0

    stamp_embed_model(all_rows, embedder.embed_params)
    embedded_df = batch_embed(all_rows, embedder.embed_params)
    if embedded_df is None or embedded_df.empty:
        logger.warning("embed_all_semantic_nodes: embed produced no rows")
        return 0

    with_embeddings = [
        row
        for row in embedded_df.to_dict(orient="records")
        if (row.get("metadata") or {}).get("embedding")
    ]
    if not with_embeddings:
        logger.warning(
            "embed_all_semantic_nodes: 0/%d rows had embeddings", len(all_rows)
        )
        return 0

    write_embedded_rows(embedder.vdb, with_embeddings)
    logger.info("embed_all_semantic_nodes: %d VDB row(s) written", len(with_embeddings))
    return len(with_embeddings)


def _format_sample_values(raw: Any, data_type: str | None = None) -> str:
    """Return a ' Sample values: ...' suffix string, or empty string if unavailable.

    *data_type* is the owning column's declared type. JSON-typed columns get a
    higher per-entry length cutoff (see ``_MAX_EMBEDDED_JSON_SAMPLE_LEN``)
    since their sample_values entries are visit_enter.py's formatted
    ``key [e.g. 'value']`` strings, not bare values — every other column keeps
    the original cutoff unchanged.
    """
    max_len = (
        _MAX_EMBEDDED_JSON_SAMPLE_LEN
        if "json" in (data_type or "").lower()
        else _MAX_EMBEDDED_SAMPLE_LEN
    )
    values = stringify_sample_values(raw, max_len=max_len)
    if not values:
        return ""
    return f" {SAMPLE_VALUES_MARKER} " + ", ".join(values) + "."


@dataclass
class _Notes:
    """Supplement notes, shown after the description they are on."""

    by_term: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    #: By ``(table_id, lowercased column name)``.
    by_column: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=dict)

    def of_term(self, term: dict[str, Any]) -> list[dict[str, Any]]:
        return self.by_term.get(str(term.get("id") or ""), [])

    def of_attribute(self, attr: dict[str, Any]) -> list[dict[str, Any]]:
        key = (str(attr.get("table_id") or ""), str(attr.get("source_column") or ""))
        return self.by_column.get((key[0], key[1].lower()), [])


def _fetch_notes(terms: list[dict[str, Any]], attrs: list[dict[str, Any]]) -> _Notes:
    """The notes on the tables of *terms* and the columns of *attrs*, read at once."""
    by_column: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    table_ids = {str(a["table_id"]) for a in attrs if a.get("table_id")}
    for table_id, notes in fetch_notes_for_tables(table_ids).items():
        for note in notes:
            if note.get("column_name"):
                by_column[(table_id, note["column_name"].lower())].append(note)
    return _Notes(
        fetch_notes_for_terms(t.get("id") for t in terms if t.get("name")),
        dict(by_column),
    )


def _build_rows(
    database_name: str,
    term: dict[str, Any],
    attrs: list[dict[str, Any]],
    notes: _Notes | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    notes = notes or _Notes()

    term_name = term.get("name")
    if term_name:
        text = with_notes(
            f"Term: {term_name}. {term.get('description') or ''}".strip(),
            notes.of_term(term),
        )
        path = f"semantic:term:{term_name}"
        fields: dict[str, Any] = {
            "label": "Term",
            "name": term_name,
            "database_name": database_name,
            "source_path": path,
        }
        if term.get("id"):
            fields["id"] = term["id"]
        schema_names = [s for s in (term.get("schema_names") or []) if s]
        if schema_names:
            fields["schema_names"] = schema_names
        rows.append(
            {
                "text": text,
                "path": path,
                "page_number": -1,
                "metadata": {**fields, "content_metadata": dict(fields)},
            }
        )

    term_synonyms: list[str] = term.get("synonyms") or []
    synonym_suffix = f" ({', '.join(term_synonyms)})" if term_synonyms else ""

    for a in attrs:
        attr_name = a.get("name")
        if not attr_name:
            continue
        owner = a.get("term_name") or term_name or ""
        family = a.get("family_prefix")
        family_suffix = f", family {family}" if family else ""
        sample_block = _format_sample_values(a.get("sample_values"), a.get("datatype"))
        # The column's description, never the attribute's: the attribute's is
        # written after FK resolution from its links, and editing it must not
        # move the vector.
        text = (
            f"ColumnAttribute: {attr_name} of Term {owner}{synonym_suffix}"
            f"{family_suffix}. "
            f"{a.get('column_description') or ''}"
            f"{sample_block}"
        ).strip()
        text = with_notes(text, notes.of_attribute(a))
        path = (
            f"semantic:attr:{a['id']}"
            if a.get("id")
            else f"semantic:attr:{owner}:{a.get('source_column')}"
        )
        fields: dict[str, Any] = {
            "label": "ColumnAttribute",
            "name": attr_name,
            "term_name": owner,
            "source_column": a.get("source_column"),
            "table_id": a.get("table_id"),
            "table_name": a.get("table_name"),
            # Lets semantic FK resolution filter VDB candidates down to
            # columns that can validly serve as a referenced key — see
            # semantic_fk._resolve_via_vdb.
            "is_unique": a.get("is_unique"),
            "database_name": database_name,
            "source_path": path,
        }
        if a.get("schema_name"):
            fields["schema_name"] = a["schema_name"]
        if a.get("datatype"):
            # Threaded through so downstream consumers (e.g. entity_resolution's
            # composite-column check) can read the real column type instead of
            # guessing from description text. Only present on rows embedded after
            # this field was added — existing embedded rows keep the text-based
            # fallback until they're re-embedded.
            fields["data_type"] = a["datatype"]
        if a.get("id"):
            fields["id"] = a["id"]
        rows.append(
            {
                "text": text,
                "path": path,
                "page_number": -1,
                "metadata": {**fields, "content_metadata": dict(fields)},
            }
        )

    return rows
