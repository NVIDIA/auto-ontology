# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inline per-Term embedder used during `visit_enter`."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import batched
from typing import Any

from auto_ontology.dal.datasources import fetch_tables_and_columns_by_node_ids
from auto_ontology.dal.pii import pii_tagged_column_ids
from auto_ontology.dal.semantic_embeddings import (
    finish_embeddings,
    lock_embeddings,
    pending_embeddings,
    queue_embeddings,
)
from auto_ontology.dal.session import write_transaction
from auto_ontology.dal.terms import fetch_terms_and_attributes_for_table
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.embed_transport import embed_compiler_batch
from auto_ontology.utils.embedding import EmbedParams, batch_embed, stamp_embed_model
from auto_ontology.utils.embedding_rows import CatalogEmbeddingRowsOp
from auto_ontology.utils.model_config import resolve
from auto_ontology.utils.sample_values import stringify_sample_values
from auto_ontology.vdb import get_data_vdb, get_semantic_vdb
from auto_ontology.vdb.postgres import PostgresVDB
from auto_ontology.vdb.records import to_vdb_records, write_embedded_rows

logger = logging.getLogger(__name__)

# Max length of one already-formatted sample_values list entry kept in a
# non-JSON ColumnAttribute's embedding text. Historically the only cutoff
# here — kept as-is for every ordinary column so this change stays scoped to
# JSONB, not a blanket loosening.
_MAX_EMBEDDED_SAMPLE_LEN = 30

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
        rows = _build_rows(self.database_name, term, attrs)
        if not rows:
            return []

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


@dataclass
class CompilerSemanticEmbedder(SemanticEmbedder):
    """Table-scoped writes with durable, identifier-only retry markers."""

    def embed_table(
        self, table_id: str, *, attributes_only: bool = False, new_terms: bool = False
    ) -> int:
        rows = self._table_rows(table_id, attributes_only=attributes_only)
        revisions = queue_embeddings(table_id, list(rows))
        return self._write_batches(
            table_id, rows, revisions, self.vdb, replace_existing=not new_terms
        )

    def refresh_catalog(self, table_id: str, node_ids: list[str]) -> int:
        """Refresh the catalog vectors touched by compiler-written descriptions."""
        rows = self._catalog_rows(table_id, set(node_ids))
        revisions = queue_embeddings(table_id, list(rows))
        return self._write_batches(table_id, rows, revisions, get_data_vdb())

    def retry_pending(self) -> None:
        for table_id, revisions in pending_embeddings(self.database_name).items():
            if is_cancelled():
                break
            try:
                rows = self._table_rows(table_id, only=set(revisions))
                remaining = set(revisions) - rows.keys()
                catalog = self._catalog_rows(table_id, remaining) if remaining else {}
                finish_embeddings(
                    table_id,
                    {key: revisions[key] for key in remaining - catalog.keys()},
                )
                self._write_batches(table_id, rows, revisions, self.vdb)
                if catalog:
                    self._write_batches(table_id, catalog, revisions, get_data_vdb())
            except Exception as exc:
                logger.warning(
                    "Semantic embeddings deferred table=%s outcome=%s",
                    table_id,
                    type(exc).__name__,
                )

    def _table_rows(
        self,
        table_id: str,
        *,
        attributes_only: bool = False,
        only: set[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        terms, attrs = fetch_terms_and_attributes_for_table(
            table_id, include_column_id=True
        )
        selected = [a for a in attrs if only is None or a["id"] in only]
        pii = pii_tagged_column_ids(
            list({a["column_id"] for a in selected if a.get("column_id")})
        )
        terms_by_name = {term["name"]: term for term in terms}
        rows: list[dict[str, Any]] = []
        if not attributes_only:
            for term in terms:
                if only is None or term["id"] in only:
                    rows.extend(_build_rows(self.database_name, term, []))
        for attr in selected:
            column_id = attr.get("column_id")
            if not column_id or column_id in pii:
                attr = {**attr, "sample_values": None}
            term = terms_by_name.get(attr.get("term_name"), {})
            rows.extend(
                _build_rows(
                    self.database_name, {"synonyms": term.get("synonyms")}, [attr]
                )
            )
        stamp_embed_model(rows, self.embed_params)
        return {str(row["metadata"]["id"]): row for row in rows}

    def _catalog_rows(self, table_id: str, only: set[str]) -> dict[str, dict[str, Any]]:
        tables, columns, database_name = fetch_tables_and_columns_by_node_ids(
            [table_id]
        )
        if tables.empty:
            return {}
        if database_name != self.database_name:
            raise ValueError("Catalog vector batch belongs to another database")
        if not columns.empty:
            pii = pii_tagged_column_ids(columns["id"].tolist())
            columns.loc[columns["id"].isin(pii), "sample_values"] = None
        frame = CatalogEmbeddingRowsOp(database_name=database_name).process(
            (tables, columns)
        )
        rows = frame.to_dict(orient="records")
        stamp_embed_model(rows, self.embed_params)
        return {
            row["metadata"]["id"]: row for row in rows if row["metadata"]["id"] in only
        }

    def _write_batches(
        self,
        table_id: str,
        rows: dict[str, dict[str, Any]],
        revisions: dict[str, str],
        vdb: PostgresVDB,
        *,
        replace_existing: bool = True,
    ) -> int:
        written = 0
        for node_ids in batched(
            sorted(rows), max(1, self.embed_params.inference_batch_size)
        ):
            if is_cancelled():
                break
            try:
                vectors = embed_compiler_batch(
                    [rows[node_id]["text"] for node_id in node_ids],
                    self.embed_params,
                    batch_id=f"{table_id}/{node_ids[0]}",
                )
                if is_cancelled():
                    break
                embedded = {}
                for node_id, vector in zip(node_ids, vectors, strict=True):
                    if vector:
                        row = rows[node_id]
                        embedded[node_id] = {
                            **row,
                            "metadata": {**row["metadata"], "embedding": vector},
                        }
                # Never hold a DB lock while waiting on the endpoint. Reset and
                # newer work can revoke a marker while the request is in flight.
                with write_transaction():
                    active = lock_embeddings(
                        table_id, {node_id: revisions[node_id] for node_id in embedded}
                    )
                    records = to_vdb_records([embedded[node_id] for node_id in active])
                    if not records:
                        count = 0
                    elif replace_existing:
                        count = vdb.replace_node_vectors(self.database_name, records)
                    else:
                        # This table was just assigned its first Terms. Use
                        # stable IDs, without scanning legacy vectors on ingest.
                        count = vdb.run(records, by_placement=True)
                    if count != len(active):
                        raise RuntimeError("Not all semantic vectors were written")
                    finish_embeddings(table_id, active)
                    written += count
                if len(embedded) != len(node_ids):
                    logger.warning(
                        "Semantic embeddings incomplete table=%s missing=%d",
                        table_id,
                        len(node_ids) - len(embedded),
                    )
            except Exception as exc:
                # The outstanding markers survive both endpoint and write
                # failures. Defer subsequent batches from this table too.
                logger.warning(
                    "Semantic embeddings deferred table=%s outcome=%s",
                    table_id,
                    type(exc).__name__,
                )
                break
        return written


def build_semantic_embedder(
    database_name: str, *, for_compilation: bool = False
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
    embedder_class = CompilerSemanticEmbedder if for_compilation else SemanticEmbedder
    return embedder_class(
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
            )
        )

    if not all_rows:
        logger.info("embed_all_semantic_nodes: no rows to embed")
        return 0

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


def _build_rows(
    database_name: str,
    term: dict[str, Any],
    attrs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    term_name = term.get("name")
    if term_name:
        text = f"Term: {term_name}. {term.get('description') or ''}".strip()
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
