# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Auto Ontology model YAML export and import.

CRUD over the catalog and semantic entities, driven by a YAML document.

``imported_id`` is the mechanism the whole import turns on: entities are matched
by the YAML ``id`` against ``imported_id`` *or* the live ``id``, so re-importing
a document is a no-op and importing onto an existing catalog adopts it rather
than duplicating it.

The whole import is **one transaction**, so a failure part-way leaves nothing
behind rather than a catalog with half its semantics on top.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterable
from typing import Any

from sqlalchemy import (
    Table,
    any_,
    case,
    exists,
    func,
    literal,
    select,
    tuple_,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, insert

from auto_ontology.catalog.constants import Props
from auto_ontology.catalog.model import CatalogNode
from auto_ontology.catalog.store.queries import add_query
from auto_ontology.dal import schema as s
from auto_ontology.dal.attribute_placement import _anchor_settled
from auto_ontology.dal import session
from auto_ontology.dal.column_attribute_reviews import (
    mark_column_reviews_of_attributes,
)
from auto_ontology.dal.custom_analyses import (
    detach_existing_sql_edges as detach_ca_sql_edges,
)
from auto_ontology.dal.datasources import fetch_tables_and_columns_by_node_ids
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.sql_attributes import (
    detach_existing_sql_edges,
    fetch_sql_attribute_docs_by_id,
    link_to_term,
)
from auto_ontology.semantic.constants import (
    SEMANTIC_SOURCE,
    SQL_ATTR_SOURCE_BRIDGE,
    SQL_ATTR_SOURCE_MANUAL,
    SQL_ATTR_SOURCE_SQL,
    SQL_ATTR_SOURCE_TABLE,
)
from auto_ontology.server.model_interchange.embed import (
    ColumnCatalogMeta,
    ImportEmbedBuffer,
    build_column_attribute_semantic_rows,
    build_column_data_row,
    build_custom_analysis_semantic_row,
    build_sql_attribute_rows_from_docs,
    build_sql_attribute_semantic_row,
    build_table_data_row,
    build_term_semantic_rows,
    embeddings_configured,
)
from auto_ontology.server.model_interchange.schemas import (
    AutoOntologyModelDocument,
    ModelColumn,
    ModelColumnAttribute,
    ModelCustomAnalysis,
    ModelDatabase,
    ModelDataLayer,
    ModelForeignKey,
    ModelJoin,
    ModelSchema,
    ModelSemanticFk,
    ModelSemanticLayer,
    ModelSqlAttribute,
    ModelSqlAttributesBySource,
    ModelTable,
    ModelTerm,
)
from auto_ontology.catalog.sql_parse import parse_query_single
from auto_ontology.server.sql_utils import (
    SqlParseError,
    get_dialects,
    get_schemas,
    validate_sql,
)
from auto_ontology.utils.embedding_rows import CatalogEmbeddingRowsOp
from auto_ontology.utils.sample_values import dump_sample_values, parse_sample_values

logger = logging.getLogger(__name__)

_SOURCE_TO_YAML_KEY: dict[str, str] = {
    SQL_ATTR_SOURCE_MANUAL: "manual",
    SQL_ATTR_SOURCE_TABLE: "table",
    SQL_ATTR_SOURCE_SQL: "sql",
    SQL_ATTR_SOURCE_BRIDGE: "bridge_table",
}

_YAML_KEY_TO_SOURCE: dict[str, str] = {v: k for k, v in _SOURCE_TO_YAML_KEY.items()}

_YAML_SOURCE_KEYS = ("manual", "table", "sql", "bridge_table")


class ModelInterchangeError(Exception):
    """Base error for model interchange operations."""


class UnknownDatabaseIdsError(ModelInterchangeError):
    """Raised when one or more requested database ids do not exist."""

    def __init__(self, database_ids: list[str]) -> None:
        self.database_ids = database_ids
        super().__init__(f"Unknown database id(s): {', '.join(database_ids)}")


class ModelImportValidationError(ModelInterchangeError):
    """Raised when an import payload references ids outside the export scope."""


class ModelImportConflictError(ModelInterchangeError):
    """An import cannot unambiguously bind its identities to the live model."""

    def __init__(self, conflicts: list[dict[str, Any]]) -> None:
        self.conflicts = conflicts
        super().__init__("Model import conflicts with existing model identities")

    def detail(self) -> dict[str, Any]:
        return {
            "code": "model_import_conflict",
            "conflicts": self.conflicts,
            "resolution": (
                "Export the target catalog with /api/model/export and bind the "
                "document and all its references to the exported IDs before retrying. "
                "For duplicate declarations of new objects, assign distinct IDs "
                "and object paths to distinct objects and update their references, "
                "or remove the duplicate declaration. For identity_path_mismatch, "
                "inspect the existing object's exported path before changing IDs: "
                "if the incoming object is distinct, give it a distinct ID and path; "
                "if it is the same object, correct its parent path and all references. "
                "Binding only to existing_ids does not correct a parent mismatch. "
                "For ambiguous_id where a live ID "
                "also belongs to another object as imported_id, export-and-bind "
                "cannot resolve the ambiguity. Have the catalog administrator "
                "remove or change the conflicting imported_id on the other object, "
                "or remove that duplicate object, before retrying."
            ),
        }


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _nullable_or_default(raw: Any) -> bool:
    """The stored boolean, defaulting an undetermined column to nullable.

    The catalog stores ``is_nullable`` as a real boolean but leaves it NULL
    when the connector could not determine it; the export schema types it as a
    plain ``bool``. Absent has always meant nullable — the permissive reading
    for a constraint we cannot prove — so that is what NULL becomes here.

    This is the *only* place the two vocabularies meet. It used to be a pair of
    string parsers on both sides of the store, because the column held
    ``'YES'``/``'NO'`` and ``bool('NO')`` is ``True``.
    """
    return True if raw is None else bool(raw)


def _database_scope(database_ids: list[str]):
    """An empty id list means **every** database, not none.

    Reading it the other way would silently export an empty document.
    """
    if not database_ids:
        return literal(True)
    return s.catalog_database.c.id.in_(list(database_ids))


def _catalog_join():
    return (
        s.catalog_database.join(
            s.catalog_schema, s.catalog_schema.c.database_id == s.catalog_database.c.id
        )
        .join(s.catalog_table, s.catalog_table.c.schema_id == s.catalog_schema.c.id)
        .join(s.catalog_column, s.catalog_column.c.table_id == s.catalog_table.c.id)
    )


def validate_database_ids(database_ids: list[str]) -> None:
    """Raise :class:`UnknownDatabaseIdsError` when any id is missing."""
    if not database_ids:
        return
    known = {row["id"] for row in store().query_read(select(s.catalog_database.c.id))}
    unknown = [db_id for db_id in database_ids if db_id not in known]
    if unknown:
        raise UnknownDatabaseIdsError(unknown)


def _export_catalog(database_ids: list[str]) -> list[dict[str, Any]]:
    return [
        dict(r)
        for r in store().query_read(
            select(
                s.catalog_database.c.id.label("db_id"),
                s.catalog_database.c.name.label("db_name"),
                s.catalog_schema.c.id.label("schema_id"),
                s.catalog_schema.c.name.label("schema_name"),
                s.catalog_table.c.id.label("table_id"),
                s.catalog_table.c.name.label("table_name"),
                s.catalog_table.c.description.label("table_description"),
                s.catalog_table.c.pk,
                s.catalog_table.c.table_type,
                s.catalog_column.c.id.label("column_id"),
                # The same column twice: `column_id` is what the document is
                # keyed by, `column_live_id` is what the SQL parser resolves to.
                # They coincide today and `_column_live_id_map` translates
                # between them, so an export that ever keys the document by
                # something else (an `imported_id`, say) keeps working.
                s.catalog_column.c.id.label("column_live_id"),
                s.catalog_column.c.name.label("column_name"),
                s.catalog_column.c.description.label("column_description"),
                s.catalog_column.c.data_type.label("column_type"),
                s.catalog_column.c.sample_values,
                s.catalog_column.c.is_unique,
                s.catalog_column.c.is_nullable,
                s.catalog_column.c.ordinal_position,
            )
            .select_from(_catalog_join())
            .where(_database_scope(database_ids))
            .order_by(
                s.catalog_database.c.name,
                s.catalog_schema.c.name,
                s.catalog_table.c.name,
                s.catalog_column.c.ordinal_position,
            )
        )
    ]


def _export_foreign_keys(database_ids: list[str]) -> list[dict[str, Any]]:
    target = s.catalog_column.alias("fk_target")
    return [
        dict(r)
        for r in store().query_read(
            select(
                s.catalog_column.c.id.label("source_column_id"),
                target.c.id.label("target_column_id"),
            )
            .select_from(
                _catalog_join()
                .join(
                    s.column__foreign_key,
                    s.column__foreign_key.c.source_column_id == s.catalog_column.c.id,
                )
                .join(target, target.c.id == s.column__foreign_key.c.target_column_id)
            )
            .where(_database_scope(database_ids))
            .distinct()
        )
    ]


def _export_joins(database_ids: list[str]) -> list[dict[str, Any]]:
    """Joins whose **both** ends are in scope.

    The target table has to belong to a scoped database too, or the export
    carries a join pointing at a table the document does not contain — which
    the importer then cannot resolve.
    """
    target_table = s.catalog_table.alias("join_target")
    target_schema = s.catalog_schema.alias("join_target_schema")
    target_database = s.catalog_database.alias("join_target_database")

    statement = (
        select(
            s.table__join.c.source_table_id,
            s.table__join.c.target_table_id,
            s.table__join.c.join_columns,
        )
        .select_from(
            s.catalog_database.join(
                s.catalog_schema,
                s.catalog_schema.c.database_id == s.catalog_database.c.id,
            )
            .join(s.catalog_table, s.catalog_table.c.schema_id == s.catalog_schema.c.id)
            .join(
                s.table__join, s.table__join.c.source_table_id == s.catalog_table.c.id
            )
            .join(target_table, target_table.c.id == s.table__join.c.target_table_id)
            .join(target_schema, target_schema.c.id == target_table.c.schema_id)
            .join(target_database, target_database.c.id == target_schema.c.database_id)
        )
        .where(_database_scope(database_ids))
        .distinct()
    )
    if database_ids:
        statement = statement.where(target_database.c.id.in_(list(database_ids)))
    return [dict(r) for r in store().query_read(statement)]


def _export_terms(database_ids: list[str]) -> list[dict[str, Any]]:
    """Terms represented by an in-scope table, with **all** their represents.

    A term reached through one scoped table exports every table representing
    it, scoped or not, which keeps a partial export honest about a term it only
    partly owns.
    """
    in_scope = (
        select(s.table__term.c.term_id)
        .select_from(
            s.table__term.join(
                s.catalog_table, s.catalog_table.c.id == s.table__term.c.table_id
            )
            .join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(_database_scope(database_ids))
        .distinct()
    )
    terms = store().query_read(
        select(
            s.term.c.id,
            s.term.c.name,
            s.term.c.description,
            s.term.c.generation_status,
            s.term.c.generation_note,
        )
        .where(s.term.c.id.in_(in_scope), s.term.c.source == SEMANTIC_SOURCE)
        .order_by(s.term.c.name)
    )
    term_ids = [row["id"] for row in terms]
    if not term_ids:
        return []

    represents: dict[str, list[str]] = {}
    for row in store().query_read(
        select(s.table__term.c.term_id, s.table__term.c.table_id)
        .where(s.table__term.c.term_id.in_(term_ids))
        .order_by(s.table__term.c.table_id)
    ):
        represents.setdefault(row["term_id"], []).append(row["table_id"])

    attributes: dict[str, list[dict[str, Any]]] = {}
    for row in store().query_read(
        select(
            s.column_attribute__term.c.term_id,
            s.column_attribute.c.id,
            s.column_attribute.c.name,
            s.column_attribute.c.description,
            s.column__has_attribute.c.column_id,
        )
        .select_from(
            s.column_attribute__term.join(
                s.column_attribute,
                s.column_attribute.c.id == s.column_attribute__term.c.attribute_id,
            ).join(
                s.column__has_attribute,
                s.column__has_attribute.c.attribute_id == s.column_attribute.c.id,
            )
        )
        .where(s.column_attribute__term.c.term_id.in_(term_ids))
        .distinct()
        .order_by(s.column_attribute.c.id)
    ):
        attributes.setdefault(row["term_id"], []).append(
            {
                "id": row["id"],
                "name": row["name"],
                "description": row["description"] or "",
                "column_id": row["column_id"],
            }
        )

    return [
        {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"] or "",
            "generation_status": row["generation_status"],
            "generation_note": row["generation_note"],
            "represents": represents.get(row["id"], []),
            "columns_attributes": attributes.get(row["id"], []),
        }
        for row in terms
    ]


def _export_semantic_fks(database_ids: list[str]) -> list[dict[str, Any]]:
    return [
        dict(r)
        for r in store().query_read(
            select(
                s.column__semantic_fk.c.column_id,
                s.column__semantic_fk.c.attribute_id.label("column_attribute_id"),
                s.column__semantic_fk.c.use_in_join_paths,
                s.column__semantic_fk.c.method,
                s.column__semantic_fk.c.containment,
                s.column__semantic_fk.c.vector_distance,
                s.column__semantic_fk.c.join_verified,
                s.column__semantic_fk.c.rationale,
                s.column__semantic_fk.c.reviewed_by,
                s.column__semantic_fk.c.reviewed_at,
            )
            .select_from(
                _catalog_join().join(
                    s.column__semantic_fk,
                    s.column__semantic_fk.c.column_id == s.catalog_column.c.id,
                )
            )
            .where(_database_scope(database_ids))
            .distinct()
        )
    ]


def _export_sql_owners(database_ids: list[str], link_table, owner_table, owner_column):
    """The statement and database behind each SqlAttribute/CustomAnalysis."""
    return (
        select(
            owner_table.c.id,
            owner_table.c.name,
            owner_table.c.description,
            s.sql_query.c.sql_full_query.label("sql"),
            s.catalog_database.c.name.label("database_name"),
        )
        .select_from(
            s.catalog_database.join(
                s.catalog_schema,
                s.catalog_schema.c.database_id == s.catalog_database.c.id,
            )
            .join(s.catalog_table, s.catalog_table.c.schema_id == s.catalog_schema.c.id)
            .join(
                s.sql_query__table,
                s.sql_query__table.c.table_id == s.catalog_table.c.id,
            )
            .join(s.sql_query, s.sql_query.c.id == s.sql_query__table.c.sql_query_id)
            .join(link_table, link_table.c.sql_query_id == s.sql_query.c.id)
            .join(owner_table, owner_table.c.id == owner_column)
        )
        .where(_database_scope(database_ids))
        .distinct()
    )


def _export_sql_attributes(database_ids: list[str]) -> list[dict[str, Any]]:
    statement = _export_sql_owners(
        database_ids,
        s.sql_attribute__sql,
        s.sql_attribute,
        s.sql_attribute__sql.c.attribute_id,
    )
    statement = (
        statement.add_columns(
            s.sql_attribute.c.expression,
            s.sql_attribute.c.source,
            s.term.c.id.label("term_id"),
        )
        .join(
            s.sql_attribute__term,
            s.sql_attribute__term.c.attribute_id == s.sql_attribute.c.id,
        )
        .join(s.term, s.term.c.id == s.sql_attribute__term.c.term_id)
        .order_by(s.sql_attribute.c.name)
    )
    return [
        {
            **dict(row),
            "description": row["description"] or "",
            "expression": row["expression"] or "",
            "source": row["source"] or SQL_ATTR_SOURCE_MANUAL,
        }
        for row in store().query_read(statement)
    ]


def _export_custom_analyses(database_ids: list[str]) -> list[dict[str, Any]]:
    statement = _export_sql_owners(
        database_ids,
        s.custom_analysis__sql,
        s.custom_analysis,
        s.custom_analysis__sql.c.analysis_id,
    ).order_by(s.custom_analysis.c.name)
    return [
        {**dict(row), "description": row["description"] or ""}
        for row in store().query_read(statement)
    ]


def fetch_export_rows(database_ids: list[str]) -> dict[str, Any]:
    """The raw rows :func:`assemble_export_document` turns into a document."""
    return {
        "catalog": _export_catalog(database_ids),
        "foreign_keys": _export_foreign_keys(database_ids),
        "joins": _export_joins(database_ids),
        "terms": _export_terms(database_ids),
        "semantic_fks": _export_semantic_fks(database_ids),
        "sql_attributes": _export_sql_attributes(database_ids),
        "custom_analyses": _export_custom_analyses(database_ids),
    }


def _catalog_ids(databases: list[ModelDatabase]) -> tuple[set[str], set[str]]:
    """Return the table and column ids the exported catalog actually carries."""
    tables = [
        table
        for database in databases
        for schema in database.schemas
        for table in schema.tables
    ]
    return (
        {table.id for table in tables},
        {column.id for table in tables for column in table.columns},
    )


def _scoped_ids(values: Iterable[Any], known: set[str]) -> list[str]:
    """Keep the ids present in the exported catalog, in their original order.

    A scoped export must be importable on its own. Emitting a reference to a
    table the document does not carry -- a Term also represented in another
    database, say -- makes the document unimportable anywhere, because the
    importer has nothing to resolve it against.

    The importer is *also* tolerant of unresolvable references (see
    ``_remap_optional``), so this is belt and braces: the document stays
    self-contained, and a document produced elsewhere still imports.
    """
    return [str(value) for value in values if str(value) in known]


def assemble_export_document(
    rows: dict[str, Any],
    *,
    dialect_by_db_name: dict[str, str],
    sql_column_resolver: Any,
) -> AutoOntologyModelDocument:
    """Build a validated document from raw export rows."""
    databases = _assemble_databases(rows["catalog"], dialect_by_db_name)
    table_ids, column_ids = _catalog_ids(databases)
    live_to_catalog_column_id = _column_live_id_map(rows["catalog"])
    foreign_keys = [
        ModelForeignKey(
            source_column_id=str(row["source_column_id"]),
            target_column_id=str(row["target_column_id"]),
        )
        for row in rows["foreign_keys"]
        if str(row.get("source_column_id") or "") in column_ids
        and str(row.get("target_column_id") or "") in column_ids
    ]
    joins = [
        ModelJoin(
            source_table_id=str(row["source_table_id"]),
            target_table_id=str(row["target_table_id"]),
            join_columns=row.get("join_columns") or [],
        )
        for row in rows["joins"]
        if str(row.get("source_table_id") or "") in table_ids
        and str(row.get("target_table_id") or "") in table_ids
    ]
    terms = [
        ModelTerm(
            id=str(row["id"]),
            name=row.get("name") or "",
            description=row.get("description") or "",
            generation_status=row.get("generation_status") or "generated",
            generation_note=row.get("generation_note"),
            represents=_scoped_ids(row.get("represents") or [], table_ids),
            columns_attributes=[
                ModelColumnAttribute(
                    id=str(attr["id"]),
                    name=attr.get("name") or "",
                    description=attr.get("description") or "",
                    column_id=str(attr.get("column_id") or ""),
                )
                for attr in (row.get("columns_attributes") or [])
                if attr.get("id") and str(attr.get("column_id") or "") in column_ids
            ],
        )
        for row in rows["terms"]
        if row.get("id")
    ]
    _term_ids = {term.id for term in terms}
    _attribute_ids = {attr.id for term in terms for attr in term.columns_attributes}
    semantic_fks = [
        ModelSemanticFk(
            column_attribute_id=str(row["column_attribute_id"]),
            column_id=str(row["column_id"]),
            use_in_join_paths=bool(row.get("use_in_join_paths", True)),
            method=row.get("method"),
            containment=row.get("containment"),
            vector_distance=row.get("vector_distance"),
            join_verified=row.get("join_verified"),
            rationale=row.get("rationale"),
            reviewed_by=row.get("reviewed_by"),
            reviewed_at=row.get("reviewed_at"),
        )
        for row in rows["semantic_fks"]
        if str(row.get("column_attribute_id") or "") in _attribute_ids
        and str(row.get("column_id") or "") in column_ids
    ]
    sql_attributes = _assemble_sql_attributes(
        rows["sql_attributes"],
        sql_column_resolver,
        column_ids=column_ids,
        term_ids=_term_ids,
        live_to_catalog_column_id=live_to_catalog_column_id,
    )
    custom_analyses = [
        ModelCustomAnalysis(
            id=str(row["id"]),
            name=row.get("name") or "",
            description=row.get("description") or "",
            sql=row.get("sql") or "",
            sql_column_is=_scoped_column_ids(
                sql_column_resolver(row.get("sql") or "", row.get("database_name")),
                live_to_catalog_column_id,
                column_ids,
            ),
        )
        for row in rows["custom_analyses"]
        if row.get("id")
    ]
    return AutoOntologyModelDocument(
        data_layer=ModelDataLayer(
            databases=databases, foreign_keys=foreign_keys, joins=joins
        ),
        semantic_layer=ModelSemanticLayer(
            terms=terms,
            semantic_fks=semantic_fks,
            sql_attributes=sql_attributes,
            custom_analyses=custom_analyses,
        ),
        zones=[],
    )


def _column_live_id_map(catalog_rows: list[dict[str, Any]]) -> dict[str, str]:
    """Map live column ids to the id used in the exported catalog.

    An exported catalog id is not required to be the column's live ``id`` --
    a previously-imported model can keep the id it was imported under. The
    SQL parser behind ``sql_column_resolver``
    (:func:`auto_ontology.server.sql_utils.get_schemas`) only ever resolves columns by
    the live ``id``, so the two id spaces can diverge. See
    :func:`_scoped_column_ids`.
    """
    return {
        str(row["column_live_id"]): str(row["column_id"])
        for row in catalog_rows
        if row.get("column_id") and row.get("column_live_id")
    }


def _scoped_column_ids(
    values: Iterable[Any],
    live_to_catalog_column_id: dict[str, str],
    known: set[str],
) -> list[str]:
    """Translate SQL-resolver column ids into catalog ids, then scope them.

    Without the translation, every column belonging to a previously
    imported table would fail the membership check below (its live id is
    never a key of *known*), and ``sql_column_is`` would silently come back
    empty for the vast majority of SQL attributes/custom analyses.
    """
    translated = (
        live_to_catalog_column_id.get(str(value), str(value)) for value in values
    )
    return _scoped_ids(translated, known)


def _assemble_databases(
    catalog_rows: list[dict[str, Any]],
    dialect_by_db_name: dict[str, str],
) -> list[ModelDatabase]:
    db_map: dict[str, dict[str, Any]] = {}
    for row in catalog_rows:
        db_id = str(row["db_id"])
        db_entry = db_map.setdefault(
            db_id,
            {
                "id": db_id,
                "dialect": dialect_by_db_name.get(row.get("db_name") or "", ""),
                "schemas": {},
            },
        )
        schema_id = str(row["schema_id"])
        schema_entry = db_entry["schemas"].setdefault(
            schema_id,
            {
                "id": schema_id,
                "name": row.get("schema_name") or "",
                "database_name": row.get("db_name") or "",
                "tables": {},
            },
        )
        table_id = str(row["table_id"])
        table_entry = schema_entry["tables"].setdefault(
            table_id,
            {
                "id": table_id,
                "name": row.get("table_name") or "",
                "description": row.get("table_description") or "",
                "pk": row.get("pk") or [],
                "type": row.get("table_type") or "",
                "columns": [],
            },
        )
        if row.get("column_id"):
            table_entry["columns"].append(
                ModelColumn(
                    id=str(row["column_id"]),
                    name=row.get("column_name") or "",
                    description=row.get("column_description") or "",
                    type=row.get("column_type") or "",
                    # Decoded, not rendered: the exported document is
                    # re-importable, so an integer column has to leave as
                    # numbers to come back as numbers.
                    sample_values=parse_sample_values(row.get("sample_values")) or [],
                    is_nullable=_nullable_or_default(row.get("is_nullable")),
                    is_unique=bool(row.get("is_unique") or False),
                ),
            )

    databases: list[ModelDatabase] = []
    for db_entry in db_map.values():
        schemas = [
            ModelSchema(
                id=schema_entry["id"],
                name=schema_entry["name"],
                database_name=schema_entry["database_name"],
                tables=[
                    ModelTable(**table_entry)
                    for table_entry in schema_entry["tables"].values()
                ],
            )
            for schema_entry in db_entry["schemas"].values()
        ]
        databases.append(
            ModelDatabase(
                id=db_entry["id"], dialect=db_entry["dialect"], schemas=schemas
            )
        )
    databases.sort(key=lambda db: db.id)
    return databases


def _assemble_sql_attributes(
    rows: list[dict[str, Any]],
    sql_column_resolver: Any,
    *,
    term_ids: set[str],
    column_ids: set[str],
    live_to_catalog_column_id: dict[str, str],
) -> ModelSqlAttributesBySource:
    grouped: dict[str, list[ModelSqlAttribute]] = {key: [] for key in _YAML_SOURCE_KEYS}
    for row in rows:
        # An attribute whose Term did not make the document references an id the
        # importer cannot resolve, so it is dropped rather than emitted dangling.
        if term_ids is not None and str(row.get("term_id") or "") not in term_ids:
            continue
        yaml_key = _SOURCE_TO_YAML_KEY.get(row.get("source") or "", "manual")
        sql_text = row.get("sql") or row.get("expression") or ""
        grouped[yaml_key].append(
            ModelSqlAttribute(
                id=str(row["id"]),
                name=row.get("name") or "",
                description=row.get("description") or "",
                sql=sql_text,
                sql_column_is=_scoped_column_ids(
                    sql_column_resolver(sql_text, row.get("database_name")),
                    live_to_catalog_column_id,
                    column_ids,
                ),
                term_id=str(row.get("term_id") or ""),
            ),
        )
    return ModelSqlAttributesBySource(**grouped)


def _column_ids_from_sql(
    sql: str, dialects: list[str], schemas: dict[str, Any]
) -> list[str]:
    try:
        query_obj = parse_query_single(sql=sql, dialects=dialects, schemas=schemas)
    except Exception:
        logger.debug("Could not resolve sql_column_is for SQL snippet", exc_info=True)
        return []
    if query_obj is None:
        return []
    return [str(col_id) for col_id in query_obj.get_column_ids() if col_id]


def resolve_sql_column_ids(sql: str, database_name: str | None) -> list[str]:
    """Parse SQL against the scoped catalog and return referenced column ids.

    ``sql_column_is`` is a best-effort enrichment: a broken connector or a
    transient catalog-lookup failure for *database_name* must not raise out
    of here, or callers assembling an export/import document would fail
    entirely over what is, at worst, a missing cross-reference.
    """
    if not sql.strip():
        return []
    try:
        dialects = get_dialects(database_name)
        schemas = get_schemas(database_name)
    except Exception:
        logger.debug(
            "Could not build dialects/schemas for database %r; skipping "
            "sql_column_is for this SQL snippet",
            database_name,
            exc_info=True,
        )
        return []
    return _column_ids_from_sql(sql, dialects, schemas)


def make_cached_sql_column_resolver() -> Callable[[str, str | None], list[str]]:
    """Build a ``sql_column_resolver`` that reuses ``(dialects, schemas)`` per database.

    A single export calls this once per sql_attribute/custom_analysis, and
    those usually share a handful of database names. Unlike
    :func:`resolve_sql_column_ids`, which rebuilds the whole catalog snapshot
    on every call (see :func:`_cached_dialects_and_schemas`), the resolver
    returned here caches that snapshot for the lifetime of one export.
    """
    cache: dict[str | None, tuple[list[str], dict[str, Any]]] = {}

    def _resolve(sql: str, database_name: str | None) -> list[str]:
        if not sql.strip():
            return []
        dialects, schemas = _safe_cached_dialects_and_schemas(cache, database_name)
        return _column_ids_from_sql(sql, dialects, schemas)

    return _resolve


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


class _Unbound:
    """A distinct placeholder for one imported identity not bound to a live row."""


def _effective_term_name(
    stored_name: str,
    document_name: str,
    *,
    replace: bool,
    name_certified: bool,
    name_in_use: bool,
) -> str:
    """Return the name both preflight and the term writer will retain."""
    if not replace or name_certified or name_in_use:
        return stored_name
    return document_name


def _preflight_import(document: AutoOntologyModelDocument, *, replace: bool) -> None:
    """Check every imported entity before writes, including planned replacements.

    Natural-name matches are diagnostic bindings only: they let us report
    descendant conflicts together, but never implicitly adopt an existing row.
    Opaque placeholders keep new parents separate from every live identity.
    """
    conflicts: list[dict[str, Any]] = []
    seen_ids: dict[str, tuple[str, tuple[Any, ...]]] = {}
    bindings: dict[str, Any] = {}
    claimed_live_ids: set[tuple[str, str]] = set()
    term_name_updates: dict[str, str] = {}

    def check(
        table: Table,
        nodes: list[tuple[str, dict[str, Any], list[str]]],
        keys: tuple[str, ...],
        *,
        catalog: bool = False,
        deleted: set[str] | None = None,
    ) -> None:
        if not nodes:
            return
        selected = tuple(
            table.c[key] for key in dict.fromkeys(("id", "imported_id", *keys))
        )
        rows_by_id: dict[str, dict[str, Any]] = {}
        batch_size = max(1, session.IN_QUERY_BATCH)

        def collect(predicate: Any) -> None:
            for row in store().query_read(select(*selected).where(predicate)):
                rows_by_id[row["id"]] = row

        for start in range(0, len(nodes), batch_size):
            batch = nodes[start : start + batch_size]
            ids = [identity for identity, _, _ in batch]
            key_values = [
                tuple(props[key] for key in keys)
                for _, props, _ in batch
                if all(not isinstance(props[key], _Unbound) for key in keys)
            ]
            if not key_values:
                natural_match = literal(False)
            elif len(keys) == 1:
                natural_match = table.c[keys[0]].in_(
                    [values[0] for values in key_values]
                )
            else:
                natural_match = tuple_(*(table.c[key] for key in keys)).in_(key_values)
            collect(table.c.id.in_(ids) | table.c.imported_id.in_(ids) | natural_match)

        if table is s.column_attribute:
            renamed_names = list(term_name_updates)
            for start in range(0, len(renamed_names), batch_size):
                collect(
                    table.c.term_name.in_(renamed_names[start : start + batch_size])
                )

        rows = list(rows_by_id.values())

        def stored_key(row: dict[str, Any]) -> tuple[Any, ...]:
            return tuple(
                term_name_updates.get(row[key], row[key])
                if table is s.column_attribute and key == "term_name"
                else row[key]
                for key in keys
            )

        by_id: dict[str, dict[str, dict[str, Any]]] = {}
        by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for row in rows:
            if deleted and row["id"] in deleted:
                continue
            for identity in (row["id"], row["imported_id"]):
                if identity is not None:
                    by_id.setdefault(identity, {})[row["id"]] = row
            by_key.setdefault(stored_key(row), []).append(row)

        proposed_keys: dict[tuple[Any, ...], str] = {}
        for identity, props, path in nodes:
            key = tuple(props[k] for k in keys)
            identities = list(by_id.get(identity, {}).values())
            # All current import writers skip properties on matched rows.
            # Check the retained key, not a name edit this writer never applies.
            effective_key = stored_key(identities[0]) if len(identities) == 1 else key
            same_key = by_key.get(effective_key, [])
            if table is s.catalog_database and not path and identities:
                same_key = []  # No database name was supplied to compare.
            # #581 preserves every declared column of a shared attribute.
            # Repetition is valid when the attribute itself has one definition;
            # only its column binding may differ between declarations.
            definition = tuple(
                props.get(k) for k in ("name", "description", "term_name", "source")
            )
            shared_declaration = table is s.column_attribute and seen_ids.get(
                identity
            ) == (table.name, definition)
            kind = None
            if identity in seen_ids and not shared_declaration:
                kind = "duplicate_payload_id"
            elif len(identities) > 1:
                kind = "ambiguous_id"
            elif (
                identities
                and (table.name, identities[0]["id"]) in claimed_live_ids
                and not shared_declaration
            ):
                kind = "duplicate_payload_path"
            elif (
                catalog
                and identities
                and any(identities[0][k] != props[k] for k in keys if k != "name")
            ):
                kind = "identity_path_mismatch"
            elif not shared_declaration and effective_key in proposed_keys:
                kind = "duplicate_payload_path"
            elif not shared_declaration and any(
                row["id"] not in {r["id"] for r in identities} for row in same_key
            ):
                kind = "natural_name_conflict"
            if kind:
                conflicts.append(
                    {
                        "kind": kind,
                        "entity_type": table.name,
                        "proposed_id": identity,
                        "path": path or [props["name"]],
                        "existing_ids": sorted(
                            {row["id"] for row in identities + same_key}
                        ),
                    }
                )
            seen_ids[identity] = (table.name, definition)
            if len(identities) == 1:
                claimed_live_ids.add((table.name, identities[0]["id"]))
            if not shared_declaration:
                proposed_keys[effective_key] = identity
            candidates = identities or same_key
            bindings[identity] = (
                candidates[0]["id"] if len(candidates) == 1 else _Unbound()
            )

    databases = document.data_layer.databases
    db_nodes = [
        (
            db.id,
            {
                "name": (db.schemas[0].database_name or db.schemas[0].name or db.id)
                if db.schemas
                else db.id
            },
            [(db.schemas[0].database_name or db.schemas[0].name or db.id)]
            if db.schemas
            else [],
        )
        for db in databases
    ]
    check(s.catalog_database, db_nodes, ("name",), catalog=True)
    schema_nodes = [
        (
            schema.id,
            {"name": schema.name, "database_id": bindings[db.id]},
            [props["name"], schema.name],
        )
        for db, (_, props, _) in zip(databases, db_nodes)
        for schema in db.schemas
    ]
    check(s.catalog_schema, schema_nodes, ("database_id", "name"), catalog=True)
    schema_paths = {identity: path for identity, _, path in schema_nodes}
    table_nodes = [
        (
            table.id,
            {"name": table.name, "schema_id": bindings[schema.id]},
            schema_paths[schema.id] + [table.name],
        )
        for db in databases
        for schema in db.schemas
        for table in schema.tables
    ]
    check(s.catalog_table, table_nodes, ("schema_id", "name"), catalog=True)
    table_paths = {identity: path for identity, _, path in table_nodes}
    column_nodes = [
        (
            column.id,
            {"name": column.name, "table_id": bindings[table.id]},
            table_paths[table.id] + [column.name],
        )
        for db in databases
        for schema in db.schemas
        for table in schema.tables
        for column in table.columns
    ]
    check(s.catalog_column, column_nodes, ("table_id", "name"), catalog=True)

    deleted: dict[str, set[str]] = {}
    if replace:
        live_db_ids = [
            bindings[db.id]
            for db in databases
            if not isinstance(bindings[db.id], _Unbound)
        ]
        for table, predicate in _scoped_semantic_deletions(document, live_db_ids):
            # Link tables carry no id and no identity to conflict-check;
            # only entity deletions feed the deleted sets.
            if "id" not in table.c:
                continue
            deleted[table.name] = {
                row["id"]
                for row in store().query_read(select(table.c.id).where(predicate))
            }
    terms = document.semantic_layer.terms
    check(
        s.term,
        [
            (term.id, {"name": term.name, "source": SEMANTIC_SOURCE}, [term.name])
            for term in terms
        ],
        ("name", "source"),
        deleted=deleted.get(s.term.name),
    )
    term_ids = [term.id for term in terms]
    term_names = [term.name for term in terms]
    term_rows_by_id: dict[str, dict[str, Any]] = {}
    term_batch_size = max(1, session.IN_QUERY_BATCH)
    for start in range(0, len(terms), term_batch_size):
        batch_ids = term_ids[start : start + term_batch_size]
        batch_names = term_names[start : start + term_batch_size]
        for row in store().query_read(
            select(
                s.term.c.id,
                s.term.c.imported_id,
                s.term.c.name,
                s.term.c.name_certified,
            ).where(
                s.term.c.id.in_(batch_ids)
                | s.term.c.imported_id.in_(batch_ids)
                | s.term.c.name.in_(batch_names)
            )
        ):
            term_rows_by_id[row["id"]] = row
    term_rows = list(term_rows_by_id.values())
    term_matches: dict[str, dict[str, dict[str, Any]]] = {}
    for row in term_rows:
        for identity in (row["id"], row["imported_id"]):
            if identity in term_ids:
                term_matches.setdefault(identity, {})[row["id"]] = row
    deleted_terms = deleted.get(s.term.name, set())
    effective_term_names: dict[str, str] = {}
    occupied_term_names: dict[str, set[str]] = {}
    for row in term_rows:
        if row["id"] not in deleted_terms:
            occupied_term_names.setdefault(row["name"], set()).add(row["id"])
    for term in terms:
        matches = list(term_matches.get(term.id, {}).values())
        if len(matches) != 1:
            effective_term_names[term.id] = term.name
            continue
        matched = matches[0]
        name_in_use = bool(occupied_term_names.get(term.name, set()) - {matched["id"]})
        effective_name = _effective_term_name(
            matched["name"],
            term.name,
            replace=replace,
            name_certified=matched["name_certified"],
            name_in_use=name_in_use,
        )
        effective_term_names[term.id] = effective_name
        if effective_name != matched["name"]:
            term_name_updates[matched["name"]] = effective_name
            occupied_term_names.get(matched["name"], set()).discard(matched["id"])
            occupied_term_names.setdefault(effective_name, set()).add(matched["id"])
    column_props = {identity: props for identity, props, _ in column_nodes}
    check(
        s.column_attribute,
        [
            (
                attr.id,
                {
                    "name": attr.name,
                    "description": attr.description,
                    "source": SEMANTIC_SOURCE,
                    "term_name": effective_term_names[term.id],
                    "source_column": column_props.get(attr.column_id, {}).get(
                        "name", ""
                    ),
                    "table_id": column_props.get(attr.column_id, {}).get(
                        "table_id", ""
                    ),
                },
                [term.name, attr.name],
            )
            for term in terms
            for attr in term.columns_attributes
        ],
        ("name", "source_column", "term_name", "table_id", "source"),
        deleted=deleted.get(s.column_attribute.name),
    )
    check(
        s.sql_attribute,
        [
            (attr.id, {"name": attr.name}, [key, attr.name])
            for key in _YAML_SOURCE_KEYS
            for attr in getattr(document.semantic_layer.sql_attributes, key)
        ],
        ("name",),
        deleted=deleted.get(s.sql_attribute.name),
    )
    check(
        s.custom_analysis,
        [
            (analysis.id, {"name": analysis.name}, [analysis.name])
            for analysis in document.semantic_layer.custom_analyses
        ],
        ("name",),
        deleted=deleted.get(s.custom_analysis.name),
    )
    if conflicts:
        raise ModelImportConflictError(conflicts)


def _resolve_entities_batch(
    table,
    items: list[tuple[str, dict[str, Any]]],
    *,
    lock_existing: bool = False,
) -> dict[str, tuple[str, bool]]:
    """``{yaml_id: (live_id, created)}`` for a whole same-table batch.

    Matches on ``imported_id`` **or** the live ``id`` — the second is what makes
    the first import onto an existing catalog adopt it rather than duplicate it.
    A row found this way has its ``imported_id`` stamped if it had none, so the
    *next* import matches it the fast way.

    One batched read followed by resolution, stamping and ``INSERT ... RETURNING``;
    no per-row insert or lock round trips.
    """
    if not items:
        return {}

    # Duplicate YAML ids within one batch: keep the first create_props, which is
    # what repeated sequential calls did -- the first creates, the rest find.
    deduped: dict[str, dict[str, Any]] = {}
    for imported_id, create_props in items:
        deduped.setdefault(imported_id, create_props)
    imported_ids = list(deduped)

    parent_key = {
        s.catalog_schema: "database_id",
        s.catalog_table: "schema_id",
        s.catalog_column: "table_id",
    }.get(table)
    fields = [table.c.id, table.c.imported_id]
    if parent_key:
        fields.append(table.c[parent_key])
    statement = select(*fields).where(
        table.c.imported_id.in_(imported_ids) | table.c.id.in_(imported_ids)
    )
    if parent_key:
        # Keep a validated parent stable until the import transaction commits.
        statement = statement.order_by(table.c.id).with_for_update()
    elif lock_existing:
        # Keep matched databases stable while their replacement scope is used.
        # FOR NO KEY UPDATE still permits foreign-key key-share locks.
        statement = statement.order_by(table.c.id).with_for_update(key_share=True)
    matches: dict[str, dict[str, dict[str, Any]]] = {}
    for row in store().query_read(statement):
        for identity in (row["imported_id"], row["id"]):
            if identity in deduped:
                matches.setdefault(identity, {})[row["id"]] = row

    conflicts = [
        {
            "kind": "ambiguous_id",
            "entity_type": table.name,
            "proposed_id": identity,
            "existing_ids": sorted(live_ids),
            "path": [deduped[identity].get("name", "")],
        }
        for identity, live_ids in matches.items()
        if len(live_ids) > 1
    ]
    claims: dict[str, list[str]] = {}
    for identity, rows in matches.items():
        for live_id in rows:
            claims.setdefault(live_id, []).append(identity)
    for live_id, identities in claims.items():
        if len(identities) > 1:
            conflicts.extend(
                {
                    "kind": "duplicate_payload_path",
                    "entity_type": table.name,
                    "proposed_id": identity,
                    "existing_ids": [live_id],
                    "path": [deduped[identity].get("name", "")],
                }
                for identity in identities
            )
    if parent_key:
        for identity, rows in matches.items():
            if len(rows) != 1:
                continue
            row = next(iter(rows.values()))
            if row[parent_key] != deduped[identity][parent_key]:
                conflicts.append(
                    {
                        "kind": "identity_path_mismatch",
                        "entity_type": table.name,
                        "proposed_id": identity,
                        "existing_ids": [row["id"]],
                        "path": [deduped[identity].get("name", "")],
                    }
                )
    if conflicts:
        raise ModelImportConflictError(conflicts)
    existing = {
        identity: next(iter(live_ids)) for identity, live_ids in matches.items()
    }

    result: dict[str, tuple[str, bool]] = {}
    to_create: list[tuple[str, dict[str, Any]]] = []
    for imported_id, create_props in deduped.items():
        live_id = existing.get(imported_id)
        if live_id is None:
            to_create.append((imported_id, dict(create_props or {})))
            continue
        result[imported_id] = (live_id, False)
        # Stamp it so the *next* import matches by imported_id directly. Only
        # when unset -- overwriting would relabel a row another payload owns.
        store().query_write(
            update(table)
            .where(table.c.id == live_id, table.c.imported_id.is_(None))
            .values(imported_id=imported_id)
        )

    if to_create:
        rows = store().query_write(
            insert(table)
            .values(
                [
                    {**props, "imported_id": imported_id}
                    for imported_id, props in to_create
                ]
            )
            .returning(table.c.id, table.c.imported_id)
        )
        for row in rows:
            result[row["imported_id"]] = (row["id"], True)

    return result


def _link(table, rows: list[dict[str, Any]]) -> None:
    """Idempotent link-table insert; ``[]`` is a no-op, not an empty INSERT."""
    if not rows:
        return
    store().query_write(insert(table).values(rows).on_conflict_do_nothing())


def _payload_identity(table):
    """``coalesce(imported_id, id)`` — the identity an import payload names.

    A row created by an earlier import is named by its ``imported_id``; a row
    that predates any import is named by its own id. Matching on the coalesce
    covers both, which is what lets ``replace`` recognise an entity it wrote
    last time and one it merely adopted.
    """
    return func.coalesce(table.c.imported_id, table.c.id)


def _remap(id_map: dict[str, str], yaml_id: str, *, kind: str) -> str:
    live_id = id_map.get(yaml_id)
    if not live_id:
        raise ModelImportValidationError(
            f"Cannot resolve {kind} id {yaml_id!r} — missing from catalog/semantic import",
        )
    return live_id


def _remap_optional(id_map: dict[str, str], yaml_id: str) -> str | None:
    """Resolve an id that a scoped export may legitimately not carry.

    A scoped export is deliberately honest about the parts of a term it does not
    own: ``_export_terms`` emits *every* table representing a term, in scope or
    not, and ``_export_semantic_fks`` every pair touching an in-scope column.
    Those ids point outside the document by design, so requiring them -- as
    :func:`_remap` does -- made any such document abort the whole import.

    Structural references still use :func:`_remap`. The difference is what a
    missing id means: for a foreign key's endpoints it is a corrupt document,
    for these it is the expected shape of a partial export.
    """
    return id_map.get(yaml_id)


def _database_names_for_terms(term_ids: list[str]) -> dict[str, str]:
    """The first database each Term represents a table in, by database id."""
    return {term: names[0] for term, names in _term_database_names(term_ids).items()}


def _term_tables(term_ids: list[str]) -> dict[str, set[str]]:
    """The tables each Term represents."""
    tables: dict[str, set[str]] = {}
    if term_ids:
        for row in store().query_read(
            select(s.table__term.c.term_id, s.table__term.c.table_id).where(
                s.table__term.c.term_id.in_(term_ids)
            )
        ):
            tables.setdefault(row["term_id"], set()).add(row["table_id"])
    return tables


def _term_database_names(term_ids: list[str]) -> dict[str, list[str]]:
    """Every database each Term represents a table in, ordered by database id."""
    if not term_ids:
        return {}
    names: dict[str, list[str]] = {}
    for row in store().query_read(
        select(
            s.table__term.c.term_id,
            s.catalog_database.c.name.label("database_name"),
        )
        .select_from(
            s.table__term.join(
                s.catalog_table, s.catalog_table.c.id == s.table__term.c.table_id
            )
            .join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(s.table__term.c.term_id.in_(term_ids))
        .order_by(s.catalog_database.c.id)
    ):
        found = names.setdefault(row["term_id"], [])
        if row["database_name"] not in found:
            found.append(row["database_name"])
    return names


def _database_names_for_columns(column_ids: list[str]) -> dict[str, str]:
    if not column_ids:
        return {}
    names: dict[str, str] = {}
    for row in store().query_read(
        select(
            s.catalog_column.c.id.label("column_id"),
            s.catalog_database.c.name.label("database_name"),
        )
        .select_from(
            s.catalog_column.join(
                s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id
            )
            .join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(s.catalog_column.c.id.in_(column_ids))
        .order_by(s.catalog_database.c.id)
    ):
        names.setdefault(row["column_id"], row["database_name"])
    return names


def apply_import_model(
    document: AutoOntologyModelDocument,
    *,
    replace: bool,
    embed_buffer: ImportEmbedBuffer | None = None,
) -> dict[str, Any]:
    """Apply a validated model document.

    Entities are matched by ``imported_id`` (the YAML ``id``) or by a live ``id``
    equal to it, so a second import of the same document creates nothing.
    Catalog rows are created when missing, so an import works against an empty
    store.

    **The whole import is one transaction**, SQL attributes and analyses
    included, so a failure part-way leaves nothing behind rather than a catalog
    with half its semantics on top. The caller must serialize concurrent imports;
    the model interchange service owns that deployment-wide admission lock.
    """
    id_map: dict[str, str] = {}
    column_meta: dict[str, ColumnCatalogMeta] = {}
    created: dict[str, int] = {
        "databases": 0,
        "schemas": 0,
        "tables": 0,
        "columns": 0,
        "terms": 0,
        "column_attributes": 0,
        "sql_attributes": 0,
        "custom_analyses": 0,
    }
    skipped: dict[str, int] = {key: 0 for key in created}
    # ``replace`` only: matched rows that took the document's values, and the
    # certified fields that kept theirs (#525).
    updated: dict[str, int] = {key: 0 for key in created}
    conflicts: list[dict[str, Any]] = []
    # Terms this import renamed: their attributes' denormalised term_name
    # changed with them, so their vectors need rebuilding too.
    renamed_terms: set[str] = set()
    term_names = {term.id: term.name for term in document.semantic_layer.terms}
    schema_cache: dict[str | None, tuple[list[str], dict[str, Any]]] = {}

    _reject_duplicate_joins(document)
    with write_transaction():
        _preflight_import(document, replace=replace)
        live_db_ids = _import_catalog(
            document, id_map, created, skipped, embed_buffer, column_meta
        )
        if replace:
            _delete_scoped_semantics_not_in_payload(document, live_db_ids, embed_buffer)
        _import_foreign_keys(document, id_map)
        _import_joins(document, id_map)
        _import_terms(
            document,
            id_map,
            created,
            skipped,
            embed_buffer,
            replace=replace,
            updated=updated,
            conflicts=conflicts,
            renamed_terms=renamed_terms,
        )
        deferred_anchors: dict[str, str] = {}
        preferred_columns: dict[str, list[str]] = {}
        _import_column_attributes(
            document,
            id_map,
            created,
            skipped,
            embed_buffer,
            column_meta,
            replace=replace,
            updated=updated,
            conflicts=conflicts,
            renamed_terms=renamed_terms,
            deferred_anchors=deferred_anchors,
            preferred_columns=preferred_columns,
        )
        _import_semantic_fks(
            document,
            id_map,
            column_meta,
            live_db_ids,
            replace=replace,
        )
        if replace:
            # Every write to a column attribute's merge key has happened
            # by now -- created attributes, matched anchors, Term renames
            # -- so a pending anchor retry settles against the keys the
            # document actually leaves behind, never ahead of them.
            _settle_anchors(
                preferred_columns, deferred_anchors, conflicts, embed_buffer
            )
        # Created SqlAttributes embed the name each Term kept, which differs
        # from the document's when a rename was rejected.
        stored_names = {
            row["id"]: row["name"]
            for row in store().query_read(
                select(s.term.c.id, s.term.c.name).where(
                    s.term.c.id.in_(
                        [
                            id_map[term.id]
                            for term in document.semantic_layer.terms
                            if term.id in id_map
                        ]
                    )
                )
            )
        }
        term_names = {
            term.id: stored_names.get(id_map.get(term.id, ""), term.name)
            for term in document.semantic_layer.terms
        }
        _import_sql_attributes(
            document, id_map, created, skipped, embed_buffer, term_names, schema_cache
        )
        _import_custom_analyses(
            document, id_map, created, skipped, embed_buffer, schema_cache
        )
        _mark_term_dependents(renamed_terms, embed_buffer)
        if replace and embed_buffer is not None:
            _queue_pending_repairs(embed_buffer)

    if embed_buffer is not None:
        _queue_replacement_rows(embed_buffer)
        # Only a replacing import, which already needs catalog-wide edit rights,
        # republishes vectors for rows it matched, and only when the flush will
        # embed them. The import has committed, so a failure here must not keep
        # its own rows from the flush.
        if replace and embeddings_configured():
            _queue_backfill_ids(embed_buffer, document, id_map)
        else:
            embed_buffer.matched_table_ids.clear()

    summary: dict[str, Any] = {
        "database_ids": live_db_ids,
        "created": created,
        "skipped": skipped,
        "updated": updated,
        "conflicts": conflicts,
        "replace": replace,
        "terms": len(document.semantic_layer.terms),
        "column_attributes": sum(
            len(term.columns_attributes) for term in document.semantic_layer.terms
        ),
        "semantic_fks": len(document.semantic_layer.semantic_fks),
        "sql_attributes": sum(
            len(getattr(document.semantic_layer.sql_attributes, key))
            for key in _YAML_SOURCE_KEYS
        ),
        "custom_analyses": len(document.semantic_layer.custom_analyses),
    }
    if embed_buffer is not None:
        summary["pending_embed"] = {
            "data_rows": len(embed_buffer.data_rows),
            "semantic_rows": len(embed_buffer.semantic_rows)
            + len(embed_buffer.own_repair_rows),
            "repair_rows": len(embed_buffer.repair_rows),
        }
    return summary


def _import_catalog(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    column_meta: dict[str, ColumnCatalogMeta],
) -> list[str]:
    """Import databases, schemas, tables and columns, a level at a time.

    Containment is a parent foreign key, so each level is created *with* its
    parent rather than created and then wired up.
    """
    databases = document.data_layer.databases

    db_names = {
        db.id: (
            db.schemas[0].database_name or db.schemas[0].name or ""
            if db.schemas
            else ""
        )
        for db in databases
    }
    db_results = _resolve_entities_batch(
        s.catalog_database,
        [(db.id, {"name": db_names[db.id] or db.id}) for db in databases],
        lock_existing=True,
    )
    live_db_ids: list[str] = []
    for db in databases:
        live_db_id, was_created = db_results[db.id]
        id_map[db.id] = live_db_id
        live_db_ids.append(live_db_id)
        (created if was_created else skipped)["databases"] += 1

    schema_db_names: dict[str, str] = {}
    schema_items: list[tuple[str, dict[str, Any]]] = []
    for db in databases:
        for schema in db.schemas:
            schema_db_names[schema.id] = schema.database_name or db_names[db.id]
            schema_items.append(
                (schema.id, {"name": schema.name, "database_id": id_map[db.id]})
            )
    schema_results = _resolve_entities_batch(s.catalog_schema, schema_items)
    for schema_id, (live_id, was_created) in schema_results.items():
        id_map[schema_id] = live_id
        (created if was_created else skipped)["schemas"] += 1

    table_items: list[tuple[str, dict[str, Any]]] = []
    for db in databases:
        for schema in db.schemas:
            for table in schema.tables:
                table_items.append(
                    (
                        table.id,
                        {
                            "name": table.name,
                            "description": table.description,
                            "pk": table.pk,
                            "table_type": table.type,
                            "schema_id": id_map[schema.id],
                        },
                    )
                )
    table_results = _resolve_entities_batch(s.catalog_table, table_items)
    for table_id, (live_id, was_created) in table_results.items():
        id_map[table_id] = live_id
        (created if was_created else skipped)["tables"] += 1

    column_items: list[tuple[str, dict[str, Any]]] = []
    for db in databases:
        for schema in db.schemas:
            schema_db_name = schema_db_names.get(schema.id, "")
            for table in schema.tables:
                for ordinal, column in enumerate(table.columns, start=1):
                    column_meta[column.id] = ColumnCatalogMeta(
                        name=column.name,
                        description=column.description,
                        data_type=column.type,
                        sample_values=column.sample_values,
                        is_unique=column.is_unique,
                        table_yaml_id=table.id,
                        table_name=table.name,
                        schema_name=schema.name,
                        database_name=schema_db_name,
                    )
                    column_items.append(
                        (
                            column.id,
                            {
                                "name": column.name,
                                "description": column.description,
                                "data_type": column.type,
                                # Encoded the same way a profiled column is, so
                                # an imported document round-trips with its
                                # types intact.
                                "sample_values": dump_sample_values(
                                    column.sample_values
                                ),
                                "is_unique": column.is_unique,
                                "is_nullable": column.is_nullable,
                                "ordinal_position": ordinal,
                                "table_id": id_map[table.id],
                            },
                        ),
                    )
    column_results = _resolve_entities_batch(s.catalog_column, column_items)
    for column_id, (live_id, was_created) in column_results.items():
        id_map[column_id] = live_id
        (created if was_created else skipped)["columns"] += 1

    if embed_buffer is not None:
        for db in databases:
            for schema in db.schemas:
                schema_db_name = schema_db_names.get(schema.id, "")
                for table in schema.tables:
                    live_table_id, tbl_created = table_results[table.id]
                    specs: list[dict[str, Any]] = []
                    for column in table.columns:
                        live_col_id, col_created = column_results[column.id]
                        if col_created:
                            embed_buffer.data_rows.append(
                                build_column_data_row(
                                    live_id=live_col_id,
                                    column_name=column.name,
                                    column_description=column.description,
                                    data_type=column.type,
                                    sample_values=column.sample_values,
                                    table_name=table.name,
                                    schema_name=schema.name,
                                    database_name=schema_db_name,
                                ),
                            )
                        specs.append(
                            {
                                "column_name": column.name,
                                "data_type": column.type,
                                "description": column.description,
                            }
                        )
                    if not tbl_created:
                        embed_buffer.matched_table_ids.append(live_table_id)
                    if tbl_created:
                        embed_buffer.data_rows.append(
                            build_table_data_row(
                                live_id=live_table_id,
                                table_name=table.name,
                                table_description=table.description,
                                schema_name=schema.name,
                                database_name=schema_db_name,
                                columns=specs,
                            ),
                        )

    return live_db_ids


def _import_foreign_keys(
    document: AutoOntologyModelDocument, id_map: dict[str, str]
) -> None:
    _link(
        s.column__foreign_key,
        [
            {
                "source_column_id": _remap(
                    id_map, fk.source_column_id, kind="foreign-key source column"
                ),
                "target_column_id": _remap(
                    id_map, fk.target_column_id, kind="foreign-key target column"
                ),
            }
            for fk in document.data_layer.foreign_keys
        ],
    )


def _reject_duplicate_joins(document: AutoOntologyModelDocument) -> None:
    """Refuse a document declaring more than one join between the same tables.

    ``table__join`` is keyed on the (source, target) table pair, so it holds one
    join per pair. Two of them in one payload cannot both be stored, and the
    batched upsert would otherwise fail in Postgres with a ``CardinalityViolation``
    (a 500). Keeping one would silently drop the other, and merging their
    columns would turn two alternative joins into one composite join, so the
    document is rejected instead. An Apache Ossie model with two relationships
    between the same datasets (``customer_id`` and ``bill_to_customer_id``, say)
    converts into exactly this shape.
    """
    table_names = {
        table.id: f"{schema.database_name}.{schema.name}.{table.name}"
        for database in document.data_layer.databases
        for schema in database.schemas
        for table in schema.tables
    }
    counts = Counter(
        (join.source_table_id, join.target_table_id)
        for join in document.data_layer.joins
    )
    duplicates = [
        f"{table_names.get(source, source)} -> {table_names.get(target, target)}"
        f" ({count})"
        for (source, target), count in counts.items()
        if count > 1
    ]
    if duplicates:
        raise ModelImportValidationError(
            "Only one join can be stored between a pair of tables, but the "
            f"document declares several for: {', '.join(duplicates)}. Keep one "
            "join per pair; foreign keys can still describe each relationship."
        )


def _import_joins(document: AutoOntologyModelDocument, id_map: dict[str, str]) -> None:
    rows = [
        {
            "source_table_id": _remap(
                id_map, join.source_table_id, kind="join source table"
            ),
            "target_table_id": _remap(
                id_map, join.target_table_id, kind="join target table"
            ),
            "join_columns": join.join_columns,
        }
        for join in document.data_layer.joins
    ]
    if not rows:
        return
    statement = insert(s.table__join).values(rows)
    store().query_write(
        statement.on_conflict_do_update(
            index_elements=[
                s.table__join.c.source_table_id,
                s.table__join.c.target_table_id,
            ],
            set_={"join_columns": statement.excluded.join_columns},
        )
    )


def _semantic_fk_pair_not_in(pairs: list[tuple[str, str]]) -> Any:
    """Predicate matching semantic FK rows outside ``pairs``.

    The pairs travel as two array parameters unnested server-side, so the
    bind count stays at two however many pairs are declared; a tuple
    ``NOT IN`` binds two parameters per pair and PostgreSQL rejects a
    statement past 65,535 of them. One predicate covers the whole set:
    splitting it into batched deletes would let each batch delete pairs
    another batch protects.
    """
    edge = s.column__semantic_fk
    declared = (
        func.unnest(
            literal(
                [column_id for column_id, _ in pairs], ARRAY(edge.c.column_id.type)
            ),
            literal(
                [attribute_id for _, attribute_id in pairs],
                ARRAY(edge.c.attribute_id.type),
            ),
        )
        .table_valued("column_id", "attribute_id")
        .render_derived("declared_pair")
    )
    return ~exists(
        select(1)
        .select_from(declared)
        .where(
            declared.c.column_id == edge.c.column_id,
            declared.c.attribute_id == edge.c.attribute_id,
        )
    )


def _id_in(column: Any, ids: Iterable[str]) -> Any:
    """``column`` in ``ids``, with the ids as one deduplicated array bind."""
    return column == any_(literal(sorted(set(ids)), ARRAY(column.type)))


def _identity_not_in(table: Table, keep: Iterable[str]) -> Any:
    """Predicate matching rows neither identity of which is in ``keep``.

    A row is kept when the document names its live ``id`` or its
    ``imported_id``; a ``NULL`` ``imported_id`` names nothing, so such a row
    is kept by its live id alone. The keep list travels as a deduplicated
    array parameter per identity, so the bind count stays at two however
    many ids the document declares: a ``NOT IN`` over the list binds one
    parameter per id, twice over for the two identities, and PostgreSQL
    rejects a statement past 65,535 of them. Two ``= ANY`` checks rather
    than one unnested anti-join on ``id OR imported_id``: the ``OR`` join
    condition cannot hash, so that form compares every row against every
    keep id on exactly the large documents this exists for.
    """
    keep_ids = sorted(set(keep))
    return ~_id_in(table.c.id, keep_ids) & (
        table.c.imported_id.is_(None) | ~_id_in(table.c.imported_id, keep_ids)
    )


def _scoped_semantic_deletions(
    document: AutoOntologyModelDocument,
    live_db_ids: list[str],
) -> list[tuple[Table, Any]]:
    """Plan deletion of in-scope semantics the payload does not mention.

    Keep sets are matched against ``imported_id`` **or** the live id, so an
    entity created by an earlier import and unchanged since is recognised
    either way.

    A Term is only deleted when **every** table representing it is inside the
    imported databases — the same all-or-nothing rule the reads use. A term
    shared with a database outside this import is that database's too. The
    same holds for a column attribute linked from a column outside the
    scope (as that column's attribute, or as the target of its semantic
    FK): it is shared, and deleting it would cascade to the outside
    database's links, including a reviewed edge. The attribute itself
    survives, as a shared Term does. Its semantic FKs from in-scope columns
    that this document does not declare are removed, as are its owner links
    from in-scope columns when an outside owner link remains. An owner link
    that is the attribute's only one stays: every semantic FK reader finds
    the target column through it, so removing it would strand the outside
    edge it keeps alive. An attribute a declared semantic FK targets is
    likewise never deleted, even when the document does not declare the
    attribute itself: deleting it would cascade to the declared FK row.

    Deletion only reaches what this scope's export could have contained.
    The exporter emits an attribute only under a Term represented in
    scope and only for an owner column in scope, and drops every FK
    whose attribute it did not emit; it never looks at the anchor
    (``table_id``/``source_column``), so neither does the planner: an
    attribute the export carries is removable wherever its anchor sits.
    An attribute whose Term is represented only outside the scope, or
    whose owners are all outside, is absent from an unchanged export
    without being dropped by anyone; treating that absence as a
    deletion would remove its in-scope FKs (reviewed attribution
    included), its owner links and possibly the attribute itself on a
    round trip. Attributes with no Term link or no owner at all are
    the exception: no export in any scope carries them, so when
    anchored in scope they keep the cleanup behaviour below. An
    attribute linked only to a non-semantic Term is likewise never
    exported, but it is kept: another pipeline owns that Term, and a
    model import is not its cleanup path.

    A visible attribute anchored outside the scope with no outside use
    is deleted whole. Without outside use that anchor cannot name a
    live owner -- it is a stale leftover from a handoff, not ownership,
    even though other readers still treat the anchor as ownership --
    and keeping the row would let the next export of this scope emit
    it again, so the round trip would never converge.
    """
    deletions: list[tuple[Table, Any]] = []

    keep_terms = [term.id for term in document.semantic_layer.terms]
    keep_attrs = [
        attr.id
        for term in document.semantic_layer.terms
        for attr in term.columns_attributes
    ]
    keep_sql_attrs = [
        attr.id
        for key in _YAML_SOURCE_KEYS
        for attr in getattr(document.semantic_layer.sql_attributes, key)
    ]
    keep_analyses = [ca.id for ca in document.semantic_layer.custom_analyses]

    scoped_tables = (
        select(s.catalog_table.c.id)
        .select_from(
            s.catalog_table.join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
        )
        .where(_id_in(s.catalog_schema.c.database_id, live_db_ids))
    )

    for owner_table, link_table, owner_column, keep in (
        (
            s.sql_attribute,
            s.sql_attribute__sql,
            s.sql_attribute__sql.c.attribute_id,
            keep_sql_attrs,
        ),
        (
            s.custom_analysis,
            s.custom_analysis__sql,
            s.custom_analysis__sql.c.analysis_id,
            keep_analyses,
        ),
    ):
        in_scope = (
            select(owner_column)
            .select_from(
                link_table.join(
                    s.sql_query__table,
                    s.sql_query__table.c.sql_query_id == link_table.c.sql_query_id,
                )
            )
            .where(s.sql_query__table.c.table_id.in_(scoped_tables))
            .distinct()
        )
        deletions.append(
            (
                owner_table,
                owner_table.c.id.in_(in_scope) & _identity_not_in(owner_table, keep),
            )
        )

    def attribute_used_outside(link_table: Table) -> Any:
        return (
            select(link_table.c.attribute_id)
            .select_from(
                link_table.join(
                    s.catalog_column,
                    s.catalog_column.c.id == link_table.c.column_id,
                )
            )
            .where(s.catalog_column.c.table_id.notin_(scoped_tables))
            .distinct()
        )

    owned_outside = s.column_attribute.c.id.in_(
        attribute_used_outside(s.column__has_attribute)
    )
    used_outside = owned_outside | s.column_attribute.c.id.in_(
        attribute_used_outside(s.column__semantic_fk)
    )
    # A semantic FK the document declares against an attribute it does not
    # declare is a partial-document reference: a hand-written or older
    # document can carry the pair without its attribute, even though a
    # current export drops FKs whose attribute it did not emit. The FK
    # importer protects those edges. Neither the link deletions nor the
    # attribute deletion below may remove them, the owner link they
    # resolve through, or the attribute itself, whose delete would
    # cascade to the declared FK row.
    declared_fk_attrs = [
        fk.column_attribute_id for fk in document.semantic_layer.semantic_fks
    ]
    # The attributes this scope's export could contain, mirroring
    # _export_terms and assemble_export_document, plus the anchored
    # orphans no export carries. A subquery, evaluated by each planned
    # delete: the only delete that changes owner_in_scope is the
    # owner-link delete, which requires an outside owner, and the
    # attribute delete after it already excludes those attributes.
    attribute_term = s.column_attribute__term
    term_represented_in_scope = exists(
        select(1)
        .select_from(
            attribute_term.join(
                s.table__term, s.table__term.c.term_id == attribute_term.c.term_id
            ).join(s.term, s.term.c.id == attribute_term.c.term_id)
        )
        .where(
            attribute_term.c.attribute_id == s.column_attribute.c.id,
            s.table__term.c.table_id.in_(scoped_tables),
            s.term.c.source == SEMANTIC_SOURCE,
        )
    )
    has_term = exists(
        select(1).where(attribute_term.c.attribute_id == s.column_attribute.c.id)
    )
    owner_in_scope = exists(
        select(1)
        .select_from(
            s.column__has_attribute.join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
        )
        .where(
            s.column__has_attribute.c.attribute_id == s.column_attribute.c.id,
            s.catalog_column.c.table_id.in_(scoped_tables),
        )
    )
    has_owner = exists(
        select(1).where(
            s.column__has_attribute.c.attribute_id == s.column_attribute.c.id
        )
    )
    anchored = s.column_attribute.c.table_id.in_(scoped_tables)
    # Exactly what the exporter emits; the anchor plays no part.
    visible = term_represented_in_scope & owner_in_scope
    # Never exported in any scope: the anchor is the only thing
    # locating it, so only an in-scope anchor makes it this import's
    # to clean up.
    orphan = (
        anchored
        & ~(has_term & has_owner)
        & (term_represented_in_scope | ~has_term)
        & (owner_in_scope | ~has_owner)
    )
    removable = select(s.column_attribute.c.id).where(visible | orphan).distinct()
    omitted = s.column_attribute.c.id.in_(removable) & _identity_not_in(
        s.column_attribute, keep_attrs + declared_fk_attrs
    )

    def omitted_attributes(condition: Any = None) -> Any:
        predicate = omitted if condition is None else omitted & condition
        return select(s.column_attribute.c.id).where(predicate).distinct()

    # An omitted attribute loses its in-scope semantic FKs whether or
    # not outside use keeps it alive: the document dropped it, so a
    # reviewed in-scope edge must not keep ranking as reviewed (for an
    # attribute deleted whole below, the cascade would take them
    # anyway). Its in-scope owner links go only when an outside owner
    # remains to anchor it; otherwise the owner link is what the
    # outside edge resolves its target column through.
    scoped_columns = select(s.catalog_column.c.id).where(
        s.catalog_column.c.table_id.in_(scoped_tables)
    )
    deletions.append(
        (
            s.column__semantic_fk,
            s.column__semantic_fk.c.column_id.in_(scoped_columns)
            & s.column__semantic_fk.c.attribute_id.in_(omitted_attributes()),
        )
    )
    # Protection for a declared FK's omitted target is row-level, not
    # attribute-wide: the declared (column, attribute) pair survives, but
    # every other in-scope FK to that attribute is undeclared and goes,
    # reviewed or not. Identities match on imported_id or live id, as the
    # keep sets above do.
    declared_attr_ids = set(keep_attrs)
    protected_fks = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id not in declared_attr_ids
    ]
    if protected_fks:
        # Resolve declared identities to live ids first, matching on live id
        # or imported_id as _identity_not_in does: export emits live ids, which a
        # coalesce(imported_id, id) match would miss on any row an earlier
        # import created under a foreign id.
        def live_ids(
            table: Table, identities: list[str], scope: Any
        ) -> dict[str, list[tuple[str, str | None]]]:
            found: dict[str, list[tuple[str, str | None]]] = {}
            unique = sorted(set(identities))
            for start in range(0, len(unique), session.IN_QUERY_BATCH):
                batch = unique[start : start + session.IN_QUERY_BATCH]
                for row in store().query_read(
                    select(table.c.id, table.c.imported_id).where(
                        scope,
                        table.c.id.in_(batch) | table.c.imported_id.in_(batch),
                    )
                ):
                    for identity in (row["id"], row["imported_id"]):
                        if identity in batch:
                            found.setdefault(identity, []).append(
                                (row["id"], row["imported_id"])
                            )
            return found

        live_columns = live_ids(
            s.catalog_column,
            [fk.column_id for fk in protected_fks],
            s.catalog_column.c.id.in_(scoped_columns),
        )
        live_attrs = live_ids(
            s.column_attribute,
            [fk.column_attribute_id for fk in protected_fks],
            s.column_attribute.c.id.in_(removable),
        )
        # Deduplicated: one live row can match a declared identity by both
        # its id and its imported_id, and a pair can be declared twice. A
        # resolved attribute the document declares by either identity is
        # not an omitted target at all, whichever identity the FK named it
        # by, so its other FKs are not this deletion's to replace.
        declared_pairs = sorted(
            {
                (column_id, attribute_id)
                for fk in protected_fks
                for column_id, _ in live_columns.get(fk.column_id, [])
                for attribute_id, imported_id in live_attrs.get(
                    fk.column_attribute_id, []
                )
                if attribute_id not in declared_attr_ids
                and imported_id not in declared_attr_ids
            }
        )
        protected_attr_ids = sorted(
            {attribute_id for _, attribute_id in declared_pairs}
        )
        if protected_attr_ids:
            deletions.append(
                (
                    s.column__semantic_fk,
                    s.column__semantic_fk.c.column_id.in_(scoped_columns)
                    # Only an attribute this scope's export could contain
                    # is this import's to replace FKs against; a target it
                    # could not carry keeps its pairs whether or not one
                    # of them is declared by hand.
                    & s.column__semantic_fk.c.attribute_id.in_(removable)
                    & _id_in(s.column__semantic_fk.c.attribute_id, protected_attr_ids)
                    & _semantic_fk_pair_not_in(declared_pairs),
                )
            )
    deletions.append(
        (
            s.column__has_attribute,
            s.column__has_attribute.c.column_id.in_(scoped_columns)
            & s.column__has_attribute.c.attribute_id.in_(
                omitted_attributes(owned_outside)
            ),
        )
    )

    deletions.append((s.column_attribute, omitted & ~used_outside))

    # Only terms whose every representing table is inside this import.
    outside = (
        select(s.table__term.c.term_id)
        .where(s.table__term.c.table_id.notin_(scoped_tables))
        .distinct()
    )
    inside = (
        select(s.table__term.c.term_id)
        .where(s.table__term.c.table_id.in_(scoped_tables))
        .distinct()
    )
    deletions.append(
        (
            s.term,
            s.term.c.id.in_(inside)
            & s.term.c.id.notin_(outside)
            & (s.term.c.source == SEMANTIC_SOURCE)
            & _identity_not_in(s.term, keep_terms),
        )
    )
    return deletions


def _mark_repair_pending(
    attribute_ids: list[str],
    embed_buffer: ImportEmbedBuffer | None,
    *,
    caused: bool,
) -> None:
    """Set the repair marker on owned attributes, recording provenance.

    The standalone marker writer (anchor moves and matched updates set
    it atomically with their own write). ``caused`` says this import's own document or
    deletion step created the handoff, as opposed to backlog it merely
    retries; provenance is recorded here, at the write, never inferred
    later from which bucket an id landed in. An attribute left with no
    owner is not marked: there is no placement left to repair.
    """
    if not attribute_ids:
        return
    owned = exists(
        select(1).where(
            s.column__has_attribute.c.attribute_id == s.column_attribute.c.id
        )
    )
    batch_size = max(1, session.IN_QUERY_BATCH)
    for start in range(0, len(attribute_ids), batch_size):
        marked = store().query_write(
            update(s.column_attribute)
            .where(
                _id_in(
                    s.column_attribute.c.id,
                    attribute_ids[start : start + batch_size],
                ),
                owned,
            )
            .values(embedding_repair_pending=True)
            .returning(s.column_attribute.c.id)
        )
        if caused and embed_buffer is not None:
            embed_buffer.repair_caused_ids.update(row["id"] for row in marked)


def _delete_scoped_semantics_not_in_payload(
    document: AutoOntologyModelDocument,
    live_db_ids: list[str],
    embed_buffer: ImportEmbedBuffer | None = None,
) -> None:
    """Apply the same replacement plan that preflight checked, in one transaction.

    An attribute that loses its in-scope owner links to an outside owner
    is marked ``embedding_repair_pending`` in this transaction so its
    vectors follow the links it has left. Settling the handoff is not
    this function's job: the anchor transfer runs in
    :func:`_settle_anchors` after the document's own writes, so
    a retry can never take a merge key the document is about to create,
    and queueing the repair runs in :func:`_queue_pending_repairs`, the
    one place that queues pending attributes. The marker means the
    handoff is not settled -- anchor still stale, or replacement rows
    not yet written -- and clears only when both are done.
    """
    lost_in_scope_owner: list[str] = []
    for table, predicate in _scoped_semantic_deletions(document, live_db_ids):
        if table is s.column__has_attribute:
            lost_in_scope_owner = [
                row["attribute_id"]
                for row in store().query_read(
                    select(table.c.attribute_id).where(predicate).distinct()
                )
            ]
        store().query_write(table.delete().where(predicate))
    if not lost_in_scope_owner:
        return
    # This import removed the links, so the handoff is its own repair,
    # not backlog, even when the marker was already set.
    _mark_repair_pending(lost_in_scope_owner, embed_buffer, caused=True)
    mark_column_reviews_of_attributes(lost_in_scope_owner)


def _merge_key_taken(
    attribute_id: str,
    name: str | None,
    term_name: str | None,
    source: str | None,
    source_column: str | None,
    table_id: str | None,
) -> bool:
    """Whether another attribute already holds this merge key."""
    return bool(
        store().query_read(
            select(s.column_attribute.c.id).where(
                s.column_attribute.c.id != attribute_id,
                s.column_attribute.c.name == name,
                s.column_attribute.c.term_name == term_name,
                s.column_attribute.c.source == source,
                s.column_attribute.c.source_column == source_column,
                s.column_attribute.c.table_id == table_id,
            )
        )
    )


def _settle_anchors(
    preferred_columns: dict[str, list[str]],
    deferred: dict[str, str],
    conflicts: list[dict[str, Any]] | None,
    embed_buffer: ImportEmbedBuffer | None = None,
) -> None:
    """Move stale anchors onto a surviving owner, collision-aware.

    The one place a refused or retried anchor move is written. Runs after
    the document's writes, against the transaction's final merge keys: a
    retry examined against stored rows alone could take the key a new
    attribute in the same document needs, and the import would roll back
    on the unique constraint every time it is repeated. Candidates are
    owned attributes whose anchor is stale and that are either pending
    repair or had their document move deferred by
    ``_update_matched_attributes`` because the destination key was taken
    when the matched writer ran; deferred moves go first, since the
    document wins over a stale retry, and a destination another matched
    row vacated later in the same import settles here with no conflict.
    Owners are re-read now, so they are exactly the links the import
    keeps, with the document's declared live columns first. A move that
    lands gains or keeps the repair marker too: it settles the anchor
    but writes no vectors, and the marker means the handoff is not
    settled until they publish. A move whose every destination is
    occupied keeps the stale anchor, gains or keeps the repair marker
    so a later replacing import reattempts, and a
    deferred document move is reported as a conflict. Candidates are
    settled one at a time in this transaction, so retries also resolve
    against each other's moves, and the stored row is re-read here so a
    Term rename in this import is already reflected in the merge key.
    Two pending attributes swapping keys cannot settle row by row
    without a temporary key; both keep their marker and conflict until
    one key frees up.
    """
    owned = exists(
        select(1).where(
            s.column__has_attribute.c.attribute_id == s.column_attribute.c.id
        )
    )
    anchor_settled = _anchor_settled()
    pending = [
        row["id"]
        for row in store().query_read(
            select(s.column_attribute.c.id)
            .where(
                s.column_attribute.c.embedding_repair_pending.is_(True),
                owned,
                ~anchor_settled,
            )
            .order_by(s.column_attribute.c.id)
        )
    ]
    candidates = sorted(deferred, key=lambda live_id: live_id) + [
        live_id for live_id in pending if live_id not in deferred
    ]
    moved: list[str] = []
    for attribute_id in candidates:
        owners = store().query_read(
            select(
                s.catalog_column.c.id,
                s.catalog_column.c.name,
                s.catalog_column.c.table_id,
            )
            .select_from(
                s.column__has_attribute.join(
                    s.catalog_column,
                    s.catalog_column.c.id == s.column__has_attribute.c.column_id,
                )
            )
            .where(s.column__has_attribute.c.attribute_id == attribute_id)
            .order_by(s.catalog_column.c.id)
        )
        stored = store().query_read(
            select(
                s.column_attribute.c.name,
                s.column_attribute.c.term_name,
                s.column_attribute.c.source,
                s.column_attribute.c.source_column,
                s.column_attribute.c.table_id,
                s.column_attribute.c.embedding_repair_pending,
            ).where(s.column_attribute.c.id == attribute_id)
        )
        if not owners or not stored:
            continue
        preferred = preferred_columns.get(attribute_id, [])
        owners.sort(
            key=lambda owner: (
                preferred.index(owner["id"])
                if owner["id"] in preferred
                else len(preferred),
                owner["id"],
            )
        )
        # Moving the anchor onto a column that already owns an attribute
        # with the same merge key would fail the whole import on the
        # unique constraint, so take the first remaining owner that does
        # not collide; if every one does, keep the stale anchor and let
        # a repeat import reattempt once the collision clears.
        for owner in owners:
            if _merge_key_taken(
                attribute_id,
                stored[0]["name"],
                stored[0]["term_name"],
                stored[0]["source"],
                owner["name"],
                owner["table_id"],
            ):
                continue
            if (
                owner["name"] != stored[0]["source_column"]
                or owner["table_id"] != stored[0]["table_id"]
            ):
                store().query_write(
                    update(s.column_attribute)
                    .where(s.column_attribute.c.id == attribute_id)
                    .values(
                        source_column=owner["name"],
                        table_id=owner["table_id"],
                        # The move settles the anchor but writes no
                        # vectors; the handoff is not settled until
                        # they publish, so the marker stays (or
                        # becomes) set.
                        embedding_repair_pending=True,
                    )
                )
                moved.append(attribute_id)
                if attribute_id in deferred and embed_buffer is not None:
                    embed_buffer.repair_caused_ids.add(attribute_id)
            break
        else:
            if not stored[0]["embedding_repair_pending"]:
                _mark_repair_pending(
                    [attribute_id],
                    embed_buffer,
                    caused=attribute_id in deferred,
                )
            elif attribute_id in deferred and embed_buffer is not None:
                embed_buffer.repair_caused_ids.add(attribute_id)
            if attribute_id in deferred:
                _conflict(
                    conflicts,
                    "column_attribute",
                    attribute_id,
                    deferred[attribute_id],
                    "source_column",
                    f"{stored[0]['source_column']}@{stored[0]['table_id']}",
                    f"{owners[0]['name']}@{owners[0]['table_id']}" if owners else None,
                    "merge key in use",
                )
    if moved:
        mark_column_reviews_of_attributes(moved)


def _conflict(
    conflicts: list[dict[str, Any]] | None,
    entity: str,
    live_id: str,
    yaml_id: str,
    field: str,
    kept: Any,
    document_value: Any,
    reason: str,
) -> None:
    if conflicts is not None:
        conflicts.append(
            {
                "entity": entity,
                "id": live_id,
                "yaml_id": yaml_id,
                "field": field,
                "kept": kept,
                "document": document_value,
                "reason": reason,
            }
        )


def _update_matched_terms(
    terms: list,
    matched: dict[str, str],
    conflicts: list[dict[str, Any]] | None,
    embed_buffer: ImportEmbedBuffer | None,
    renamed_terms: set[str] | None = None,
) -> set[str]:
    """Give matched Terms the document's name and description (``replace``).

    A certified field keeps its stored value and is reported in *conflicts*,
    so a document cannot silently overwrite a person's certification. A rename
    to a name another Term already uses is reported too, rather than failing
    the whole import on the unique constraint. Returns the live ids changed.
    """
    # Here, not at module level: dal.terms imports from dal modules this one
    # is imported by.
    from auto_ontology.dal.terms import (
        update_term,
    )

    if not matched:
        return set()
    stored = {
        row["id"]: row
        for row in store().query_read(
            select(
                s.term.c.id,
                s.term.c.name,
                s.term.c.description,
                s.term.c.name_certified,
                s.term.c.description_certified,
            ).where(s.term.c.id.in_(list(matched.values())))
        )
    }
    changed: set[str] = set()
    new_text: dict[str, tuple[str, str]] = {}
    for term in terms:
        live_id = matched.get(term.id)
        row = stored.get(live_id) if live_id else None
        if row is None:
            continue
        changes: dict[str, Any] = {}
        if (term.name or "") != (row["name"] or ""):
            name_in_use = False
            if not row["name_certified"]:
                name_in_use = bool(
                    store().query_read(
                        select(s.term.c.id).where(
                            s.term.c.name == term.name,
                            s.term.c.source == SEMANTIC_SOURCE,
                            s.term.c.id != live_id,
                        )
                    )
                )
            effective_name = _effective_term_name(
                row["name"],
                term.name,
                replace=True,
                name_certified=row["name_certified"],
                name_in_use=name_in_use,
            )
            if effective_name == term.name:
                changes["name"] = effective_name
            else:
                _conflict(
                    conflicts,
                    "term",
                    live_id,
                    term.id,
                    "name",
                    row["name"],
                    term.name,
                    "certified" if row["name_certified"] else "name in use",
                )
        if (term.description or "") != (row["description"] or ""):
            if row["description_certified"]:
                _conflict(
                    conflicts,
                    "term",
                    live_id,
                    term.id,
                    "description",
                    row["description"],
                    term.description,
                    "certified",
                )
            else:
                changes["description"] = term.description
        if not changes:
            continue
        # update_term also rewrites the denormalised term_name on the Term's
        # ColumnAttributes, which a rename must keep in step.
        update_term(live_id, **changes)
        changed.add(live_id)
        if "name" in changes and renamed_terms is not None:
            renamed_terms.add(live_id)
        new_text[live_id] = (
            changes.get("name", row["name"]),
            changes.get("description", row["description"]) or "",
        )

    if embed_buffer is not None:
        embed_buffer.replaced_semantic_ids.update(new_text)
    return changed


#: ColumnAttribute fields that copy the document's structure rather than a
#: person's wording, so certification does not protect them.
_ATTRIBUTE_STRUCTURE = ("term_name", "source_column", "table_id")


def _update_matched_attributes(
    matched: dict[str, tuple[str, dict[str, Any]]],
    context: dict[str, dict[str, Any]],
    conflicts: list[dict[str, Any]] | None,
    embed_buffer: ImportEmbedBuffer | None,
    renamed_terms: set[str] | None = None,
    *,
    declared_columns: dict[str, list[str]] | None = None,
    declared_sources: dict[str, set[tuple[str, str]]] | None = None,
    scope_columns: set[str] | None = None,
    deferred_anchors: dict[str, str] | None = None,
) -> set[str]:
    """Give matched ColumnAttributes the document's values (``replace``).

    ``name`` and ``description`` keep their stored values when the attribute
    is certified, reported in *conflicts*. The denormalised ``term_name``,
    ``source_column`` and ``table_id`` follow the document when their copied
    link is no longer kept. A shared attribute keeps its stored source while
    that column remains linked, including when it is outside a scoped import.
    Of the columns the document describes (*scope_columns*), it loses the links
    the document no longer declares; links to other columns stay. A removed or restored
    link counts as a change and re-embeds, so each database's vector follows
    the links. Returns the live ids changed.
    """
    if not matched:
        return set()
    stored = {
        row["id"]: row
        for row in store().query_read(
            select(
                s.column_attribute.c.id,
                s.column_attribute.c.name,
                s.column_attribute.c.description,
                s.column_attribute.c.certified,
                s.column_attribute.c.source,
                s.column_attribute.c.embedding_repair_pending,
                *(s.column_attribute.c[f] for f in _ATTRIBUTE_STRUCTURE),
            ).where(s.column_attribute.c.id.in_([live for live, _ in matched.values()]))
        )
    }
    stored_links: dict[str, set[str]] = {}
    stored_link_sources: dict[str, dict[str, tuple[str, str]]] = {}
    for link in store().query_read(
        select(
            s.column__has_attribute.c.attribute_id,
            s.column__has_attribute.c.column_id,
            s.catalog_column.c.name.label("source_column"),
            s.catalog_column.c.table_id,
        )
        .select_from(
            s.column__has_attribute.join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
        )
        .where(
            s.column__has_attribute.c.attribute_id.in_(
                [live for live, _ in matched.values()]
            )
        )
    ):
        stored_links.setdefault(link["attribute_id"], set()).add(link["column_id"])
        stored_link_sources.setdefault(link["attribute_id"], {})[link["column_id"]] = (
            link["source_column"],
            link["table_id"],
        )
    changed: set[str] = set()
    for yaml_id, (live_id, props) in matched.items():
        row = stored.get(live_id)
        if row is None:
            continue
        changes: dict[str, Any] = {}
        for field in ("name", "description"):
            value = props.get(field)
            if (value or "") == (row[field] or ""):
                continue
            if row["certified"]:
                _conflict(
                    conflicts,
                    "column_attribute",
                    live_id,
                    yaml_id,
                    field,
                    row[field],
                    value,
                    "certified",
                )
                continue
            changes[field] = value
        declared = set((declared_columns or {}).get(yaml_id) or ())
        linked = stored_links.get(live_id, set())
        obsolete = (linked & (scope_columns or set())) - declared if declared else set()
        stored_source = (row["source_column"] or "", row["table_id"] or "")
        source_still_linked = stored_source in (
            (declared_sources or {}).get(yaml_id, set())
        ) or any(
            source == stored_source and column_id not in obsolete
            for column_id, source in stored_link_sources.get(live_id, {}).items()
        )
        for field in _ATTRIBUTE_STRUCTURE:
            if source_still_linked and field in ("source_column", "table_id"):
                continue
            if (props.get(field) or "") != (row[field] or ""):
                changes[field] = props.get(field)
        restored = declared - linked
        # Renaming the Term already rewrote term_name here, so nothing above
        # differs, but the vector still embeds the old name.
        term_renamed = context[yaml_id]["live_term_id"] in (renamed_terms or set())
        deferred = False
        mark_repair = False
        if "source_column" in changes or "table_id" in changes:
            # A document anchor move onto a taken merge key must not abort
            # the import on the unique constraint -- an unchanged export
            # declares a pending attribute on its surviving column while
            # another attribute occupies that key. Defer only the anchor
            # fields to _settle_anchors, which retries after every write
            # (a destination vacated later in this import still settles);
            # the document's other updates apply now, and the attribute
            # still counts as changed so its rows rebuild from committed
            # state either way.
            final = {**row, **changes}
            # Only a handoff that already exists defers: the anchor was
            # stale before this import, or the marker is set. A fresh
            # document move from a settled anchor onto a taken key keeps
            # the old behaviour and is rejected whole, rather than
            # committing half-applied with a marker no reimport can clear.
            anchor_stale = stored_source not in set(
                stored_link_sources.get(live_id, {}).values()
            )
            if (row["embedding_repair_pending"] or anchor_stale) and _merge_key_taken(
                live_id,
                final["name"],
                final["term_name"],
                final["source"],
                final["source_column"],
                final["table_id"],
            ):
                changes.pop("source_column", None)
                changes.pop("table_id", None)
                # The remaining write lands at the old anchor: a rename
                # whose new key is taken there would still abort, so it
                # waits for a later import too, reported now.
                if ("name" in changes or "term_name" in changes) and _merge_key_taken(
                    live_id,
                    final["name"],
                    final["term_name"],
                    final["source"],
                    row["source_column"],
                    row["table_id"],
                ):
                    for field in ("name", "term_name"):
                        if field in changes:
                            _conflict(
                                conflicts,
                                "column_attribute",
                                live_id,
                                yaml_id,
                                field,
                                row[field],
                                changes.pop(field),
                                "merge key in use",
                            )
                deferred = True
                if deferred_anchors is not None:
                    deferred_anchors[live_id] = yaml_id
            elif row["embedding_repair_pending"] or anchor_stale:
                # The move lands now and settles the anchor, but no
                # vectors are written yet: the handoff is not settled
                # until they publish, so the marker gains or keeps
                # being set. Not part of ``changes``, which other
                # code reads as the document's updates. A fresh move
                # from a settled anchor is not marked; that is the
                # general presence-not-freshness limit, not a handoff.
                mark_repair = True
        if (
            not changes
            and not deferred
            and not term_renamed
            and not obsolete
            and not restored
        ):
            continue
        if changes:
            values = (
                {**changes, "embedding_repair_pending": True}
                if mark_repair
                else changes
            )
            store().query_write(
                update(s.column_attribute)
                .where(s.column_attribute.c.id == live_id)
                .values(**values)
            )
        # A moved attribute keeps only its declared links: the import links
        # those afterwards, and inserting alone would leave the old ones standing.
        if obsolete:
            store().query_write(
                s.column__has_attribute.delete().where(
                    s.column__has_attribute.c.attribute_id == live_id,
                    s.column__has_attribute.c.column_id.in_(sorted(obsolete)),
                )
            )
        if "term_name" in changes:
            store().query_write(
                s.column_attribute__term.delete().where(
                    s.column_attribute__term.c.attribute_id == live_id
                )
            )
        changed.add(live_id)
        if embed_buffer is not None:
            embed_buffer.replaced_semantic_ids.add(live_id)
            if mark_repair:
                embed_buffer.repair_caused_ids.add(live_id)
    return changed


def _queue_pending_repairs(embed_buffer: ImportEmbedBuffer) -> None:
    """Queue every pending handoff that still has an owner for repair.

    The one place pending repairs are queued, called by every replacing
    import that embeds, after its writes -- the settle step and Term
    dependents included, so every write that can set the marker has
    happened. The marker is the only bound: whether the document
    declares the attribute, names it in a semantic FK, or omits it,
    and whichever database owns it -- including an attribute whose
    document anchor move was refused for a taken merge key -- the
    import rebuilds its vectors from committed state, so backfill
    alone never keeps stale-but-present vectors or obsolete
    placements. The marker also chooses the publication protocol: a
    marked id this import itself changed or caused moves out of the
    replaced set into the own-repair bucket, so it publishes write-before-prune
    like the backlog instead of delete-by-id, but apart from the
    backlog so neither group can sink the other. A marked id this
    import created stays with its created rows, which are already
    current. The plain boolean marker relies on the import advisory
    lock covering the transaction and the flush; if publishing ever
    moves outside that lock, the marker needs a generation so a
    superseded publisher cannot clear a newer handoff.
    """
    owned = exists(
        select(1).where(
            s.column__has_attribute.c.attribute_id == s.column_attribute.c.id
        )
    )
    pending = {
        row["id"]
        for row in store().query_read(
            select(s.column_attribute.c.id).where(
                s.column_attribute.c.embedding_repair_pending.is_(True),
                owned,
            )
        )
    }
    created = {row["metadata"].get("id") for row in embed_buffer.semantic_rows}
    own = pending & (
        embed_buffer.replaced_semantic_ids | embed_buffer.repair_caused_ids
    )
    embed_buffer.replaced_semantic_ids -= own
    embed_buffer.own_repair_semantic_ids.update(own - created)
    embed_buffer.repair_semantic_ids.update(pending - own - created)


def _mark_term_dependents(
    term_ids: set[str],
    embed_buffer: ImportEmbedBuffer | None,
    links: tuple[Any, ...] = (s.column_attribute__term, s.sql_attribute__term),
) -> None:
    """Mark for re-embedding the attributes linked to *term_ids* through *links*.

    A rename reaches both kinds: ``update_term`` rewrites ``term_name`` on all
    of the Term's ColumnAttributes, including those a database-scoped document
    leaves out, and its SqlAttributes embed the name through their link. A
    move between databases reaches only SqlAttributes, which are placed by
    their Terms' databases. Rows this import created are already current.
    """
    if embed_buffer is None or not term_ids:
        return
    created_now = {row["metadata"].get("id") for row in embed_buffer.semantic_rows}
    for link in links:
        for row in store().query_read(
            select(link.c.attribute_id).where(link.c.term_id.in_(sorted(term_ids)))
        ):
            if row["attribute_id"] not in created_now:
                embed_buffer.replaced_semantic_ids.add(row["attribute_id"])


def _queue_replacement_rows(embed_buffer: ImportEmbedBuffer) -> None:
    """Build the replaced and pending entities' vectors from committed state.

    The flush deletes a replaced id's vectors in every database and
    prunes a pending id's superseded placements, so each entity gets a
    row for every database it belongs to now (see
    :func:`_committed_semantic_rows`). An id nothing could be built
    for keeps its vectors and drops out of its set.
    """
    ids = sorted(embed_buffer.replaced_semantic_ids)
    if ids:
        rows, built = _committed_semantic_rows(ids)
        embed_buffer.semantic_rows.extend(rows)
        embed_buffer.replaced_semantic_ids.intersection_update(built)
    for id_set, row_list in (
        (embed_buffer.own_repair_semantic_ids, embed_buffer.own_repair_rows),
        (embed_buffer.repair_semantic_ids, embed_buffer.repair_rows),
    ):
        repair_ids = sorted(id_set)
        if repair_ids:
            rows, built = _committed_semantic_rows(repair_ids)
            row_list.extend(rows)
            id_set.intersection_update(built)


def _queue_backfill_ids(
    embed_buffer: ImportEmbedBuffer,
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
) -> None:
    """Record the matched entities this import neither created nor replaced.

    The embed runs after the import commits, so when it fails the new rows are
    stored without vectors, and a retry matches them and would embed nothing
    (#970). Only ids are recorded here. The flush asks the store which of
    their ``(id, database)`` placements are missing and builds rows for those
    alone (:func:`fetch_semantic_placements`, :func:`build_semantic_rows`), so
    a re-import with every vector in place reads no more than that.

    Scope, on purpose:

    - Only replacing imports get here, so a failed embed from an additive
      import is repaired by the next replacing one.
    - The check is presence, not freshness: a vector built by an older
      embedding model, or from older text, counts as present.
    - Rows come from committed state, so a document scoped to database A also
      repairs the same entity's missing placement in database B. Matched
      tables are recorded for the data collection the same way.
    - Replaced and pending ids are left out because they need nothing
      from here: :func:`_queue_replacement_rows` has built them a row
      for every database they belong to, and the flush publishes them
      whole.
    """
    yaml_ids = [
        *(term.id for term in document.semantic_layer.terms),
        *(
            attr.id
            for term in document.semantic_layer.terms
            for attr in term.columns_attributes
        ),
        *(
            attr.id
            for key in _YAML_SOURCE_KEYS
            for attr in getattr(document.semantic_layer.sql_attributes, key)
        ),
    ]
    queued = {row["metadata"].get("id") for row in embed_buffer.semantic_rows}
    ids = sorted(
        {id_map[yaml_id] for yaml_id in yaml_ids if yaml_id in id_map}
        - queued
        - embed_buffer.replaced_semantic_ids
        - embed_buffer.own_repair_semantic_ids
        - embed_buffer.repair_semantic_ids
    )
    embed_buffer.backfill_semantic_ids = ids
    embed_buffer.matched_table_ids = list(dict.fromkeys(embed_buffer.matched_table_ids))


def fetch_semantic_placements(ids: list[str]) -> set[tuple[str, str]]:
    """The ``(id, database)`` placements the semantic rows for *ids* would have.

    The same placements :func:`build_semantic_rows` gives them, read without
    the text, so the flush can find the missing ones before building any rows.
    A placement with no database is ``""``.
    """
    placements: set[tuple[str, str]] = set()
    for start in range(0, len(ids), _ID_BATCH):
        batch = ids[start : start + _ID_BATCH]
        terms = [
            row["id"]
            for row in store().query_read(
                select(s.term.c.id).where(s.term.c.id.in_(batch))
            )
        ]
        term_places = _term_database_names(terms)
        for term_id in terms:
            for name in term_places.get(term_id) or [""]:
                placements.add((term_id, name))

        attribute, column, table = (
            s.column_attribute,
            s.catalog_column,
            s.catalog_table,
        )
        attributes: set[str] = set()
        for row in store().query_read(
            select(attribute.c.id, s.catalog_database.c.name.label("database_name"))
            .distinct()
            .select_from(
                attribute.join(
                    s.column__has_attribute,
                    s.column__has_attribute.c.attribute_id == attribute.c.id,
                )
                .join(column, column.c.id == s.column__has_attribute.c.column_id)
                .join(table, table.c.id == column.c.table_id)
                .join(s.catalog_schema, s.catalog_schema.c.id == table.c.schema_id)
                .join(
                    s.catalog_database,
                    s.catalog_database.c.id == s.catalog_schema.c.database_id,
                )
            )
            .where(attribute.c.id.in_(batch))
        ):
            attributes.add(row["id"])
            placements.add((row["id"], row["database_name"] or ""))

        remaining = [i for i in batch if i not in attributes and i not in terms]
        sql_terms: dict[str, list[str]] = {}
        for row in store().query_read(
            select(
                s.sql_attribute__term.c.attribute_id, s.sql_attribute__term.c.term_id
            ).where(s.sql_attribute__term.c.attribute_id.in_(remaining))
        ):
            sql_terms.setdefault(row["attribute_id"], []).append(row["term_id"])
        sql_places = _term_database_names(
            sorted({t for ts in sql_terms.values() for t in ts})
        )
        for attr_id, term_ids in sql_terms.items():
            names = {p for t in term_ids for p in sql_places.get(t, [])}
            for name in names or {""}:
                placements.add((attr_id, name))
    return placements


def build_semantic_rows(ids: list[str]) -> list[dict[str, Any]]:
    """Semantic rows for *ids*, built from what is committed now."""
    return _committed_semantic_rows(ids)[0]


def fetch_catalog_placements(table_ids: list[str]) -> dict[tuple[str, str], str]:
    """The ``(id, database)`` placement of each table and its columns, to its table.

    The database is the one the catalog stores, not a name a document gave.
    """
    placements: dict[tuple[str, str], str] = {}
    table, column = s.catalog_table, s.catalog_column
    for start in range(0, len(table_ids), _ID_BATCH):
        batch = table_ids[start : start + _ID_BATCH]
        for row in store().query_read(
            select(
                table.c.id.label("table_id"),
                column.c.id.label("column_id"),
                s.catalog_database.c.name.label("database_name"),
            )
            .select_from(
                table.join(s.catalog_schema, s.catalog_schema.c.id == table.c.schema_id)
                .join(
                    s.catalog_database,
                    s.catalog_database.c.id == s.catalog_schema.c.database_id,
                )
                .outerjoin(column, column.c.table_id == table.c.id)
            )
            .where(table.c.id.in_(batch))
        ):
            name = row["database_name"] or ""
            placements[(row["table_id"], name)] = row["table_id"]
            if row["column_id"] is not None:
                placements[(row["column_id"], name)] = row["table_id"]
    return placements


def build_catalog_rows(table_ids: list[str]) -> list[dict[str, Any]]:
    """Data-collection rows for *table_ids* and their columns, from the catalog.

    Each row is labelled with the database the catalog stores it under.
    """
    rows: list[dict[str, Any]] = []
    for start in range(0, len(table_ids), _ID_BATCH):
        tables_df, columns_df, _ = fetch_tables_and_columns_by_node_ids(
            table_ids[start : start + _ID_BATCH]
        )

        def in_database(frame: Any, name: str) -> Any:
            if frame.empty:
                return frame
            return frame[frame["database_name"] == name]

        names = {
            name
            for frame in (tables_df, columns_df)
            if not frame.empty
            for name in frame["database_name"]
        }
        for database_name in sorted(names):
            built = CatalogEmbeddingRowsOp(database_name=database_name).process(
                (
                    in_database(tables_df, database_name),
                    in_database(columns_df, database_name),
                )
            )
            rows.extend(built.to_dict(orient="records"))
    return rows


#: Ids per read: each one is a bind parameter, and Postgres takes 65,535.
_ID_BATCH = 5000


def _committed_semantic_rows(
    ids: list[str],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Semantic rows for *ids* built from committed rows, and the ids built.

    Read :data:`_ID_BATCH` ids at a time; see :func:`_committed_semantic_batch`.
    """
    rows: list[dict[str, Any]] = []
    built: set[str] = set()
    for start in range(0, len(ids), _ID_BATCH):
        batch_rows, batch_built = _committed_semantic_batch(
            ids[start : start + _ID_BATCH]
        )
        rows.extend(batch_rows)
        built |= batch_built
    return rows, built


def _committed_semantic_batch(
    ids: list[str],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Semantic rows for one batch of *ids*, and the ids built.

    Each entity gets a row for every database it belongs to now: a Term for
    each database it represents a table in, a ColumnAttribute for each database
    it has a column in, and a SqlAttribute for its Terms' databases. Reading
    committed rows rather than the document keeps representation moves,
    rejected renames, and links outside a scoped document in step.
    """
    rows: list[dict[str, Any]] = []
    built: set[str] = set()

    terms = store().query_read(
        select(s.term.c.id, s.term.c.name, s.term.c.description).where(
            s.term.c.id.in_(ids)
        )
    )
    term_places = _term_database_names([t["id"] for t in terms])
    for term in terms:
        for database_name in term_places.get(term["id"]) or [""]:
            new = build_term_semantic_rows(
                database_name=database_name,
                live_id=term["id"],
                name=term["name"],
                description=term["description"] or "",
            )
            rows.extend(new)
            if new:
                built.add(term["id"])

    # One row per database an attribute has a column in, from its own source
    # column where that database holds it.
    attribute, column, table = s.column_attribute, s.catalog_column, s.catalog_table
    contexts = store().query_read(
        select(
            attribute.c.id,
            attribute.c.name,
            attribute.c.description,
            attribute.c.term_name,
            attribute.c.source_column,
            attribute.c.table_id.label("own_table_id"),
            column.c.id.label("column_id"),
            column.c.name.label("column_name"),
            column.c.description.label("column_description"),
            column.c.sample_values,
            column.c.is_unique,
            table.c.id.label("table_id"),
            table.c.name.label("table_name"),
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_database.c.name.label("database_name"),
        )
        .select_from(
            attribute.join(
                s.column__has_attribute,
                s.column__has_attribute.c.attribute_id == attribute.c.id,
            )
            .join(column, column.c.id == s.column__has_attribute.c.column_id)
            .join(table, table.c.id == column.c.table_id)
            .join(s.catalog_schema, s.catalog_schema.c.id == table.c.schema_id)
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(attribute.c.id.in_(ids))
    )
    contexts.sort(
        key=lambda c: (
            c["id"],
            c["database_name"],
            (c["table_id"], c["column_name"])
            != (c["own_table_id"], c["source_column"]),
            c["column_id"],
        )
    )
    placed: set[tuple[str, str]] = set()
    for ctx in contexts:
        if (ctx["id"], ctx["database_name"]) in placed:
            continue
        placed.add((ctx["id"], ctx["database_name"]))
        new = build_column_attribute_semantic_rows(
            database_name=ctx["database_name"],
            live_id=ctx["id"],
            name=ctx["name"],
            description=ctx["description"] or "",
            column_description=ctx["column_description"] or "",
            term_name=ctx["term_name"],
            source_column=ctx["column_name"],
            table_id=ctx["table_id"],
            table_name=ctx["table_name"],
            is_unique=bool(ctx["is_unique"]),
            sample_values=ctx["sample_values"],
            schema_name=ctx["schema_name"],
        )
        rows.extend(new)
        if new:
            built.add(ctx["id"])

    remaining = [i for i in ids if i not in built]
    sql_terms: dict[str, list[str]] = {}
    for row in store().query_read(
        select(
            s.sql_attribute__term.c.attribute_id, s.sql_attribute__term.c.term_id
        ).where(s.sql_attribute__term.c.attribute_id.in_(remaining))
    ):
        sql_terms.setdefault(row["attribute_id"], []).append(row["term_id"])
    sql_places = _term_database_names(
        sorted({t for ts in sql_terms.values() for t in ts})
    )
    sql_docs = fetch_sql_attribute_docs_by_id(sorted(sql_terms))
    for attr_id, term_ids in sql_terms.items():
        docs = sql_docs.get(attr_id)
        if not docs:
            continue
        places = list(dict.fromkeys(p for t in term_ids for p in sql_places.get(t, [])))
        for database_name in places or [None]:
            new = build_sql_attribute_rows_from_docs(docs, database_name)
            rows.extend(new)
            if new:
                built.add(attr_id)

    return rows, built


def _import_terms(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    *,
    replace: bool = False,
    updated: dict[str, int] | None = None,
    conflicts: list[dict[str, Any]] | None = None,
    renamed_terms: set[str] | None = None,
) -> None:
    terms = document.semantic_layer.terms
    term_results = _resolve_entities_batch(
        s.term,
        [
            (
                term.id,
                {
                    "name": term.name,
                    "description": term.description,
                    "source": SEMANTIC_SOURCE,
                    "generation_status": term.generation_status,
                    "generation_note": term.generation_note,
                },
            )
            for term in terms
        ],
    )

    matched = {
        term.id: term_results[term.id][0]
        for term in terms
        if not term_results[term.id][1]
    }
    changed = (
        _update_matched_terms(terms, matched, conflicts, embed_buffer, renamed_terms)
        if replace
        else set()
    )

    # Under replace, a representation change is an update. A Term has a vector
    # in each database it represents a table in, so one that moves between
    # databases is re-embedded, with the SqlAttributes placed by it.
    matched_ids = [
        live for live, was_created in term_results.values() if not was_created
    ]
    links_before = _term_tables(matched_ids) if replace else {}
    placed_before = _term_database_names(matched_ids) if replace else {}

    represents_rows: list[dict[str, Any]] = []
    newly_created: list[str] = []
    for term in terms:
        live_term_id, was_created = term_results[term.id]
        id_map[term.id] = live_term_id
        if was_created:
            created["terms"] += 1
            newly_created.append(live_term_id)
        elif live_term_id in changed and updated is not None:
            updated["terms"] += 1
        else:
            skipped["terms"] += 1
        # The payload is authoritative about which tables represent a term --
        # but only for the tables it carries. Scoped to those, so a term also
        # represented in a database outside this export keeps that link: the
        # unscoped delete removed it and the re-insert could not restore it,
        # because the id does not resolve. Before out-of-scope references were
        # skipped rather than rejected this could not happen, since such a
        # document aborted the import outright.
        # `id_map.values()` is every live id this document resolved. Only table
        # ids can match `table_id`, so the wider list is harmless and avoids
        # threading the document's table set through here.
        store().query_write(
            s.table__term.delete().where(
                s.table__term.c.term_id == live_term_id,
                s.table__term.c.table_id.in_(list(id_map.values())),
            )
        )
        for table_id in term.represents:
            live_table_id = _remap_optional(id_map, table_id)
            if live_table_id is None:
                # A table from another database this term also represents. The
                # export records it on purpose; this document cannot create it.
                logger.debug(
                    "import: term %s represents out-of-scope table %s; skipping",
                    term.id,
                    table_id,
                )
                continue
            represents_rows.append({"term_id": live_term_id, "table_id": live_table_id})
    _link(s.table__term, represents_rows)
    if replace:
        links_after = _term_tables(matched_ids)
        for live in matched_ids:
            if live in changed or links_before.get(live) == links_after.get(live):
                continue
            skipped["terms"] -= 1
            if updated is not None:
                updated["terms"] += 1
        placed_after = _term_database_names(matched_ids)
        moved = {
            live
            for live in matched_ids
            if set(placed_before.get(live, [])) != set(placed_after.get(live, []))
        }
        if embed_buffer is not None:
            embed_buffer.replaced_semantic_ids.update(moved)
            _mark_term_dependents(moved, embed_buffer, links=(s.sql_attribute__term,))

    if embed_buffer is not None and newly_created:
        db_names = _database_names_for_terms(newly_created)
        for term in terms:
            live_term_id, was_created = term_results[term.id]
            if not was_created:
                continue
            embed_buffer.semantic_rows.extend(
                build_term_semantic_rows(
                    database_name=db_names.get(live_term_id, ""),
                    live_id=live_term_id,
                    name=term.name,
                    description=term.description,
                ),
            )


def _import_column_attributes(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    column_meta: dict[str, ColumnCatalogMeta],
    *,
    replace: bool = False,
    updated: dict[str, int] | None = None,
    conflicts: list[dict[str, Any]] | None = None,
    renamed_terms: set[str] | None = None,
    deferred_anchors: dict[str, str] | None = None,
    preferred_columns: dict[str, list[str]] | None = None,
) -> None:
    attr_items: list[tuple[str, dict[str, Any]]] = []
    context: dict[str, dict[str, Any]] = {}
    # An attribute shared by several columns is exported once per column, so
    # one attribute id can carry several declarations. Every one of them is a
    # link to keep; the last alone would drop the others.
    declared_columns: dict[str, list[str]] = {}
    declared_sources: dict[str, set[tuple[str, str]]] = {}

    # The name each Term has after _import_terms, which is the document's only
    # when the Term was created or renamed. A rename rejected as certified or
    # taken keeps the stored name, and attributes must copy that one:
    # fetch_column_attributes_by_term_id matches through term_name.
    live_term_ids = [
        _remap(id_map, term.id, kind="term") for term in document.semantic_layer.terms
    ]
    effective_names = {
        row["id"]: row["name"]
        for row in store().query_read(
            select(s.term.c.id, s.term.c.name).where(s.term.c.id.in_(live_term_ids))
        )
    }

    for term in document.semantic_layer.terms:
        live_term_id = _remap(id_map, term.id, kind="term")
        term_name = effective_names.get(live_term_id, term.name)
        for attr in term.columns_attributes:
            col_ctx = column_meta.get(attr.column_id)
            # Deliberately '' when the column is unknown: the schema keeps
            # table_id NOT NULL but not a foreign key, exactly so this import
            # stays legal. Bound once here because the embedding context needs
            # the same value -- computing it twice is how the two drifted apart.
            live_table_id = (
                _remap(id_map, col_ctx.table_yaml_id, kind="column attribute table")
                if col_ctx
                else ""
            )
            attr_items.append(
                (
                    attr.id,
                    {
                        "name": attr.name,
                        "description": attr.description,
                        "source": SEMANTIC_SOURCE,
                        "term_name": term_name,
                        "source_column": col_ctx.name if col_ctx else "",
                        "table_id": live_table_id,
                    },
                ),
            )
            live_column_id = _remap(
                id_map, attr.column_id, kind="column attribute column"
            )
            columns = declared_columns.setdefault(attr.id, [])
            if live_column_id not in columns:
                columns.append(live_column_id)
            declared_sources.setdefault(attr.id, set()).add(
                (col_ctx.name if col_ctx else "", live_table_id)
            )
            context[attr.id] = {
                "attr": attr,
                "term": term,
                "col_ctx": col_ctx,
                "live_term_id": live_term_id,
                "live_table_id": live_table_id,
                "term_name": term_name,
            }

    attr_results = _resolve_entities_batch(s.column_attribute, attr_items)
    changed: set[str] = set()
    if replace:
        props_by_id = dict(attr_items)
        changed = _update_matched_attributes(
            {
                attr_id: (live_id, props_by_id[attr_id])
                for attr_id, (live_id, was_created) in attr_results.items()
                if not was_created
            },
            context,
            conflicts,
            embed_buffer,
            renamed_terms or set(),
            declared_columns=declared_columns,
            declared_sources=declared_sources,
            # Only links to columns this document describes are its to
            # remove: a database-scoped document leaves other databases alone.
            scope_columns={id_map[c] for c in column_meta if c in id_map},
            deferred_anchors=deferred_anchors,
        )
    if preferred_columns is not None:
        for attr_id, columns in declared_columns.items():
            live_id = attr_results.get(attr_id, (None, True))[0]
            if live_id is not None:
                preferred_columns[live_id] = list(reversed(columns))

    has_attribute_rows: list[dict[str, Any]] = []
    property_of_rows: list[dict[str, Any]] = []
    for attr_id, (live_attr_id, was_created) in attr_results.items():
        ctx = context[attr_id]
        attr, term, col_ctx = ctx["attr"], ctx["term"], ctx["col_ctx"]
        id_map[attr_id] = live_attr_id
        if was_created:
            created["column_attributes"] += 1
        elif live_attr_id in changed and updated is not None:
            updated["column_attributes"] += 1
        else:
            skipped["column_attributes"] += 1

        has_attribute_rows.extend(
            {"column_id": column_id, "attribute_id": live_attr_id}
            for column_id in declared_columns[attr_id]
        )
        property_of_rows.append(
            {"attribute_id": live_attr_id, "term_id": ctx["live_term_id"]}
        )
        if was_created and embed_buffer is not None and col_ctx is not None:
            embed_buffer.semantic_rows.extend(
                build_column_attribute_semantic_rows(
                    database_name=col_ctx.database_name,
                    live_id=live_attr_id,
                    name=attr.name,
                    description=attr.description,
                    column_description=col_ctx.description,
                    term_name=ctx["term_name"],
                    source_column=col_ctx.name,
                    table_id=ctx["live_table_id"],
                    table_name=col_ctx.table_name,
                    is_unique=col_ctx.is_unique,
                    sample_values=col_ctx.sample_values,
                    schema_name=col_ctx.schema_name,
                ),
            )

    _link(s.column__has_attribute, has_attribute_rows)
    _link(s.column_attribute__term, property_of_rows)
    # A refresh would not reach a relinked attribute: its catalog is unchanged.
    mark_column_reviews_of_attributes(changed)


_SEMANTIC_FK_EVIDENCE = (
    "method",
    "containment",
    "vector_distance",
    "join_verified",
    "rationale",
    "reviewed_by",
    "reviewed_at",
)


def _import_semantic_fks(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    column_meta: dict[str, ColumnCatalogMeta],
    database_ids: list[str],
    *,
    replace: bool,
) -> None:
    declared_source_ids = {id_map[yaml_id] for yaml_id in column_meta}
    source_ids_to_lock = (
        declared_source_ids
        if replace
        else {
            source_id
            for fk in document.semantic_layer.semantic_fks
            if (source_id := _remap_optional(id_map, fk.column_id)) is not None
        }
    )
    if source_ids_to_lock:
        column = s.catalog_column
        table = s.catalog_table
        schema = s.catalog_schema
        database = s.catalog_database
        source_rows = store().query_read(
            select(column.c.id, database.c.id.label("database_id"))
            .select_from(
                column.join(table, table.c.id == column.c.table_id)
                .join(schema, schema.c.id == table.c.schema_id)
                .join(database, database.c.id == schema.c.database_id)
            )
            .where(column.c.id.in_(sorted(source_ids_to_lock)))
            .order_by(column.c.id)
            .with_for_update(key_share=True, of=column)
        )
        in_scope = {
            row["id"] for row in source_rows if row["database_id"] in database_ids
        }
        out_of_scope = source_ids_to_lock - in_scope
        if out_of_scope:
            raise ModelImportValidationError(
                "Semantic FK source columns resolve outside the imported database "
                f"scope: {', '.join(sorted(out_of_scope))}"
            )

    rows = []
    unresolved_sources: set[str] = set()
    for fk in document.semantic_layer.semantic_fks:
        column_id = _remap_optional(id_map, fk.column_id)
        attribute_id = _remap_optional(id_map, fk.column_attribute_id)
        if column_id is None or attribute_id is None:
            # A partial document can refer to an endpoint outside its scope.
            # Do not prune a source's links when its intended replacement is unknown.
            if column_id is not None:
                unresolved_sources.add(column_id)
            logger.debug(
                "import: semantic fk %s -> %s is out of scope; skipping",
                fk.column_id,
                fk.column_attribute_id,
            )
            continue
        rows.append(
            {
                "column_id": column_id,
                "attribute_id": attribute_id,
                "use_in_join_paths": fk.use_in_join_paths,
                "method": fk.method,
                "containment": fk.containment,
                "vector_distance": fk.vector_distance,
                "join_verified": fk.join_verified,
                "rationale": fk.rationale,
                # Review attribution belongs to a reviewed edge only: a
                # document may carry it beside any other method, and
                # storing it would attribute a review nobody made. The
                # conflict rule below still keeps the stored evidence when
                # the incoming method is absent.
                "reviewed_by": (fk.reviewed_by if fk.method == "reviewed" else None),
                "reviewed_at": (fk.reviewed_at if fk.method == "reviewed" else None),
            }
        )
    # One row per (column, attribute) pair can be stored, so a document
    # declaring a pair twice cannot have both kept. Reject it here, as
    # duplicate joins are rejected, rather than letting the batched upsert
    # fail in Postgres or silently keep whichever copy lands last.
    duplicates = sorted(
        pair
        for pair, count in Counter(
            (row["column_id"], row["attribute_id"]) for row in rows
        ).items()
        if count > 1
    )
    if duplicates:
        raise ModelImportValidationError(
            "Only one semantic FK can be stored for a column and attribute "
            "pair, but the document declares several for: "
            f"{', '.join(f'{column} -> {attribute}' for column, attribute in duplicates)}. "
            "Keep one semantic FK per pair."
        )
    if replace:
        source_ids = declared_source_ids - unresolved_sources
        target_ids = {
            id_map[attr.id]
            for term in document.semantic_layer.terms
            for attr in term.columns_attributes
        }
        if source_ids and target_ids:
            # The document can only authoritatively replace a pair it could
            # export: both endpoints must be represented in the document.
            edge = s.column__semantic_fk
            delete = edge.delete().where(
                edge.c.column_id
                == any_(literal(sorted(source_ids), ARRAY(edge.c.column_id.type))),
                edge.c.attribute_id
                == any_(literal(sorted(target_ids), ARRAY(edge.c.attribute_id.type))),
            )
            if rows:
                keep = sorted({(row["column_id"], row["attribute_id"]) for row in rows})
                delete = delete.where(_semantic_fk_pair_not_in(keep))
            store().query_write(delete)

    # Batched: each row binds ten parameters, so one statement for a large
    # document passes PostgreSQL's 65,535 bind limit and the import rolls
    # back. Batches stay inside the import's one transaction, and the
    # evidence conflict rule applies per batch as it did to the whole set.
    # Rows that omit use_in_join_paths go separately without the column:
    # a new edge takes the enabled server default, while a matched edge
    # keeps its stored enablement instead of being reactivated by omission.
    batch_size = max(1, session.IN_QUERY_BATCH)
    explicit = [row for row in rows if row["use_in_join_paths"] is not None]
    unspecified = [
        {key: value for key, value in row.items() if key != "use_in_join_paths"}
        for row in rows
        if row["use_in_join_paths"] is None
    ]
    for group in (explicit, unspecified):
        for start in range(0, len(group), batch_size):
            statement = insert(s.column__semantic_fk).values(
                group[start : start + batch_size]
            )
            updates: dict[str, Any] = {}
            if group is explicit:
                updates["use_in_join_paths"] = statement.excluded.use_in_join_paths
            # Evidence moves as one record: a document that carries none
            # (an export from before it existed) keeps what the edge already
            # has rather than erasing it.
            updates.update(
                {
                    name: case(
                        (
                            statement.excluded.method.is_(None),
                            s.column__semantic_fk.c[name],
                        ),
                        else_=statement.excluded[name],
                    )
                    for name in _SEMANTIC_FK_EVIDENCE
                }
            )
            store().query_write(
                statement.on_conflict_do_update(
                    index_elements=[
                        s.column__semantic_fk.c.column_id,
                        s.column__semantic_fk.c.attribute_id,
                    ],
                    set_=updates,
                )
            )


def _cached_dialects_and_schemas(
    cache: dict[str | None, tuple[list[str], dict[str, Any]]],
    database_name: str | None,
) -> tuple[list[str], dict[str, Any]]:
    """Memoised ``(dialects, schemas)`` for the life of one import.

    ``get_schemas`` rebuilds a database's whole catalog snapshot per call, which
    is fine once and expensive across hundreds of attributes that share a
    handful of database names. Scoped to one call, so it cannot serve stale data
    across imports.
    """
    if database_name not in cache:
        cache[database_name] = (get_dialects(database_name), get_schemas(database_name))
    return cache[database_name]


def _safe_cached_dialects_and_schemas(
    cache: dict[str | None, tuple[list[str], dict[str, Any]]],
    database_name: str | None,
) -> tuple[list[str], dict[str, Any]]:
    """Like :func:`_cached_dialects_and_schemas`, but never raises.

    Used by the export path's ``sql_column_resolver``, where
    ``sql_column_is`` is a best-effort cross-reference: a broken connector
    or a transient catalog-lookup error for one database must not fail the
    whole export. The failure is cached too (as empty dialects/schemas), so
    a persistently broken *database_name* doesn't re-raise on every
    sql_attribute/custom_analysis that references it.
    """
    if database_name not in cache:
        try:
            cache[database_name] = (
                get_dialects(database_name),
                get_schemas(database_name),
            )
        except Exception:
            logger.debug(
                "Could not build dialects/schemas for database %r; "
                "sql_column_is will be empty for SQL referencing it",
                database_name,
                exc_info=True,
            )
            cache[database_name] = ([], {})
    return cache[database_name]


def _persist_sql_object(
    *,
    node_label: str,
    node_id: str,
    name: str,
    description: str,
    sql: str,
    database_name: str | None,
    schema_cache: dict[str | None, tuple[list[str], dict[str, Any]]],
    extra_props: dict[str, Any] | None = None,
) -> None:
    """Parse the SQL and link the owner to it through the catalog write path.

    Reuses ``add_query`` rather than writing the statement here, so an imported
    statement lands with the same table and column links an ingested one gets —
    which is what makes the SQL attribute show up in the exploration graph and
    the zone checks afterwards.
    """
    dialects, schemas = _cached_dialects_and_schemas(schema_cache, database_name)
    try:
        query_obj = validate_sql(sql, dialects, schemas)
    except SqlParseError as exc:
        raise ModelImportValidationError(f"{node_label} {name!r}: {exc}") from exc
    props: dict[str, Any] = {"name": name, "description": description}
    if extra_props:
        props.update(extra_props)
    node = CatalogNode(
        name=name,
        label=node_label,
        props=props,
        existing_id=node_id,
        match_props={"id": node_id},
    )
    query_obj.sql_node.match_props = {"sql_full_query": sql}
    query_obj.edges.append((node, query_obj.sql_node, {Props.ANALYSIS_ID: node_id}))
    add_query(query_obj.get_edges())


def _import_sql_attributes(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    term_names: dict[str, str],
    schema_cache: dict[str | None, tuple[list[str], dict[str, Any]]],
) -> None:
    grouped: list[tuple[str, ModelSqlAttribute]] = [
        (_YAML_KEY_TO_SOURCE[key], attr)
        for key in _YAML_SOURCE_KEYS
        for attr in getattr(document.semantic_layer.sql_attributes, key)
    ]
    attr_results = _resolve_entities_batch(
        s.sql_attribute,
        [
            (
                attr.id,
                {
                    "name": attr.name,
                    "description": attr.description,
                    "expression": attr.sql,
                    "source": source,
                },
            )
            for source, attr in grouped
        ],
    )
    for _source, attr in grouped:
        id_map[attr.id] = attr_results[attr.id][0]

    # SQL parsing is inherently per-item, but the resolve and the database-name
    # lookups it needs are batched up front.
    newly_created_terms = list(
        {
            _remap(id_map, attr.term_id, kind="sql attribute term")
            for _source, attr in grouped
            if attr_results[attr.id][1]
        }
    )
    db_names = _database_names_for_terms(newly_created_terms)

    for source, attr in grouped:
        live_attr_id, was_created = attr_results[attr.id]
        if not was_created:
            skipped["sql_attributes"] += 1
            continue
        created["sql_attributes"] += 1
        live_term_id = _remap(id_map, attr.term_id, kind="sql attribute term")
        database_name = db_names.get(live_term_id)
        detach_existing_sql_edges(live_attr_id)
        _persist_sql_object(
            node_label="SqlAttribute",
            node_id=live_attr_id,
            name=attr.name,
            description=attr.description,
            sql=attr.sql,
            database_name=database_name,
            schema_cache=schema_cache,
            extra_props={"expression": attr.sql, "source": source},
        )
        link_to_term(live_attr_id, live_term_id)
        if embed_buffer is not None:
            embed_buffer.semantic_rows.append(
                build_sql_attribute_semantic_row(
                    live_id=live_attr_id,
                    name=attr.name,
                    description=attr.description,
                    term_name=term_names.get(attr.term_id, ""),
                    sql=attr.sql,
                    database_name=database_name,
                ),
            )


def _import_custom_analyses(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    schema_cache: dict[str | None, tuple[list[str], dict[str, Any]]],
) -> None:
    analyses = document.semantic_layer.custom_analyses
    results = _resolve_entities_batch(
        s.custom_analysis,
        [
            (analysis.id, {"name": analysis.name, "description": analysis.description})
            for analysis in analyses
        ],
    )
    for analysis in analyses:
        id_map[analysis.id] = results[analysis.id][0]

    live_column: dict[str, str | None] = {}
    lookup_ids: list[str] = []
    for analysis in analyses:
        _live_id, was_created = results[analysis.id]
        column_id: str | None = None
        if was_created and analysis.sql_column_is:
            try:
                column_id = _remap(
                    id_map, analysis.sql_column_is[0], kind="custom analysis column"
                )
            except ModelImportValidationError:
                column_id = None
        live_column[analysis.id] = column_id
        if column_id:
            lookup_ids.append(column_id)

    db_names = _database_names_for_columns(lookup_ids)

    for analysis in analyses:
        live_ca_id, was_created = results[analysis.id]
        if not was_created:
            skipped["custom_analyses"] += 1
            continue
        created["custom_analyses"] += 1
        column_id = live_column.get(analysis.id)
        database_name = db_names.get(column_id) if column_id else None
        detach_ca_sql_edges(live_ca_id)
        _persist_sql_object(
            node_label="CustomAnalysis",
            node_id=live_ca_id,
            name=analysis.name,
            description=analysis.description,
            sql=analysis.sql,
            database_name=database_name,
            schema_cache=schema_cache,
        )
        if embed_buffer is not None:
            embed_buffer.semantic_rows.append(
                build_custom_analysis_semantic_row(
                    live_id=live_ca_id,
                    name=analysis.name,
                    description=analysis.description,
                    sql=analysis.sql,
                    database_name=database_name,
                ),
            )
