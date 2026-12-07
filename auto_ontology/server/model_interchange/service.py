# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Orchestration for native Auto Ontology and Apache Ossie model YAML export/import."""

from __future__ import annotations

import io
import logging
import threading
import zipfile
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import psycopg
import yaml
from ossie_nvidia_auto_ontology import (
    AutoOntologyConversionError,
    convert_auto_ontology_to_ossie,
    convert_auto_ontology_to_ossie_ontology,
    convert_ossie_to_auto_ontology,
)
from sqlalchemy.exc import IntegrityError

from auto_ontology.connectors import get_connectors
from auto_ontology.dal import model_interchange as dal
from auto_ontology.dal import session
from auto_ontology.dal.connections import list_connections
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.server.model_interchange.embed import (
    ImportEmbedBuffer,
    flush_import_embeddings,
)
from auto_ontology.server.model_interchange.schemas import (
    ExportRequest,
    AutoOntologyModelDocument,
    ModelColumnAttribute,
    ModelFormat,
    ModelSqlAttribute,
)

logger = logging.getLogger(__name__)

_AUTO_ONTOLOGY_ROOT_KEYS = frozenset(AutoOntologyModelDocument.model_fields)
# The files of an Ossie export with its ontology. The mapping references the
# other two by these names, relative to itself.
OSSIE_EXPORT_FILES = ("semantic_model.yaml", "ontology.yaml", "mapping.yaml")
_IMPORT_ADVISORY_LOCK = 0x414F494D  # AOIM: Auto-Ontology import model.
_IMPORT_PROCESS_LOCK = threading.Lock()


class ModelImportBusyError(RuntimeError):
    """Another model import still owns the publication boundary."""


@contextmanager
def _serialized_model_import() -> Iterator[None]:
    """Serialize catalog mutation and embedding publication across processes.

    The process lock admits at most one local request before any DAL connection
    is checked out. PostgreSQL's session advisory lock extends that boundary to
    other workers and remains held through the post-commit embedding flush.
    A dedicated psycopg connection keeps admission out of the shared DAL pool.
    """
    # Fail fast so concurrent imports do not occupy every shared worker while
    # waiting; callers receive a retryable 503 instead.
    if not _IMPORT_PROCESS_LOCK.acquire(blocking=False):
        raise ModelImportBusyError("Another model import is still in progress")
    try:
        if session.get_engine().dialect.name != "postgresql":
            yield
            return
        with psycopg.connect(
            get_postgres_connection_string(),
            autocommit=True,
            connect_timeout=3,
        ) as connection:
            acquired = connection.execute(
                "SELECT pg_try_advisory_lock(%s)", (_IMPORT_ADVISORY_LOCK,)
            ).fetchone()
            if not acquired or not acquired[0]:
                raise ModelImportBusyError("Another model import is still in progress")
            # Keep the lock across the embedding flush as well as the catalog
            # transaction so a later import cannot publish its vectors first.
            #
            # This is a session lock, not a lease. If this dedicated connection
            # drops while the body is running, PostgreSQL releases the lock and
            # the local import cannot detect that until the connection is used
            # again. The process lock still protects this worker, but another
            # worker could then start an import; that rare failure mode is accepted.
            # Closing this dedicated connection releases its session lock without
            # risking a cleanup query masking the committed import result.
            yield
    finally:
        _IMPORT_PROCESS_LOCK.release()


def _dialect_by_database_name() -> dict[str, str]:
    """Resolve SQL dialect strings keyed by catalog database name.

    Live connectors give the most precise dialect, but building them connects
    to every database, and one that cannot be reached would otherwise fail the
    whole export. The dialect is informational in an export, so when that
    happens the saved connection settings are used for every database instead.
    """
    dialects: dict[str, str] = {}
    try:
        connectors = get_connectors()
    except Exception as exc:
        logger.warning(
            "Could not connect to every configured database (%s); exporting "
            "dialects from the saved connection settings instead",
            exc,
        )
        connectors = []
    for connector in connectors:
        database_name = getattr(connector, "database_name", None)
        dialect = getattr(connector, "dialect", None)
        if database_name and dialect:
            dialects[str(database_name)] = str(dialect)

    for connection in list_connections():
        database_name = str(
            connection.get("database")
            or connection.get("database_name")
            or connection.get("name")
            or "",
        )
        if not database_name or database_name in dialects:
            continue
        dialect = connection.get("dialect") or connection.get("type") or ""
        dialects[database_name] = str(dialect)
    return dialects


def detect_model_format(payload: Mapping[str, Any]) -> ModelFormat:
    """Tell an Apache Ossie document apart from a native Auto Ontology one.

    Only a root holding Auto Ontology's own keys is read as native. Anything
    else goes to the Ossie converter, which rejects what it cannot read; read
    as native, it would validate as an empty document, and an import with
    ``replace`` would then wipe the catalog.
    """
    if _AUTO_ONTOLOGY_ROOT_KEYS.intersection(payload):
        return ModelFormat.AUTO_ONTOLOGY
    return ModelFormat.OSSIE


def _table_id_by_column_id(document: AutoOntologyModelDocument) -> dict[str, str]:
    """Map every catalog column id to the id of the table that owns it."""
    return {
        column.id: table.id
        for database in document.data_layer.databases
        for schema in database.schemas
        for table in schema.tables
        for column in table.columns
    }


def _project_terms_onto_one_table(
    document: AutoOntologyModelDocument,
) -> AutoOntologyModelDocument:
    """Narrow every term down to a single represented table.

    An Ossie dataset is backed by exactly one table, while a Auto Ontology term may
    represent several. Until the converter can split such a term into one
    dataset per table, the export keeps the table carrying most of the term's
    column attributes and drops the attributes belonging to the others, so
    that no field ends up referencing a column the dataset does not have.
    """
    table_of_column = _table_id_by_column_id(document)
    projected = document.model_copy(deep=True)
    for term in projected.semantic_layer.terms:
        if len(term.represents) <= 1:
            continue
        attributes_per_table = Counter(
            table_of_column.get(attribute.column_id, "")
            for attribute in term.columns_attributes
        )
        kept_table_id = max(term.represents, key=lambda t: attributes_per_table[t])
        dropped = [t for t in term.represents if t != kept_table_id]
        term.represents = [kept_table_id]
        term.columns_attributes = [
            attribute
            for attribute in term.columns_attributes
            if table_of_column.get(attribute.column_id) == kept_table_id
        ]
        logger.warning(
            "Term %r represents %d tables; exporting only table %s to Ossie "
            "and dropping %s",
            term.name,
            len(dropped) + 1,
            kept_table_id,
            ", ".join(dropped),
        )

    kept_attribute_ids = {
        attribute.id
        for term in projected.semantic_layer.terms
        for attribute in term.columns_attributes
    }
    projected.semantic_layer.semantic_fks = [
        semantic_fk
        for semantic_fk in projected.semantic_layer.semantic_fks
        if semantic_fk.column_attribute_id in kept_attribute_ids
    ]
    return projected


def _dump_yaml(document: AutoOntologyModelDocument) -> str:
    return yaml.safe_dump(
        document.model_dump(mode="python"),
        sort_keys=False,
        default_flow_style=False,
    )


def _disambiguate_ossie_field_names(document: AutoOntologyModelDocument) -> None:
    """Give fields unique labels within each term of an export-only copy.

    The converter rejects identical display names even though Auto Ontology
    permits them across column and SQL attributes. Keep every attribute and
    its binding, adding a numeric suffix to later occurrences. Native exports
    retain the original labels; an Ossie re-import keeps the suffixed labels.
    """
    column_names = {
        column.id: column.name
        for database in document.data_layer.databases
        for schema in database.schemas
        for table in schema.tables
        for column in table.columns
    }
    fields_by_term: dict[
        str, list[tuple[ModelColumnAttribute | ModelSqlAttribute, str]]
    ] = {
        term.id: [
            (attribute, attribute.name or column_names.get(attribute.column_id, ""))
            for attribute in term.columns_attributes
        ]
        for term in document.semantic_layer.terms
    }
    sql_attributes = document.semantic_layer.sql_attributes
    for source in type(sql_attributes).model_fields:
        for attribute in getattr(sql_attributes, source):
            if attribute.term_id in fields_by_term:
                fields_by_term[attribute.term_id].append((attribute, attribute.name))

    for term in document.semantic_layer.terms:
        fields = fields_by_term[term.id]
        # Reserve existing labels so a suffix cannot rename an unrelated field.
        reserved = {name for _, name in fields}
        seen: set[str] = set()
        for attribute, name in fields:
            if not name or name not in seen:
                seen.add(name)
                continue
            suffix = 2
            while (candidate := f"{name} ({suffix})") in reserved:
                suffix += 1
            attribute.name = candidate
            reserved.add(candidate)
            logger.warning(
                "Term %r has duplicate field name %r; exporting attribute %s as %r",
                term.name,
                name,
                attribute.id,
                candidate,
            )


def _validate_ossie_metric_names(document: AutoOntologyModelDocument) -> None:
    """Reject custom analyses that Ossie's global metric namespace cannot hold."""
    counts = Counter(
        analysis.name for analysis in document.semantic_layer.custom_analyses
    )
    duplicates = [
        f"{name!r} ({count})" for name, count in counts.items() if name and count > 1
    ]
    if duplicates:
        raise AutoOntologyConversionError(
            "Cannot export custom analyses with duplicate names as Apache Ossie "
            f"metrics: {', '.join(duplicates)}"
        )


def _export_document(request: ExportRequest) -> AutoOntologyModelDocument:
    """Assemble the native model document for the databases *request* scopes."""
    database_ids = request.databases
    dal.validate_database_ids(database_ids)
    rows = dal.fetch_export_rows(database_ids)
    return dal.assemble_export_document(
        rows,
        dialect_by_db_name=_dialect_by_database_name(),
        sql_column_resolver=dal.make_cached_sql_column_resolver(),
    )


def _ossie_source(document: AutoOntologyModelDocument) -> str:
    """Return the native YAML the Ossie converter reads for *document*."""
    _validate_ossie_metric_names(document)
    projected = _project_terms_onto_one_table(document)
    _disambiguate_ossie_field_names(projected)
    return _dump_yaml(projected)


def export_model(request: ExportRequest) -> str:
    """Export the scoped model document as a YAML string in *request.format*."""
    document = _export_document(request)
    if request.format is ModelFormat.OSSIE:
        return convert_auto_ontology_to_ossie(_ossie_source(document))
    return _dump_yaml(document)


def export_ossie_documents(request: ExportRequest) -> bytes:
    """Export the scoped model as a zip of three Apache Ossie documents.

    The semantic model is the one ``export_model`` returns in the Ossie format.
    The ontology holds the terms as concepts, and the mapping populates it from
    the semantic model, referencing both by their names in the zip.
    """
    source = _ossie_source(_export_document(request))
    semantic_model_file, ontology_file, mapping_file = OSSIE_EXPORT_FILES
    ontology, mapping = convert_auto_ontology_to_ossie_ontology(
        source,
        semantic_model_iri=f"./{semantic_model_file}",
        ontology_iri=f"./{ontology_file}",
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(semantic_model_file, convert_auto_ontology_to_ossie(source))
        archive.writestr(ontology_file, ontology)
        archive.writestr(mapping_file, mapping)
    return buffer.getvalue()


def import_model(
    yaml_text: str,
    *,
    replace: bool = True,
    embed: bool = True,
) -> dict[str, Any]:
    """Validate and apply a YAML model document in either supported format."""
    payload = yaml.safe_load(yaml_text)
    if not isinstance(payload, dict):
        raise ValueError("YAML document must deserialize to a mapping")
    source_format = detect_model_format(payload)
    if source_format is ModelFormat.OSSIE:
        payload = yaml.safe_load(convert_ossie_to_auto_ontology(yaml_text))
    document = AutoOntologyModelDocument.model_validate(payload)
    embed_buffer = ImportEmbedBuffer() if embed else None
    with _serialized_model_import():
        try:
            summary = dal.apply_import_model(
                document,
                replace=replace,
                embed_buffer=embed_buffer,
            )
        except IntegrityError as exc:
            # Do not log the exception itself: SQLAlchemy includes the statement and
            # parameters in its text, and those can contain connection or user data.
            sqlstate = getattr(exc.orig, "sqlstate", None)
            constraint = getattr(
                getattr(exc.orig, "diag", None), "constraint_name", None
            )
            logger.warning(
                "Model import integrity error: sqlstate=%s constraint=%s",
                sqlstate or "unknown",
                constraint or "unknown",
            )
            if sqlstate != "23505":
                raise
            # A uniqueness race may still happen after preflight. Keep its database
            # details private and return the same conflict envelope as preflight.
            raise dal.ModelImportConflictError(
                [{"kind": "integrity_conflict", "existing_ids": []}]
            ) from exc
        summary["format"] = source_format.value
        if embed and embed_buffer is not None:
            summary["embeddings"] = flush_import_embeddings(embed_buffer)
    return summary
