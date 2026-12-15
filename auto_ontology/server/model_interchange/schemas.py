# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for the Auto Ontology model interchange YAML document."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ModelFormat(str, Enum):
    """Serialisation dialect of an exchanged model document."""

    AUTO_ONTOLOGY = "auto_ontology"
    OSSIE = "ossie"


class ExportRequest(BaseModel):
    """Export scope: empty ``databases`` exports every catalog database."""

    databases: list[str] = Field(default_factory=list)
    format: ModelFormat = ModelFormat.AUTO_ONTOLOGY
    include_ontology: bool = Field(
        default=False,
        description=(
            "Apache Ossie only: also export the terms as an Ossie ontology, with a "
            "mapping onto the semantic model, as a zip of the three documents."
        ),
    )

    @model_validator(mode="after")
    def _ontology_is_an_ossie_document(self) -> ExportRequest:
        if self.include_ontology and self.format is not ModelFormat.OSSIE:
            raise ValueError("include_ontology applies only to the ossie format")
        return self


class ImportRequest(BaseModel):
    """Optional import flags when YAML is supplied as raw body text."""

    replace: bool = True


class ModelImportConflict(BaseModel):
    kind: Literal[
        "duplicate_payload_id",
        "duplicate_payload_path",
        "ambiguous_id",
        "identity_path_mismatch",
        "natural_name_conflict",
        "integrity_conflict",
    ]
    existing_ids: list[str]
    entity_type: str | None = None
    proposed_id: str | None = None
    path: list[str] = Field(default_factory=list)


class ModelImportConflictDetail(BaseModel):
    code: Literal["model_import_conflict"] = "model_import_conflict"
    conflicts: list[ModelImportConflict]
    resolution: str


class ModelImportConflictResponse(BaseModel):
    detail: ModelImportConflictDetail


class ModelColumn(BaseModel):
    id: str
    name: str = ""
    description: str = ""
    type: str = ""
    # Typed rather than `list[str]`: an integer column's samples round-trip as
    # numbers, so a re-import can still tell 1 from '1' (see
    # ``auto_ontology.utils.sample_values.dump_sample_values``).
    sample_values: list[Any] = Field(default_factory=list)
    is_nullable: bool = True
    is_unique: bool = False


class ModelTable(BaseModel):
    id: str
    name: str = ""
    description: str = ""
    pk: list[str] = Field(default_factory=list)
    type: str = ""
    columns: list[ModelColumn] = Field(default_factory=list)


class ModelSchema(BaseModel):
    id: str
    name: str = ""
    database_name: str = ""
    tables: list[ModelTable] = Field(default_factory=list)


class ModelDatabase(BaseModel):
    id: str
    dialect: str = ""
    schemas: list[ModelSchema] = Field(default_factory=list)


class ModelForeignKey(BaseModel):
    source_column_id: str
    target_column_id: str


class ModelJoin(BaseModel):
    source_table_id: str
    target_table_id: str
    join_columns: list[dict[str, str]] = Field(default_factory=list)


class ModelDataLayer(BaseModel):
    databases: list[ModelDatabase] = Field(default_factory=list)
    foreign_keys: list[ModelForeignKey] = Field(default_factory=list)
    joins: list[ModelJoin] = Field(default_factory=list)


class ModelColumnAttribute(BaseModel):
    id: str
    name: str = ""
    description: str = ""
    column_id: str = ""


class ModelTerm(BaseModel):
    id: str
    name: str = ""
    description: str = ""
    generation_status: Literal["generated", "fallback"] = "generated"
    generation_note: str | None = None
    represents: list[str] = Field(default_factory=list)
    columns_attributes: list[ModelColumnAttribute] = Field(default_factory=list)


class ModelSemanticFk(BaseModel):
    column_attribute_id: str
    column_id: str
    # None when the file does not say: a new edge defaults to enabled, but
    # import must not reactivate a stored edge a curator disabled.
    use_in_join_paths: bool | None = None
    # How compilation arrived at the edge; all None when nothing was recorded.
    # ``reviewed`` is the one method a person, not compilation, sets: a link
    # they confirmed in curation, with who and when in ``reviewed_by`` and
    # ``reviewed_at``. An import marks no edge reviewed unless the file says
    # so explicitly, in this field.
    method: (
        Literal[
            "declared",
            "llm_pick",
            "value_confirmed",
            "value_match",
            "meaning_judged",
            "extension_key",
            "reviewed",
        ]
        | None
    ) = None
    containment: float | None = None
    vector_distance: float | None = None
    join_verified: bool | None = None
    rationale: str | None = None
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None


class ModelSqlAttribute(BaseModel):
    id: str
    name: str = ""
    description: str = ""
    sql: str = ""
    sql_column_is: list[str] = Field(default_factory=list)
    term_id: str = ""


class ModelSqlAttributesBySource(BaseModel):
    manual: list[ModelSqlAttribute] = Field(default_factory=list)
    table: list[ModelSqlAttribute] = Field(default_factory=list)
    sql: list[ModelSqlAttribute] = Field(default_factory=list)
    bridge_table: list[ModelSqlAttribute] = Field(default_factory=list)


class ModelCustomAnalysis(BaseModel):
    id: str
    name: str = ""
    description: str = ""
    sql: str = ""
    sql_column_is: list[str] = Field(default_factory=list)


class ModelSemanticLayer(BaseModel):
    terms: list[ModelTerm] = Field(default_factory=list)
    semantic_fks: list[ModelSemanticFk] = Field(default_factory=list)
    sql_attributes: ModelSqlAttributesBySource = Field(
        default_factory=ModelSqlAttributesBySource,
    )
    custom_analyses: list[ModelCustomAnalysis] = Field(default_factory=list)


class AutoOntologyModelDocument(BaseModel):
    """Top-level Auto Ontology model document exchanged as YAML."""

    data_layer: ModelDataLayer = Field(default_factory=ModelDataLayer)
    semantic_layer: ModelSemanticLayer = Field(default_factory=ModelSemanticLayer)
    zones: list[dict[str, str]] = Field(default_factory=list)
