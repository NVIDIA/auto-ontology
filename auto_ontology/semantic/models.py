# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pydantic DTOs for LLM structured I/O — not an in-memory graph store."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field


@dataclass
class ProcessTableResult:
    """Names of nodes created/merged for a single table."""

    term_names: list[str] = field(default_factory=list)
    attr_names: list[str] = field(default_factory=list)
    sql_attr_names: list[str] = field(default_factory=list)
    sql_attr_failed_terms: list[str] = field(default_factory=list)
    fk_detection_failed: bool = False
    # Columns that kept their column names because their Term follow-up call
    # failed, skipped them, or was not made after a cancellation.
    unlabelled_columns: list[str] = field(default_factory=list)


class TermColumnRef(BaseModel):
    """LLM output: column assignment with a user-friendly display label."""

    model_config = ConfigDict(extra="forbid")

    source_column: str = Field(
        ...,
        description="Physical column name — must match a candidate column.",
    )
    display_name: str = Field(
        ...,
        description=(
            "User-friendly ColumnAttribute label with spaces between words "
            "(e.g. Order Date, Total Amount)."
        ),
    )


class TermAttributeAssignment(BaseModel):
    """Resolved column assignment on a Term."""

    source_column: str
    display_name: str


class RawTermProposal(BaseModel):
    """LLM output: one business Term with column assignments only."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        ...,
        description=(
            "User-friendly business Term name with spaces between words "
            "(e.g. Purchase Order)."
        ),
    )
    description: str = Field(default="", description="Short business definition.")
    attributes: list[TermColumnRef] = Field(
        default_factory=list,
        description=(
            "Candidate columns assigned to this Term with user-friendly display names."
        ),
    )


class RawTableTermsResult(BaseModel):
    """LLM output: Terms and column assignments for a single physical table."""

    model_config = ConfigDict(extra="forbid")

    terms: list[RawTermProposal] = Field(
        ...,
        description=(
            "Usually one Term. Propose multiple only when columns clearly belong "
            "to distinct business concepts."
        ),
    )


class RawColumnAssignment(BaseModel):
    """LLM output: one more column of a table, assigned to an existing Term."""

    model_config = ConfigDict(extra="forbid")

    source_column: str = Field(
        ...,
        description="Physical column name — must match a candidate column.",
    )
    term: str = Field(
        ...,
        description="Name of the Term the column belongs to, exactly as listed.",
    )
    display_name: str = Field(
        ...,
        description=(
            "User-friendly ColumnAttribute label with spaces between words "
            "(e.g. Order Date, Total Amount)."
        ),
    )


class RawColumnAssignments(BaseModel):
    """LLM output: further columns of a table assigned to its proposed Terms."""

    model_config = ConfigDict(extra="forbid")

    assignments: list[RawColumnAssignment] = Field(
        default_factory=list,
        description="One entry per candidate column.",
    )


class TermProposal(BaseModel):
    """Sanitized Term with resolved ColumnAttribute assignments."""

    name: str
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    attributes: list[TermAttributeAssignment] = Field(default_factory=list)


class TableTermsResult(BaseModel):
    """Sanitized Terms and column assignments for a single physical table."""

    terms: list[TermProposal] = Field(...)
    # Why these Terms are a deterministic placeholder rather than the model's
    # proposal; ``None`` when the model produced them.
    fallback_reason: str | None = None
    # Columns past the first batch that keep their column names because their
    # follow-up call failed, skipped them, or was not made after a cancellation.
    # The other assignments, and the Terms, are still the model's.
    unlabelled_columns: list[str] = Field(default_factory=list)


class SeedSelectionResult(BaseModel):
    """LLM output: single seed table for BFS."""

    model_config = ConfigDict(extra="forbid")

    table_name: str = Field(..., description="Physical table name.")
    rationale: str = Field(default="")


class ColumnAttributeSpec(BaseModel):
    """Column candidate for Term assignment; display_name set by extract_term.

    ``column_description`` is the column's own description, shown to the Term
    prompt; it is never written onto the attribute.
    """

    source_column: str
    name: str
    display_name: str = ""
    datatype: str = ""
    column_description: str | None = None


class ColumnDescription(BaseModel):
    """LLM-generated business description for a single column."""

    model_config = ConfigDict(extra="forbid")

    column_name: str = Field(
        ...,
        description="Physical column name — must match a provided column.",
    )
    description: str = Field(
        default="",
        description="One concise sentence describing what the column represents.",
    )


class ColumnDescriptionResult(BaseModel):
    """LLM output: business descriptions for a table's columns."""

    model_config = ConfigDict(extra="forbid")

    descriptions: list[ColumnDescription] = Field(
        default_factory=list,
        description="One entry per column provided in the prompt.",
    )


class DescriptionValues(BaseModel):
    """The values a column's description lists, and the passages listing them."""

    model_config = ConfigDict(extra="forbid")

    column_name: str = Field(..., description="Physical column name, as given.")
    values: list[str] = Field(
        default_factory=list,
        description="Each value the description lists, verbatim, without duplicates.",
    )
    value_text: list[str] = Field(
        default_factory=list,
        description=(
            "Every passage of the description that lists the values, copied "
            "character for character including its label and trailing period, "
            'e.g. "Possible values: Minor, Moderate, Severe.". A repeated '
            "passage is listed once."
        ),
    )


class PotentialFkSuggestion(BaseModel):
    """One column the LLM suspects is a foreign key."""

    model_config = ConfigDict(extra="forbid")

    column_name: str = Field(
        ...,
        description="Physical column name that likely references another table.",
    )
    rationale: str = Field(
        default="",
        description="Brief reason this column looks like a foreign key.",
    )


class PotentialFkResult(BaseModel):
    """Sanitized FK suggestions and table-grain classification."""

    model_config = ConfigDict(extra="forbid")

    suggestions: list[PotentialFkSuggestion] = Field(
        default_factory=list,
        description="Suspected FK columns; empty when none apply.",
    )
    name_rule_only: set[str] = Field(
        default_factory=set,
        description="Columns nominated solely by the table-name rule.",
    )
    pk_column_names: list[str] = Field(
        default_factory=list,
        description="Columns inferred to be the table's own primary key.",
    )
    is_junction_table: bool = Field(
        default=False,
        description="Whether each row represents an association between entity roles.",
    )
    junction_table_rationale: str = Field(
        default="",
        description="Brief reason for the junction-table decision.",
    )
    not_useful_column_names: list[str] | None = Field(
        default=None,
        description=(
            "Columns whose description says they carry no useful information; "
            "None when the model gave no answer."
        ),
    )
    detection_failed: bool = Field(
        default=False,
        description=(
            "True when the model gave no answer, so the table's inferred foreign "
            "keys are unknown rather than absent."
        ),
    )
    description_values: list[DescriptionValues] = Field(
        default_factory=list,
        description=(
            "Values listed in column descriptions; empty unless they were asked for."
        ),
    )


class FkAndPkResult(BaseModel):
    """LLM output: FK/PK suggestions plus table-grain classification."""

    model_config = ConfigDict(extra="forbid")

    fk_suggestions: list[PotentialFkSuggestion] = Field(
        default_factory=list,
        description="Suspected FK columns; empty when none apply.",
    )
    pk_column_names: list[str] = Field(
        default_factory=list,
        description=(
            "Column names that appear to be the table's own primary key "
            "even if not declared as such. Usually empty or one entry."
        ),
    )
    is_junction_table: bool = Field(
        default=False,
        description=(
            "True only when each row represents an association between at least "
            "two entity roles."
        ),
    )
    junction_table_rationale: str = Field(
        default="",
        description="Brief reason for the junction-table decision.",
    )
    not_useful_column_names: list[str] = Field(
        default_factory=list,
        description=(
            "Columns whose provided description states they carry no useful "
            "information. Usually empty."
        ),
    )


class FkAndPkWithValuesResult(FkAndPkResult):
    """:class:`FkAndPkResult` plus the values column descriptions list."""

    description_values: list[DescriptionValues] = Field(
        default_factory=list,
        description=(
            "Columns whose description lists the values they hold. Empty when none do."
        ),
    )


class FkHitSelection(BaseModel):
    """LLM output: selects the best matching Column hit from a VDB result list."""

    model_config = ConfigDict(extra="forbid")

    selected_id: str | None = Field(
        ...,
        description=(
            "The column_id of the candidate that is the primary-key column this FK "
            "references, exactly as shown in the candidate list. "
            "Return null if none of the candidates are a confident match."
        ),
    )
    rationale: str = Field(
        default="",
        description=(
            "One sentence on why the selected candidate is the referenced key, "
            "citing the names, descriptions or values that decided it."
        ),
    )


class ExtensionParentSelection(BaseModel):
    """LLM output: the table another table extends, or null when none."""

    model_config = ConfigDict(extra="forbid")

    parent_table_id: str | None = Field(
        ...,
        description=(
            "The table_id of the candidate whose rows this table's primary key "
            "identifies, exactly as shown in the candidate list. Return null when "
            "the table is an entity of its own or no candidate is a confident match."
        ),
    )
    rationale: str = Field(default="")


class FkMeaningJudgement(BaseModel):
    """LLM output: whether an inferred FK refers to its target, judged by meaning."""

    model_config = ConfigDict(extra="forbid")

    references: bool = Field(
        ...,
        description=(
            "True when each value of the source column identifies one row of the "
            "target table, the way a foreign key does."
        ),
    )
    rationale: str = Field(default="")


class SemanticFkJoinDefaultSelection(BaseModel):
    """LLM output selecting one relationship as the default join between two tables."""

    model_config = ConfigDict(extra="forbid")

    selected_relationship_id: str | None = Field(
        ...,
        description=(
            "The exact relationship_id of the relationship that best represents "
            "the default join between the supplied tables, or null when uncertain."
        ),
    )
    rationale: str = Field(default="")


# ---------------------------------------------------------------------------
# Table-derived SqlAttribute extraction
# ---------------------------------------------------------------------------


class SqlAttributeProposal(BaseModel):
    """LLM output: one derived business metric built from table columns."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        description=(
            "A realistic natural-language question a business user would ask "
            'that this metric answers (e.g. "What is the profit margin?").'
        ),
    )
    name: str = Field(
        ...,
        description=(
            "User-friendly metric name with spaces between words "
            "(e.g. Net Revenue, Profit Margin)."
        ),
    )
    description: str = Field(
        ...,
        description="Short business definition of this metric.",
    )
    expression: str = Field(
        ...,
        description=(
            "A valid SQL SELECT statement that computes the metric using "
            "qualified column references (schema.table.column). "
            "Must reference columns from the provided table only."
        ),
    )


class SqlAttributeExtractionResult(BaseModel):
    """LLM output: derived metrics for a single table."""

    model_config = ConfigDict(extra="forbid")

    metrics: list[SqlAttributeProposal] = Field(
        default_factory=list,
        description=(
            "Non-trivial derived business metrics that combine two or more columns. "
            "Return an empty list when no meaningful metrics can be derived. "
            "Only include metrics that are genuinely useful for business analysis."
        ),
    )
