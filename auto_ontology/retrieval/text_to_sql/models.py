# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Annotated


# ==================== TYPE ALIASES ====================

NonEmptyStr = Annotated[str, Field(min_length=1, description="Non-empty string")]

NonEmptyStrList = Annotated[
    list[str], Field(min_length=1, description="Non-empty list of strings")
]


class StrictModel(BaseModel):
    """Base model with strict validation settings."""

    model_config = ConfigDict(
        extra="forbid",  # forbid extra fields
        validate_assignment=True,  # re-check on assignment
        str_min_length=1,  # all strings must be non-empty by default
    )


class ColumnAttributeSpec(BaseModel):
    """Typed result for a ColumnAttribute hit from the semantic VDB."""

    source_column: str
    name: str
    display_name: str = ""
    datatype: str = ""
    description: str | None = None


class CandidateFilterModel(BaseModel):
    """LLM structured output for intent-based candidate filtering."""

    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(..., description="Brief reasoning (1-2 sentences max).")
    best_id: str | None = Field(
        ...,
        description="ID of the single best candidate that matches the user's intent. Null if none match.",
    )


class CustomAnalysisFilterModel(BaseModel):
    """LLM structured output for filtering custom analysis candidates by relevance."""

    model_config = ConfigDict(extra="forbid")

    kept_ids: list[str] = Field(
        ...,
        description="IDs of custom analyses that are relevant to the user's question. Empty list if none are relevant.",
    )


class CombinedCandidateFilterModel(BaseModel):
    """LLM structured output for filtering both custom analyses and SQL attributes in one call."""

    model_config = ConfigDict(extra="forbid")

    custom_analysis_ids: list[str] = Field(
        ...,
        description="IDs of custom analyses to KEEP. Empty list if none are relevant.",
    )
    sql_attribute_ids: list[str] = Field(
        ...,
        description="IDs of SQL attributes to KEEP. Empty list if none are relevant.",
    )


class FollowUpResolutionModel(StrictModel):
    """Contextualize the current user question against completed prior turns."""

    is_follow_up: bool = Field(
        ...,
        description="Whether the current question depends on prior conversation context.",
    )
    standalone_question: NonEmptyStr = Field(
        ...,
        description=(
            "A complete standalone question. It must equal the current question "
            "when the question is independent."
        ),
    )


def is_placeholder_string(text: str) -> bool:
    """Whether *text* is an ellipsis stub, not real content.

    A bare ``...`` (or a couple of dots) satisfies a minimum length
    but states nothing. An empty or whitespace-only string is a stub
    too. Shared by the ``SQLGenerationModel`` validator below and the
    agent's synthesis-off path, so the two agree on what counts as a
    stub.
    """
    stripped = (text or "").strip()
    return stripped in ("...", "…", "..", ".") or (
        len(stripped) <= 3
        and not stripped.isalnum()
        and set(stripped) <= {".", "…", " "}
    )


class SQLGenerationModel(StrictModel):
    """Model for SQL generation without formatting requirements.

    This model is used by SQL generation agents to return structured SQL data.
    Formatting is handled separately by ``format_and_respond``.
    """

    # Field order matters: the LLM fills fields sequentially, so ``thought``
    # comes first and settles the approach before the clean output fields.
    #
    # This note is a comment, not part of the docstring, because the docstring
    # is the tool description the model reads. Worded as "``thought`` comes
    # first to drain reasoning", it asked the model to write its reasoning out,
    # and Claude Opus 5.5, which thinks before it answers, refused every such
    # request (finish_reason content_filter, no tool call), so SQL generation
    # never returned a query.
    thought: str = Field(
        ...,
        description=(
            "Briefly explain the SQL approach and explicitly state every assumption "
            "made where the user's request or available schema does not uniquely "
            "determine the query. Do not omit assumptions. For each of the following "
            'that applies, state the choice AND the reason ("X, because Y"): '
            "(1) time window — the concrete boundary for any vague/relative time "
            "phrase (e.g. 'recently'); (2) zero/missing values — whether zero-count "
            "or NULL groups are included, excluded, or coerced to 0, and how any "
            "division guards against a zero denominator; (3) ties — what breaks a "
            "tie in a ranking/superlative query. If none were needed, state that "
            "explicitly."
        ),
    )
    sql_code: NonEmptyStr = Field(
        ...,
        description=(
            "The complete, executable SQL query. No comments, no delimiters, no explanation."
        ),
    )
    response: NonEmptyStr = Field(
        ...,
        description=(
            "User-facing summary in plain English (2-4 sentences): describe what "
            "is being calculated, which tables and columns are used, any filters "
            "or time windows applied, and the grouping/ordering. Refer to tables "
            "and columns by their human-readable names. "
            "Do NOT include SQL and code fences "
            "identifiers like 'schema.table', reasoning, self-corrections, "
            "formatting notes, or internal thoughts."
        ),
    )

    @field_validator("sql_code", "response")
    @classmethod
    def reject_placeholder_strings(cls, v: str, info) -> str:
        """Block LLM stubs like literal '...' that satisfy min length but are not valid output."""
        if is_placeholder_string(v):
            raise ValueError(
                f"{info.field_name!r} must be real content, not an ellipsis placeholder. "
                "sql_code must be the full executable statement; response must be a real explanation."
            )
        return v
