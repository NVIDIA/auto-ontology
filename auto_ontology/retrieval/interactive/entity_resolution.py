# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""External-knowledge grounding for the clarify decision.

The question is matched against the external knowledge as a whole: what the
semantic layer defines for it comes from semantic_probe.py, and which of its
terms are still unclear is left to the clarify decision. KB coverage itself
lives in kb_coverage.py; clarification-turn orchestration lives in clarify.py.
"""

from __future__ import annotations

from .kb_coverage import _filter_covered_by_external_knowledge

_FILLER = frozenset(
    [
        # SQL aggregation / math
        "average",
        "median",
        "mean",
        "count",
        "total",
        "sum",
        "min",
        "max",
        "number",
        "value",
        "measure",
        "metric",
        "level",
        "score",
        "ratio",
        "rate",
        "index",
        "indicator",
        "standard",
        "deviation",
        "percentage",
        "column",
        # Schema-structural words
        "name",
        "type",
        "id",
        "key",
        "code",
        "label",
        "category",
    ]
)

# Structural connectives — always stripped from anywhere in the phrase,
# never counted toward the filler threshold (unlike _FILLER words).
# e.g. "number of records" → ["number", "records"] before threshold check.
_CONNECTIVES = frozenset(["of", "by"])


def ground_question_in_kb(
    question: str,
    formatted_kb: str,
    children_map: dict[str, list[str]] | None = None,
) -> tuple[str, dict[str, list[str]]]:
    """Return (relevant_knowledge_text, entry_to_original_terms) for *question*.

    relevant_knowledge_text holds the external-knowledge entries the question
    needs; entry_to_original_terms maps each one to the question, for
    cumulative_grounded_knowledge. Both are empty when there is no KB.
    """
    if not formatted_kb or not question.strip():
        return "", {}
    _, relevant_knowledge_text, entry_to_original_terms = (
        _filter_covered_by_external_knowledge(
            [question], formatted_kb, question, children_map
        )
    )
    return relevant_knowledge_text, entry_to_original_terms
