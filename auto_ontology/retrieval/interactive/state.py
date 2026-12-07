# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .types import InteractivePhase


@dataclass
class InteractiveSessionState:
    session_id: str
    task_id: str
    db_name: str
    db_schema: str
    external_kb: str
    original_question: str
    working_question: str
    max_clarify_turns: int = 5
    # JSON object "db|table|column" -> meaning. When set, the clarify prompt
    # lists tables and columns from it instead of from db_schema.
    column_meanings: str = ""
    clarify_history: list[dict] = field(default_factory=list)  # [{"q": ..., "a": ...}]
    phase: InteractivePhase = InteractivePhase.ROUND1_CLARIFY
    prior_round_sql: Optional[str] = None
    prior_round_question: Optional[str] = None  # working_question at round-1 submit
    latest_feedback: Optional[str] = None  # message from the external submit service
    path_state: dict = field(default_factory=dict)  # durable across Auto Ontology calls
    _pending_question: Optional[str] = (
        None  # last AskUserAction (for apply_user_answer)
    )
    _grounded_knowledge: Optional[str] = (
        None  # relevant KB text extracted during coverage check
    )
    _grounded_knowledge_for: Optional[str] = (
        None  # working_question when _grounded_knowledge was set
    )
    prior_round_grounded_knowledge: str = ""  # snapshot of cumulative_grounded_knowledge at round-1 PROCEED, carried into round 2
    cumulative_grounded_knowledge: str = ""  # union of all _grounded_knowledge values seen this phase (never replaced, only grows)
    incomplete_formula_terms: list = field(
        default_factory=list
    )  # [(term, what_is_missing)]
    # Normalized (lowercased) incomplete-formula terms the forced-question guard
    # (clarify.py's never-asked override) has already generated a question for.
    # Checked directly instead of only inferring "already asked" from lexical
    # overlap with past question text — the forced question deliberately
    # paraphrases the term into business language (see _FORCED_QUESTION_PROMPT),
    # so a term like a snake_case column name or hyphenated join phrase can
    # legitimately never appear verbatim in its own generated question, which
    # made the overlap-only check re-fire on the same term turn after turn.
    _forced_terms_asked: set[str] = field(default_factory=set)
    external_kb_children_map: dict[str, list[str]] = field(
        default_factory=dict
    )  # parent entry name → [full child texts]
    # Whether the SQL the grader saw on the last non-debug submit returned
    # ``"float"`` or ``"decimal"`` (None: neither). Recorded after order
    # stabilization, which can change the type. The debug retry uses the other one.
    first_submit_numeric_kind: Optional[str] = None
    # Type-blind digest of the result *before* that stabilization. The debug
    # retry compares it with its own pre-stabilization values and flips the
    # numeric type only when they still match.
    first_submit_values_digest: Optional[str] = None
    # The SQL `step` last returned to the grader. Numeric-type alignment and
    # order stabilization rewrite it after generation, so it can differ from
    # ``path_state["sql_code"]``.
    last_submitted_sql: str = ""
    scalar_hint: bool = (
        False  # True when output type is detected as scalar (one-way: False→True only)
    )
    # Opt-in for callers graded by a checker that compares rounded numbers with
    # ``==`` (BIRD-Interact): keep float casts on the numeric side and let the one
    # debug retry switch float <-> numeric output. Off for everyone else.
    numeric_type_alignment: bool = False
    # Opt-in for callers whose checker compares result columns (BIRD-Interact):
    # SQL generation projects only the requested columns, in the asked order.
    shorten_answer: bool = False
    # Callers that already refine evidence can disable the text-to-SQL graph's
    # second evidence-refinement pass.
    skip_evidence_refinement: bool = False
    # What the semantic layer defines for the question and how its tables join
    # (semantic_probe.py), rendered for _semantic_context_for.
    _semantic_context: str = ""
    _semantic_context_for: Optional[str] = None
    data_retriever: Any = None
    semantic_retriever: Any = None
    connectors: list = field(default_factory=list)
