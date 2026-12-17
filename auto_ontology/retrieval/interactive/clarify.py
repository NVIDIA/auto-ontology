# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Clarification-turn orchestration.

Decides whether to ask the user a clarification question before writing SQL,
using the external knowledge matched to the question (entity_resolution.py,
kb_coverage.py) and what the semantic layer defines for it (semantic_probe.py)
as inputs. This module owns "given what's known, should we ask, and what".
"""

from __future__ import annotations

import logging
import re
from typing import Optional, TYPE_CHECKING

from auto_ontology.utils.llm_invoke import safe_invoke_text

from .entity_resolution import ground_question_in_kb
from .kb_coverage import _compact_column_meanings, _compact_schema, _parse_kb_entries
from .semantic_probe import semantic_context

if TYPE_CHECKING:
    from .state import InteractiveSessionState

logger = logging.getLogger(__name__)

# Regex for detecting calculation-context queries.
# Covers: calculate/calculated/calculation, compute/computed/computation, derive/derived/derivation.
_CALC_TRIGGER = re.compile(r"\b(calculat|comput|deriv)", re.IGNORECASE)
_STUCK_PHRASES = frozenset(
    [
        "out of scope",
        "not certain",
        "uncertain",
        "cannot answer",
        "can't answer",
        "unable to answer",
        "not able to answer",
    ]
)

_CLARIFY_PROMPT = """\
You are deciding whether to ask the user a clarification question before writing SQL.

Database schema:
{db_schema}

Relevant external knowledge:
{relevant_knowledge}

User question: {question}

Prior clarifications (Q&A):
{history}

Topics already asked about that went UNANSWERED:
{unanswered_topics}

Formulas or conditions whose exact specification may still be missing, most critical first:
{incomplete_formulas_note}

{semantic_context}Clarification questions you can still ask: {turns_remaining}

RULES:
1. Ask only about what the schema, external knowledge, semantic layer and prior answers don't settle: undefined terms, missing formulas or thresholds, unclear grouping or limits. Never ask the user where something is stored; resolve that from the schema, and pick between similar columns yourself.
2. If the question doesn't say what to show, ask in your first question which fields each result should show, how to order them and how many to return.
3. One topic per question. You may add one short part about the same topic, such as how missing values or repeats are handled.
4. Ask the most SQL-changing item first. Don't repeat a question the user couldn't answer; you may rephrase it once.
5. Output PROCEED only when you can write correct SQL and every item in the missing-specification list above is settled by the schema, external knowledge, semantic layer or prior answers.
6. For a missing formula or condition in that list, ask one neutral question about the part that is actually missing — the operation, a constant, or which named standard or definition governs it. You may propose a candidate formula or constant for the user to confirm, but must not assume it or treat it as settled until the user accepts it. Do not re-ask a choice the user has explicitly delegated to you.

Output PROCEED or ASK: <question>:"""


_SORT_DIRECTION = re.compile(
    r"\b(asc\b|desc\b|ascending|descending|"
    # bare high/low etc. only count when followed by "first" — otherwise they're adjectives
    r"high(est)?\s+first|low(est)?\s+first|"
    r"larg(est)?\s+first|small(est)?\s+first|"
    r"best\s+first|worst\s+first|"
    r"increasing order|decreasing order|"
    r"top \d|bottom \d|"
    r"from (high(est)?|low(est)?|larg(est)?|small(est)?|best|worst)|"
    r"(high(est)?|low(est)?|larg(est)?|small(est)?|worst|best)\s+to\s+"
    r"(high(est)?|low(est)?|small(est)?|larg(est)?|worst|best))\b",
    re.IGNORECASE,
)

_DEFAULT_SORT_HINT = (
    "DefaultSort: a primary output metric is the metric most central to the query, "
    "typically the one used in a filter condition, computed by a formula, or "
    "aggregated in a breakdown (e.g. COUNT, SUM, AVG, ratio, score, cost, fee, or "
    "duration). Identify if such a metric exists for this Question. If it exists, "
    "prefer ORDER BY that metric DESC — unless the question explicitly requests "
    "ascending/lowest-first order, orders by a rank number (1, 2, 3), or orders "
    "chronologically by a date/year/month dimension, in which case use ASC. Do NOT "
    "use ASC merely because the metric is a cost, fee, time, or error rate. Do NOT "
    "add secondary tie-breaker columns to ORDER BY unless the question or evidence "
    "explicitly specifies a tie-breaker. When ordering DESC by a computed or "
    "nullable metric, filter out rows where the metric's required input columns are "
    "NULL (or use DESC NULLS LAST if the question explicitly asks to include all "
    "entities even with missing/gap data) so NULL values never appear at the top. "
    "If no metric or aggregate is present and the output is only a flat list of "
    "entity identifiers, order by the identifier ASC or omit ORDER BY."
)


def should_inject_default_sort(question: str) -> bool:
    """Inject the default DESC sort hint unless the question already specifies a direction.

    When an explicit direction is present (ascending/descending/highest first/etc.) the hint
    would create a contradictory signal, so we suppress it. In all other cases the hint is
    safe — its text is self-limiting ("when results include a computed score or metric",
    "does not suggest ascending order", "if no single metric is clearly primary, do not add
    an ORDER BY").
    """
    return not bool(_SORT_DIRECTION.search(question))


def _last_answer_is_stuck(history: list[dict]) -> bool:
    if not history:
        return False
    last_answer = history[-1].get("a", "").lower()
    return any(phrase in last_answer for phrase in _STUCK_PHRASES)


def _ground_working_question(session: "InteractiveSessionState") -> None:
    """Match the working question against the external knowledge, once per question.

    Replaces session._grounded_knowledge and adds new entries to
    session.cumulative_grounded_knowledge, each annotated with the question it
    was matched from.
    """
    relevant_knowledge, entry_to_original_terms = ground_question_in_kb(
        session.working_question,
        session.external_kb,
        session.external_kb_children_map,
    )
    # Always replace with the fresh KB result — never carry stale content forward.
    session._grounded_knowledge = relevant_knowledge
    session._grounded_knowledge_for = session.working_question
    if not relevant_knowledge:
        return
    existing = _parse_kb_entries(session.cumulative_grounded_knowledge)
    for name, text in _parse_kb_entries(relevant_knowledge).items():
        if name in existing:
            continue
        matched_from = entry_to_original_terms.get(name, [])
        if matched_from:
            first_nl = text.index("\n") if "\n" in text else len(text)
            text = (
                text[:first_nl]
                + f"\n# matched from: {', '.join(matched_from)}"
                + text[first_nl:]
            )
        session.cumulative_grounded_knowledge = (
            session.cumulative_grounded_knowledge + "\n" + text
            if session.cumulative_grounded_knowledge
            else text
        )


def _schema_overview(session: "InteractiveSessionState") -> str:
    """The tables and columns shown to the decide-LLM."""
    if session.column_meanings:
        return _compact_column_meanings(session.column_meanings)
    return _compact_schema(session.db_schema)


def should_clarify(
    session: "InteractiveSessionState",
    llm,
) -> tuple[bool, Optional[str]]:
    """Return (True, question) to ask, or (False, None) to proceed to SQL."""

    def _fmt_turn(h: dict) -> str:
        a = h["a"]
        stuck = any(phrase in a.lower() for phrase in _STUCK_PHRASES)
        label = " [UNANSWERED — user could not clarify]" if stuck else ""
        return f"Q: {h['q']}\nA: {a}{label}"

    history_text = "\n".join(_fmt_turn(h) for h in session.clarify_history) or "None"

    unanswered = [
        h["q"]
        for h in session.clarify_history
        if any(phrase in h["a"].lower() for phrase in _STUCK_PHRASES)
    ]
    unanswered_topics_text = (
        "\n".join(f"- {q}" for q in unanswered) if unanswered else "None"
    )

    if session._grounded_knowledge_for != session.working_question:
        _ground_working_question(session)
    if session._semantic_context_for != session.working_question:
        session._semantic_context = semantic_context(
            session.working_question, session.db_name
        )
        session._semantic_context_for = session.working_question

    grounded_knowledge_for_prompt = session._grounded_knowledge or "None"
    logger.debug(
        "Clarify — feeding to decide-LLM | relevant_knowledge (%d chars): %r",
        len(grounded_knowledge_for_prompt),
        grounded_knowledge_for_prompt[:300],
    )

    # Turn-0 scan: run completeness before any Q&A to surface missing formulas.
    if (
        not session.clarify_history
        and not session.incomplete_formula_terms
        and session._grounded_knowledge
    ):
        from .completeness import detect_incomplete_formulas

        gaps = detect_incomplete_formulas(
            session.working_question,
            last_turn=None,
            relevant_knowledge=session._grounded_knowledge,
            current_gaps=[],
            llm=llm,
        )
        if gaps:
            session.incomplete_formula_terms = gaps
            logger.info("Completeness (turn-0 scan) — gaps: %s", gaps)

    if session.incomplete_formula_terms:
        incomplete_formulas_note = "\n".join(
            f"- {term}: {missing}" for term, missing in session.incomplete_formula_terms
        )
    else:
        incomplete_formulas_note = "None"

    turns_used = len(session.clarify_history)
    turns_remaining = session.max_clarify_turns - turns_used

    prompt = _CLARIFY_PROMPT.format(
        db_schema=_schema_overview(session),
        relevant_knowledge=grounded_knowledge_for_prompt,
        question=session.working_question,
        history=history_text,
        unanswered_topics=unanswered_topics_text,
        incomplete_formulas_note=incomplete_formulas_note,
        semantic_context=session._semantic_context,
        turns_remaining=max(turns_remaining, 0),
    )
    response = safe_invoke_text(llm, prompt).strip()

    if response.upper().startswith("ASK:"):
        question = response[4:].strip()
        logger.info(
            "Clarify — DECISION: ASK  (history len=%d)", len(session.clarify_history)
        )
        return True, question

    # Malformed-response fallback: the decide-LLM is instructed to return exactly
    # "ASK: <question>" or "PROCEED", so anything else is a parsing failure, not
    # a real verdict. Defaulting to PROCEED on malformed output risks silently
    # skipping a real clarifying question, so treat a short response containing
    # a "?" as a dropped "ASK:" prefix and ask it verbatim. The length cap avoids
    # misfiring on longer off-format text (e.g. stray reasoning) that happens to
    # contain a question mark without actually being a question to ask.
    if "?" in response and len(response) < 300:
        logger.warning(
            "Clarify — DECISION: malformed response treated as ASK (%r)", response
        )
        return True, response

    logger.info(
        "Clarify — DECISION: PROCEED  (history len=%d)", len(session.clarify_history)
    )
    return False, None


def refresh_grounded_knowledge(session: "InteractiveSessionState") -> None:
    """Run KB coverage without making a clarification decision.

    Updates session._grounded_knowledge and session.cumulative_grounded_knowledge so Evidence
    generation has current KB context. Used in Phase 2 where clarification questions
    are not allowed but KB grounding is still needed.
    """
    if session._grounded_knowledge_for == session.working_question:
        logger.info("Clarify — KB already current for Phase 2 question (cached)")
        return
    _ground_working_question(session)
