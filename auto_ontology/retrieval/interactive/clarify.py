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

from .entity_resolution import _CONNECTIVES, _FILLER, ground_question_in_kb
from .kb_coverage import _compact_column_meanings, _compact_schema, _parse_kb_entries
from .semantic_probe import semantic_context

if TYPE_CHECKING:
    from .state import InteractiveSessionState

logger = logging.getLogger(__name__)

# Regex for detecting calculation-context queries.
# Covers: calculate/calculated/calculation, compute/computed/computation, derive/derived/derivation.
_CALC_TRIGGER = re.compile(r"\b(calculat|comput|deriv)", re.IGNORECASE)

# Shared tokenizer for the "was this term already asked about" check below.
# Splits on any run of non-word characters (whitespace, slashes, hyphens, etc.),
# so "X-to-Y join" and "X to Y join" tokenize identically. Used on both the
# incomplete-formula term and past clarify-history question text — they must
# share one normalization pipeline, or terms containing punctuation the two
# sides split differently on can never register as "already asked".
_TOKEN_SPLIT = re.compile(r"[^\w]+")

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

Formulas or conditions whose exact specification is still missing, ranked most-critical first (ask about the first unasked item before proceeding):
{incomplete_formulas_note}

{semantic_context}Clarification questions you can still ask: {turns_remaining}

{sort_direction_note}

STRICT RULES — follow every one of these exactly:
1. NEVER ask where data is stored. Do not ask about or mention the words 'tables', 'columns', 'data', 'schema' or SQL structure. If a term from history or external knowledge maps to a schema column by name or meaning (column names may differ in casing), resolve it from the schema without asking. BAD: "Which column stores quality X?"  GOOD: or "What is the exact formula for quality X?". The user has explicit instructions to not "answer any questions about the underlying database schema (including table or column names)".
2. Only ask for information not provided by the schema, relevant external knowledge, the semantic layer, history, or scientific tautologies: undefined terms, acronyms, or exact formulas missing from all of them. A metric being NAMED in external knowledge does NOT mean its computation formula is known — if the exact formula for computing a metric from database columns is not explicitly stated anywhere, ask for it.
3. If the question is vague about what to output (e.g., "show relevant metrics", "summarize your findings", "show the top results", "show basic information", "show some info", "show their details", "key details", "a report", "a summary", or "I need a list of <entities>" without naming which specific attributes or metrics to display) and the prior clarifications have not settled it, make this your first question. Cover the whole output in that one question: which fields or metrics to show for each result, what one result stands for and what it is grouped by or compared with, how many results to return (for example what "top" means), and how to order them.
4. Do not ask the exact same question about a topic the user could not answer (listed under "Topics already asked about that went UNANSWERED"). If no other unresolved terms or formulas persist, you MAY revisit an unanswered topic from a different angle — e.g. if asking for a formula went unanswered, try asking for a description of the concept instead. You MAY also ask follow-up questions on topics the user DID answer (e.g. when they say "X is calculated by combining Y and Z", you can ask for the exact formula for X).
5. If terms of the question do not have satisfactory definitions in the prior clarifications, relevant knowledge, the semantic layer, or db_schema, ask about them one at a time.
6. Suggested format for questions: "As a metric, what does [TERM] measure and what is its exact formula?" Always name the exact term from the ambiguity you are trying to resolve in your question.
7. Pick the most semantically appropriate column yourself when the schema has similar options — do not ask the user to choose.
8. If anything else in the user's question seems unclear, you may ask about it - for example, ambiguous grouping term, thresholds, unspecified limits, normalization methods, or preferred output format.
9. Each question covers exactly one topic: one term, one formula, or the output described in rule 3. It may have up to three short parts about that same topic, for example a formula together with whether entries with a missing value count as 0 or are left out, and whether repeated items are counted once or every time they appear. Never combine unrelated topics in one question, because the user answers only one topic per question.
10. Questions are limited (see "Clarification questions you can still ask"). Ask first about what would change the SQL most: the output in rule 3 and missing formulas or thresholds. Edge cases such as ties, missing values (count as 0 or leave those entries out), repeated items (count once or every time) or letter case come last, and are best folded into the question about the term they belong to. With one question left, ask about the single most critical unresolved item.
11. Output PROCEED only when ALL of the following hold: (a) you have enough information to write correct SQL, AND (b) every term of the question is defined by the schema, external knowledge, the semantic layer, prior clarifications or the working question itself, or is already in the unanswered topics list, AND (c) "Formulas or conditions whose exact specification is still missing" lists "None". If any condition fails, ASK about the most critical unresolved item before proceeding.
12. Unless the question or the prior clarifications already settle the output, ask about the whole output in your first question: which fields each result should show; what one result stands for and what it is grouped by or compared with (for example one row per fund or per category and year, or which group counts as the "peers" or the "average" the question compares against); how the results are ordered; and how many to return. Leave out any part the question already states. Add it as the last part of the question about the most critical unresolved term, for example "... And for the result: which fields should each fund show, compared with which group of peers, in what order, and all funds or only the top few?", or ask it alone when no term needs asking. Say "fields", never "columns". The output counts as one topic, so this is the one exception to rule 9. Ask it once, and do not output PROCEED before it is settled while questions remain.

Output PROCEED or ASK: <question>:"""

_FORCED_QUESTION_PROMPT = """\
The following output specification is required for a database query but cannot be resolved \
from the schema or external knowledge:

Term: {term}
Why it's needed: {description}

Generate one question to ask the user to clarify this specification. It may have up to \
three short parts about this same term, for example its formula together with whether \
entries with a missing value count as 0 or are left out, and whether repeated items are \
counted once or every time they appear.
Ask about the business concept — what data they want to see — not about database tables or columns.
Output only the question text, nothing else.\
"""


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

    sort_direction_note = (
        ""  # Sort direction is handled by the default DESC hint at SQL gen time.
    )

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
        sort_direction_note=sort_direction_note,
    )
    response = safe_invoke_text(llm, prompt).strip()

    # Guard: override PROCEED if any incomplete term has never been asked about.
    # The decide-LLM may rationalize PROCEED when it can see semantic-layer hints, but a term
    # that hasn't appeared in any past question is genuinely unasked and needs a turn.
    if (
        not response.upper().startswith("ASK:")
        and session.incomplete_formula_terms
        and turns_remaining > 0
    ):
        # Same split regex on both sides (unlike an earlier version of this check,
        # which split the term on whitespace/slash only and the asked-history text
        # on whitespace/slash/any-non-word-char — that asymmetry mashed hyphenated
        # terms like "X-to-Y join" into one token that could never match how the
        # words appear, split apart, in a real sentence).
        asked_tokens = {
            tok.lower()
            for h in session.clarify_history
            for tok in _TOKEN_SPLIT.split(h["q"])
            if tok
        }
        for term, description in session.incomplete_formula_terms:
            term_key = term.strip().lower()
            if term_key in session._forced_terms_asked:
                # Already force-asked this exact term in a prior turn — the LLM's
                # generated question deliberately paraphrases the term into business
                # language (see _FORCED_QUESTION_PROMPT), so lexical overlap with
                # that question is not a reliable "already asked" signal on its own.
                continue
            term_tokens = {
                tok
                for tok in _TOKEN_SPLIT.split(term.lower())
                if tok and tok not in _FILLER and tok not in _CONNECTIVES
            }
            if term_tokens and not (term_tokens & asked_tokens):
                question = _generate_forced_question(term, description, llm)
                session._forced_terms_asked.add(term_key)
                logger.info(
                    "Clarify — DECISION override: ASK (never-asked incomplete term %r)",
                    term,
                )
                return True, question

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


def _generate_forced_question(term: str, description: str, llm) -> str:
    """Generate a targeted clarification question for a term that is both incomplete and unresolvable."""
    prompt = _FORCED_QUESTION_PROMPT.format(term=term, description=description)
    return safe_invoke_text(llm, prompt).strip()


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
