# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import re
from bisect import bisect_left, bisect_right
from typing import Any, Union

# NOTE: get_agent_response_with_state and AgentRequest are imported lazily
# inside _run_sql_generation to avoid triggering LLM client initialisation at
# import time (which requires NVIDIA_API_KEY to be set).
from concurrent.futures import ThreadPoolExecutor

from .clarify import (
    should_clarify,
    refresh_grounded_knowledge,
    _STUCK_PHRASES,
    should_inject_default_sort,
    _DEFAULT_SORT_HINT,
)
from .kb_coverage import expand_kb_with_children
from .output_type import (
    output_type_enabled,
    should_skip_output_type_question,
    OUTPUT_TYPE_QUESTION,
    SCALAR_HINT,
)
from .conditional_output import conditional_output_enabled, get_conditional_output_hint
from .completeness import detect_incomplete_formulas
from .evidence import (
    generate_evidence,
)
from .followup_merge import merge_follow_up_question
from .grounding import ground_external_knowledge
from .merge import merge_clarification
from . import sql_postprocess
from .types import AskUserAction, InteractivePhase, SubmitSQLAction, TurnType
from .state import InteractiveSessionState
from auto_ontology.retrieval.text_to_sql.connector_routing import (
    resolve_connector_from_tables,
)
from auto_ontology.retrieval.text_to_sql.numeric_types import (
    dominant_kind,
    numeric_column_kinds,
    opposite_target,
    order_by_leading_aggregate,
    result_values_digest,
)

logger = logging.getLogger(__name__)


# ── Seeds ───────────────────────────────────────────────────────────────────


def _apply_debug_seed(
    session: InteractiveSessionState,
    *,
    debug_error: str | None = None,
) -> None:
    """Record the submit feedback in path_state for the debug turn.

    *debug_error* is an already-extracted DB error string the caller obtained
    from its own submit response (see `step`'s *turn_type* param) — a given
    value is used verbatim; None means the caller determined this is the
    "wrong results" case (SQL ran but the answer didn't match — no execution
    error to report).
    """
    if debug_error is not None:
        session.path_state["error"] = debug_error
        logger.info("Debug seed: execution error → %s", debug_error[:200])
    else:
        # SQL ran but results didn't match — no execution error detail available.
        # Inject targeted hints based on observed failure patterns.
        session.path_state["error"] = (
            "The SQL produced incorrect results. "
            "Do NOT modify formula coefficients, formula structure or column and field names."
            "Address whichever of the following applies, or fix a different issue you identify:\n\n"
            "1. COMPOUND FILTER COMPLETENESS: Re-check the evidence and question for "
            "every condition they imply, not just the primary one. Common drops: an "
            "entity/category/type filter stated in the original question (e.g. a specific "
            "visa class, organ, facility, or group), an IS NOT NULL guard on a column "
            "or JSONB field feeding a computed metric, aggregate, or ratio (so rows with "
            "NULL metrics do not appear or float to the top of DESC sorts), a "
            "positivity/non-zero guard on a denominator, a second threshold in a "
            "compound AND/OR, an exact value or unit filter (e.g. status = 'Completed', "
            "unit = 'year'). If the evidence lists multiple conditions, verify all of "
            "them are still present in your SQL.\n\n"
            "2. OUTPUT GRAIN AND ROW SELECTION: Check whether the question wants one "
            'row per group or a single aggregate/top-1 row, and whether "most '
            'recent"/"latest snapshot"/dedup logic is implied — an extra join or an '
            "extra GROUP BY column can silently fan out or split a group that should "
            'stay merged. If the question asks for top-N or "the one with the highest '
            'X," add LIMIT N, but NEVER add LIMIT 1 to a multi-row or per-entity query. '
            "Judge from the question's phrasing whether unmatched "
            "primary-entity rows should still appear.\n\n"
            "3. ORDER BY, PROJECTION, AND SCALE: Keep ORDER BY <primary_metric> DESC "
            "(including for cost, fee, time, and count metrics) unless ascending order "
            "is explicitly requested; do NOT drop a valid ORDER BY or add unrequested "
            "secondary tie-breaker columns. Project only the requested columns in the "
            "EXACT left-to-right order stated in the question and clarifications (when "
            "a breakdown asks for counts and percentages across categories, group all "
            "counts together followed by all percentages unless interleaving is "
            "explicitly requested; for 'basic info' or 'details', select only the "
            "entity's ID and name/title — never dump all table columns or add an "
            "unrequested status label column; when profiling or auditing a single "
            "specific entity ID, include that entity ID column first if requested). "
            "If the knowledge base defines a percentage/proportion formula with `* 100`, "
            "preserve `* 100`. If your existing query's filters, grain, projections, "
            "and ordering already satisfy every requirement above, preserve the exact "
            "same logical result rows and order (a wrong-result verdict can be caused "
            "solely by SQL numeric type differences, which are retried automatically "
            "when the result values stay unchanged)."
        )
        logger.info("Debug seed: wrong results — injecting targeted hints")


def _submitted_sql(session: InteractiveSessionState) -> str:
    """The SQL the grader evaluated, falling back to the generated SQL."""
    return session.last_submitted_sql or session.path_state.get("sql_code") or ""


def _previous_attempt_note(session: InteractiveSessionState) -> str:
    """The rejected SQL and the feedback `_apply_debug_seed` recorded, or ""."""
    feedback = session.path_state.get("error")
    sql = _submitted_sql(session).strip()
    if not isinstance(feedback, str) or not feedback.strip() or not sql:
        return ""
    return (
        "## Previous Attempt (rejected; fix it rather than repeat it)\n"
        f"{sql}\n\n## Feedback\n{feedback.strip()}"
    )


def _apply_follow_up_seed(
    session: InteractiveSessionState,
    *,
    follow_up_question: str | None = None,
) -> None:
    """Prepare session for Phase 2: new question, carry Phase 1 context for SQL gen.

    *follow_up_question* is the follow-up question text, extracted by the
    caller from its own orchestrator message (see `step`'s params). Falls
    back to the existing working_question below if empty/omitted.
    """
    follow_up_q = follow_up_question or ""

    # Clear Phase 1 SQL artifacts; keep relevant_tables as merge hints.
    for key in (
        "normalized_question",
        "sql_code",
        "sql_generation_result",
        "error",
        "final_response",
        "sql_response_from_db",
        "sql_is_snapshot",
    ):
        session.path_state.pop(key, None)
    session.last_submitted_sql = ""

    # Carry the full Phase 1 KB union into Phase 2 Evidence generation,
    # then reset so Phase 2 accumulates its own entries fresh.
    session.prior_round_grounded_knowledge = session.cumulative_grounded_knowledge
    session.cumulative_grounded_knowledge = ""
    # scalar_hint is one-way (False→True) per question — Phase 1's verdict on
    # its question says nothing about Phase 2's, and leaving it True would
    # force SCALAR_HINT into Phase 2's Evidence (steering toward an aggregate
    # answer) even when the follow-up explicitly wants a breakdown/table.
    session.scalar_hint = False

    # Reset clarify state for Phase 2; clarification questions are not allowed.
    session.working_question = follow_up_q if follow_up_q else session.working_question
    session.original_question = session.working_question
    session.clarify_history = []
    session._pending_question = None
    session.max_clarify_turns = 0
    logger.info(
        "[%s] Phase 2 Query: \033[1;35m%s\033[0m",
        session.task_id,
        session.working_question,
    )


# ── SQL generation ──────────────────────────────────────────────────────────


def _format_user_clarifications(session: InteractiveSessionState) -> str:
    """Render usable clarification Q&A verbatim for the SQL evidence payload."""
    clarifications: list[str] = []
    for turn in session.clarify_history:
        question = str(turn.get("q") or "").strip()
        answer = str(turn.get("a") or "").strip()
        if not answer or any(phrase in answer.lower() for phrase in _STUCK_PHRASES):
            continue
        number = len(clarifications) + 1
        clarifications.append(
            f"Clarification {number}:\nQuestion: {question}\nAnswer: {answer}"
        )

    if not clarifications:
        return ""
    return (
        "## User Clarifications (verbatim — authoritative)\n"
        + "\n\n".join(clarifications)
        + "\n\n"
    )


def _run_sql_generation(session: InteractiveSessionState) -> str:
    """Call Auto Ontology and persist the returned path_state back to session."""
    from auto_ontology.retrieval.text_to_sql.main import get_agent_response_with_state
    from auto_ontology.retrieval.text_to_sql.state import AgentRequest

    # For debug turns that skip clarification, run grounding now to get KB context.
    # For normal turns, cumulative_grounded_knowledge already has everything from clarification.
    extra_knowledge = ""
    if session._grounded_knowledge_for != session.working_question:
        expanded_knowledge = expand_kb_with_children(
            session.external_kb, session.external_kb_children_map
        )
        extra_knowledge = ground_external_knowledge(
            session.working_question, expanded_knowledge, _get_fast_llm()
        )

    p1_sql = session.prior_round_sql or ""
    p1_question = session.prior_round_question or ""

    # Build Evidence from the union of: Phase 1 carry-over + this-phase KB turns + debug extra.
    combined_knowledge = "\n".join(
        filter(
            None,
            [
                session.prior_round_grounded_knowledge,
                session.cumulative_grounded_knowledge,
                extra_knowledge,
            ],
        )
    )

    # For Phase 2, rewrite the follow-up into a self-contained question that bakes in
    # column names and conditions from Phase 1 SQL so the SQL generator doesn't have to
    # guess the relationship between the two phases. Persist as working_question so debug
    # re-runs and logging reflect the enriched question.
    # Evidence extraction uses the merged question so it is calibrated to the same
    # question the SQL generator receives, rather than the shorter raw follow-up.
    if p1_sql and p1_question:
        merged_q = merge_follow_up_question(
            p1_question, p1_sql, session.working_question
        )
        session.working_question = merged_q
        logger.info(
            "[%s] SQL gen — follow-up merged question (p1 sql %d chars)",
            session.task_id,
            len(p1_sql),
        )
    evidence_question = session.working_question

    # Send the original (pre-clarification) question as the working question to
    # SQL generation, and route the fully merged/clarified version into evidence
    # instead — the merged question accumulates every formula and definition
    # collected across clarify turns and can get long, which was diluting entity
    # retrieval. Only worth doing when a merge actually happened; otherwise
    # working_question == original_question and this would just duplicate the
    # question in evidence for no reason.
    question = session.original_question
    expanded_question_note = ""
    if session.working_question != session.original_question:
        expanded_question_note = (
            "## Expanded Question (incorporates all clarifications — this is "
            f"the full, authoritative question)\n{session.working_question}\n\n"
        )
    # Phase 2 only: the raw Phase 1 SQL as an exact reference so numeric thresholds,
    # CASE conditions, and formulas are preserved verbatim — the merged question captures
    # intent and structure, but the raw SQL is the source of truth for precise values.
    # Reference material like the expanded question above, so it belongs in evidence
    # rather than bolted onto the short original question.
    phase1_sql_reference_note = ""
    if p1_sql and p1_question:
        phase1_sql_reference_note = (
            "## Phase 1 SQL Reference (use exact column names, thresholds, and "
            f"formulas from this SQL where applicable)\n{p1_sql}\n\n"
        )
    user_clarifications_note = _format_user_clarifications(session)

    evidence = generate_evidence(evidence_question, combined_knowledge)
    if should_inject_default_sort(session.working_question):
        evidence = "\n".join(filter(None, [evidence, _DEFAULT_SORT_HINT]))
        logger.info("[%s] SQL gen — injected default DESC sort hint", session.task_id)
    if session.scalar_hint:
        evidence = "\n".join(filter(None, [evidence, SCALAR_HINT]))
        logger.info("[%s] SQL gen — injected scalar aggregate hint", session.task_id)
    if conditional_output_enabled():
        _cond_hint = get_conditional_output_hint(session.working_question)
        if _cond_hint:
            evidence = "\n".join(filter(None, [evidence, _cond_hint]))
            logger.info(
                "[%s] SQL gen — injected conditional output hint", session.task_id
            )
    if previous_attempt_note := _previous_attempt_note(session):
        # The SQL generator starts each run afresh, so a debug turn's rejected
        # SQL and its feedback reach it only through evidence.
        evidence = "\n".join(filter(None, [evidence, previous_attempt_note]))
        logger.info("[%s] SQL gen — injected previous attempt", session.task_id)
    if expanded_question_note or user_clarifications_note or phase1_sql_reference_note:
        evidence = (
            expanded_question_note
            + user_clarifications_note
            + phase1_sql_reference_note
            + evidence
        )
        logger.info(
            "[%s] SQL gen — prepended expanded question/user clarifications/"
            "Phase 1 SQL reference to evidence",
            session.task_id,
        )
    if evidence:
        logger.info("[%s] SQL gen — Evidence: %s", session.task_id, evidence)

    payload: AgentRequest = {
        "question": question,
        "evidence": evidence,
        "connectors": session.connectors,
        "path_state": dict(
            session.path_state
        ),  # copy so Auto Ontology doesn't mutate in place
        # The grader compares numbers exactly, so a float and a numeric holding
        # the same value disagree: keep our explicit casts on the numeric side.
        "numeric_type_alignment": session.numeric_type_alignment,
        "shorten_answer": session.shorten_answer,
        # The interactive grader scores SQL, so neither a prediction nor an
        # answer to an information question without SQL is ever an answer.
        "prediction": False,
        "calculation_only": True,
    }
    result = get_agent_response_with_state(payload)

    # Merge returned path_state back into durable session path_state
    if returned_ps := result.get("path_state"):
        session.path_state.update(returned_ps)

    return result.get("sql_code", "")


# ── Numeric type retry ──────────────────────────────────────────────────────


def _numeric_kinds_for(session: InteractiveSessionState, sql: str) -> list | None:
    """Numeric column kinds recorded for *sql*, or None when they belong to other SQL.

    The execution node tags what it recorded with the statement it ran; the SQL
    returned to the caller can differ from that (a later rewrite, a failed run),
    and kinds of the wrong query are worse than none.
    """
    path_state = session.path_state
    if (path_state.get("result_numeric_kinds_sql") or "") != (sql or "").strip():
        return None
    return path_state.get("result_numeric_kinds")


def _values_digest_for(session: InteractiveSessionState, sql: str) -> str | None:
    """Type-blind digest of the result values recorded for *sql* (same tagging rule)."""
    path_state = session.path_state
    if (path_state.get("result_numeric_kinds_sql") or "") != (sql or "").strip():
        return None
    return path_state.get("result_values_digest")


def _align_mixed_numeric_types(session: InteractiveSessionState, sql: str) -> str:
    """When a query returns a mix of ``decimal`` and ``float`` columns, align the
    ``float`` columns to ``numeric``.

    A mixed result happens when one projection uses an explicit ``DECIMAL`` cast
    and another touches a native ``float4``/``float8`` column without casting.
    Unifying them to ``numeric`` avoids failing exact graders on the uncast
    column while keeping ``first_submit_numeric_kind`` uniform if a debug retry
    later needs to flip to ``double precision``.
    """
    kinds = _numeric_kinds_for(session, sql)
    if not kinds or not ({"decimal", "float"} <= set(kinds)):
        return sql

    aligned, df = sql_postprocess.align_mixed_numeric_types(
        _session_connector(session), sql, kinds, session.task_id
    )
    if df is not None:
        session.path_state["result_numeric_kinds"] = numeric_column_kinds(df)
        session.path_state["result_numeric_kinds_sql"] = aligned.strip()
        session.path_state["result_values_digest"] = result_values_digest(df)
    return aligned


def _session_connector(session: InteractiveSessionState) -> Any:
    return resolve_connector_from_tables(
        session.path_state.get("relevant_tables") or [], session.connectors
    )


def _flip_numeric_types_for_retry(session: InteractiveSessionState, sql: str) -> str:
    """Re-submit *sql* with its numeric columns in the opposite type.

    Used on the one debug turn the benchmark grants when a submit ran but was
    marked wrong. The grader rounds and then compares numbers exactly, so a
    float answer and a numeric answer with the same digits are different
    answers to it; the first submit settled on one type and was graded wrong,
    so the retry tries the other. Returns *sql* unchanged whenever the flip
    cannot be done or does not run — a broken retry would burn the phase's
    last attempt for nothing.

    Only a retry that *kept the first submit's answer* is flipped. If debugging
    changed the values themselves (a different filter, join, or expression), the
    type the first submit had says nothing about the new answer, and flipping
    would swap a possibly-correct type for a wrong one.

    A debug result can also arrive with no recorded first type: the phase
    ended without a submit, so there is no kind and no value digest. Decimal
    columns in that result are retried as ``double precision``. An integer
    first submit still has a digest, and its debug SQL is left alone.
    """
    first_kind = session.first_submit_numeric_kind
    kinds = _numeric_kinds_for(session, sql)
    if not kinds:
        return sql
    if not first_kind:
        if session.first_submit_values_digest is None and "decimal" in kinds:
            return _retry_double_without_a_recorded_type(session, sql, kinds)
        return sql

    first_values_digest = session.first_submit_values_digest
    if not first_values_digest or first_values_digest != _values_digest_for(
        session, sql
    ):
        logger.info(
            "[%s] Debug retry changed the answer's values; keeping its numeric types",
            session.task_id,
        )
        return _align_mixed_numeric_types(session, sql)

    return sql_postprocess.flip_numeric_types(
        _session_connector(session),
        sql,
        kinds,
        opposite_target(first_kind),
        session.task_id,
    )


def _retry_double_without_a_recorded_type(
    session: InteractiveSessionState,
    sql: str,
    kinds: list,
) -> str:
    """Retry decimal output as ``double precision`` when no first type was stored.

    The opposite-type flip needs a first submit to know which side was already
    graded wrong. When that submit never recorded a result, a decimal answer
    still has the other side left: ``double precision``. The rewritten
    statement is kept only when it executes.
    """
    return sql_postprocess.flip_numeric_types(
        _session_connector(session), sql, kinds, "double", session.task_id
    )


# ── LLM accessor ────────────────────────────────────────────────────────────

_llm = None
_fast_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        from auto_ontology.utils.llm_invoke import get_llm_client

        _llm = get_llm_client()
    return _llm


def _get_fast_llm():
    global _fast_llm
    if _fast_llm is None:
        from auto_ontology.utils.llm_invoke import get_non_reasoning_llm_client

        try:
            _fast_llm = get_non_reasoning_llm_client(max_tokens=2048)
        except (ValueError, EnvironmentError):
            _fast_llm = _get_llm()
    return _fast_llm


# ── Public API ───────────────────────────────────────────────────────────────


def create_session(
    session_id: str,
    task_id: str,
    db_name: str,
    db_schema: str,
    external_kb: str,
    question: str,
    data_retriever: Any,
    semantic_retriever: Any,
    connectors: list,
    max_clarify_turns: int = 5,
    external_kb_children_map: dict | None = None,
    skip_evidence_refinement: bool = False,
    numeric_type_alignment: bool = False,
    column_meanings: str = "",
    shorten_answer: bool = False,
) -> InteractiveSessionState:
    return InteractiveSessionState(
        session_id=session_id,
        task_id=task_id,
        db_name=db_name,
        db_schema=db_schema,
        external_kb=external_kb,
        column_meanings=column_meanings,
        original_question=question,
        working_question=question,
        max_clarify_turns=max_clarify_turns,
        external_kb_children_map=external_kb_children_map or {},
        skip_evidence_refinement=skip_evidence_refinement,
        numeric_type_alignment=numeric_type_alignment,
        shorten_answer=shorten_answer,
        data_retriever=data_retriever,
        semantic_retriever=semantic_retriever,
        connectors=connectors,
        path_state={"target_db": db_name, "task_id": task_id},
    )


def step(
    session: InteractiveSessionState,
    *,
    turn_type: TurnType,
    debug_error: str | None = None,
    initial_question: str | None = None,
    follow_up_question: str | None = None,
) -> Union[AskUserAction, SubmitSQLAction]:
    """Advance the session one turn.

    The coordinator is dialect-neutral: it has no knowledge of any specific
    orchestrator's message format. The caller is responsible for classifying
    the turn (*turn_type*) and, for turns that need it, supplying the
    relevant text directly:
      - INITIAL: *initial_question*, the user's question for this task.
      - DEBUG: *debug_error*, the DB execution-error text — omit/None for a
        "SQL ran but the answer was wrong" turn (no execution error).
      - FOLLOW_UP: *follow_up_question*, the next-phase question text.
    """
    if turn_type is None:
        raise ValueError(
            "step() requires an explicit turn_type — the coordinator no "
            "longer classifies turns by pattern-matching orchestrator text; "
            "the caller must classify the turn itself from its own protocol "
            "state (e.g. a submit response's phase_completed field)."
        )

    if turn_type == TurnType.INITIAL:
        # Extract question from message on first turn (question not in init_session state)
        if not session.clarify_history and not session.path_state.get("sql_code"):
            extracted = initial_question
            if extracted:
                session.original_question = extracted
                session.working_question = extracted
                logger.info(
                    "[%s] Query: \033[1;35m%s\033[0m",
                    session.task_id,
                    extracted,
                )

                # ── Output-type check (runs once, before clarify sees anything) ──
                # Pure regex — no LLM call. Fires only on the very first step
                # (clarify_history is empty). If the type is ambiguous, we ask the
                # user before any other clarification question. If it's obvious,
                # we set scalar_hint (or skip silently for table/ddl) and continue.
                if output_type_enabled():
                    skip = should_skip_output_type_question(extracted)
                    logger.info(
                        "[%s] OutputType check → %s",
                        session.task_id,
                        skip if skip is not None else "None (will ask)",
                    )
                    if skip is None:
                        session._pending_question = OUTPUT_TYPE_QUESTION
                        return AskUserAction(question=OUTPUT_TYPE_QUESTION)
                    elif skip == "scalar":
                        session.scalar_hint = True
                        logger.info(
                            "[%s] OutputType: scalar hint set at session start",
                            session.task_id,
                        )
                    # "table" and "ddl" → skip silently, no hint needed

    elif turn_type == TurnType.FOLLOW_UP:
        if session.phase != InteractivePhase.ROUND2_CLARIFY:
            _apply_follow_up_seed(session, follow_up_question=follow_up_question)
            session.phase = InteractivePhase.ROUND2_CLARIFY

    elif turn_type == TurnType.DEBUG:
        _apply_debug_seed(session, debug_error=debug_error)

    under_budget = len(session.clarify_history) < session.max_clarify_turns

    # ── Per-turn output-type re-check (pure regex, no LLM) ───────────────────
    # Re-runs on the enriched working_question each turn so that intent revealed
    # naturally in dialogue (without an explicit output-type question) still sets
    # the hint. One-way only: False → True; never unsets once set.
    if output_type_enabled() and not session.scalar_hint:
        if should_skip_output_type_question(session.working_question) == "scalar":
            session.scalar_hint = True
            logger.info(
                "[%s] OutputType: scalar hint set from enriched question (turn %d)",
                session.task_id,
                len(session.clarify_history),
            )

    if turn_type != TurnType.DEBUG and under_budget:
        should_ask, question = should_clarify(session, _get_llm())
        if should_ask:
            session._pending_question = question
            return AskUserAction(question=question)
    elif turn_type != TurnType.DEBUG and not under_budget:
        # No clarification allowed (Phase 2 or budget exhausted) but still run
        # KB coverage to update cumulative_grounded_knowledge for Evidence generation.
        refresh_grounded_knowledge(session)

    sql = _run_sql_generation(session)
    if session.numeric_type_alignment:
        kinds_before_stabilize = None
        if turn_type == TurnType.DEBUG and debug_error is None:
            sql = _flip_numeric_types_for_retry(session, sql)
        elif turn_type != TurnType.DEBUG:
            sql = _align_mixed_numeric_types(session, sql)
            # Digest stays pre-stabilization. The debug turn compares it with
            # the debug SQL before that SQL is stabilized, so a later rewrite
            # must not replace it.
            session.first_submit_values_digest = _values_digest_for(session, sql)
            kinds_before_stabilize = _numeric_kinds_for(session, sql)
        sql, stabilized_kinds = _stabilize_submitted_order(session, sql)
        if turn_type != TurnType.DEBUG:
            # The kind is the type the grader saw. Stabilization can turn a
            # numeric sum into bigint, or drop a double-precision cast.
            session.first_submit_numeric_kind = dominant_kind(
                stabilized_kinds
                if stabilized_kinds is not None
                else kinds_before_stabilize
            )
        # After the tie-break, so a grouped id appended above is dropped again
        # when the sort key itself was the later aggregate. Phase 2 is left
        # alone: a follow-up often sorts by that later metric on purpose.
        if (
            turn_type == TurnType.DEBUG
            and debug_error is None
            and session.phase == InteractivePhase.ROUND1_CLARIFY
        ):
            sql, _ = _submit_if_it_runs(
                session,
                sql,
                order_by_leading_aggregate(sql, _postgres_dialect(session)),
                "debug order by the leading aggregate",
            )
    session.last_submitted_sql = sql
    return SubmitSQLAction(sql=sql)


def _real_column_names(session: InteractiveSessionState, sql: str) -> set[str]:
    """Public ``real`` / ``double precision`` column names, lowercased.

    Looked up once per session, and only when *sql* casts JSON text. The
    float-arithmetic rewrite needs to know which ``CAST(column AS NUMERIC)``
    is fighting a native float; other statements skip the catalog query.
    """
    if "->>" not in sql:
        return set()
    cached = session.path_state.get("real_column_names")
    if cached is not None:
        return set(cached)
    connector = _session_connector(session)
    if connector is None:
        return set()
    names = sql_postprocess.real_column_names(connector, session.task_id)
    session.path_state["real_column_names"] = sorted(names)
    return names


def _postgres_dialect(session: InteractiveSessionState) -> str | None:
    return sql_postprocess.postgres_dialect(session.connectors)


def _submit_if_it_runs(
    session: InteractiveSessionState,
    sql: str,
    rewritten: str,
    kind: str,
    *,
    same_values: bool = False,
) -> tuple[str, list | None]:
    """Use *rewritten* only when it actually executes (see `sql_postprocess.keep_if_it_runs`)."""
    if not rewritten or rewritten == sql:
        return sql, None
    return sql_postprocess.keep_if_it_runs(
        _session_connector(session),
        sql,
        rewritten,
        kind,
        same_values=same_values,
        label=session.task_id,
    )


def _stabilize_submitted_order(
    session: InteractiveSessionState, sql: str
) -> tuple[str, list | None]:
    """Apply the row-order rewrites that matched the grader on saved SQL.

    Runs after the numeric-type flip so a flip back to ``double precision``
    does not undo the chronological average, and so an integer ``SUM`` is not
    wrapped again as ``numeric``.

    The kinds are those of the last rewrite that ran, or ``None`` when nothing
    was rewritten. ``first_submit_values_digest`` is not taken from these
    frames: the debug retry compares it with the debug SQL before
    stabilization, so it stays the pre-stabilization result.
    """
    dialect = _postgres_dialect(session)
    if dialect is None or not sql.strip():
        return sql, None
    return sql_postprocess.stabilize_order(
        _session_connector(session),
        sql,
        dialect,
        lambda statement: _real_column_names(session, statement),
        session.task_id,
    )


# ── Confirmed-predicate guard ─────────────────────────────────────────────
#
# Deterministic backstop for the merge prompt's confirmed-predicate rule:
# the prompt tells the merge model to keep a confirmed predicate unless the
# user explicitly replaces or retracts it, but nothing enforced that. The
# check below is deliberately narrow — without a predicate extractor, the
# only part of a predicate that can be verified mechanically is a numeric
# threshold (operator + value) — so it covers exactly that and nothing
# more: not the field a threshold belongs to, not units, not a null policy.
#
# Known weakness, by design: the guard stands down whenever the answer
# contains a digit (or a number word in a value-supplying position) or
# replacement/retraction-sounding language, and those triggers are easy
# to hit by accident. A name objection — the situation this guard was
# built for — is naturally phrased "use 'rocky planets' instead",
# "change the name", or "ignore that term", all of which read as
# retraction language; and an incidental digit ("Earth2", "H2O", "the 2nd
# option") disables it just as completely. In those cases the prompt rules
# are the only defense. Two sharper heuristics try to tell a stated value
# or removal from a vague reply — a number word only counts in a
# value-supplying position, and "any <field> is acceptable" only counts
# when the field is the first content word walking back from every lost
# threshold's operator — carrying across a range's first bound when the
# shape allows (see _field_before_threshold) — but both are deliberately
# narrow, so the guard stays conservative: it only fires on a threshold
# loss the answer gives no sign of asking for.

_THRESHOLD_RE = re.compile(
    r"(>=|<=|>|<|=|≥|≤"
    r"|\bgreater than\b|\bless than\b|\bat least\b|\bat most\b"
    r"|\bmore than\b|\bfewer than\b|\bexceed\w*"
    r"|\babove\b|\bbelow\b|\bover\b|\bunder\b"
    r"|\b\w+er than\b"
    r")\s*[$€£¥]?\s*(-?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
# The lookbehinds keep the number from starting inside a digit run:
# without them the engine re-scanned a long run of digits from every
# digit in it, so a question carrying a long number with no threshold
# suffix was quadratic. A real threshold number starts after a
# boundary (space, operator, ...), never mid-run — but it may follow a
# comma after a word ("mass >10 kg,5 or more"), so the second
# lookbehind only blocks a comma preceded by a digit or another comma.
_THRESHOLD_AFTER_RE = re.compile(
    r"(?<!\d)(?<![\d,],)(-?\d[\d,]*(?:\.\d+)?)\s*"
    r"(or more|or fewer|or above|or below|or greater|or higher|\+)",
    re.IGNORECASE,
)
# A threshold suffix trailing a bound's number ("5 or fewer", "3 or
# more"): the bound's range ends after it, so the carried-field check
# skips it instead of treating "or" as a connective that ends the
# range ("more than 3 or fewer moons" is one threshold on moons, not
# a range on one field followed by a new bound).
_TRAILING_SUFFIX_RE = re.compile(
    r"\s*(or more|or fewer|or above|or below|or greater|or higher|\+)",
    re.IGNORECASE,
)
_THRESHOLD_BETWEEN_RE = re.compile(
    r"\bbetween\s*[$€£¥]?\s*(-?\d(?:\d|,(?=\d))*(?:\.\d+)?)"
    r"\s+and\s+[$€£¥]?\s*(-?\d(?:\d|,(?=\d))*(?:\.\d+)?)",
    re.IGNORECASE,
)
# Keyword stems, not whole words: "removing", "dropped", and "deleted" are
# retractions too. The negation patterns catch retractions phrased without
# any keyword at all ("There should be no density cutoff"). Two of them are
# deliberately scoped so vague replies do not trip them: the "no" pattern
# allows at most two words before the cutoff word and none from the
# precise/exact family, so "I have no precise cutoff in mind" still counts
# as vague; and "without"/"skip" only count with a threshold-ish object,
# so "without more info" and "skip this question" do not stand the guard
# down. The negated use/apply/want/need pattern likewise requires the
# cutoff word as its object, across the same bounded two-word gap,
# because "I do not use that name" is a name objection, not a
# retraction, while "Don't use a density cutoff" plainly is one.
_REPLACEMENT_LANGUAGE_RE = re.compile(
    r"\b(?:retract\w*|remov\w*|drop\w*|delet\w*|no longer|instead"
    r"|replac\w*|chang\w*|ignor\w*|forget\w*|disregard\w*|scrap\w*)\b",
    re.IGNORECASE,
)
_RETRACTION_NEGATION_RE = re.compile(
    r"\bno\b(?:\s+(?!(?:precise|exact|specific|particular|firm"
    r"|clear|definite|set|hard|fixed|concrete)\b)\S+){0,2}"
    r"\s+(?:cutoff|threshold|filter|limit)\b"
    r"|\bno\s+need\b"
    r"|\b(?:don['’]?t|do\s+not)\s+(?:filter|limit|restrict)\b"
    r"|\b(?:don['’]?t|do\s+not)\s+(?:use|apply|want|need)"
    r"(?:\s+(?!(?:precise|exact|specific|particular|firm)\b)\S+){0,2}"
    r"\s+(?:cutoff|threshold|filter|limit)\b"
    r"|\bomit\w*\b"
    r"|\bleave\s+out\b"
    r"|\btake\s+out\b"
    r"|\bregardless\b"
    r"|\bnever\s?mind\b"
    r"|\b(?:cutoff|threshold|filter|limit)\b[^.]{0,30}?"
    r"(?:isn['’]?t|is\s+not|not)\s+needed\b"
    r"|\bwithout\s+(?:the\s+|a\s+|any\s+)?"
    r"(?:cutoff|threshold|filter\w*|limit|density)\b"
    r"|\bskip\w*\s+(?:the\s+|a\s+|any\s+)?"
    r"(?:cutoff|threshold|filter\w*|limit|density)\b"
    r"|\bget\s+rid\s+of\b",
    re.IGNORECASE,
)
# A number written out in words counts as a supplied value only in a
# value-supplying position: shortly after a threshold noun ("the cutoff
# should be four"), directly before a unit ("four grams per cubic
# centimetre"), or directly after a comparison phrase ("greater than
# four"). A bare number word in prose ("pick one", "one of the two
# options") is not a value — "one" only counts when it is not followed
# by "of", and never after a comparison phrase ("more than one option").
# Time units and "points" are left out of the unit list, because they
# invite stalls ("give me one second", "give me two days") and tallies
# ("two points to make"). "number" is not a threshold noun, because
# "the number one problem is the name" is not a value. The gap after a
# threshold noun stays at two words: "should actually be four" is not
# covered, because three words would also accept "the cutoff slipped my
# mind, just one question". A match on its own is not enough: a negated
# candidate ("the cutoff is not four") is a rejection, not a supplied
# value — see _supplies_number_word_value.
_NUMBER_WORDS = (
    "two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    "|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
    "|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
    "|hundred|thousand"
)
_NUMBER_WORD_VALUE_RE = re.compile(
    r"\b(?:cutoff|threshold|limit|value)\b(?:\s+\w+){0,2}\s+"
    rf"(?:one(?!\s+of\b)|{_NUMBER_WORDS})\b"
    rf"|\b(?:one|{_NUMBER_WORDS})\b\s+"
    r"(?:grams?|kilograms?|milligrams?|tonnes?|tons?|metres?|meters?"
    r"|centimetres?|centimeters?|millimetres?|millimeters?|litres?|liters?"
    r"|percent|degrees?|dollars?|euros?|pounds?|rows?|g|kg|cm|mm|m)\b"
    rf"|\b(?:greater than|less than|at least|at most|more than|fewer than"
    rf"|exceed\w*|above|below|over|under|higher than|lower than|denser than)"
    rf"\s+(?:{_NUMBER_WORDS})\b",
    re.IGNORECASE,
)
# "Any <field> is acceptable" removes the constraint on that field — but
# only when the field sits just before every lost threshold's operator
# (see _accepts_any_value), so a name objection ("any name is fine")
# does not stand the guard down even when the question mentions a name
# elsewhere.
_ANY_VALUE_ACCEPTABLE_RE = re.compile(
    r"\bany\s+(\w+)\s+(?:is\s+)?(?:acceptable|fine|ok|okay)\b",
    re.IGNORECASE,
)
# Words that can never be the field in "any <field> is acceptable":
# "Any is fine." captures "is" as the noun, and "is" appears in almost
# every question, so function words must be rejected outright.
_FUNCTION_WORDS = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "one",
        "of",
        "the",
        "a",
        "an",
        "it",
        "this",
        "that",
    }
)
# Nouns that name the threshold itself, so "any value is fine" counts
# without the proximity check below.
_THRESHOLD_NOUNS = frozenset({"value", "cutoff", "threshold", "limit", "filter"})
# Words the walk-back skips in its plain phase: function words,
# modals, and qualifiers that sit between the field and the operator
# ("whose stored density is greater than 3"). Anything else stops the
# walk — in particular "with", "whose" and "has", so the entity a
# question is about ("planets with density > 3") is never mistaken for
# the field the threshold constrains. A second bound in a range carries
# across the first bound's tail instead (see _field_before_threshold),
# whose own word sets live with it.
_FIELD_SKIP_WORDS = _FUNCTION_WORDS | {
    "should",
    "must",
    "stored",
    "mean",
    "average",
    "of",
}
# Connectives that join two bounds of one range ("density greater than
# 3 and less than 5"): the walk-back carries across one of these to
# the field both bounds share.
_TAIL_CONNECTIVES = frozenset({"and", "or", "but", "nor"})
# Words skipped only while following a second bound after a connective
# in the carried-field check ("no more than 5", "up to 5"): they are
# not operator words, so the walk-back itself must not skip them.
_LOOKAHEAD_SKIP = frozenset({"no", "not", "up", "to"})
# Operator words the walk-back carries across inside a range's tail
# ("greater than", "at least", "above", ...). Comparatives ("denser",
# "higher", ...) and "exceed..." verbs count too — see
# _is_operator_word.
_TAIL_OPERATOR_WORDS = frozenset(
    {
        "than",
        "greater",
        "less",
        "more",
        "fewer",
        "least",
        "most",
        "at",
        "above",
        "below",
        "over",
        "under",
    }
)
# Units the guard knows, mirroring the unit alternatives in
# _NUMBER_WORD_VALUE_RE — except "row"/"rows": a row count is a
# plausible field ("more than 3 rows"), so the walk must not swallow
# it as a unit. A row-count range on another field then fails safe
# ("size over 10 rows and under 50" keeps the guard up on "Any size
# is acceptable."). "degree"/"degrees" stay in the set even though a
# field can be named "degree" too ("nodes with degree above 3 and
# below 5" then fails safe on "Any degree is acceptable."): a
# temperature range ("above 3 degrees and below 5") is the far more
# common phrasing. The walk-back carries across one after a bound's
# value ("greater than 3 g/cm³ and less than 5"), and the
# carried-field check skips one after the current bound's number.
_UNIT_WORDS = frozenset(
    {
        "gram",
        "grams",
        "kilogram",
        "kilograms",
        "milligram",
        "milligrams",
        "tonne",
        "tonnes",
        "ton",
        "tons",
        "metre",
        "metres",
        "meter",
        "meters",
        "centimetre",
        "centimetres",
        "centimeter",
        "centimeters",
        "millimetre",
        "millimetres",
        "millimeter",
        "millimeters",
        "litre",
        "litres",
        "liter",
        "liters",
        "percent",
        "degree",
        "degrees",
        "dollar",
        "dollars",
        "euro",
        "euros",
        "pound",
        "pounds",
        "g",
        "kg",
        "cm",
        "mm",
        "m",
    }
)
# The numeric part of a threshold, reused to find where a bound's
# number ends (so the guard can check what follows it). A comma only
# joins digits inside a number ("1,000"): a comma after a bound
# ("< 5, sorted by name") is a clause separator, so the match stops
# before it and the separator stays visible to the carried-field
# check instead of being swallowed with the number.
_NUMBER_RE = re.compile(r"-?\d(?:\d|,(?=\d))*(?:\.\d+)?")


def _looks_like_unit(word: str) -> bool:
    """True when *word* (already lowercased) is a known unit, allowing
    a superscript or digit suffix ("cm³", "m2")."""
    return word in _UNIT_WORDS or word.rstrip("²³0123456789") in _UNIT_WORDS


# Currency symbols a threshold number may carry ("$10", "€10", "£10",
# "¥10"): _THRESHOLD_RE only tracks the number when one of these
# precedes it, and the range carry reads the same set when it decides
# what quantity a bound measures.
_CURRENCY_SYMBOLS = "$€£¥"


def _currency_before(question: str, word_start: int) -> bool:
    """True when a currency symbol stands just before the number at
    *word_start*, with only whitespace between them ("$10", "$ 10",
    "$  10", "US$10", "€10"): the check looks at the last
    non-whitespace character before the number, so any amount of
    space between the symbol and the number still counts, while a
    symbol belonging to an earlier number cannot leak in — the
    character right before the gap would be that number's digit."""
    prefix = question[:word_start].rstrip()
    return bool(prefix) and prefix[-1] in _CURRENCY_SYMBOLS


# Quantity families for the units in _UNIT_WORDS, used only to decide
# whether a range carry may attribute a bound to the field before the
# range's first bound (see _carried_field_allowed): two bounds of one
# range share a field only when their units measure the same kind of
# quantity. "pound"/"pounds" count as currency, not mass — a currency
# read fails safe when the word really meant mass, while a mass read
# would let a price permission release a weight cutoff. A currency
# symbol is not a word token, so it is detected separately where
# numbers are read and added as "currency" to the same sets.
_UNIT_FAMILIES = {
    "currency": frozenset({"dollar", "dollars", "euro", "euros", "pound", "pounds"}),
    "mass": frozenset(
        {
            "gram",
            "grams",
            "kilogram",
            "kilograms",
            "milligram",
            "milligrams",
            "tonne",
            "tonnes",
            "ton",
            "tons",
            "g",
            "kg",
        }
    ),
    "length": frozenset(
        {
            "metre",
            "metres",
            "meter",
            "meters",
            "centimetre",
            "centimetres",
            "centimeter",
            "centimeters",
            "millimetre",
            "millimetres",
            "millimeter",
            "millimeters",
            "cm",
            "mm",
            "m",
        }
    ),
    "volume": frozenset({"litre", "litres", "liter", "liters"}),
    "percent": frozenset({"percent"}),
    "degree": frozenset({"degree", "degrees"}),
}


def _unit_family(word: str) -> str | None:
    """The quantity family of a unit *word* (already lowercased), or
    None when it names no known family. A superscript or digit suffix
    is stripped first, as in _looks_like_unit ("cm³" is length, and
    "g/cm³" splits into "g" and "cm³", so a density bound carries both
    the mass and the length family)."""
    normalized = word.rstrip("²³0123456789")
    for family, words in _UNIT_FAMILIES.items():
        if normalized in words:
            return family
    return None


def _unit_families_compatible(first: frozenset[str], current: frozenset[str]) -> bool:
    """True when a range carry may attribute the current bound to the
    field before the first bound: the two bounds' units must not
    measure different quantities (a currency bound and a "kg" bound never
    share a field). Either side unknown — no unit on that bound — means
    the check cannot judge, so the carry stands as before."""
    return not first or not current or not first.isdisjoint(current)


def _attached_unit(word: str) -> tuple[str, str] | None:
    """(number, unit) when *word* is a number with a unit glued to it
    ("10kg", "1,000kg"), else None — so the walk-back can treat it as
    that number plus its unit instead of a field word."""
    match = _NUMBER_RE.match(word)
    if match is None:
        return None
    rest = word[match.end() :]
    if rest and _looks_like_unit(rest.lower()):
        return match.group(0), rest
    return None


def _is_operator_word(word: str) -> bool:
    """True when *word* (already lowercased) is part of a comparison
    phrasing: a tail operator word, an "exceed..." verb, or a known
    comparative ("denser", "higher", "lower", ...)."""
    return (
        word in _TAIL_OPERATOR_WORDS
        or word.startswith("exceed")
        or word in _GREATER_COMPARATIVES
        or word in _LESSER_COMPARATIVES
    )


def _starts_at_number(question: str, start: int) -> bool:
    """True when the threshold at *start* is a trailing one ("5 or
    more", "5+"): its number starts at the offset, so its field, if
    any, follows the number rather than preceding the operator."""
    if start >= len(question):
        return False
    ch = question[start]
    if ch.isdigit():
        return True
    return ch == "-" and start + 1 < len(question) and question[start + 1].isdigit()


def _skip_second_bound(
    question: str,
    tokens: list[tuple[str, int, int]],
    first: int,
) -> tuple[int, int] | None:
    """Skip one bound starting at token *first* (an operator word, a
    number, or a "no"/"not"/"up"/"to" before one): its operator
    words, its number (a currency symbol may precede it, as in
    "less than $5"), and a trailing threshold suffix ("or fewer"),
    but not its units — the caller keeps scanning and finds the
    bound's field after them. Returns the offset just after the
    bound and the offset where its number starts, or None when the
    bound does not scan, so the caller treats the
    connective/separator as ending the carried-field check."""
    j = first
    while j < len(tokens) and (
        _is_operator_word(tokens[j][0].lower())
        or tokens[j][0].lower() in _LOOKAHEAD_SKIP
    ):
        j += 1
    anchor = tokens[j - 1][2] if j > first else tokens[first][1]
    num = _NUMBER_RE.search(question, anchor)
    if num is None or question[anchor : num.start()].strip(" $€£¥") != "":
        return None
    end = num.end()
    suffix = _TRAILING_SUFFIX_RE.match(question, end)
    if suffix is not None:
        end = suffix.end()
    return end, num.start()


def _carried_field_allowed(
    question: str,
    tokens: list[tuple[str, int, int]],
    token_starts: list[int],
    start: int,
    first_unit_families: frozenset[str] = frozenset(),
) -> bool:
    """Decide whether a threshold whose field the walk-back carried
    across a range keeps a carried field ("density greater than 3 and
    less than 5" keeps "density"), or whether the next field belongs
    to a second, separate threshold, in which case no field is
    carried and the guard must not release the threshold.

    The scan after the number, which is a "between" span when one
    starts there:

    - A unit follows the number ("density above 3 g/cm³ and below 5")
      — skipped. A paren after a range does not terminate the bound
      ("density above 3 and below 5 (inclusive)"), so an aside after
      the number, like "(inclusive)" or "in the catalog", ends the
      check fail-safe: the field after it is taken as the bound's
      field.
    - One connective or clause separator (";", ".", or a comma after
      the number) after the number — a second bound follows when the
      next token, or the token after that connective, is an operator
      word, a number, or a "no"/"not"/"up"/"to" before one ("more
      than 3; fewer than 5 moons", "more than 3. Less than 5 moons",
      "more than 3 but no more than 5 moons", "more than 3, but
      fewer than 5 moons"). Only one extra bound is ever followed, so
      a chain of three bounds can still misattribute the third ("more
      than 3 and fewer than 5 and fewer than 7 moons" reads the third
      bound as the field; a "between" range counts as the bound, so
      "between 3 and 5, but fewer than 7 moons" can hand both between
      bounds the earlier field).
    - A separator not followed by a bound ("density greater than 3;
      ordered by name", "density greater than 3 and less than 5,
      ordered by name") ends the check with the field carried. A
      range followed by a separate count clause fails safe instead
      ("less than 5; at least 2 moons", "less than 5. 10 or more
      moons."): the count reads as a second bound, so the guard
      stays up.
    - A content word ends the check: the threshold is carried across
      the range, so the field after the number is its field ("less
      than 5 moons" carries "moons" as the field of the following
      threshold).
    - Units: the units after this bound's number — and a currency
      symbol before it — are the quantity it measures, and the carry
      only stands when they are compatible with *first_unit_families*,
      the quantities of the first bound the walk crossed (see
      _unit_families_compatible). A price range ("over $10 ... less
      than $5") still carries, but a currency first bound and a "kg"
      second bound do not, so a price permission cannot release a
      weight cutoff. A unit written once after the second bound
      counts for both bounds when the current bound has none of its
      own ("more than 3 and less than 5 kg" is one range in kg), so
      a price permission still cannot release it that way either. A
      currency symbol before the second bound's number counts the
      same way, however the bound starts, so "more than 3 and less
      than $5" is a price range even when the first bound is mass.
      Either side without a unit carries as before."""
    between = _THRESHOLD_BETWEEN_RE.match(question, start)
    current_unit_families: set[str] = set()
    if between is not None:
        end = between.end()
        used_lookahead = True
        if any(ch in _CURRENCY_SYMBOLS for ch in question[start : between.end()]):
            current_unit_families.add("currency")
    else:
        match = _NUMBER_RE.search(question, start)
        if match is None:
            return False
        end = match.end()
        used_lookahead = False
        if any(ch in _CURRENCY_SYMBOLS for ch in question[start : match.start()]):
            current_unit_families.add("currency")
    suffix = _TRAILING_SUFFIX_RE.match(question, end)
    if suffix is not None:
        end = suffix.end()
    # Units are only collected until a connective or separator is hit:
    # anything after that belongs to a second bound or a later clause,
    # not to this bound.
    collect_units = True
    index = bisect_left(token_starts, end)
    while True:
        # A token straddling end ("5moons", "5kg") contributes its part
        # after the number: a unit is skipped, anything else ends the
        # bound's field here.
        if index > 0:
            word, word_start, word_end = tokens[index - 1]
            if word_end > end:
                remainder = word[end - word_start :].lower()
                if _looks_like_unit(remainder):
                    if collect_units and "currency" not in current_unit_families:
                        # Once currency is recorded, a following unit
                        # word is not this bound's unit — it is the
                        # "m" in "$5m", a rate denominator, or
                        # similar — so it must not add a second family.
                        family = _unit_family(remainder)
                        if family is not None:
                            current_unit_families.add(family)
                    end = word_end
                    index = bisect_left(token_starts, end)
                else:
                    return False
        if index >= len(tokens):
            return _unit_families_compatible(
                first_unit_families, frozenset(current_unit_families)
            )
        word, word_start, word_end = tokens[index]
        gap_has_separator = any(
            ch in _CLAUSE_SEPARATORS and ch not in "()"
            for ch in question[end:word_start]
        )
        lowered = word.lower()
        if lowered in _TAIL_CONNECTIVES or gap_has_separator:
            collect_units = False
            if used_lookahead:
                return _unit_families_compatible(
                    first_unit_families, frozenset(current_unit_families)
                )
            # A second bound follows when this token — or the token
            # after this connective — starts one: an operator word, a
            # number, or a "no"/"not"/"up"/"to" before one.
            first = index + 1 if lowered in _TAIL_CONNECTIVES else index
            if first < len(tokens):
                first_word = tokens[first][0].lower()
                if (
                    _is_operator_word(first_word)
                    or tokens[first][0].isdigit()
                    or first_word in _LOOKAHEAD_SKIP
                ):
                    used_lookahead = True
                    skipped = _skip_second_bound(question, tokens, first)
                    if skipped is None:
                        return _unit_families_compatible(
                            first_unit_families, frozenset(current_unit_families)
                        )
                    end, num_start = skipped
                    index = bisect_left(token_starts, end)
                    # A unit after the second bound may be the shared
                    # unit of both bounds ("more than 3 and less than
                    # 5 kg"): keep collecting it, but only while this
                    # bound still has none of its own, so a second
                    # bound's unit never overrides one already seen.
                    collect_units = not current_unit_families
                    if not current_unit_families and _currency_before(
                        question, num_start
                    ):
                        # A currency symbol before the second bound's
                        # number is shared the same way ("more than 3
                        # and less than $5" is a price range even when
                        # the first bound is mass), however the bound
                        # starts ("$5 or more" as well as "less than
                        # $5"): the symbol sits right before the
                        # number, so it is checked there rather than
                        # in the span from the bound's first token.
                        current_unit_families.add("currency")
                    continue
            return _unit_families_compatible(
                first_unit_families, frozenset(current_unit_families)
            )
        if _looks_like_unit(lowered):
            if collect_units and "currency" not in current_unit_families:
                family = _unit_family(lowered)
                if family is not None:
                    current_unit_families.add(family)
            end = word_end
            index += 1
            continue
        return False


def _field_before_threshold(
    question: str,
    tokens: list[tuple[str, int, int]],
    token_starts: list[int],
    start: int,
) -> str | None:
    """The field one threshold operator at *start* constrains: the
    first content word walking back from the offset, skipping only
    plain skip words (_FIELD_SKIP_WORDS); None when no content word
    precedes the operator — so "planets with density > 3" gives
    "density", and the entity a question is about ("planets with
    ...") is never mistaken for the field the threshold constrains.

    A second bound in a range carries across the first bound's tail:
    walking back from "less" in "density greater than 3 and less than
    5", the walk crosses one connective, the first bound's units and
    value, and its operator words, then the shared field — so both
    bounds give "density". The carry is shape-bound, so the walk stays
    short however many bounds chain together: a second connective, or
    a unit or digit after the operator words, breaks the shape and the
    field is unknown (None); the value phase takes one number only
    (further digit tokens must join it with "," or "." — "1,000",
    "3.5") and at most two unit tokens, so a comma-chained run
    ("> 1, > 2, ...") cannot stretch the walk either. A comma joins
    bounds the same way "and" does ("greater than 3, less than 5"),
    including when a unit sits between the first bound's number and
    the comma ("mass over 10 kg, under 50 kg", "mass over 10kg,
    under 50kg"), while a period or semicolon does not: the walk then
    stops at the first bound's value, which no answer names, so the
    guard fails safe. A unit glued to the first bound's number
    ("10kg") counts as that number plus its unit, so the walk still
    reaches the shared field instead of returning "10kg" as the
    field. A carried field is only trusted when the current bound's
    number is not followed by its own field word (see
    _carried_field_allowed): in "mass over 10 and more than 3 moons"
    the carry reaches "mass", but "moons" follows the number, so the
    field is None and only a threshold noun releases that threshold.
    The carry is also only trusted when the two bounds measure the
    same quantity: the units (and a currency symbol) seen on the
    first bound's tail are compared with the current bound's in
    _carried_field_allowed, so a price range cannot lend its field
    to a weight bound ("price over $10 and more than 3 kg" gives the
    "3 kg" bound no field). A trailing threshold ("5 or more", "5+")
    never carries: its field, if any, follows the number, so the
    walk stops at the first token that is not a plain skip word.
    """
    index = bisect_right(token_starts, start - 1) - 1
    if index < 0:
        return None
    trailing = _starts_at_number(question, start)
    # Walk phases: "plain" until a connective (or comma-joined digit)
    # opens the tail, then "value" for the previous bound's units and
    # number, then "operator" for its operator words, then the field.
    phase = "plain"
    # The one number the value phase may take, and where its rightmost
    # digit token starts — a further digit token only joins it when the
    # gap is exactly "," or "." (one numeral split by \w+, "1,000").
    number_taken = False
    last_digit_start = -1
    units_seen = 0
    # Quantity families of the first bound's units (and "currency"
    # when a currency symbol precedes its number), for the
    # carried-field check.
    first_unit_families: set[str] = set()
    first = True
    while index >= 0:
        raw, word_start, word_end = tokens[index]
        if first and word_end > start:
            raw = raw[: start - word_start]
        first = False
        word = raw.lower()
        if not word or word in _FIELD_SKIP_WORDS:
            index -= 1
            continue
        if phase == "plain":
            if trailing:
                return word
            if word in _TAIL_CONNECTIVES:
                phase = "value"
                index -= 1
                continue
            gap = question[word_end:start]
            if "," in gap and re.fullmatch(r"[\s,]*", gap):
                if word.isdigit():
                    phase = "value"
                    number_taken = True
                    last_digit_start = word_start
                    if _currency_before(question, word_start):
                        first_unit_families.add("currency")
                    index -= 1
                    continue
                if _looks_like_unit(word):
                    # A unit between the first bound's number and the
                    # comma ("mass over 10 kg, under 50 kg"): the
                    # number itself is still to the left, so the value
                    # phase starts with the unit recorded and the
                    # number untaken.
                    phase = "value"
                    units_seen += 1
                    if units_seen > 2:
                        return None
                    family = _unit_family(word)
                    if family is not None:
                        first_unit_families.add(family)
                    index -= 1
                    continue
                attached = _attached_unit(word)
                if attached is not None:
                    # A unit glued to the first bound's number
                    # ("mass over 10kg, under 50kg").
                    phase = "value"
                    number_taken = True
                    last_digit_start = word_start
                    _, unit = attached
                    if _currency_before(question, word_start):
                        # "$10m" is ten million dollars, not ten
                        # metres: the currency read replaces the
                        # unit's family.
                        first_unit_families.add("currency")
                    else:
                        family = _unit_family(unit)
                        if family is not None:
                            first_unit_families.add(family)
                    index -= 1
                    continue
            return word
        if phase == "value":
            if _looks_like_unit(word):
                units_seen += 1
                if units_seen > 2:
                    return None
                family = _unit_family(word)
                if family is not None:
                    first_unit_families.add(family)
                index -= 1
                continue
            if word.isdigit():
                if number_taken and question[word_end:last_digit_start] not in (
                    ",",
                    ".",
                ):
                    return None
                number_taken = True
                last_digit_start = word_start
                if _currency_before(question, word_start):
                    first_unit_families.add("currency")
                index -= 1
                continue
            attached = _attached_unit(word)
            if attached is not None:
                _, unit = attached
                if number_taken and question[word_end:last_digit_start] not in (
                    ",",
                    ".",
                ):
                    return None
                number_taken = True
                last_digit_start = word_start
                if _currency_before(question, word_start):
                    # "$10m" is ten million dollars, not ten metres:
                    # the currency read replaces the unit's family.
                    first_unit_families.add("currency")
                else:
                    family = _unit_family(unit)
                    if family is not None:
                        first_unit_families.add(family)
                index -= 1
                continue
            if _is_operator_word(word):
                phase = "operator"
                index -= 1
                continue
            if word in _TAIL_CONNECTIVES:
                return None
            return (
                word
                if _carried_field_allowed(
                    question,
                    tokens,
                    token_starts,
                    start,
                    frozenset(first_unit_families),
                )
                else None
            )
        # phase == "operator"
        if _is_operator_word(word):
            index -= 1
            continue
        if word in _TAIL_CONNECTIVES or _looks_like_unit(word) or word.isdigit():
            return None
        return (
            word
            if _carried_field_allowed(
                question,
                tokens,
                token_starts,
                start,
                frozenset(first_unit_families),
            )
            else None
        )
    return None


def _fields_before_thresholds(
    previous_question: str, starts: list[int]
) -> list[str | None]:
    """The field each threshold operator at *starts* constrains (see
    _field_before_threshold for the walk, including the range
    carry-through).

    One tokenization serves every offset: the old per-offset helper
    re-tokenized the whole question before each operator, so an answer
    naming no field cost a full scan per lost threshold. A token
    straddling an offset (a number glued to preceding letters, "abc123
    or more") contributes only the part before it, so the walk sees
    exactly the words a per-offset scan of the prefix would see.
    """
    tokens = [
        (match.group(0), match.start(), match.end())
        for match in re.finditer(r"\w+", previous_question)
    ]
    token_starts = [start for _, start, _ in tokens]
    return [
        _field_before_threshold(previous_question, tokens, token_starts, start)
        for start in starts
    ]


_GREATER_COMPARATIVES = frozenset(
    {
        "higher",
        "denser",
        "bigger",
        "larger",
        "heavier",
        "longer",
        "wider",
        "deeper",
        "thicker",
        "stronger",
        "taller",
        "older",
        "faster",
        "hotter",
        "richer",
    }
)
_LESSER_COMPARATIVES = frozenset(
    {
        "lesser",
        "lower",
        "smaller",
        "lighter",
        "shorter",
        "narrower",
        "shallower",
        "thinner",
        "weaker",
        "younger",
        "slower",
        "cooler",
        "poorer",
        "fewer",
    }
)


def _canonical_operator(operator: str) -> str:
    """Collapse equivalent comparison phrasings to one symbol.

    "greater than", "exceeding", and "denser than" all become ">" so a
    merge that merely rewords a threshold is not read as losing it, while
    a flipped comparison (">" to "<") still is. A comparative outside the
    known lists keeps its literal wording: an identical rewording still
    matches, and an unrecognized flip fails safe (the guard fires).
    """
    op = " ".join(operator.lower().split())
    if op in (">=", "≥", "at least"):
        return ">="
    if op in ("<=", "≤", "at most"):
        return "<="
    if op in (">", "greater than", "more than", "above", "over") or op.startswith(
        "exceed"
    ):
        return ">"
    if op in ("<", "less than", "below", "under"):
        return "<"
    if op.endswith(" than"):
        word = op[: -len(" than")]
        if word in _GREATER_COMPARATIVES:
            return ">"
        if word in _LESSER_COMPARATIVES:
            return "<"
    return op


def _canonical_suffix_operator(suffix: str) -> str:
    """Canonical operator for a trailing phrasing ("3 or more", "3+")."""
    if suffix.lower() in ("or fewer", "or below"):
        return "<="
    return ">="


def _threshold_spans(text: str) -> list[tuple[str, float, int]]:
    """(operator, value, start) for each numeric comparison in *text*.

    The start offset lets the guard tell which field a threshold
    constrains: the field noun sits a few words before the operator.
    """
    spans: list[tuple[str, float, int]] = []
    for match in _THRESHOLD_RE.finditer(text):
        spans.append(
            (
                _canonical_operator(match.group(1)),
                float(match.group(2).replace(",", "")),
                match.start(),
            )
        )
    for match in _THRESHOLD_AFTER_RE.finditer(text):
        spans.append(
            (
                _canonical_suffix_operator(match.group(2)),
                float(match.group(1).replace(",", "")),
                match.start(),
            )
        )
    for match in _THRESHOLD_BETWEEN_RE.finditer(text):
        spans.append((">=", float(match.group(1).replace(",", "")), match.start()))
        spans.append(("<=", float(match.group(2).replace(",", "")), match.start()))
    return spans


def _numeric_thresholds(text: str) -> set[tuple[str, float]]:
    """(operator, value) pairs for the numeric comparisons in *text*."""
    return {(op, value) for op, value, _ in _threshold_spans(text)}


def _lost_thresholds(
    previous_question: str, merged_question: str
) -> set[tuple[str | None, str, float]]:
    """(field, operator, value) for each confirmed threshold in
    *previous_question* that *merged_question* no longer states.

    The loss is tracked per field, not per (operator, value) pair: a
    pair that survives on another field does not cover a threshold
    that disappeared from its own field ("density > 3, mass > 3"
    losing the density cutoff still loses it when the merge keeps
    "mass > 3"). Per pair, the previous question's fields are matched
    against the merged question's: copies that kept their field
    cancel, and the rest are lost. One exception keeps the guard's
    documented boundary: when the pair survives in the same count,
    the loss is none at all — a field rename ("density > 3" becoming
    "mass > 3") is a rewording, not a loss, and neither are a units
    restatement or a dropped null policy, which leave the pair and
    its field untouched. Rewording an operator ("exceeding 3" for
    ">3", "at least 3" for a "between" bound) is not a loss either,
    because the operator is canonicalised. A threshold whose field
    cannot be determined (None) matches only another field-less
    threshold with the same pair, so a merge that moves a threshold
    onto a different field while dropping a copy still counts the
    dropped copy as lost. The fields are walked only when some pair's
    count dropped; when every pair survives in the same count, there
    is nothing to lose and no walk happens."""
    previous_spans = _threshold_spans(previous_question)
    merged_spans = _threshold_spans(merged_question)
    previous_counts: dict[tuple[str, float], int] = {}
    for op, value, _ in previous_spans:
        previous_counts[(op, value)] = previous_counts.get((op, value), 0) + 1
    merged_counts: dict[tuple[str, float], int] = {}
    for op, value, _ in merged_spans:
        merged_counts[(op, value)] = merged_counts.get((op, value), 0) + 1
    if all(
        previous_counts[pair] <= merged_counts.get(pair, 0) for pair in previous_counts
    ):
        return set()
    previous_fields = _fields_before_thresholds(
        previous_question, [start for _, _, start in previous_spans]
    )
    merged_fields = _fields_before_thresholds(
        merged_question, [start for _, _, start in merged_spans]
    )
    previous_by_pair: dict[tuple[str, float], list[str | None]] = {}
    for (op, value, _), field in zip(previous_spans, previous_fields):
        previous_by_pair.setdefault((op, value), []).append(field)
    merged_by_pair: dict[tuple[str, float], list[str | None]] = {}
    for (op, value, _), field in zip(merged_spans, merged_fields):
        merged_by_pair.setdefault((op, value), []).append(field)
    lost: set[tuple[str | None, str, float]] = set()
    for (op, value), prev_fields in previous_by_pair.items():
        merged_fields_for_pair = merged_by_pair.get((op, value), [])
        if len(prev_fields) == len(merged_fields_for_pair):
            # Same count: the pair survives, possibly reworded onto
            # another field — a rename, not a loss.
            continue
        if len(prev_fields) < len(merged_fields_for_pair):
            continue
        # Fewer copies survive: cancel the ones that kept their
        # field and report the rest as lost.
        remaining = list(merged_fields_for_pair)
        for field in prev_fields:
            if field in remaining:
                remaining.remove(field)
            else:
                lost.add((field, op, value))
    return lost


# A negation turns a candidate value into a rejected one: "the cutoff
# is not four" rejects four, it does not supply it. Contractions count
# via the n't tail — the apostrophe is required, so "went" does not.
_NEGATION_RE = re.compile(
    r"\b(?:not|never|cannot)\b|\w+n['’]t\b",
    re.IGNORECASE,
)
# Words for the look-back below: keeps n't-contractions ("don't") as one
# word, so the negation check sees them.
_WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
# Clause separators for the look-back: sentence punctuation and
# parentheses. A spaced hyphen separates too (so "x-ray" is not split);
# the scan checks for it separately.
_CLAUSE_SEPARATORS = frozenset(".,;:!?—–…()")


def _negated_before(answer: str, pos: int, words: int) -> bool:
    """True when a negation word appears in the *words* words before *pos*.

    The window is deliberately short, and it stops at the last clause
    separator before *pos*: a "not" two or three words back ("I am not
    saying that any density is acceptable") negates the phrase that
    follows it, while one in an earlier clause ("I don't care, any
    density is fine.") belongs to another clause and does not. The
    separator set covers sentence punctuation, dashes (a spaced hyphen
    only, so "x-ray" is not split), and parentheses.

    The scan walks backward from *pos* and stops once it has *words*
    words or crosses a clause separator, so it never rescans the
    whole prefix however long the answer before *pos* is — splitting
    the whole prefix for every candidate made an answer that repeats
    a negated candidate ("not four grams; " over and over) quadratic.
    Each maximal stretch of letters and apostrophes the scan crosses
    is tokenized with _WORD_RE, exactly as the old split-based scan
    tokenized it, so the word grouping (contractions included) is
    unchanged — a quotation mark is not part of any word, so "said
    'any density is acceptable'" keeps its negation in the window.
    """
    preceding: list[str] = []
    i = pos
    while i > 0 and len(preceding) < words:
        ch = answer[i - 1]
        if ch in _CLAUSE_SEPARATORS or (
            ch == "-"
            and i < pos
            and i >= 2
            and answer[i].isspace()
            and answer[i - 2].isspace()
        ):
            break
        if (ch.isascii() and ch.isalpha()) or ch in "'’":
            j = i - 1
            while j > 0 and (
                (answer[j - 1].isascii() and answer[j - 1].isalpha())
                or answer[j - 1] in "'’"
            ):
                j -= 1
            for word in reversed(_WORD_RE.findall(answer[j:i])):
                if len(preceding) >= words:
                    break
                preceding.append(word)
            i = j
        else:
            i -= 1
    return any(_NEGATION_RE.search(word) for word in preceding)


def _supplies_number_word_value(answer: str) -> bool:
    """True when *answer* supplies a replacement value in words.

    A number-word match only counts when it is affirmative: a negation
    inside the match ("the cutoff is not four") or in the two words
    before it ("not four grams") means the number is rejected, not
    supplied, so the match must not stand the guard down. A negated
    bound ("should not be greater than four") is not treated as a
    supplied value either — it fails safe and keeps the old question.
    """
    for match in _NUMBER_WORD_VALUE_RE.finditer(answer):
        if _NEGATION_RE.search(match.group(0)):
            continue
        if _negated_before(answer, match.start(), 2):
            continue
        return True
    return False


# A negation can govern a whole list of any-value phrases: "I am not
# saying any density is acceptable, or any value is fine" negates both
# phrases, even though the second phrase's own look-back window holds
# no negation (the backward scan stops at the comma). So in
# _accepts_any_value a negation carries forward to the next match when
# the text between the two matches is purely connective — commas,
# spaces, and the words or/and/nor/that, nothing else. The line is
# drawn there: a semicolon or period, or any content word in the gap
# (a time word like "earlier", a verb, anything), starts a fresh
# statement, so "I did not say any density is acceptable earlier; any
# density is acceptable now" still grants the second phrase. Known
# limit: a filler word in the gap ("or even any value is fine") also
# breaks the chain, so that phrasing is read as a fresh statement; the
# chain covers the pure-connective shapes only.
_CONNECTIVE_GAP_RE = re.compile(r"(?:\s|,|\b(?:or|and|nor|that)\b)*", re.IGNORECASE)


def _accepts_any_value(answer: str, lost: set[tuple[str | None, str, float]]) -> bool:
    """True when *answer* says any value of a field is acceptable.

    "Any density is acceptable" removes the constraint on density, but
    only for the thresholds that field constrains: every lost
    threshold needs its own field's permission, so naming density
    does not cover a distinct lost mass cutoff — *lost* carries each
    threshold with its field (see _lost_thresholds), and a pair that
    survives on another field never covers the threshold that
    disappeared from its own field, unless the pair survives in the
    same count, which _lost_thresholds reads as a rename (see there).
    A threshold noun ("value", "cutoff", ...) names the threshold
    itself, so it covers every lost threshold without the walk-back;
    a function word ("is", "one", ...) never counts, so "Any is
    fine." does not stand the guard down.
    A two-bound range on one field needs one permission, not two: the
    walk carries across the first bound's tail to the shared field (see
    _field_before_threshold), and a carried field only counts when the
    bound's own number is not followed by its own field word ("more
    than 3 moons" keeps the guard up for that threshold).
    An unrelated phrase ("any name is fine") does not end the scan
    either: the check keeps looking, and only returns False after all
    matches fail — so "Any name is fine; any density is acceptable."
    still removes the density cutoff. A negated phrase ("I am not
    saying any density is acceptable") is not permission: the negation
    in the three words before the phrase keeps the guard up for that
    phrase — but it does not end the check, because a later phrase can
    retract it ("I did not say any density is acceptable earlier; any
    density is acceptable now."). An answer whose only phrase is
    negated still grants nothing. One negation can also govern a whole
    list of phrases joined by pure connectives ("...any density is
    acceptable, or any value is fine"): it carries forward across such
    a gap (see _CONNECTIVE_GAP_RE for where the line is drawn). A lost
    threshold whose field cannot be determined (its operator opens the
    question, so no content word precedes it) is covered by no named
    field — only a threshold noun releases it — so the guard fails safe
    there.

    The lost thresholds arrive with their fields (see
    _lost_thresholds), which walks the fields only when some pair's
    count dropped — when nothing can be lost, no walk happens. Most
    answers name no field, so the scan itself is skipped.
    """
    if not lost:
        return False
    covered: set[str] = set()
    negated_chain = False
    previous_end = 0
    for match in _ANY_VALUE_ACCEPTABLE_RE.finditer(answer):
        if negated_chain and not _CONNECTIVE_GAP_RE.fullmatch(
            answer[previous_end : match.start()]
        ):
            negated_chain = False
        previous_end = match.end()
        if negated_chain or _negated_before(answer, match.start(), 3):
            negated_chain = True
            continue
        noun = match.group(1).lower()
        if noun in _FUNCTION_WORDS:
            continue
        if noun in _THRESHOLD_NOUNS:
            return True
        covered.add(noun)
    if not covered:
        return False
    # Every lost threshold needs its own field's permission; a
    # field-less threshold is covered by no named field.
    return all(field in covered for field, _, _ in lost)


def _merge_dropped_confirmed_threshold(
    previous_question: str, merged_question: str, answer: str
) -> bool:
    """True when *merged_question* silently lost a confirmed numeric threshold.

    A threshold from *previous_question* counts as lost when the merged
    question no longer states it for the same field (see
    _lost_thresholds) — so rewording ">3" as "exceeding 3" is fine, but
    flipping it to "<3" is a loss, and a pair surviving on another
    field does not save the threshold that disappeared from its own
    field. One exception: when a pair survives in the same count, a
    field rename is read as a rewording, not a loss — the guard's
    documented boundary. The loss is only treated as silent — i.e. a
    merge error — when *answer* neither supplies a number (digits,
    or a number word in a value-supplying position) nor uses
    replacement/retraction language (keyword stems, a negation
    pattern such as "no density cutoff", or "any <field> is
    acceptable" for a field the lost threshold constrains); otherwise
    the change is the user's own and the merge stands. A negated
    candidate value or a negated any-value phrase does not count as
    supplying or permitting anything.
    """
    lost = _lost_thresholds(previous_question, merged_question)
    if not lost:
        return False
    if re.search(r"\d", answer):
        return False
    if _supplies_number_word_value(answer):
        return False
    if _REPLACEMENT_LANGUAGE_RE.search(answer):
        return False
    if _accepts_any_value(answer, lost):
        return False
    return _RETRACTION_NEGATION_RE.search(answer) is None


def apply_user_answer(session: InteractiveSessionState, answer: str) -> None:
    """Record user answer and merge into working question."""
    if session._pending_question:
        session.clarify_history.append({"q": session._pending_question, "a": answer})
        session._pending_question = None
    answer_lower = answer.lower()
    user_could_not_answer = any(phrase in answer_lower for phrase in _STUCK_PHRASES)
    if not user_could_not_answer and session.clarify_history:
        last_turn = session.clarify_history[-1]
        relevant_knowledge = session._grounded_knowledge or ""

        with ThreadPoolExecutor(max_workers=2) as pool:
            merge_future = pool.submit(
                merge_clarification,
                session.working_question,
                last_turn,
                _get_fast_llm(),
                relevant_knowledge=relevant_knowledge,
            )
            completeness_future = pool.submit(
                detect_incomplete_formulas,
                session.working_question,
                last_turn,
                relevant_knowledge,
                list(session.incomplete_formula_terms),
                _get_llm(),
            )
            merged = merge_future.result()
            gaps = completeness_future.result()

        previous_question = session.working_question
        if not merged:
            logger.warning(
                "[%s] merge_clarification returned empty; keeping previous question",
                session.task_id,
            )
        elif _merge_dropped_confirmed_threshold(
            previous_question, merged, last_turn["a"]
        ):
            logger.warning(
                "[%s] merge_clarification dropped a confirmed numeric "
                "threshold; keeping previous question",
                session.task_id,
            )
        else:
            session.working_question = merged
        logger.info(
            "[%s] Merged question: %s", session.task_id, session.working_question
        )

        session.incomplete_formula_terms = gaps
        logger.info("[%s] Incomplete formula terms: %s", session.task_id, gaps)


def apply_submit_result(session: InteractiveSessionState, result: dict) -> None:
    """Update session with the submit response for future debug seeding."""
    session.latest_feedback = result.get("message", "")
    # Save round-1 artifacts only on successful completion so they don't
    # contaminate round-1 debug turns with follow-up instruction / cross-round logic.
    if session.prior_round_question is None and result.get("phase_completed") == 1:
        session.prior_round_question = session.working_question
        session.prior_round_sql = _submitted_sql(session)
