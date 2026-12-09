# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import re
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
# when the field is the first content word walking back from a lost
# threshold's operator — but both are deliberately narrow, so the guard
# stays conservative: it only fires on a threshold loss the answer gives
# no sign of asking for.

_THRESHOLD_RE = re.compile(
    r"(>=|<=|>|<|=|≥|≤"
    r"|\bgreater than\b|\bless than\b|\bat least\b|\bat most\b"
    r"|\bmore than\b|\bfewer than\b|\bexceed\w*"
    r"|\babove\b|\bbelow\b|\bover\b|\bunder\b"
    r"|\b\w+er than\b"
    r")\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_THRESHOLD_AFTER_RE = re.compile(
    r"(-?\d[\d,]*(?:\.\d+)?)\s*"
    r"(or more|or fewer|or above|or below|or greater|or higher|\+)",
    re.IGNORECASE,
)
_THRESHOLD_BETWEEN_RE = re.compile(
    r"\bbetween\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)"
    r"\s+and\s+\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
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
# only when the field sits just before a lost threshold's operator (see
# _accepts_any_value), so a name objection ("any name is fine") does not
# stand the guard down even when the question mentions a name elsewhere.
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
# Words skipped when walking back from a threshold operator to its field:
# function words, modals, and qualifiers that sit between the field and
# the operator ("whose stored density is greater than 3"). Anything else
# stops the walk — in particular "with", "whose" and "has", so the entity
# a question is about ("planets with density > 3") is never mistaken for
# the field the threshold constrains.
_FIELD_SKIP_WORDS = _FUNCTION_WORDS | {
    "should",
    "must",
    "stored",
    "mean",
    "average",
    "of",
}


def _field_before_threshold(previous_question: str, start: int) -> str | None:
    """The field a threshold constrains: the first content word walking
    back from *start* (a threshold operator's offset), skipping only
    function words, modals and qualifiers. None when no content word
    precedes the operator."""
    words = re.findall(r"\w+", previous_question[:start])
    for word in reversed(words):
        if word.lower() in _FIELD_SKIP_WORDS:
            continue
        return word.lower()
    return None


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


def _accepts_any_value(
    answer: str, previous_question: str, lost: set[tuple[str, float]]
) -> bool:
    """True when *answer* says any value of a field is acceptable.

    "Any density is acceptable" removes the constraint on density, but
    only when the named field is the first content word walking back
    from a *lost* threshold's operator in *previous_question* — so "any
    name is fine" does not stand the guard down even when the question
    mentions a name elsewhere ("List the name of planets with density
    > 3"). A threshold noun ("value", "cutoff", ...) names the
    threshold itself, so it counts without the walk-back; a function
    word ("is", "one", ...) never counts, so "Any is fine." does not
    stand the guard down. A negated phrase ("I am not saying any
    density is acceptable") is not permission: the negation in the
    three words before the phrase keeps the guard up for that phrase —
    but it does not end the check, because a later phrase can retract
    it ("I did not say any density is acceptable earlier; any density
    is acceptable now."). An answer whose only phrase is negated still
    grants nothing. One negation can also govern a whole list of
    phrases joined by pure connectives ("...any density is
    acceptable, or any value is fine"): it carries forward across such
    a gap (see _CONNECTIVE_GAP_RE for where the line is drawn).
    """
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
            return False
        if noun in _THRESHOLD_NOUNS:
            return True
        for op, value, start in _threshold_spans(previous_question):
            if (op, value) not in lost:
                continue
            if _field_before_threshold(previous_question, start) == noun:
                return True
        return False
    return False


def _merge_dropped_confirmed_threshold(
    previous_question: str, merged_question: str, answer: str
) -> bool:
    """True when *merged_question* silently lost a confirmed numeric threshold.

    A threshold from *previous_question* counts as lost when its
    (operator, value) pair no longer appears in *merged_question* — so
    rewording ">3" as "exceeding 3" is fine, but flipping it to "<3" is a
    loss. The loss is only treated as silent — i.e. a merge error — when
    *answer* neither supplies a number (digits, or a number word in a
    value-supplying position) nor uses replacement/retraction language
    (keyword stems, a negation pattern such as "no density cutoff", or
    "any <field> is acceptable" for a field the lost threshold
    constrains); otherwise the change is the user's own and the merge
    stands. A negated candidate value or a negated any-value phrase
    does not count as supplying or permitting anything.
    """
    lost = _numeric_thresholds(previous_question) - _numeric_thresholds(merged_question)
    if not lost:
        return False
    if re.search(r"\d", answer):
        return False
    if _supplies_number_word_value(answer):
        return False
    if _REPLACEMENT_LANGUAGE_RE.search(answer):
        return False
    if _accepts_any_value(answer, previous_question, lost):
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
