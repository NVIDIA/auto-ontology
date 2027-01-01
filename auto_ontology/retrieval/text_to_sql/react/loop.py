# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One ReAct episode: the model calls tools until it submits a query.

Plain Python, so the same function serves a request in
the pipeline and a rollout in an RL environment. Every message the model sees is
built here and recorded in the trajectory, so a trajectory is exactly what was
sent — which is what training on it needs.

The model alone decides what to search, what to run and when it is done. The
loop only enforces the budget, refuses repeated calls, and turns a submission
into an answer once it runs cleanly.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.conversations.semantic.digest import HEADINGS_ONLY, digest_listing
from auto_ontology.conversations.store import turn_anchors
from auto_ontology.infra.feature_flags import is_conversation_briefing_enabled
from auto_ontology.retrieval.conversation.cutoff import (
    admits_nothing,
    parse_cutoff,
    recorded_by,
)
from auto_ontology.retrieval.conversation.inventory import inventory_listing
from auto_ontology.retrieval.conversation.outline import outline_listing
from auto_ontology.retrieval.conversation.requests import standing_requests_section
from auto_ontology.retrieval.text_to_sql.agents.sql_execution import (
    QueryResponse,
    _run_sql,
    response_for_frame,
)
from auto_ontology.retrieval.text_to_sql.models import is_placeholder_string
from auto_ontology.retrieval.text_to_sql.prompts import format_dialect_rules
from auto_ontology.retrieval.text_to_sql.react import (
    config,
    evidence_conflict,
    fanout,
    precision,
    prompts,
    replayable,
)
from auto_ontology.retrieval.text_to_sql.react.context import SubmitStatus, ToolContext
from auto_ontology.retrieval.text_to_sql.react.conversation import (
    citations,
    conversation,
    cutoff_refusal,
    read_turn,
    unread_refusal,
)
from auto_ontology.retrieval.text_to_sql.react.empty_result import (
    can_probe_count,
    empty_result_rejection,
    held_back_result,
)
from auto_ontology.retrieval.text_to_sql.react.grep import grep
from auto_ontology.retrieval.text_to_sql.react.information import information
from auto_ontology.retrieval.text_to_sql.react.mode import EpisodeMode, ToolName
from auto_ontology.retrieval.text_to_sql.react.predict import Prediction, predict
from auto_ontology.retrieval.text_to_sql.react.catalog import retrieve
from auto_ontology.retrieval.text_to_sql.react.requirements import (
    requirements_rejection,
)
from auto_ontology.utils.llm_invoke import invoke_with_retry
from auto_ontology.retrieval.text_to_sql.react.run_sql import (
    count_witness,
    run_count_check,
    check_query,
    connector_for,
    join_fanouts,
    no_database_error,
    run_sql,
)

logger = logging.getLogger(__name__)

_MAX_CONSECUTIVE_NUDGES = 2
#: Conversation searches after reading the whole session notes below which a
#: prose answer is sent back once to search what they show.
_NOTES_COVERAGE_SEARCHES = 3
_TRAJECTORY_TEXT_CHARS = 2000
_REPEATED_CALL = "You already made this exact call; its result is above."


@dataclass
class Submission:
    """A query that passed the checks and ran, or an answer to an information question.

    An information answer has no ``sql`` and no ``db_response``. ``snapshot``
    marks a query that reads no table, accepted after a read that found
    nothing: it records what the data held, not a calculation that recomputes it.
    """

    sql: str
    response: str
    assumptions: str
    db_response: QueryResponse | None
    snapshot: bool = False


@dataclass
class EpisodeResult:
    """How an episode ended, and everything the model saw and did."""

    submission: Submission | None
    reason: str
    tool_calls: int
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    prediction: Prediction | None = None


def _prose_sources(ctx: ToolContext) -> str:
    """The sources this episode may answer in words from, named as the model
    would call them, so a refusal says what to do rather than only what not to."""
    offered = []
    if prompts.information_answers_offered(ctx.information_answers):
        offered.append("the catalog (purpose=information)")
    if prompts.conversation_answers_offered(ctx.conversation_answers):
        offered.append("past conversations (purpose=conversation)")
    return " or ".join(offered)


def submit(
    ctx: ToolContext,
    sql: str = "",
    response: str = "",
    assumptions: str = "",
    cited: list[str] | None = None,
    resubmit: str = "submit this version",
) -> tuple[str, Submission | None]:
    """Check and run a final query; the submission when it ran cleanly.

    A failed submission is an observation, not the end of the episode: the
    model sees why and can fix it. When the caller's budget can no longer pay
    for a query, or the caller grades the submission (``ctx.submit_sql``) and
    so runs it itself, the query is accepted after the schema checks without
    running; a query ``run_sql`` just ran keeps that result.
    The first 0-row result from a filtered query comes back with its filters
    checked against the stored values (:mod:`.empty_result`), and the first
    query that does not show a requirement the question states comes back
    before it runs (:mod:`.requirements`). The first query that applies a
    formula the supplied evidence states, where that formula conflicts with
    the question, also comes back before it runs
    (:mod:`.evidence_conflict`). After a read that found nothing, the
    first query that returns that finding without reading a table comes back,
    and a repeat is accepted marked as a snapshot (:mod:`.replayable`).

    *cited* is what the answer rests on, offered only when
    :func:`config.citations_recorded` is on. It is read against what the
    episode was shown and written down. Naming a turn that was never read
    fails a submission once, under :func:`config.citations_read_first`, and
    nothing else about it does. The gate below is unchanged: the rule is
    still that something was looked up.
    """
    # Before the checks, so that a submission recorded at any of the exits
    # below carries what it claimed; every attempt overwrites it, one citing
    # nothing included, since the submission that stands is the last one made.
    # Under the same two conditions that put cited in the schema: a model can
    # still send an argument it was not offered, and a SQL episode has no turn
    # a citation could name.
    if config.citations_recorded() and prompts.conversation_answers_offered(
        ctx.conversation_answers
    ):
        ctx.citations = citations(ctx, cited) if cited else None
        # The cutoff first: telling the model to read a turn it may not use
        # spends a call on a refusal.
        if refusal := cutoff_refusal(ctx) or unread_refusal(ctx):
            return refusal, None
    sql = (sql or "").strip().rstrip(";")
    if not sql:
        if not prompts.prose_answers_offered(
            ctx.information_answers, ctx.conversation_answers
        ):
            return "Error: sql is empty.", None
        response = (response or "").strip()
        if not response:
            return "Error: sql and response are both empty.", None
        # A stub is no answer at all: without SQL the response is the
        # final answer, and nothing downstream would catch it — so it
        # is refused here, as an empty one is, and the model can retry
        # with real words.
        if is_placeholder_string(response):
            return (
                "Error: response must be real content, not an ellipsis placeholder.",
                None,
            )
        # Either source will do, and which one is not checked against what the
        # answer says: the rule is that the words were looked up, not that they
        # came from a particular place.
        if not (ctx.information_retrieved or ctx.conversation_retrieved):
            return (
                f"Not accepted. An answer without SQL has to come from "
                f"{_prose_sources(ctx)}: retrieve what you will say first, or "
                "write a query.",
                None,
            )
        return "Accepted.", Submission("", response, assumptions, None)
    connector = connector_for(ctx, sql)
    if connector is None:
        return no_database_error(ctx, sql), None
    check = check_query(ctx, connector, sql)
    if check.problems:
        return "Not accepted. Fix these first:\n- " + "\n- ".join(check.problems), None
    diagnostic_key = (id(connector), sql)
    prior_error = ctx.count_errors.get(diagnostic_key)
    if prior_error:
        # Only a fresh verification can supersede a measured mismatch. Never
        # hand it to a grader or rerun a still-current result on resubmission.
        last = ctx.last_run
        if (
            not ctx.last_answer_attempt
            or ctx.submit_sql is not None
            or ctx.cost_status is not None
            or ctx.can_run_queries is not None
            or (last and last.sql == sql and last.connector is connector)
        ):
            # An exploratory count can be wrong at both the entity and filter
            # levels. Report both without rerunning SQL or clearing the hold.
            if missing := requirements_rejection(ctx, check.statement, resubmit):
                return f"{prior_error}\n{missing}", None
            return prior_error, None
    fanouts = join_fanouts(ctx, connector, check.statement, sql)
    # Persistent count holds must not starve independent repair feedback.
    fanout_refusal = fanout.submit_refusal(ctx, fanouts, sql, resubmit)
    if fanout_refusal and not any(f.entity_count for f in fanouts):
        return fanout_refusal, None
    if refusal := requirements_rejection(ctx, check.statement, resubmit):
        return refusal, None
    if refusal := evidence_conflict.conflict_rejection(ctx, check.statement, resubmit):
        return refusal, None
    if (
        ctx.submit_sql is not None
        and ctx.ask_user is not None
        and not ctx.last_answer_attempt
        and _can_ask(ctx)
        and (refusal := precision.submit_refusal(ctx, check.statement))
    ):
        return refusal, None
    witness = count_witness(
        sql, getattr(connector, "dialect", ""), check.statement, fanouts
    )
    if fanout_refusal:
        # Keep filter feedback separate from the persistent grain refusal.
        # One retry after an execution error, never after successful execution.
        attempts = ctx.count_diagnostics.get(diagnostic_key)
        can_verify = (
            witness is not None
            and ctx.calculation_answers
            and ctx.submit_sql is None
            and ctx.cost_status is None
            and ctx.can_run_queries is None
            and getattr(connector, "supports_statement_timeout", False) is True
        )
        if attempts == 2 or not (
            can_verify
            or can_probe_count(
                ctx, connector, check.statement, retry=attempts is not None
            )
        ):
            ctx.count_diagnostics.setdefault(diagnostic_key, 0)
            return fanout_refusal, None
    db_response = (
        None if prior_error else held_back_result(ctx, connector, check.statement)
    )
    if db_response is None:
        db_response = _last_run_response(ctx, sql, connector)
        if db_response is None:
            graded = ctx.submit_sql is not None
            if graded or not _can_run_queries(ctx):
                # Running it would be refused, and a refusal is not a wrong query.
                # A caller that grades runs the query itself and reports its
                # error; running it here first would be paid for twice.
                unrun = QueryResponse(result=[], sliced=False)
                snapshot = replayable.was_sent_back(ctx, check.statement)
                ctx.evidence_conflicts_applied = evidence_conflict.applied_conflicts(
                    ctx, check.statement
                )
                ctx.evidence_conflicts_mixed = evidence_conflict.mixed_conflicts(
                    ctx, check.statement
                )
                submission = Submission(
                    sql, (response or "").strip(), assumptions, unrun, snapshot
                )
                ctx.submitted_database = getattr(connector, "database_name", None)
                if snapshot:
                    return replayable.ACCEPTED_AS_OBSERVATION, submission
                if graded:
                    return "Accepted for grading.", submission
                return (
                    "Accepted without running it: no budget left for a query.",
                    submission,
                )
            if witness:
                try:
                    measured = run_count_check(connector, sql, witness)
                    ctx.last_run = measured
                    if measured.count_error:
                        ctx.count_errors[diagnostic_key] = measured.count_error
                        return measured.count_error, None
                    if measured.count_error is not None:
                        ctx.count_errors.pop(diagnostic_key, None)
                        fanout_refusal = None
                    elif prior_error:
                        return prior_error, None
                    db_response = response_for_frame(sql, connector, measured.frame)
                except Exception as exc:  # noqa: BLE001 — preserve the ordinary SQL error path
                    logger.warning("ReAct count verification failed", exc_info=True)
                    if (
                        isinstance(exc, TimeoutError)
                        or getattr(exc, "sqlstate", None) == "57014"
                    ):
                        if fanout_refusal:
                            ctx.count_diagnostics[diagnostic_key] = (attempts or 0) + 1
                        return (
                            "Not accepted. Count unverified: the query timed out or was canceled. No count was confirmed.",
                            None,
                        )
                    db_response = QueryResponse(
                        result=None, sliced=False, error=str(exc)
                    )
            elif prior_error:
                return prior_error, None
            else:
                db_response = _run_sql(sql, connector)
        if db_response.error:
            if fanout_refusal:
                ctx.count_diagnostics[diagnostic_key] = (attempts or 0) + 1
            return (
                f"Not accepted. The database returned an error: {db_response.error}",
                None,
            )
    if fanout_refusal:
        ctx.count_diagnostics[diagnostic_key] = 2
    snapshot = replayable.states_snapshot(ctx, check.statement, db_response)
    if snapshot:
        if rejection := replayable.snapshot_rejection(ctx, check.statement, resubmit):
            ctx.empty_result_checked[check.statement.sql()] = (connector, db_response)
            return rejection, None
    elif rejection := empty_result_rejection(
        ctx,
        connector,
        check.statement,
        db_response,
        resubmit,
        pending_refusal=fanout_refusal,
    ):
        return rejection, None
    if fanout_refusal:
        return fanout_refusal, None
    response = (response or "").strip()
    ctx.evidence_conflicts_applied = evidence_conflict.applied_conflicts(
        ctx, check.statement
    )
    ctx.evidence_conflicts_mixed = evidence_conflict.mixed_conflicts(
        ctx, check.statement
    )
    submission = Submission(sql, response, assumptions, db_response, snapshot)
    ctx.submitted_database = getattr(connector, "database_name", None)
    if snapshot:
        return replayable.ACCEPTED_AS_OBSERVATION, submission
    return "Accepted.", submission


def _last_run_response(
    ctx: ToolContext, sql: str, connector: SQLDatabase
) -> QueryResponse | None:
    """The result of the latest ``run_sql`` when it ran this same *sql* here.

    The model usually tests its final query with ``run_sql`` and then submits
    it unchanged; running it again would only repeat the cost.
    """
    last = ctx.last_run
    if last is None or last.sql != sql or last.connector is not connector:
        return None
    return response_for_frame(sql, connector, last.frame)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _call_key(name: str, args: dict) -> str:
    return f"{name}:{json.dumps(args, sort_keys=True, default=str)}"


def _set_cutoff(
    ctx: ToolContext,
    purpose: str,
    recorded_through: str | None,
    recorded_before: str | None,
) -> str | None:
    """Store the recorded-time cutoff a search stated; an error to return if any.

    Nothing is searched on an error. Searching anyway, without the limit,
    would show the model the very turns the user excluded.
    """
    if not (recorded_through or "").strip() and not (recorded_before or "").strip():
        # Leaving the date out does not lift a limit that holds nothing: the
        # user may have meant it, and a search without it would show them
        # the turns they excluded.
        return (purpose == "conversation" and ctx.cutoff_admits_nothing) or None
    if purpose != "conversation":
        return (
            "Error: recorded_through and recorded_before apply to conversation "
            "searches only."
        )
    cutoff = parse_cutoff(recorded_through, recorded_before)
    if isinstance(cutoff, str):
        return cutoff
    if (
        ctx.recorded_cutoff is not None
        and cutoff != ctx.recorded_cutoff
        and not ctx.cutoff_admits_nothing
    ):
        return (
            f"Error: this question is already limited to evidence "
            f"{ctx.recorded_cutoff.phrase()}, and that limit holds for every "
            "search. Search again without a different one."
        )
    if ctx.recorded_cutoff == cutoff:
        return ctx.cutoff_admits_nothing or None
    if ctx.memory_scope == "":
        return "No database selected, so there are no conversations to search."
    if not ctx.recorded_dates_read and not ctx.recorded_anchors:
        ctx.recorded_anchors = turn_anchors(ctx.memory_scope, owner=ctx.memory_owner)
        ctx.recorded_bounds = recorded_by(ctx.recorded_anchors)
    ctx.recorded_dates_read = True
    # Kept even when it holds nothing; only then may a restated date replace
    # it, which is how a misread year is corrected.
    ctx.recorded_cutoff = cutoff
    ctx.cutoff_admits_nothing = admits_nothing(cutoff, ctx.recorded_bounds) or ""
    return ctx.cutoff_admits_nothing or None


def _retrieve(
    ctx: ToolContext,
    query: str,
    kinds: list[str] | None,
    purpose: str,
    recorded_through: str | None = None,
    recorded_before: str | None = None,
) -> str:
    """The SQL view, or one of the other two when their source is switched on.

    One function rather than a tool each, because the three are one search
    rendered three ways and the stated direction is that the sources converge.
    A view is cheap to fold into another view; three sibling tools are not.
    """
    refusal = _set_cutoff(ctx, purpose, recorded_through, recorded_before)
    if refusal is not None:
        return refusal
    if purpose == "knowledge" and ctx.knowledge is not None:
        return ctx.knowledge(query)
    if purpose == "information" and (
        prompts.information_answers_offered(ctx.information_answers)
        or ctx.information_lookup
    ):
        answer = information(ctx, query, kinds)
        # Only once the lookup has returned: a lookup that raised must not let a
        # later answer without SQL pass as one that came from the catalog. One
        # that found nothing did return, and still counts.
        ctx.information_retrieved = True
        return answer
    if purpose == "conversation" and prompts.conversation_answers_offered(
        ctx.conversation_answers
    ):
        # The search sets conversation_retrieved itself: a refused query or a
        # missing database returns without searching, and is not evidence.
        return conversation(ctx, query)
    if purpose != "sql" or not ctx.calculation_answers:
        # The catalog is the SQL view, so falling through to it when querying
        # is switched off searches a source this episode was told not to use.
        # On a database of transcripts there is no schema behind it at all,
        # and the model spends a call to be told so -- or to be handed an
        # error from a table that need never have been touched. A source asked
        # for by name and switched off is refused too: tables in its place
        # read as that source having found nothing.
        offered = ", ".join(
            prompts.purposes_for(
                ctx.calculation_answers,
                ctx.information_answers,
                ctx.conversation_answers,
                _lookups(ctx),
            )
        )
        return (
            f"Error: purpose {purpose!r} is not available here. "
            f"Use {offered or 'submit'} instead."
        )
    return retrieve(ctx, query, kinds)


def _subjects(ctx: ToolContext) -> str:
    """Every subject the episode's memory records, by name.

    The memory is :attr:`ToolContext.memory_scope`, the one search reads: the
    chosen database, or every memory when none was chosen.

    Leaves ``ctx.conversation_retrieved`` alone, unlike a search. Names are
    the index, not the content: an answer built from this list and nothing
    else would be a reader reciting headings, which is exactly the answer
    ``submit``'s evidence rule exists to refuse.

    Refused while a recorded-time cutoff holds: the list spans every turn, so
    it would name subjects first raised after the cutoff the user set.
    """
    scope = ctx.memory_scope
    if scope == "":
        return "No database selected, so there are no conversations to list."
    if ctx.recorded_cutoff is not None:
        return (
            "Not available while this question is limited to evidence "
            f"{ctx.recorded_cutoff.phrase()}: the list covers every turn. "
            "Search with purpose=conversation instead."
        )
    return inventory_listing(
        scope,
        config.max_conversation_observation_chars(),
        owner=ctx.memory_owner,
    )


def _outline(ctx: ToolContext) -> str:
    """What the episode's memory covered, session by session.

    Leaves ``ctx.conversation_retrieved`` alone for the reason
    :func:`_subjects` does, and is refused under a cutoff for the same one.
    """
    scope = ctx.memory_scope
    if scope == "":
        return "No database selected, so there are no conversations to outline."
    if ctx.recorded_cutoff is not None:
        return (
            "Not available while this question is limited to evidence "
            f"{ctx.recorded_cutoff.phrase()}: the outline covers every turn. "
            "Search with purpose=conversation instead."
        )
    return outline_listing(
        scope,
        config.max_conversation_observation_chars(),
        owner=ctx.memory_owner,
    )


#: Follows the notes rather than sitting in the tool's description, which is
#: sent with every question: there it lengthened answers that never read the
#: notes, and they followed the user's requests less often.
_SUMMARY_FROM_NOTES = (
    "A summary goes through every part these notes show, in order, and keeps "
    "each concrete thing that happened there -- what was done, decided, fixed "
    "or changed, with its date -- rather than a selection of highlights."
)


def _text_of(reply: BaseMessage) -> str:
    """The text of *reply*, joined from its blocks when it has several."""
    content = reply.content
    if isinstance(content, list):
        content = "".join(
            part if isinstance(part, str) else str(part.get("text", ""))
            for part in content
            if isinstance(part, (str, dict))
        )
    return str(content or "").strip()


def _notes(ctx: ToolContext, start: str = "", end: str = "") -> str:
    """The dated notes written for the episode's memory, or those from *start* through *end*.

    Unlike the subject list and the outline, the notes are evidence: each line
    was written from the turns it cites, and says what happened rather than
    that something did. So a call that found notes marks the transcripts as
    read, and a summary may be answered from them.

    That is a trade-off with the tool's description, which calls the notes a
    map and asks for searches before details are reported. A summary or an
    ordering question is about the whole transcript, and the notes are the
    only evidence that covers all of it; refusing them would push the agent
    into searches that return pieces, which is what the notes exist to fix.
    A question that rests on exact wording or a figure is still steered to
    the cited turns by the description, not by this check.

    Refused under a cutoff for the reason :func:`_subjects` is.
    """
    scope = ctx.memory_scope
    if scope == "":
        return "No database selected, so there are no conversations to read."
    if ctx.recorded_cutoff is not None:
        return (
            "Not available while this question is limited to evidence "
            f"{ctx.recorded_cutoff.phrase()}: the notes cover every turn. "
            "Search with purpose=conversation instead."
        )
    whole = not (start or end)
    limit = (
        config.max_whole_notes_chars()
        if whole
        else config.max_conversation_observation_chars()
    )
    listing = digest_listing(scope, limit, owner=ctx.memory_owner, start=start, end=end)
    if not listing.startswith(("No notes", "Error:")) and HEADINGS_ONLY not in listing:
        ctx.conversation_retrieved = True
        if whole:
            ctx.whole_notes_reads += 1
        return f"{listing}\n\n{_SUMMARY_FROM_NOTES}"
    return listing


def _can_run_queries(ctx: ToolContext) -> bool:
    return ctx.can_run_queries is None or ctx.can_run_queries()


def _can_ask(ctx: ToolContext) -> bool:
    return ctx.can_ask is None or ctx.can_ask()


def _lookups(ctx: ToolContext) -> tuple[str, ...]:
    """The view-only ``retrieve`` purposes *ctx* offers."""
    offered = {
        "information": ctx.information_lookup,
        "knowledge": ctx.knowledge is not None,
    }
    return tuple(name for name in prompts.LOOKUP_PURPOSES if offered[name])


def _start_follow_up(ctx: ToolContext, question: str) -> None:
    """Make *question* the one the checks read, and drop the last one's memory.

    What the episode was shown -- tables, joins, the user's answers -- is kept:
    the follow-up is about the same data, and the conversation still holds it.
    """
    ctx.question = question
    ctx.requirements = None
    ctx.requirements_checked.clear()
    ctx.evidence_conflicts = None
    ctx.evidence_denominator_refused.clear()
    ctx.evidence_population_refused.clear()
    ctx.evidence_conflicts_applied.clear()
    ctx.evidence_conflicts_mixed.clear()
    ctx.empty_result_checked.clear()
    ctx.fanout_refused.clear()
    ctx.count_diagnostics.clear()
    ctx.count_errors.clear()
    ctx.snapshot_checked.clear()
    ctx.saw_empty_source_probe = False
    ctx.last_run = None
    ctx.graded_wrong.clear()
    ctx.ask_before_resubmit = False
    ctx.precision_asked = False
    ctx.precision_checked = False
    ctx.follow_ups += 1


def _graded(
    ctx: ToolContext,
    observation: str,
    submission: Submission | None,
    ask_offered: bool = False,
) -> tuple[str, Submission | None]:
    """*submission* sent to the caller's grader, when the caller grades.

    Only a submission the local checks accepted is sent: a refused one costs
    the caller nothing. A query already graded wrong is refused without
    grading, since sending it again would be charged for the same answer, and
    so is any query after a wrong grade until the user is asked, while the
    model is offered ``ask_user`` (*ask_offered*) and a question can still be
    paid for.
    """
    if submission is None or ctx.submit_sql is None or not submission.sql:
        return observation, submission
    if submission.sql in ctx.graded_wrong:
        return (
            "Not submitted: this exact query was already graded wrong. Change it "
            "before submitting again.",
            None,
        )
    if ctx.ask_before_resubmit and ask_offered and _can_ask(ctx):
        return (
            "Not submitted: the last submission was graded wrong, so one of its "
            "assumptions is wrong -- a reading of a term, a formula, a filter, "
            "the output columns. Ask the user about the one you are least sure "
            "of before submitting again; a question costs less than a wrong "
            "submission.",
            None,
        )
    if ctx.submit_refusal is not None and (refusal := ctx.submit_refusal()):
        return refusal, None
    outcome = ctx.submit_sql(submission)
    if outcome.status == SubmitStatus.PHASE1_PASSED and not outcome.follow_up.strip():
        # A follow-up with no question would send the episode on with nothing
        # to answer; the submission was graded correct, so it ends here.
        logger.warning("Grader passed phase 1 without a follow-up question")
        return outcome.message or observation, submission
    if outcome.status in (SubmitStatus.PASSED, SubmitStatus.UNAFFORDABLE):
        return outcome.message or observation, submission
    if outcome.status == SubmitStatus.PHASE1_PASSED:
        _start_follow_up(ctx, outcome.follow_up)
        return (
            f"{outcome.message or 'Submitted and graded correct.'}\n\n"
            f"FOLLOW-UP QUESTION\n{outcome.follow_up}"
        ), None
    ctx.graded_wrong.add(submission.sql)
    ctx.ask_before_resubmit = True
    return outcome.message or "Submitted and graded wrong.", None


def _ask_refusal(ctx: ToolContext) -> str | None:
    if _can_ask(ctx):
        return None
    return (
        "Not asked: the budget cannot pay for another question and still "
        "submit. Answer from what you have."
    )


def _submit_draft(
    ctx: ToolContext, draft: str | None, calls: int, trajectory: list[dict[str, Any]]
) -> EpisodeResult | str | None:
    """Submit the latest drafted query when the budget ended the episode.

    Returns the episode's result when the draft answers it, the grader's
    message when the draft started a follow-up question the episode should go
    on to answer, and ``None`` when the episode ends without an answer. A
    grader that raises ends the episode with the draft and ``grader_error``;
    it is not called again, since it may already have charged the submission.
    """
    if not draft:
        return None
    # The model gets no turn to resend a draft that is sent back.
    ctx.last_answer_attempt = True
    follow_ups = ctx.follow_ups
    observation, submission = submit(ctx, draft)
    try:
        observation, submission = _graded(ctx, observation, submission)
    except Exception as error:  # noqa: BLE001 — the episode's record must survive
        logger.error("Grading the draft submission failed: %s", error, exc_info=True)
        trajectory.append({"role": "error", "content": f"grader failed: {error}"})
        return EpisodeResult(submission, "grader_error", calls, trajectory)
    trajectory.append({"role": "draft_submission", "content": observation})
    if submission is not None:
        return EpisodeResult(submission, "submitted_draft", calls, trajectory)
    if ctx.follow_ups != follow_ups:
        return observation
    return None


def _with_cost_status(ctx: ToolContext, text: str) -> str:
    status = ctx.cost_status() if ctx.cost_status else None
    return f"{text}\n\n{status}" if status else text


def _ask_user(ctx: ToolContext, question: str) -> str:
    if question in ctx.answered_questions:
        return _REPEATED_CALL
    if refusal := _ask_refusal(ctx):
        return refusal
    reply = ctx.ask_user(question)
    ctx.answered_questions.add(question)
    ctx.ask_before_resubmit = False
    if precision.mentions_precision(question):
        ctx.precision_asked = True
    return reply


def _dispatch(
    ctx: ToolContext, name: str, args: dict, offered: list[str]
) -> tuple[str, Submission | Prediction | None]:
    # A model that omits *purpose* gets the first source this episode offers,
    # not whichever one happened to be written here. Defaulting to "sql" sent a
    # conversation-only episode to the catalog, which on a database of
    # transcripts holds nothing and may not even have the tables to be asked.
    purposes = prompts.purposes_for(
        ctx.calculation_answers,
        ctx.information_answers,
        ctx.conversation_answers,
        _lookups(ctx),
    )
    first_purpose = purposes[0] if purposes else "sql"
    handlers: dict[str, Callable[..., str]] = {
        ToolName.RETRIEVE: lambda query="", kinds=None, purpose=first_purpose, recorded_through=None, recorded_before=None: (
            _retrieve(ctx, query, kinds, purpose, recorded_through, recorded_before)
        ),
        ToolName.READ_TURN: lambda conversation="", turn=0: read_turn(
            ctx, conversation, turn
        ),
        ToolName.SUBJECTS: lambda: _subjects(ctx),
        ToolName.OUTLINE: lambda: _outline(ctx),
        ToolName.NOTES: lambda start="", end="": _notes(ctx, start, end),
        ToolName.RUN_SQL: lambda sql="": run_sql(ctx, sql),
        ToolName.GREP: lambda page=0, pattern="", offset=0: grep(
            ctx, page, pattern, offset
        ),
        ToolName.ASK_USER: lambda question: _ask_user(ctx, question),
    }
    try:
        if name not in offered:
            return f"Unknown tool {name!r}. Use {', '.join(offered)}.", None
        sql = args.get("sql")
        if (
            name in (ToolName.RUN_SQL, ToolName.SUBMIT)
            and sql is not None
            and not isinstance(sql, str)
        ):
            return f"Wrong arguments for {name}: sql must be a string.", None
        ask_offered = ToolName.ASK_USER in offered
        if name == ToolName.SUBMIT:
            return _graded(ctx, *submit(ctx, **args), ask_offered)
        if name == ToolName.RUN_SQL and prompts.is_answer(name, args):
            final_args = {k: v for k, v in args.items() if k != "final"}
            return _graded(
                ctx,
                *submit(ctx, **final_args, resubmit="run this version with final=true"),
                ask_offered,
            )
        if name == ToolName.RUN_SQL and not config.submit_tool_enabled():
            args = {k: v for k, v in args.items() if k == "sql"}
        if name == ToolName.PREDICT:
            return predict(ctx, **args)
        return handlers[name](**args), None
    except TypeError as error:
        return f"Wrong arguments for {name}: {error}", None
    except Exception as error:  # noqa: BLE001 — a failing tool must not end the question
        logger.warning("ReAct tool %s raised", name, exc_info=True)
        return f"{name} failed: {error}", None


def run_episode(
    llm: BaseChatModel,
    ctx: ToolContext,
    question: str,
    evidence: str | None = None,
    dialect: str | None = None,
    mode: EpisodeMode = EpisodeMode.SQL,
    custom_prompts: str | None = None,
    sql_examples: list[dict[str, str]] | None = None,
    value_anchors: list[dict[str, str]] | None = None,
    shorten_answer: bool = False,
) -> EpisodeResult:
    """Run the model with *mode*'s tools until it answers or the budget ends.

    ``sql`` answers with ``submit``, ``predict`` with ``predict``, and ``auto``
    offers both and lets the model choose. *custom_prompts* is the
    organization's sections from :func:`prompts.custom_prompts_section`.
    *sql_examples*, *value_anchors* and *shorten_answer* shape a SQL answer, so
    a ``predict`` episode ignores them. When *ctx* has ``ask_user`` and
    :func:`config.ask_user_enabled` is on, or *ctx* has ``submit_sql``, a
    ``sql`` episode offers the
    ``ask_user`` tool beside its own, except on the turns for the answer alone
    (the last one, and those after the queries run out); each call of it
    counts against the budget like any other.

    The *evidence* argument is the episode's evidence: the prompt shows
    it to the model, and the submit-time conflict check reads it from
    the context, not from this argument. So resolve the effective
    evidence here and use it for both: the argument wins when given,
    and the context's evidence stands when the caller omits it —
    otherwise a caller that passes evidence only as an argument gets
    its prompt shown but its conflicts never read. The *question*
    argument is the episode's question the same way: when the context
    has none, it stands, so the conflict check reads the question the
    episode was actually asked — a nonempty standalone question
    already on the context is kept. The extraction client is the
    same: when the context has none, the episode's model reads the
    conflicts, so a direct caller that supplies only *llm* does not
    get an empty check cached — an explicitly supplied client is
    kept.
    """
    if evidence is None:
        evidence = ctx.evidence
    else:
        ctx.evidence = evidence
    if not ctx.question:
        # The episode's question is the one the checks read: a direct
        # caller that passes the question only as this argument leaves
        # the context's question blank, and the submit-time conflict
        # check then reads nothing.
        ctx.question = question
    if ctx.prediction_llm is None:
        ctx.prediction_llm = llm
    # A predict episode ends with a prediction; a no-calculation episode
    # cannot write a query at all. Neither wants the dialect rules, the
    # exemplars or the value anchors, all of which only shape SQL.
    writes_sql = mode != EpisodeMode.PREDICT and ctx.calculation_answers
    # Read here rather than inside ``prompts``, which stays a pure function of
    # its arguments so a prompt can be asserted without a database.
    briefing = ctx.conversation_answers and is_conversation_briefing_enabled()
    cover_notes = briefing and not ctx.calculation_answers
    system_prompt = prompts.system_prompt_for(
        mode,
        dialect,
        calculation_answers=ctx.calculation_answers,
        information_answers=ctx.information_answers,
        conversation_answers=ctx.conversation_answers,
        conversation_briefing=briefing,
        answer_shape=briefing,
        summary_coverage=briefing,
    )
    if custom_prompts:
        system_prompt = f"{system_prompt}\n\n{custom_prompts}"
    if prompts.conversation_answers_offered(
        ctx.conversation_answers
    ) and ctx.memory_scope not in ("", None):
        requests = standing_requests_section(
            ctx.memory_scope,
            prompts.STANDING_REQUESTS_HEADING,
            config.max_standing_requests_chars(),
            owner=ctx.memory_owner,
        )
        if requests:
            system_prompt = f"{system_prompt}\n\n{requests}"
    # Dialect rules, e.g. for MySQL: do not CAST or ROUND computed values,
    # which changes the digits an exact grader compares.
    dialect_rules = format_dialect_rules(dialect).strip() if writes_sql else ""
    if dialect_rules:
        system_prompt = f"{system_prompt}\n\n{dialect_rules}"
    if shorten_answer and writes_sql:
        system_prompt = f"{system_prompt}\n\n{prompts.SHORT_ANSWER_RULES}"
    can_ask = ctx.ask_user is not None and (
        ctx.submit_sql is not None or config.ask_user_enabled()
    )
    if ctx.submit_sql is not None and writes_sql:
        rules = prompts.interactive_rules(can_ask=can_ask, lookups=_lookups(ctx))
        system_prompt = f"{system_prompt}\n\n{rules}"
    # Anchored, a phrase's stored spelling is already in the message; a column's
    # sample values beside it would only compete with it as the value to filter on.
    ctx.value_anchors_shown = bool(
        writes_sql and prompts.value_anchors_section(value_anchors)
    )
    user_message = prompts.user_message(
        question,
        evidence,
        value_anchors=value_anchors if writes_sql else None,
        sql_examples=sql_examples if writes_sql else None,
    )
    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=_with_cost_status(ctx, user_message)),
    ]
    trajectory: list[dict[str, Any]] = [
        {"role": m.type, "content": m.content} for m in messages
    ]

    def tools_now(last_turn: bool, out_of_queries: bool) -> list[dict]:
        # Read each turn: a caller that charges for asking can stop affording
        # it mid-episode, and the tool should go with it.
        asks = can_ask and _can_ask(ctx)
        # A graded episode charges queries alone: lookups and questions stay
        # free of them, and after a wrong grade the next submission waits for
        # a question, so only run_sql goes when the queries run out.
        graded_lookups = (
            out_of_queries
            and not last_turn
            and ctx.submit_sql is not None
            and mode == EpisodeMode.SQL
        )
        keep_lookups = graded_lookups and config.submit_tool_enabled()
        tools = prompts.tools_for(
            mode,
            last_turn=last_turn or (out_of_queries and not keep_lookups),
            calculation_answers=ctx.calculation_answers,
            information_answers=ctx.information_answers,
            conversation_answers=ctx.conversation_answers,
            conversation_briefing=briefing,
            ask_user=asks,
            lookups=_lookups(ctx),
        )
        if keep_lookups:
            return [t for t in tools if t["function"]["name"] != ToolName.RUN_SQL]
        if asks and graded_lookups:
            tools = [*tools, prompts.ASK_USER_TOOL]
        return tools

    offered: list[str] = []
    bound = llm
    budget = ctx.max_tool_calls or config.max_tool_calls()
    calls = 0
    nudges = 0
    made: set[str] = set()
    draft: str | None = None
    out_of_queries = False
    notes_read = False
    searches_at_notes = 0
    coverage_reminded = False

    while True:
        last_turn = calls >= budget
        if writes_sql and not out_of_queries and not _can_run_queries(ctx):
            out_of_queries = True
            no_queries_left = prompts.no_queries_left_for()
            messages.append(HumanMessage(content=no_queries_left))
            trajectory.append({"role": "human", "content": no_queries_left})
        if last_turn:
            last_call = prompts.last_call_for(
                mode,
                calculation_answers=ctx.calculation_answers,
                information_answers=ctx.information_answers,
                conversation_answers=ctx.conversation_answers,
            )
            messages.append(HumanMessage(content=last_call))
            trajectory.append({"role": "human", "content": last_call})
        tools = tools_now(last_turn, out_of_queries)
        if [t["function"]["name"] for t in tools] != offered:
            offered = [t["function"]["name"] for t in tools]
            bound = llm.bind_tools(tools)
        try:
            reply = invoke_with_retry(
                bound, messages, max_attempts=config.model_retries()
            )
        except Exception as error:  # noqa: BLE001
            logger.error("ReAct turn failed: %s", error, exc_info=True)
            trajectory.append({"role": "error", "content": str(error)})
            return EpisodeResult(None, "model_error", calls, trajectory)

        messages.append(reply)
        tool_calls = list(getattr(reply, "tool_calls", None) or [])
        trajectory.append(
            {
                "role": "ai",
                "content": _clip(str(reply.content or ""), _TRAJECTORY_TEXT_CHARS),
                "tool_calls": [
                    {"name": c["name"], "args": c["args"]} for c in tool_calls
                ],
            }
        )

        if not tool_calls:
            nudges += 1
            if last_turn or nudges > _MAX_CONSECUTIVE_NUDGES:
                if out_of_queries:
                    fallback = _submit_draft(ctx, draft, calls, trajectory)
                    if isinstance(fallback, EpisodeResult):
                        return fallback
                    if fallback is not None:
                        draft, nudges = None, 0
                        messages.append(
                            HumanMessage(content=_with_cost_status(ctx, fallback))
                        )
                        continue
                written = _text_of(reply)
                if cover_notes and last_turn and written and ctx.conversation_retrieved:
                    # Out of calls, the reader sometimes writes its answer as
                    # text instead of submitting it. Submitted as it is, with
                    # the checks a submission gets and no turn to resend.
                    ctx.last_answer_attempt = True
                    observation, submission = submit(ctx, response=written)
                    trajectory.append(
                        {"role": "text_submission", "content": observation}
                    )
                    if submission is not None:
                        return EpisodeResult(submission, "submitted", calls, trajectory)
                return EpisodeResult(None, "no_submission", calls, trajectory)
            nudge = prompts.nudge_for(
                mode,
                calculation_answers=ctx.calculation_answers,
                information_answers=ctx.information_answers,
                conversation_answers=ctx.conversation_answers,
            )
            messages.append(HumanMessage(content=nudge))
            trajectory.append({"role": "human", "content": nudge})
            continue
        nudges = 0
        answered_over_budget = False

        for call in tool_calls:
            name = call.get("name") or ""
            args = call.get("args") or {}
            sql = args.get("sql")
            if (
                name in (ToolName.RUN_SQL, ToolName.SUBMIT)
                and isinstance(sql, str)
                and sql.strip()
            ):
                draft = sql
            key = _call_key(name, args)
            answer: Submission | Prediction | None
            answers = prompts.is_answer(name, args)
            if calls >= budget and (not answers or answered_over_budget):
                # Past the budget a reply gets one answer attempt; each attempt
                # can run SQL, so further ones in the same reply are refused.
                observation, answer = (prompts.out_of_calls_for(mode), None)
            elif key in made and not answers and name != ToolName.ASK_USER:
                # Counted though not run: otherwise a model that repeats one
                # call never reaches the budget and the episode never ends.
                # ask_user refuses its own repeats, and only once answered: a
                # call that failed to reach the user must be able to retry.
                calls += 1
                observation, answer = (_REPEATED_CALL, None)
            else:
                if calls >= budget:
                    answered_over_budget = True
                ctx.last_answer_attempt = calls >= budget
                made.add(key)
                calls += 1
                follow_ups = ctx.follow_ups
                notes_reads = ctx.whole_notes_reads
                observation, answer = _dispatch(ctx, name, args, offered)
                if ctx.follow_ups != follow_ups:
                    # The draft answered the question before; submitted for
                    # the follow-up when the budget ends, it would be wrong.
                    draft = None
                if ctx.whole_notes_reads > notes_reads:
                    notes_read, searches_at_notes = True, ctx.conversation_searches
            if (
                isinstance(answer, Submission)
                and cover_notes
                and notes_read
                and not coverage_reminded
                and not answer.sql
                and ctx.conversation_searches - searches_at_notes
                < _NOTES_COVERAGE_SEARCHES
                and calls < budget
            ):
                coverage_reminded = True
                observation, answer = prompts.NOTES_COVERAGE_REMINDER, None
            if answer is None:
                observation = _with_cost_status(ctx, observation)
            messages.append(
                ToolMessage(content=observation, tool_call_id=call.get("id") or name)
            )
            trajectory.append({"role": "tool", "name": name, "content": observation})
            if isinstance(answer, Submission):
                return EpisodeResult(answer, "submitted", calls, trajectory)
            if isinstance(answer, Prediction):
                return EpisodeResult(
                    None, "predicted", calls, trajectory, prediction=answer
                )

        if last_turn:
            if out_of_queries:
                fallback = _submit_draft(ctx, draft, calls, trajectory)
                if isinstance(fallback, EpisodeResult):
                    return fallback
                if fallback is not None:
                    draft = None
                    messages.append(
                        HumanMessage(content=_with_cost_status(ctx, fallback))
                    )
                    continue
            return EpisodeResult(None, "budget_exhausted", calls, trajectory)
