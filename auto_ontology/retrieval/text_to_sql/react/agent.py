# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pipeline step that answers a question with one ReAct episode.

It hands a query to ``format_and_respond`` in the shape that node reads, ends
the run itself with a KumoRFM prediction's response, or hands off to
``unconstructable_sql_response`` when the episode ends without an answer.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict

from langchain_core.messages import AIMessage

from auto_ontology.dal.sql_attribute_reviews import incompatible_reviewed_sql
from auto_ontology.infra.feature_flags import (
    SLACK_CONVERSATION_ENABLED_KEY,
    is_flag_enabled,
)
from auto_ontology.retrieval.evidence import serialize_citations
from auto_ontology.retrieval.text_to_sql.base import BaseAgent, record_thought
from auto_ontology.retrieval.text_to_sql.models import (
    SQLGenerationModel,
    is_placeholder_string,
)
from auto_ontology.retrieval.text_to_sql.react import evidence_conflict
from auto_ontology.retrieval.text_to_sql.react.answer_synthesis import (
    synthesize_answer,
)
from auto_ontology.retrieval.text_to_sql.react.config import answer_synthesis_enabled
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.loop import run_episode
from auto_ontology.retrieval.text_to_sql.react.mode import ToolName, episode_mode
from auto_ontology.retrieval.text_to_sql.react.provenance import custom_analyses_used
from auto_ontology.retrieval.text_to_sql.react.run_sql import connector_for
from auto_ontology.retrieval.text_to_sql.state import (
    AgentState,
    resolve_sources,
    get_standalone_question,
)

STEP_NAME = "react_sql_agent"

_UNANSWERED = (
    "I couldn't write a query that answers this question from the data I could "
    "find. Try rephrasing it, or name the table or measure you mean."
)
# A model call that failed says nothing about the question, so asking the user
# to rephrase it would send them after the wrong problem.
_MODEL_UNAVAILABLE = (
    "I couldn't reach the language model, so no query was written. This is not "
    "a problem with your question: try again in a moment."
)

_NO_ASSUMPTIONS = "No assumptions were needed beyond what the question states."
_SNAPSHOT = (
    "The SQL reads no table: it states what an earlier query found in the "
    "current data and does not recompute the answer when the data changes."
)
_STALE_TURN_KEYS = ("react_citations", "react_unread_refused", "final_response")


def _tool_thought(call: dict[str, Any]) -> str:
    args = call.get("args") or {}
    name = call.get("name")
    if name == ToolName.RETRIEVE and args.get("purpose") == "information":
        return f"Looking up the catalog: {args.get('query') or 'everything'}"
    if name == ToolName.RETRIEVE and args.get("purpose") == "conversation":
        return f"Looking through past conversations: {args.get('query', '')}"
    if name == ToolName.RETRIEVE:
        return f"Searching for: {args.get('query', '')}"
    if name == ToolName.READ_TURN:
        return f"Reading turn {args.get('turn', '')} of {args.get('conversation', '')}."
    if name == ToolName.SUBJECTS:
        return "Listing what the past conversations are about."
    if name == ToolName.OUTLINE:
        return "Outlining the past conversations in order."
    if name == ToolName.NOTES:
        return "Reading notes on the past conversations."
    if name == ToolName.RUN_SQL and str(args.get("final")).lower() != "true":
        return "Running a query to check the data."
    if name == ToolName.PREDICT:
        return "Predicting with KumoRFM."
    if name == ToolName.GREP:
        return f"Searching a saved result for: {args.get('pattern', '')}"
    if name == ToolName.SUBMIT and not str(args.get("sql") or "").strip():
        return "Answering from what is recorded, without a query."
    return "Submitting the final query."


def tables_in_database(tables: list[dict], database_name: str) -> list[dict]:
    """*tables* of *database_name*, ignoring case as routing does, plus untagged ones."""
    wanted = database_name.casefold()
    return [
        t
        for t in tables
        if not t.get("database_name") or str(t["database_name"]).casefold() == wanted
    ]


class ReactSQLAgent(BaseAgent):
    """Answer the question by letting the model search, query and submit."""

    def __init__(self) -> None:
        super().__init__("react_sql_agent", failure_decision="unconstructable")

    def validate_input(self, state: AgentState) -> bool:
        # Connectors only when there is querying to do. An episode that answers
        # from the catalog or from past conversations needs no warehouse, which
        # is the only way a database that holds transcripts and no tables can
        # be asked anything at all.
        if not state.get("initial_question"):
            return False
        return (
            bool(state.get("connectors")) or not resolve_sources(state)["calculation"]
        )

    def clean_failure_path_state(self, path_state: Dict[str, Any]) -> Dict[str, Any]:
        for stale_key in _STALE_TURN_KEYS:
            path_state.pop(stale_key, None)
        return path_state

    def execute(self, state: AgentState) -> Dict[str, Any]:
        path_state = self.clean_failure_path_state(dict(state.get("path_state") or {}))
        sources = resolve_sources(state)
        ctx = ToolContext(
            connectors=list(state.get("connectors") or []),
            database_name=path_state.get("target_db"),
            database_chosen=path_state.get(
                "target_db_chosen", bool(path_state.get("target_db"))
            ),
            memory_owner=state.get("memory_owner"),
            slack_memory=sources["conversation"]
            and is_flag_enabled(SLACK_CONVERSATION_ENABLED_KEY),
            uploaded_memory=sources["conversation"],
            calculation_answers=sources["calculation"],
            information_answers=sources["information"],
            conversation_answers=sources["conversation"],
            question=get_standalone_question(state),
            evidence=state.get("evidence") or "",
            prediction_llm=state.get("llm"),
            custom_prompts=state.get("custom_prompts") or "",
            incompatible_reviewed_sql=incompatible_reviewed_sql,
        )
        connector = connector_for(ctx)
        dialect = getattr(connector, "dialect", None)
        result = run_episode(
            state.get("reasoning_llm") or state["llm"],
            ctx,
            question=get_standalone_question(state),
            evidence=state.get("evidence"),
            dialect=dialect,
            mode=episode_mode(state.get("prediction_override")),
            custom_prompts=state.get("custom_prompts"),
            sql_examples=state.get("sql_examples"),
            value_anchors=state.get("value_anchors"),
            shorten_answer=bool(state.get("shorten_answer")),
        )

        for step in result.trajectory:
            for call in step.get("tool_calls") or []:
                record_thought(path_state, STEP_NAME, _tool_thought(call))
        path_state["react_trajectory"] = result.trajectory
        path_state["react_end_reason"] = result.reason
        # What the answer said it rests on, sorted against what was shown.
        # Beside the trajectory rather than in it: the trajectory is what the
        # model saw, and this is what was made of it afterwards. Cleared first:
        # path_state arrives from the turn before, and its record is not this one's.
        path_state.pop("react_citations", None)
        path_state.pop("react_unread_refused", None)
        # The same goes for a model error this agent recorded on an earlier turn;
        # one another agent recorded is left for whoever reads it.
        if (path_state.get("error") or {}).get("agent") == self.agent_name:
            path_state.pop("error")
        if ctx.citations is not None:
            path_state["react_citations"] = asdict(ctx.citations)
        if ctx.unread_refused:
            path_state["react_unread_refused"] = list(ctx.unread_refused)
        path_state["relevant_tables"] = list(ctx.seen_tables.values())

        if result.prediction is not None:
            response = result.prediction.response
            markdown = str(response.get("response") or "")
            path_state["formatted_response"] = markdown
            # A prediction runs no SQL, so saved analyses stop at "retrieved".
            # It also never comes from ``submit(cited=...)``, so it carries no
            # conversation citations.
            response = {
                **response,
                "custom_analyses_used": custom_analyses_used(ctx, None, dialect),
            }
            response.pop("citations", None)
            path_state["final_response"] = response
            if not result.prediction.answered:
                path_state["target_db"] = None
            elif result.prediction.database:
                path_state["target_db"] = result.prediction.database
            return {
                "decision": "predicted",
                "messages": list(state.get("messages") or [])
                + [AIMessage(content=markdown)],
                "path_state": path_state,
            }

        submission = result.submission
        path_state["sql_is_snapshot"] = bool(submission and submission.snapshot)
        if submission is None:
            self.logger.info("ReAct episode ended without an answer: %s", result.reason)
            if result.reason == "model_error":
                path_state["unconstructable_explanation"] = _MODEL_UNAVAILABLE
                path_state["error"] = {
                    "type": "ModelError",
                    "message": _last_error(result.trajectory),
                    "agent": self.agent_name,
                }
            else:
                path_state["unconstructable_explanation"] = (
                    ctx.prediction_refusal or _UNANSWERED
                )
            path_state["custom_analyses_used"] = custom_analyses_used(
                ctx, None, dialect
            )
            return {"decision": "unconstructable", "path_state": path_state}

        if submission.db_response is None:
            # Nothing ran on a database the episode only defaulted to, and the
            # answer may rest on another one's memory: naming it would file the
            # answer there.
            if not ctx.database_chosen:
                path_state["target_db"] = None
            path_state["formatted_response"] = submission.response
            final_response: dict[str, Any] = {
                "response": submission.response,
                "sql_code": "",
                "sql_columns": [],
                "custom_analyses_used": custom_analyses_used(ctx, None, dialect),
                "sql_response_from_db": None,
            }
            checked_citations = serialize_citations(ctx.citations)
            if checked_citations is not None:
                final_response["citations"] = checked_citations
            path_state["final_response"] = final_response
            return {
                "decision": "information_answer",
                "messages": list(state.get("messages") or [])
                + [AIMessage(content=submission.response)],
                "path_state": path_state,
            }

        if ctx.submitted_database:
            path_state["relevant_tables"] = tables_in_database(
                path_state["relevant_tables"], ctx.submitted_database
            )
            path_state["target_db"] = ctx.submitted_database
        path_state["sql_code"] = submission.sql
        analyses_used = custom_analyses_used(ctx, submission.sql, dialect)
        if answer_synthesis_enabled():
            # ``state["llm"]`` is the non-reasoning client (``text_to_sql.main``
            # builds it with ``get_non_reasoning_llm_client``); the reasoning model
            # is ``state["reasoning_llm"]`` and stays on the loop. If the
            # non-reasoning call fails, ``invoke_with_structured_output`` retries
            # once on the reasoning model before synthesis gives up to the
            # rows-only answer.
            # A stub draft is no answer at all here either: synthesis can
            # keep the draft verbatim when the result exceeds its preview,
            # so normalise it to an empty draft before calling — its
            # empty-draft fallback then provides the result prose, as the
            # synthesis-off path already does below.
            draft = (
                submission.response
                if submission.response
                and not is_placeholder_string(submission.response)
                else ""
            )
            answer = synthesize_answer(
                state["llm"],
                question=get_standalone_question(state),
                sql=submission.sql,
                draft=draft,
                assumptions=submission.assumptions,
                result=submission.db_response.result,
                sliced=bool(getattr(submission.db_response, "sliced", False)),
                semantic_metadata={
                    "relevant_tables": path_state["relevant_tables"],
                    "custom_analyses_used": analyses_used,
                },
            )
        else:
            # Off by default: the answer is what the model wrote at ``submit``.
            # A stub draft is no answer at all: it falls back to the result
            # prose, as an empty one does, before any conflict note is
            # appended — otherwise the note alone would let the ellipsis
            # through as the answer.
            answer = (
                submission.response
                if submission.response
                and not is_placeholder_string(submission.response)
                else "Here is the result of the query."
            )
        assumptions = submission.assumptions
        if submission.snapshot:
            # Added here rather than asked of synthesis, which can drop it.
            answer = f"{answer}\n\n{_SNAPSHOT}"
            assumptions = f"{assumptions}\n{_SNAPSHOT}".strip()
        if ctx.evidence_conflicts_applied:
            # Same reason: an answer that follows evidence the question
            # contradicts must say so, whoever wrote its words.
            note = evidence_conflict.answer_note(ctx.evidence_conflicts_applied)
            answer = f"{answer}\n\n{note}"
            assumptions = f"{assumptions}\n{note}".strip()
        if ctx.evidence_conflicts_mixed:
            # Same reason, neutrally: one ratio follows the evidence's
            # basis and another follows the question's, so the answer
            # must not claim it follows either side — but it must say
            # the two conflict, or the user gets the conflicting
            # number with no disclosure at all.
            note = evidence_conflict.mixed_basis_note(ctx.evidence_conflicts_mixed)
            answer = f"{answer}\n\n{note}"
            assumptions = f"{assumptions}\n{note}".strip()
        population_conflicts = evidence_conflict.episode_population_conflicts(ctx)
        if population_conflicts:
            # Same reason again, and the note is neutral — both phrases
            # are grounded in the two texts, so it is true whichever
            # population the query used and never claims a side was
            # followed. Without it, an answer under a population conflict
            # could present its number as if the two inputs agreed.
            note = evidence_conflict.population_note(population_conflicts)
            answer = f"{answer}\n\n{note}"
            assumptions = f"{assumptions}\n{note}".strip()
        path_state["sql_generation_result"] = SQLGenerationModel(
            thought=assumptions or _NO_ASSUMPTIONS,
            sql_code=submission.sql,
            response=answer,
        )
        path_state["sql_response_from_db"] = submission.db_response.result
        path_state["custom_analyses_used"] = analyses_used
        path_state.setdefault("candidates", [])
        return {"decision": "valid_sql", "path_state": path_state}


def _last_error(trajectory: list[dict]) -> str:
    """The text of the episode's last recorded error, or "" without one."""
    for step in reversed(trajectory):
        if step.get("role") == "error":
            return str(step.get("content") or "")
    return ""
