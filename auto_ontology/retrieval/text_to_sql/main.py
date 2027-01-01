# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import time
from typing import Generator

from langchain_core.messages import HumanMessage

from auto_ontology.retrieval.text_to_sql.pipeline import (
    UNCONSTRUCTABLE_STEP,
    create_steps,
    run_steps,
)
from auto_ontology.connectors.registry import ConnectorSnapshot
from auto_ontology.infra import feature_flags
from auto_ontology.retrieval.evidence import serialize_citations
from auto_ontology.retrieval.text_to_sql.connector_routing import (
    resolve_target_database_name,
)
from auto_ontology.retrieval.text_to_sql.node_labels import NODE_LABELS
from auto_ontology.retrieval.text_to_sql.react.agent import STEP_NAME as REACT_STEP
from auto_ontology.retrieval.text_to_sql.react.config import submit_tool_enabled
from auto_ontology.retrieval.text_to_sql.react.prompts import custom_prompts_section
from auto_ontology.retrieval.text_to_sql.state import (
    AgentState,
    AgentRequest,
    resolve_sources,
)
from auto_ontology.utils.llm_invoke import (
    get_llm_client,
    get_non_reasoning_llm_client,
)

logger = logging.getLogger(__name__)

# Per-turn keys that must not survive from an earlier turn's ``path_state``.
_STALE_PATH_STATE_KEYS = (
    "error",
    "react_citations",
    "react_unread_refused",
    "final_response",
)
_ACCEPTED_CITATION_DECISIONS = frozenset({"valid_sql", "information_answer"})


class AgentRunError(RuntimeError):
    """Pipeline failure carrying the last node and recoverable partial answer."""

    def __init__(
        self,
        message: str,
        *,
        node: str | None = None,
        partial_answer: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.node = node
        self.partial_answer = partial_answer or {}


try:
    llm_client = get_non_reasoning_llm_client()
except (ValueError, EnvironmentError) as e:
    logger.error("Failed to initialize non-reasoning LLM client: %s", e)
    llm_client = None

try:
    reasoning_llm_client = get_llm_client()
except (ValueError, EnvironmentError) as e:
    logger.error("Failed to initialize reasoning LLM client: %s", e)
    reasoning_llm_client = None

steps = create_steps()


def _resolve_target_database(
    target_db: str,
    connectors: list,
    unavailable_connectors: list[str],
    *,
    allow_unavailable: bool = False,
) -> str:
    """Resolve *target_db* against the snapshot before canonicalizing it."""
    snapshot = ConnectorSnapshot(tuple(connectors), tuple(unavailable_connectors))
    matched = snapshot.resolve(target_db)
    if matched is not None:
        return str(matched.database_name)
    if snapshot.unavailable(target_db):
        if allow_unavailable:
            requested = target_db.strip()
            pending_names = [
                pending.strip() for pending in unavailable_connectors if pending.strip()
            ]
            if requested in pending_names:
                return requested
            folded = list(
                dict.fromkeys(
                    name
                    for name in pending_names
                    if name.casefold() == requested.casefold()
                )
            )
            if len(folded) == 1:
                return folded[0]
            if len(folded) > 1:
                raise ValueError(
                    f"target_db {target_db!r} is ambiguous across configured "
                    f"databases ({', '.join(folded)})."
                )
            return requested
        raise ValueError(f"Database {target_db.strip()!r} is currently unavailable.")
    return resolve_target_database_name(target_db, connectors)


def _build_state(payload: AgentRequest) -> AgentState:
    sources = resolve_sources(payload)
    if not any(sources.values()):
        raise ValueError(
            "AgentRequest turns off calculation, information and "
            "conversation, which leaves the agent nothing it may do. Switch at "
            "least one on."
        )
    # An answer in words goes through the submit tool, so without it an
    # episode that may not query has no way to answer at all.
    if not sources["calculation"] and not submit_tool_enabled():
        raise ValueError(
            "calculation=False needs the submit tool to answer in words, and "
            "TEXT_TO_SQL_REACT_SUBMIT_TOOL turns it off. Enable the submit tool "
            "or set calculation=True."
        )

    connectors = payload.get("connectors", [])
    unavailable_connectors = list(payload.get("unavailable_connectors") or [])
    # Only querying needs a warehouse. Without that exemption a database that
    # holds transcripts and no tables could not be asked anything, which is the
    # case conversation search exists for.
    if not connectors and sources["calculation"]:
        raise ValueError(
            "AgentRequest is missing required 'connectors'. "
            "Provide a non-empty list of database connectors, each with a valid 'dialect' attribute, "
            "or set calculation=False to answer without querying."
        )

    prediction_override = payload.get("prediction")
    if prediction_override is True and not feature_flags.is_flag_enabled(
        "kumo_prediction_enabled"
    ):
        raise ValueError(
            "prediction=true was requested but the prediction flow is not "
            "enabled on this deployment (the kumo_prediction_enabled flag is off)."
        )

    initial_path_state = dict(payload.get("path_state") or {})
    for stale_key in _STALE_PATH_STATE_KEYS:
        initial_path_state.pop(stale_key, None)

    transcript_only_scope = (
        not connectors
        and sources["conversation"]
        and not (sources["calculation"] or sources["information"])
    )
    allow_unavailable_target = not sources["calculation"]
    prior_target_db = initial_path_state.get("target_db")
    prior_target_db_chosen = bool(
        initial_path_state.get("target_db_chosen", bool(prior_target_db))
    )
    target_db = payload.get("target_db")
    if target_db:
        initial_path_state["target_db_chosen"] = True
        if transcript_only_scope:
            # A transcript-only scope need not have a warehouse connector.
            # The memory tools still enforce both this scope and its owner.
            initial_path_state["target_db"] = target_db.strip()
        else:
            initial_path_state["target_db"] = _resolve_target_database(
                target_db,
                connectors,
                unavailable_connectors,
                allow_unavailable=allow_unavailable_target,
            )
    elif unavailable_connectors and not prior_target_db_chosen:
        # Never carry a single-connector default from an earlier turn into a
        # partial outage; table-based routing must pick the database instead.
        initial_path_state.pop("target_db", None)
        initial_path_state["target_db_chosen"] = False
    elif prior_target_db and prior_target_db_chosen:
        initial_path_state["target_db_chosen"] = True
        if transcript_only_scope:
            initial_path_state["target_db"] = str(prior_target_db).strip()
        else:
            initial_path_state["target_db"] = _resolve_target_database(
                str(prior_target_db),
                connectors,
                unavailable_connectors,
                allow_unavailable=allow_unavailable_target,
            )
    elif len(connectors) == 1 and not unavailable_connectors:
        initial_path_state["target_db_chosen"] = False
        connector_db = getattr(connectors[0], "database_name", None)
        if connector_db:
            initial_path_state["target_db"] = connector_db
    else:
        initial_path_state["target_db_chosen"] = False

    submitted_question = payload["question"].strip()
    processing_question = (
        payload.get("processing_question") or ""
    ).strip() or submitted_question
    # Keep the exact submitted turn separate from a standalone follow-up rewrite.
    initial_path_state["processing_question"] = processing_question

    state: dict = {
        "llm": llm_client,
        "reasoning_llm": reasoning_llm_client,
        "initial_question": submitted_question,
        "evidence": payload.get("evidence") or "",
        "calculation": sources["calculation"],
        "information": sources["information"],
        "conversation": sources["conversation"],
        "memory_owner": payload.get("user_id"),
        "calculation_only": bool(payload.get("calculation_only")),
        "connectors": connectors,
        "unavailable_connectors": unavailable_connectors,
        "messages": [HumanMessage(content=processing_question)],
        "path_state": initial_path_state,
        "decision": "",
        "prediction_override": prediction_override,
        "custom_prompts": custom_prompts_section(
            payload.get("custom_prompts"), payload.get("acronyms")
        ),
        "sql_examples": list(payload.get("sql_examples") or []),
        "value_anchors": list(payload.get("value_anchors") or []),
        "shorten_answer": bool(payload.get("shorten_answer")),
    }
    return state


def _extract_answer(final_state: dict) -> dict:
    path_state = final_state.get("path_state", {})
    final_response = path_state.get("final_response")

    if final_response is None:
        messages_out = final_state.get("messages") or []
        if isinstance(messages_out, list) and messages_out:
            final_response = messages_out[-1]
        else:
            final_response = ""

    if isinstance(final_response, dict):
        return dict(final_response)
    return {"response": str(final_response)}


def _finalize_answer_citations(
    answer: dict, final_state: dict, *, answered: bool
) -> dict:
    """Attach sanitized checked citations only to accepted answers.

    Failed, unconstructable, errored, partial, and predicted replies never
    expose conversation citations, even when an earlier refused submission
    recorded diagnostic ``react_citations`` in ``path_state``.
    """
    path_state = final_state.get("path_state") or {}
    decision = final_state.get("decision") or ""
    if (
        not answered
        or path_state.get("error")
        or decision in ("predicted", "unconstructable")
    ):
        answer.pop("citations", None)
        return answer

    if "citations" in answer:
        sanitized = serialize_citations(answer.get("citations"))
    elif decision in _ACCEPTED_CITATION_DECISIONS and isinstance(
        path_state.get("final_response"), dict
    ):
        sanitized = serialize_citations(path_state.get("react_citations"))
    else:
        sanitized = None

    if sanitized is not None:
        answer["citations"] = sanitized
    else:
        answer.pop("citations", None)
    return answer


def _submitted_sql(step_name: str, step_output: dict, step_path_state: dict) -> str:
    """The SQL the agent just submitted as its answer, or ``""``."""
    if step_name != REACT_STEP or (step_output or {}).get("decision") != "valid_sql":
        return ""
    return (step_path_state.get("sql_code") or "").strip()


def _merge_step_output(
    final_state: dict,
    step_output: dict | None,
    *,
    step_name: str | None = None,
) -> None:
    """Fold one step's output into the accumulated state, in place.

    ``path_state`` is merged key-by-key (nodes only ever return the subset
    they touched); every other top-level key is overwritten outright. When
    ``react_sql_agent`` finishes without setting a stale per-turn key, drop
    any prior value so ``.update()`` never resurrects an earlier turn's state.
    """
    if not step_output:
        return
    if "path_state" in step_output:
        final_state.setdefault("path_state", {})
        if step_name == REACT_STEP:
            for stale_key in _STALE_PATH_STATE_KEYS:
                if stale_key not in step_output["path_state"]:
                    final_state["path_state"].pop(stale_key, None)
        final_state["path_state"].update(step_output["path_state"])
    for key, value in step_output.items():
        if key != "path_state":
            final_state[key] = value


def _build_thoughts_summary(thoughts_log: list[dict]) -> str:
    """Concatenate the run's per-node thought entries into one summary string.

    Deterministic (no extra LLM call): one bullet per entry, labelled with the
    same human-readable name the live step events use, in the order they were
    recorded.
    """
    lines = [
        f"- {NODE_LABELS.get(entry['node'], entry['node'])}: {entry['text']}"
        for entry in thoughts_log
        if entry.get("text")
    ]
    return "\n".join(lines)


def _extract_partial_answer(final_state: dict) -> dict:
    """Return generated SQL/response that existed before a downstream failure."""
    path_state = final_state.get("path_state", {})
    generation = path_state.get("sql_generation_result")
    sql_code = path_state.get("sql_code") or getattr(generation, "sql_code", "")
    response = getattr(generation, "response", "")
    thought = getattr(generation, "thought", "")
    if not sql_code and not response:
        return {}
    return {
        "sql_code": str(sql_code or ""),
        "response": str(response or ""),
        "thought": str(thought or ""),
    }


def stream_agent_response(
    payload: AgentRequest,
) -> Generator[dict, None, None]:
    """Yield two ``{"type": "step", "node": ..., "phase": ...}`` events per
    node — ``"start"`` as it begins (so a client can label the work in
    progress) and ``"end"`` when it returns, carrying its ``thought`` — plus
    ``{"type": "sql", "node": ..., "sql": ...}`` once the agent has submitted
    its query, then ``{"type": "result", "answer": ..., "target_db": ...}`` with
    the final answer (its ``thoughts`` key summarizes every ``thought`` collected
    along the way) and the database the run was scoped to, or ``None`` when none
    was. On error yields ``{"type": "error", "message": ...}``."""
    t0 = time.perf_counter()

    logger.info("Text-to-SQL agent started for question: %s", payload["question"])

    state = _build_state(payload)
    final_state = {**state, "path_state": dict(state.get("path_state") or {})}
    last_step: str | None = None
    try:
        for phase, step_name, step_output in run_steps(dict(state), steps):
            # A node that raises never reaches "end", so the start is what
            # names the node that failed.
            last_step = step_name
            if phase == "start":
                yield {
                    "type": "step",
                    "phase": "start",
                    "node": step_name,
                    "thought": None,
                }
                continue

            logger.info("--- AGENT STEP ---")
            logger.info("Step: %s", step_name)

            # A node records its thoughts at the tail of
            # path_state["thoughts_log"] — see BaseAgent.record_thought.
            # Only surface the last one when this node added it, so a step
            # event never shows a stale entry left by an earlier node.
            thought = None
            step_path_state = (step_output or {}).get("path_state") or {}
            thoughts_log = step_path_state.get("thoughts_log") or []
            if thoughts_log and thoughts_log[-1].get("node") == step_name:
                thought = thoughts_log[-1].get("text")

            yield {
                "type": "step",
                "phase": "end",
                "node": step_name,
                "thought": thought,
            }

            step_sql = _submitted_sql(step_name, step_output, step_path_state)
            if step_sql:
                yield {"type": "sql", "node": step_name, "sql": step_sql}

            _merge_step_output(final_state, step_output, step_name=step_name)

        answer = _extract_answer(final_state)
        final_path_state = final_state.get("path_state") or {}
        thoughts_log = final_path_state.get("thoughts_log") or []
        thoughts_summary = _build_thoughts_summary(thoughts_log)
        if isinstance(answer, dict) and thoughts_summary:
            answer["thoughts"] = thoughts_summary
        # Read from the final state rather than the request: without a
        # requested database, routing picks one while the run is under way.
        # A run that ended without an answer reports none, so a stored
        # database marks an answered turn. The agent reaches that step both
        # when it gives up and when it raises.
        answered = last_step != UNCONSTRUCTABLE_STEP
        if isinstance(answer, dict):
            answer = _finalize_answer_citations(answer, final_state, answered=answered)
        elapsed = time.perf_counter() - t0
        logger.debug("Final answer (%.2fs):\n%s", elapsed, answer)
        yield {
            "type": "result",
            "answer": answer,
            "target_db": (final_path_state.get("target_db") or None)
            if answered
            else None,
        }

    except Exception as exc:
        logger.exception("Error during agent stream")
        yield {
            "type": "error",
            "message": f"Agent failed after {last_step or 'start'}: {exc}",
            "node": last_step,
            "error_type": type(exc).__name__,
            "partial_answer": _extract_partial_answer(final_state),
        }


def get_agent_response(payload: AgentRequest) -> dict:
    """Non-streaming convenience wrapper around ``stream_agent_response``."""
    for event in stream_agent_response(payload):
        if event["type"] == "result":
            return event["answer"]
        if event["type"] == "error":
            raise AgentRunError(
                event["message"],
                node=event.get("node"),
                partial_answer=event.get("partial_answer"),
            )
    return {"response": "SQL can't be constructed.", "sql_code": "", "result": None}


def get_agent_response_with_state(payload: AgentRequest) -> dict:
    """Like get_agent_response but also returns path_state in the result under key 'path_state'."""
    state = _build_state(payload)
    final_state = {**state, "path_state": dict(state.get("path_state") or {})}
    last_step: str | None = None

    try:
        for phase, step_name, step_output in run_steps(dict(state), steps):
            last_step = step_name
            if phase == "end":
                _merge_step_output(final_state, step_output, step_name=step_name)
    except Exception as exc:
        logger.exception("Error during agent stream in get_agent_response_with_state")
        # Keep whatever SQL the agent had already submitted when a later node
        # raised, rather than discarding it and returning blank SQL.
        interrupted_path_state = final_state.get("path_state") or {}
        fallback_sql = interrupted_path_state.get("sql_code", "") or ""
        return {
            "response": f"Agent failed: {exc}",
            "sql_code": fallback_sql,
            "path_state": interrupted_path_state,
        }

    merged_path_state = dict(final_state.get("path_state") or {})

    answer = _extract_answer(final_state)
    if isinstance(answer, dict):
        result = dict(answer)
    else:
        result = {"response": str(answer)}
    result = _finalize_answer_citations(
        result, final_state, answered=last_step != UNCONSTRUCTABLE_STEP
    )
    result["path_state"] = merged_path_state
    return result


__all__ = [
    "get_agent_response",
    "get_agent_response_with_state",
    "stream_agent_response",
    "steps",
    "llm_client",
    "reasoning_llm_client",
    "AgentRunError",
]
