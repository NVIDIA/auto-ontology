# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One budget-aware ReAct episode per interactive task.

The alternative to the coordinator (:mod:`.coordinator`): instead of deciding
outside the model when to clarify, what to ground, and when to submit, the
whole task -- both phases, every retry -- is one episode. The model looks up
column meanings and the task's knowledge base for free, asks the user only what
those do not answer, and submits to the caller's grader, reading the budget
after every tool call. The caller owns the budget and the grader, and gets the
model's SQL as written: the grader runs it, so it is neither run nor rewritten
here first.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from auto_ontology.retrieval.text_to_sql.react.context import (
    SubmitOutcome,
    ToolContext,
)
from auto_ontology.retrieval.text_to_sql.react.loop import Submission, run_episode
from auto_ontology.retrieval.text_to_sql.react.mode import ToolName
from auto_ontology.retrieval.text_to_sql.react.prompts import LOOKUP_PURPOSES
from auto_ontology.retrieval.text_to_sql.react.run_sql import connector_for

from .knowledge import SessionKnowledge

logger = logging.getLogger(__name__)

# The reference agent's turn cap; the caller's budget usually ends it first.
DEFAULT_MAX_TOOL_CALLS = 60


@dataclass(frozen=True)
class InteractiveTask:
    """What the task gives the agent: its question, database and knowledge base."""

    task_id: str
    db_name: str
    question: str
    connectors: list[Any]
    knowledge: SessionKnowledge | None = None
    shorten_answer: bool = True
    max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS


@dataclass(frozen=True)
class InteractiveHooks:
    """The caller's user, grader and budget.

    ``submit_sql`` receives the SQL to grade and replies with a
    :class:`SubmitOutcome`; ``ask_user`` receives a question and returns the
    user's reply. ``cost_status``, ``can_ask`` and ``can_run_queries`` read the
    budget, fresh on each call. ``submit_refusal`` says why a submission should
    not be graded yet, or ``None`` to grade it.
    """

    ask_user: Callable[[str], str]
    submit_sql: Callable[[str], SubmitOutcome]
    cost_status: Callable[[], str | None] | None = None
    can_ask: Callable[[], bool] | None = None
    can_run_queries: Callable[[], bool] | None = None
    submit_refusal: Callable[[], str | None] | None = None


@dataclass
class InteractiveResult:
    """How the episode ended, what it sent to the grader, and how it got there.

    ``submitted`` is each SQL sent to the grader, whatever it answered, and
    ``outcomes`` what it answered for each, in the same order: ``None`` where
    the grader raised.
    ``lookups`` counts the free ``retrieve`` lookups by purpose, and
    ``lookups_before_first_ask`` those made before the first ``ask_user``
    (all of them when the episode never asked).
    """

    reason: str
    tool_calls: int
    trajectory: list[dict[str, Any]]
    submitted: list[str] = field(default_factory=list)
    outcomes: list[SubmitOutcome | None] = field(default_factory=list)
    asks: int = 0
    lookups: dict[str, int] = field(default_factory=dict)
    lookups_before_first_ask: int = 0


def _tool_stats(trajectory: list[dict[str, Any]]) -> tuple[int, dict[str, int], int]:
    asks = 0
    lookups: dict[str, int] = {}
    before_first_ask = 0
    for step in trajectory:
        for call in step.get("tool_calls") or []:
            if call.get("name") == ToolName.ASK_USER:
                asks += 1
            purpose = (call.get("args") or {}).get("purpose")
            if call.get("name") == ToolName.RETRIEVE and purpose in LOOKUP_PURPOSES:
                lookups[purpose] = lookups.get(purpose, 0) + 1
                if not asks:
                    before_first_ask += 1
    return asks, lookups, before_first_ask


def run_interactive_task(
    task: InteractiveTask, hooks: InteractiveHooks, llm: Any = None
) -> InteractiveResult:
    """Answer *task* -- every phase and retry -- in one graded episode.

    Blocking: the hooks are called synchronously from the episode, so an async
    caller runs this in a worker thread. *llm* defaults to the reasoning model.
    """
    if llm is None:
        from auto_ontology.utils.llm_invoke import get_llm_client

        llm = get_llm_client()
    ctx = ToolContext(
        connectors=list(task.connectors),
        database_name=task.db_name,
        question=task.question,
        information_lookup=True,
        knowledge=task.knowledge.lookup if task.knowledge is not None else None,
        ask_user=hooks.ask_user,
        can_ask=hooks.can_ask,
        cost_status=hooks.cost_status,
        can_run_queries=hooks.can_run_queries,
        submit_refusal=hooks.submit_refusal,
        max_tool_calls=task.max_tool_calls,
    )
    submitted: list[str] = []
    outcomes: list[SubmitOutcome | None] = []

    def submit_sql(submission: Submission) -> SubmitOutcome:
        submitted.append(submission.sql)
        outcomes.append(None)
        outcomes[-1] = outcome = hooks.submit_sql(submission.sql)
        return outcome

    ctx.submit_sql = submit_sql
    dialect = getattr(connector_for(ctx), "dialect", None)

    result = run_episode(
        llm,
        ctx,
        question=task.question,
        dialect=dialect,
        shorten_answer=task.shorten_answer,
    )
    asks, lookups, before_first_ask = _tool_stats(result.trajectory)
    logger.info(
        "[%s] Interactive episode ended (%s): %d tool calls, %d asks, %d lookups "
        "(%d before the first ask), %d submissions",
        task.task_id,
        result.reason,
        result.tool_calls,
        asks,
        sum(lookups.values()),
        before_first_ask,
        len(submitted),
    )
    return InteractiveResult(
        reason=result.reason,
        tool_calls=result.tool_calls,
        trajectory=result.trajectory,
        submitted=submitted,
        outcomes=outcomes,
        asks=asks,
        lookups=lookups,
        lookups_before_first_ask=before_first_ask,
    )
