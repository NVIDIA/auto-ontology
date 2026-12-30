# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Knobs for the ReAct text-to-SQL agent.

Every limit here bounds an episode, which is what makes the agent both safe to
serve and usable as an RL environment: a policy that can spend unbounded turns
or unbounded context has no reward signal worth learning from. All are
environment-driven.
"""

from __future__ import annotations

import os

_TRUTHY = {"1", "true", "yes", "on"}


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except (TypeError, ValueError):
        return default


def _bool_env(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    return value in _TRUTHY if value else default


def max_tool_calls() -> int:
    """Tool calls an episode may make before it has to answer.

    Sized for search, a follow-up search, a value check, a draft and a fix,
    with room for one more of each.
    """
    return _int_env("TEXT_TO_SQL_REACT_MAX_TOOL_CALLS", 24)


def model_retries() -> int:
    """Attempts at one model call before the episode gives up on it.

    A saturated endpoint answers 429 for much longer than a few seconds, and
    losing the episode there loses every search and check made so far. Six
    attempts wait 2, 4, 8, 16 and 32 seconds: about a minute in all.
    """
    return _int_env("TEXT_TO_SQL_REACT_MODEL_RETRIES", 6)


def max_sql_runs() -> int:
    """``run_sql`` calls allowed per episode, submissions excluded."""
    return _int_env("TEXT_TO_SQL_REACT_MAX_SQL_RUNS", 10)


#: Spelled once because the conversation ceiling has to ask whether the
#: general one was set before it can decide to stand aside for it.
_OBSERVATION_CAP = "TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS"
_CONVERSATION_CAP = "TEXT_TO_SQL_REACT_MAX_CONVERSATION_OBSERVATION_CHARS"


def max_observation_chars() -> int:
    """Ceiling on one tool result as it goes back into the conversation.

    A 10,000-column table cannot be shown, and a result that overflows the
    context window loses the question outright rather than answering it badly.
    """
    return _int_env(_OBSERVATION_CAP, 8000)


def max_conversation_observation_chars() -> int:
    """Ceiling on one conversation search, which needs more room than a table.

    A catalog hit is a table's name and its columns; a transcript hit is a
    question and an answer, often with a pasted code block, and averages some
    4,700 characters. Three of them pass the general ceiling on their own, so
    one number for both was always going to be wrong for one of them. Measured
    on BEAM: the general default answers 0.828 and 24,000 answers 0.868.

    A caller that set the general ceiling meant it -- a smaller context window
    is the usual reason -- so that setting still decides. This one applies
    only when nothing was said.
    """
    if os.environ.get(_CONVERSATION_CAP, "").strip():
        return _int_env(_CONVERSATION_CAP, 24000)
    if os.environ.get(_OBSERVATION_CAP, "").strip():
        return max_observation_chars()
    return 24000


def max_result_rows() -> int:
    """Rows ``run_sql`` shows back to the model."""
    return _int_env("TEXT_TO_SQL_REACT_MAX_RESULT_ROWS", 100)


def max_tables_per_retrieve() -> int:
    """Tables one ``retrieve`` call may introduce.

    Bounded so a vague query returns the best few and the model narrows with a
    second query, instead of one call flooding the context with every table
    that mentions a word.
    """
    return _int_env("TEXT_TO_SQL_REACT_MAX_TABLES_PER_RETRIEVE", 6)


def siblings_enabled() -> bool:
    """Whether ``retrieve`` names the near-copies of each table it shows.

    On by default; ``TEXT_TO_SQL_REACT_SIBLINGS=false`` turns it off so the
    two can be compared on the same questions.
    """
    return _bool_env("TEXT_TO_SQL_REACT_SIBLINGS", True)


def attribute_descriptions_enabled() -> bool:
    """Whether a column's description may come from its ColumnAttribute.

    Off by default: a column shows only its own catalog description.
    ``TEXT_TO_SQL_REACT_ATTRIBUTE_DESCRIPTIONS=true`` picks between the
    column's and its attribute's by certification instead.
    """
    value = os.environ.get("TEXT_TO_SQL_REACT_ATTRIBUTE_DESCRIPTIONS", "")
    return value.strip().lower() in _TRUTHY


def catalog_clipping_enabled() -> bool:
    """Whether ``retrieve`` clips descriptions, definition SQL and sample values.

    On by default; ``TEXT_TO_SQL_REACT_CLIP_CATALOG=false`` shows each of them
    whole. The observation ceiling still applies to the result as a whole.
    """
    return _bool_env("TEXT_TO_SQL_REACT_CLIP_CATALOG", True)


def max_description_chars() -> int:
    """Characters ``retrieve`` shows of one description before it clips it.

    Applies to table, column, attribute and definition descriptions, and to a
    Term description shown as its table's description. 160 by default;
    ``TEXT_TO_SQL_REACT_CLIP_CATALOG=false`` still turns the clip off.
    """
    return _int_env("TEXT_TO_SQL_REACT_MAX_DESCRIPTION_CHARS", 160)


def max_information_description_chars() -> int:
    """Characters ``retrieve(purpose="information")`` shows of one description.

    Applies to Term, table, column, attribute and definition descriptions in
    that view. 200 by default. Sample values keep their own 200-character clip.
    """
    return _int_env("TEXT_TO_SQL_REACT_MAX_INFORMATION_DESCRIPTION_CHARS", 200)


def max_sibling_counts() -> int:
    """Row counts one ``retrieve`` call may run for its SIMILAR lines.

    An exact count is a full scan on most engines and the number is only a
    hint, so a table past the limit is named without one.
    """
    return _int_env("TEXT_TO_SQL_REACT_MAX_SIBLING_COUNTS", 4)


def sibling_count_timeout_s() -> int:
    """Seconds one SIMILAR-line row count may run before it is dropped."""
    return _int_env("TEXT_TO_SQL_REACT_SIBLING_COUNT_TIMEOUT_S", 5)


def grounding_enabled() -> bool:
    """Whether ``retrieve`` opens with what the question's phrases map to.

    Off by default. ``TEXT_TO_SQL_REACT_GROUNDING=true`` reads the question's
    phrases with one model call per episode and shows, before the tables, the
    column, stored value or definition each one resolved to, and the ones
    that resolved to nothing or to more than one candidate.
    """
    return _bool_env("TEXT_TO_SQL_REACT_GROUNDING", False)


def grounding_probe_enabled() -> bool:
    """Whether grounding looks a value phrase up in the data itself.

    Off by default. ``TEXT_TO_SQL_REACT_GROUNDING_PROBE=true`` lets a value
    phrase that no profiled sample matched be searched for in the candidate
    tables' text columns. Takes effect only under :func:`grounding_enabled`.
    """
    return grounding_enabled() and _bool_env("TEXT_TO_SQL_REACT_GROUNDING_PROBE", False)


def grounding_merge_evidence_enabled() -> bool:
    """Whether grounding is built from the first ``retrieve`` search's result.

    On by default under :func:`grounding_enabled`: one model call merges what
    the first ``retrieve`` search found with the evidence's tables, join keys,
    mappings, values and domain knowledge, or, without evidence, keeps what of
    it the question needs. Only a value the question names whose stored
    spelling the call says nothing found shows is searched on its own. ``TEXT_TO_SQL_REACT_GROUNDING_MERGE_EVIDENCE=false``
    resolves the question's phrases against the catalog instead.
    """
    return _bool_env("TEXT_TO_SQL_REACT_GROUNDING_MERGE_EVIDENCE", True)


def grounding_candidate_tables() -> int:
    """Tables beyond those shown that the grounding call may pick from.

    Under :func:`grounding_merge_evidence_enabled`, the first ``retrieve``
    offers the call more than the tables it shows: the next ones its search
    ranked, the ones a search of the question itself finds, and the tables
    the join routes between them cross. A table the call keeps is shown in
    full. The question is searched beside the query, so it costs no time.
    ``TEXT_TO_SQL_REACT_GROUNDING_CANDIDATE_TABLES=0`` offers only the shown
    tables.
    """
    return max(0, _int_env("TEXT_TO_SQL_REACT_GROUNDING_CANDIDATE_TABLES", 8))


def max_grounding_probe_columns() -> int:
    """Columns grounding may search for stored values, per episode."""
    return _int_env("TEXT_TO_SQL_REACT_MAX_GROUNDING_PROBE_COLUMNS", 8)


def grounding_probe_timeout_s() -> int:
    """Seconds one grounding value lookup may run before it is dropped."""
    return _int_env("TEXT_TO_SQL_REACT_GROUNDING_PROBE_TIMEOUT_S", 5)


def submit_tool_enabled() -> bool:
    """Whether the model answers SQL with a separate ``submit`` tool.

    On by default; ``TEXT_TO_SQL_REACT_SUBMIT_TOOL=false`` drops it, and the
    model answers with ``run_sql(final=true)`` instead.
    """
    return _bool_env("TEXT_TO_SQL_REACT_SUBMIT_TOOL", True)


def citations_recorded() -> bool:
    """Whether ``submit`` asks what the answer rests on, and records the reply.

    On by default; ``TEXT_TO_SQL_REACT_CITATIONS=false`` drops ``cited``
    from ``submit``. With it on, what the answer named is written beside the
    submission, so every answer says where it came from; what is refused on
    it is :func:`citations_read_first`'s to decide. An answer may rest on a
    turn, on the conversation note, or on neither -- a day count or a summary
    is in no single turn -- so a rule that demanded a turn would refuse
    correct answers.
    """
    value = os.environ.get("TEXT_TO_SQL_REACT_CITATIONS", "").strip().lower()
    return value in _TRUTHY or not value


def citations_read_first() -> bool:
    """Whether ``submit`` refuses, once, an answer citing what nothing shown supports.

    On by default; ``TEXT_TO_SQL_REACT_CITATIONS_READ=false`` turns it off,
    and it is off whenever :func:`citations_recorded` is, since without
    ``cited`` there is nothing to check. A cited turn is supported when its
    text reached the model or a note line it read was taken from it; one seen
    only by its question is not. The refusal names those turns, and the next
    submission is accepted whatever it cites, so an answer is never held back
    for good.
    """
    value = os.environ.get("TEXT_TO_SQL_REACT_CITATIONS_READ", "").strip().lower()
    return citations_recorded() and (value in _TRUTHY or not value)


def fanout_check_enabled() -> bool:
    """Whether fanout profiling, refusals and advisory notes are enabled.

    On by default; ``TEXT_TO_SQL_REACT_FANOUT_CHECK=false`` turns all three off
    so deployments can opt out or measure an evaluation arm.
    """
    return _bool_env("TEXT_TO_SQL_REACT_FANOUT_CHECK", True)


def empty_result_check_enabled() -> bool:
    """Whether to diagnose empty results and keep their source queries replayable.

    On by default; ``TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK=false`` turns off
    probing, which may otherwise consume another model turn.
    """
    return _bool_env("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", True)


def requirements_check_enabled() -> bool:
    """Whether ``submit`` checks the SQL against what the question states.

    Off by default; ``TEXT_TO_SQL_REACT_REQUIREMENTS_CHECK=true`` turns on one
    extraction call per question and may consume another model turn.
    """
    value = os.environ.get("TEXT_TO_SQL_REACT_REQUIREMENTS_CHECK", "").strip().lower()
    return value in _TRUTHY


def evidence_conflict_check_enabled() -> bool:
    """Whether ``submit`` checks the query against conflicts between the
    question and the supplied evidence.

    On by default; ``TEXT_TO_SQL_REACT_EVIDENCE_CONFLICT_CHECK=false`` turns
    it off. The one extraction call runs only on episodes that carry
    evidence, so the cost is bounded to those episodes — unlike the
    requirements check, which is off by default because it charges every
    question — and what it guards against is a silent wrong answer: a
    plausible number for a question nobody asked. It may also consume
    another model turn. A failed extraction still fails open: no conflicts
    are read and nothing is held back.
    """
    return _bool_env("TEXT_TO_SQL_REACT_EVIDENCE_CONFLICT_CHECK", True)


def answer_synthesis_enabled() -> bool:
    """Whether final calculation prose is rewritten from the executed rows.

    Off by default: the answer is the pre-execution draft until
    ``TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS=true`` turns synthesis on.
    """
    return _bool_env("TEXT_TO_SQL_REACT_ANSWER_SYNTHESIS", False)


def grep_enabled() -> bool:
    """Whether a ``run_sql`` result too long to show is kept for ``grep``.

    Off by default. ``TEXT_TO_SQL_REACT_GREP=true`` turns it on: such a result
    is then saved as a page and the model gets a ``grep`` tool to search it.
    """
    return _bool_env("TEXT_TO_SQL_REACT_GREP", False)


def ask_user_enabled() -> bool:
    """Whether an episode whose caller can reach the user offers ``ask_user``.

    Off by default. ``TEXT_TO_SQL_REACT_ASK_USER=true`` turns it on; the tool
    is still offered only when the caller sets ``ToolContext.ask_user``. A
    graded episode (``ToolContext.submit_sql`` set) offers it whenever the
    caller sets ``ask_user``: its caller is the one paying for the answers.
    """
    return _bool_env("TEXT_TO_SQL_REACT_ASK_USER", False)


def max_page_rows() -> int:
    """Rows of one result kept for ``grep``; the rest are dropped."""
    return _int_env("TEXT_TO_SQL_REACT_MAX_PAGE_ROWS", 100_000)


def grep_timeout_s() -> float:
    """Seconds one ``grep`` call may spend matching its pattern against a page.

    The pattern is written by the model, and a backtracking one can run for
    minutes on a long row, so the whole search shares one budget.
    """
    return float(_int_env("TEXT_TO_SQL_REACT_GREP_TIMEOUT_S", 5))


def max_columns_per_table() -> int:
    """Columns shown per table when the table is wider than this.

    Wider tables show the columns the search matched, the key and the columns
    that reference other tables; the rest are reachable by a narrower query.
    """
    return _int_env("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", 25)


def max_predict_calls() -> int:
    """``predict`` calls allowed per episode.

    Each one reads the tables and builds a graph, which takes far longer than
    a search, so a refused build gets one retry after retrieving what it lacked.
    """
    return _int_env("TEXT_TO_SQL_REACT_MAX_PREDICT_CALLS", 2)
