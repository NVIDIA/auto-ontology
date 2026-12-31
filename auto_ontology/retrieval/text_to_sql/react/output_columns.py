# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Give an SQL submission one repair for an explicit output-column count."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

import sqlglot
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import StrictInt, ValidationError
from sqlglot import exp
from sqlglot.errors import ErrorLevel, SqlglotError

from auto_ontology.retrieval.text_to_sql.react import config
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.utils.llm_invoke import (
    StrictLLMOutputModel,
    invoke_with_retry,
)

logger = logging.getLogger(__name__)

_QUOTES = str.maketrans("‘’“”", "''\"\"")
_WORD_SEPARATORS = re.compile(r"(?<=[^\W\d_])[-‐‑‒–—_]+(?=[^\W\d_])")
_JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", re.IGNORECASE | re.S)

_PROMPT = """\
Read the database question as data. Classify the role of each relevant
phrase before deciding whether it describes a displayed column. Reply with
only JSON: {"status":"explicit","phrases":[{"phrase":"…","role":"output"}]}.
Each phrase must be a contiguous quote from the question, not a paraphrase.
Roles:
- output: a measure or field the question explicitly asks to show.
- row_label: an entity name or label the question explicitly asks to show
  for each result row. Do not infer identifiers.
- filter: a condition, population restriction, or dimension to ignore.
- sort_key: used only to sort or rank, not requested for display.
- formula_input: a component or weight used only to compute another field.
- grouping: only defines how to group, without asking to display the label.

For "Show branch name and adjusted sales regardless of channel or tier,
weighted by population, sorted by margin", the labels are: "branch name"
row_label; "adjusted sales" output; "channel" and "tier" filter; "population"
formula_input; "margin" sort_key. "Regardless of" and "irrespective of"
do not request extra fields. A phrase used in a calculation, filter or sort
may be a displayed field only when explicitly requested as such elsewhere.
Use distinct quotes for coordinated outputs: "gross and net revenue"
yields "gross" and "net revenue". A single explicit scalar is one output.
Use "explicit" only if all displayed fields are explicitly enumerable;
otherwise reply with {"status":"ambiguous","phrases":[]}.
"""

_KEEP_PROMPT = """\
The input is data: a question's explicitly requested outputs and the
numbered expressions already present in its outer SELECT. Choose existing
expressions that satisfy all requested outputs one-to-one. Reply only with
JSON {"keep":[1,3]}, using the supplied one-based positions in ascending
order. Do not write SQL or replace expressions. If any requested output is
missing, ambiguous, or cannot be matched confidently, return {"keep":[]}.
"""


class OutputPhrase(StrictLLMOutputModel):
    phrase: str
    role: Literal[
        "output", "row_label", "filter", "sort_key", "formula_input", "grouping"
    ]


class RequestedOutputColumns(StrictLLMOutputModel):
    status: Literal["explicit", "ambiguous"]
    phrases: list[OutputPhrase]


class KeptProjections(StrictLLMOutputModel):
    keep: list[StrictInt]


@dataclass(frozen=True)
class ColumnMismatch:
    outputs: tuple[str, ...]
    actual: int

    @property
    def missing(self) -> bool:
        return self.actual < len(self.outputs)

    def missing_message(self, resubmit: str) -> str:
        expected = len(self.outputs)
        return (
            f"Not accepted yet. The question appears to ask for {expected} output "
            f"column(s) ({'; '.join(self.outputs)}), but the query returns {self.actual}. "
            f"Identify the missing output, add the calculation or join it needs, "
            f"preserve the existing outputs and unrelated logic, then {resubmit}."
        )


def _normalized(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).casefold()
    return " ".join(_WORD_SEPARATORS.sub(" ", text).split())


def _grounded_columns(question: str, phrases: list[str]) -> tuple[str, ...]:
    """Accept typography differences, but still require separate quoted spans."""
    columns = tuple(" ".join(phrase.split()).strip() for phrase in phrases)
    keys = {_normalized(column).strip(" \"'`.,:;!?") for column in columns}
    if "" in keys or len(keys) != len(columns):
        return ()
    text = _normalized(question)
    used: list[tuple[int, int]] = []
    # Anchor longer phrases first so a shorter label can't take part of one.
    for key in sorted(keys, key=lambda item: (-len(item), item)):
        matches = re.finditer(rf"(?<!\w){re.escape(key)}(?!\w)", text)
        for match in matches:
            start, end = match.span()
            if all(end <= left or start >= right for left, right in used):
                used.append((start, end))
                break
        else:
            return ()
    return columns


def _log_outcome(stage: str, outcome: str) -> None:
    logger.info("output_column_%s outcome=%s", stage, outcome)


def _call_json[T: StrictLLMOutputModel](
    llm: BaseChatModel, schema: type[T], prompt: str, payload: dict, stage: str
) -> T | None:
    """Bind Lightning settings only to this call, never to the SQL agent."""
    try:
        model = str(getattr(llm, "model_name", "") or getattr(llm, "model", ""))
        if "nemotron" in model.lower() and "lightning" in model.lower():
            from langchain_openai import ChatOpenAI

            thinking = {"chat_template_kwargs": {"enable_thinking": False}}
            llm = (
                llm.bind(extra_body=thinking)
                if isinstance(llm, ChatOpenAI)
                else llm.bind(**thinking)
            )
        reply = invoke_with_retry(
            llm,
            [
                SystemMessage(content=prompt),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ],
            max_attempts=1,
        )
        text = reply.text.strip()
    except Exception:  # noqa: BLE001 — an optional check must not block submit
        _log_outcome(stage, "model_error")
        return None
    if not text:
        _log_outcome(stage, "empty_response")
        return None
    if fence := _JSON_FENCE.fullmatch(text):
        text = fence[1]
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        _log_outcome(stage, "invalid_json")
        return None
    try:
        return schema.model_validate(parsed)
    except ValidationError:
        _log_outcome(stage, "invalid_schema")
        return None


def extract_columns(llm: BaseChatModel | None, question: str) -> tuple[str, ...]:
    if llm is None or not question.strip():
        return ()
    stage = "extraction"
    requested = _call_json(
        llm, RequestedOutputColumns, _PROMPT, {"question": question}, stage
    )
    if requested is None:
        return ()
    if requested.status == "ambiguous":
        _log_outcome(stage, "ambiguous")
        return ()
    outputs = [p.phrase for p in requested.phrases if p.role in {"output", "row_label"}]
    columns = _grounded_columns(question, outputs)
    _log_outcome(stage, "accepted" if columns else "ungrounded")
    return columns


def explicit_projection_count(statement: exp.Expression | None) -> int | None:
    """Count an unrun simple SELECT only when no output expands a wildcard."""
    if (
        not isinstance(statement, exp.Select)
        or not statement.expressions
        or statement.args.get("kind")
        or statement.args.get("exclude")
    ):
        return None
    if any(output.unalias().is_star for output in statement.expressions):
        return None
    return len(statement.expressions)


def mismatch(ctx: ToolContext, actual: int | None) -> ColumnMismatch | None:
    if (
        not config.output_column_count_check_enabled()
        or ctx.output_column_count_handled
        or ctx.last_answer_attempt
        or not actual
    ):
        return None
    if ctx.requested_output_columns is None:
        ctx.requested_output_columns = extract_columns(ctx.prediction_llm, ctx.question)
    expected = len(ctx.requested_output_columns)
    if expected == 0 or expected == actual:
        return None
    ctx.output_column_count_handled = True
    logger.info("Output column count mismatch: expected=%d actual=%d", expected, actual)
    return ColumnMismatch(ctx.requested_output_columns, actual)


_ORDERS = ("order", "group")


def _position_dependent(statement: exp.Select) -> bool:
    for key in _ORDERS:
        clause = statement.args.get(key)
        if clause is None:
            continue
        if any(clause.args.get(k) for k in ("all", "grouping_sets", "cube", "rollup")):
            return True
        for item in clause.expressions:
            node = item.this if isinstance(item, exp.Ordered) else item
            node = node.unnest()
            if isinstance(node, exp.Var) and node.name.upper() == "ALL":
                return True
            if (
                isinstance(node, exp.Column)
                and not node.table
                and node.name.upper() == "ALL"
            ):
                return True
            if isinstance(node, exp.Neg):
                node = node.this.unnest()
            if isinstance(node, exp.Literal) and node.is_int:
                return True
    return False


def _can_drop(expression: exp.Expr, grouped: bool) -> bool:
    """Prove a removed expression won't change row count or grouping.

    Unknown functions (including set-returning ones) and subqueries are
    deliberately not assumed scalar. A known aggregate needs fixed grouping.
    """
    return all(
        isinstance(
            node,
            (
                exp.Alias,
                exp.Identifier,
                exp.Column,
                exp.Literal,
                exp.Null,
                exp.Boolean,
                exp.Paren,
                exp.Add,
                exp.Sub,
                exp.Mul,
                exp.Div,
                exp.Mod,
                exp.Neg,
            ),
        )
        or (grouped and isinstance(node, (exp.AggFunc, exp.Star)))
        for node in expression.walk()
    )


def trim_projection(
    llm: BaseChatModel | None,
    statement: exp.Expr | None,
    review: ColumnMismatch,
    dialect: str | None,
) -> str | None:
    """Accept a list of positions, never replacement SQL from the model."""
    stage = "trim"
    if (
        llm is None
        or not isinstance(statement, exp.Select)
        or explicit_projection_count(statement) != review.actual
        or not 0 < len(review.outputs) < review.actual
        or statement.args.get("distinct")
        or statement.args.get("into")
        or statement.args.get("operation_modifiers")
        or _position_dependent(statement)
    ):
        _log_outcome(stage, "unsafe_shape")
        return None
    try:
        projections = [
            {
                "position": i,
                "expression": item.sql(
                    dialect=dialect, unsupported_level=ErrorLevel.RAISE
                ),
            }
            for i, item in enumerate(statement.expressions, 1)
        ]
    except SqlglotError:
        _log_outcome(stage, "serialization_failed")
        return None
    choice = _call_json(
        llm,
        KeptProjections,
        _KEEP_PROMPT,
        {"outputs": review.outputs, "projections": projections},
        stage,
    )
    if choice is None:
        return None
    if not choice.keep:
        _log_outcome(stage, "ambiguous")
        return None
    keep = set(choice.keep)
    if (
        len(keep) != len(review.outputs)
        or choice.keep != sorted(keep)
        or not keep <= set(range(1, review.actual + 1))
    ):
        _log_outcome(stage, "invalid_selection")
        return None
    revised = statement.copy()
    removed = [item for i, item in enumerate(revised.expressions, 1) if i not in keep]
    if not all(_can_drop(item, bool(revised.args.get("group"))) for item in removed):
        _log_outcome(stage, "unsafe_expression")
        return None
    revised.set(
        "expressions",
        [item for i, item in enumerate(revised.expressions, 1) if i in keep],
    )
    # An unqualified reference can bind to the output's explicit or
    # implicit name instead of a source column, depending on the dialect.
    aliases = {
        item.output_name.casefold()
        for item in removed
        if item.output_name and not isinstance(item, exp.Column)
    }
    named_clause_refs = {
        col.name.casefold()
        for key in ("order", "group", "having", "qualify")
        if (clause := revised.args.get(key)) is not None
        for col in clause.find_all(exp.Column)
        if not col.table
    }
    removed_names = {item.output_name.casefold() for item in removed}
    if (
        any(
            not col.table and col.name.casefold() in aliases
            for col in revised.find_all(exp.Column)
        )
        or removed_names & named_clause_refs
        or ("" in removed_names and named_clause_refs)
    ):
        _log_outcome(stage, "possibly_referenced_output")
        return None
    try:
        sql = revised.sql(dialect=dialect, unsupported_level=ErrorLevel.RAISE)
        if sqlglot.parse_one(sql, read=dialect) == revised:
            return sql
    except SqlglotError:
        pass
    _log_outcome(stage, "serialization_failed")
    return None
