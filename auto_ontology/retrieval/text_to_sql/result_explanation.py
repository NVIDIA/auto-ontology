# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a concise post-result explanation message from SQL rows.

Opt-in through the ``result_explanation_enabled`` feature flag: the prompt
carries result cell values, which other settings may be withholding from
model inference.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import pandas as pd
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from auto_ontology.retrieval.text_to_sql.visualization.helpers import (
    parse_sql_response_to_dataframe,
)
from auto_ontology.utils.llm_invoke import (
    LLMCallCancelled,
    invoke_with_retry,
    llm_stage,
)

logger = logging.getLogger(__name__)

_MAX_EXPLAIN_ROWS = 30
_MAX_PREVIEW_CHARS = 10_000
_MAX_CELL_CHARS = 500
_TRUNCATED = "…[truncated]"


def _extract_text_content(content: Any) -> str:
    """Normalize plain or block-structured AIMessage content into text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts).strip()
    return ""


_SYSTEM_PROMPT = """\
You write a short "Result Explanation" shown right below the chart or result
table so the user can quickly understand what the returned data means.

Rules:
- Always write in the SAME language as the user's question (e.g., Vietnamese for
  Vietnamese questions, English for English questions).
- Base every number, rank, comparison, delta, percentage, or status STRICTLY on
  the executed result rows provided below. Never invent numbers or extrapolate
  missing rows.
- Focus on analytical value beyond restating the SQL syntax:
  1. Key takeaways: rankings/top-bottom items, comparisons, deltas, shares,
     trends, or anomalies visible in the data.
  2. Data scope & caveats evident from the columns/rows (units, period type,
     provisional vs final status values, or why certain cells are NULL/empty).
- If the preview is marked incomplete, explicitly note that only the shown rows
  are analyzed and do not state totals or rankings over the whole result.
- Format cleanly for simple Markdown: use **bold** lead-ins and `- ` bullet
  points. Do NOT output SQL queries, code fences, or Markdown tables.
"""


def _render_cell(value: Any) -> str:
    """Render one cell, bounded to ``_MAX_CELL_CHARS``; lists/dicts render as text."""
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return "NULL"
    text = str(value)
    if len(text) > _MAX_CELL_CHARS:
        return text[:_MAX_CELL_CHARS] + _TRUNCATED
    return text


def _format_dataframe_preview(
    sql_response_from_db: Any,
) -> tuple[int, list[str], str, bool] | None:
    """Return ``(total_rows, columns, text_preview, complete)`` or ``None`` if no rows.

    ``complete`` is false when rows were dropped or any cell or row was cut to
    fit the preview budget.
    """
    # Unclean: the count and rows must be what the database returned, all-NULL
    # rows included.
    df = parse_sql_response_to_dataframe(sql_response_from_db, clean=False)
    if df is None or df.empty:
        return None

    total_rows = len(df)
    columns = [str(col) for col in df.columns]
    preview_df = df.head(_MAX_EXPLAIN_ROWS)
    records = preview_df.to_dict(orient="records")

    lines: list[str] = []
    used = 0
    complete = total_rows <= _MAX_EXPLAIN_ROWS
    for idx, rec in enumerate(records, start=1):
        cells = [f"{k}: {_render_cell(v)}" for k, v in rec.items()]
        if any(cell.endswith(_TRUNCATED) for cell in cells):
            complete = False
        line = f"{idx}. {', '.join(cells)}"
        if not lines and len(line) > _MAX_PREVIEW_CHARS:
            # A first row too big to send whole is cut, not dropped.
            lines.append(line[:_MAX_PREVIEW_CHARS] + _TRUNCATED)
            complete = False
            break
        # The newline joining this row to the one before it counts too.
        needed = len(line) + (1 if lines else 0)
        if used + needed > _MAX_PREVIEW_CHARS:
            complete = False
            break
        lines.append(line)
        used += needed

    return total_rows, columns, "\n".join(lines), complete


def explain_sql_results(
    *,
    llm: BaseChatModel,
    question: str,
    sql: str,
    sql_response_from_db: Any,
    initial_answer: str = "",
    has_charts: bool = False,
    cancelled: threading.Event | None = None,
) -> str | None:
    """Generate a grounded post-result explanation or ``None`` if inapplicable.

    Best-effort: skips empty results and never raises. Once *cancelled* is set
    (the user stopped the run) no request carrying the rows is sent, retries
    included, and ``None`` is returned.
    """
    try:
        formatted = _format_dataframe_preview(sql_response_from_db)
        if formatted is None:
            return None

        total_rows, columns, preview_text, complete = formatted
        rendered_view = "chart and data" if has_charts else "result table"
        user_prompt = (
            f"User question: {question}\n"
            f"Rendered view shown above this block: {rendered_view}\n"
            f"Answer already shown above: {initial_answer or '(none)'}\n"
            f"Executed SQL:\n{sql or '(none)'}\n\n"
            f"Total rows returned: {total_rows}\n"
            f"Columns: {columns}\n"
            f"Preview complete: {'yes' if complete else 'no'}\n"
            f"Result rows preview (first {min(total_rows, _MAX_EXPLAIN_ROWS)}):\n"
            f"{preview_text}"
        )

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        with llm_stage("result_explanation", "Explaining query results"):
            reply = invoke_with_retry(
                llm, messages, max_attempts=2, cancelled=cancelled
            )
        text = _extract_text_content(getattr(reply, "content", None))
        return text or None
    except LLMCallCancelled:
        return None
    except Exception:  # noqa: BLE001 — explanation bubble is best-effort
        logger.exception("explain_sql_results failed")
        return None
