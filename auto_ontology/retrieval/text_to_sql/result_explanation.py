# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a concise post-result explanation bubble (Message 3) from SQL rows."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from auto_ontology.retrieval.text_to_sql.visualization.helpers import (
    parse_sql_response_to_dataframe,
)
from auto_ontology.utils.llm_invoke import (
    invoke_with_retry,
    llm_stage,
)

logger = logging.getLogger(__name__)

_MAX_EXPLAIN_ROWS = 30
_MAX_PREVIEW_CHARS = 10_000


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
You write a follow-up "Result Explanation" block displayed right below the
chart or result table (Bubble 3) so the user can quickly understand what the
returned data means.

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
     provisional vs finalized status such as TAM_TINH/CHUA_CHOT vs DA_CHOT,
     or why certain cells are NULL/empty).
- If the rows returned are already truncated to a preview, explicitly note that
  only the shown rows are analyzed.
- Format cleanly for simple Markdown: use **bold** lead-ins and `- ` bullet
  points. Do NOT output SQL queries, code fences, or Markdown tables.
"""


def _format_dataframe_preview(
    sql_response_from_db: Any,
) -> tuple[int, list[str], str] | None:
    """Return ``(total_rows, columns, text_preview)`` or ``None`` if no rows."""
    df = parse_sql_response_to_dataframe(sql_response_from_db)
    if df is None or df.empty:
        return None

    total_rows = len(df)
    columns = [str(col) for col in df.columns]
    preview_df = df.head(_MAX_EXPLAIN_ROWS)
    records = preview_df.to_dict(orient="records")

    lines: list[str] = []
    used = 0
    for idx, rec in enumerate(records, start=1):
        rendered = ", ".join(
            f"{k}: {'NULL' if pd.isna(v) else v}"
            for k, v in rec.items()
        )
        line = f"{idx}. {rendered}"
        if lines and used + len(line) + 1 > _MAX_PREVIEW_CHARS:
            break
        lines.append(line)
        used += len(line) + 1

    return total_rows, columns, "\n".join(lines)


def explain_sql_results(
    *,
    llm: BaseChatModel,
    question: str,
    sql: str,
    sql_response_from_db: Any,
    initial_answer: str = "",
    has_charts: bool = False,
) -> str | None:
    """Generate a grounded post-result explanation or ``None`` if inapplicable.

    Best-effort helper for Message 3: skips empty results and never raises.
    """
    try:
        formatted = _format_dataframe_preview(sql_response_from_db)
        if formatted is None:
            return None

        total_rows, columns, preview_text = formatted
        rendered_view = "chart and data" if has_charts else "result table"
        user_prompt = (
            f"User question: {question}\n"
            f"Rendered view shown above this block: {rendered_view}\n"
            f"Summary already shown in Bubble 1: {initial_answer or '(none)'}\n"
            f"Executed SQL:\n{sql or '(none)'}\n\n"
            f"Total rows returned: {total_rows}\n"
            f"Columns: {columns}\n"
            f"Result rows preview (first {min(total_rows, _MAX_EXPLAIN_ROWS)}):\n"
            f"{preview_text}"
        )

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
        with llm_stage("result_explanation", "Explaining query results"):
            reply = invoke_with_retry(llm, messages, max_attempts=2)
        text = _extract_text_content(getattr(reply, "content", None))
        return text or None
    except Exception:  # noqa: BLE001 — explanation bubble is best-effort
        logger.exception("explain_sql_results failed")
        return None
