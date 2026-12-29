# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Orchestrate LLM chart recommendations → ResultChart specs (no image rendering)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from auto_ontology.retrieval.text_to_sql.visualization.chart_specs import (
    generate_chart_specs,
)
from auto_ontology.retrieval.text_to_sql.visualization.helpers import (
    parse_sql_response_to_dataframe,
)
from auto_ontology.retrieval.text_to_sql.visualization.prompts import (
    VISUALIZATION_DECISION_PROMPT,
    VISUALIZATION_PROMPT,
    VisualizationDecisionModel,
    VisualizationRecommendation,
)
from auto_ontology.utils.llm_invoke import invoke_with_structured_output

logger = logging.getLogger(__name__)

_MAX_TABLE_TITLE_CHARS = 80


@dataclass(frozen=True)
class Visualization:
    """How an SQL result is shown: chart specs, or a table with an optional title."""

    charts: list[dict[str, Any]] | None = None
    table_title: str | None = None


def _clean_table_title(raw: str | None) -> str | None:
    """Collapse whitespace, drop quotes and a trailing period, and cap the length."""
    if not raw:
        return None
    title = " ".join(raw.split()).strip("\"'`*# ").rstrip(".")
    if not title:
        return None
    if len(title) > _MAX_TABLE_TITLE_CHARS:
        title = title[: _MAX_TABLE_TITLE_CHARS - 1].rstrip() + "…"
    return title


def analyze_and_visualize(
    llm: BaseChatModel,
    question: str,
    sql: str,
    sql_response_from_db: Any,
) -> Visualization:
    """Recommend charts for an SQL result and return ResultChart JSON specs.

    ``charts`` is ``None`` when visualization should be skipped (empty data, the
    complete result is more appropriate, LLM failure, etc.). When the model
    chooses the table, the same call names it in ``table_title``, so a table
    answer costs no extra model call. Never raises.
    """
    try:
        df = parse_sql_response_to_dataframe(sql_response_from_db)
        if df is None or df.empty:
            logger.info("analyze_and_visualize: no tabular data — skip")
            return Visualization()

        # Decide before building a chart: a detail/listing question often has a
        # numeric column, but charting that one measure would silently discard
        # the other fields the user asked to see.
        decision_messages = [
            SystemMessage(content="You are a data visualization expert."),
            HumanMessage(
                content=VISUALIZATION_DECISION_PROMPT.format(
                    sql=sql,
                    question=question,
                    df_size=len(df),
                    df_columns=list(df.columns),
                ),
            ),
        ]
        decision = invoke_with_structured_output(
            llm, decision_messages, VisualizationDecisionModel
        )
        if decision is None:
            logger.info("analyze_and_visualize: render decision failed — skip")
            return Visualization()
        if decision.render_as != "chart":
            logger.info("analyze_and_visualize: complete result table is preferable")
            return Visualization(table_title=_clean_table_title(decision.table_title))

        viz_messages = [
            SystemMessage(content="You are a data visualization expert."),
            HumanMessage(
                content=VISUALIZATION_PROMPT.format(
                    sql=sql,
                    question=question,
                    df_size=len(df),
                    df_columns=list(df.columns),
                ),
            ),
        ]
        recommendation = invoke_with_structured_output(
            llm, viz_messages, VisualizationRecommendation
        )
        if recommendation is None or not recommendation.plots:
            logger.info("analyze_and_visualize: no plot recommendations — skip")
            return Visualization()

        # The prompt already tells the model to use "kpi" for a single-row
        # result, but it doesn't always comply — so the exact same one-row
        # result could come back as a KPI card one time and a one-bar chart
        # the next. Enforce it here instead of trusting the model every time,
        # so a single-row result renders identically on every run.
        if len(df) == 1:
            for plot in recommendation.plots:
                plot.plot_type = "kpi"

        specs = generate_chart_specs(df, recommendation.plots)
        if not specs:
            logger.info("analyze_and_visualize: no valid chart specs built — skip")
            return Visualization()
        # One primary chart only (avoid bar+line duplicates for the same data).
        return Visualization(charts=specs[:1])
    except Exception as exc:  # noqa: BLE001 — soft-fail the whole viz step
        logger.error("analyze_and_visualize failed: %s", exc)
        return Visualization()
