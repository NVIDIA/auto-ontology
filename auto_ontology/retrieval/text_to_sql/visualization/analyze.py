# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Orchestrate LLM chart recommendations → ResultChart specs (no image rendering)."""

from __future__ import annotations

import logging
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
    TABLE_TITLE_PROMPT,
    TableTitleModel,
    VISUALIZATION_DECISION_PROMPT,
    VISUALIZATION_PROMPT,
    VisualizationDecisionModel,
    VisualizationRecommendation,
)
from auto_ontology.utils.llm_invoke import invoke_with_structured_output

logger = logging.getLogger(__name__)

_MAX_TABLE_TITLE_CHARS = 80


def generate_table_title(
    llm: BaseChatModel,
    question: str,
    sql: str,
    sql_response_from_db: Any,
) -> str | None:
    """A short title for a result table, or ``None`` when one can't be made.

    Best-effort: a missing title just leaves the table with its generic label.
    Never raises.
    """
    try:
        df = parse_sql_response_to_dataframe(sql_response_from_db)
        if df is None or df.empty:
            return None
        messages = [
            SystemMessage(content="You write concise titles for data tables."),
            HumanMessage(
                content=TABLE_TITLE_PROMPT.format(
                    question=question,
                    sql=sql,
                    df_columns=list(df.columns),
                    df_size=len(df),
                ),
            ),
        ]
        result = invoke_with_structured_output(llm, messages, TableTitleModel)
        if result is None:
            return None
        title = " ".join(result.title.split()).strip("\"'`*# ").rstrip(".")
        if not title:
            return None
        if len(title) > _MAX_TABLE_TITLE_CHARS:
            title = title[: _MAX_TABLE_TITLE_CHARS - 1].rstrip() + "…"
        return title
    except Exception as exc:  # noqa: BLE001 — a title is optional
        logger.error("generate_table_title failed: %s", exc)
        return None


def analyze_and_visualize(
    llm: BaseChatModel,
    question: str,
    sql: str,
    sql_response_from_db: Any,
) -> list[dict[str, Any]] | None:
    """Recommend charts for an SQL result and return ResultChart JSON specs.

    Returns ``None`` when visualization should be skipped (empty data, the
    complete result is more appropriate, LLM failure, etc.). Never raises.
    """
    try:
        df = parse_sql_response_to_dataframe(sql_response_from_db)
        if df is None or df.empty:
            logger.info("analyze_and_visualize: no tabular data — skip")
            return None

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
            return None
        if decision.render_as != "chart":
            logger.info("analyze_and_visualize: complete result table is preferable")
            return None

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
            return None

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
            return None
        # One primary chart only (avoid bar+line duplicates for the same data).
        return specs[:1]
    except Exception as exc:  # noqa: BLE001 — soft-fail the whole viz step
        logger.error("analyze_and_visualize failed: %s", exc)
        return None
