# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The row preview the result explanation is grounded in, and its prompt."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from auto_ontology.retrieval.text_to_sql import result_explanation
from auto_ontology.retrieval.text_to_sql.result_explanation import (
    _MAX_CELL_CHARS,
    _MAX_EXPLAIN_ROWS,
    _MAX_PREVIEW_CHARS,
    _TRUNCATED,
    _format_dataframe_preview,
    explain_sql_results,
)


def _result(rows: list[dict[str, Any]]) -> list[str]:
    """The shape execution stores: a list holding one JSON-records string."""
    return [json.dumps(rows)]


def test_a_short_result_is_previewed_whole() -> None:
    formatted = _format_dataframe_preview(
        _result([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}])
    )

    assert formatted == (2, ["a", "b"], "1. a: 1, b: x\n2. a: 2, b: y", True)


def test_no_rows_means_no_preview() -> None:
    assert _format_dataframe_preview(_result([])) is None


def test_all_null_rows_are_kept_and_counted() -> None:
    total, _columns, preview, complete = _format_dataframe_preview(
        _result([{"amount": None}, {"amount": 10}])
    )

    assert total == 2
    assert preview == "1. amount: NULL\n2. amount: 10"
    assert complete is True


def test_rows_past_the_limit_make_the_preview_incomplete() -> None:
    rows = [{"n": i} for i in range(_MAX_EXPLAIN_ROWS + 5)]

    total, _columns, preview, complete = _format_dataframe_preview(_result(rows))

    assert total == _MAX_EXPLAIN_ROWS + 5
    assert len(preview.splitlines()) == _MAX_EXPLAIN_ROWS
    assert complete is False


def test_a_long_cell_is_capped() -> None:
    _total, _columns, preview, complete = _format_dataframe_preview(
        _result([{"text": "x" * (_MAX_CELL_CHARS * 3)}])
    )

    assert preview == f"1. text: {'x' * _MAX_CELL_CHARS}{_TRUNCATED}"
    assert complete is False


def test_a_first_row_over_the_budget_is_cut_not_dropped() -> None:
    columns = _MAX_PREVIEW_CHARS // _MAX_CELL_CHARS + 5
    row = {f"c{i}": "y" * _MAX_CELL_CHARS for i in range(columns)}

    _total, _columns, preview, complete = _format_dataframe_preview(_result([row]))

    assert preview.startswith("1. c0: ")
    assert preview.endswith(_TRUNCATED)
    assert len(preview) == _MAX_PREVIEW_CHARS + len(_TRUNCATED)
    assert complete is False


def test_rows_stop_at_the_budget() -> None:
    rows = [{"text": "z" * _MAX_CELL_CHARS} for _ in range(_MAX_EXPLAIN_ROWS)]

    _total, _columns, preview, complete = _format_dataframe_preview(_result(rows))

    assert len(preview) <= _MAX_PREVIEW_CHARS
    assert 0 < len(preview.splitlines()) < _MAX_EXPLAIN_ROWS
    assert complete is False


def test_list_valued_cells_render_as_text() -> None:
    _total, _columns, preview, complete = _format_dataframe_preview(
        _result([{"tags": [1, 2, 3]}, {"tags": 4}])
    )

    assert preview == "1. tags: [1, 2, 3]\n2. tags: 4"
    assert complete is True


class _RecordingLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[list[BaseMessage]] = []

    def invoke(
        self, messages: list[BaseMessage], *_args: Any, **_kwargs: Any
    ) -> AIMessage:
        self.prompts.append(messages)
        return AIMessage(content=self.reply)


def _explain(llm: Any, rows: list[dict[str, Any]], monkeypatch: Any) -> str | None:
    monkeypatch.setattr(
        result_explanation,
        "invoke_with_retry",
        lambda model, messages, **_kwargs: model.invoke(messages),
    )
    return explain_sql_results(
        llm=llm,
        question="How many?",
        sql="SELECT n FROM t",
        sql_response_from_db=_result(rows),
        initial_answer="Two.",
    )


def test_the_prompt_says_whether_the_preview_is_complete(monkeypatch: Any) -> None:
    llm = _RecordingLLM("  **Takeaway:** two rows.  ")

    assert _explain(llm, [{"n": 1}, {"n": 2}], monkeypatch) == "**Takeaway:** two rows."
    prompt = llm.prompts[0][1].content
    assert "Total rows returned: 2" in prompt
    assert "Preview complete: yes" in prompt
    assert "1. n: 1\n2. n: 2" in prompt

    llm = _RecordingLLM("Partial.")
    _explain(llm, [{"n": i} for i in range(_MAX_EXPLAIN_ROWS + 1)], monkeypatch)
    assert "Preview complete: no" in llm.prompts[0][1].content


def test_no_rows_means_no_model_call(monkeypatch: Any) -> None:
    llm = _RecordingLLM("unused")

    assert _explain(llm, [], monkeypatch) is None
    assert llm.prompts == []


def test_a_failed_call_yields_no_explanation(monkeypatch: Any) -> None:
    class _Failing:
        def invoke(self, *_args: Any, **_kwargs: Any) -> AIMessage:
            raise RuntimeError("provider down")

    assert _explain(_Failing(), [{"n": 1}], monkeypatch) is None


def test_a_stopped_run_sends_no_rows(monkeypatch: Any) -> None:
    import threading

    llm = _RecordingLLM("unused")
    cancelled = threading.Event()
    cancelled.set()

    explanation = explain_sql_results(
        llm=llm,
        question="How many?",
        sql="SELECT n FROM t",
        sql_response_from_db=_result([{"n": 1}]),
        cancelled=cancelled,
    )

    assert explanation is None
    assert llm.prompts == []


def test_a_first_row_that_exactly_fits_the_budget_is_kept(monkeypatch: Any) -> None:
    line = "1. text: abc"
    monkeypatch.setattr(result_explanation, "_MAX_PREVIEW_CHARS", len(line))

    _total, _columns, preview, complete = _format_dataframe_preview(
        _result([{"text": "abc"}])
    )

    assert preview == line
    assert complete is True
