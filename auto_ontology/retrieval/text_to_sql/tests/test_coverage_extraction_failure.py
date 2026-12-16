# SPDX-FileCopyrightText: Copyright (c) 2026, dante01yoon.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A question the extraction call could not read gets no coverage grade."""

from typing import Any
from unittest.mock import MagicMock

import pytest

from auto_ontology.retrieval.entity_coverage import main
from auto_ontology.retrieval.entity_coverage.agents import question_extraction
from auto_ontology.retrieval.entity_coverage.agents.question_extraction import (
    QuestionExtractionAgent,
)
from auto_ontology.retrieval.entity_coverage.models import QuestionExtractionLiteModel
from auto_ontology.retrieval.text_to_sql.base import agent_wrapper


def _grade_everything(state: dict[str, Any]) -> dict[str, Any]:
    # Stands in for retrieval + grading: a column attribute "covers" whatever
    # single entity the extraction step left behind.
    path_state = state["path_state"]
    path_state["final_response"] = {"coverage": 1.0, "candidates": []}
    return {"path_state": path_state}


def _payload() -> dict[str, Any]:
    connector = MagicMock()
    connector.database_name = "db"
    return {
        "question": "what is the weather in Istanbul tomorrow",
        "connectors": [connector],
        "data_retriever": MagicMock(),
        "semantic_retriever": MagicMock(),
    }


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(main, "llm_client", MagicMock())
    monkeypatch.setattr(main, "fetch_custom_analyses", lambda: [])
    monkeypatch.setattr(
        main,
        "steps",
        [
            agent_wrapper(QuestionExtractionAgent(include_subject=False)),
            _grade_everything,
        ],
    )
    return monkeypatch


def test_extraction_returning_nothing_is_not_graded(pipeline) -> None:
    pipeline.setattr(
        question_extraction, "invoke_with_structured_output", lambda *_: None
    )

    with pytest.raises(RuntimeError, match="extract"):
        main.get_coverage_response(_payload())


def test_extraction_raising_is_not_graded(pipeline) -> None:
    def boom(*_: object) -> None:
        raise ConnectionError("endpoint down")

    pipeline.setattr(question_extraction, "invoke_with_structured_output", boom)

    with pytest.raises(RuntimeError, match="extract"):
        main.get_coverage_response(_payload())


def test_a_successful_extraction_is_still_graded(pipeline) -> None:
    pipeline.setattr(
        question_extraction,
        "invoke_with_structured_output",
        lambda *_: QuestionExtractionLiteModel(
            sanitized_question="weather in Istanbul tomorrow",
            required_entity_name=["weather"],
        ),
    )

    assert main.get_coverage_response(_payload())["coverage"] == 1.0
