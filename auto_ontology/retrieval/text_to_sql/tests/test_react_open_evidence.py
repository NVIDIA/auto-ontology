# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the open_evidence tool integration in the ReAct agent."""

from __future__ import annotations

import pytest

from auto_ontology.retrieval.text_to_sql.react import prompts
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.loop import _open_evidence
from auto_ontology.retrieval.text_to_sql.react.mode import EpisodeMode, ToolName


def _ctx(database_name: str = "shop") -> ToolContext:
    return ToolContext(connectors=[], database_name=database_name)


class TestOpenEvidenceHandler:
    def test_returns_body_for_valid_reference(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from auto_ontology.retrieval.evidence import conversation_reader

        rows = [
            {
                "conversation_id": "c1",
                "turn_index": 2,
                "question": "What is the rate limit?",
                "answer": "It is 5000 per hour.",
                "session_index": 1,
                "time_anchor": "2024-03-15",
                "id": "row-2",
            }
        ]
        monkeypatch.setattr(conversation_reader, "fetch_turns", lambda *a, **kw: rows)

        result = _open_evidence(
            _ctx(),
            source_kind="conversation",
            source_id="c1",
            locator={"turn_index": 2},
        )
        assert "What is the rate limit?" in result
        assert "It is 5000 per hour." in result

    def test_no_database(self) -> None:
        ctx = ToolContext(connectors=[], database_name=None)
        result = _open_evidence(
            ctx,
            source_kind="conversation",
            source_id="c1",
            locator={"turn_index": 0},
        )
        assert "No database" in result

    def test_missing_turn(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from auto_ontology.retrieval.evidence import conversation_reader

        monkeypatch.setattr(conversation_reader, "fetch_turns", lambda *a, **kw: [])
        result = _open_evidence(
            _ctx(),
            source_kind="conversation",
            source_id="c1",
            locator={"turn_index": 99},
        )
        assert "unavailable" in result.lower()

    def test_unregistered_source_kind(self) -> None:
        result = _open_evidence(
            _ctx(),
            source_kind="totally_unknown",
            source_id="x",
            locator={},
        )
        assert "unavailable" in result.lower()

    def test_revision_mismatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from auto_ontology.retrieval.evidence import conversation_reader

        rows = [
            {
                "conversation_id": "c1",
                "turn_index": 0,
                "question": "q",
                "answer": "a",
                "session_index": None,
                "time_anchor": None,
                "id": "new-rev",
            }
        ]
        monkeypatch.setattr(conversation_reader, "fetch_turns", lambda *a, **kw: rows)
        result = _open_evidence(
            _ctx(),
            source_kind="conversation",
            source_id="c1",
            locator={"turn_index": 0},
            revision="old-rev",
        )
        assert "unavailable" in result.lower()


class TestToolOffered:
    def test_open_evidence_offered_with_conversation_answers(self) -> None:
        """open_evidence is in the tool list when conversation_answers is True."""
        tools = prompts.tools_for(
            EpisodeMode.SQL,
            conversation_answers=True,
            information_answers=False,
        )
        names = [t["function"]["name"] for t in tools]
        assert "open_evidence" in names

    def test_open_evidence_not_offered_without_conversation_answers(self) -> None:
        """open_evidence is absent when conversation_answers is False."""
        tools = prompts.tools_for(
            EpisodeMode.SQL,
            conversation_answers=False,
            information_answers=False,
        )
        names = [t["function"]["name"] for t in tools]
        assert "open_evidence" not in names

    def test_open_evidence_offered_in_no_calc_path(self) -> None:
        """open_evidence appears even when calculation_answers is off, if
        conversation_answers is on."""
        tools = prompts.tools_for(
            EpisodeMode.SQL,
            calculation_answers=False,
            conversation_answers=True,
        )
        names = [t["function"]["name"] for t in tools]
        assert "open_evidence" in names

    def test_open_evidence_not_on_last_turn(self) -> None:
        """The last turn only offers answering tools."""
        tools = prompts.tools_for(
            EpisodeMode.SQL,
            last_turn=True,
            conversation_answers=True,
        )
        names = [t["function"]["name"] for t in tools]
        assert "open_evidence" not in names

    def test_open_evidence_in_enum(self) -> None:
        assert ToolName.OPEN_EVIDENCE == "open_evidence"
