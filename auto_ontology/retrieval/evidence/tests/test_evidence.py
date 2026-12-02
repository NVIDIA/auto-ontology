# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the evidence module: references, readers, and the open_evidence registry."""

from __future__ import annotations

import pytest

from auto_ontology.retrieval.evidence import (
    EvidenceRef,
    EvidenceResult,
    open_evidence,
    register_reader,
)
from auto_ontology.retrieval.evidence import conversation_reader


# ---------------------------------------------------------------------------
# EvidenceRef
# ---------------------------------------------------------------------------


class TestEvidenceRef:
    def test_construction(self) -> None:
        ref = EvidenceRef(
            source_kind="conversation",
            source_id="c1",
            locator={"turn_index": 3},
            revision="rev-1",
        )
        assert ref.source_kind == "conversation"
        assert ref.source_id == "c1"
        assert ref.locator == {"turn_index": 3}
        assert ref.revision == "rev-1"

    def test_defaults(self) -> None:
        ref = EvidenceRef(source_kind="json", source_id="doc-1")
        assert ref.locator == {}
        assert ref.revision is None

    def test_is_frozen(self) -> None:
        ref = EvidenceRef(source_kind="conversation", source_id="c1")
        with pytest.raises(Exception):
            ref.source_kind = "document"  # type: ignore[misc]

    def test_conversation_classmethod(self) -> None:
        ref = EvidenceRef.conversation("c1", 5)
        assert ref.source_kind == "conversation"
        assert ref.source_id == "c1"
        assert ref.locator == {"turn_index": 5}
        assert ref.revision is None

    def test_conversation_classmethod_with_revision(self) -> None:
        ref = EvidenceRef.conversation("c2", 0, revision="abc")
        assert ref.revision == "abc"


# ---------------------------------------------------------------------------
# EvidenceResult
# ---------------------------------------------------------------------------


class TestEvidenceResult:
    def test_defaults(self) -> None:
        result = EvidenceResult(label="turn 0 of c1", excerpt="body")
        assert result.available is True
        assert result.truncated is False
        assert result.metadata == {}

    def test_unavailable(self) -> None:
        result = EvidenceResult(label="not found", excerpt="", available=False)
        assert result.available is False
        assert result.excerpt == ""


# ---------------------------------------------------------------------------
# Registry / open_evidence
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_unregistered_source_kind(self) -> None:
        """A reference whose source kind has no reader returns unavailable."""
        ref = EvidenceRef(source_kind="unknown_kind", source_id="x", locator={})
        result = open_evidence(ref, database_name="shop")
        assert result.available is False
        assert "no reader" in result.label

    def test_registered_reader(self) -> None:
        """A registered reader is called and its result returned."""
        sentinel = EvidenceResult(label="sentinel", excerpt="hello")

        def fake_reader(ref: EvidenceRef, *, database_name: str) -> EvidenceResult:
            return sentinel

        register_reader("test_kind", fake_reader)
        try:
            ref = EvidenceRef(source_kind="test_kind", source_id="x", locator={})
            result = open_evidence(ref, database_name="shop")
            assert result is sentinel
        finally:
            # Clean up so other tests are not affected.
            from auto_ontology.retrieval.evidence.registry import _readers

            _readers.pop("test_kind", None)

    def test_json_reader_via_shared_contract(self) -> None:
        """A non-conversation reader resolves through the same open_evidence path.

        The issue asks that shared reference handling does not require
        conversation-specific fields: a test reader using a JSON Pointer and
        a record ID should resolve and cite through the same path.
        """
        expected = EvidenceResult(label="record 42", excerpt="value")

        def json_reader(ref: EvidenceRef, *, database_name: str) -> EvidenceResult:
            assert ref.source_kind == "json"
            assert ref.source_id == "42"
            assert ref.locator == {"pointer": "/data/value"}
            return expected

        register_reader("json", json_reader)
        try:
            ref = EvidenceRef(
                source_kind="json",
                source_id="42",
                locator={"pointer": "/data/value"},
            )
            result = open_evidence(ref, database_name="shop")
            assert result.available is True
            assert result.excerpt == "value"
        finally:
            from auto_ontology.retrieval.evidence.registry import _readers

            _readers.pop("json", None)


# ---------------------------------------------------------------------------
# Conversation reader
# ---------------------------------------------------------------------------


def _fake_row(
    *,
    conversation_id: str = "c1",
    turn_index: int = 3,
    question: str = "What is the quota?",
    answer: str = "The quota is 5000.",
    session_index: int | None = 1,
    time_anchor: str | None = "2024-03-15",
    id: str = "row-1",
) -> dict:
    return {
        "conversation_id": conversation_id,
        "turn_index": turn_index,
        "question": question,
        "answer": answer,
        "session_index": session_index,
        "time_anchor": time_anchor,
        "id": id,
    }


class TestConversationReader:
    def test_opens_turn(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rows = [_fake_row()]
        monkeypatch.setattr(conversation_reader, "fetch_turns", lambda *a, **kw: rows)

        ref = EvidenceRef.conversation("c1", 3)
        result = open_evidence(ref, database_name="shop")
        assert result.available is True
        assert "What is the quota?" in result.excerpt
        assert "The quota is 5000." in result.excerpt
        assert "turn 3 of c1" in result.label

    def test_missing_turn(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(conversation_reader, "fetch_turns", lambda *a, **kw: [])
        ref = EvidenceRef.conversation("c1", 99)
        result = open_evidence(ref, database_name="shop")
        assert result.available is False
        assert "not found" in result.label

    def test_revision_mismatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rows = [_fake_row(id="current-rev")]
        monkeypatch.setattr(conversation_reader, "fetch_turns", lambda *a, **kw: rows)
        ref = EvidenceRef.conversation("c1", 3, revision="stale-rev")
        result = open_evidence(ref, database_name="shop")
        assert result.available is False
        assert "unavailable" in result.label

    def test_revision_match(self, monkeypatch: pytest.MonkeyPatch) -> None:
        rows = [_fake_row(id="rev-1")]
        monkeypatch.setattr(conversation_reader, "fetch_turns", lambda *a, **kw: rows)
        ref = EvidenceRef.conversation("c1", 3, revision="rev-1")
        result = open_evidence(ref, database_name="shop")
        assert result.available is True

    def test_no_revision_allows_any_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without a revision pin, any stored row is fine."""
        rows = [_fake_row(id="whatever")]
        monkeypatch.setattr(conversation_reader, "fetch_turns", lambda *a, **kw: rows)
        ref = EvidenceRef.conversation("c1", 3)
        result = open_evidence(ref, database_name="shop")
        assert result.available is True

    def test_truncation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        long_q = "x" * 1200
        long_a = "y" * 1200
        rows = [_fake_row(question=long_q, answer=long_a)]
        monkeypatch.setattr(conversation_reader, "fetch_turns", lambda *a, **kw: rows)
        ref = EvidenceRef.conversation("c1", 3)
        result = open_evidence(ref, database_name="shop")
        assert result.available is True
        assert result.truncated is True
        assert "[truncated]" in result.excerpt

    def test_missing_turn_index_in_locator(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(conversation_reader, "fetch_turns", lambda *a, **kw: [])
        ref = EvidenceRef(
            source_kind="conversation",
            source_id="c1",
            locator={},
        )
        result = open_evidence(ref, database_name="shop")
        assert result.available is False
        assert "turn_index" in result.label

    def test_wrong_source_kind(self) -> None:
        """The conversation reader rejects references to other source kinds."""
        ref = EvidenceRef(
            source_kind="document", source_id="c1", locator={"turn_index": 3}
        )
        result = open_evidence(ref, database_name="shop")
        # No reader registered for "document", so it reports unavailable
        # via the registry, not the conversation reader's guard.
        assert result.available is False
