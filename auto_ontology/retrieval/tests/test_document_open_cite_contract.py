# SPDX-FileCopyrightText: Copyright (c) 2026, Daniel Yarmoluk
# SPDX-License-Identifier: Apache-2.0

"""Document conformance fixture for the shared open/cite contract (#784).

The Cedar booking example of #786, as two retained revisions of one document,
an undated copy and a revision that is referenced but not retained. The reader
here is synthetic: it stands in for whatever document reader the shared
registry later dispatches to, so the contract can be pinned before a document
extractor is chosen. Swapping in the real reader should leave every assertion
in this file unchanged.

What the fixture pins:

* Availability is not effective date. Revision B is effective from May 18 but
  was first available on May 20, so an answer scoped to what was known on
  May 19 cannot open or cite it.
* A citation names the exact revision and span, and reopening it under the
  same evidence scope returns the same text.
* A missing revision is reported unavailable; the current revision is never
  substituted.
* An undated copy cannot be shown to have been available by a cutoff, so it is
  left out of a cutoff-scoped answer with a stated limitation.
* The records describe a booking, not whether the workshop took place; that
  gap is reported.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "cedar_booking_documents.json"
MAY_19 = date(2025, 5, 19)


def _day(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Scope:
    """Evidence scope. ``available_through`` is inclusive; None means all updates."""

    available_through: date | None = None

    def admits(self, available_at: date | None) -> bool:
        if self.available_through is None:
            return True
        return available_at is not None and available_at <= self.available_through


@dataclass(frozen=True)
class Citation:
    source_id: str
    revision: str
    section: str
    start: int
    end: int
    digest: str


@dataclass(frozen=True)
class Opened:
    status: str  # "ok", "unavailable", "out_of_scope"
    text: str | None = None
    note: str | None = None


class SyntheticDocumentReader:
    """Reads the fixture's revisions. Stands in for a real document reader."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.source_id = data["source_id"]
        self.revisions = {r["revision"]: r for r in data["revisions"]}
        self.copies = {c["copy_id"]: c for c in data["undated_copies"]}
        self.missing = {m["revision"] for m in data["missing_revisions"]}

    def visible(self, scope: Scope) -> tuple[list[str], list[str]]:
        """Revisions and copies the scope admits, and the limitations noted."""
        refs = [
            rev
            for rev, r in sorted(self.revisions.items())
            if scope.admits(_day(r["available_at"]))
        ]
        limitations = []
        for copy_id, c in self.copies.items():
            if scope.admits(_day(c["available_at"])):
                refs.append(copy_id)
            else:
                limitations.append("undated_copy_excluded")
        return refs, limitations

    def open(self, ref: str, section: str, scope: Scope) -> Opened:
        record = self.revisions.get(ref) or self.copies.get(ref)
        if record is None:
            note = "revision not retained" if ref in self.missing else "unknown"
            return Opened("unavailable", note=note)
        if not scope.admits(_day(record["available_at"])):
            return Opened("out_of_scope", note="not available within the scope")
        return Opened("ok", text=record["sections"][section])

    def cite(self, revision: str, section: str, phrase: str, scope: Scope) -> Citation:
        opened = self.open(revision, section, scope)
        assert opened.status == "ok", opened
        start = opened.text.index(phrase)
        end = start + len(phrase)
        return Citation(self.source_id, revision, section, start, end, _digest(phrase))

    def reopen(self, citation: Citation, scope: Scope) -> Opened:
        opened = self.open(citation.revision, citation.section, scope)
        if opened.status != "ok":
            return opened
        span = opened.text[citation.start : citation.end]
        if _digest(span) != citation.digest:
            return Opened("unavailable", note="span no longer matches the citation")
        return Opened("ok", text=span)

    def booking_on(self, day: date, scope: Scope) -> tuple[str, list[str]]:
        """Booking status on ``day`` from the revisions the scope admits."""
        refs, limitations = self.visible(scope)
        status = "unknown"
        for ref in refs:
            record = self.revisions.get(ref)
            if record is None:
                continue  # copies carry no dated metadata to reason from
            starts = _day(record["effective_from"])
            ends = _day(record["effective_to"])
            if record["states"] == "cancelled" and starts <= day:
                status = "cancelled"
            elif record["states"] == "confirmed" and starts <= day <= ends:
                if status != "cancelled":
                    status = "active"
        limitations.append("event_occurrence_not_established")
        return status, limitations


@pytest.fixture(scope="module")
def data() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def reader(data: dict[str, Any]) -> SyntheticDocumentReader:
    return SyntheticDocumentReader(data)


def _question(data: dict[str, Any], qid: str) -> dict[str, Any]:
    return next(q for q in data["questions"] if q["id"] == qid)


def _scope(question: dict[str, Any]) -> Scope:
    return Scope(_day(question["scope"]["available_through"]))


@pytest.mark.parametrize("qid", ["as_of_may_19", "all_updates_may_19"])
def test_open_respects_the_question_scope(reader, data, qid):
    question = _question(data, qid)
    scope = _scope(question)
    for ref in question["may_open"]:
        assert reader.open(ref, "2", scope).status == "ok"
    for ref in question["must_not_open"]:
        assert reader.open(ref, "2", scope).status == "out_of_scope"


@pytest.mark.parametrize("qid", ["as_of_may_19", "all_updates_may_19"])
def test_answer_and_limitations_match_the_fixture(reader, data, qid):
    question = _question(data, qid)
    status, limitations = reader.booking_on(MAY_19, _scope(question))
    assert status == question["expected_booking_on_may_19"]
    assert sorted(set(limitations)) == sorted(question["expected_limitations"])


def test_effective_date_does_not_make_a_record_available(reader):
    # B takes effect from May 18 but was first available on May 20.
    revision_b = reader.revisions["B"]
    assert (
        _day(revision_b["effective_from"]) <= MAY_19 < _day(revision_b["available_at"])
    )
    assert reader.open("B", "2", Scope(MAY_19)).status == "out_of_scope"


def test_cutoff_is_inclusive(reader):
    assert reader.open("B", "2", Scope(date(2025, 5, 20))).status == "ok"
    assert reader.open("A", "2", Scope(date(2025, 5, 12))).status == "ok"
    assert reader.open("A", "2", Scope(date(2025, 5, 11))).status == "out_of_scope"


def test_citation_reopens_the_exact_revision_and_span(reader):
    scope = Scope(MAY_19)
    citation = reader.cite("A", "2", "effective May 15 through May 23, 2025", scope)
    assert (citation.source_id, citation.revision) == ("doc:cedar-room-bookings", "A")
    reopened = reader.reopen(citation, scope)
    assert reopened == Opened("ok", text="effective May 15 through May 23, 2025")


def test_a_later_revision_cited_with_all_updates_is_out_of_scope_at_may_19(reader):
    citation = reader.cite("B", "2", "cancelled, retroactive to May 18, 2025", Scope())
    assert reader.reopen(citation, Scope()).status == "ok"
    assert reader.reopen(citation, Scope(MAY_19)).status == "out_of_scope"


def test_missing_revision_is_unavailable_not_substituted(reader):
    opened = reader.open("C", "2", Scope())
    assert opened.status == "unavailable"
    assert opened.text is None
    citation = Citation("doc:cedar-room-bookings", "C", "2", 0, 10, _digest("x" * 10))
    assert reader.reopen(citation, Scope()).status == "unavailable"


def test_changed_span_is_not_reported_as_the_cited_text(reader):
    scope = Scope()
    citation = reader.cite("A", "2", "confirmed", scope)
    shifted = Citation(
        citation.source_id,
        citation.revision,
        citation.section,
        citation.start + 1,
        citation.end + 1,
        citation.digest,
    )
    assert reader.reopen(shifted, scope).status == "unavailable"


def test_undated_copy_is_excluded_under_a_cutoff_with_a_stated_limitation(reader):
    refs, limitations = reader.visible(Scope(MAY_19))
    assert "copy:cedar-room-bookings-undated" not in refs
    assert "undated_copy_excluded" in limitations
    refs, limitations = reader.visible(Scope())
    assert "copy:cedar-room-bookings-undated" in refs
    assert limitations == []
