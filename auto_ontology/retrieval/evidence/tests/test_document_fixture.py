# SPDX-FileCopyrightText: Copyright (c) 2026, Daniel Yarmoluk
# SPDX-License-Identifier: Apache-2.0

"""A document kind behind the shipped :func:`resolve` contract (#784, #870).

The Cedar booking example of #786, as two retained revisions of one document,
an undated copy and a revision that is referenced but not retained. The reader
is synthetic and lives only in this test: it stands in for a document reader
that does not exist yet, so the contract for documents is pinned before one is
chosen. Production cutoff enforcement stays in #786; here the evidence cutoff
is applied by the test reader.

What the fixture pins, through ``resolve`` alone:

* Availability is not effective date. Revision B is effective from May 18 but
  was first available on May 20, so under a May 19 cutoff it resolves to
  nothing: no text, and so nothing to cite. With all updates it resolves.
* A reference names the exact revision; resolving it returns that revision's
  text, never another one's.
* A revision that is not retained resolves to nothing; the current revision is
  never substituted.
* An undated copy cannot be shown to have been available by a cutoff, so under
  a strict cutoff it is left out and the answer says so.
* The records describe a booking, not whether the workshop took place; that
  gap is reported.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from auto_ontology.retrieval.evidence import READERS, Excerpt, Reference, resolve

FIXTURE = Path(__file__).parent / "fixtures" / "cedar_booking_documents.json"
KIND = "document"
SCOPE = "cedar-bookings"
MAY_19 = date(2025, 5, 19)
UNDATED = "undated_copy_unverified"
NOT_ESTABLISHED = "event_occurrence_not_established"

SetCutoff = Callable[[date | None], None]

DATA: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
SOURCE = DATA["source_id"]
COPY = DATA["undated_copies"][0]["copy_id"]


def _day(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def _records() -> dict[tuple[str, str], dict[str, Any]]:
    """Every readable record, keyed by (source id, revision)."""
    records = {(SOURCE, r["revision"]): r for r in DATA["revisions"]}
    for copy in DATA["undated_copies"]:
        records[(copy["copy_id"], "undated")] = copy
    return records


def document_reader(
    available_through: date | None,
) -> Callable[[Reference, str], Excerpt | None]:
    """A synthetic document reader under an evidence cutoff (None: all updates).

    The locator is a section id. A record whose availability cannot be shown to
    fall on or before the cutoff -- later, or undated -- resolves to nothing.
    """
    records = _records()

    def read(reference: Reference, scope: str) -> Excerpt | None:
        if scope != SCOPE or reference.revision is None:
            return None
        record = records.get((reference.source_id, reference.revision))
        if record is None:
            return None
        available_at = _day(record["available_at"])
        if available_through is not None and (
            available_at is None or available_at > available_through
        ):
            return None
        text = record["sections"].get(reference.locator)
        if text is None:
            return None
        return Excerpt(
            label=f"{reference.source_id} revision {reference.revision}, "
            f"section {reference.locator}",
            text=text,
        )

    return read


@pytest.fixture
def cutoff(monkeypatch: pytest.MonkeyPatch) -> SetCutoff:
    """Register the document reader under a given cutoff for one test."""

    def use(available_through: date | None) -> None:
        monkeypatch.setitem(READERS, KIND, document_reader(available_through))

    return use


def _ref(revision: str, source: str = SOURCE, section: str = "2") -> Reference:
    return Reference(KIND, source, section, revision)


def _answer(available_through: date | None) -> tuple[str, list[str]]:
    """Booking status on May 19 from what resolves, and the limitations noted."""
    status = "unknown"
    for record in DATA["revisions"]:
        if resolve(_ref(record["revision"]), SCOPE) is None:
            continue
        starts = _day(record["effective_from"])
        ends = _day(record["effective_to"])
        if starts is None:
            continue
        if record["states"] == "cancelled" and starts <= MAY_19:
            status = "cancelled"
        elif record["states"] == "confirmed" and ends and starts <= MAY_19 <= ends:
            if status != "cancelled":
                status = "active"
    limitations = []
    if resolve(_ref("undated", source=COPY), SCOPE) is None:
        limitations.append(UNDATED)
    limitations.append(NOT_ESTABLISHED)
    return status, limitations


@pytest.mark.parametrize("qid", ["as_of_may_19", "all_updates_may_19"])
def test_what_resolves_and_the_answer_match_the_fixture(
    cutoff: SetCutoff, qid: str
) -> None:
    question = next(q for q in DATA["questions"] if q["id"] == qid)
    available_through = _day(question["scope"]["available_through"])
    cutoff(available_through)

    for revision in question["may_open"]:
        assert resolve(_ref(revision), SCOPE) is not None
    for name in question["must_not_open"]:
        reference = _ref("undated", source=COPY) if name == COPY else _ref(name)
        assert resolve(reference, SCOPE) is None

    status, limitations = _answer(available_through)
    assert status == question["expected_booking_on_may_19"]
    assert sorted(limitations) == sorted(question["expected_limitations"])


def test_revision_b_under_the_may_19_cutoff_returns_no_text(cutoff: SetCutoff) -> None:
    # B takes effect from May 18 but was first available on May 20.
    cutoff(MAY_19)
    assert resolve(_ref("B"), SCOPE) is None


def test_revision_b_resolves_with_all_updates(cutoff: SetCutoff) -> None:
    cutoff(None)
    excerpt = resolve(_ref("B"), SCOPE)
    assert excerpt is not None
    assert "cancelled" in excerpt.text


def test_the_cutoff_is_inclusive(cutoff: SetCutoff) -> None:
    cutoff(date(2025, 5, 20))
    assert resolve(_ref("B"), SCOPE) is not None
    cutoff(date(2025, 5, 12))
    assert resolve(_ref("A"), SCOPE) is not None
    cutoff(date(2025, 5, 11))
    assert resolve(_ref("A"), SCOPE) is None


def test_a_reference_returns_its_own_revision(cutoff: SetCutoff) -> None:
    cutoff(None)
    a, b = resolve(_ref("A"), SCOPE), resolve(_ref("B"), SCOPE)
    assert a is not None and b is not None
    assert "confirmed" in a.text and "cancelled" in b.text
    assert a.label == f"{SOURCE} revision A, section 2"


def test_a_revision_that_is_not_retained_is_not_substituted(cutoff: SetCutoff) -> None:
    cutoff(None)
    assert resolve(_ref("C"), SCOPE) is None


def test_a_reference_without_a_revision_returns_nothing(cutoff: SetCutoff) -> None:
    cutoff(None)
    assert resolve(Reference(KIND, SOURCE, "2"), SCOPE) is None


def test_the_undated_copy_is_left_out_under_a_strict_cutoff(cutoff: SetCutoff) -> None:
    cutoff(MAY_19)
    assert resolve(_ref("undated", source=COPY), SCOPE) is None
    assert UNDATED in _answer(MAY_19)[1]

    cutoff(None)
    assert resolve(_ref("undated", source=COPY), SCOPE) is not None
    assert UNDATED not in _answer(None)[1]


def test_a_reference_outside_the_callers_scope_returns_nothing(
    cutoff: SetCutoff,
) -> None:
    cutoff(None)
    assert resolve(_ref("A"), "another-database") is None
