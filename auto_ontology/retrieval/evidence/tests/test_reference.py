# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.retrieval.evidence.reference`.

The reader under test is a stub holding two JSON records, deliberately not the
conversation one: what is being checked is that a kind of source this module
knows nothing about resolves and cites through the same path, with a locator
-- a JSON Pointer -- that nothing outside its own reader can read.
"""

from __future__ import annotations

import pytest

from auto_ontology.retrieval.evidence import (
    READERS,
    Citations,
    Excerpt,
    Reference,
    resolve,
    serialize_citations,
)

RECORDS = {
    "order-91": {
        "v2": {"shipment": {"carrier": "RAVEN", "locker": "RAVEN-17"}},
        "v1": {"shipment": {"carrier": "CEDAR", "locker": "CEDAR-04"}},
    }
}

SCOPE = "warehouse"
OWNER = "clerk"


def _pointer(record: dict, locator: str) -> str | None:
    """The value at a JSON Pointer, as text, or ``None`` if the path is absent."""
    found: object = record
    for step in locator.split("/")[1:]:
        if not isinstance(found, dict) or step not in found:
            return None
        found = found[step]
    return str(found)


def _records(
    reference: Reference, scope: str | None, owner: str | None
) -> Excerpt | None:
    """A stand-in document source: a record id, a revision, and a pointer."""
    if scope != SCOPE or owner != OWNER:
        return None
    revisions = RECORDS.get(reference.source_id)
    if revisions is None:
        return None
    record = revisions.get(reference.revision or "v2")
    if record is None:
        return None
    text = _pointer(record, reference.locator)
    if text is None:
        return None
    return Excerpt(
        label=f"{reference.source_id}{reference.locator}", text=text, truncated=False
    )


@pytest.fixture
def records(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(READERS, "json", _records)


def test_a_source_this_module_knows_nothing_about_resolves_the_same_way(
    records: None,
) -> None:
    excerpt = resolve(Reference("json", "order-91", "/shipment/locker"), SCOPE, OWNER)

    assert excerpt == Excerpt(label="order-91/shipment/locker", text="RAVEN-17")


def test_a_kind_with_no_reader_is_unavailable_rather_than_an_error() -> None:
    assert resolve(Reference("logs", "stream-4", "offset:88"), SCOPE, OWNER) is None


def test_a_reference_outside_the_callers_scope_returns_nothing(
    records: None,
) -> None:
    assert (
        resolve(Reference("json", "order-91", "/shipment/locker"), "other", OWNER)
        is None
    )


def test_a_locator_that_names_nothing_returns_nothing(records: None) -> None:
    assert (
        resolve(Reference("json", "order-91", "/shipment/depot"), SCOPE, OWNER) is None
    )


def test_a_revision_that_cannot_be_read_does_not_fall_back_to_the_current_one(
    records: None,
) -> None:
    """The citation says v3; v2 says something else and is not what was cited."""
    assert (
        resolve(Reference("json", "order-91", "/shipment/locker", "v3"), SCOPE, OWNER)
        is None
    )


def test_an_older_revision_reads_as_itself(records: None) -> None:
    excerpt = resolve(
        Reference("json", "order-91", "/shipment/locker", "v1"), SCOPE, OWNER
    )

    assert excerpt is not None and excerpt.text == "CEDAR-04"


def test_a_reference_can_be_kept_as_what_an_episode_received() -> None:
    """Hashable, since the submission check asks whether a citation is in that set."""
    received = {Reference("conversation", "h2h_documents", "3")}

    assert Reference("conversation", "h2h_documents", "3") in received
    assert Reference("conversation", "h2h_documents", "4") not in received
    assert Reference("conversation", "other_transcript", "3") not in received


def test_a_reference_another_user_owns_returns_nothing(records: None) -> None:
    """The reader is asked as the caller, so it can refuse what is not theirs."""
    reference = Reference("json", "order-91", "/shipment/locker")

    assert resolve(reference, SCOPE, "someone_else") is None
    assert resolve(reference, SCOPE, None) is None


def test_serialize_citations_distinguishes_all_checked_buckets() -> None:
    record = Citations(
        cited=("c1#14", "c1#33", "note", "c1#15", "c1#99"),
        read=("c1#14", "note"),
        unread=("c1#15",),
        unseen=("c1#99",),
        noted=("c1#33",),
    )

    assert serialize_citations(record) == {
        "cited": ["c1#14", "c1#33", "note", "c1#15", "c1#99"],
        "read": ["c1#14", "note"],
        "noted": ["c1#33"],
        "unread": ["c1#15"],
        "unseen": ["c1#99"],
    }


def test_receipt_filters_prose_without_rewriting_or_merging_locators() -> None:
    prose = "The fictional booking moved to Elm."
    turn = "東京 予約/Été#A#01"
    assert serialize_citations(
        Citations(
            cited=(turn, prose, "note", turn, "unknown#404"),
            read=(prose, "note", turn, turn),
            unseen=(prose, turn),
        )
    ) == {
        "cited": [turn, "note", turn, "unknown#404"],
        "read": ["note", turn],
        "noted": [],
        "unread": [],
        "unseen": [turn, "unknown#404"],
    }


def test_checked_locator_whitespace_matches_the_episode() -> None:
    cited = ["  note ", "  booking#1  ", "  unknown#7 ", " unverified prose "]
    raw = {"cited": cited, "read": cited[:2], "unseen": cited[2:]}
    receipt = serialize_citations(raw)
    assert receipt is not None
    assert receipt["read"] == ["note", "booking#1"]
    assert receipt["unseen"] == ["unknown#7"]


def test_receipt_rejects_malformed_or_disguised_locators() -> None:
    class Disguised(str):
        def __str__(self) -> str:
            return "private prose"

    invalid = [
        Disguised("booking#1"),
        "#1",
        "   #1",
        "booking#",
        "booking#1 private prose",
        "private\nbooking#1",
        "private\u202ebooking#1",
        "booking#²",
        "x" * 512 + "#1",
    ]
    assert serialize_citations({"cited": invalid, "unseen": invalid}) is None


def test_serialize_citations_strips_transcript_fields_and_non_strings() -> None:
    payload = {
        "cited": ["c1#14", {"text": "SECRET TRANSCRIPT"}, 42, None],
        "read": ["c1#14", {"excerpt": "SECRET"}],
        "noted": [],
        "unread": [],
        "unseen": [],
        "text": "TOP SECRET TURN BODY",
        "excerpt": "ASKED: secret ANSWERED: secret",
        "transcript": "do not expose",
    }

    serialized = serialize_citations(payload)

    assert serialized == {
        "cited": ["c1#14"],
        "read": ["c1#14"],
        "noted": [],
        "unread": [],
        "unseen": [],
    }
    assert "SECRET" not in str(serialized)


def test_serialize_citations_never_promotes_unclassified_or_conflicting_locators() -> (
    None
):
    # Unclassified cited locator lands in unseen, never read/noted.
    assert serialize_citations({"cited": ["c1#99"]}) == {
        "cited": ["c1#99"],
        "read": [],
        "noted": [],
        "unread": [],
        "unseen": ["c1#99"],
    }

    # Contradictory buckets fail closed toward lower-trust status, and fabricated
    # entries absent from cited are dropped.
    assert serialize_citations(
        {
            "cited": ["c1#99", "c1#15"],
            "read": ["c1#99", "c1#15", "c1#fabricated"],
            "noted": ["c1#15"],
            "unread": ["c1#15"],
            "unseen": ["c1#99"],
        }
    ) == {
        "cited": ["c1#99", "c1#15"],
        "read": [],
        "noted": [],
        "unread": ["c1#15"],
        "unseen": ["c1#99"],
    }


@pytest.mark.parametrize(
    "raw",
    [
        None,
        Citations(),
        Citations,
        {},
        {"cited": [], "read": ["c1#14"]},
        {"read": ["c1#14"]},
        {"cited": "c1#14", "read": "c1#14"},
        "c1#14",
        ["c1#14"],
        123,
        True,
    ],
)
def test_serialize_citations_returns_none_for_empty_or_invalid_inputs(
    raw: object,
) -> None:
    assert serialize_citations(raw) is None  # type: ignore[arg-type]
