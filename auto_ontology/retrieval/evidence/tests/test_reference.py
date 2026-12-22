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

from auto_ontology.retrieval.evidence import READERS, Excerpt, Reference, resolve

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
