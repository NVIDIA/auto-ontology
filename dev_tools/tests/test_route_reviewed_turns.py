# SPDX-FileCopyrightText: Copyright (c) 2026 JY-Demo
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from io import BytesIO, TextIOWrapper

import pytest

from dev_tools.route_reviewed_turns import Review, main, route

REVIEW = {
    "project": "books",
    "turn_ref": "chat1:turn2",
    "review_ref": "review4",
    "reviewer_ref": "reader1",
    "reason_ref": "reason7",
    "decision": "approved",
}
REPLAY = {"basis": "fixture", "expected": "result", "reference": "titles-v2"}
GAP = {"owner_ref": "editor1", "definition_ref": "recent-v2", "binding_ref": "year"}


@pytest.mark.parametrize(
    ("replay", "gap", "kinds"),
    [
        (None, None, []),
        (REPLAY, None, ["regression"]),
        (None, GAP, ["proposal"]),
        (REPLAY, GAP, ["regression", "proposal"]),
    ],
)
def test_independent_evidence(
    replay: dict | None, gap: dict | None, kinds: list[str]
) -> None:
    review = Review.model_validate(
        {**REVIEW, "verified_replay": replay, "confirmed_gap": gap}
    )
    candidates = route([review], "books")
    assert [item["kind"] for item in candidates] == kinds
    for item in candidates:
        assert item["review_ref"] == REVIEW["review_ref"]
        if item["kind"] == "proposal":
            assert item["certified"] is False
            assert item["confirmed_gap"] == GAP
            assert "verified_replay" not in item
        else:
            assert item["verified_replay"] == REPLAY
            assert "confirmed_gap" not in item


@pytest.mark.parametrize("decision", ["duplicate", "rejected", "unresolved"])
def test_withhold_non_approvals_and_conflicting_reviews(decision: str) -> None:
    fields = {**REVIEW, "verified_replay": REPLAY, "confirmed_gap": GAP}
    approved = Review.model_validate(fields)
    other = Review.model_validate({**fields, "decision": decision})
    assert route([other], "books") == []
    assert route([approved, other], "books") == []
    assert route([approved, approved], "books") == []


def test_scope_before_deduplication() -> None:
    abstain = {**REPLAY, "basis": "trusted_reference", "expected": "abstention"}
    local = Review.model_validate({**REVIEW, "verified_replay": abstain})
    foreign = Review.model_validate(
        {**REVIEW, "project": "other", "confirmed_gap": GAP}
    )
    assert route([foreign], "books") == []
    (candidate,) = route([foreign, local], "books")
    assert candidate["verified_replay"] == abstain


@pytest.mark.parametrize(
    ("key", "conflict"),
    [
        ("decision", '"decision": "rejected"'),
        ("project", '"project": "private"'),
        ("reference", '"reference": "private"'),
        ("owner_ref", '"owner_ref": "private"'),
        ("turn_ref", r'"turn\u005fref": "private"'),
    ],
)
def test_duplicate_json_fields_reject_the_whole_batch(
    key: str,
    conflict: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fields = {**REVIEW, "verified_replay": REPLAY, "confirmed_gap": GAP}
    valid = json.dumps({**fields, "turn_ref": "first"})
    token = f'"{key}":'
    ambiguous = json.dumps(fields).replace(token, f"{conflict}, {token}")
    batch = f"[{valid}, {ambiguous}]"
    monkeypatch.setattr(sys, "argv", ["route", "--project", "books"])
    monkeypatch.setattr(sys, "stdin", TextIOWrapper(BytesIO(batch.encode())))
    with pytest.raises(SystemExit, match="2"):
        main()
    out, err = capsys.readouterr()
    assert not out
    assert "Invalid project or review batch" in err
    assert "private" not in err


@pytest.mark.parametrize(
    "invalid",
    [
        {"decision": True},
        {"reviewer_ref": ""},
        {"reason_ref": "raw feedback here"},
        {"confirmed_gap": {"owner_ref": "editor1", "definition_ref": "recent"}},
        {"verified_replay": {**REPLAY, "basis": "thumbs_up"}},
        {"verified_replay": {**REPLAY, "sql": "private"}},
        {"transcript": "private"},
    ],
)
def test_invalid_batch_never_echoes_input_or_emits_partial_results(
    invalid: dict, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    batch = [{**REVIEW, "verified_replay": REPLAY}, {**REVIEW, **invalid}]
    monkeypatch.setattr(sys, "argv", ["route", "--project", "books"])
    monkeypatch.setattr(
        sys, "stdin", TextIOWrapper(BytesIO(json.dumps(batch).encode()))
    )
    with pytest.raises(SystemExit, match="2"):
        main()
    out, err = capsys.readouterr()
    assert not out
    assert "Invalid project or review batch" in err
    assert "private" not in err
