# SPDX-FileCopyrightText: Copyright (c) 2026 JY-Demo
# SPDX-License-Identifier: Apache-2.0

"""Route references from a manually reviewed JSON batch. See dev_tools/README.md."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

Ref = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class VerifiedReplay(_Record):
    basis: Literal["fixture", "trusted_reference"]
    expected: Literal["result", "abstention"]
    reference: Ref


class ConfirmedGap(_Record):
    owner_ref: Ref
    definition_ref: Ref
    binding_ref: Ref


class Review(_Record):
    project: Ref
    turn_ref: Ref
    review_ref: Ref
    reviewer_ref: Ref
    reason_ref: Ref
    decision: Literal["approved", "duplicate", "unresolved", "rejected"]
    verified_replay: VerifiedReplay | None = None
    confirmed_gap: ConfirmedGap | None = None


def route(reviews: list[Review], project: str) -> list[dict[str, object]]:
    """Withhold every repeated turn in scope, even if one review approved it."""
    scoped = [review for review in reviews if review.project == project]
    counts = Counter(review.turn_ref for review in scoped)
    candidates: list[dict[str, object]] = []
    for review in scoped:
        if review.decision != "approved" or counts[review.turn_ref] != 1:
            continue
        provenance = review.model_dump(
            include={"project", "turn_ref", "review_ref", "reviewer_ref", "reason_ref"}
        )
        if review.verified_replay:
            candidates.append(
                {
                    **provenance,
                    "kind": "regression",
                    "verified_replay": review.verified_replay.model_dump(),
                }
            )
        if review.confirmed_gap:
            candidates.append(
                {
                    **provenance,
                    "kind": "proposal",
                    "certified": False,
                    "confirmed_gap": review.confirmed_gap.model_dump(),
                }
            )
    return candidates


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous reviews before a JSON decoder can pick the last decision."""
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Repeated JSON field")
    return fields


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, help="Only route this project")
    args = parser.parse_args()
    try:
        project = TypeAdapter(Ref).validate_python(args.project)
        batch = json.loads(
            sys.stdin.buffer.read().decode(), object_pairs_hook=_unique_fields
        )
        reviews = TypeAdapter(list[Review]).validate_python(batch)
    except (ValueError, RecursionError):
        # Pydantic's error details can include unapproved input values.
        parser.error("Invalid project or review batch. See dev_tools/README.md.")
    print(json.dumps(route(reviews, project), indent=2))


if __name__ == "__main__":
    main()
