# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent skills name operations, permissions, tools, variables, and files
that exist, so an agent following them reaches the product it was told about."""

from __future__ import annotations

from dev_tools import check_skill_claims
from dev_tools.check_skill_claims import check_all, claim_counts


def test_every_skill_claim_matches_the_code() -> None:
    findings = check_all()
    assert not findings, "\n".join(str(f) for f in findings)


def test_the_claims_check_actually_evaluates_claims() -> None:
    """A floor under the check (#702): no findings means nothing if the
    checker scanned no files, or a rule stopped matching what skills write."""
    counts = claim_counts()
    assert counts["skill_files"] > 0
    for kind in (
        "operation",
        "permission",
        "mcp-tool",
        "env-var",
        "path",
        "link",
        "table-row",
    ):
        assert counts[kind] > 0, f"the {kind} rule evaluated no claims"


def test_claim_counts_report_zero_when_there_is_nothing_to_check(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(check_skill_claims, "SKILLS", tmp_path / "gone")
    counts = claim_counts()
    assert counts["skill_files"] == 0
    assert all(count == 0 for kind, count in counts.items() if kind != "skill_files")
