# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whether a build verifies itself is three-state, and silent when it resolves.

``check_against_turns`` decides four passes inside one build and nothing fails when it
comes out off, so the only sign of which way it went is a log line. A caller
that meant to pin it and did not gets a different graph, discovers it hours
later from the provenance files, and cannot tell from the graph itself.

The resolution is checked here rather than through a whole build: *turns*
stubbed empty ends the function immediately afterwards, which is far enough
to see which way ``check_against_turns`` went and cheap enough to assert every case.
"""

from __future__ import annotations

import pytest

from auto_ontology.conversations.semantic import pipeline


@pytest.fixture
def consulted(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records every reading of the flag, and stops the build after it."""
    readings: list[str] = []

    def flag(key: str) -> bool:
        readings.append(key)
        return True

    monkeypatch.setattr("auto_ontology.infra.feature_flags.is_flag_enabled", flag)
    monkeypatch.setattr(pipeline, "fetch_turns", lambda *a, **k: [])
    return readings


def _build(**kwargs: object) -> None:
    with pytest.raises(ValueError, match="no turns"):
        pipeline.populate_conversation_graph(
            database_name="db", conversation_id="1", **kwargs
        )


def test_an_unpinned_build_takes_the_flag(
    consulted: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO"):
        _build()

    assert consulted == ["conversation_verify_enabled"]
    # The only sign an operator gets, so it says which way it went rather than
    # that a decision was made.
    assert "Verification is on by configuration." in caplog.text


@pytest.mark.parametrize("pinned", [True, False])
def test_a_pinned_build_ignores_the_flag(
    consulted: list[str], caplog: pytest.LogCaptureFixture, pinned: bool
) -> None:
    # Pinning is what a measured run does: the graph behind a published number
    # must not depend on a row someone toggled. False has to pin as firmly as
    # True, or the flag could only ever turn verification on.
    with caplog.at_level("INFO"):
        _build(check_against_turns=pinned)

    assert consulted == []
    assert "by configuration" not in caplog.text
