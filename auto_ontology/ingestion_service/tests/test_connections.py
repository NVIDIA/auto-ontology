# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Saved connections are resolved one at a time."""

from __future__ import annotations

import logging

import pytest

from auto_ontology.ingestion_service import connections


def test_one_unbuildable_saved_connection_does_not_drop_the_others(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One bad record used to empty the list for the semantic pass."""
    healthy = {
        "type": "athena",
        "region": "us-east-1",
        "database": "lake",
        "user": "AKIAEXAMPLE",
        "password": "secret",
    }
    saved = [{**healthy, "database": "broken", "password": ""}, healthy]
    monkeypatch.setattr(connections, "list_connections", lambda: saved)
    monkeypatch.delenv("CONNECTION_STRINGS", raising=False)

    with caplog.at_level(logging.ERROR):
        resolved = connections.resolve_connection_strings()

    assert resolved == ["athena://AKIAEXAMPLE:secret@us-east-1/lake"]
    assert "skipping saved connection 'broken'" in caplog.text


@pytest.mark.parametrize(
    "malformed",
    [["SECRET"], "SECRET", None, 7],
    ids=["list", "string", "null", "number"],
)
def test_a_saved_connection_that_is_not_an_object_leaves_the_store_unused(
    malformed: object,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The store is damaged: nothing in it is ingested, and nothing raises."""
    healthy = {
        "type": "postgres",
        "host": "db",
        "user": "u",
        "password": "pw",
        "database": "sales",
    }
    monkeypatch.setattr(
        connections, "list_connections", lambda: [healthy, malformed, healthy]
    )
    monkeypatch.delenv("CONNECTION_STRINGS", raising=False)

    with caplog.at_level(logging.ERROR):
        assert connections.resolve_connection_strings() == []

    # ``caplog.text`` includes the traceback.
    assert "failed to load from the store" in caplog.text
    assert f"stored as {type(malformed).__name__}, not as an object" in caplog.text
    assert "SECRET" not in caplog.text
