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
    """Dropping them all for one bad record would leave the semantic pass
    reporting that no connections are configured."""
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
