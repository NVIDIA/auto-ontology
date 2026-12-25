# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The document worker runs as long as the service does, and never holds up its exit.

Every scheduler is replaced: what each does has tests of its own.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from auto_ontology.ingestion_service import __main__ as mod


@pytest.fixture
def documents(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The document scheduler of a service that needs no database to start."""
    for name in (
        "AppChatMemoryScheduler",
        "ConversationGraphScheduler",
        "DataScheduler",
        "DocumentScheduler",
        "SemanticScheduler",
    ):
        scheduler = MagicMock(stop=AsyncMock())
        monkeypatch.setattr(mod, name, MagicMock(return_value=scheduler))
    for name in ("require_current_schema", "require_gateway_secret", "dispose_engine"):
        monkeypatch.setattr(mod, name, MagicMock())
    monkeypatch.setattr(mod, "is_flag_enabled", lambda _flag: False)
    # Put back afterwards: the app, and what the lifespan leaves on it, is shared.
    monkeypatch.setattr(mod.app, "state", type(mod.app.state)())
    return mod.DocumentScheduler.return_value


def test_the_document_worker_starts_and_stops_with_the_service(
    documents: MagicMock,
) -> None:
    with TestClient(mod.app):
        assert mod.app.state.document_scheduler is documents
        documents.start.assert_called_once_with()
        documents.stop.assert_not_awaited()

    documents.stop.assert_awaited_once_with()


@pytest.mark.parametrize(
    ("builds", "processing", "leaves"),
    [(0, False, False), (0, True, True), (1, False, True)],
)
def test_the_service_exits_without_waiting_for_work_in_flight(
    documents: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    builds: int,
    processing: bool,
    leaves: bool,
) -> None:
    leave = MagicMock()
    monkeypatch.setattr(mod.uvicorn, "run", MagicMock())
    monkeypatch.setattr(mod, "os", SimpleNamespace(environ={}, _exit=leave))
    monkeypatch.setattr(mod.logging, "shutdown", MagicMock())
    monkeypatch.setattr(mod.logging, "basicConfig", MagicMock())
    mod.app.state.conversation_graph_scheduler = SimpleNamespace(builds_running=builds)
    mod.app.state.document_scheduler = SimpleNamespace(processing=processing)

    mod.main()

    assert leave.called is leaves
