# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which database unscoped SqlAttribute validation is scoped to."""

from types import SimpleNamespace

import pytest

from auto_ontology.server.sql_attributes import service


def _patch(monkeypatch: pytest.MonkeyPatch, names: list[str], rejected: int) -> None:
    connectors = [SimpleNamespace(database_name=name) for name in names]
    monkeypatch.setattr(
        service,
        "get_connectors_and_rejected_count",
        lambda: (connectors, rejected),
        raising=False,
    )
    monkeypatch.setattr(service, "get_connectors", lambda: connectors)


def test_single_configured_connector_scopes_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch(monkeypatch, ["only"], rejected=0)
    assert service._resolve_database_name(None) == "only"


def test_single_survivor_with_a_rejected_sibling_validates_full_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One live connector is not a configured singleton when another was rejected.

    Scoping to the survivor would refuse SQL written for the rejected
    database and, where table names collide, persist catalog links and
    embeddings under the wrong database. The contract is full-catalog
    validation whenever more than one connection is configured.
    """
    _patch(monkeypatch, ["survivor"], rejected=1)
    assert service._resolve_database_name(None) is None


def test_explicit_name_still_resolves_with_a_rejected_sibling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch(monkeypatch, ["survivor"], rejected=1)
    assert service._resolve_database_name("survivor") == "survivor"
    with pytest.raises(ValueError, match="not found among loaded connectors"):
        service._resolve_database_name("rejected-db")
