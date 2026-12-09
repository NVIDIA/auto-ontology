# SPDX-FileCopyrightText: Copyright (c) 2026, dante01yoon.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A new term the import cannot link to any table is refused, not stored hidden."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from auto_ontology.dal import model_interchange as mi
from auto_ontology.server.model_interchange.schemas import AutoOntologyModelDocument


def _document(*terms: dict) -> AutoOntologyModelDocument:
    return AutoOntologyModelDocument.model_validate(
        {"semantic_layer": {"terms": list(terms)}}
    )


def _term(term_id: str, name: str, represents: list[str]) -> dict:
    return {"id": term_id, "name": name, "represents": represents}


@pytest.fixture
def links(monkeypatch: pytest.MonkeyPatch) -> list:
    """Run ``_import_terms`` without a database; returns the links it writes.

    Terms whose payload id starts with ``new`` are created, the rest matched.
    """
    written: list = []
    monkeypatch.setattr(mi, "store", lambda: MagicMock())
    monkeypatch.setattr(
        mi,
        "_resolve_entities_batch",
        lambda _table, nodes: {
            node_id: (f"live-{node_id}", node_id.startswith("new"))
            for node_id, _props in nodes
        },
    )
    monkeypatch.setattr(mi, "_link", lambda _table, rows: written.extend(rows))
    return written


def _import(document: AutoOntologyModelDocument) -> None:
    created = {"terms": 0}
    skipped = {"terms": 0}
    mi._import_terms(document, {"tbl-1": "live-tbl-1"}, created, skipped, None)


def test_a_new_term_with_no_tables_is_refused(links: list) -> None:
    document = _document(
        _term("new-order", "Order", ["tbl-1"]),
        _term("new-shipment", "Shipment", []),
    )

    with pytest.raises(mi.ModelImportValidationError, match="Shipment"):
        _import(document)
    assert links == []


def test_a_new_term_whose_tables_are_all_outside_the_import_is_refused(
    links: list,
) -> None:
    document = _document(_term("new-shipment", "Shipment", ["tbl-elsewhere"]))

    with pytest.raises(mi.ModelImportValidationError, match="Shipment"):
        _import(document)


def test_an_existing_term_keeps_importing_without_tables_in_the_payload(
    links: list,
) -> None:
    # It already has links in the store, which the import leaves alone.
    _import(_document(_term("old-order", "Order", [])))

    assert links == []


def test_a_new_term_with_a_table_is_linked(links: list) -> None:
    _import(_document(_term("new-order", "Order", ["tbl-1"])))

    assert links == [{"term_id": "live-new-order", "table_id": "live-tbl-1"}]
