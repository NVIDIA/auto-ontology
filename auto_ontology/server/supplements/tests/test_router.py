# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the pages read of the Supplements' digest."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.server.supplements import router as supplements_router
from auto_ontology.server.terms import router as terms_router


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(supplements_router.router, prefix="/api")
    app.include_router(terms_router.router, prefix="/api")
    return TestClient(app)


def test_enrichments_are_listed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    enrichment = {
        "supplement_id": "s1",
        "terms": [{"id": "t1", "name": "Seats"}],
        "column_attributes": [],
        "sql_attributes": [{"id": "q1", "name": "Paid", "term_id": "t1"}],
        "tables": [
            {"id": "tb", "name": "zones", "schema_id": "sc", "database_id": "db"}
        ],
        "columns": [],
    }
    monkeypatch.setattr(
        supplements_router.dal, "fetch_supplement_enrichments", lambda: [enrichment]
    )

    response = client.get("/api/supplements/enrichments")

    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert response.json()["data"][0]["sql_attributes"][0]["term_id"] == "t1"


def test_each_column_attribute_carries_the_notes_on_its_column(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    attrs = [
        {"id": "a1", "name": "High", "primary_column": {"id": "c1"}},
        {"id": "a2", "name": "Orphan", "primary_column": None},
    ]
    note = {
        "id": "n1",
        "supplement_id": "s1",
        "supplement_name": "Tiers",
        "text": "Paid.",
    }
    monkeypatch.setattr(
        terms_router.terms_dal,
        "fetch_column_attributes_by_term_id",
        lambda *_args, **_kwargs: attrs,
    )
    asked: list[dict] = []

    def notes(
        attribute_columns: dict[str, str | None],
    ) -> dict[str, list[dict[str, str]]]:
        asked.append(attribute_columns)
        return {"a1": [note]}

    monkeypatch.setattr(
        terms_router.supplements_dal, "fetch_supplement_notes_of_attributes", notes
    )

    response = client.get("/api/terms/t1/column-attributes")

    assert asked == [{"a1": "c1", "a2": None}]
    data = response.json()["data"]
    assert data[0]["supplement_notes"] == [
        {**note, "table_name": None, "column_name": None}
    ]
    assert data[1]["supplement_notes"] == []


def test_notes_are_read_for_a_table_or_a_column(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = {
        "id": "n1",
        "supplement_id": "s1",
        "supplement_name": "Tiers",
        "text": "Paid.",
    }
    monkeypatch.setattr(
        supplements_router.dal,
        "fetch_supplement_notes_of_table",
        lambda table_id: [note] if table_id == "tb" else [],
    )
    monkeypatch.setattr(
        supplements_router.dal,
        "fetch_supplement_notes_of_column",
        lambda column_id: [note] if column_id == "c1" else [],
    )

    by_table = client.get("/api/supplements/notes", params={"table_id": "tb"})
    by_column = client.get("/api/supplements/notes", params={"column_id": "c2"})

    assert by_table.json()["data"][0]["id"] == "n1"
    assert by_column.json() == {"data": [], "count": 0}
    assert client.get("/api/supplements/notes").status_code == 422
    assert (
        client.get(
            "/api/supplements/notes", params={"table_id": "tb", "column_id": "c1"}
        ).status_code
        == 422
    )


def test_a_note_is_removed_from_one_page_and_its_table_reembedded(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    reembedded: list[set[str]] = []
    removals: list[tuple[str, str]] = []

    def remove(note_id: str, page_id: str) -> dict[str, object] | None:
        removals.append((note_id, page_id))
        if note_id != "n1":
            return None
        if page_id != "t1":
            raise ValueError("not on that page")
        return {"table_id": "tb", "deleted": False}

    monkeypatch.setattr(supplements_router, "remove_supplement_note", remove)
    monkeypatch.setattr(supplements_router, "reembed_tables", reembedded.append)

    removed = client.delete("/api/supplements/notes/n1", params={"page_id": "t1"})
    elsewhere = client.delete("/api/supplements/notes/n1", params={"page_id": "x"})
    missing = client.delete("/api/supplements/notes/n2", params={"page_id": "t1"})
    unnamed = client.delete("/api/supplements/notes/n1")

    assert removed.json() == {"data": {"id": "n1"}}
    assert reembedded == [{"tb"}]
    assert elsewhere.status_code == 422
    assert missing.status_code == 404
    assert unnamed.status_code == 422
    assert removals == [("n1", "t1"), ("n1", "x"), ("n2", "t1")]
