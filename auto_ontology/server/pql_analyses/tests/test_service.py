# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import MetaData, create_engine

from auto_ontology import vdb
from auto_ontology.dal import pql_analyses, schema, session
from auto_ontology.server import flags
from auto_ontology.server.datasources.router import router
from auto_ontology.server.identity import (
    INTERNAL_AUTH_SECRET_ENV,
    build_internal_identity_headers,
)
from auto_ontology.server.pql_analyses import service


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    engine = create_engine(f"sqlite:///{tmp_path / 'pql.sqlite'}")
    try:
        table = schema.pql_analysis.to_metadata(MetaData())
        table.c.id.server_default = None  # The PostgreSQL UUID default is not needed.
        table.create(engine)
        monkeypatch.setattr(session, "get_engine", lambda: engine)
        monkeypatch.setattr(
            flags, "is_flag_enabled", lambda key: key == "kumo_prediction_enabled"
        )
        with engine.begin() as connection:
            connection.execute(
                schema.pql_analysis.insert().values(
                    id="analysis",
                    name="Original",
                    description="Original description",
                    pql="PREDICT x",
                    owner_id="owner",
                    created_by="author",
                )
            )
        app = FastAPI()
        app.include_router(router, prefix="/api")
        with TestClient(app) as test_client:
            yield test_client
    finally:
        engine.dispose()


def test_create_returns_its_own_audit_even_if_an_edit_lands_during_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_transaction = False
    stored_audit = {"owner_id": "author", "created_by": "author", "modified_by": None}

    @contextmanager
    def transaction() -> Iterator[None]:
        nonlocal in_transaction
        in_transaction = True
        try:
            yield
        finally:
            in_transaction = False

    def fetch_audit(_table: object, _analysis_id: str) -> dict:
        assert in_transaction
        return dict(stored_audit)

    def embed(_analysis_id: str) -> None:
        assert not in_transaction
        stored_audit["modified_by"] = "other-editor"

    monkeypatch.setattr(service, "write_transaction", transaction)
    monkeypatch.setattr(
        service, "find_pql_analysis_by_name", MagicMock(return_value=None)
    )
    monkeypatch.setattr(
        service, "find_pql_analysis_by_pql", MagicMock(return_value=None)
    )
    monkeypatch.setattr(service, "upsert_pql_analysis_node", MagicMock())
    monkeypatch.setattr(service, "record_created", MagicMock())
    monkeypatch.setattr(service, "fetch_audit", fetch_audit)
    monkeypatch.setattr(service, "_embed", embed)

    row = service.create_pql_analysis(
        "Name", "Description", "original", created_by="author"
    )

    assert row["pql"] == "original"
    assert row["owner_id"] == row["created_by"] == "author"
    assert row["modified_by"] is None


def test_put_does_not_recreate_an_analysis_deleted_after_the_existence_check(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def delete_before_update(pql: str, exclude_id: str | None) -> dict[str, str] | None:
        conflict = pql_analyses.find_pql_analysis_by_pql(pql, exclude_id)
        assert pql_analyses.delete_pql_analysis_node("analysis")
        return conflict

    embed = MagicMock()
    get_vdb = MagicMock()
    monkeypatch.setattr(service, "_embed", embed)
    monkeypatch.setattr(vdb, "get_semantic_vdb", get_vdb)
    monkeypatch.setattr(service, "find_pql_analysis_by_pql", delete_before_update)

    response = client.put(
        "/api/pql-analyses/analysis",
        json={"name": "Updated", "description": "", "pql": "PREDICT y"},
    )

    assert response.status_code == 404
    assert pql_analyses.get_pql_analysis_by_id("analysis") is None
    embed.assert_not_called()
    get_vdb.assert_not_called()


def test_put_preserves_creation_audit_and_only_the_first_delete_succeeds(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = MagicMock()
    embed = MagicMock()
    monkeypatch.setenv(INTERNAL_AUTH_SECRET_ENV, "pql-analyses-test-secret")
    monkeypatch.setattr(vdb, "get_semantic_vdb", lambda: index)
    monkeypatch.setattr(service, "_embed", embed)

    path = "/api/pql-analyses/analysis"
    response = client.put(
        path,
        json={"name": "Updated", "description": "", "pql": "PREDICT y"},
        headers=build_internal_identity_headers("editor"),
    )

    assert response.status_code == 200
    row = response.json()["data"]
    assert row["pql"] == "PREDICT y"
    assert row["owner_id"] == "owner"
    assert row["created_by"] == "author"
    assert row["modified_by"] == "editor"
    assert row["modified"] is not None
    embed.assert_called_once_with("analysis")
    index.delete_by_id.assert_called_once_with("analysis")
    index.reset_mock()

    assert client.delete(path).status_code == 200
    assert client.delete(path).status_code == 404
    index.delete_by_id.assert_called_once_with("analysis")
