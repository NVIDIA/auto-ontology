# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real API, catalog and source with in-memory credentials and no background schedulers."""

import os

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from auto_ontology.catalog.ingest import ingest_catalog
from auto_ontology.catalog.store.schemas import get_schema_tables
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.registry import create_connector, schema_filter
from auto_ontology.catalog.table_filter import from_connection
from auto_ontology.dal import connections
from auto_ontology.dal.datasources import fetch_databases
from auto_ontology.server.models import DatabaseSummary
from auto_ontology.dal.schema import catalog_database
from auto_ontology.dal.session import get_engine
from auto_ontology.server.connections import service
from auto_ontology.server.connections.router import router
from auto_ontology.server.identity import INTERNAL_USER_HEADER
from auto_ontology.server.users import postgres_dal


def test_connection_api(sandbox, catalog, monkeypatch):
    # The catalog fixture has checked this is a disposable local test DB.
    database = os.environ["HG_DATABASE"]
    engine = get_engine()
    own = catalog_database.c.name == database
    with engine.connect() as conn:
        assert conn.scalar(select(catalog_database.c.id).where(own)) is None
    sandbox.create("TABLE", "orders", "(id int)")
    sandbox.create("TABLE", "excluded", "(id int)")
    vault = {}
    events = []

    def ingest(params):
        assert schema_filter(params) == [sandbox.name]
        with create_connector(
            build_connection_string(params),
            schemas=schema_filter(params),
            table_filter=from_connection(params),
        ) as db:
            ingest_catalog(db)
            events.append(db.include_foreign_tables)

    monkeypatch.setattr(service, "is_vault_configured", lambda: True)
    monkeypatch.setattr(service, "write_secret", vault.__setitem__)
    monkeypatch.setattr(connections, "read_secret", vault.get)
    monkeypatch.setattr(service, "delete_secrets", vault.pop)
    monkeypatch.setattr(service, "trigger_ingest", ingest)
    monkeypatch.setattr(service, "trigger_reset", lambda _: None)
    monkeypatch.setattr(service, "_refresh_connection_caches", lambda: None)
    # The in-process client has no gateway or frontend user store. Keep the
    # router's admin check and give only this test caller the admin role.
    admin_id = "hologres-test-admin"
    monkeypatch.setattr(postgres_dal, "get_user_role", {admin_id: "admin"}.get)
    app = FastAPI()
    app.include_router(router)
    payload = dict(
        type="hologres",
        host=os.environ["HG_HOST"],
        port=os.environ["HG_PORT"],
        database=database,
        user=os.environ["HG_USER"],
        password=os.environ["HG_PASSWORD"],
        schema=sandbox.name,
        schemas=[sandbox.name],
        include_query_history=False,
        table_allow_regex="^orders$",
    )
    path = "/connections/" + database
    try:
        with TestClient(app, headers={INTERNAL_USER_HEADER: admin_id}) as client:
            result = client.post("/connections/test", json={"connection": payload})
            assert result.status_code == 200 and result.json()["schemas"] == [
                sandbox.name
            ]
            created = client.post("/connections", json={"connection": payload})
            assert created.status_code == 201
            row = next(r for r in fetch_databases() if r["name"] == database)
            summary = DatabaseSummary.model_validate(row)
            assert (
                summary.connector_type == "hologres" and summary.dialect == "postgres"
            )
            assert "password" not in summary.model_dump_json()
            assert "password" not in created.json()["data"]["connection"]
            assert list(get_schema_tables(database, sandbox.name).table_name) == [
                "orders"
            ]
            edit = dict(payload, password="", include_foreign_tables=True)
            edit.pop("include_query_history")
            result = client.put(path, json={"connection": edit})
            assert result.status_code == 200
            assert result.json()["data"]["connection"]["include_query_history"] is False
            assert events == [False, True]
            edit.pop("include_foreign_tables")
            test = client.post(
                "/connections/test", json={"connection": edit, "replacing": database}
            )
            assert test.status_code == 200
            assert client.put(path, json={"connection": edit}).status_code == 200
            assert events == [False, True]
            assert client.delete(path).status_code == 200 and not vault
    finally:
        with engine.begin() as conn:
            conn.execute(catalog_database.delete().where(own))
