# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import duckdb
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.registry import create_connector
from auto_ontology.server.connections import service
from auto_ontology.server.connections.router import router
from auto_ontology.server.connections.uploads import MAX_UPLOAD_BYTES


@pytest.fixture
def client(tmp_path, monkeypatch):
    (tmp_path / ".uploads").mkdir()
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    monkeypatch.setenv("DATABASE_UPLOADS_ENABLED", "true")
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        yield client


def upload(client, kind, name, data, size=None):
    return client.post(
        "/connections/uploads",
        params={
            "kind": kind,
            "filename": name,
            "size": len(data) if size is None else size,
        },
        headers={"Content-Type": "application/octet-stream"},
        content=data,
    )


@pytest.mark.parametrize("kind", ["sqlite", "duckdb"])
def test_uploaded_snapshot_can_be_tested_saved_and_replaced(
    kind, client, tmp_path, monkeypatch
):
    # Exercise the real file drivers and route handlers. Only the external
    # catalog and ingestion services are substituted.
    catalog = {}

    def store(connection, database_name):
        catalog[database_name] = json.loads(connection)

    monkeypatch.setattr(service, "insert_connection", store)
    monkeypatch.setattr(service, "is_vault_configured", lambda: False)
    monkeypatch.setattr(service, "list_connections", lambda: list(catalog.values()))
    monkeypatch.setattr(service, "_refresh_connection_caches", lambda: None)
    worker = Mock()
    monkeypatch.setattr(service, "trigger_ingest", worker)

    source = tmp_path / f"orders.{kind}"
    connect = sqlite3.connect if kind == "sqlite" else duckdb.connect
    with closing(connect(str(source))) as db:
        if kind == "sqlite":
            db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE orders (id INTEGER)")
        db.execute("INSERT INTO orders VALUES (1)")
        db.commit()

    def published():
        data = source.read_bytes()
        result = upload(client, kind, source.name, data)
        assert result.status_code == 201, result.text
        path = result.json()["file_path"]
        assert path == f".uploads/{hashlib.sha256(data).hexdigest()}/{source.name}"
        assert (tmp_path / path).read_bytes() == data
        return {"file_path": path, "type": kind}

    original = published()
    assert published() == original
    body = {"connection": original}
    assert client.post("/connections/test", json=body).json()["success"]
    assert client.post("/connections", json=body).status_code == 201
    worker.assert_called_once_with(catalog["orders"])
    assert catalog["orders"]["file_path"] == original["file_path"]

    with closing(connect(str(source))) as db:
        db.execute("INSERT INTO orders VALUES (2)")
        db.commit()
    replacement = published()
    assert replacement != original
    assert (
        client.put("/connections/orders", json={"connection": replacement}).status_code
        == 200
    )
    worker.assert_called_with(catalog["orders"])
    for stored, expected in ((original, [1]), (catalog["orders"], [1, 2])):
        with create_connector(build_connection_string(stored)) as db:
            assert (
                list(db.execute("SELECT id FROM orders ORDER BY id")["id"]) == expected
            )


@pytest.mark.parametrize(
    ("name", "data", "size", "status"),
    [
        ("empty.db", b"", 0, 422),
        ("big.db", b"x", MAX_UPLOAD_BYTES + 1, 413),
        ("short.db", b"x", 32, 422),
        ("long.db", b"xyz", 1, 422),
        ("format.db", b"wrong format", None, 422),
        ("corrupt.db", b"SQLite format 3\x00" + bytes(512), None, 422),
        ("../outside.db", b"x", None, 422),
        ("a\\b.db", b"x", None, 422),
    ],
)
def test_rejected_uploads_leave_no_files(client, tmp_path, name, data, size, status):
    assert upload(client, "sqlite", name, data, size).status_code == status
    assert list((tmp_path / ".uploads").iterdir()) == []


def test_requires_configured_storage(client, monkeypatch):
    monkeypatch.setenv("DATABASE_UPLOADS_ENABLED", "false")
    assert upload(client, "duckdb", "source.db", b"x").status_code == 503


@pytest.mark.parametrize("kind", ["sqlite", "duckdb"])
def test_keep_reuse_delete_and_cleanup(kind, client, tmp_path, monkeypatch):
    from auto_ontology.server.connections import upload_files

    source = tmp_path / "sample.data"
    connect = sqlite3.connect if kind == "sqlite" else duckdb.connect
    with closing(connect(str(source))) as db:
        db.execute("CREATE TABLE sample (id INTEGER)")
        db.commit()

    catalog = {}
    monkeypatch.setattr(
        upload_files, "list_connections_for_cleanup", lambda: list(catalog.values())
    )
    monkeypatch.setattr(service, "list_connections", lambda: list(catalog.values()))
    monkeypatch.setattr(
        service,
        "insert_connection",
        lambda *, database_name, connection: catalog.update(
            {database_name: json.loads(connection)}
        ),
    )
    monkeypatch.setattr(
        service, "clear_connection", lambda *, database_name: catalog.pop(database_name)
    )
    monkeypatch.setattr(service, "is_vault_configured", lambda: False)
    monkeypatch.setattr(service, "trigger_ingest", Mock())
    monkeypatch.setattr(service, "trigger_reset", Mock())
    monkeypatch.setattr(service, "_refresh_connection_caches", Mock())
    monkeypatch.delenv("CONNECTION_STRINGS", raising=False)

    path = upload(client, kind, source.name, source.read_bytes()).json()["file_path"]

    def cleanup():
        return client.post("/connections/uploads/cleanup", json={"file_paths": [path]})

    def listed():
        return client.get("/connections/uploads").json()

    assert [(file["kind"], file["file_path"]) for file in listed()] == [(kind, path)]
    settings = {"connection": {"type": kind, "file_path": path}}
    for _ in range(2):
        assert client.post("/connections/test", json=settings).json()["success"]
        assert client.post("/connections", json=settings).status_code == 201
        assert listed() == []
        assert cleanup().json() == {
            "removed": [],
            "already_missing": [],
            "in_use": [path],
        }
        assert client.delete("/connections/sample").status_code == 200
        assert listed()[0]["file_path"] == path

    monkeypatch.setenv("CONNECTION_STRINGS", f"{kind}+file:///{path}")
    assert cleanup().json() == {"removed": [], "already_missing": [], "in_use": [path]}
    assert not listed()
    monkeypatch.delenv("CONNECTION_STRINGS")
    assert cleanup().json() == {"removed": [path], "already_missing": [], "in_use": []}
    assert cleanup().json() == {"removed": [], "already_missing": [path], "in_use": []}
    assert listed() == []
    assert source.is_file()
    assert not (tmp_path / path).exists()


def test_batch_cleanup_preserves_unselected_and_newly_referenced_files(
    client, tmp_path, monkeypatch
):
    from auto_ontology.server.connections import upload_files

    source = tmp_path / "sample.sqlite"
    with closing(sqlite3.connect(source)) as db:
        db.execute("CREATE TABLE sample(id INTEGER)")
        db.commit()
    data = source.read_bytes()

    def publish(kind, name, contents):
        result = upload(client, kind, name, contents)
        assert result.status_code == 201
        return result.json()["file_path"]

    sqlite_path = publish("sqlite", "sample.db", data)
    unchecked = publish("sqlite", "unchecked.db", data)
    in_use = publish("sqlite", "in_use.db", data)
    source = tmp_path / "sample.duckdb"
    with closing(duckdb.connect(str(source))) as db:
        db.execute("CREATE TABLE sample(id INTEGER)")
    duckdb_path = publish("duckdb", "sample.db", source.read_bytes())

    references = set()
    monkeypatch.setattr(upload_files, "referenced_files", lambda: references)
    assert len(client.get("/connections/uploads").json()) == 4
    references.add(tmp_path / in_use)  # Attached after the user opened the list.
    missing = sqlite_path.replace("sample.db", "previously-removed.db")
    result = client.post(
        "/connections/uploads/cleanup",
        json={"file_paths": [sqlite_path, duckdb_path, in_use, missing, sqlite_path]},
    )
    assert result.status_code == 200
    assert result.json() == {
        "removed": [sqlite_path, duckdb_path],
        "already_missing": [missing],
        "in_use": [in_use],
    }
    assert not (tmp_path / sqlite_path).exists()
    assert not (tmp_path / duckdb_path).exists()
    assert (
        (tmp_path / unchecked).read_bytes() == (tmp_path / in_use).read_bytes() == data
    )
    assert [
        item["file_path"] for item in client.get("/connections/uploads").json()
    ] == [unchecked]


def test_cleanup_constrained_to_published_files(client, tmp_path, monkeypatch):
    from auto_ontology.server.connections import upload_files

    monkeypatch.setattr(upload_files, "referenced_files", set)
    outside = tmp_path / "source.db"
    outside.write_bytes(b"SQLite format 3\x00")
    digest = "a" * 64
    parent = tmp_path / ".uploads" / digest
    parent.mkdir()
    (parent / "link.db").symlink_to(outside)
    (tmp_path / ".uploads" / ("b" * 64)).symlink_to(tmp_path)
    for path in (
        "source.db",
        ".uploads/../source.db",
        ".uploads/tmp123/source.db",
        f".uploads/{digest}/../source.db",
        f".uploads/{digest}/link.db",
        f".uploads/{'b' * 64}/source.db",
    ):
        res = client.post("/connections/uploads/cleanup", json={"file_paths": [path]})
        assert res.status_code == 422, res.text
    assert outside.is_file()
    assert client.get("/connections/uploads").json() == []


def test_cleanup_keeps_file_when_references_unavailable(client, tmp_path, monkeypatch):
    from auto_ontology.server.connections import upload_files

    path = ".uploads/" + "a" * 64 + "/sample.sqlite"
    target = tmp_path / path
    target.parent.mkdir()
    target.write_bytes(b"SQLite format 3\x00")
    monkeypatch.setattr(
        upload_files,
        "list_connections_for_cleanup",
        Mock(side_effect=RuntimeError("unavailable")),
    )
    assert (
        client.post(
            "/connections/uploads/cleanup", json={"file_paths": [path]}
        ).status_code
        == 503
    )
    assert target.exists()


def test_cleanup_waits_for_concurrent_file_save(client, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from auto_ontology.server.connections import upload_files

    source = tmp_path / "race.db"
    with closing(sqlite3.connect(source)) as db:
        db.execute("CREATE TABLE item(id INTEGER)")
        db.commit()
    path = upload(client, "sqlite", source.name, source.read_bytes()).json()[
        "file_path"
    ]
    catalog = []
    inserting, release, cleaning = Event(), Event(), Event()

    def insert(*, database_name, connection):
        inserting.set()
        assert release.wait(5)
        catalog.append(json.loads(connection))

    def cleanup():
        cleaning.set()
        return upload_files.cleanup_uploads([path])

    monkeypatch.setattr(service, "list_connections", lambda: catalog)
    monkeypatch.setattr(service, "insert_connection", insert)
    monkeypatch.setattr(service, "is_vault_configured", lambda: False)
    monkeypatch.setattr(service, "_refresh_connection_caches", Mock())
    monkeypatch.setattr(service, "trigger_ingest", Mock())
    monkeypatch.setattr(upload_files, "list_connections_for_cleanup", lambda: catalog)
    with ThreadPoolExecutor(max_workers=2) as pool:
        save = pool.submit(
            service.create_connection, connection={"type": "sqlite", "file_path": path}
        )
        assert inserting.wait(5)
        remove = pool.submit(cleanup)
        try:
            assert cleaning.wait(5)
        finally:
            release.set()
        assert save.result()["database"] == "race"
        assert remove.result().in_use == [path]
        assert (tmp_path / path).is_file()
