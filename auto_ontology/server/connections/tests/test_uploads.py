# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import hmac
import secrets
from time import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import jwt
import json
import sqlite3
from contextlib import closing, nullcontext
from unittest.mock import Mock
from urllib.parse import quote

import duckdb
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors.registry import create_connector
from auto_ontology.server.connections import service, upload_files, uploads
from auto_ontology.server.connections.router import router
from auto_ontology.server.connections.uploads import MAX_UPLOAD_BYTES


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    (tmp_path / ".uploads").mkdir()
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    monkeypatch.setenv("DATABASE_UPLOADS_ENABLED", "true")
    app = FastAPI()
    app.include_router(router)
    secret = secrets.token_hex(32)
    monkeypatch.setenv("AUTH_SECRET", secret)

    def grant(request: httpx.Request) -> None:
        now = int(time())
        request.headers["x-auto-ontology-upload-grant"] = jwt.encode(
            {
                "iss": "auto-ontology-frontend",
                "aud": f"{request.method} {request.url.path}",
                "sub": "fixture",
                "iat": now,
                "exp": now + 60,
            },
            hmac.digest(
                secret.encode(), b"auto-ontology:connection-uploads:v1", "sha256"
            ),
            algorithm="HS256",
        )

    with TestClient(app) as client:
        client.event_hooks["request"].append(grant)
        yield client


def upload(
    client: TestClient, kind: str, name: str, data: bytes, size: int | None = None
) -> httpx.Response:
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
    kind: str, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise the real file drivers and route handlers. Only the external
    # catalog and ingestion services are substituted.
    catalog = {}

    def store(connection: str, database_name: str, **kwargs: Any) -> dict[str, Any]:
        catalog[database_name] = json.loads(connection)
        return {"file_revision": "new", "ingested_file_revision": None}

    monkeypatch.setattr(service, "insert_connection", store)
    monkeypatch.setattr(service, "is_vault_configured", lambda: False)
    monkeypatch.setattr(service, "list_connections", lambda: list(catalog.values()))
    monkeypatch.setattr(service, "_refresh_connection_caches", lambda: None)
    worker = Mock()
    monkeypatch.setattr(service, "trigger_ingest", worker)

    name = "orders?1" if kind == "sqlite" else "orders#1"
    source = tmp_path / f"{name}.{kind}"
    connect = sqlite3.connect if kind == "sqlite" else duckdb.connect
    with closing(connect(str(source))) as db:
        if kind == "sqlite":
            db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE orders (id INTEGER)")
        db.execute("INSERT INTO orders VALUES (1)")
        db.commit()

    def published() -> dict[str, str]:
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
    worker.assert_called_once_with(catalog[name])
    assert catalog[name]["file_path"] == original["file_path"]

    with closing(connect(str(source))) as db:
        db.execute("INSERT INTO orders VALUES (2)")
        db.commit()
    replacement = published()
    assert replacement != original
    assert (
        client.put(
            f"/connections/{quote(name, safe='')}", json={"connection": replacement}
        ).status_code
        == 200
    )
    worker.assert_called_with(catalog[name])
    for stored, expected in ((original, [1]), (catalog[name], [1, 2])):
        with create_connector(build_connection_string(stored)) as db:
            assert (
                list(db.execute("SELECT id FROM orders ORDER BY id")["id"]) == expected
            )


def test_duckdb_driver_path_error_suggests_renaming_the_upload(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        uploads,
        "DuckDBDatabase",
        Mock(side_effect=duckdb.PermissionException("Cannot open DuckDB journal path")),
    )
    source = tmp_path / "fixture.duckdb"
    with closing(duckdb.connect(str(source))) as db:
        db.execute("CREATE TABLE orders (id INTEGER)")
    result = upload(client, "duckdb", "orders?1.duckdb", source.read_bytes())
    assert result.status_code == 422
    assert "Rename the DuckDB file" in result.json()["detail"]
    assert {p.name for p in (tmp_path / ".uploads").iterdir()} <= {".lifecycle.lock"}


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
def test_rejected_uploads_leave_no_files(
    client: TestClient, tmp_path: Path, name: str, data: bytes, size: int, status: int
) -> None:
    assert upload(client, "sqlite", name, data, size).status_code == status
    assert {p.name for p in (tmp_path / ".uploads").iterdir()} <= {".lifecycle.lock"}


def test_requires_configured_storage(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATABASE_UPLOADS_ENABLED", "false")
    assert upload(client, "duckdb", "source.db", b"x").status_code == 503


@pytest.mark.parametrize("kind", ["sqlite", "duckdb"])
def test_keep_reuse_delete_and_cleanup(
    kind: str, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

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
        lambda *, database_name, connection, **kwargs: catalog.update(
            {database_name: json.loads(connection)}
        ),
    )
    monkeypatch.setattr(
        service,
        "clear_connection",
        lambda *, database_name, **kwargs: catalog.pop(database_name),
    )
    monkeypatch.setattr(
        service,
        "connection_for_removal",
        lambda name, **kwargs: nullcontext(catalog.get(name)),
    )
    monkeypatch.setattr(service, "is_vault_configured", lambda: False)
    monkeypatch.setattr(service, "trigger_ingest", Mock())
    monkeypatch.setattr(service, "trigger_reset", Mock())
    monkeypatch.setattr(service, "_refresh_connection_caches", Mock())
    monkeypatch.delenv("CONNECTION_STRINGS", raising=False)

    path = upload(client, kind, source.name, source.read_bytes()).json()["file_path"]

    def cleanup() -> httpx.Response:
        return client.post("/connections/uploads/cleanup", json={"file_paths": [path]})

    def listed() -> list[dict[str, Any]]:
        return client.get("/connections/uploads").json()

    assert [(file["kind"], file["file_path"]) for file in listed()] == [(kind, path)]
    settings = {"connection": {"type": kind, "file_path": path}}
    for _ in range(2):
        assert client.post("/connections/test", json=settings).json()["success"]
        assert client.post("/connections", json=settings).status_code == 201
        toggle = client.patch(
            "/connections/sample/sso-federation", json={"enabled": True}
        )
        assert toggle.status_code == 422
        assert "sso_federation" not in catalog["sample"]
        assert listed() == []
        assert cleanup().json() == {
            "removed": [],
            "already_missing": [],
            "in_use": [path],
            "failed": [],
        }
        assert client.delete("/connections/sample").status_code == 200
        assert listed()[0]["file_path"] == path

    monkeypatch.setenv("CONNECTION_STRINGS", f"{kind}+file:///{path}")
    assert cleanup().json() == {
        "removed": [],
        "already_missing": [],
        "in_use": [path],
        "failed": [],
    }
    assert not listed()
    monkeypatch.delenv("CONNECTION_STRINGS")
    assert cleanup().json() == {
        "removed": [path],
        "already_missing": [],
        "in_use": [],
        "failed": [],
    }
    assert cleanup().json() == {
        "removed": [],
        "already_missing": [path],
        "in_use": [],
        "failed": [],
    }
    assert listed() == []
    assert source.is_file()
    assert not (tmp_path / path).exists()


def test_batch_cleanup_preserves_unselected_and_newly_referenced_files(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    source = tmp_path / "sample.sqlite"
    with closing(sqlite3.connect(source)) as db:
        db.execute("CREATE TABLE sample(id INTEGER)")
        db.commit()
    data = source.read_bytes()

    def publish(kind: str, name: str, contents: bytes) -> str:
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
        "failed": [],
    }
    assert not (tmp_path / sqlite_path).exists()
    assert not (tmp_path / duckdb_path).exists()
    assert (
        (tmp_path / unchecked).read_bytes() == (tmp_path / in_use).read_bytes() == data
    )
    assert [
        item["file_path"] for item in client.get("/connections/uploads").json()
    ] == [unchecked]


def test_settings_only_accepts_published_uploads(
    tmp_path: Path, client: TestClient
) -> None:
    source = tmp_path / "inventory.sqlite"
    with closing(sqlite3.connect(source)) as db:
        db.execute("CREATE TABLE inventory (id INTEGER)")
        db.commit()
    with upload_files.stage_upload(
        tmp_path / ".uploads", source.stat().st_size
    ) as stage:
        temporary = stage / source.name
        temporary.write_bytes(source.read_bytes())
        with pytest.raises(ValueError, match="published database upload"):
            service.validate_file_connection(
                {"type": "sqlite", "file_path": str(temporary.relative_to(tmp_path))}
            )
    result = upload(client, "sqlite", source.name, source.read_bytes())
    assert result.status_code == 201
    assert (
        service.validate_file_connection(
            {"type": "sqlite", "file_path": result.json()["file_path"]}
        )["database"]
        == "inventory"
    )


def test_cleanup_constrained_to_published_files(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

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


def test_cleanup_keeps_file_when_references_unavailable(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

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


@pytest.mark.parametrize(
    ("uploads_enabled", "use_alias"), [(True, False), (False, False), (True, True)]
)
def test_cleanup_waits_for_concurrent_file_save(
    uploads_enabled: bool,
    use_alias: bool,
    client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    source = tmp_path / "race.db"
    with closing(sqlite3.connect(source)) as db:
        db.execute("CREATE TABLE item(id INTEGER)")
        db.commit()
    path = upload(client, "sqlite", source.name, source.read_bytes()).json()[
        "file_path"
    ]
    monkeypatch.setenv("DATABASE_UPLOADS_ENABLED", str(uploads_enabled))
    reference = path
    if use_alias:
        alias = tmp_path / "operator.db"
        alias.symlink_to(source)
        reference = alias.name
        validate = service._validated_file

        def retarget_then_validate(settings: dict[str, Any]) -> tuple:
            # Simulate an operator switching the alias after lock selection.
            alias.unlink()
            alias.symlink_to(tmp_path / path)
            return validate(settings)

        monkeypatch.setattr(service, "_validated_file", retarget_then_validate)
    catalog = []
    inserting, release, cleaning = Event(), Event(), Event()

    def insert(*, database_name: str, connection: str, **kwargs: Any) -> None:
        inserting.set()
        assert release.wait(5)
        catalog.append(json.loads(connection))

    flock = upload_files.fcntl.flock

    def probe_lock(fd: int, operation: int) -> None:
        if inserting.is_set() and operation == upload_files.fcntl.LOCK_EX:
            # Prove the writer actually holds the volume lock before waiting on it.
            with pytest.raises(BlockingIOError):
                flock(fd, operation | upload_files.fcntl.LOCK_NB)
            cleaning.set()
        flock(fd, operation)

    monkeypatch.setattr(upload_files.fcntl, "flock", probe_lock)

    monkeypatch.setattr(service, "list_connections", lambda: catalog)
    monkeypatch.setattr(service, "insert_connection", insert)
    monkeypatch.setattr(service, "is_vault_configured", lambda: False)
    monkeypatch.setattr(service, "_refresh_connection_caches", Mock())
    monkeypatch.setattr(service, "trigger_ingest", Mock())
    monkeypatch.setattr(upload_files, "list_connections_for_cleanup", lambda: catalog)
    with ThreadPoolExecutor(max_workers=2) as pool:
        save = pool.submit(
            service.create_connection,
            connection={"type": "sqlite", "file_path": reference},
        )
        assert inserting.wait(5)
        remove = pool.submit(upload_files.cleanup_uploads, [path])
        try:
            assert cleaning.wait(5)
            assert not remove.done()
        finally:
            release.set()
        assert save.result()["database"] == "race"
        assert remove.result().in_use == [path]
        assert (tmp_path / path).is_file()


def test_snapshot_routes_require_a_manager_grant(client: TestClient) -> None:
    client.event_hooks["request"].clear()
    assert client.get("/connections/uploads").status_code == 403
    assert client.get("/connections/orders/removal-status").status_code == 403
    for kind in ("duckdb", "sqlite"):
        body = {"connection": {"type": kind, "file_path": "orders.db"}}
        assert client.post("/connections/test", json=body).status_code == 403
        assert client.post("/connections", json=body).status_code == 403
        assert client.put("/connections/orders", json=body).status_code == 403
    inherited = {"connection": {"file_path": "orders.db"}}
    assert client.put("/connections/orders", json=inherited).status_code == 403


@pytest.mark.parametrize(
    "state, status, pending",
    [
        ("absent", 200, False),
        ("detached", 200, False),
        ("credential_cleanup_pending", 200, True),
        ("present", 409, None),
    ],
)
def test_checking_removal_never_deletes_a_replacement(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
    status: int,
    pending: bool | None,
) -> None:
    query = Mock(return_value=state)
    remove = Mock()
    monkeypatch.setattr(
        "auto_ontology.server.connections.router.connection_removal_state", query
    )
    monkeypatch.setattr(service, "delete_connection", remove)
    response = client.get("/connections/orders/removal-status")
    assert response.status_code == status
    if pending is not None:
        assert response.json()["data"]["credential_cleanup_pending"] is pending
    query.assert_called_once_with("orders")
    remove.assert_not_called()


def test_partial_cleanup_returns_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    monkeypatch.setattr(upload_files, "referenced_files", set)
    directory = tmp_path / ".uploads" / ("a" * 64)
    directory.mkdir(parents=True)
    good, busy = directory / "first.db", directory / "second.db"
    for path in (good, busy):
        path.write_bytes(b"SQLite format 3\x00")
    unlink = Path.unlink

    def unlink_if_available(path: Path, *, missing_ok: bool = False) -> None:
        if path == busy:
            raise PermissionError("file busy")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink_if_available)
    paths = [p.relative_to(tmp_path).as_posix() for p in (good, busy)]
    result = upload_files.cleanup_uploads(paths)
    assert result.removed == paths[:1]
    assert result.failed == paths[1:]
    assert busy.exists()


def test_shared_budget_counts_reservations_and_reclaims_abandoned_stages(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uploads = tmp_path / ".uploads"
    abandoned = uploads / ".incoming-500-abcd0123"
    abandoned.mkdir()
    (abandoned / "partial.db").write_bytes(b"partial")
    retained = uploads / ("e" * 64)
    retained.mkdir()
    (retained / "saved.db").write_bytes(bytes(10))
    monkeypatch.setenv("DATABASE_UPLOADS_MAX_BYTES", "100")
    with upload_files.stage_upload(uploads, 80) as current:
        assert not abandoned.exists()
        assert upload(client, "sqlite", "next.db", bytes(11)).status_code == 507
        assert current.is_dir()
        with upload_files.stage_upload(uploads, 10):
            assert current.is_dir()
    with upload_files.stage_upload(uploads, 90):
        assert not current.exists()


@pytest.mark.parametrize(
    ("method", "path", "handler"),
    [
        ("post", "/connections", "create_connection"),
        ("put", "/connections/orders", "update_connection"),
    ],
)
def test_busy_file_save_reports_a_retryable_conflict(
    client, monkeypatch, method, path, handler
):
    from auto_ontology.infra.connection_work import ConnectionWorkBusy

    monkeypatch.setattr(
        service, handler, Mock(side_effect=ConnectionWorkBusy("Please retry the save."))
    )
    response = getattr(client, method)(
        path,
        json={
            "connection": {
                "type": "sqlite",
                "database": "orders",
                "file_path": "orders.sqlite",
            }
        },
    )
    assert response.status_code == 409
    assert "retry" in response.json()["detail"]


def test_managed_removal_checks_permission_before_detaching(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi import HTTPException
    import importlib

    handlers = importlib.import_module("auto_ontology.server.connections.router")
    row = {"type": "sqlite", "database": "orders", "file_path": "orders.sqlite"}
    monkeypatch.setattr(
        service, "connection_for_removal", lambda name, **kwargs: nullcontext(row)
    )
    clear, reset = Mock(), Mock()
    monkeypatch.setattr(service, "clear_connection", clear)
    monkeypatch.setattr(service, "trigger_reset", reset)
    grant = Mock(side_effect=HTTPException(403, "Management grant required"))
    monkeypatch.setattr(handlers, "require_file_grant", grant)
    assert client.delete("/connections/orders").status_code == 403
    grant.assert_called_once()
    clear.assert_not_called()
    reset.assert_not_called()


@pytest.mark.parametrize(
    "vault, require_status_access, signing, expected",
    [
        (True, True, "missing", 503),
        (True, True, "mismatch", 403),
        (True, True, "valid", 200),
        (True, False, "missing", 200),
        (False, True, "missing", 503),
        (False, True, "mismatch", 403),
        (False, True, "valid", 200),
        (False, False, "missing", 200),
    ],
)
def test_recoverable_network_removal_verifies_status_access_before_detaching(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    vault: bool,
    require_status_access: bool,
    signing: str,
    expected: int,
) -> None:
    row = {"type": "postgresql", "database": "warehouse"}
    clear, finish = Mock(), Mock()
    resolve = Mock(return_value=nullcontext(row))
    monkeypatch.setattr(service, "connection_for_removal", resolve)
    monkeypatch.setattr(service, "clear_connection", clear)
    monkeypatch.setattr(service, "is_vault_configured", lambda: vault)
    monkeypatch.setattr(service, "finish_pending_vault_delete", finish)
    monkeypatch.setattr(service, "_refresh_connection_caches", Mock())
    monkeypatch.setattr(service, "trigger_reset", Mock())
    if signing != "valid":
        monkeypatch.setenv(
            "AUTH_SECRET", "" if signing == "missing" else secrets.token_hex(32)
        )

    response = client.delete(
        "/connections/warehouse",
        params={"require_status_access": require_status_access},
    )
    assert response.status_code == expected
    if expected == 200:
        clear.assert_called_once_with(
            database_name="warehouse", delete_vault_secret=vault
        )
        assert finish.call_count == int(vault)
    else:
        resolve.assert_not_called()
        clear.assert_not_called()
        finish.assert_not_called()


def test_file_listing_uses_the_frontend_read_grant(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import auto_ontology.server.connections.router as handlers

    network = {"type": "postgresql", "database": "warehouse"}
    file = {
        "type": "sqlite",
        "database": "orders",
        "file_path": "orders.sqlite",
        "file_ingest_pending": True,
    }
    monkeypatch.setattr(handlers, "_list_connections", lambda **_: [network, file])
    authorized = client.get("/connections").json()
    assert authorized["count"] == 2 and authorized["data"][1]["connection"] == file
    client.event_hooks["request"].clear()
    direct = client.get("/connections").json()
    assert direct == {
        "count": 1,
        "data": [{"database_name": "warehouse", "connection": network}],
    }


def test_opening_a_published_snapshot_verifies_its_bytes(
    client: TestClient, tmp_path: Path
) -> None:
    source = tmp_path / "ledger.sqlite"
    with closing(sqlite3.connect(source)) as writer:
        writer.execute("CREATE TABLE ledger (id INTEGER)")
        writer.commit()
    saved = upload(client, "sqlite", source.name, source.read_bytes()).json()
    settings = {"type": "sqlite", "file_path": saved["file_path"]}
    assert service.validate_file_connection(settings)["database"] == "ledger"
    with closing(sqlite3.connect(source)) as writer:
        writer.execute("INSERT INTO ledger VALUES (1)")
        writer.commit()
    (tmp_path / saved["file_path"]).write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="published version"):
        service.validate_file_connection(settings)
