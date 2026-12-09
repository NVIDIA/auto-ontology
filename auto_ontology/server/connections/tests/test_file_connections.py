# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import duckdb
import hvac
import httpx
import pytest

from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.connectors import registry, vault
from auto_ontology.connectors.registry import create_connector
from auto_ontology.server.connections import service


@pytest.fixture(params=["duckdb", "sqlite"])
def file_source(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, str]:
    root = tmp_path / "sources"
    folder = root / "sales #1%"
    folder.mkdir(parents=True)
    kind = request.param
    path = folder / f"orders.{kind}"
    connect = duckdb.connect if kind == "duckdb" else sqlite3.connect
    with closing(connect(str(path))) as conn:
        conn.execute("CREATE TABLE orders (id INTEGER)")
        conn.execute("INSERT INTO orders VALUES (1)")
        conn.commit()
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(root))
    monkeypatch.setattr(service, "list_connections", lambda: [])
    return {"type": kind, "file_path": str(path.relative_to(root))}


@pytest.mark.parametrize("stem", [" orders", "orders "])
def test_file_stem_whitespace_is_rejected_before_test_or_save(
    file_source: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stem: str,
) -> None:
    root = tmp_path / "sources"
    original = root / file_source["file_path"]
    renamed = original.with_stem(stem)
    original.rename(renamed)
    settings = {**file_source, "file_path": str(renamed.relative_to(root))}
    insert = Mock()
    monkeypatch.setattr(service, "insert_connection", insert)
    for operation in (service.test_connection, service.create_connection):
        with pytest.raises(ValueError, match="leading or trailing whitespace"):
            operation(connection=settings)
    insert.assert_not_called()


def test_detached_file_does_not_join_operator_databricks_fallback(
    file_source: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.dal import connections

    network = build_connection_string(
        {
            "type": "databricks",
            "host": "example.invalid",
            "http_path": "/sql/warehouse",
            "database": "orders",
            "password": "fixture",
        }
    )
    local = tmp_path / "operator.sqlite"
    with closing(sqlite3.connect(local)) as db:
        db.execute("CREATE TABLE operator_table (id INTEGER)")
    operator = f"sqlite:///{local}"
    monkeypatch.setenv("CONNECTION_STRINGS", f"{network},{operator}")
    monkeypatch.setattr(connections, "list_connections", lambda: [])
    with (
        create_connector(build_connection_string(file_source)) as removed,
        create_connector(operator) as configured,
    ):
        removed.catalog_connection_name = removed.database_name
        removed.file_revision = "detached"
        monkeypatch.setattr(
            registry, "get_connectors", lambda **kwargs: [removed, configured]
        )
        result = registry.get_connectors_for_subject_token("fixture")
        assert [c.database_name for c in result] == ["orders", "operator"]
        assert (
            isinstance(result[0], registry.DatabricksDatabase)
            and result[1] is configured
        )
        result[0].close()


def test_file_is_withheld_when_query_cannot_recheck_settings(
    file_source: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from auto_ontology.connectors.databricks_oauth import DatabricksOAuthError
    from auto_ontology.dal import connections

    contents = (tmp_path / "sources" / file_source["file_path"]).read_bytes()
    revision = "published:" + hashlib.sha256(contents).hexdigest()
    settings = dict(file_source, database="orders", _file_revision=revision)
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(connections, "list_connections", lambda: [settings])
    monkeypatch.setattr(
        connections,
        "file_ingestion_revisions",
        lambda: {"orders": (revision, revision)},
    )
    (cached,) = registry.get_connectors(target_db="orders")
    assert cached.file_revision == revision

    def unavailable() -> list[dict]:
        raise RuntimeError("settings unavailable")

    monkeypatch.setattr(connections, "list_connections", unavailable)
    # Another replica can replace the source while its old path stays readable.
    with pytest.raises(DatabricksOAuthError, match="settings"):
        registry.get_connectors_for_subject_token(None, target_db="orders")


def test_borrowed_file_survives_cache_refresh_until_released(
    file_source: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import hashlib
    import weakref
    from auto_ontology.dal import connections

    root = tmp_path / "sources"
    original = root / file_source["file_path"]
    sibling = original.with_stem("sibling")
    sibling.write_bytes(original.read_bytes())
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    settings = [
        dict(
            file_source,
            file_path=str(path.relative_to(root)),
            database=path.stem,
            _file_revision=f"{path.stem}:{digest}",
        )
        for path in (original, sibling)
    ]
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(connections, "list_connections", lambda: settings)
    monkeypatch.setattr(
        connections,
        "file_ingestion_revisions",
        lambda: {
            item["database"]: (item["_file_revision"], item["_file_revision"])
            for item in settings
        },
    )
    first, retired = registry.get_connectors()
    old_ref = weakref.ref(retired)
    closed = []
    driver = type(retired)
    close = driver.close

    def track_close(connector: registry.SQLDatabase) -> None:
        closed.append(id(connector))
        close(connector)

    monkeypatch.setattr(driver, "close", track_close)
    settings[1]["_file_revision"] = f"next:{digest}"
    healthy, replacement = registry.get_connectors()
    assert healthy is first and replacement is not retired
    assert int(first.execute("SELECT id FROM orders").iloc[0, 0]) == 1
    assert int(retired.execute("SELECT id FROM orders").iloc[0, 0]) == 1
    retired_id = id(retired)
    del retired
    gc.collect()
    assert old_ref() is None and closed == [retired_id]
    registry.invalidate_connectors_cache()
    assert int(replacement.execute("SELECT id FROM orders").iloc[0, 0]) == 1


@pytest.mark.parametrize("managed", [False, True], ids=["legacy-url", "managed-url"])
def test_refresh_after_atomic_file_replacement(
    file_source: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    managed: bool,
) -> None:
    from auto_ontology.dal import connections

    root = tmp_path / "sources"
    path = root / file_source["file_path"]
    kind = file_source["type"]
    if not managed:
        path = path.rename(root / path.name)
    replacement = path.with_stem("replacement")
    connect = duckdb.connect if kind == "duckdb" else sqlite3.connect
    with closing(connect(str(replacement))) as db:
        db.execute("CREATE TABLE orders (id INTEGER)")
        db.execute("INSERT INTO orders VALUES (2)")
        db.commit()
    healthy = root / "healthy.sqlite"
    with closing(sqlite3.connect(healthy)) as db:
        db.execute("CREATE TABLE keep (id INTEGER)")
    url = build_connection_string(file_source) if managed else f"{kind}://{path}"
    monkeypatch.setattr(
        registry, "configured_connection_strings", lambda: [url, f"sqlite://{healthy}"]
    )
    monkeypatch.setattr(connections, "list_connections", lambda: [])
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(registry, "monotonic", lambda: 100.0)
    borrowed = registry.get_ingestion_connectors()[0]
    assert int(borrowed.execute("SELECT id FROM orders").iloc[0, 0]) == 1
    replacement.replace(path)
    refreshed = registry.get_ingestion_connectors(refresh=True)
    assert "healthy" in [c.database_name for c in refreshed]
    if kind == "duckdb":
        # DuckDB shares its in-process instance by path until the last handle closes.
        assert [c.database_name for c in refreshed] == ["healthy"]
    if managed:
        with pytest.raises(ValueError, match="changed"):
            borrowed.execute("SELECT id FROM orders")
    else:
        assert int(borrowed.execute("SELECT id FROM orders").iloc[0, 0]) == 1
    if kind == "sqlite":
        assert int(refreshed[0].execute("SELECT id FROM orders").iloc[0, 0]) == 2
    del borrowed
    monkeypatch.setattr(registry, "monotonic", lambda: 102.0)
    reopened = registry.get_ingestion_connectors()[0]
    assert reopened.database_name == "orders"
    assert int(reopened.execute("SELECT id FROM orders").iloc[0, 0]) == 2


def test_query_refresh_can_open_replaced_file_without_borrowers(
    file_source: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.dal import connections

    path = tmp_path / "sources" / file_source["file_path"]
    replacement = path.with_stem("replacement")
    replacement.write_bytes(path.read_bytes())
    connect = duckdb.connect if file_source["type"] == "duckdb" else sqlite3.connect
    with closing(connect(str(replacement))) as db:
        db.execute("UPDATE orders SET id = 2")
        db.commit()
    monkeypatch.setattr(
        registry,
        "configured_connection_strings",
        lambda: [build_connection_string(file_source)],
    )
    monkeypatch.setattr(connections, "list_connections", lambda: [])
    monkeypatch.setattr(connections, "file_ingestion_revisions", lambda: {})
    monkeypatch.setattr(registry, "_connectors", None)
    assert (
        int(registry.get_connectors()[0].execute("SELECT id FROM orders").iloc[0, 0])
        == 1
    )
    replacement.replace(path)
    assert (
        int(registry.get_connectors()[0].execute("SELECT id FROM orders").iloc[0, 0])
        == 2
    )


def test_test_save_reopen_and_edit_file(
    file_source: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    insert, ingest = Mock(), Mock()
    monkeypatch.setattr(service, "is_vault_configured", lambda: False)
    monkeypatch.setattr(service, "insert_connection", insert)
    monkeypatch.setattr(service, "_refresh_connection_caches", lambda: None)
    monkeypatch.setattr(service, "trigger_ingest", ingest)
    assert service.test_connection(file_source) == []
    insert.assert_not_called()
    stored = service.create_connection(connection=file_source)
    assert json.loads(insert.call_args.kwargs["connection"]) == stored
    assert insert.call_args.kwargs["database_name"] == "orders"
    ingest.assert_called_once_with(stored)
    with create_connector(build_connection_string(stored)) as connector:
        assert connector.database_name == stored["database"] == "orders"
        assert list(connector.execute("SELECT id FROM orders")["id"]) == [1]
        with pytest.raises((duckdb.Error, sqlite3.Error), match="(?i)read[ -]?only"):
            connector.execute("DELETE FROM orders")
    monkeypatch.setattr(service, "list_connections", lambda: [stored])
    with pytest.raises(ValueError, match="already exists"):
        service.test_connection(file_source)
    assert service.test_connection(file_source, replacing="orders") == []
    assert (
        service.test_connection(
            {"file_path": stored["file_path"], "database": "orders"}, replacing="orders"
        )
        == []
    )
    updated = service.update_connection(
        database_name="orders", connection={**file_source, "table_allow_regex": "^ord"}
    )
    assert updated["file_path"] == stored["file_path"]
    ingest.assert_called_with(updated)


def test_rejects_missing_invalid_and_out_of_scope_files(
    file_source: dict[str, str], tmp_path: Path
) -> None:
    root = tmp_path / "sources"
    (root / "invalid.db").write_text("This is not a database")
    (root / "outside").symlink_to(tmp_path)
    for path in ("../secret.db", str(tmp_path / "secret.db"), "outside/secret.db"):
        with pytest.raises(ValueError, match="relative path"):
            service.test_connection({**file_source, "file_path": path})
    with pytest.raises(ValueError, match="not found"):
        service.test_connection({**file_source, "file_path": "missing.db"})
    assert not (root / "missing.db").exists()
    with pytest.raises((duckdb.Error, sqlite3.Error, ValueError)):
        service.create_connection(connection={**file_source, "file_path": "invalid.db"})


def test_unavailable_file_does_not_hide_other_connections(
    file_source: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections",
        lambda: [{**file_source, "file_path": "removed.db"}, file_source],
    )
    monkeypatch.setattr(
        "auto_ontology.dal.connections.file_ingestion_revisions", lambda: {}
    )
    try:
        assert [c.database_name for c in registry.get_connectors()] == ["orders"]
    finally:
        registry.invalidate_connectors_cache()


def test_managed_file_retries_without_reopening_healthy_connectors(
    file_source: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 0.0
    monkeypatch.setattr(registry, "monotonic", lambda: now)
    monkeypatch.setattr(registry, "_connectors", None)
    missing = {**file_source, "file_path": "back.db"}
    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections", lambda: [missing, file_source]
    )
    monkeypatch.setattr(
        "auto_ontology.dal.connections.file_ingestion_revisions", lambda: {}
    )
    try:
        (healthy,) = registry.get_connectors()
        root = tmp_path / "sources"
        (root / "back.db").write_bytes((root / file_source["file_path"]).read_bytes())
        assert registry.get_connectors() == [healthy]
        now += 2
        recovered, cached = registry.get_connectors()
        assert recovered.database_name == "back" and cached is healthy
    finally:
        registry.invalidate_connectors_cache()


def test_strict_vault_distinguishes_login_from_absent_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vault, "is_vault_configured", lambda: True)
    monkeypatch.setattr(
        vault, "get_client", Mock(side_effect=hvac.exceptions.InvalidPath())
    )
    with pytest.raises(hvac.exceptions.InvalidPath):
        vault.read_secret("sample", strict=True)
    client = Mock()
    client.secrets.kv.v1.read_secret.side_effect = hvac.exceptions.InvalidPath(
        errors=[]
    )
    monkeypatch.setattr(vault, "get_client", lambda: client)
    assert vault.read_secret("sample", strict=True) == ""


def test_vault_catalog_retains_only_file_settings() -> None:
    settings = {
        "type": "sqlite",
        "database": "sample",
        "file_path": "sample.db",
        "table_allow_regex": "^tbl",
        "password": "unused",
    }
    assert json.loads(service._catalog_connection(settings, True)) == {
        key: value for key, value in settings.items() if key != "password"
    }


def test_failed_catalog_save_does_not_orphan_a_file_reference_in_vault(
    file_source: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, "list_connections", lambda: [])
    monkeypatch.setattr(service, "is_vault_configured", lambda: True)
    write = Mock()
    monkeypatch.setattr(service, "write_secret", write)
    monkeypatch.setattr(
        service,
        "insert_connection",
        Mock(side_effect=RuntimeError("catalog unavailable")),
    )
    with pytest.raises(RuntimeError, match="catalog unavailable"):
        service.create_connection(connection=file_source)
    write.assert_not_called()


def test_resaving_file_retries_only_unfinished_ingest(
    file_source: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = {**file_source, "database": "orders"}
    monkeypatch.setattr(service, "list_connections", lambda: [settings])
    monkeypatch.setattr(service, "is_vault_configured", lambda: False)
    monkeypatch.setattr(service, "_refresh_connection_caches", lambda: None)
    row = {"file_revision": "current", "ingested_file_revision": "previous"}
    monkeypatch.setattr(service, "insert_connection", Mock(return_value=row))
    ingest = Mock()
    monkeypatch.setattr(service, "trigger_ingest", ingest)

    service.update_connection(database_name="orders", connection=settings)
    ingest.assert_called_once_with(settings)
    row["ingested_file_revision"] = "current"
    ingest.reset_mock()
    service.update_connection(database_name="orders", connection=settings)
    ingest.assert_not_called()


def test_query_workers_admit_only_the_ready_file_revision(
    file_source: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.dal import connections

    with create_connector(build_connection_string(file_source)) as source:
        digest = source.shared_file.digest()
    v1, v2 = f"first:{digest}", f"next:{digest}"
    settings = {**file_source, "database": "orders", "_file_revision": v1}
    revisions = {"orders": (v1, None)}
    monkeypatch.setattr(connections, "list_connections", lambda: [settings])
    monkeypatch.setattr(connections, "file_ingestion_revisions", lambda: revisions)
    monkeypatch.setattr(registry, "_connectors", None)
    try:
        (first,) = registry.get_ingestion_connectors()
        assert registry.get_connectors() == []
        revisions["orders"] = (v1, v1)
        assert registry.get_connectors() == [first]
        settings["_file_revision"] = v2
        revisions["orders"] = (v2, v1)
        assert registry.get_connectors() == []
        (second,) = registry.get_ingestion_connectors()
        assert second.file_revision == v2
        revisions["orders"] = (v2, v2)
        assert registry.get_connectors() == [second]
    finally:
        registry.invalidate_connectors_cache()


def test_environment_file_cannot_replace_a_settings_revision(
    file_source: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.dal import connections

    url = build_connection_string(file_source)
    with create_connector(url) as source:
        saved = f"saved:{source.shared_file.digest()}"
    settings = {**file_source, "database": "orders", "_file_revision": saved}
    catalog = Mock(side_effect=RuntimeError("catalog unavailable"))
    revisions = Mock(return_value={"orders": (saved, None)})
    operator = Path("operator") / f"ORDERS.{file_source['type']}"
    root = tmp_path / "sources"
    (root / operator).parent.mkdir()
    (root / operator).write_bytes((root / file_source["file_path"]).read_bytes())
    operator_url = build_connection_string({**file_source, "file_path": str(operator)})
    monkeypatch.setenv("CONNECTION_STRINGS", operator_url)
    monkeypatch.setattr(connections, "list_connections", catalog)
    monkeypatch.setattr(connections, "file_ingestion_revisions", revisions)
    monkeypatch.setattr(registry, "_connectors", None)
    try:
        assert registry.get_connectors() == []
        revisions.return_value = {"orders": (saved, saved)}
        assert registry.get_connectors() == []
        revisions.side_effect = RuntimeError("revisions unavailable")
        assert registry.get_connectors() == []

        revisions.side_effect = None
        catalog.side_effect = None
        catalog.return_value = [settings]
        (published,) = registry.get_connectors()
        assert published.file_revision == saved

        catalog.return_value = []
        revisions.return_value = {}
        (operator_file,) = registry.get_connectors()
        assert operator_file.database_name == "ORDERS"
        assert operator_file.file_revision is None
    finally:
        registry.invalidate_connectors_cache()


def test_replaced_pending_file_recovers_on_another_replica(
    file_source: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.dal import connections

    with create_connector(build_connection_string(file_source)) as source:
        replacement = f"new:{source.shared_file.digest()}"
    missing = {
        **file_source,
        "file_path": "removed/" + Path(file_source["file_path"]).name,
        "_file_revision": "old",
        "database": "orders",
    }
    settings = [missing]
    revisions = {"orders": ("old", "old")}
    monkeypatch.setattr(connections, "list_connections", lambda: settings)
    monkeypatch.setattr(connections, "file_ingestion_revisions", lambda: revisions)
    monkeypatch.setattr(registry, "_connectors", None)
    try:
        assert registry.get_connectors() == []
        settings[:] = [
            {**file_source, "_file_revision": replacement, "database": "orders"}
        ]
        revisions["orders"] = (replacement, replacement)
        (ready,) = registry.get_connectors()
        assert ready.database_name == "orders" and ready.file_revision == replacement
    finally:
        registry.invalidate_connectors_cache()


def test_shared_replacement_is_withheld_until_its_bytes_are_indexed(
    file_source: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from auto_ontology.dal import connections

    url = build_connection_string(file_source)
    with create_connector(url) as original:
        src = original.shared_file
        old = "old:" + src.digest()
        replacement = tmp_path / "replacement.db"
        driver = sqlite3.connect if file_source["type"] == "sqlite" else duckdb.connect
        with closing(driver(str(replacement))) as writer:
            writer.execute("CREATE TABLE archive (name TEXT)")
            writer.commit()
        replacement.replace(src.path)
        with ThreadPoolExecutor(max_workers=1) as pool:
            with pytest.raises(ValueError, match="changed"):
                pool.submit(original.get_tables).result()
    settings = {**file_source, "database": "orders", "_file_revision": old}
    revisions = {"orders": (old, old)}
    monkeypatch.setattr(connections, "list_connections", lambda: [settings])
    monkeypatch.setattr(connections, "file_ingestion_revisions", lambda: revisions)
    monkeypatch.setattr(registry, "_connectors", None)
    try:
        assert registry.get_connectors() == []
        with create_connector(url) as current:
            new = "new:" + current.shared_file.digest()
        settings["_file_revision"] = new
        revisions["orders"] = (new, new)
        (ready,) = registry.get_connectors()
        assert "archive" in ready.get_tables()["table_name"].tolist()
    finally:
        registry.invalidate_connectors_cache()


def test_shared_sqlite_requires_a_checkpointed_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    settings = {"type": "sqlite", "file_path": "ledger.sqlite"}
    with closing(sqlite3.connect(tmp_path / "ledger.sqlite")) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE ledger (id INTEGER)")
        writer.commit()
        with pytest.raises(ValueError, match="standalone SQLite snapshot"):
            service.validate_file_connection(settings)
    assert service.validate_file_connection(settings)["database"] == "ledger"


def test_operator_alias_tracks_the_bytes_of_a_published_upload(
    file_source: dict[str, str], tmp_path: Path
) -> None:
    import hashlib

    root = tmp_path / "sources"
    target = root / file_source["file_path"]
    data = target.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    published = root / ".uploads" / digest / target.name
    published.parent.mkdir(parents=True)
    target.rename(published)
    target.symlink_to(published)
    with create_connector(build_connection_string(file_source)) as alias:
        assert alias.shared_file.digest() == digest
        assert alias.shared_file.revision_digest() == digest
    with create_connector(
        build_connection_string(
            {**file_source, "file_path": str(published.relative_to(root))}
        )
    ) as direct:
        assert direct.shared_file.revision_digest() is None


def test_broken_shared_alias_does_not_hide_a_healthy_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.dal import connections

    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    settings, revisions = [], {}
    alias = tmp_path / "alias.sqlite"
    for name in ("orders", "payments"):
        path = tmp_path / f"{name}.sqlite"
        with closing(sqlite3.connect(path)) as writer:
            writer.execute("CREATE TABLE items (id INTEGER)")
            writer.commit()
        if name == "orders":
            alias.symlink_to(path)
        source = {
            "type": "sqlite",
            "database": name,
            "file_path": alias.name if name == "orders" else path.name,
        }
        with create_connector(build_connection_string(source)) as connector:
            revision = "saved:" + connector.shared_file.digest()
        settings.append({**source, "_file_revision": revision})
        revisions[name] = (revision, revision)
    monkeypatch.setattr(connections, "list_connections", lambda: settings)
    monkeypatch.setattr(connections, "file_ingestion_revisions", lambda: revisions)
    monkeypatch.setattr(registry, "_connectors", None)
    try:
        assert {c.database_name for c in registry.get_connectors()} == {
            "orders",
            "payments",
        }
        alias.unlink()
        alias.symlink_to(alias)
        assert [c.database_name for c in registry.get_connectors()] == ["payments"]
    finally:
        registry.invalidate_connectors_cache()


def test_notified_settings_worker_opens_only_its_saved_source(
    file_source: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    source = {**file_source, "database": "orders", "_file_revision": "saved"}
    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections", lambda: [source]
    )
    factory = Mock(wraps=create_connector)
    monkeypatch.setattr(registry, "create_connector", factory)
    for name, revision in (("orders", None), ("orders", "old"), ("other", "saved")):
        with registry.open_notified_connector(name, revision) as connector:
            assert connector is None
    factory.assert_not_called()
    with registry.open_notified_connector("orders", "saved") as connector:
        assert connector.file_revision == "saved"
        assert connector.get_tables()["table_name"].tolist() == ["orders"]


def test_operator_file_notifications_follow_the_configured_url(
    file_source: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import secrets
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from auto_ontology.ingestion_service import router as routes
    from auto_ontology.server.ingestion import proxy

    app = FastAPI()
    app.include_router(routes.router)
    client = TestClient(app)
    monkeypatch.setenv("AUTH_SECRET", secrets.token_hex(32))
    monkeypatch.setattr("auto_ontology.dal.connections.list_connections", lambda: [])
    monkeypatch.setattr(routes, "current_file_revision", lambda name: None)
    monkeypatch.setattr(proxy, "current_file_revision", lambda name: None)
    url = build_connection_string(file_source)
    monkeypatch.setenv("CONNECTION_STRINGS", url)
    worker = Mock()
    monkeypatch.setattr(routes, "trigger_ingest", worker)
    headers_sent: dict[str, str] = {}

    def forward(
        url: str, *, json: dict[str, str], headers: dict[str, str], timeout: float
    ) -> httpx.Response:
        headers_sent.update(headers)
        return client.post("/ingest", json=json, headers=headers)

    monkeypatch.setattr(proxy.httpx, "post", forward)
    factory = Mock(wraps=create_connector)
    monkeypatch.setattr(registry, "create_connector", factory)
    request = {"database": "orders", "type": file_source["type"]}
    for name in ("orders", "ORDERS"):
        assert client.post("/ingest", json={"database": name}).status_code == 403
    worker.assert_not_called()
    for name in ("orders", "other"):
        with registry.open_notified_connector(name, None) as connector:
            assert connector is None
    factory.assert_not_called()

    proxy.trigger_ingest(request)
    worker.assert_called_once()
    revision = worker.call_args.kwargs["file_revision"]
    with registry.open_notified_connector("orders", revision) as connector:
        assert connector.file_revision is None
        assert connector.get_tables()["table_name"].tolist() == ["orders"]

    root = tmp_path / "sources"
    old = root / file_source["file_path"]
    new = root / old.name
    new.write_bytes(old.read_bytes())
    new_url = build_connection_string({**file_source, "file_path": new.name})
    monkeypatch.setenv("CONNECTION_STRINGS", new_url)
    worker.reset_mock()
    assert client.post("/ingest", json=request, headers=headers_sent).status_code == 403
    worker.assert_not_called()
    factory.reset_mock()
    with registry.open_notified_connector("orders", revision) as connector:
        assert connector is None
    factory.assert_not_called()
    proxy.trigger_ingest(request)
    with registry.open_notified_connector(
        "orders", worker.call_args.kwargs["file_revision"]
    ) as connector:
        assert connector.shared_file.path == new

    # Legacy SQLite notifications work even when a managed source precedes them.
    legacy = tmp_path / "legacy.sqlite"
    with closing(sqlite3.connect(legacy)) as db:
        db.execute("CREATE TABLE warehouse (id INTEGER)")
    legacy_url = "sqlite://" + str(legacy)
    monkeypatch.setenv("CONNECTION_STRINGS", new_url + "," + legacy_url)
    assert (
        client.post(
            "/ingest", json={"database": "legacy", "type": "sqlite"}
        ).status_code
        == 202
    )
    factory.reset_mock()
    with registry.open_notified_connector("legacy", None) as connector:
        assert connector.get_tables()["table_name"].tolist() == ["warehouse"]
    assert [call.args[0] for call in factory.call_args_list] == [legacy_url]
