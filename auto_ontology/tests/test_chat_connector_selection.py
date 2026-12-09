# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Query a newly published Settings snapshot from a worker with a federated source."""

import hashlib
from contextlib import closing
from pathlib import Path
import sqlite3
from unittest.mock import Mock

import duckdb
import pytest

from auto_ontology.connectors import databricks_oauth, registry
from auto_ontology.dal import connections


@pytest.mark.parametrize("kind", ["duckdb", "sqlite"])
@pytest.mark.parametrize("subject_token", [None, "test-subject"])
def test_worker_discovers_published_upload_beside_federated_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subject_token: str | None,
    kind: str,
) -> None:
    sales = {
        "type": "databricks",
        "database": "sales",
        "host": "example.invalid",
        "http_path": "/sql/warehouse",
        "password": "test-credential",
        "sso_federation": True,
    }
    file = tmp_path / f"Inventory.{kind}"
    driver = duckdb.connect if kind == "duckdb" else sqlite3.connect
    with closing(driver(str(file))) as db:
        db.execute("CREATE TABLE products (id INTEGER)")
        db.execute("INSERT INTO products VALUES (1)")
        db.commit()
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    upload = Path(".uploads") / digest / file.name
    (tmp_path / upload).parent.mkdir(parents=True)
    file.rename(tmp_path / upload)

    catalog = [sales]
    revisions: dict[str, tuple[str, str | None]] = {}
    exchange = Mock(return_value="test-exchanged")
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(
        connections, "file_ingestion_revisions", lambda: dict(revisions)
    )
    monkeypatch.setattr(connections, "list_connections", lambda: list(catalog))
    monkeypatch.setattr(databricks_oauth, "exchange_subject_token", exchange)
    try:
        # A worker already serving Databricks predates the creation of this file.
        (warmed,) = registry.get_connectors()
        assert warmed.database_name == "sales"
        catalog.append(
            {
                "type": kind,
                "database": file.stem,
                "file_path": str(upload),
                "_file_revision": "saved",
            }
        )
        revisions[file.stem] = ("saved", None)
        assert (
            registry.get_connectors_for_subject_token(
                subject_token, target_db="inventory"
            )
            == []
        )

        revisions[file.stem] = ("saved", "saved")
        (published,) = registry.get_connectors_for_subject_token(
            subject_token, target_db="inventory"
        )
        assert published.file_revision == "saved"
        assert list(published.execute("SELECT id FROM products")["id"]) == [1]
        if subject_token is None:
            exchange.assert_not_called()
        else:
            exchange.assert_called_with(sales["host"], subject_token)
        exchange.reset_mock()

        # A bearer must still establish its authority before an independent
        # target can be returned in a deployment with federation enabled.
        exchange.side_effect = databricks_oauth.DatabricksOAuthError("Exchange refused")
        with pytest.raises(
            databricks_oauth.DatabricksOAuthError, match="Exchange refused"
        ):
            registry.get_connectors_for_subject_token(
                "unverified-test-subject", target_db="Inventory"
            )
        exchange.assert_called_once_with(sales["host"], "unverified-test-subject")
        exchange.side_effect = None
        exchange.reset_mock()

        for target in ("SALES", None):
            with pytest.raises(databricks_oauth.DatabricksOAuthError):
                registry.get_connectors_for_subject_token(None, target_db=target)
        (authorized,) = registry.get_connectors_for_subject_token(
            "test-subject", target_db="Sales"
        )
        with authorized:
            assert authorized is not warmed
            assert authorized.database_name == "sales"
            assert authorized._connect_kwargs["access_token"] == "test-exchanged"
        exchange.assert_called_once()

        catalog.pop()
        revisions.clear()
        assert (
            registry.get_connectors_for_subject_token(
                subject_token, target_db="inventory"
            )
            == []
        )
    finally:
        registry.invalidate_connectors_cache()


@pytest.mark.parametrize("kind", ["duckdb", "sqlite"])
def test_network_chat_and_worker_warmup_leave_snapshots_unopened(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    path = tmp_path / f"inventory.{kind}"
    driver = duckdb.connect if kind == "duckdb" else sqlite3.connect
    with closing(driver(str(path))) as writer:
        writer.execute("CREATE TABLE inventory (id INTEGER)")
        writer.commit()

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    first = f"r1:{digest}"
    second = f"r2:{digest}"
    network = {
        "type": "databricks",
        "database": "sales",
        "host": "example.invalid",
        "http_path": "/sql/warehouse",
        "password": "fixture",
    }
    snapshot = {
        "type": kind,
        "database": "inventory",
        "file_path": path.name,
        "_file_revision": first,
    }
    revisions = {"inventory": (first, None)}
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    monkeypatch.setattr(connections, "list_connections", lambda: [network, snapshot])
    monkeypatch.setattr(
        connections, "file_ingestion_revisions", lambda: revisions.copy()
    )
    create = Mock(wraps=registry.create_connector)
    monkeypatch.setattr(registry, "create_connector", create)

    def network_selection(target: str | None, *, granted: bool = False) -> list[str]:
        return [
            c.database_name
            for c in registry.get_connectors_for_subject_token(
                None,
                target_db=target,
                include_managed_files=granted,
            )
        ]

    try:
        registry.warm_chat_connectors()
        assert network_selection(None) == ["sales"]  # The file is still pending.
        assert network_selection("sales", granted=True) == ["sales"]
        revisions["inventory"] = (first, first)
        assert network_selection("sales") == ["sales"]
        assert network_selection("sales", granted=True) == ["sales"]
        for target in ("inventory", None):
            with pytest.raises(PermissionError, match="authenticated chat API"):
                network_selection(target)
        assert not any(
            call.args[0].startswith(f"{kind}+file:") for call in create.call_args_list
        )

        (published,) = registry.get_connectors_for_subject_token(
            None, target_db="inventory"
        )
        assert published.file_revision == first
        # A second Settings read can see the same revision return to pending.
        snapshot["file_ingest_pending"] = True
        assert (
            registry.get_connectors_for_subject_token(None, target_db="inventory") == []
        )
        snapshot["file_ingest_pending"] = False
        assert registry.get_connectors_for_subject_token(
            None, target_db="inventory"
        ) == [published]
        assert any(
            call.args[0].startswith(f"{kind}+file:") for call in create.call_args_list
        )

        # A changed catalog forces a refresh. The independent request must not
        # check the previously opened file, even when the registry reuses entries.
        check = Mock(wraps=registry._shared_source_changed)
        monkeypatch.setattr(registry, "_shared_source_changed", check)
        revisions["inventory"] = (second, second)
        snapshot["_file_revision"] = second
        assert network_selection("sales") == ["sales"]
        assert network_selection("sales", granted=True) == ["sales"]
        assert all(call.args[0] is not published for call in check.call_args_list)
    finally:
        registry.invalidate_connectors_cache()


def test_target_keeps_saved_network_and_file_with_distinct_catalog_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "Straße.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE items (quantity INTEGER)")
    revision = "published:" + hashlib.sha256(path.read_bytes()).hexdigest()
    network = {
        "type": "databricks",
        "database": "Strasse",
        "host": "example.invalid",
        "http_path": "/sql/warehouse",
        "password": "fixture",
    }
    snapshot = {
        "type": "sqlite",
        "database": path.stem,
        "file_path": path.name,
        "_file_revision": revision,
        "file_ingest_pending": False,
    }
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(connections, "list_connections", lambda: [snapshot, network])
    monkeypatch.setattr(
        connections,
        "file_ingestion_revisions",
        lambda: {path.stem: (revision, revision)},
    )
    try:
        sources = registry.get_connectors()
        assert {source.database_name for source in sources} == {"Strasse", "Straße"}
        assert [
            source.database_name
            for source in registry.get_connectors(
                target_db="Strasse", include_managed_files=False
            )
        ] == ["Strasse"]
        assert [
            source.database_name
            for source in registry.get_connectors_for_subject_token(
                None, target_db="Straße"
            )
        ] == ["Straße"]
        assert [
            source.database_name
            for source in registry.get_connectors_for_subject_token(
                None, target_db="Strasse"
            )
        ] == ["Strasse"]
        network["sso_federation"] = True
        monkeypatch.setattr(
            databricks_oauth, "exchange_subject_token", lambda *_: "fixture"
        )
        both = registry.get_connectors_for_subject_token("fixture")
        assert {source.database_name for source in both} == {"Strasse", "Straße"}
    finally:
        registry.invalidate_connectors_cache()


@pytest.mark.parametrize("replaced", [False, True])
@pytest.mark.parametrize("target", [None, "orders"])
def test_operator_file_rechecked_after_loading_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replaced: bool,
    target: str | None,
) -> None:
    with closing(sqlite3.connect(tmp_path / "orders.sqlite")) as db:
        db.execute("CREATE TABLE items (quantity INTEGER)")
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    monkeypatch.setenv("CONNECTION_STRINGS", "sqlite+file:///orders.sqlite")
    monkeypatch.setattr(registry, "_connectors", None)
    monkeypatch.setattr(connections, "file_ingestion_revisions", lambda: {})
    current = (
        [
            {
                "database": "orders",
                "type": "sqlite",
                "_file_revision": "new",
                "file_ingest_pending": True,
            }
        ]
        if replaced
        else []
    )
    settings = Mock(side_effect=[[], current])
    monkeypatch.setattr(connections, "list_connections", settings)
    try:
        selected = registry.get_connectors_for_subject_token(None, target_db=target)
        assert [c.database_name for c in selected] == ([] if replaced else ["orders"])
        assert settings.call_count == 2
    finally:
        registry.invalidate_connectors_cache()


def test_operator_notifications_resolve_exact_or_unique_file_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    urls = ["sqlite+file:///a/Straße.sqlite", "sqlite+file:///b/Strasse.sqlite"]
    for index, name in enumerate(("Straße", "Strasse")):
        directory = tmp_path / ("a", "b")[index]
        directory.mkdir()
        with closing(sqlite3.connect(directory / f"{name}.sqlite")) as db:
            db.execute("CREATE TABLE marker AS SELECT ? AS id", [index])
            db.commit()
    monkeypatch.setenv("FILE_CONNECTIONS_DIR", str(tmp_path))
    monkeypatch.setenv("CONNECTION_STRINGS", ",".join(urls))
    monkeypatch.setattr(connections, "list_connections", lambda: [])
    folded = registry.environment_file_revision("STRASSE")
    assert folded is None
    first, second = (
        registry.environment_file_revision(name) for name in ("Straße", "Strasse")
    )
    assert first and second and first != second
    for name, revision, expected in (("Straße", first, 0), ("Strasse", second, 1)):
        with registry.open_notified_connector(name, revision) as connector:
            assert connector is not None
            assert (
                int(connector.execute("SELECT id FROM marker").iloc[0, 0]) == expected
            )
    for name, revision in (("STRASSE", first), ("Strasse", first)):
        with registry.open_notified_connector(name, revision) as connector:
            assert connector is None
    monkeypatch.setenv("CONNECTION_STRINGS", urls[0])
    assert registry.environment_file_revision("STRASSE") == first
    with registry.open_notified_connector("STRASSE", first) as connector:
        assert connector is not None and connector.database_name == "Straße"
