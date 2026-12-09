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

    def network_selection(target: str | None) -> list[str]:
        return [
            c.database_name
            for c in registry.get_connectors_for_subject_token(
                None,
                target_db=target,
                include_managed_files=False,
            )
        ]

    try:
        registry.warm_chat_connectors()
        assert network_selection(None) == ["sales"]  # The file is still pending.
        revisions["inventory"] = (first, first)
        assert network_selection("sales") == ["sales"]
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
        assert all(call.args[0] is not published for call in check.call_args_list)
    finally:
        registry.invalidate_connectors_cache()
