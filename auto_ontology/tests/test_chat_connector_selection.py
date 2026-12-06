# SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connector resolution for an explicitly targeted, already-admitted chat ask."""

from pathlib import Path
import sqlite3
from unittest.mock import Mock

import pytest

from auto_ontology.connectors import databricks_oauth, registry
from auto_ontology.connectors.connection_string_factory import build_connection_string
from auto_ontology.dal import connections


@pytest.mark.parametrize("subject_token", [None, "test-subject"])
def test_independent_target_does_not_resolve_unrelated_federation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subject_token: str | None
) -> None:
    settings = {
        "type": "databricks",
        "database": "sales",
        "host": "example.invalid",
        "http_path": "/sql/warehouse",
        "password": "test-credential",
        "sso_federation": True,
    }
    path = tmp_path / "Inventory.sqlite"
    db = sqlite3.connect(path)
    try:
        db.execute("CREATE TABLE products (id INTEGER)")
        db.execute("INSERT INTO products VALUES (1)")
        db.commit()
    finally:
        db.close()
    exchange = Mock(return_value="test-exchanged")
    monkeypatch.setattr(databricks_oauth, "exchange_subject_token", exchange)
    monkeypatch.setattr(connections, "list_connections", lambda: [settings])
    with (
        registry.create_connector(build_connection_string(settings)) as sales,
        registry.create_connector(f"sqlite:///{path}") as inventory,
    ):
        monkeypatch.setattr(registry, "get_connectors", lambda: [sales, inventory])
        selected = registry.get_connectors_for_subject_token(
            subject_token, target_db="inventory"
        )
        assert selected == [inventory]
        assert list(selected[0].execute("SELECT id FROM products")["id"]) == [1]
        exchange.assert_not_called()
        for target in ("SALES", None):
            with pytest.raises(databricks_oauth.DatabricksOAuthError):
                registry.get_connectors_for_subject_token(None, target_db=target)
        (authorized,) = registry.get_connectors_for_subject_token(
            "test-subject", target_db="Sales"
        )
        with authorized:
            assert authorized is not sales
            assert authorized.database_name == "sales"
            assert authorized._connect_kwargs["access_token"] == "test-exchanged"
        exchange.assert_called_once()
