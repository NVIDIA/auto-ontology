# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dual-role column regressions using only synthetic, in-memory data."""

from collections.abc import Iterator
from typing import Any
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import Connection, create_engine, select

from auto_ontology.dal import attributes, datasources
from auto_ontology.dal import schema as s
from auto_ontology.dal.sql_fragments import column_description_expr
from auto_ontology.retrieval.text_to_sql.react import catalog
from auto_ontology.semantic import semantic_fk as fk


def _zone_key(table: str, column: str, attribute_id: str) -> dict[str, Any]:
    return {
        "attribute_id": attribute_id,
        "column_id": f"{table}.{column}",
        "column_name": column,
        "data_type": "VARCHAR",
        "distinct_values": None,
        "table_id": table,
        "table_name": table,
        "schema_name": None,
    }


@pytest.fixture
def dual_role_column() -> Iterator[Connection]:
    with create_engine("sqlite://").begin() as db:
        db.connection.create_function("concat_ws", -1, lambda sep, *xs: sep.join(xs))
        db.connection.executescript("""
            CREATE TABLE catalog_database (id, name);
            CREATE TABLE catalog_schema (id, name, database_id);
            CREATE TABLE catalog_table (id, name, schema_id, description);
            CREATE TABLE catalog_column (id, name, table_id, description);
            CREATE TABLE column_attribute (id, name, description);
            CREATE TABLE column__has_attribute (column_id, attribute_id);
            CREATE TABLE column__semantic_fk (column_id, attribute_id, use_in_join_paths, method);
            CREATE TABLE column__foreign_key (source_column_id, target_column_id);
            INSERT INTO catalog_database VALUES ('d', 'warehouse');
            INSERT INTO catalog_schema VALUES ('s', 'main', 'd');
            INSERT INTO catalog_table VALUES ('v', 'sessions', 's', NULL), ('z', 'zones', 's', NULL);
            INSERT INTO catalog_column VALUES ('src', 'ZoneName', 'v', NULL), ('dst', 'ZoneName', 'z', NULL);
            INSERT INTO column_attribute VALUES ('own', 'Session zone', 'Zone at login'), ('key', 'Zone', 'Canonical zone');
            INSERT INTO column__has_attribute VALUES ('src', 'own'), ('dst', 'key');
            INSERT INTO column__semantic_fk VALUES ('src', 'key', 0, 'value_confirmed');
        """)
        store = MagicMock()
        store.query_read.side_effect = lambda stmt: db.execute(stmt).mappings().all()
        store.query_write.side_effect = db.execute
        with (
            patch.object(attributes, "store", return_value=store),
            patch.object(attributes, "write_transaction", nullcontext),
        ):
            yield db


def test_glossary_keeps_primary_and_referenced_columns_distinct(
    dual_role_column: Connection,
) -> None:
    roles = attributes.fetch_column_attribute_columns_map(["own", "key"])
    assert roles["own"]["primary_column"]["id"] == "src"
    assert roles["own"]["referenced_columns"] == []
    assert roles["key"]["primary_column"]["id"] == "dst"
    assert roles["key"]["referenced_columns"] == [roles["own"]["primary_column"]]


def test_join_default_targets_only_the_referenced_owner(
    dual_role_column: Connection,
) -> None:
    with patch.object(fk, "get_llm_client") as client:
        assert fk.select_semantic_fk_join_defaults("warehouse") == 1
        client.assert_not_called()
    (edge,) = attributes.fetch_semantic_fk_join_groups("warehouse")
    assert edge["source_column_id"] == "src"
    assert edge["target_attribute_id"] == "key"
    assert edge["target_column_id"] == "dst"
    assert edge["use_in_join_paths"] is True


def test_retrieval_shows_own_description_and_foreign_reference(
    dual_role_column: Connection,
) -> None:
    stmt = select(
        s.catalog_column.c.name,
        column_description_expr().label("description"),
        datasources._semantic_fk_target_expr().label("semantic_fk"),
    ).where(s.catalog_column.c.id == "src")
    disabled = catalog._column_line(
        dict(dual_role_column.execute(stmt).mappings().one()), {}
    )
    assert "Zone at login" in disabled and "references" not in disabled
    with patch.object(fk, "get_llm_client") as client:
        assert fk.select_semantic_fk_join_defaults("warehouse") == 1
        client.assert_not_called()
    line = catalog._column_line(
        dict(dual_role_column.execute(stmt).mappings().one()), {}
    )
    assert "Zone at login" in line
    assert "Canonical zone" not in line
    assert "references main.zones.ZoneName" in line


@pytest.mark.parametrize("change", ["connector", "probe"])
def test_reload_candidates_after_connector_change_or_catalog_write(change: str) -> None:
    connector = MagicMock()
    key = _zone_key("zones", "ZoneName", "key")
    updated = dict(key, distinct_values=["west "])
    with (
        patch.object(fk, "fetch_value_key_candidates", side_effect=[[key], [updated]]),
        patch.object(fk, "probe_ascending_distinct_values", return_value=["west "]),
        patch.object(fk, "store_column_distinct_values") as store,
    ):
        first = fk._KeyIndex("warehouse", connector)
        if change == "probe":
            assert first.values("key") == ["west "]
            store.assert_called_once()
        else:
            connector = MagicMock()
        second = fk._KeyIndex("warehouse", connector, previous=first, probe=False)
        assert second.values("key") == ["west "]
