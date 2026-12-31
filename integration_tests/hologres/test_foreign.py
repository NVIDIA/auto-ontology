# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metadata only. No query may read from an upstream table."""

import os
from unittest.mock import patch
from uuid import uuid4

import pandas as pd
from psycopg import sql
import pytest

from auto_ontology.catalog.extract import data_for_populate_tabular
from auto_ontology.catalog.store.schemas import get_schema_tables
from auto_ontology.catalog.write import populate_tabular_data
from auto_ontology.connectors.registry import create_connector


def test_foreign_table_toggle(hg_url, sandbox, catalog):
    project, table = os.getenv("HG_FOREIGN_PROJECT"), os.getenv("HG_FOREIGN_TABLE")
    if not project or not table:
        pytest.skip("Requires a mapped test MaxCompute table with an id BIGINT column")
    options = (
        sql.SQL(
            "(id bigint) SERVER odps_server OPTIONS (project_name {}, table_name {})"
        )
        .format(sql.Literal(project), sql.Literal(table))
        .as_string(sandbox.conn)
    )
    sandbox.create("FOREIGN TABLE", "foreign_orders", options)
    for mixed in (False, True):
        if mixed:
            sandbox.create("TABLE", "local_orders", "(id bigint)")
        for enabled in (False, True, False):
            url = hg_url + "?include_query_history=false"
            if enabled:
                url += "&include_foreign_tables=true"
            with create_connector(url, schemas=[sandbox.name]) as db:
                data = data_for_populate_tabular(db)
                expected = {"local_orders"} if mixed else set()
                if enabled:
                    expected.add("foreign_orders")
                for key in ("tables", "columns"):
                    assert set(data[key].table_name) == expected
                data["database_name"] = catalog
                populate_tabular_data(data, 1, db.dialect)
                stored = get_schema_tables(catalog, sandbox.name)
                assert set(stored.table_name) == expected


def test_isolated_postgres_foreign_metadata(hg_url, catalog):
    """Exercise relkind=f on the disposable catalog server without an upstream.

    This checks the shared PostgreSQL catalog layout. It cannot prove MaxCompute
    access. All DDL here is local and rolled back at the end of the test.
    """
    from auto_ontology.dal.session import get_engine

    name = "ao_it_" + uuid4().hex
    with get_engine().connect() as local:
        local.exec_driver_sql(f"CREATE SCHEMA {name}")
        local.exec_driver_sql(f"CREATE FOREIGN DATA WRAPPER {name} NO HANDLER")
        local.exec_driver_sql(f"CREATE SERVER {name} FOREIGN DATA WRAPPER {name}")
        local.exec_driver_sql(
            f"CREATE FOREIGN TABLE {name}.external_orders (id bigint) SERVER {name}"
        )

        def catalog_query(statement, params):
            result = local.exec_driver_sql(statement, params)
            return pd.DataFrame(result.fetchall(), columns=list(result.keys()))

        for mixed in (False, True):
            if mixed:
                local.exec_driver_sql(f"CREATE TABLE {name}.orders (id bigint)")
            for enabled in (False, True, False):
                url = (
                    hg_url
                    + "?include_query_history=false&include_foreign_tables="
                    + str(enabled).lower()
                )
                with (
                    create_connector(url, schemas=[name]) as db,
                    patch.object(db, "_query", side_effect=catalog_query),
                ):
                    expected = {"orders"} if mixed else set()
                    if enabled:
                        expected.add("external_orders")
                    assert set(db.get_columns().table_name) == expected
                    assert db.excluded_relations() == (
                        set() if enabled else {(name, "external_orders")}
                    )
                    assert db.get_pks().empty
        local.rollback()
