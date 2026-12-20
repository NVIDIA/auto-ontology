# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from auto_ontology.connectors.base import SQLDatabase
from auto_ontology.connectors.bigquery import BigQueryDatabase
from auto_ontology.connectors.clickhouse import ClickHouseDatabase
from auto_ontology.connectors.databricks import DatabricksDatabase
from auto_ontology.connectors.duckdb import DuckDBDatabase
from auto_ontology.connectors.fabric import FabricDatabase
from auto_ontology.connectors.heavydb import HeavyDBDatabase
from auto_ontology.connectors.kyuubi import KyuubiDatabase
from auto_ontology.connectors.mysql import MySQLDatabase
from auto_ontology.connectors.oracle import OracleDatabase
from auto_ontology.connectors.postgres import PostgresDatabase
from auto_ontology.connectors.registry import (
    get_connectors,
    get_connectors_and_rejected_count,
    invalidate_connectors_cache,
    rejected_connection_count,
)
from auto_ontology.connectors.snowflake import SnowflakeDatabase
from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.connectors.trino import TrinoDatabase

__all__ = [
    "SQLDatabase",
    "BigQueryDatabase",
    "ClickHouseDatabase",
    "DatabricksDatabase",
    "DuckDBDatabase",
    "FabricDatabase",
    "HeavyDBDatabase",
    "KyuubiDatabase",
    "MySQLDatabase",
    "OracleDatabase",
    "PostgresDatabase",
    "SnowflakeDatabase",
    "SQLiteDatabase",
    "TrinoDatabase",
    "get_connectors",
    "get_connectors_and_rejected_count",
    "invalidate_connectors_cache",
    "rejected_connection_count",
]
