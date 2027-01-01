# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from auto_ontology.connectors.athena import AthenaDatabase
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
from auto_ontology.connectors.presto import PrestoDatabase
from auto_ontology.connectors.redshift import RedshiftDatabase
from auto_ontology.connectors.registry import (
    get_connectors,
    invalidate_connectors_cache,
)
from auto_ontology.connectors.snowflake import SnowflakeDatabase
from auto_ontology.connectors.sqlite import SQLiteDatabase
from auto_ontology.connectors.starrocks import StarRocksDatabase
from auto_ontology.connectors.trino import TrinoDatabase

__all__ = [
    "SQLDatabase",
    "AthenaDatabase",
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
    "PrestoDatabase",
    "RedshiftDatabase",
    "SnowflakeDatabase",
    "SQLiteDatabase",
    "StarRocksDatabase",
    "TrinoDatabase",
    "get_connectors",
    "invalidate_connectors_cache",
]
