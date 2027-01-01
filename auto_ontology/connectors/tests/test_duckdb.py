# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine-level security and read-only isolation tests for :class:`DuckDBDatabase`."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from auto_ontology.connectors import duckdb as duckdb_connector
from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.duckdb import DuckDBDatabase
from auto_ontology.retrieval.text_to_sql import chat_sql
from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql


@pytest.fixture
def _chat_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chat_sql, "get_sql_query_timeout_seconds", lambda: 5)


def test_duckdb_advertises_read_only_support() -> None:
    assert DuckDBDatabase.supports_read_only is True


def test_file_backed_duckdb_serves_tables_while_blocking_external_access(
    tmp_path: Path, _chat_timeout: None
) -> None:
    secret_txt = tmp_path / "secret.txt"
    secret_txt.write_text("HOST_SECRET_TOKEN\n")
    secret_csv = tmp_path / "secret.csv"
    secret_csv.write_text("secret\nCSV_SECRET_VALUE\n")
    other_db = tmp_path / "other.duckdb"
    other = duckdb.connect(str(other_db))
    other.execute("CREATE TABLE vault (k TEXT); INSERT INTO vault VALUES ('x');")
    other.close()

    db_path = tmp_path / "shop.duckdb"
    setup = duckdb.connect(str(db_path))
    setup.execute("CREATE TABLE orders (id INT, amount DOUBLE)")
    setup.execute("INSERT INTO orders VALUES (1, 12.5), (2, 25.0)")
    setup.execute(
        "CREATE VIEW big_orders AS SELECT id, amount FROM orders WHERE amount > 20"
    )
    setup.close()

    db = DuckDBDatabase(str(db_path))
    second = DuckDBDatabase(str(db_path))
    try:
        # Legitimate tables, views, metadata, and chat SQL all work on a
        # file-backed database after enable_external_access is disabled.
        assert list(db.get_tables()["table_name"]) == ["big_orders", "orders"]
        assert "amount" in set(db.get_columns()["column_name"])
        assert "big_orders" in set(db.get_views()["table_name"])

        df = execute_chat_sql(db, "SELECT id, amount FROM orders ORDER BY id")
        assert df.to_dict(orient="records") == [
            {"id": 1, "amount": 12.5},
            {"id": 2, "amount": 25.0},
        ]
        view_df = execute_chat_sql(second, "SELECT id FROM big_orders")
        assert view_df["id"].tolist() == [2]

        # Even bypassing the SQL parser, DuckDB itself refuses every external
        # file/filesystem/extension/config-reenable primitive.
        out_csv = tmp_path / "exfil.csv"
        for attack in (
            f"SELECT * FROM read_text('{secret_txt}')",
            f"SELECT * FROM read_blob('{secret_txt}')",
            f"SELECT * FROM read_csv('{secret_csv}')",
            f"SELECT * FROM '{secret_csv}'",
            f"SELECT * FROM glob('{tmp_path}/*')",
            f"COPY orders TO '{out_csv}'",
            f"ATTACH '{other_db}' AS leaked",
            "SET enable_external_access = true",
        ):
            with pytest.raises(duckdb.Error):
                execute_chat_sql(db, attack)
            with pytest.raises(duckdb.Error):
                db.execute(attack)
        assert not out_csv.exists()
    finally:
        second.close()
        db.close()


def test_in_memory_duckdb_allows_setup_then_blocks_external_access_and_writes_in_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _chat_timeout: None
) -> None:
    seed_csv = tmp_path / "seed.csv"
    seed_csv.write_text("id,name\n1,alice\n2,bob\n")
    secret_txt = tmp_path / "secret.txt"
    secret_txt.write_text("MEMORY_HOST_SECRET\n")

    # Expose a DataFrame in the module globals visible to ``duckdb._execute``
    # so DuckDB's Python replacement scan resolves it before lockdown.
    leaked_df = pd.DataFrame({"secret": ["from_python_frame"]})
    monkeypatch.setattr(duckdb_connector, "leaked_df", leaked_df, raising=False)

    db = DuckDBDatabase(":memory:", read_only=False)
    try:
        # Setup / ingestion on a writable connection can still load CSV files
        # and resolve Python DataFrames visible to ``_execute`` before chat SQL
        # locks down external access.
        db.execute(f"CREATE TABLE users AS SELECT * FROM read_csv('{seed_csv}')")
        assert db.execute("SELECT * FROM leaked_df").to_dict(orient="records") == [
            {"secret": "from_python_frame"}
        ]
        assert db.execute("SELECT * FROM leaked_df", timeout_s=5).to_dict(
            orient="records"
        ) == [{"secret": "from_python_frame"}]

        # Chat SQL reads the loaded table cleanly and disables external access.
        df = execute_chat_sql(db, "SELECT id, name FROM users ORDER BY id")
        assert df.to_dict(orient="records") == [
            {"id": 1, "name": "alice"},
            {"id": 2, "name": "bob"},
        ]

        # External file reads, replacement scans, Python DataFrame replacement
        # scans, and re-enabling external access are all refused by DuckDB.
        for attack in (
            f"SELECT * FROM read_text('{secret_txt}')",
            f"SELECT * FROM read_csv('{seed_csv}')",
            f"SELECT * FROM '{seed_csv}'",
            f"SELECT * FROM glob('{tmp_path}/*')",
            "SELECT * FROM leaked_df",
            "SET enable_external_access = true",
        ):
            with pytest.raises(duckdb.Error):
                execute_chat_sql(db, attack)
        with pytest.raises(duckdb.Error):
            db.execute("SELECT * FROM leaked_df")

        # Writes are also refused inside read-only chat SQL transactions.
        for mutation in (
            "INSERT INTO users VALUES (3, 'mallory')",
            "UPDATE users SET name = 'pwned'",
            "DELETE FROM users",
            "DROP TABLE users",
            "CREATE TABLE evil (x INT)",
        ):
            with pytest.raises(duckdb.TransactionException):
                execute_chat_sql(db, mutation)

        # The read-only transaction does not leak onto the connection: table
        # state is unchanged and subsequent writable direct calls still work.
        assert db.execute("SELECT count(*) AS n FROM users")["n"].iloc[0] == 2
        db.execute("INSERT INTO users VALUES (3, 'carol')")
        assert db.execute("SELECT count(*) AS n FROM users")["n"].iloc[0] == 3
    finally:
        db.close()


def test_duckdb_read_only_execution_still_enforces_statement_timeout() -> None:
    db = DuckDBDatabase(":memory:", read_only=False)
    try:
        endless = (
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) "
            "SELECT count(*) FROM n"
        )
        with pytest.raises(StatementTimeout):
            db.execute(endless, timeout_s=0.15, read_only=True)
        assert db.execute("SELECT 7 AS v", read_only=True)["v"].iloc[0] == 7
    finally:
        db.close()
