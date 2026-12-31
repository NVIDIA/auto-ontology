# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``SQLiteDatabase.get_fks`` names columns the catalog can resolve.

``add_fks`` matches each row against the ingested catalog by exact
``(schema, table, column)``, and skips a key it can't find, so a reference
SQLite left implicit or spelled in another case was dropped silently.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from auto_ontology.connectors.sqlite import SQLiteDatabase


def _connector(tmp_path, ddl: str):
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(ddl)
    conn.close()
    return SQLiteDatabase(f"sqlite:///{path}")


@pytest.fixture
def connector_factory(tmp_path):
    opened: list[SQLiteDatabase] = []

    def make(ddl: str) -> SQLiteDatabase:
        db = _connector(tmp_path, ddl)
        opened.append(db)
        return db

    yield make
    for db in opened:
        db.close()


def _references(db: SQLiteDatabase) -> set[tuple[str, str, str, str]]:
    fks = db.get_fks()
    return {
        (r.table_name, r.column_name, r.referenced_table, r.referenced_column)
        for r in fks.itertuples()
    }


def test_explicit_reference_is_reported_as_declared(connector_factory) -> None:
    db = connector_factory(
        """
        CREATE TABLE customer (id INTEGER PRIMARY KEY);
        CREATE TABLE orders (id INTEGER PRIMARY KEY,
                             customer_id INTEGER REFERENCES customer(id));
        """
    )
    assert _references(db) == {("orders", "customer_id", "customer", "id")}


def test_reference_without_columns_targets_the_parent_primary_key(
    connector_factory,
) -> None:
    """``REFERENCES customer`` means customer's primary key; SQLite reports NULL."""
    db = connector_factory(
        """
        CREATE TABLE customer (customer_key INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY,
                             customer_id INTEGER REFERENCES customer);
        """
    )
    assert _references(db) == {("orders", "customer_id", "customer", "customer_key")}


def test_composite_reference_without_columns_follows_key_order(
    connector_factory,
) -> None:
    """Each child column pairs with the parent key column in key order."""
    db = connector_factory(
        """
        CREATE TABLE stock (sku TEXT, warehouse TEXT, qty INTEGER,
                            PRIMARY KEY (warehouse, sku));
        CREATE TABLE pick (wh TEXT, item TEXT,
                           FOREIGN KEY (wh, item) REFERENCES stock);
        """
    )
    assert _references(db) == {
        ("pick", "wh", "stock", "warehouse"),
        ("pick", "item", "stock", "sku"),
    }


def test_names_are_resolved_to_their_declared_case(connector_factory) -> None:
    db = connector_factory(
        """
        CREATE TABLE Customer (Id INTEGER PRIMARY KEY);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER,
                             FOREIGN KEY (CUSTOMER_ID) REFERENCES customer(ID));
        """
    )
    assert _references(db) == {("orders", "customer_id", "Customer", "Id")}


def test_non_ascii_names_are_not_folded_together(connector_factory) -> None:
    """SQLite folds ASCII letters only, so "Ä" and "ä" are different tables."""
    db = connector_factory(
        """
        CREATE TABLE "Ä" (upper_key INTEGER PRIMARY KEY);
        CREATE TABLE "ä" (lower_key INTEGER PRIMARY KEY);
        CREATE TABLE child (x INTEGER REFERENCES "Ä");
        """
    )
    assert _references(db) == {("child", "x", "Ä", "upper_key")}


def test_unresolvable_parent_is_passed_through(connector_factory) -> None:
    """A parent that isn't in the database keeps the name the DDL gave it."""
    db = connector_factory(
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, x INTEGER REFERENCES gone);"
    )
    fks = db.get_fks()
    assert fks.referenced_table.tolist() == ["gone"]
    assert fks.referenced_column.isna().all()


def test_generated_columns_are_reported_in_catalog(
    connector_factory: Callable[[str], SQLiteDatabase],
) -> None:
    """PRAGMA table_xinfo reports generated columns; table_info omits them."""
    db = connector_factory(
        """
        CREATE TABLE sales (
            sale_id    INTEGER PRIMARY KEY,
            qty        INTEGER NOT NULL,
            unit_price REAL    NOT NULL,
            revenue    REAL    GENERATED ALWAYS AS (qty * unit_price)       STORED,
            margin     REAL    GENERATED ALWAYS AS (qty * unit_price * 0.25) VIRTUAL
        );
        """
    )
    cols = db.get_columns()
    sales_cols = cols[cols["table_name"] == "sales"]
    assert sales_cols["column_name"].tolist() == [
        "sale_id",
        "qty",
        "unit_price",
        "revenue",
        "margin",
    ]
    assert sales_cols["data_type"].tolist() == [
        "INTEGER",
        "INTEGER",
        "REAL",
        "REAL",
        "REAL",
    ]
    assert sales_cols["is_nullable"].tolist() == [True, False, False, True, True]
    assert sales_cols["ordinal_position"].tolist() == [1, 2, 3, 4, 5]


def test_virtual_table_hidden_columns_are_excluded(
    connector_factory: Callable[[str], SQLiteDatabase],
) -> None:
    """Hidden shadow columns on virtual tables (hidden=1) must not enter the catalog."""
    db = connector_factory("CREATE VIRTUAL TABLE documents USING fts5(title, body);")
    cols = db.get_columns()
    doc_cols = cols[cols["table_name"] == "documents"]
    assert doc_cols["column_name"].tolist() == ["title", "body"]
    assert doc_cols["ordinal_position"].tolist() == [1, 2]


def test_foreign_key_sourced_on_generated_column_is_reported(
    connector_factory: Callable[[str], SQLiteDatabase],
) -> None:
    """Foreign keys sourced on a generated column are kept with their declared column name."""
    db = connector_factory(
        """
        CREATE TABLE parent (id INTEGER PRIMARY KEY);
        CREATE TABLE child (
            a INTEGER,
            b INTEGER,
            gen_id INTEGER GENERATED ALWAYS AS (a + b) STORED,
            FOREIGN KEY (GEN_ID) REFERENCES parent(id)
        );
        """
    )
    assert _references(db) == {("child", "gen_id", "parent", "id")}


def test_foreign_key_referencing_generated_column_resolves_declared_case(
    connector_factory: Callable[[str], SQLiteDatabase],
) -> None:
    """REFERENCES parent(GEN_KEY) resolves to the parent's declared column name."""
    db = connector_factory(
        """
        CREATE TABLE parent (
            id INTEGER PRIMARY KEY,
            code TEXT,
            gen_key TEXT GENERATED ALWAYS AS (code) STORED UNIQUE
        );
        CREATE TABLE child (
            id INTEGER PRIMARY KEY,
            ref_val TEXT,
            FOREIGN KEY (ref_val) REFERENCES parent(GEN_KEY)
        );
        """
    )
    assert _references(db) == {("child", "ref_val", "parent", "gen_key")}


def test_a_composite_foreign_keys_rows_share_one_constraint_name(
    connector_factory: Callable[[str], SQLiteDatabase],
) -> None:
    """Superstore's shape: the pairs of one key share a name, another key's differ."""
    db = connector_factory(
        """
        CREATE TABLE product (
            product_id TEXT, region TEXT, PRIMARY KEY (product_id, region)
        );
        CREATE TABLE people (customer_id TEXT PRIMARY KEY);
        CREATE TABLE orders (
            product_id TEXT,
            region TEXT,
            customer_id TEXT,
            FOREIGN KEY (product_id, region) REFERENCES product (product_id, region),
            FOREIGN KEY (customer_id) REFERENCES people (customer_id)
        );
        """
    )
    names = {
        row["column_name"]: row["constraint_name"]
        for row in db.get_fks().to_dict("records")
    }

    assert names["product_id"] == names["region"]
    assert names["customer_id"] != names["product_id"]


def test_table_info_fallback_when_table_xinfo_returns_empty(
    connector_factory: Callable[[str], SQLiteDatabase],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PRAGMA table_info is used as fallback when table_xinfo returns no rows (pre-3.26)."""
    db = connector_factory("CREATE TABLE legacy (id INTEGER PRIMARY KEY, name TEXT);")
    real_conn = db._conn

    class ConnProxy:
        def execute(self, sql: str, *args: object, **kwargs: object) -> sqlite3.Cursor:
            if "PRAGMA table_xinfo" in sql:
                return real_conn.execute("SELECT 1 WHERE 0")
            return real_conn.execute(sql, *args, **kwargs)

        def __getattr__(self, name: str) -> object:
            return getattr(real_conn, name)

    monkeypatch.setattr(SQLiteDatabase, "_conn", property(lambda self: ConnProxy()))
    cols = db.get_columns()
    legacy_cols = cols[cols["table_name"] == "legacy"]
    assert legacy_cols["column_name"].tolist() == ["id", "name"]
    assert legacy_cols["ordinal_position"].tolist() == [1, 2]


def _types(db: SQLiteDatabase, table: str) -> dict[str, str]:
    cols = db.get_columns()
    rows = cols[cols["table_name"] == table]
    return dict(zip(rows["column_name"], rows["data_type"]))


def test_undeclared_columns_report_the_type_their_values_are_stored_as(
    connector_factory: Callable[[str], SQLiteDatabase],
) -> None:
    """A column with no declared type keeps each value's own type, so ``'1'``
    never matches a stored ``1``. Reporting the stored type keeps query writers
    from quoting integer keys."""
    db = connector_factory(
        """
        CREATE TABLE so_hdr (so_id, site_id, total, status_cd, payload, notes);
        INSERT INTO so_hdr VALUES (1, 1, 10.5, 'R', x'00', NULL);
        INSERT INTO so_hdr VALUES (2, 1, 20.0, 'P', x'01', NULL);
        INSERT INTO so_hdr VALUES (3, 2, 7.25, 'C', x'02', NULL);
        """
    )
    assert _types(db, "so_hdr") == {
        "so_id": "INTEGER",
        "site_id": "INTEGER",
        "total": "REAL",
        "status_cd": "TEXT",
        "payload": "BLOB",
        "notes": "TEXT",
    }
    # The inferred type is the one a comparison needs.
    conn = db._conn
    quoted = "SELECT COUNT(*) FROM so_hdr WHERE site_id = '1'"
    assert tuple(conn.execute(quoted).fetchone()) == (0,)
    unquoted = "SELECT COUNT(*) FROM so_hdr WHERE site_id = 1"
    assert tuple(conn.execute(unquoted).fetchone()) == (2,)


def test_undeclared_column_takes_the_most_common_storage_class(
    connector_factory: Callable[[str], SQLiteDatabase],
) -> None:
    db = connector_factory(
        """
        CREATE TABLE mixed (code);
        INSERT INTO mixed VALUES (1), (2), (3), ('n/a');
        """
    )
    assert _types(db, "mixed") == {"code": "INTEGER"}


def test_undeclared_column_named_like_sql_aliases_is_inferred(
    connector_factory: Callable[[str], SQLiteDatabase],
) -> None:
    """Grouping by the expression keeps a column named ``storage`` or ``n``
    from shadowing the inference query's own names. Mostly integers with one
    repeated text value: grouping by the column's values would pick ``'x'``,
    the largest value group, and report TEXT."""
    db = connector_factory(
        """
        CREATE TABLE odd (storage, n);
        INSERT INTO odd VALUES (1, 7), (2, 8), (3, 9), ('x', 'y'), ('x', 'z');
        """
    )
    assert _types(db, "odd") == {"storage": "INTEGER", "n": "INTEGER"}


def test_declared_types_are_kept_as_declared(
    connector_factory: Callable[[str], SQLiteDatabase],
) -> None:
    """Only undeclared columns are inferred; a declared type is never overridden."""
    db = connector_factory(
        """
        CREATE TABLE typed (id INTEGER, code TEXT, amount NUMERIC);
        INSERT INTO typed VALUES (1, '7', 3);
        """
    )
    assert _types(db, "typed") == {
        "id": "INTEGER",
        "code": "TEXT",
        "amount": "NUMERIC",
    }


def test_read_only_blocks_writes_and_resets(tmp_path: Path) -> None:
    db = _connector(tmp_path, "create table t(a); insert into t values (1);")

    with pytest.raises(sqlite3.OperationalError):
        db.execute("DELETE FROM t", read_only=True)
    assert len(db.execute("SELECT * FROM t", read_only=True)) == 1

    db.execute("DELETE FROM t")
    assert len(db.execute("SELECT * FROM t")) == 0


def test_read_only_keeps_a_query_only_setting_the_caller_made(tmp_path: Path) -> None:
    db = _connector(tmp_path, "create table t(a); insert into t values (1);")
    db.execute("PRAGMA query_only = ON")

    db.execute("SELECT * FROM t", read_only=True)

    with pytest.raises(sqlite3.OperationalError):
        db.execute("DELETE FROM t")


@pytest.mark.parametrize("value", [2**53 + 1, 2**63 - 1, -(2**53) - 1, 7])
def test_an_integer_column_with_a_null_keeps_exact_values(
    connector_factory: Callable[[str], SQLiteDatabase], value: int
) -> None:
    """pandas would read the column as float64, rounding ids above 2**53."""
    db = connector_factory(
        f"CREATE TABLE t (id INTEGER); INSERT INTO t VALUES ({value}), (NULL);"
    )

    frame = db.execute("SELECT id FROM t ORDER BY rowid")

    assert frame["id"].dtype == "object"
    assert frame["id"].tolist() == [value, None]
    assert type(frame["id"].iloc[0]) is int


def test_consecutive_large_integer_ids_with_a_null_stay_distinct(
    connector_factory: Callable[[str], SQLiteDatabase],
) -> None:
    db = connector_factory(
        """
        CREATE TABLE t (k INTEGER);
        INSERT INTO t VALUES (9007199254740992), (9007199254740993), (NULL);
        """
    )

    frame = db.execute("SELECT k FROM t ORDER BY rowid")

    assert frame["k"].tolist() == [9007199254740992, 9007199254740993, None]
    assert frame["k"].nunique() == 2


@pytest.mark.parametrize(
    ("rows", "dtype", "values"),
    [
        ("(1), (2)", "int64", [1, 2]),
        ("(NULL), (NULL)", "object", [None, None]),
        ("", "object", []),
    ],
    ids=["no-null", "all-null", "no-rows"],
)
def test_an_integer_column_without_a_mixed_null_keeps_its_dtype(
    connector_factory: Callable[[str], SQLiteDatabase],
    rows: str,
    dtype: str,
    values: list[int | None],
) -> None:
    insert = f" INSERT INTO t VALUES {rows};" if rows else ""
    db = connector_factory(f"CREATE TABLE t (id INTEGER);{insert}")

    frame = db.execute("SELECT id FROM t")

    assert frame["id"].dtype == dtype
    assert frame["id"].tolist() == values


def test_a_float_column_with_a_null_stays_float(
    connector_factory: Callable[[str], SQLiteDatabase],
) -> None:
    db = connector_factory(
        "CREATE TABLE t (ratio REAL); INSERT INTO t VALUES (0.5), (NULL);"
    )

    frame = db.execute("SELECT ratio FROM t")

    assert frame["ratio"].dtype == "float64"
