# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic ODBC connector, against a real DBMS (opt-in).

These run only when ``AUTO_ONTOLOGY_ODBC_TEST_URL`` names a reachable ``odbc://``
connection; otherwise the whole module is skipped once, the way each other
connector's live test is a single skip, so CI's skip-count check stays meaningful.
The unit tests, against a fake pyodbc, are in ``test_odbc.py``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
import pytest

from auto_ontology.connectors.base import StatementTimeout
from auto_ontology.connectors.odbc import ODBCDatabase
from auto_ontology.connectors.registry import create_connector

# ----------------------------------------------------------------------
# Live: the same checks run unchanged on every engine and driver manager
# ----------------------------------------------------------------------
#
# AUTO_ONTOLOGY_ODBC_TEST_URL      an odbc:// URL for a reachable DBMS (opt-in)
# AUTO_ONTOLOGY_ODBC_TEST_SCHEMAS  optional: comma-separated schema allowlist, as a
#                                  connection's schema picker would set it. Use it
#                                  on engines with a large dictionary (Oracle).
# AUTO_ONTOLOGY_ODBC_TEST_SLOW_SQL optional: a statement that runs for several
#                                  seconds, to exercise the statement timeout
#
# The test statements are written for whichever engine the URL reaches: a
# constant query gets the FROM clause the engine needs, and a bound string gets
# the cast it needs to be selected back (see _ENGINE_SQL). Nothing here depends on
# the driver manager. See docs/connections.md, "Testing with both driver managers".

_LIVE_URL = os.environ.get("AUTO_ONTOLOGY_ODBC_TEST_URL")
if not _LIVE_URL:
    pytest.skip(
        "Set AUTO_ONTOLOGY_ODBC_TEST_URL to run the live ODBC tests",
        allow_module_level=True,
    )

_SCHEMAS = [
    name.strip()
    for name in os.environ.get("AUTO_ONTOLOGY_ODBC_TEST_SCHEMAS", "").split(",")
    if name.strip()
]

# SQL_DBMS_NAME substring (lower case) -> (FROM clause for a one-row constant
# query, type to cast a bound string to before selecting it back), as verified on
# Oracle 18 and Informix 11. Engines not listed take a FROM-less SELECT and an
# uncast parameter (Virtuoso, SQL Server, PostgreSQL, MySQL, SQLite).
_ENGINE_SQL: dict[str, tuple[str, str | None]] = {
    "oracle": (" FROM DUAL", "NVARCHAR2(100)"),
    "informix": (" FROM systables WHERE tabid = 1", "NVARCHAR(100)"),
}


def _engine_sql(db: ODBCDatabase) -> tuple[str, str | None]:
    name = db.dbms_name.casefold()
    return next((sql for key, sql in _ENGINE_SQL.items() if key in name), ("", None))


def _select(
    db: ODBCDatabase, expression: str, parameters: list[Any] | None = None
) -> Any:
    """One value: ``SELECT <expression> AS x``, with the engine's FROM clause."""
    from_clause, _ = _engine_sql(db)
    frame = db.execute(f"SELECT {expression} AS x{from_clause}", parameters)
    assert frame.shape == (1, 1), frame.shape
    return frame.iloc[0, 0]


def _is_one(value: Any) -> bool:
    # 1, 1.0 (Oracle's unscaled NUMBER) or '1' (SQLite types a constant as text).
    return Decimal(str(value)) == 1


def _has_exact_decimals(db: ODBCDatabase) -> bool:
    # SQLite has no exact numeric type: CAST(... AS DECIMAL) gives a REAL.
    return "sqlite" not in db.dbms_name.casefold()


@pytest.fixture
def live_db() -> Iterator[ODBCDatabase]:
    db = create_connector(_LIVE_URL, schemas=_SCHEMAS or None)  # type: ignore[arg-type]
    assert isinstance(db, ODBCDatabase)
    try:
        yield db
    finally:
        db.close()


def test_live_catalog_round_trip(live_db: ODBCDatabase) -> None:
    tables = live_db.get_tables()
    assert isinstance(tables, pd.DataFrame) and not tables.empty
    columns = live_db.get_columns()
    assert set(columns["is_nullable"].dropna()) <= {True, False}
    assert _is_one(_select(live_db, "1"))


def test_live_every_column_belongs_to_an_ingested_table(live_db: ODBCDatabase) -> None:
    tables = {
        tuple(r)
        for r in live_db.get_tables()[["table_schema", "table_name"]].to_numpy()
    }
    columns = {
        tuple(r)
        for r in live_db.get_columns()[["table_schema", "table_name"]].to_numpy()
    }
    assert columns <= tables, sorted(columns - tables)[:5]
    shown = {schema for schema, _ in tables}
    if _SCHEMAS:
        # The picker lists the whole catalog, which on a large dictionary is
        # what the allowlist is there to avoid; check against the allowlist.
        assert {s.casefold() for s in shown} <= {s.casefold() for s in _SCHEMAS}
    else:
        assert shown <= set(live_db.get_schemas())


def test_live_keys_reference_ingested_tables(live_db: ODBCDatabase) -> None:
    tables = {
        tuple(r)
        for r in live_db.get_tables()[["table_schema", "table_name"]].to_numpy()
    }
    for frame in (live_db.get_pks(),):
        assert {
            tuple(r) for r in frame[["table_schema", "table_name"]].to_numpy()
        } <= tables


def test_live_non_ascii_text_round_trips(live_db: ODBCDatabase) -> None:
    sent = "Taquer\u00eda \u2713 \u65e5\u672c"
    _, text_type = _engine_sql(live_db)
    got = _select(live_db, f"CAST(? AS {text_type})" if text_type else "?", [sent])
    # Some drivers pad a bound string with a NUL terminator; the text is what counts.
    assert str(got).rstrip("\x00") == sent


@pytest.mark.parametrize(
    ("literal", "sql_type", "expected"),
    [
        ("12345.6789", "DECIMAL(10,4)", "12345.6789"),
        ("-0.000001", "NUMERIC(18,6)", "-0.000001"),
        # More digits than a float64 holds: a float on the way would round it.
        ("123456789012345678.123456", "DECIMAL(24,6)", "123456789012345678.123456"),
        ("42", "NUMERIC(5,0)", "42"),
        ("0.10", "DECIMAL(4,2)", "0.10"),
    ],
)
def test_live_decimal_and_numeric_values_come_back_exact(
    live_db: ODBCDatabase, literal: str, sql_type: str, expected: str
) -> None:
    if not _has_exact_decimals(live_db):
        pytest.skip(f"{live_db.dbms_name.strip()} has no exact DECIMAL type")
    if "mysql" in live_db.dbms_name.casefold():
        # MySQL's CAST takes DECIMAL but not its synonym NUMERIC.
        sql_type = sql_type.replace("NUMERIC", "DECIMAL")
    got = _select(live_db, f"CAST({literal} AS {sql_type})")
    # Never through a float. A scale-0 value may come back as an integer, which
    # some drivers report NUMERIC(p, 0) as; that is exact too.
    assert not isinstance(got, (float, np.floating)), type(got)
    assert Decimal(str(got)) == Decimal(expected)


def test_live_a_bound_decimal_round_trips_exactly(live_db: ODBCDatabase) -> None:
    if not _has_exact_decimals(live_db):
        pytest.skip(f"{live_db.dbms_name.strip()} has no exact DECIMAL type")
    sent = Decimal("1234567890.123456789")
    got = _select(live_db, "CAST(? AS DECIMAL(19,9))", [sent])
    assert isinstance(got, Decimal), type(got)
    assert got == sent


def test_live_connection_is_usable_after_a_failed_statement(
    live_db: ODBCDatabase,
) -> None:
    for _ in range(3):
        with pytest.raises(Exception):  # noqa: B017, PT011 - any driver error will do
            live_db.execute("SELECT * FROM table_that_does_not_exist_zzz")
        assert _is_one(_select(live_db, "1"))


@pytest.mark.skipif(
    not os.environ.get("AUTO_ONTOLOGY_ODBC_TEST_SLOW_SQL"),
    reason="AUTO_ONTOLOGY_ODBC_TEST_SLOW_SQL not set",
)
def test_live_statement_timeout_is_a_statement_timeout(live_db: ODBCDatabase) -> None:
    with pytest.raises(StatementTimeout):
        live_db.execute(os.environ["AUTO_ONTOLOGY_ODBC_TEST_SLOW_SQL"], timeout_s=1)
    assert _is_one(_select(live_db, "1"))
