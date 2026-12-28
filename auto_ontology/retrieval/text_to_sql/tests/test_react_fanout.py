# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The join-fanout check: which aggregates a join repeats, and what submit does.

The fixture has three suppliers with 1, 2 and 19 ASNs. Every query is run on
SQLite too, and compared with an oracle computed from the rows in Python, so a
query the check refuses is shown to be wrong and one it passes to be right.
Key profiles come from the same data, standing in for catalog profiling.
"""

from __future__ import annotations

from typing import Any

import sqlite3
from collections.abc import Callable
from contextlib import closing

import pytest
import sqlglot
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.text_to_sql.react import empty_result, fanout, loop
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.fanout import KeyProfile
from auto_ontology.retrieval.text_to_sql.react.requirements import Requirement
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    FakeCatalog,
    ScriptedModel,
    SQLiteConnector,
    call,
)

ASNS_PER_SUPPLIER = {1: 1, 2: 2, 3: 19}
RATES = {1: 10.0, 2: 20.0, 3: 30.0}


def _script() -> str:
    lines = [
        "CREATE TABLE suppliers (id INTEGER PRIMARY KEY, name TEXT, rate REAL);",
        "CREATE TABLE asn (id INTEGER PRIMARY KEY, supplier_id INTEGER, qty REAL);",
        "CREATE TABLE sourcing (id INTEGER PRIMARY KEY, supplier_id INTEGER, "
        "share REAL);",
        "CREATE TABLE contracts (supplier_id INTEGER, terms TEXT);",
    ]
    asn_id = 0
    for supplier, count in ASNS_PER_SUPPLIER.items():
        lines.append(
            f"INSERT INTO suppliers VALUES ({supplier}, 's{supplier}', "
            f"{RATES[supplier]});"
        )
        lines.append(f"INSERT INTO contracts VALUES ({supplier}, 'net30');")
        for _ in range(count):
            asn_id += 1
            lines.append(f"INSERT INTO asn VALUES ({asn_id}, {supplier}, {asn_id});")
    # Two sourcing rows per supplier, so sourcing repeats asn and the reverse.
    for supplier in ASNS_PER_SUPPLIER:
        for part in range(2):
            row = supplier * 10 + part
            lines.append(f"INSERT INTO sourcing VALUES ({row}, {supplier}, 50.0);")
    return "\n".join(lines)


SCRIPT = _script()
TABLES = {
    "suppliers": ["id", "name", "rate"],
    "asn": ["id", "supplier_id", "qty"],
    "sourcing": ["id", "supplier_id", "share"],
    "contracts": ["supplier_id", "terms"],
}
CATALOG = FakeCatalog(TABLES)


@pytest.fixture(autouse=True)
def enable_fanout_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_FANOUT_CHECK", "true")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ENTITY_COUNT_CHECK", "true")


def _profiles_from(
    conn: sqlite3.Connection, tables: dict[str, list[str]] = TABLES
) -> dict[str, KeyProfile]:
    """What profiling would store: the declared key, and each column's ratio."""
    profiles = {}
    for table, columns in tables.items():
        info = conn.execute(f"PRAGMA table_info({table})").fetchall()
        pk = [row[1] for row in info if row[5]]
        stats = {}
        for column in columns:
            distinct, total = conn.execute(
                f"SELECT COUNT(DISTINCT {column}), COUNT({column}) FROM {table}"
            ).fetchone()
            ratio = distinct / total if total else None
            stats[column] = (ratio is not None and ratio >= 0.95, ratio)
        profiles[table] = KeyProfile.from_catalog({"pk": pk, "columns": stats})
    return profiles


@pytest.fixture(scope="module")
def db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCRIPT)
    return conn


@pytest.fixture(scope="module")
def profiles(db: sqlite3.Connection) -> dict[str, KeyProfile]:
    return _profiles_from(db)


def _fanouts(sql: str, profiles: dict[str, KeyProfile]) -> list[fanout.Fanout]:
    statement = sqlglot.parse_one(sql, read="sqlite")
    return fanout.find_fanouts(
        statement, CATALOG, lambda table, _schema: profiles.get(table.lower())
    )


def _qty_total(supplier: int) -> float:
    first = 1 + sum(c for s, c in ASNS_PER_SUPPLIER.items() if s < supplier)
    return float(sum(range(first, first + ASNS_PER_SUPPLIER[supplier])))


def _rows(db: sqlite3.Connection, sql: str) -> dict:
    return {row[0]: tuple(row[1:]) for row in db.execute(sql).fetchall()}


# -- the profile -------------------------------------------------------------


def test_profile_reads_declared_keys_and_measured_repeats(
    profiles: dict[str, KeyProfile],
) -> None:
    assert profiles["suppliers"].unique >= {"id"}
    assert "supplier_id" in profiles["asn"].repeats
    assert "supplier_id" in profiles["contracts"].unique


def test_profile_without_a_measured_ratio_proves_nothing() -> None:
    profile = KeyProfile.from_catalog(
        {"pk": None, "columns": {"supplier_id": (False, None)}}
    )

    assert profile.repeats == frozenset()
    assert profile.unique == frozenset()


def test_profile_mostly_distinct_still_repeats() -> None:
    """Flagged unique at a 0.97 ratio still saw a value twice."""
    profile = KeyProfile.from_catalog({"pk": [], "columns": {"code": (True, 0.97)}})

    assert profile.repeats == {"code"}
    assert profile.unique == frozenset()


def test_profile_declared_single_column_key_is_unique() -> None:
    profile = KeyProfile.from_catalog({"pk": ["ID"], "columns": {}})

    assert profile.unique == {"id"}


def test_profile_composite_key_member_is_not_unique() -> None:
    profile = KeyProfile.from_catalog(
        {"pk": ["order_id", "line"], "columns": {"order_id": (False, 0.5)}}
    )

    assert profile.unique == frozenset()
    assert profile.repeats == {"order_id"}


# -- refused: an aggregate the join repeats ------------------------------------


GROUPED_OWNER_SUM = (
    "SELECT s.id, SUM(s.rate) FROM suppliers s "
    "JOIN asn a ON a.supplier_id = s.id GROUP BY s.id"
)


def test_grouped_owner_sum_after_fanout_is_refused_and_wrong(
    db: sqlite3.Connection, profiles: dict[str, KeyProfile]
) -> None:
    found = _fanouts(GROUPED_OWNER_SUM, profiles)

    assert [(f.aggregate, f.detail, f.key) for f in found] == [
        ("SUM(s.rate)", "asn", "supplier_id")
    ]
    rows = _rows(db, GROUPED_OWNER_SUM)
    for supplier, count in ASNS_PER_SUPPLIER.items():
        assert rows[supplier] == (RATES[supplier] * count,)
    # Right only for the supplier with one ASN, which a catalog check cannot see.
    assert rows[1] == (RATES[1],)
    assert rows[2] != (RATES[2],)
    assert rows[3] != (RATES[3],)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT SUM(s.rate) FROM suppliers s JOIN asn a ON a.supplier_id = s.id",
        "SELECT AVG(s.rate) FROM suppliers s JOIN asn a ON a.supplier_id = s.id",
        "SELECT COUNT(s.id) FROM suppliers s JOIN asn a ON a.supplier_id = s.id",
        "SELECT SUM(s.rate) FROM asn a JOIN suppliers s ON s.id = a.supplier_id",
        "SELECT SUM(s.rate) FROM suppliers s, asn a WHERE a.supplier_id = s.id",
        "SELECT SUM(s.rate) FROM suppliers s LEFT JOIN asn a ON s.id = a.supplier_id",
        "SELECT SUM(rate) FROM suppliers JOIN asn ON asn.supplier_id = suppliers.id",
        "SELECT SUM(s.rate) FROM suppliers s "
        "JOIN asn a ON CAST(a.supplier_id AS INTEGER) = s.id",
        "SELECT s.name FROM suppliers s JOIN asn a ON a.supplier_id = s.id "
        "GROUP BY s.name HAVING SUM(s.rate) > 15",
        "WITH t AS (SELECT s.id, SUM(s.rate) AS r FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id GROUP BY s.id) SELECT * FROM t",
        "SELECT x.r FROM (SELECT SUM(s.rate) AS r FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id) x",
    ],
)
def test_owner_measure_after_fanout_is_refused(
    db: sqlite3.Connection, profiles: dict[str, KeyProfile], sql: str
) -> None:
    found = _fanouts(sql, profiles)

    assert [(f.detail, f.key) for f in found] == [("asn", "supplier_id")]


def test_ungrouped_owner_sum_is_inflated(db: sqlite3.Connection) -> None:
    (total,) = db.execute(
        "SELECT SUM(s.rate) FROM suppliers s JOIN asn a ON a.supplier_id = s.id"
    ).fetchone()

    assert total != sum(RATES.values())
    assert total == sum(RATES[s] * c for s, c in ASNS_PER_SUPPLIER.items())


def test_two_detail_tables_repeat_each_other(
    db: sqlite3.Connection, profiles: dict[str, KeyProfile]
) -> None:
    """The issue's shape: each detail's total is multiplied by the other's rows."""
    sql = (
        "SELECT s.id, SUM(sr.share), SUM(a.qty) FROM suppliers s "
        "LEFT JOIN sourcing sr ON sr.supplier_id = s.id "
        "LEFT JOIN asn a ON a.supplier_id = s.id GROUP BY s.id"
    )

    found = _fanouts(sql, profiles)

    assert sorted((f.aggregate, f.detail) for f in found) == [
        ("SUM(a.qty)", "sourcing"),
        ("SUM(sr.share)", "asn"),
    ]
    rows = _rows(db, sql)
    assert rows[3] == (100.0 * 19, _qty_total(3) * 2)


def test_using_reads_only_the_sources_left_of_the_join(
    profiles: dict[str, KeyProfile],
) -> None:
    """A later join whose table has the same column does not make USING unclear."""
    sql = (
        "SELECT SUM(sr.share) FROM sourcing sr JOIN asn a USING (supplier_id) "
        "JOIN contracts c ON c.supplier_id = sr.supplier_id"
    )

    assert [(f.detail, f.key) for f in _fanouts(sql, profiles)] == [
        ("asn", "supplier_id")
    ]


def test_aggregate_filter_spares_only_that_aggregate(
    profiles: dict[str, KeyProfile],
) -> None:
    sql = (
        "SELECT SUM(s.rate) FILTER (WHERE a.id = 2), AVG(s.rate) FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id"
    )

    assert [f.aggregate for f in _fanouts(sql, profiles)] == ["AVG(s.rate)"]


CONDITIONED_OWNER_SUMS = [
    "SELECT SUM(CASE WHEN a.qty > 0 THEN s.rate END) FROM suppliers s "
    "JOIN asn a ON a.supplier_id = s.id",
    "SELECT SUM(IIF(a.qty > 0, s.rate, 0)) FROM suppliers s "
    "JOIN asn a ON a.supplier_id = s.id",
    "SELECT SUM(s.rate) FILTER (WHERE a.qty > 0) FROM suppliers s "
    "JOIN asn a ON a.supplier_id = s.id",
    "SELECT SUM(s.rate) FROM suppliers s JOIN asn a ON a.supplier_id = s.id "
    "WHERE a.qty > 0",
]


@pytest.mark.parametrize("sql", CONDITIONED_OWNER_SUMS)
def test_a_condition_that_keeps_every_detail_row_is_refused(
    db: sqlite3.Connection, profiles: dict[str, KeyProfile], sql: str
) -> None:
    """Each sums every supplier's rate once per ASN: 620, not 60."""
    assert [(f.detail, f.key) for f in _fanouts(sql, profiles)] == [
        ("asn", "supplier_id")
    ]
    (total,) = db.execute(sql).fetchone()
    assert total == sum(RATES[s] * c for s, c in ASNS_PER_SUPPLIER.items()) == 620
    assert sum(RATES.values()) == 60


@pytest.mark.parametrize(
    "condition",
    [
        # Several rows of one supplier: ids 2 and 3 are both supplier 2's.
        "a.id IN (2, 3)",
        # Ranges and validity windows may overlap: not provably one row.
        "a.id BETWEEN 2 AND 2",
        "a.qty <= 3 AND a.id > 2",
        # Equal to one value, but on a column that repeats.
        "a.supplier_id = 3",
        # A subquery that reads the row's own non-key column: one value per row.
        "a.id = (SELECT MAX(a2.id) FROM asn a2 WHERE a2.qty = a.qty)",
    ],
)
def test_a_condition_that_does_not_prove_one_row_keeps_the_report(
    profiles: dict[str, KeyProfile], condition: str
) -> None:
    sql = (
        "SELECT SUM(s.rate) FROM suppliers s JOIN asn a ON a.supplier_id = s.id "
        f"WHERE {condition}"
    )

    assert [(f.detail, f.key) for f in _fanouts(sql, profiles)] == [
        ("asn", "supplier_id")
    ]


def test_every_column_of_a_composite_key_beside_the_join_pins_one_row(
    profiles: dict[str, KeyProfile],
) -> None:
    lines = KeyProfile(pk=("supplier_id", "qty"), repeats=frozenset({"supplier_id"}))
    lookup = {**profiles, "asn": lines}
    base = "SELECT SUM(s.rate) FROM suppliers s JOIN asn a ON a.supplier_id = s.id "

    assert _fanouts(base + "WHERE a.qty = 3", lookup) == []
    assert [f.detail for f in _fanouts(base + "WHERE a.qty > 3", lookup)] == ["asn"]


def test_grouping_by_a_cast_key_does_not_spare_it(
    profiles: dict[str, KeyProfile],
) -> None:
    sql = (
        "SELECT SUM(s.rate) FROM suppliers s JOIN asn a ON a.supplier_id = s.id "
        "GROUP BY CAST(a.id AS VARCHAR(1))"
    )

    assert [f.detail for f in _fanouts(sql, profiles)] == ["asn"]


def test_join_using_is_read(profiles: dict[str, KeyProfile]) -> None:
    sql = "SELECT SUM(sr.share) FROM sourcing sr JOIN asn a USING (supplier_id)"

    assert [(f.detail, f.key) for f in _fanouts(sql, profiles)] == [
        ("asn", "supplier_id")
    ]


def test_message_says_how_to_fix_it(profiles: dict[str, KeyProfile]) -> None:
    (found,) = _fanouts(GROUPED_OWNER_SUM, profiles)

    text = found.describe()
    assert "SUM(s.rate) reads suppliers rows" in text
    assert "a.supplier_id" in text
    assert "grouped by supplier_id before joining it" in text
    assert "count the distinct values of its key" in text


# -- accepted: owner-grain and pre-aggregated queries ------------------------


def _rate(supplier: int) -> tuple:
    return (RATES[supplier],)


def _rate_and_qty(supplier: int) -> tuple:
    return (RATES[supplier], _qty_total(supplier))


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        # The owner's value, projected at its own grain.
        ("SELECT s.id, s.rate FROM suppliers s", _rate),
        # Detail pre-aggregated in a CTE, then joined one row per owner.
        (
            "WITH q AS (SELECT supplier_id, SUM(qty) AS qty FROM asn "
            "GROUP BY supplier_id) "
            "SELECT s.id, s.rate, q.qty FROM suppliers s "
            "JOIN q ON q.supplier_id = s.id",
            _rate_and_qty,
        ),
        # The same in a subquery, summed again outside.
        (
            "SELECT s.id, SUM(s.rate), SUM(q.qty) FROM suppliers s JOIN "
            "(SELECT supplier_id, SUM(qty) AS qty FROM asn GROUP BY supplier_id) q "
            "ON q.supplier_id = s.id GROUP BY s.id",
            _rate_and_qty,
        ),
        # Each detail aggregated on its own, then joined at the owner grain.
        (
            "WITH q AS (SELECT supplier_id, SUM(qty) AS qty FROM asn "
            "GROUP BY supplier_id), "
            "r AS (SELECT supplier_id, SUM(share) AS share FROM sourcing "
            "GROUP BY supplier_id) "
            "SELECT s.id, SUM(s.rate), SUM(q.qty), SUM(r.share) FROM suppliers s "
            "JOIN q ON q.supplier_id = s.id JOIN r ON r.supplier_id = s.id "
            "GROUP BY s.id",
            lambda supplier: (*_rate_and_qty(supplier), 100.0),
        ),
        # A detail measure through a join on the owner's unique key.
        (
            "SELECT s.id, s.rate, SUM(a.qty) FROM asn a "
            "JOIN suppliers s ON s.id = a.supplier_id GROUP BY s.id, s.rate",
            _rate_and_qty,
        ),
        # A one-to-one join.
        (
            "SELECT s.id, SUM(s.rate) FROM suppliers s "
            "JOIN contracts c ON c.supplier_id = s.id GROUP BY s.id",
            _rate,
        ),
    ],
)
def test_owner_grain_and_pre_aggregation_pass_with_the_oracle_values(
    db: sqlite3.Connection,
    profiles: dict[str, KeyProfile],
    sql: str,
    expected: Callable[[int], tuple],
) -> None:
    assert _fanouts(sql, profiles) == []
    rows = _rows(db, sql)
    assert rows == {supplier: expected(supplier) for supplier in ASNS_PER_SUPPLIER}


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(DISTINCT s.id) FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id",
        "SELECT SUM(DISTINCT s.rate) FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id",
        "SELECT COUNT(*) FROM suppliers s JOIN asn a ON a.supplier_id = s.id",
        "SELECT COUNT(a.id) FROM suppliers s JOIN asn a ON a.supplier_id = s.id",
        "SELECT MAX(s.rate) FROM suppliers s JOIN asn a ON a.supplier_id = s.id",
        # Detail and owner measure together: the detail row is the grain.
        "SELECT SUM(a.qty * s.rate) FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id",
        # A window does not collapse rows.
        "SELECT a.id, SUM(s.rate) OVER () FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id",
        # Grouped by the detail's unique key: one detail row per group.
        "SELECT a.id, SUM(s.rate) FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id GROUP BY a.id",
        "SELECT a.id, SUM(s.rate) FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id GROUP BY 1",
        # A unique column of the joined table set to one value: one row at most.
        "SELECT SUM(s.rate) FROM suppliers s JOIN asn a ON a.supplier_id = s.id "
        "AND a.qty = 3",
        "SELECT SUM(s.rate) FROM suppliers s JOIN asn a ON a.supplier_id = s.id "
        "WHERE a.id IN (2)",
        "SELECT SUM(s.rate) FILTER (WHERE a.id = 2) FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id",
        "SELECT SUM(CASE WHEN a.qty > 0 THEN s.rate END) FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id WHERE a.id = 2",
        # A correlated subquery that picks the latest row per owner.
        "SELECT SUM(s.rate) FROM suppliers s JOIN asn a ON a.supplier_id = s.id "
        "WHERE a.id = (SELECT MAX(a2.id) FROM asn a2 "
        "WHERE a2.supplier_id = a.supplier_id)",
        # A join on two columns: the pair may be unique.
        "SELECT SUM(s.rate) FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id AND a.qty = s.rate",
        # Semi-joins do not repeat rows.
        "SELECT SUM(s.rate) FROM suppliers s "
        "WHERE s.id IN (SELECT supplier_id FROM asn)",
        # Correlated scalar subquery at the owner grain.
        "SELECT s.id, (SELECT SUM(a.qty) FROM asn a "
        "WHERE a.supplier_id = s.id) FROM suppliers s",
    ],
)
def test_shapes_that_do_not_repeat_rows_pass(
    profiles: dict[str, KeyProfile], sql: str
) -> None:
    assert _fanouts(sql, profiles) == []


def test_grouped_by_detail_key_keeps_the_owner_value(db: sqlite3.Connection) -> None:
    rows = _rows(
        db,
        "SELECT a.id, SUM(s.rate), s.id FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id GROUP BY a.id",
    )

    assert all(rate == RATES[supplier] for rate, supplier in rows.values())


# -- unknown uniqueness passes -----------------------------------------------


def test_no_profile_passes() -> None:
    assert _fanouts(GROUPED_OWNER_SUM, {}) == []


def test_unmeasured_join_column_passes(profiles: dict[str, KeyProfile]) -> None:
    unmeasured = dict(profiles)
    unmeasured["asn"] = KeyProfile.from_catalog(
        {"pk": ["id"], "columns": {"supplier_id": (False, None)}}
    )

    assert _fanouts(GROUPED_OWNER_SUM, unmeasured) == []


def test_unique_join_column_passes(profiles: dict[str, KeyProfile]) -> None:
    unique = dict(profiles)
    unique["asn"] = KeyProfile.from_catalog(
        {"pk": ["id"], "columns": {"supplier_id": (True, 1.0)}}
    )

    assert _fanouts(GROUPED_OWNER_SUM, unique) == []


def test_ambiguous_unqualified_column_passes(profiles: dict[str, KeyProfile]) -> None:
    sql = "SELECT SUM(id) FROM suppliers s JOIN asn a ON a.supplier_id = s.id"

    assert _fanouts(sql, profiles) == []


@pytest.mark.parametrize("count_enabled", [False, True])
def test_partial_profile_failure_keeps_independent_warning(
    profiles: dict[str, KeyProfile],
    monkeypatch: pytest.MonkeyPatch,
    count_enabled: bool,
) -> None:
    monkeypatch.setenv(
        "TEXT_TO_SQL_REACT_ENTITY_COUNT_CHECK", str(count_enabled).lower()
    )
    failing = "suppliers" if count_enabled else "contracts"

    def profile(name: str, schema: str | None) -> KeyProfile | None:
        if name == failing:
            raise RuntimeError("profile unavailable")
        return profiles[name]

    monkeypatch.setattr(fanout, "key_profiles", lambda *_: profile)
    ctx = ToolContext(connectors=[], question="How many suppliers are there?")
    sql = (
        "SELECT COUNT(s.id) FROM suppliers s JOIN asn a ON s.id = a.supplier_id"
        if count_enabled
        else "SELECT SUM(c.supplier_id) FROM suppliers s JOIN asn a ON s.id = a.supplier_id "
        "LEFT JOIN contracts c ON s.id = c.supplier_id WHERE c.terms IS NULL"
    )
    found = fanout.safe_find_fanouts(sqlglot.parse_one(sql), CATALOG, ctx, None)
    assert [(f.detail, f.entity_count) for f in found] == [("asn", False)]


def test_failing_profile_lookup_finds_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object) -> None:
        raise RuntimeError("store down")

    monkeypatch.setattr(fanout, "key_profiles", lambda *_: broken)
    statement = sqlglot.parse_one(GROUPED_OWNER_SUM, read="sqlite")

    ctx = ToolContext(connectors=[])
    assert fanout.safe_find_fanouts(statement, CATALOG, ctx, None) == []


# -- submit and run_sql ------------------------------------------------------


@pytest.fixture
def ctx(
    monkeypatch: pytest.MonkeyPatch, profiles: dict[str, KeyProfile]
) -> ToolContext:
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: CATALOG)
    monkeypatch.setattr(
        fanout,
        "key_profiles",
        lambda *_: lambda table, _schema: profiles.get(table.lower()),
    )
    context = ToolContext(connectors=[SQLiteConnector(SCRIPT)])
    for name in TABLES:
        context.show_table(None, name)
    return context


PRE_AGGREGATED = (
    "SELECT s.id, s.rate FROM suppliers s JOIN "
    "(SELECT supplier_id FROM asn GROUP BY supplier_id) q ON q.supplier_id = s.id"
)


def test_submit_refuses_once_then_accepts_the_same_sql(ctx: ToolContext) -> None:
    observation, submission = loop.submit(ctx, GROUPED_OWNER_SUM, "x")

    assert submission is None
    assert observation.startswith("Not accepted. A join repeats")
    assert "submit this version again unchanged" in observation

    observation, submission = loop.submit(ctx, GROUPED_OWNER_SUM, "x")

    assert observation == "Accepted."
    assert submission is not None


def test_refusal_says_how_to_resend_through_run_sql(ctx: ToolContext) -> None:
    resubmit = "run this version with final=true"

    observation, _ = loop.submit(ctx, GROUPED_OWNER_SUM, "x", resubmit=resubmit)

    assert observation.endswith(f"{resubmit} again unchanged.")


def test_submit_accepts_a_fixed_query_first_time(ctx: ToolContext) -> None:
    assert loop.submit(ctx, GROUPED_OWNER_SUM, "x")[1] is None

    observation, submission = loop.submit(ctx, PRE_AGGREGATED, "x")

    assert observation == "Accepted."
    assert submission is not None


def test_run_sql_runs_and_adds_a_note(ctx: ToolContext) -> None:
    text = run_sql_module.run_sql(ctx, GROUPED_OWNER_SUM)

    assert text.startswith("3 rows")
    assert "Note: a join repeats the rows an aggregate adds up" in text
    assert "Note:" not in run_sql_module.run_sql(ctx, PRE_AGGREGATED)
    # A note is not a refusal: submit still refuses the query once.
    assert loop.submit(ctx, GROUPED_OWNER_SUM, "x")[1] is None


def test_disabling_fanout_skips_profiling_and_both_guard_outputs(
    ctx: ToolContext,
    profiles: dict[str, KeyProfile],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    findings = _fanouts(GROUPED_OWNER_SUM, profiles)
    monkeypatch.setenv("TEXT_TO_SQL_REACT_FANOUT_CHECK", "false")

    def unexpected_lookup(*_args: object) -> None:
        pytest.fail("disabled fanout must not load key profiles")

    monkeypatch.setattr(fanout, "key_profiles", unexpected_lookup)
    assert "Note:" not in run_sql_module.run_sql(ctx, GROUPED_OWNER_SUM)
    observation, submission = loop.submit(ctx, GROUPED_OWNER_SUM, "x")
    assert observation == "Accepted."
    assert submission is not None

    # Keep the public output helpers quiet even with precomputed findings.
    assert fanout.run_sql_hint(findings, 1000) == ""
    assert fanout.submit_refusal(ctx, findings, GROUPED_OWNER_SUM) is None
    assert not ctx.fanout_refused


def test_run_sql_note_fits_the_observation_limit(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows are clipped to leave room for the note, not the note dropped."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "400")
    sql = (
        "SELECT a.qty % 11 AS bucket, SUM(s.rate), MAX(s.name) FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id GROUP BY a.qty % 11"
    )

    text = run_sql_module.run_sql(ctx, sql)

    assert len(text) == 400
    assert text.startswith("11 rows")
    assert "…\n\nNote: a join repeats" in text


def test_two_findings_stay_within_a_small_limit(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "600")
    sql = (
        "SELECT s.id, SUM(sr.share), SUM(a.qty) FROM suppliers s "
        "LEFT JOIN sourcing sr ON sr.supplier_id = s.id "
        "LEFT JOIN asn a ON a.supplier_id = s.id GROUP BY s.id"
    )

    text = run_sql_module.run_sql(ctx, sql)

    assert len(text) <= 600
    assert text.startswith("3 rows")
    assert "Note: a join repeats" in text


def test_a_result_clipped_for_the_note_is_saved_for_grep(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows that fit alone but not beside the note go to a page, not nowhere."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_GREP", "true")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "400")
    sql = (
        "SELECT a.qty % 11 AS bucket, SUM(s.rate), MAX(s.name) FROM suppliers s "
        "JOIN asn a ON a.supplier_id = s.id GROUP BY a.qty % 11"
    )

    text = run_sql_module.run_sql(ctx, sql)

    assert len(text) <= 400
    assert "Saved as page 1" in text.splitlines()[0]
    assert len(ctx.pages[0]) == 11


def test_episode_fixes_the_query_after_the_refusal(ctx: ToolContext) -> None:
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[call("submit", "1", sql=GROUPED_OWNER_SUM, response="x")],
            ),
            AIMessage(
                content="",
                tool_calls=[call("submit", "2", sql=PRE_AGGREGATED, response="x")],
            ),
        ]
    )

    result = loop.run_episode(model, ctx, "What is each supplier's rate?")

    assert result.reason == "submitted"
    assert result.submission.sql == PRE_AGGREGATED
    refusal = [t for t in result.trajectory if t["role"] == "tool"][0]["content"]
    assert "asn" in refusal


def test_the_last_answer_attempt_is_not_refused(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal there would end the episode with no answer at all."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_TOOL_CALLS", "1")
    monkeypatch.setattr(loop, "retrieve", lambda *_a, **_k: "TABLES")
    model = ScriptedModel(
        [
            AIMessage(content="", tool_calls=[call("retrieve", "1", query="a")]),
            AIMessage(
                content="",
                tool_calls=[call("submit", "2", sql=GROUPED_OWNER_SUM, response="x")],
            ),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted"
    assert result.submission.sql == GROUPED_OWNER_SUM


def test_the_draft_submitted_for_the_model_is_not_refused(ctx: ToolContext) -> None:
    """run_sql only notes a fanout, and the draft has no turn to be resent in."""
    ctx.can_run_queries = lambda: ctx.sql_runs < 1
    model = ScriptedModel(
        [
            AIMessage(
                content="", tool_calls=[call("run_sql", "1", sql=GROUPED_OWNER_SUM)]
            ),
            AIMessage(content="Stuck."),
        ]
    )

    result = loop.run_episode(model, ctx, "q")

    assert result.reason == "submitted_draft"
    assert result.submission.sql == GROUPED_OWNER_SUM


# The same measured join can correctly answer a different question.
ORDER_ROWS = """PRAGMA foreign_keys = ON;
CREATE TABLE orders (id INTEGER PRIMARY KEY, zone TEXT);
CREATE TABLE lines (line_no INTEGER PRIMARY KEY, order_ref INTEGER REFERENCES orders(id), status TEXT);
INSERT INTO orders VALUES (1, 'A'), (2, 'A'), (3, 'B');
INSERT INTO lines VALUES (11, 1, 'open'), (12, 1, 'open'), (13, 2, 'open'), (14, 3, 'closed');
"""
JOINED = " FROM orders o JOIN lines l ON l.order_ref = o.id WHERE l.status = 'open'"


@pytest.fixture
def orders(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    tables = {"orders": ["id", "zone"], "lines": ["line_no", "order_ref", "status"]}
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(ORDER_ROWS)
        profiles = _profiles_from(db, tables)
    catalog = FakeCatalog(tables)
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    monkeypatch.setattr(empty_result, "catalog_for", lambda *_: catalog)
    monkeypatch.setattr(
        fanout,
        "key_profiles",
        lambda *_: lambda table, _schema: profiles.get(table.lower()),
    )
    ctx = ToolContext(connectors=[SQLiteConnector(ORDER_ROWS)])
    for name in tables:
        ctx.show_table(None, name)
    ctx.question = "Count orders with an open line."
    return ctx


@pytest.mark.parametrize("argument", ["*", "o.id", "l.line_no", "1"])
def test_order_count_stays_at_order_grain_on_retry(
    orders: ToolContext, argument: str
) -> None:
    sql = f"SELECT COUNT({argument}) AS n" + JOINED
    for _ in range(2):
        message, submission = loop.submit(orders, sql, "x")
        assert submission is None
        assert "orders" in message and "l.order_ref" in message
        assert "again unchanged" not in message
    _, fixed = loop.submit(orders, "SELECT COUNT(DISTINCT o.id) AS n" + JOINED, "x")
    assert fixed.db_response.result == ['[{"n":2}]']


@pytest.mark.parametrize(
    "question",
    [
        "How many orders have at least one open line, counting each order only once?",
        "Count orders with open lines counting each order once.",
        "How many orders have open lines? Count each order only once.",
        "Count orders with open lines. Count each order once.",
        "Count orders with open rather than closed lines.",
        "How many orders have open rather than closed lines, counting each order once?",
    ],
)
@pytest.mark.parametrize("enabled", ["false", "true"])
def test_count_each_parent_once(
    orders: ToolContext, question: str, enabled: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ENTITY_COUNT_CHECK", enabled)
    orders.question = question
    for _ in range(2):
        message, answer = loop.submit(orders, "SELECT COUNT(*) AS n" + JOINED, "x")
        if enabled == "true":
            assert answer is None
            assert "l.order_ref" in message and "again unchanged" not in message
        else:
            assert answer.db_response.result == ['[{"n":3}]']
    _, fixed = loop.submit(orders, "SELECT COUNT(DISTINCT o.id) AS n" + JOINED, "x")
    assert fixed.db_response.result == ['[{"n":2}]']


@pytest.mark.parametrize(
    "question",
    [
        "Count open lines.",
        "Count orders with open lines, counting each line only once.",
        "Count orders and lines, counting each order once.",
        "Count orders with open lines and count lines, counting each order once.",
        "Count orders with open lines without counting each order once.",
        "How many orders with open lines, counting each order once rather than counting each order once?",
        "Count orders with open lines by joined row rather than counting each order once.",
        "Count orders with open lines. Count lines, counting each order once.",
        "Count orders with open lines once per line, counting each order once.",
        "Count orders with open lines, counting each order once per line.",
        "How many rows match?",
        "Count order lines.",
        "How many orders per line?",
        "Count orders and lines.",
        "Count orders with an open line once per matching line.",
        "Count orders with open lines, including duplicates.",
        "How many lines are open?",
        "Count orders with open lines. Count each match separately.",
        "How many orders have open lines? Count each line once.",
        "How many orders are related to another order? Count each order once.",
        "How many orders are related to this invoice? Count each order once.",
        "How many orders have a related order in lines? Count each order once.",
        "How many orders have open lines? Do not count each order once.",
        "How many orders have open lines? Count each order once per matching line.",
        "Count orders with open lines. Count lines too. Count each order once.",
        "How many orders have open lines? Count each order once. Include repeats.",
        "",
    ],
)
@pytest.mark.parametrize("count_check", ["false", "true"])
def test_unbound_or_detail_count_keeps_all_rows(
    orders: ToolContext,
    question: str,
    count_check: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ENTITY_COUNT_CHECK", count_check)
    orders.question = question
    _, answer = loop.submit(orders, "SELECT COUNT(*) AS n" + JOINED, "x")
    assert answer.db_response.result == ['[{"n":3}]']


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT COUNT(*) AS n FROM orders o WHERE EXISTS "
            "(SELECT 1 FROM lines l WHERE l.order_ref = o.id AND l.status = 'open')",
            2,
        ),
        (
            "SELECT COUNT(*) AS n FROM orders o JOIN "
            "(SELECT order_ref FROM lines WHERE status = 'open' GROUP BY order_ref) l "
            "ON l.order_ref = o.id",
            2,
        ),
        ("SELECT COUNT(*) AS n" + JOINED + " AND l.line_no = 11", 1),
    ],
)
def test_count_with_one_row_per_order(
    orders: ToolContext, query: str, expected: int
) -> None:
    _, answer = loop.submit(orders, query, "x")
    assert answer.db_response.result == [f'[{{"n":{expected}}}]']


@pytest.mark.parametrize(
    "question",
    [
        "How many orders are there by zone with open lines?",
        "How many orders are there with open lines by zone?",
        "How many orders have open rather than closed lines by zone?",
        "Count orders by zone with open lines. Count each order once.",
        "How many orders have open lines by zone? Count each order once.",
        "Count orders by zone with open lines, counting each order once.",
    ],
)
def test_grouped_order_count_with_filter(orders: ToolContext, question: str) -> None:
    orders.question = question
    sql = "SELECT o.zone, COUNT({arg}) AS n" + JOINED + " GROUP BY o.zone"
    for _ in range(2):
        _, answer = loop.submit(orders, sql.format(arg="*"), "x")
        assert answer is None
    _, fixed = loop.submit(orders, sql.format(arg="DISTINCT o.id"), "x")
    assert fixed.db_response.result == ['[{"zone":"A","n":2}]']


@pytest.mark.parametrize(
    ("question", "enabled"),
    [
        ("How many lines are there by zone with status open?", "true"),
        ("How many orders are there by zone code with open lines?", "true"),
        (
            "Count orders by zone with lines for another order. Count each order once.",
            "true",
        ),
        ("Count orders by zone with open invoices. Count each order once.", "true"),
        ("How many orders are there by zone with open lines?", "false"),
    ],
)
def test_grouped_count_keeps_detail_rows(
    orders: ToolContext, question: str, enabled: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ENTITY_COUNT_CHECK", enabled)
    orders.question = question
    sql = "SELECT o.zone, COUNT(*) AS n" + JOINED + " GROUP BY o.zone"
    for _ in range(2):
        _, answer = loop.submit(orders, sql, "x")
        assert answer.db_response.result == ['[{"zone":"A","n":3}]']


GROUPED_COUNT = (
    "SELECT s.name, COUNT({argument}) AS n FROM suppliers s "
    "JOIN asn a ON a.supplier_id = s.id GROUP BY s.name ORDER BY s.name"
)


@pytest.mark.parametrize("argument", ["*", "1", "s.id", "a.id"])
@pytest.mark.parametrize(
    "question",
    [
        "Count suppliers by name.",
        "Count suppliers by name, counting each supplier once.",
    ],
)
def test_grouped_parent_count_needs_repair_on_retry(
    ctx: ToolContext, db: sqlite3.Connection, argument: str, question: str
) -> None:
    ctx.question = question
    sql = GROUPED_COUNT.format(argument=argument)
    assert _rows(db, sql) == {f"s{k}": (v,) for k, v in ASNS_PER_SUPPLIER.items()}
    for _ in range(2):
        _, answer = loop.submit(ctx, sql, "x")
        assert answer is None
    repaired = GROUPED_COUNT.format(argument="DISTINCT s.id")
    _, fixed = loop.submit(ctx, repaired, "x")
    assert fixed.db_response.result == [
        '[{"name":"s1","n":1},{"name":"s2","n":1},{"name":"s3","n":1}]'
    ]


@pytest.mark.parametrize(
    ("question", "enabled"),
    [
        ("Count suppliers by name.", "false"),
        ("Count asn by name.", "true"),
        ("Count suppliers once per matching asn by name.", "true"),
        ("Count suppliers by rate.", "true"),
    ],
)
def test_grouped_count_requires_opt_in_and_explicit_parent_dimension(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, question: str, enabled: str
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ENTITY_COUNT_CHECK", enabled)
    ctx.question = question
    sql = GROUPED_COUNT.format(argument="*")
    for _ in range(2):
        _, answer = loop.submit(ctx, sql, "x")
        assert answer.db_response.result == [
            '[{"name":"s1","n":1},{"name":"s2","n":2},{"name":"s3","n":19}]'
        ]


def test_supplier_count_repaired_during_episode(ctx: ToolContext) -> None:
    join = " FROM asn a JOIN suppliers s ON s.id = a.supplier_id"
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    call(
                        "submit",
                        str(i),
                        sql=f"SELECT COUNT({arg}) AS n" + join,
                        response="x",
                    )
                ],
            )
            for i, arg in enumerate(("*", "s.id", "DISTINCT s.id"))
        ]
    )
    result = loop.run_episode(model, ctx, "How many suppliers have an ASN?")
    assert result.submission.db_response.result == ['[{"n":3}]']
    assert len(model.seen) == 3


def test_order_count_does_not_infer_a_key(
    orders: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    profiles = {
        "orders": KeyProfile(unique=frozenset({"id"})),
        "lines": KeyProfile(repeats=frozenset({"order_ref"})),
    }
    monkeypatch.setattr(fanout, "key_profiles", lambda *_: lambda t, _: profiles[t])
    assert loop.submit(orders, "SELECT COUNT(*) AS n" + JOINED, "x")[1] is not None


@pytest.mark.parametrize("argument", ["*", "o.id", "1"])
@pytest.mark.parametrize(
    "condition",
    [
        "l.line_no IS NULL",
        "l.order_ref IS NULL",
        "(l.order_ref IS NULL AND o.id > 0)",
        "o.id > 0 AND (l.line_no IS NULL)",
    ],
)
@pytest.mark.parametrize("count_check", ["false", "true"])
def test_left_anti_count_passes_first_and_retry(
    orders: ToolContext,
    argument: str,
    condition: str,
    count_check: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ENTITY_COUNT_CHECK", count_check)
    orders.question = "Count orders with no open lines."
    sql = (
        f"SELECT COUNT({argument}) AS n FROM orders o LEFT JOIN lines l "
        "ON l.order_ref = o.id AND l.status = 'open' "
        f"WHERE {condition}"
    )
    for _ in range(2):
        message, answer = loop.submit(orders, sql, "x")
        assert message == "Accepted."
        assert answer.db_response.result == ['[{"n":1}]']


@pytest.mark.parametrize(
    "condition",
    [
        "l.status IS NULL",
        "l.line_no IS NULL OR o.id = 1",
        "(l.order_ref IS NULL OR l.status = 'open') AND o.id > 0",
    ],
)
def test_nullable_nonkey_and_or_do_not_prove_anti_join(
    orders: ToolContext, condition: str
) -> None:
    sql = (
        "SELECT COUNT(*) AS n FROM orders o LEFT JOIN lines l "
        f"ON l.order_ref = o.id WHERE {condition}"
    )
    for _ in range(2):
        assert loop.submit(orders, sql, "x")[1] is None


@pytest.mark.parametrize("key", ["id", "supplier_id"])
def test_anti_join_spares_only_its_own_source(
    profiles: dict[str, KeyProfile], key: str
) -> None:
    sql = (
        "SELECT SUM(s.rate) FROM suppliers s "
        "LEFT JOIN asn a ON a.supplier_id = s.id "
        "JOIN sourcing sr ON sr.supplier_id = s.id "
        f"WHERE a.{key} IS NULL"
    )
    assert [f.detail for f in _fanouts(sql, profiles)] == ["sourcing"]


def test_profiled_unique_nullable_column_does_not_prove_anti_join(
    profiles: dict[str, KeyProfile],
) -> None:
    sql = (
        "SELECT SUM(s.rate) FROM suppliers s "
        "LEFT JOIN asn a ON a.supplier_id = s.id WHERE a.qty IS NULL"
    )
    assert "qty" in profiles["asn"].unique
    assert [f.detail for f in _fanouts(sql, profiles)] == ["asn"]


@pytest.mark.parametrize("setting", [None, "false", "true"])
def test_entity_count_opt_in_preserves_ordinary_fanout(
    orders: ToolContext,
    profiles: dict[str, KeyProfile],
    monkeypatch: pytest.MonkeyPatch,
    setting: str | None,
) -> None:
    if setting is None:
        monkeypatch.delenv("TEXT_TO_SQL_REACT_ENTITY_COUNT_CHECK", raising=False)
    else:
        monkeypatch.setenv("TEXT_TO_SQL_REACT_ENTITY_COUNT_CHECK", setting)
    sql = "SELECT COUNT(*) AS n" + JOINED
    for _ in range(2):
        message, answer = loop.submit(orders, sql, "x")
        if setting == "true":
            assert answer is None
            assert "again unchanged" not in message
        else:
            assert answer.db_response.result == ['[{"n":3}]']
    orders.last_answer_attempt = True
    assert loop.submit(orders, sql, "x")[1] is not None

    # The count switch must not disable ordinary grouped aggregate controls.
    orders.last_answer_attempt = False
    findings = _fanouts(GROUPED_OWNER_SUM, profiles)
    assert findings and not any(f.entity_count for f in findings)
    assert fanout.submit_refusal(orders, findings, GROUPED_OWNER_SUM) is not None
    assert fanout.submit_refusal(orders, findings, GROUPED_OWNER_SUM) is None
    assert fanout.run_sql_hint(findings, 1000)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("join", ["JOIN", "LEFT JOIN"])
def test_filtered_single_match_already_run(
    orders: ToolContext, grouped: bool, join: str
) -> None:
    orders.question = "Count orders with closed lines" + (" by zone" if grouped else "")
    sql = "SELECT COUNT(*) AS n" + (", o.zone" if grouped else "")
    sql += JOINED.replace("open", "closed").replace("JOIN", join)
    if grouped:
        sql += " GROUP BY o.zone"
    assert "l.order_ref" not in run_sql_module.run_sql(orders, sql)
    _, answer = loop.submit(orders, sql, "x")
    assert answer.db_response.result == [
        '[{"n":1,"zone":"B"}]' if grouped else '[{"n":1}]'
    ]
    # A different filter cannot borrow this result.
    assert loop.submit(orders, sql.replace("closed", "open"), "x")[1] is None


@pytest.mark.parametrize(
    "sources",
    [
        "orders o RIGHT JOIN lines l",
        "orders o FULL JOIN lines l",
        "lines l LEFT JOIN orders o",
    ],
)
def test_cached_single_detail_is_not_one_parent(
    orders: ToolContext, sources: str
) -> None:
    # The closed line survives the join, but its order does not.
    orders.question = "Count orders with closed lines."
    sql = (
        f"SELECT COUNT(*) AS n FROM {sources} ON l.order_ref = o.id "
        "AND o.zone = 'A' WHERE l.status = 'closed'"
    )
    note = run_sql_module.run_sql(orders, sql)
    assert note.startswith("1 rows\nn\n1") and "l.order_ref" in note
    assert loop.submit(orders, sql)[1] is None
    assert len(orders.connectors[0].executed) == 1
    _, fixed = loop.submit(orders, sql.replace("COUNT(*)", "COUNT(DISTINCT o.id)"))
    assert fixed.db_response.result == ['[{"n":0}]']


def test_direct_count_checks_empty_filter_before_persistent_refusal(
    orders: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "true")
    connector = orders.connectors[0]
    connector.supports_statement_timeout = True
    sql = "SELECT COUNT(*) AS n" + JOINED.replace("open", "OPEN")
    message, answer = loop.submit(orders, sql)
    assert answer is None and "matches no row of lines" in message
    assert "'open'" in message and "l.order_ref" in message
    assert "submit this version again" not in message
    assert len(connector.executed) == 3  # submitted query, filter alone, stored case
    assert all("LIMIT" in probe for probe in connector.executed[1:])
    message, answer = loop.submit(orders, sql)
    assert answer is None and "l.order_ref" in message
    assert len(connector.executed) == 3
    # Correcting the case alone still counts matching lines.
    for _ in range(2):
        message, answer = loop.submit(orders, "SELECT COUNT(*) AS n" + JOINED)
        assert answer is None and "l.order_ref" in message
    assert len(connector.executed) == 4


@pytest.mark.parametrize(
    "blocked", ["grading", "disabled", "uncapped", "charged", "budget", "no_sql"]
)
def test_count_refusal_does_not_run_without_probe_permission(
    orders: ToolContext, monkeypatch: pytest.MonkeyPatch, blocked: str
) -> None:
    monkeypatch.setenv(
        "TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", str(blocked != "disabled")
    )
    connector = orders.connectors[0]
    connector.supports_statement_timeout = blocked != "uncapped"
    if blocked == "grading":
        orders.submit_sql = lambda _: pytest.fail("unexpected grading")
    if blocked == "charged":
        orders.cost_status = lambda: "charged"
    if blocked == "budget":
        orders.can_run_queries = lambda: False
    if blocked == "no_sql":
        orders.calculation_answers = False
    sql = "SELECT COUNT(*) AS n" + JOINED.replace("open", "OPEN")
    message, answer = loop.submit(orders, sql)
    assert answer is None and "l.order_ref" in message
    assert not connector.executed


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(o.id) AS n" + JOINED,
        "SELECT COUNT(*) AS n" + JOINED.split(" WHERE")[0],
        "SELECT COUNT(*) AS n" + JOINED.replace("= 'open'", "IS NULL"),
    ],
)
def test_count_refusal_skips_execution_without_a_probe_candidate(
    orders: ToolContext, sql: str
) -> None:
    connector = orders.connectors[0]
    connector.supports_statement_timeout = True
    message, answer = loop.submit(orders, sql)
    assert answer is None and "l.order_ref" in message
    assert not connector.executed


@pytest.mark.parametrize("argument", ["o.id", "1"])
def test_count_retry_can_diagnose_a_missing_literal(
    orders: ToolContext, monkeypatch: pytest.MonkeyPatch, argument: str
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "true")
    connector = orders.connectors[0]
    connector.supports_statement_timeout = True
    sql = f"SELECT COUNT({argument}) AS n" + JOINED.replace("open", "OPEN")
    assert loop.submit(orders, sql)[1] is None
    assert not connector.executed
    message, answer = loop.submit(orders, sql)
    assert answer is None and "matches no row of lines" in message
    assert "'open'" in message and "l.order_ref" in message
    assert loop.submit(orders, sql)[1] is None
    assert len(connector.executed) == 3


@pytest.mark.parametrize("recover", [True, False])
def test_count_filter_diagnostic_retries_only_one_execution_error(
    orders: ToolContext, monkeypatch: pytest.MonkeyPatch, recover: bool
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "true")
    connector = orders.connectors[0]
    connector.supports_statement_timeout = True
    sql = "SELECT COUNT(*) AS n" + JOINED.replace("open", "OPEN")
    execute = connector.execute
    attempts = []

    def flaky(query: str, **kwargs: Any) -> Any:
        if query == sql:
            attempts.append(query)
            if not recover or len(attempts) == 1:
                raise TimeoutError("unavailable")
        return execute(query, **kwargs)

    monkeypatch.setattr(connector, "execute", flaky)
    assert "unavailable" in loop.submit(orders, sql)[0]
    message, answer = loop.submit(orders, sql)
    assert answer is None
    assert ("matches no row of lines" if recover else "unavailable") in message
    assert "l.order_ref" in loop.submit(orders, sql)[0]
    assert len(attempts) == 2


def test_grading_does_not_probe_a_cached_zero_count(
    orders: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "true")
    connector = orders.connectors[0]
    connector.supports_statement_timeout = True
    sql = "SELECT COUNT(*) AS n" + JOINED.replace("open", "OPEN")
    run_sql_module.run_sql(orders, sql)
    orders.submit_sql = lambda _: pytest.fail("unexpected grading")
    loop.submit(orders, sql)
    assert len(connector.executed) == 1


def test_count_repair_gets_independent_feedback(
    orders: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_REQUIREMENTS_CHECK", "true")
    orders.requirements = [Requirement(kind="value", phrase="open", value="open")]
    sql = "SELECT COUNT(*) AS n" + JOINED.replace("open", "closed")
    message, answer = loop.submit(orders, sql, "x")
    assert answer is None and "no literal" in message
    # Repairing the filter alone still counts matches, even on retry.
    for _ in range(2):
        message, answer = loop.submit(orders, "SELECT COUNT(*) AS n" + JOINED, "x")
        assert answer is None and "l.order_ref" in message
    _, fixed = loop.submit(orders, "SELECT COUNT(DISTINCT o.id) AS n" + JOINED, "x")
    assert fixed.db_response.result == ['[{"n":2}]']


def test_advisory_count_then_same_submit(orders: ToolContext) -> None:
    sql = "SELECT COUNT(*) AS n" + JOINED
    note = run_sql_module.run_sql(orders, sql)
    assert "l.order_ref" in note
    assert loop.submit(orders, sql, "x")[1] is None
    orders.last_answer_attempt = True
    assert loop.submit(orders, sql, "x")[1] is not None


@pytest.fixture
def measured(orders: ToolContext, monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_VERIFY_ENTITY_COUNTS", "true")
    return orders


@pytest.mark.parametrize("cached", [False, True])
def test_count_sentence_on_final_attempt(measured: ToolContext, cached: bool) -> None:
    measured.question = "How many orders have open lines? Count each order once."
    sql = "SELECT COUNT(*) AS n" + JOINED
    if cached:
        run_sql_module.run_sql(measured, sql)
    measured.last_answer_attempt = True
    message, answer = loop.submit(measured, sql, "x")
    assert answer is None and "distinct parent count" in message
    fixed = "SELECT COUNT(DISTINCT o.id) AS n" + JOINED
    assert loop.submit(measured, fixed, "x")[1].db_response.result == ['[{"n":2}]']


def test_measured_mismatch_keeps_filter_feedback(
    measured: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_REQUIREMENTS_CHECK", "true")
    measured.requirements = [Requirement(kind="value", phrase="open", value="open")]
    sql = "SELECT COUNT(*) AS n" + JOINED.split(" WHERE")[0]
    run_sql_module.run_sql(measured, sql)
    connector = measured.connectors[0]
    error = measured.count_errors[id(connector), sql]
    note, answer = loop.submit(measured, sql, "x")
    assert answer is None and "no literal" in note and error in note
    assert loop.submit(measured, sql, "x") == (error, None)
    measured.last_answer_attempt = True
    assert loop.submit(measured, sql, "x") == (error, None)
    assert len(connector.executed) == 1


def test_confirmed_count_mismatch_survives_last_attempt(measured: ToolContext) -> None:
    orders = measured
    sql = "SELECT COUNT(*) AS n" + JOINED
    note = run_sql_module.run_sql(orders, sql)
    assert "l.order_ref" in note and "__ao_entities" not in note
    assert orders.last_run is not None and list(orders.last_run.frame.columns) == ["n"]
    assert loop.submit(orders, sql, "x")[1] is None
    orders.last_answer_attempt = True
    assert loop.submit(orders, sql, "x")[1] is None
    fixed = "SELECT COUNT(DISTINCT o.id) AS n" + JOINED
    assert loop.submit(orders, fixed, "x")[1].db_response.result == ['[{"n":2}]']


@pytest.mark.parametrize("grouped", [True, False])
def test_filtered_multiple_distinct_parents_pass(
    measured: ToolContext, grouped: bool
) -> None:
    orders = measured
    orders.question = "Count orders with open lines" + (" by zone" if grouped else "")
    sql = (
        "SELECT COUNT(*) AS n"
        + (", o.zone" if grouped else "")
        + JOINED
        + " AND l.line_no != 11"
        + (" GROUP BY o.zone ORDER BY 2" if grouped else "")
    )
    note = run_sql_module.run_sql(orders, sql)
    assert "l.order_ref" not in note and "__ao_entities" not in note
    assert orders.last_run is not None and orders.last_run.count_error == ""
    answer = loop.submit(orders, sql, "x")[1]
    assert answer and "__ao_entities" not in str(answer.db_response.result)


@pytest.mark.parametrize("argument", ["*", "o.id", "l.line_no", "1"])
@pytest.mark.parametrize("grouped", [False, True])
def test_verify_direct_submission_in_one_query(
    measured: ToolContext, argument: str, grouped: bool
) -> None:
    measured.last_answer_attempt = True
    measured.question = "Count orders with open lines" + (" by zone" if grouped else "")
    sql = (
        f"SELECT COUNT({argument}) AS n"
        + (", o.zone" if grouped else "")
        + JOINED.replace(" WHERE", " AND l.line_no>0 WHERE")
        + (" GROUP BY o.zone ORDER BY 2" if grouped else "")
        + " LIMIT 10"
    )
    message, answer = loop.submit(measured, sql)
    assert answer is None and "distinct parent count" in message
    assert len(measured.connectors[0].executed) == 1


@pytest.mark.parametrize("reason", ["grader", "budget", "disabled", "fanout_off"])
def test_verification_cannot_bypass_execution_policy(
    measured: ToolContext, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    measured.last_answer_attempt = True
    if reason == "grader":
        measured.submit_sql = lambda _: pytest.fail("grader invoked")
    elif reason == "budget":
        measured.can_run_queries = lambda: False
    elif reason == "disabled":
        monkeypatch.setenv("TEXT_TO_SQL_REACT_ENTITY_COUNT_CHECK", "false")
    else:
        monkeypatch.setenv("TEXT_TO_SQL_REACT_FANOUT_CHECK", "false")
    sql = "SELECT COUNT(*) AS n" + JOINED
    assert loop.submit(measured, sql)[1] is not None
    assert measured.connectors[0].executed == (
        [] if reason in ("grader", "budget") else [sql]
    )


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("status", ["open", "closed"])
def test_count_witness_uses_only_contributing_rows(
    measured: ToolContext, cached: bool, status: str
) -> None:
    measured.question = f"Count orders with {status} lines"
    sql = (
        "SELECT COUNT(l.line_no) AS n FROM orders o LEFT JOIN lines l "
        f"ON l.order_ref = o.id AND l.status = '{status}'"
    )
    if cached:
        run_sql_module.run_sql(measured, sql)
    measured.last_answer_attempt = True
    note, answer = loop.submit(measured, sql)
    if status == "open":
        assert answer is None and "distinct parent count" in note
    else:
        assert answer and answer.db_response.result == ['[{"n":1}]']
    assert len(measured.connectors[0].executed) == 1


@pytest.mark.parametrize("argument", ["o.zone", "l.status"])
@pytest.mark.parametrize("cached", [True, False])
def test_nullable_payload_cannot_hide_a_qualifying_parent(
    measured: ToolContext, argument: str, cached: bool
) -> None:
    db = measured.connectors[0]
    db._conn.execute("UPDATE orders SET zone=NULL WHERE id=2")
    db._conn.execute("UPDATE lines SET status=NULL WHERE line_no=13")
    measured.question = "Count orders with lines"
    sql = f"SELECT COUNT({argument}) AS n FROM orders o JOIN lines l ON l.order_ref=o.id WHERE l.line_no IN (12,13)"
    if cached:
        run_sql_module.run_sql(measured, sql)
    measured.last_answer_attempt = True
    note, answer = loop.submit(measured, sql)
    assert answer is None and "distinct parent count" in note
    assert len(db.executed) == 1


def test_verification_timeout_reports_unverified_without_retry(
    measured: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = []

    def timeout(sql: str, **kwargs: Any) -> None:
        attempts.append(sql)
        raise TimeoutError("statement timeout")

    monkeypatch.setattr(measured.connectors[0], "execute", timeout)
    measured.last_answer_attempt = True
    note, answer = loop.submit(measured, "SELECT COUNT(*) AS n" + JOINED)
    assert answer is None and "unverified" in note.lower()
    assert len(attempts) == 1


@pytest.mark.parametrize("cached", [False, True])
def test_sqlite_verification_uses_sanitized_detail_key(
    measured: ToolContext, cached: bool
) -> None:
    measured.show_table("public", "lines")
    sql = (
        "SELECT COUNT(lines.line_no) AS n FROM orders o LEFT JOIN public.lines "
        "ON public.lines.order_ref = o.id WHERE lines.line_no IN (12, 13)"
    )
    if cached:
        run_sql_module.run_sql(measured, sql)
    measured.last_answer_attempt = True
    note, result = loop.submit(measured, sql)
    assert result and result.db_response.result == ['[{"n":2}]'], note
    assert len(measured.connectors[0].executed) == 1
    assert "__ao_entities" in measured.connectors[0].executed[0]


@pytest.mark.parametrize("error", [TimeoutError, RuntimeError])
def test_verification_errors_have_one_diagnostic_retry(
    measured: ToolContext, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    db = measured.connectors[0]
    db.supports_statement_timeout = True
    attempts = []

    def fail(sql: str, **kwargs: Any) -> None:
        attempts.append(sql)
        raise error("statement failed")

    monkeypatch.setattr(db, "execute", fail)
    for _ in range(4):
        assert loop.submit(measured, "SELECT COUNT(*) AS n" + JOINED)[1] is None
    assert len(attempts) == 2 and not measured.count_errors


def test_sqlite_nullable_key_cannot_supply_a_verdict(measured: ToolContext) -> None:
    measured.question = "Count orders with zone A"
    measured.connectors = [
        SQLiteConnector("""
        CREATE TABLE orders(id TEXT PRIMARY KEY, zone TEXT);
        CREATE TABLE lines(line_no INTEGER PRIMARY KEY, order_ref TEXT);
        INSERT INTO orders VALUES (NULL, 'A'), ('x','B');
        INSERT INTO lines VALUES (1,'x'), (2,'x');
    """)
    ]
    sql = "SELECT COUNT(*) AS n FROM orders o LEFT JOIN lines l ON l.order_ref=o.id WHERE o.zone='A'"
    run_sql_module.run_sql(measured, sql)
    assert measured.last_run and measured.last_run.count_error is None
    measured.last_answer_attempt = True
    _, answer = loop.submit(measured, sql)
    assert answer and answer.db_response.result == ['[{"n":1}]']


def test_verification_is_independent_of_filter_diagnosis(
    measured: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "false")
    measured.connectors[0].supports_statement_timeout = True
    sql = "SELECT COUNT(*) AS n" + JOINED + " AND l.line_no != 11"
    _, answer = loop.submit(measured, sql)
    assert answer and answer.db_response.result == ['[{"n":2}]']
    assert len(measured.connectors[0].executed) == 1


def test_measurement_is_not_reused_for_different_sql(measured: ToolContext) -> None:
    measured.last_answer_attempt = True
    sql = "SELECT COUNT(*) AS n" + JOINED
    run_sql_module.run_sql(measured, sql)
    _, answer = loop.submit(measured, sql + " AND l.line_no != 11")
    assert answer and answer.db_response.result == ['[{"n":2}]']
    assert len(measured.connectors[0].executed) == 2


def test_verification_does_not_accept_an_invalid_sort_ordinal(
    measured: ToolContext,
) -> None:
    measured.last_answer_attempt = True
    sql = "SELECT COUNT(*) AS n" + JOINED + " ORDER BY 2"
    message, answer = loop.submit(measured, sql)
    assert answer is None and "error" in message.lower()
    assert measured.connectors[0].executed == [sql]


def test_count_verification_does_not_retry_a_denied_query(
    measured: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    measured.last_answer_attempt = True
    attempts = []

    def deny(sql: str, **kwargs: Any) -> Any:
        attempts.append(sql)
        raise PermissionError("permission denied")

    monkeypatch.setattr(measured.connectors[0], "execute", deny)
    message, answer = loop.submit(measured, "SELECT COUNT(*) AS n" + JOINED)
    assert not answer and "permission denied" in message
    assert len(attempts) == 1


def test_verification_alias_does_not_shadow_user_output(measured: ToolContext) -> None:
    measured.last_answer_attempt = True
    sql = 'SELECT COUNT(*) AS "__ao_entities"' + JOINED
    assert loop.submit(measured, sql)[1] is None
    result = loop.submit(measured, sql + " AND l.line_no != 11")[1]
    assert result and result.db_response.result == ['[{"__ao_entities":2}]']


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("handoff", ["grade", "budget"])
def test_verified_mismatch_survives_a_different_read(
    measured: ToolContext, direct: bool, handoff: str
) -> None:
    sql = "SELECT COUNT(*) AS n" + JOINED
    if direct:
        measured.last_answer_attempt = True
        assert loop.submit(measured, sql)[1] is None
        measured.last_answer_attempt = False
    else:
        run_sql_module.run_sql(measured, sql)
    run_sql_module.run_sql(measured, "SELECT 1")
    assert measured.last_run and measured.last_run.sql == "SELECT 1"
    measured.last_answer_attempt = True
    if handoff == "grade":
        measured.submit_sql = lambda _: pytest.fail("unexpected grade")
    else:
        measured.can_run_queries = lambda: False
    message, answer = loop.submit(measured, sql)
    assert answer is None and "distinct parent count" in message
    assert len(measured.connectors[0].executed) == 2
    loop._start_follow_up(measured, "Count open lines")
    assert loop.submit(measured, sql)[1] is not None


def test_new_measurement_can_clear_an_old_mismatch(measured: ToolContext) -> None:
    sql = "SELECT COUNT(*) AS n" + JOINED
    db = measured.connectors[0]
    run_sql_module.run_sql(measured, sql)
    assert measured.last_run and measured.last_run.count_error
    run_sql_module.run_sql(measured, "SELECT 1")
    db._conn.execute("DELETE FROM lines WHERE line_no = 11")
    measured.last_answer_attempt = True
    _, result = loop.submit(measured, sql)
    assert result and result.db_response.result == ['[{"n":2}]']
    assert len(db.executed) == 3 and "__ao_entities" in db.executed[-1]
    assert not measured.count_errors


def test_verified_zero_is_reusable_after_empty_filter_feedback(
    measured: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_EMPTY_RESULT_CHECK", "true")
    measured.connectors[0].supports_statement_timeout = True
    sql = "SELECT COUNT(*) AS n" + JOINED.replace("open", "OPEN")
    message, answer = loop.submit(measured, sql)
    assert answer is None and "matches no row" in message
    issued = len(measured.connectors[0].executed)
    _, answer = loop.submit(measured, sql)
    assert answer and answer.db_response.result == ['[{"n":0}]']
    assert len(measured.connectors[0].executed) == issued


def test_contrary_evidence_is_bound_to_connector(measured: ToolContext) -> None:
    orders = measured
    sql = "SELECT COUNT(*) AS n" + JOINED
    run_sql_module.run_sql(orders, sql)
    assert orders.last_run is not None and orders.last_run.count_error
    orders.last_answer_attempt = True
    orders.connectors = [
        SQLiteConnector(ORDER_ROWS + "DELETE FROM lines WHERE line_no = 11;")
    ]
    answer = loop.submit(orders, sql, "x")[1]
    assert answer and answer.db_response.result == ['[{"n":2}]']
    assert len(orders.connectors[0].executed) == 1
