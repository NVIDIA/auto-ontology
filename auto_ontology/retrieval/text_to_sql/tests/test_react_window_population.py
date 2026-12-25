# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The window-population check: which window aggregates a filter narrows.

The fixture is the issue's (#1009) shape at four partitions: math has a row
exactly at its average (a strict-boundary row the output drops but the
population keeps), physics keeps two courses above its average, chem has a
NULL units row, and gym has no row above its average at all. Every query is
run on SQLite too, and compared with an oracle computed from the rows in
Python, so a query the check refuses is shown to be wrong and one it passes
to be right.
"""

from __future__ import annotations

import sqlite3

import pytest
import sqlglot
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.text_to_sql.react import (
    config,
    loop,
    window_population,
    window_scope,
)
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    FakeCatalog,
    ScriptedModel,
    SQLiteConnector,
    call,
)

ROWS = [
    ("math", 4),
    ("math", 8),
    ("math", 12),
    ("physics", 2),
    ("physics", 14),
    ("physics", 14),
    ("chem", None),
    ("chem", 4),
    ("chem", 12),
    ("gym", 8),
    ("gym", 8),
]
SCRIPT = "\n".join(
    [
        "CREATE TABLE courses (department TEXT, units INTEGER, status TEXT DEFAULT 'active', price INTEGER DEFAULT 10);"
    ]
    + [
        f"INSERT INTO courses (department, units) VALUES ('{department}', "
        f"{'NULL' if units is None else units});"
        for department, units in ROWS
    ]
)

# The department's own average, as the question's "above the cohort's
# average" states it; the population is every course of the department.
_ABOVE_OWN_AVERAGE = (
    "units > (SELECT AVG(units) FROM courses c2 "
    "WHERE c2.department = courses.department)"
)

SINGLE_SELECT = f"""
SELECT department, units, MIN(units) OVER (PARTITION BY department) AS min_units
FROM courses
WHERE {_ABOVE_OWN_AVERAGE}
"""

CTE = """
WITH measured AS (
    SELECT department, units,
           MIN(units) OVER (PARTITION BY department) AS min_units
    FROM courses
)
SELECT department, units, min_units
FROM measured
WHERE units > (SELECT AVG(units) FROM courses c2
               WHERE c2.department = measured.department)
"""

DERIVED_TABLE = """
SELECT department, units, min_units
FROM (
    SELECT department, units,
           MIN(units) OVER (PARTITION BY department) AS min_units
    FROM courses
) measured
WHERE units > (SELECT AVG(units) FROM courses c2
               WHERE c2.department = measured.department)
"""


@pytest.fixture(autouse=True)
def enable_window_population_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_WINDOW_POPULATION_CHECK", "true")


@pytest.fixture(scope="module")
def db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCRIPT)
    return conn


def _findings(sql: str) -> list[window_population.ShrunkWindow]:
    statement = sqlglot.parse_one(sql, read="sqlite")
    return window_population.find_shrunk_windows(statement)


def _oracle() -> list[tuple]:
    """The rows the question asks for, computed from the fixture in Python."""
    departments: dict[str, list[int]] = {}
    for department, units in ROWS:
        departments.setdefault(department, [])
        if units is not None:
            departments[department].append(units)
    expected = []
    for department, units in ROWS:
        if units is None:
            continue
        population = departments[department]
        if units > sum(population) / len(population):
            expected.append((department, units, min(population)))
    return sorted(expected)


def _rows(db: sqlite3.Connection, sql: str) -> list[tuple]:
    return sorted(db.execute(sql).fetchall())


# -- the check, against the values it protects -------------------------------


def test_the_single_select_shape_is_flagged_and_wrong(db: sqlite3.Connection) -> None:
    findings = _findings(SINGLE_SELECT)

    assert len(findings) == 1
    assert findings[0].window.startswith("MIN(units) OVER (PARTITION BY department)")
    # The rows are the right ones; the minimum is not: it is read from the
    # filtered rows, so each department reports its smallest kept row.
    rows = _rows(db, SINGLE_SELECT)
    assert [(department, units) for department, units, _ in rows] == [
        (department, units) for department, units, _ in _oracle()
    ]
    assert rows != _oracle()
    assert {department: minimum for department, _, minimum in rows} == {
        "math": 12,
        "physics": 14,
        "chem": 12,
    }


def test_the_cte_and_derived_table_shapes_pass_and_are_right(
    db: sqlite3.Connection,
) -> None:
    for sql in (CTE, DERIVED_TABLE):
        assert _findings(sql) == []
        assert _rows(db, sql) == _oracle()


def test_the_issue_reproduction_verbatim(db: sqlite3.Connection) -> None:
    """The issue's own fixture: one partition, the table-wide average."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        "CREATE TABLE eligible (department TEXT, units INTEGER);"
        "INSERT INTO eligible VALUES ('math', 4), ('math', 8), ('math', 12);"
    )
    single = """
        SELECT units, MIN(units) OVER (PARTITION BY department) AS min_units
        FROM eligible
        WHERE units > (SELECT AVG(units) FROM eligible)
    """
    assert _rows(conn, single) == [(12, 12)]
    assert len(_findings(single)) == 1


# -- the shapes the check leaves alone ---------------------------------------


def test_a_window_without_a_filter_is_left_alone() -> None:
    sql = """
        SELECT department, units, MIN(units) OVER (PARTITION BY department)
        FROM courses
    """
    assert _findings(sql) == []


def test_a_filter_on_the_partition_columns_only_is_left_alone() -> None:
    for condition in ("department = 'math'", "department IN ('math', 'physics')"):
        sql = f"""
            SELECT department, units,
                   MIN(units) OVER (PARTITION BY department) AS min_units
            FROM courses
            WHERE {condition}
        """
        assert _findings(sql) == [], condition


def test_a_filter_without_a_window_is_left_alone() -> None:
    sql = f"SELECT department, units FROM courses WHERE {_ABOVE_OWN_AVERAGE}"
    assert _findings(sql) == []


def test_a_non_aggregate_window_is_left_alone() -> None:
    sql = """
        SELECT department, units,
               ROW_NUMBER() OVER (PARTITION BY department ORDER BY units) AS rn
        FROM courses
        WHERE units > 5
    """
    assert _findings(sql) == []


@pytest.mark.parametrize(
    "window",
    [
        "RANK() OVER (PARTITION BY department ORDER BY units)",
        "DENSE_RANK() OVER (PARTITION BY department ORDER BY units)",
        "NTILE(4) OVER (PARTITION BY department ORDER BY units)",
        "CUME_DIST() OVER (PARTITION BY department ORDER BY units)",
        "PERCENT_RANK() OVER (PARTITION BY department ORDER BY units)",
        "LAG(units) OVER (PARTITION BY department ORDER BY units)",
        "LEAD(units) OVER (PARTITION BY department ORDER BY units)",
        "FIRST_VALUE(units) OVER (PARTITION BY department ORDER BY units)",
        "LAST_VALUE(units) OVER (PARTITION BY department ORDER BY units)",
        "NTH_VALUE(units, 2) OVER (PARTITION BY department ORDER BY units)",
    ],
)
def test_a_ranking_or_navigation_window_is_left_alone(window: str) -> None:
    """Ranking and navigation functions are not aggregates, even though
    sqlglot files them under AggFunc; a filter narrows no population they
    measure."""
    sql = f"""
        SELECT department, units, {window} AS x
        FROM courses
        WHERE units > 5
    """
    assert _findings(sql) == []


def test_a_ranking_window_does_not_hide_an_aggregate_window() -> None:
    """The exclusion drops the RANK window and still flags the MIN in the
    same query."""
    sql = """
        SELECT department, units,
               RANK() OVER (PARTITION BY department ORDER BY units) AS r,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses
        WHERE units > 5
    """
    findings = _findings(sql)
    assert [finding.window for finding in findings] == [
        "MIN(units) OVER (PARTITION BY department)"
    ]


def test_a_grouped_query_is_a_candidate() -> None:
    """WHERE runs before GROUP BY and the window, so it can narrow both."""
    sql = """
        SELECT department, SUM(units) AS total, MIN(SUM(units)) OVER () AS best
        FROM courses
        WHERE units > 5
        GROUP BY department
    """
    assert len(_findings(sql)) == 1


def test_each_window_is_judged_against_its_own_partition() -> None:
    """A filter on ``units`` narrows the department window but not the units one."""
    sql = """
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS dept_min,
               MAX(department) OVER (PARTITION BY units) AS unit_peer
        FROM courses
        WHERE units > 5
    """
    findings = _findings(sql)
    assert [finding.window for finding in findings] == [
        "MIN(units) OVER (PARTITION BY department)"
    ]


def test_a_window_without_a_partition_is_narrowed_by_any_column_filter() -> None:
    sql = "SELECT units, MIN(units) OVER () AS overall_min FROM courses WHERE units > 5"
    findings = _findings(sql)
    assert len(findings) == 1
    assert findings[0].filters == ("units > 5",)


def test_a_partition_computed_from_a_column_is_not_an_exemption() -> None:
    """Bucketing by an expression of a column does not make a filter on that
    column safe: the filter still removes rows from within one bucket."""
    for partition, condition in (
        ("EXTRACT(YEAR FROM d)", "d > '2024-03-01'"),
        ("UPPER(department)", "department = 'math'"),
    ):
        sql = f"""
            SELECT d, units, MIN(units) OVER (PARTITION BY {partition}) AS m
            FROM courses
            WHERE {condition}
        """
        assert len(_findings(sql)) == 1, partition


def test_a_filter_on_a_namesake_column_of_another_table_narrows() -> None:
    """``a.id`` partitions and ``b.id`` filters are different columns, however
    alike their names; the same column qualified on both sides is exempt, and
    an unqualified side still falls back to the name."""
    narrowed = """
        SELECT a.id, b.units, MIN(b.units) OVER (PARTITION BY a.id) AS m
        FROM a JOIN b ON a.k = b.k
        WHERE b.id > 5
    """
    assert len(_findings(narrowed)) == 1
    for condition in ("a.id > 5", "id > 5"):
        sql = f"""
            SELECT a.id, b.units, MIN(b.units) OVER (PARTITION BY a.id) AS m
            FROM a JOIN b ON a.k = b.k
            WHERE {condition}
        """
        assert _findings(sql) == [], condition


# -- submit -------------------------------------------------------------------


@pytest.fixture
def ctx(monkeypatch: pytest.MonkeyPatch) -> ToolContext:
    catalog = FakeCatalog({"courses": ["department", "units", "status", "price"]})
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: catalog)
    context = ToolContext(
        connectors=[SQLiteConnector(SCRIPT)],
        question=(
            "Show only courses above their department average, with the "
            "department minimum over all courses."
        ),
    )
    context.show_table(None, "courses")
    return context


def test_submit_refuses_the_same_wrong_sql_every_time(ctx: ToolContext) -> None:
    """The question names the wider population, so resending cannot pass."""
    for _ in range(2):
        observation, submission = loop.submit(ctx, SINGLE_SELECT, "x")
        assert submission is None
        assert observation.startswith("Not accepted.")
        assert "over all courses" in observation
        assert "again unchanged" not in observation

    observation, submission = loop.submit(ctx, CTE, "x")
    assert observation == "Accepted."
    assert submission is not None


def test_submit_asks_which_population_before_prescribing(ctx: ToolContext) -> None:
    """A running total over the bigger courses only: the filtered population
    is the one the question names. The refusal asks which population the
    question measures before it suggests restructuring, and the same SQL is
    accepted on resubmission."""
    sql = """
        SELECT department, units,
               SUM(units) OVER (ORDER BY units) AS running_total
        FROM courses
        WHERE units >= 8
    """
    assert len(_findings(sql)) == 1
    ctx.question = (
        "Show courses with at least 8 units and a running total of units "
        "among those courses."
    )
    ctx.window_scope = None

    observation, submission = loop.submit(ctx, sql, "x")

    assert observation == "Accepted."
    assert submission is not None


def test_submit_accepts_the_restructured_query_first_time(ctx: ToolContext) -> None:
    assert loop.submit(ctx, SINGLE_SELECT, "x")[1] is None

    observation, submission = loop.submit(ctx, CTE, "x")

    assert observation == "Accepted."
    assert submission is not None


def test_submit_refusal_stays_within_the_observation_ceiling(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A long window expression must not spend the context the retry needs:
    each window and filter is clipped, so the finding keeps its shape, its
    OVER clause and its restructure advice, and the refusal stays within
    the ceiling."""
    monkeypatch.delenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", raising=False)
    long_case = " ".join(f"WHEN units = {i} THEN {i}" for i in range(400))
    sql = f"""
        SELECT department, units,
               MIN(CASE {long_case} ELSE units END)
                   OVER (PARTITION BY department) AS m
        FROM courses
        WHERE units > (SELECT AVG(units) FROM courses c2
                       WHERE c2.department = courses.department)
    """
    assert len(_findings(sql)) == 1

    observation, submission = loop.submit(ctx, sql, "x")

    assert submission is None
    assert observation.startswith("Not accepted.")
    assert len(observation) <= config.max_observation_chars()
    assert "…" in observation
    assert "OVER (PARTITION BY department)" in observation
    assert "CTE or derived table" in observation


def test_submit_refusal_backstop_cuts_the_listing_not_the_instruction(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the listing alone exceeds the ceiling, the refusal is cut in
    the listing: the first finding keeps its advice, later findings are
    lost, and the resubmit instruction still ends the refusal."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "2000")
    long_filter = "units > " + "1" * 400
    findings = [
        window_population.ShrunkWindow(
            "MIN(units) OVER (PARTITION BY department)",
            tuple(long_filter for _ in range(10)),
        )
        for _ in range(5)
    ]
    assert len(window_population._listed(findings)) > 2000

    refusal = window_population.submit_refusal(ctx, findings, "SELECT 1")

    assert refusal is not None
    assert len(refusal) <= 2000
    assert refusal.count("CTE or derived table") == 1
    assert "…" in refusal


def test_a_finding_with_many_filters_still_keeps_its_advice() -> None:
    """Only the first few filters are listed, so a finding with twenty long
    conjuncts still ends with its CTE-or-derived-table advice."""
    finding = window_population.ShrunkWindow(
        "MIN(units) OVER (PARTITION BY department)",
        tuple(f"units > {'1' * 400}" for _ in range(20)),
    )
    described = finding.describe()
    assert "and 17 more" in described
    assert described.endswith(
        "Compute the window in a CTE or derived table over the wider "
        "population first (keeping any population-defining filter "
        "inside it), then apply the display filter outside it."
    )


def test_the_check_can_be_turned_off(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_WINDOW_POPULATION_CHECK", "false")

    observation, submission = loop.submit(ctx, SINGLE_SELECT, "x")

    assert observation == "Accepted."
    assert submission is not None


# -- both contracts on the same source (cafzal's opposing-control gate) -----

Q_ALL = (
    "Show courses above the cohort average with their department's "
    "minimum units across all courses."
)
Q_DISP = (
    "Show courses above the cohort average with the department minimum "
    "among those courses."
)
_ABOVE_COHORT = "units > (SELECT AVG(units) FROM courses)"
W1 = f"""
SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
FROM courses WHERE {_ABOVE_COHORT}
"""
PREFILTER = f"""
WITH f AS (SELECT * FROM courses WHERE {_ABOVE_COHORT})
SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m FROM f
"""
CTE_ALL = f"""
WITH measured AS (
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses
)
SELECT department, units, m FROM measured WHERE {_ABOVE_COHORT}
"""
DERIVED_ALL = f"""
SELECT department, units, m FROM (
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses
) measured WHERE {_ABOVE_COHORT}
"""


def _ctx_for(ctx: ToolContext, question: str) -> ToolContext:
    ctx.question = question
    ctx.window_scope = None
    ctx.window_population_held.clear()
    return ctx


@pytest.mark.parametrize("sql", [W1, PREFILTER])
def test_same_source_both_contracts(
    ctx: ToolContext, db: sqlite3.Connection, sql: str
) -> None:
    """Same SQL, same rows: held under the wider contract, accepted under
    the filtered one. The values are the filtered minimum either way."""
    assert _rows(db, sql) != _rows(db, CTE_ALL)
    _ctx_for(ctx, Q_ALL)
    assert loop.submit(ctx, sql, "x")[1] is None
    assert loop.submit(ctx, sql, "x")[1] is None  # unchanged resubmission
    _ctx_for(ctx, Q_DISP)
    assert loop.submit(ctx, sql, "x")[1] is not None


@pytest.mark.parametrize("sql", [CTE_ALL, DERIVED_ALL])
def test_correct_alternatives_accepted_under_both_contracts(
    ctx: ToolContext, db: sqlite3.Connection, sql: str
) -> None:
    assert _findings(sql) == []
    for question in (Q_ALL, Q_DISP):
        _ctx_for(ctx, question)
        assert loop.submit(ctx, sql, "x")[1] is not None


def test_unknown_contract_never_holds(ctx: ToolContext) -> None:
    _ctx_for(ctx, "Show courses above the cohort average with a minimum.")
    assert loop.submit(ctx, W1, "x")[1] is not None


# -- scope is per measure, not first match (cafzal, #1012) -------------------

_SCALAR_AVG_WINDOW_MIN = """
SELECT units, (SELECT AVG(units) FROM courses) AS avg_units,
       MIN(units) OVER () AS min_units
FROM courses WHERE units > 5
"""
_WINDOW_AVG_SCALAR_MIN = """
SELECT units, AVG(units) OVER () AS avg_units,
       (SELECT MIN(units) FROM courses) AS min_units
FROM courses WHERE units > 5
"""
_BOTH_WINDOWS = """
SELECT units, AVG(units) OVER () AS avg_units,
       MIN(units) OVER () AS min_units
FROM courses WHERE units > 5
"""
_OUTER_FILTER = """
SELECT units, avg_units, min_units FROM (
    SELECT units, AVG(units) OVER () AS avg_units,
           MIN(units) OVER () AS min_units
    FROM courses
) measured WHERE units > 5
"""


@pytest.mark.parametrize(
    "question",
    [
        "Show only courses above 5 units. Report average units across "
        "all courses. Report minimum units across all courses.",
        "Show only courses above 5 units. Report minimum units across "
        "all courses. Report average units across all courses.",
    ],
)
def test_two_wider_measures_hold_in_either_order(
    ctx: ToolContext, db: sqlite3.Connection, question: str
) -> None:
    """The second explicit population requirement reaches the verdict
    for its measure: whichever measure the window computes after the
    display filter is wrong, and the outer-filter shape is right."""
    _ctx_for(ctx, question)
    contract = window_scope.contract(ctx)
    assert {(s.scope, s.measure) for s in contract.scoped_measures} == {
        ("all", "avg"),
        ("all", "min"),
    }
    for sql in (_SCALAR_AVG_WINDOW_MIN, _WINDOW_AVG_SCALAR_MIN, _BOTH_WINDOWS):
        assert _rows(db, sql) != _rows(db, _OUTER_FILTER), sql
        assert loop.submit(ctx, sql, "x")[1] is None, sql
    assert loop.submit(ctx, _OUTER_FILTER, "x")[1] is not None


@pytest.mark.parametrize(
    ("question", "correct", "wrong"),
    [
        # Average over all, minimum over the shown rows, both orders.
        (
            "Show only courses above 5 units. Report average units "
            "across all courses. Report minimum units among those courses.",
            _SCALAR_AVG_WINDOW_MIN,
            _WINDOW_AVG_SCALAR_MIN,
        ),
        (
            "Show only courses above 5 units. Report minimum units "
            "among those courses. Report average units across all courses.",
            _SCALAR_AVG_WINDOW_MIN,
            _WINDOW_AVG_SCALAR_MIN,
        ),
        # Minimum over all, average over the shown rows.
        (
            "Show only courses above 5 units. Report minimum units "
            "across all courses. Report average units among those courses.",
            _WINDOW_AVG_SCALAR_MIN,
            _SCALAR_AVG_WINDOW_MIN,
        ),
        # The same opposing pair in one sentence.
        (
            "Show only courses above 5 units, with average units across "
            "all courses and minimum units among those courses.",
            _SCALAR_AVG_WINDOW_MIN,
            _WINDOW_AVG_SCALAR_MIN,
        ),
    ],
)
def test_opposing_scopes_are_kept_per_measure(
    ctx: ToolContext, question: str, correct: str, wrong: str
) -> None:
    """Only one measure is broad and the other intentionally uses the
    displayed rows: the displayed measure's filtered window passes,
    the broad measure's filtered window holds."""
    _ctx_for(ctx, question)
    assert {s.scope for s in window_scope.contract(ctx).scoped_measures} == {
        "all",
        "displayed",
    }
    assert loop.submit(ctx, correct, "x")[1] is not None
    assert loop.submit(ctx, wrong, "x")[1] is None
    assert loop.submit(ctx, _BOTH_WINDOWS, "x")[1] is None


def test_both_contracts_for_the_same_measure_stay_unknown(
    ctx: ToolContext,
) -> None:
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report minimum units across "
        "all courses. Report minimum units among those courses.",
    )
    assert window_scope.contract(ctx).scope == "unknown"
    assert loop.submit(ctx, _SCALAR_AVG_WINDOW_MIN, "x")[1] is not None


def test_appositive_restatement_is_not_another_measure(ctx: ToolContext) -> None:
    """ "the average units for every department, the average taken
    among those courses" restates one average over the shown rows;
    filler verbs carry no identity and the among-veto still reads it."""
    sql = """
    SELECT department, units, AVG(units) OVER (PARTITION BY department) AS a
    FROM courses WHERE units > 5
    """
    for wording in (
        "taken among those courses",
        "computed over the shown courses",
        "department units among online courses",
    ):
        _ctx_for(
            ctx,
            "Show only courses above 5 units, with the average units "
            f"for every department, the average {wording}.",
        )
        assert loop.submit(ctx, sql, "x")[1] is not None, wording


def test_same_kind_shared_token_is_another_measure(ctx: ToolContext) -> None:
    """Average lab fee over all beside average materials fee among
    online courses share the token "fee" but are different measures:
    the wider lab-fee window still holds when narrowed."""
    _ctx_for(
        ctx,
        "Show only courses above 5 units, with the average lab fee "
        "across all courses and the average materials fee among "
        "online courses.",
    )
    sql = """
    SELECT units, AVG(price) OVER () AS lab_fee
    FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, sql, "x")[1] is None


def test_distinct_measures_sharing_a_token_keep_their_scopes(
    ctx: ToolContext,
) -> None:
    """Average lab fee across all beside average materials fee among
    those: the shared token "fee" does not make them one measure, so
    neither contract is dropped as a contradiction."""
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report average lab fee across "
        "all courses. Report average materials fee among those courses.",
    )
    assert {
        (s.scope, s.measure) for s in window_scope.contract(ctx).scoped_measures
    } == {("all", "avg"), ("displayed", "avg")}
    broad = """
    SELECT units, AVG(price) OVER () AS lab_fee
    FROM courses WHERE units > 5
    """
    displayed = """
    SELECT units, AVG(price) OVER () AS materials_fee
    FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, broad, "x")[1] is None
    assert loop.submit(ctx, displayed, "x")[1] is not None


def test_grouped_measure_heads_bound_the_clause(ctx: ToolContext) -> None:
    """ "the department average units across all courses and the
    department minimum units among those courses": the grouped head
    starts the minimum's clause, so its among-phrase does not veto
    the wider average."""
    _ctx_for(
        ctx,
        "Show only courses above 5 units, with the department average "
        "units across all courses and the department minimum units "
        "among those courses.",
    )
    assert {
        (s.scope, s.measure) for s in window_scope.contract(ctx).scoped_measures
    } == {("all", "avg"), ("displayed", "min")}
    broad = """
    SELECT units, AVG(units) OVER () AS a FROM courses WHERE units > 5
    """
    displayed = """
    SELECT units, MIN(units) OVER () AS m FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, broad, "x")[1] is None
    assert loop.submit(ctx, displayed, "x")[1] is not None


def test_shared_trailing_identity_names_each_measure(ctx: ToolContext) -> None:
    """ "average and minimum units across all" names units for both;
    a displayed average price is a different measure and does not
    contradict the wider average units."""
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report average and minimum "
        "units across all courses. Report average price among those "
        "courses.",
    )
    assert {
        (s.scope, s.measure) for s in window_scope.contract(ctx).scoped_measures
    } == {("all", "avg"), ("all", "min"), ("displayed", "avg")}
    avg_window = """
    SELECT units, AVG(units) OVER () AS a FROM courses WHERE units > 5
    """
    min_window = """
    SELECT units, MIN(units) OVER () AS m FROM courses WHERE units > 5
    """
    displayed = """
    SELECT units, AVG(price) OVER () AS a FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, avg_window, "x")[1] is None
    assert loop.submit(ctx, min_window, "x")[1] is None
    assert loop.submit(ctx, displayed, "x")[1] is not None


def test_kind_mismatched_scope_does_not_suppress_the_hold(
    ctx: ToolContext,
) -> None:
    """A wider average units does not speak for a narrowed minimum
    just because the finding names units: specificity needs the
    scope's kind to be able to name the finding."""
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report the minimum across "
        "all courses. Report average units across all courses.",
    )
    min_window = """
    SELECT units, MIN(units) OVER () AS m FROM courses WHERE units > 5
    """
    avg_window = """
    SELECT units, AVG(units) OVER () AS a FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, min_window, "x")[1] is None
    assert loop.submit(ctx, avg_window, "x")[1] is None


def test_identity_position_distinguishes_measures(ctx: ToolContext) -> None:
    """Identity after the measure word distinguishes ("average units"
    vs "average unit price", "average lab fee" vs a materials-fee
    window sharing only "fee"); group words before it do not
    ("department minimum tuition" is "minimum tuition")."""
    avg_units = """
    SELECT units, AVG(units) OVER () AS a FROM courses WHERE units > 5
    """
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report average units across "
        "all courses. Report average unit price among those courses.",
    )
    assert loop.submit(ctx, avg_units, "x")[1] is None
    _ctx_for(
        ctx,
        "Show only courses above 5 units with the average lab fee across all courses.",
    )
    materials = """
    SELECT units, AVG(price) OVER () AS materials_fee
    FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, materials, "x")[1] is not None
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report department minimum "
        "tuition across all courses. Report minimum tuition among "
        "those courses.",
    )
    assert window_scope.contract(ctx).scope == "unknown"


def test_shared_clause_lists_and_group_heads(ctx: ToolContext) -> None:
    """An Oxford list shares one clause, identity stated once names
    every measure in it either way round, and a grouped displayed
    head ("the school average among those") is its own measure."""
    avg_units = """
    SELECT units, AVG(units) OVER () AS a FROM courses WHERE units > 5
    """
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report average, minimum and "
        "maximum units across all courses.",
    )
    assert loop.submit(ctx, avg_units, "x")[1] is None
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report average units and "
        "minimum across all courses. Report minimum price among "
        "those courses.",
    )
    min_units = """
    SELECT units, MIN(units) OVER () AS m FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, min_units, "x")[1] is None
    _ctx_for(
        ctx,
        "Show only courses above 5 units with the average units "
        "across all courses and the school average among those "
        "courses.",
    )
    assert loop.submit(ctx, avg_units, "x")[1] is None


def test_group_only_phrase_contradicts_its_own_group(ctx: ToolContext) -> None:
    """ "the department minimum among those" names no column, but it
    contradicts a wider minimum for every department; grouping words
    before the cue ("average units per department across all") are
    not column identity either."""
    dept_min = """
    SELECT department, units,
           MIN(units) OVER (PARTITION BY department) AS dept_min
    FROM courses WHERE units > 5
    """
    for question in (
        "Show only courses above 5 units with the minimum units for "
        "every department. Take the department minimum among those "
        "courses.",
        "Show only courses above 5 units with the minimum units for "
        "every department, using the department minimum among those "
        "courses.",
    ):
        _ctx_for(ctx, question)
        assert loop.submit(ctx, dept_min, "x")[1] is not None, question
    avg_units = """
    SELECT department, units,
           AVG(units) OVER (PARTITION BY department) AS a
    FROM courses WHERE units > 5
    """
    _ctx_for(
        ctx,
        "Show only courses above 5 units with the average units per "
        "department across all courses.",
    )
    assert loop.submit(ctx, avg_units, "x")[1] is None
    _ctx_for(
        ctx,
        "Show only courses above 5 units with the minimum units in "
        "each department across all courses.",
    )
    assert loop.submit(ctx, dept_min, "x")[1] is None


def test_subset_identity_is_not_a_restatement(ctx: ToolContext) -> None:
    """ "average units among those" beside a wider "average unit
    price" is a different measure, though its identity is a subset
    of the head's; the wider contract must survive in both orders."""
    narrowed_price = """
    SELECT units, AVG(price) OVER () AS unit_price
    FROM courses WHERE units > 5
    """
    _ctx_for(
        ctx,
        "Show only courses above 5 units, report average unit price "
        "across all courses and average units among those courses.",
    )
    assert loop.submit(ctx, narrowed_price, "x")[1] is None
    _ctx_for(
        ctx,
        "Show only courses above 5 units, report average units among "
        "those courses and average unit price across all courses.",
    )
    assert loop.submit(ctx, narrowed_price, "x")[1] is None


def test_phrase_with_more_words_than_column_still_holds(
    ctx: ToolContext,
) -> None:
    """ "average unit price" against AVG(price) is a full match even
    though the phrase uses more words than the column name."""
    _ctx_for(
        ctx,
        "Show only courses above 5 units with the average unit price "
        "across all courses.",
    )
    narrowed = """
    SELECT units, AVG(price) OVER () AS a FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, narrowed, "x")[1] is None


def test_last_attempt_exception_waits_for_the_final_turn(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Earlier calls in one reply can exhaust the tool-call budget
    before a submission, but the loop still offers a final model
    turn after it: the held shape is refused there, not accepted
    unresolved a turn early."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_TOOL_CALLS", "2")
    question = (
        "Show only courses above 5 units. Report minimum units across all courses."
    )
    held = """
    SELECT units, MIN(units) OVER () AS m FROM courses WHERE units > 5
    """
    correct = """
    SELECT units, m FROM (
        SELECT units, MIN(units) OVER () AS m FROM courses
    ) measured WHERE units > 5
    """
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    call("run_sql", "1", sql="SELECT units FROM courses"),
                    call("run_sql", "2", sql="SELECT price FROM courses"),
                    call("submit", "3", sql=held, response="x"),
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[call("submit", "4", sql=correct, response="x")],
            ),
        ]
    )
    result = loop.run_episode(model, ctx, question)
    assert result.reason == "submitted"
    assert result.submission is not None
    assert "WHERE units > 5" in result.submission.sql
    assert not result.window_population_unresolved
    observations = [t["content"] for t in result.trajectory if t["role"] == "tool"]
    assert any(o.startswith("Not accepted.") for o in observations)


def test_final_turn_still_accepts_unresolved(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the final model turn itself there is no correction turn
    left, so the held shape is accepted and marked unresolved."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_TOOL_CALLS", "1")
    question = (
        "Show only courses above 5 units. Report minimum units across all courses."
    )
    held = """
    SELECT units, MIN(units) OVER () AS m FROM courses WHERE units > 5
    """
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[call("run_sql", "1", sql="SELECT units FROM courses")],
            ),
            AIMessage(
                content="",
                tool_calls=[call("submit", "2", sql=held, response="x")],
            ),
        ]
    )
    result = loop.run_episode(model, ctx, question)
    assert result.reason == "submitted"
    assert result.window_population_unresolved


def test_display_clause_naming_other_column_is_not_restatement(
    ctx: ToolContext,
) -> None:
    """The display filter names price, but the average price among
    those courses is still a different measure from the wider
    average units, which holds when narrowed."""
    _ctx_for(
        ctx,
        "Show the average units across all courses, only courses "
        "with price above 100, and the average price among those courses.",
    )
    broad = """
    SELECT units, AVG(units) OVER () AS a FROM courses WHERE units > 5
    """
    displayed = """
    SELECT units, AVG(price) OVER () AS a FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, broad, "x")[1] is None
    assert loop.submit(ctx, displayed, "x")[1] is not None


def test_shared_clause_head_does_not_swallow_later_measure(
    ctx: ToolContext,
) -> None:
    """ "minimum price and average units across all courses" scopes
    both; a later average price among those courses is a third
    measure, not a restatement that vetoes the shared clause."""
    _ctx_for(
        ctx,
        "Show only courses above 5 units, with the minimum price and "
        "average units across all courses, only courses with price "
        "above 100, and the average price among those courses.",
    )
    assert {
        (s.scope, s.measure) for s in window_scope.contract(ctx).scoped_measures
    } == {("all", "min"), ("all", "avg"), ("displayed", "avg")}
    sql = """
    SELECT units, MIN(price) OVER () AS m FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, sql, "x")[1] is None


def test_grouping_segment_does_not_swallow_later_measure(
    ctx: ToolContext,
) -> None:
    """ "average units across all courses for each price tier, and
    the average price among those" keeps both measures."""
    _ctx_for(
        ctx,
        "List courses with price above 100 with the average units "
        "across all courses for each price tier, and the average "
        "price among those courses.",
    )
    sql = """
    SELECT units, AVG(units) OVER () AS a FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, sql, "x")[1] is None


def test_opposing_scopes_same_kind_average_price(ctx: ToolContext) -> None:
    """Average units over all, average price over the shown rows: kind
    alone does not merge them, identity keeps them apart."""
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report average units across "
        "all courses. Report average price among those courses.",
    )
    displayed = """
    SELECT units, AVG(price) OVER () AS avg_price
    FROM courses WHERE units > 5
    """
    broad = """
    SELECT units, AVG(units) OVER () AS avg_units
    FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, displayed, "x")[1] is not None
    assert loop.submit(ctx, broad, "x")[1] is None


def test_shared_clause_scopes_every_measure_it_names(ctx: ToolContext) -> None:
    """ "average and minimum units among those" scopes both: the
    average's contradiction with a wider average is not lost, and a
    shared wider clause keeps the uncontradicted measure."""
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report average units across "
        "all courses. Report average and minimum units among those courses.",
    )
    avg_window = """
    SELECT units, AVG(units) OVER () AS a FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, avg_window, "x")[1] is not None
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report average and minimum "
        "units across all courses. Report average units among those courses.",
    )
    min_window = """
    SELECT units, MIN(units) OVER () AS m FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, avg_window, "x")[1] is not None
    assert loop.submit(ctx, min_window, "x")[1] is None


def test_comma_does_not_end_the_among_veto(ctx: ToolContext) -> None:
    """A comma before the population phrase does not turn a grouped
    average among active courses, or a retained-only minimum, into a
    wider contract."""
    _ctx_for(
        ctx,
        "Show only courses above 5 units, with the average units for "
        "every department, among active courses.",
    )
    sql = """
    SELECT department, units, AVG(units) OVER (PARTITION BY department) AS a
    FROM courses WHERE status = 'active' AND units > 5
    """
    assert loop.submit(ctx, sql, "x")[1] is not None
    _ctx_for(
        ctx,
        "Show only courses above 5 units, with minimum units across "
        "all courses, counting retained courses only.",
    )
    assert loop.submit(ctx, _SCALAR_AVG_WINDOW_MIN, "x")[1] is not None


def test_no_question_never_holds(ctx: ToolContext) -> None:
    _ctx_for(ctx, "")
    assert loop.submit(ctx, W1, "x")[1] is not None


def test_eligibility_prefilter_with_display_outside_is_not_held(
    ctx: ToolContext,
) -> None:
    sql = f"""
    WITH eligible AS (SELECT * FROM courses WHERE units >= 2),
    measured AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m FROM eligible
    )
    SELECT department, units, m FROM measured WHERE {_ABOVE_COHORT}
    """
    _ctx_for(ctx, Q_ALL)
    assert loop.submit(ctx, sql, "x")[1] is not None


def test_duplicate_filter_after_prefilter_is_still_held(ctx: ToolContext) -> None:
    sql = f"""
    WITH f AS (SELECT * FROM courses WHERE {_ABOVE_COHORT})
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM f WHERE {_ABOVE_COHORT}
    """
    _ctx_for(ctx, Q_ALL)
    assert loop.submit(ctx, sql, "x")[1] is None


def test_named_window_partition_only_filter_is_left_alone() -> None:
    sql = """
    SELECT department, units, MIN(units) OVER w AS m FROM courses
    WHERE department = 'math'
    WINDOW w AS (PARTITION BY department)
    """
    assert _findings(sql) == []


def test_inner_join_on_filter_is_a_candidate() -> None:
    sql = """
    SELECT c.department, c.units,
           MIN(c.units) OVER (PARTITION BY c.department) AS m
    FROM courses c JOIN (SELECT AVG(units) AS a FROM courses) k
      ON c.units > k.a
    """
    assert len(_findings(sql)) == 1


def test_filter_clause_is_a_candidate() -> None:
    sql = f"""
    SELECT department, units,
           MIN(units) FILTER (WHERE {_ABOVE_COHORT})
               OVER (PARTITION BY department) AS m
    FROM courses
    """
    assert len(_findings(sql)) == 1


def test_last_attempt_accepts_but_marks_unresolved(ctx: ToolContext) -> None:
    _ctx_for(ctx, Q_ALL)
    ctx.last_answer_attempt = True
    submission = loop.submit(ctx, W1, "x")[1]
    assert submission is not None
    assert submission.window_population_unresolved is True


def test_top_n_limit_is_the_post_window_restriction(ctx: ToolContext) -> None:
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE units > 5
    ORDER BY units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses with the department minimum across all courses.",
    )
    # The LIMIT does not excuse the WHERE narrowing the window first.
    assert loop.submit(ctx, sql, "x")[1] is None


def test_grouped_having_narrows_before_the_window(ctx: ToolContext) -> None:
    sql = """
    SELECT department, SUM(units) AS total, MIN(SUM(units)) OVER () AS best
    FROM courses GROUP BY department HAVING SUM(units) > 20
    """
    assert len(_findings(sql)) == 1
    _ctx_for(
        ctx,
        "Show departments with total units over 20, with the smallest "
        "department total across all departments.",
    )
    assert loop.submit(ctx, sql, "x")[1] is None


def test_llm_extraction_can_state_the_wider_contract(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Model:
        def with_structured_output(self, *_a: object, **_k: object) -> None:
            return None

    monkeypatch.setattr(
        window_scope,
        "invoke_with_structured_output",
        lambda *_: window_scope.WindowScope(
            scope="all",
            measure="min",
            measure_phrase="smallest course size overall",
            display_phrase="list courses bigger than average",
            display_kind="condition",
        ),
    )
    ctx.prediction_llm = _Model()
    _ctx_for(
        ctx,
        "For each department, what is its smallest course size overall? "
        "List courses bigger than average.",
    )
    assert loop.submit(ctx, W1, "x")[1] is None


def test_ungrounded_llm_extraction_never_holds(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Model:
        def with_structured_output(self, *_a: object, **_k: object) -> None:
            return None

    monkeypatch.setattr(
        window_scope,
        "invoke_with_structured_output",
        lambda *_: window_scope.WindowScope(
            scope="all",
            measure="min",
            measure_phrase="minimum across all courses",
            display_phrase="show only some",
            display_kind="condition",
        ),
    )
    ctx.prediction_llm = _Model()
    _ctx_for(ctx, "Show courses with a department minimum.")
    assert loop.submit(ctx, W1, "x")[1] is not None


def test_hint_mode_never_holds(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_WINDOW_POPULATION_CHECK", "hint")
    _ctx_for(ctx, Q_ALL)
    assert loop.submit(ctx, W1, "x")[1] is not None


def test_scalar_subquery_is_not_a_source(ctx: ToolContext) -> None:
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m,
           (SELECT COUNT(*) FROM courses c2 WHERE c2.units > 10) AS big
    FROM courses
    """
    assert _findings(sql) == []
    _ctx_for(ctx, Q_ALL)
    assert loop.submit(ctx, sql, "x")[1] is not None


def test_qualifying_population_is_not_held(ctx: ToolContext) -> None:
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE units >= 8
    """
    _ctx_for(
        ctx,
        "Show courses with at least 8 units and, for each department, "
        "the minimum over all qualifying courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None


def test_broad_word_quantifying_shown_rows_is_not_all(ctx: ToolContext) -> None:
    _ctx_for(ctx, "List all big courses with the minimum per department.")
    assert loop.submit(ctx, W1, "x")[1] is not None


def test_grouped_partition_filter_still_narrows() -> None:
    sql = """
    SELECT department, SUM(units) AS total, MIN(SUM(units)) OVER () AS best
    FROM courses WHERE department NOT IN ('chem', 'gym')
    GROUP BY department
    """
    assert len(_findings(sql)) == 1


def test_qualified_duplicate_filter_is_still_held(ctx: ToolContext) -> None:
    sql = f"""
    WITH f AS (SELECT * FROM courses WHERE {_ABOVE_COHORT}),
    m AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m FROM f
    )
    SELECT * FROM m WHERE m.{_ABOVE_COHORT}
    """
    _ctx_for(ctx, Q_ALL)
    assert loop.submit(ctx, sql, "x")[1] is None


def test_trivial_outer_filter_does_not_clear_hold(ctx: ToolContext) -> None:
    sql = f"""
    WITH f AS (SELECT * FROM courses WHERE {_ABOVE_COHORT}),
    m AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m FROM f
    )
    SELECT * FROM m WHERE units IS NOT NULL
    """
    _ctx_for(ctx, Q_ALL)
    assert loop.submit(ctx, sql, "x")[1] is None


def test_per_group_wording_is_not_the_wider_contract(ctx: ToolContext) -> None:
    sql = """
    SELECT department, units, AVG(units) OVER (PARTITION BY department) AS a
    FROM courses WHERE units >= 8
    """
    _ctx_for(
        ctx,
        "Show only courses with at least 8 units and the average units "
        "for every department among those courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None


def test_matching_population_is_not_held(ctx: ToolContext) -> None:
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE units >= 8
    """
    _ctx_for(
        ctx,
        "Show only courses with at least 8 units and the minimum over "
        "all matching courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None


def test_is_null_display_filter_outside_is_not_held(ctx: ToolContext) -> None:
    sql = """
    WITH eligible AS (
        SELECT * FROM courses WHERE units >= 2 OR units IS NULL
    ),
    measured AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m FROM eligible
    )
    SELECT department, units, m FROM measured WHERE units IS NULL
    """
    _ctx_for(ctx, Q_ALL)
    assert loop.submit(ctx, sql, "x")[1] is not None


def test_null_guard_on_measured_column_does_not_narrow(ctx: ToolContext) -> None:
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE units IS NOT NULL ORDER BY units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses with the department minimum across all courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None


def test_left_joined_derived_filter_does_not_narrow(ctx: ToolContext) -> None:
    sql = """
    SELECT c.department, c.units,
           MIN(c.units) OVER (PARTITION BY c.department) AS m
    FROM courses c
    LEFT JOIN (SELECT department FROM courses WHERE units > 10) big
      ON big.department = c.department
    ORDER BY c.units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses with the department minimum across all courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None


def test_top_n_eligibility_filter_is_not_held(ctx: ToolContext) -> None:
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE status = 'active'
    ORDER BY units DESC LIMIT 5
    """
    _ctx_for(
        ctx,
        "Show the top 5 active courses by units with their department minimum across "
        "all active courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None


def test_partition_alias_lineage_is_not_a_narrowing_filter() -> None:
    for sql in (
        """
        WITH f AS (
            SELECT department AS d, units FROM courses
            WHERE department = 'math'
        )
        SELECT d, units, MIN(units) OVER (PARTITION BY d) AS m FROM f
        """,
        """
        SELECT d, units, MIN(units) OVER (PARTITION BY d) AS m
        FROM (
            SELECT department AS d, units FROM courses
            WHERE department = 'math'
        ) f
        """,
    ):
        assert _findings(sql) == [], sql
    # An actual source filter on a non-partition column still narrows.
    sql = """
    WITH f AS (
        SELECT department AS d, units FROM courses WHERE units > 5
    )
    SELECT d, units, MIN(units) OVER (PARTITION BY d) AS m FROM f
    """
    assert len(_findings(sql)) == 1


def test_null_guard_does_not_exempt_coalesce_measure() -> None:
    sql = """
    SELECT department, units,
           MIN(COALESCE(units, 0)) OVER (PARTITION BY department) AS m
    FROM courses WHERE units IS NOT NULL
    """
    assert len(_findings(sql)) == 1
    direct = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE units IS NOT NULL
    """
    assert _findings(direct) == []


def test_measure_is_selected_before_the_broad_cue(ctx: ToolContext) -> None:
    _ctx_for(
        ctx,
        "Show the department minimum over all courses, but only list "
        "courses above their department average.",
    )
    contract = window_scope.contract(ctx)
    assert contract.scope == "all"
    assert contract.measure == "min"
    assert "average" not in contract.measure_phrase
    assert loop.submit(ctx, W1, "x")[1] is None


_AVG_WINDOW = _WINDOW_AVG_SCALAR_MIN


def test_opposing_scopes_same_kind_different_column(ctx: ToolContext) -> None:
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report minimum price across "
        "all courses. Report minimum units among those courses.",
    )
    units_window = """
    SELECT units, MIN(units) OVER () AS m FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, units_window, "x")[1] is not None
    price_window = """
    SELECT units, MIN(price) OVER () AS m FROM courses WHERE units > 5
    """
    assert loop.submit(ctx, price_window, "x")[1] is None


def test_explicit_measures_do_not_call_the_extractor(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*_a: object, **_k: object) -> None:
        raise AssertionError("extractor called for explicit contracts")

    monkeypatch.setattr(window_scope, "invoke_with_structured_output", _boom)
    _ctx_for(
        ctx,
        "Show only courses above 5 units. Report average units across "
        "all courses. Report minimum units among those courses.",
    )
    assert loop.submit(ctx, _AVG_WINDOW, "x")[1] is None


def test_top_n_paid_eligibility_on_payment_column_is_not_held(
    ctx: ToolContext,
) -> None:
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE price > 0
    ORDER BY units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "across all paid courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None
    # A display threshold on the measured column is still held.
    held = sql.replace("price > 0", "units > 5")
    assert loop.submit(ctx, held, "x")[1] is None


def test_unresolved_rides_on_the_accepted_submission(ctx: ToolContext) -> None:
    _ctx_for(ctx, Q_ALL)
    ctx.last_answer_attempt = True
    _, submission = loop.submit(ctx, W1, "x")
    assert submission is not None
    assert submission.window_population_unresolved is True
    result = loop.EpisodeResult(submission, "submitted", 1, [])
    assert result.window_population_unresolved is True
    # A cleared submission is distinguishable.
    _ctx_for(ctx, Q_DISP)
    _, cleared = loop.submit(ctx, W1, "x")
    assert cleared is not None
    assert cleared.window_population_unresolved is False


def test_lineage_exemption_does_not_leak_to_namesake_source() -> None:
    for condition in ("g.department = 'eng'", "department = 'eng'"):
        sql = f"""
        WITH f AS (SELECT department AS d, units, status FROM courses),
             g AS (SELECT status, department FROM courses)
        SELECT f.d, f.units, MIN(f.units) OVER (PARTITION BY f.d) AS m
        FROM f JOIN g ON f.status = g.status
        WHERE {condition}
        """
        assert len(_findings(sql)) == 1, condition


def test_qualified_partition_alias_source_filter_is_left_alone() -> None:
    sql = """
    WITH f AS (
        SELECT c.department AS d, c.units FROM courses c
        WHERE c.department = 'math'
    )
    SELECT d, units, MIN(units) OVER (PARTITION BY d) AS m FROM f
    """
    assert _findings(sql) == []


def test_top_n_positivity_without_named_qualifier_is_held(
    ctx: ToolContext,
) -> None:
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE units > 0
    ORDER BY units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "across all courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is None
    reversed_sql = sql.replace("units > 0", "0 > units")
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "across all paid courses.",
    )
    assert loop.submit(ctx, reversed_sql, "x")[1] is None


def test_source_namesake_filter_without_rename_still_narrows() -> None:
    sql = """
    WITH f AS (
        SELECT c.department, c.units FROM courses c
        JOIN courses i ON i.status = c.status
        WHERE i.department = 'eng'
    )
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM f
    """
    assert len(_findings(sql)) == 1
    star = """
    WITH f AS (SELECT * FROM courses WHERE department = 'math')
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM f
    """
    assert _findings(star) == []


def test_top_n_positivity_under_active_qualifier_is_held(
    ctx: ToolContext,
) -> None:
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE status = 'active' AND units > 0
    ORDER BY units DESC LIMIT 5
    """
    _ctx_for(
        ctx,
        "Show the top 5 courses by units with the department minimum "
        "across all active courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is None


def test_star_source_partition_filter_is_left_alone() -> None:
    for sql in (
        """
        SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
        FROM (SELECT * FROM courses c WHERE c.department = 'math') s
        """,
        """
        SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
        FROM (SELECT c.* FROM courses c WHERE department = 'math') s
        """,
    ):
        assert _findings(sql) == [], sql


def test_top_n_measured_filter_behind_cast_is_held(ctx: ToolContext) -> None:
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM (
        SELECT department, CAST(units AS INT) AS units
        FROM courses WHERE units > 5
    ) s
    ORDER BY units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "across all courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is None


def test_top_n_measured_filter_behind_renamed_cast_is_held(
    ctx: ToolContext,
) -> None:
    sql = """
    SELECT department, u, MIN(u) OVER (PARTITION BY department) AS m
    FROM (
        SELECT department, CAST(units AS INT) AS u
        FROM courses WHERE units > 5
    ) s
    ORDER BY u DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "across all courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is None


# -- round 3: answer reachability, sensitivity, predicate kinds -------------


def test_unused_cte_window_does_not_hold_correct_answer(ctx: ToolContext) -> None:
    sql = """
    WITH junk AS (
        SELECT department, MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    ),
    measured AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses
    )
    SELECT department, units, m FROM measured WHERE units > 5
    """
    assert _findings(sql) == []
    _ctx_for(ctx, Q_ALL)
    ctx.last_answer_attempt = True
    _, submission = loop.submit(ctx, sql, "x")
    assert submission is not None
    assert submission.window_population_unresolved is False
    # Read only by another unused CTE, and never projected: same.
    chained = """
    WITH junk AS (
        SELECT department, MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    ),
    also_junk AS (SELECT department, m FROM junk)
    SELECT department, units FROM courses
    """
    assert _findings(chained) == []
    unprojected = """
    WITH measured AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    )
    SELECT department, units FROM measured
    """
    assert _findings(unprojected) == []


def test_used_cte_and_left_joined_window_still_narrow() -> None:
    used = """
    WITH measured AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    )
    SELECT department, units, m FROM measured
    """
    assert len(_findings(used)) == 1
    renamed = used.replace(
        "SELECT department, units, m", "SELECT department, units, m AS best"
    )
    assert len(_findings(renamed)) == 1
    left_joined = """
    SELECT c.department, c.units, s.m
    FROM courses c
    LEFT JOIN (
        SELECT department, MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    ) s ON s.department = c.department
    """
    assert len(_findings(left_joined)) == 1


def test_top_n_filter_clause_and_count_star_are_held(ctx: ToolContext) -> None:
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "across all courses.",
    )
    filtered = """
    SELECT department, units,
           MIN(units) FILTER (WHERE units > 5)
               OVER (PARTITION BY department) AS m
    FROM courses ORDER BY units DESC LIMIT 3
    """
    assert loop.submit(ctx, filtered, "x")[1] is None
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department count across all courses.",
    )
    counted = """
    SELECT department, units, COUNT(*) OVER (PARTITION BY department) AS n
    FROM courses WHERE units > 5
    ORDER BY units DESC LIMIT 3
    """
    assert loop.submit(ctx, counted, "x")[1] is None
    assert (
        loop.submit(ctx, counted.replace("units > 5", "units IS NOT NULL"), "x")[1]
        is None
    )


def test_filter_null_guard_and_distinct_count_are_not_held() -> None:
    assert (
        _findings(
            """
        SELECT department, units,
               MIN(units) FILTER (WHERE units IS NOT NULL)
                   OVER (PARTITION BY department) AS m
        FROM courses
        """
        )
        == []
    )
    assert (
        _findings(
            """
        SELECT department, units,
               COUNT(DISTINCT units) OVER (PARTITION BY department) AS n
        FROM courses WHERE units IS NOT NULL
        """
        )
        == []
    )


def test_top_n_predicate_kind_must_match_named_qualifier(
    ctx: ToolContext,
) -> None:
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE {condition}
    ORDER BY units DESC LIMIT 3
    """
    cases = [
        ("all nonzero courses", "units > 0", False),
        ("all nonzero courses", "units <> 0", True),
        ("all positive courses", "units <> 0", False),
        ("all positive courses", "0 < units", True),
        ("all paid courses", "units <> 0", False),
        ("all courses", "status = 'active'", False),
        ("all active courses", "status = 'inactive'", False),
        ("all active courses", "status = 'active'", True),
        ("all active courses", "units IS NOT NULL AND status = 'active'", True),
    ]
    for population, condition, accepted in cases:
        _ctx_for(
            ctx,
            "Show the top 3 courses by units with the department minimum "
            f"across {population}.",
        )
        observation, submission = loop.submit(ctx, sql.format(condition=condition), "x")
        assert (submission is not None) is accepted, (population, condition)
        if not accepted:
            assert "measures over the wider population" in observation


def test_union_cte_and_scalar_projection_windows_still_narrow() -> None:
    union_cte = """
    WITH m AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
        UNION ALL
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    )
    SELECT department, units, m FROM m
    """
    assert _findings(union_cte)
    scalar = """
    WITH r AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS dmin
        FROM courses WHERE units > 5
    )
    SELECT c.department, c.units,
           (SELECT r.dmin FROM r WHERE r.department = c.department
            LIMIT 1) AS dmin
    FROM courses c WHERE c.units > 5
    """
    assert _findings(scalar)


def test_top_n_boolean_flag_and_second_broad_word(ctx: ToolContext) -> None:
    for condition in ("is_active = TRUE", "TRUE = is_active", "is_active IS TRUE"):
        conjunct = (
            sqlglot.parse_one(f"SELECT * FROM courses WHERE {condition}")
            .args["where"]
            .this
        )
        assert window_population._predicate_kind(conjunct) == (
            window_population.PopulationPredicate("flag", "active", "is_active")
        ), condition
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE price > 0
    ORDER BY units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the minimum units for "
        "every department across all paid courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None


def test_derived_union_alias_and_scalar_display_filter(ctx: ToolContext) -> None:
    derived = """
    SELECT t.department, t.units, t.m
    FROM (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
        UNION ALL
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    ) t
    """
    assert _findings(derived)
    null_guard = """
    SELECT t.department, t.units,
           MIN(t.units) OVER (PARTITION BY t.department) AS m
    FROM (
        SELECT department, units FROM courses WHERE units IS NOT NULL
        UNION ALL
        SELECT department, units FROM courses WHERE units IS NOT NULL
    ) t
    """
    assert _findings(null_guard) == []
    scalar = """
    WITH r AS (
        SELECT department, MIN(units) OVER (PARTITION BY department) AS dmin
        FROM courses WHERE status = 'active'
    )
    SELECT c.department, c.units,
           (SELECT r.dmin FROM r WHERE r.department = c.department
            LIMIT 1) AS dmin
    FROM courses c WHERE c.units > 5
    """
    _ctx_for(
        ctx,
        "Show only courses above 5 units with the department minimum "
        "across all active courses.",
    )
    assert loop.submit(ctx, scalar, "x")[1] is not None


def test_unaliased_window_column_list_and_self_join_reach() -> None:
    column_list = """
    WITH w(department, units, m) AS (
        SELECT department, units, MIN(units) OVER (PARTITION BY department)
        FROM courses WHERE units > 5
    )
    SELECT department, units, m FROM w
    """
    assert _findings(column_list)
    self_join = """
    WITH w AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    )
    SELECT a.department, b.m FROM w a JOIN w b ON a.department = b.department
    """
    assert _findings(self_join)


def test_self_join_lineage_uses_every_binding() -> None:
    sql = """
    WITH w AS (
        SELECT department AS d, units
        FROM courses WHERE department = 'math'
    )
    SELECT z.d, z.units,
           MIN(z.units) OVER (PARTITION BY z.d) AS m
    FROM w z JOIN w a ON z.d = a.d
    """
    assert _findings(sql) == []


def test_column_list_exposed_name_reaches_answer() -> None:
    cte = """
    WITH w(department, units, displayed_min) AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS internal_min
        FROM courses WHERE units > 5
    )
    SELECT department, units, displayed_min FROM w
    """
    assert _findings(cte)
    derived = """
    SELECT department, units, displayed_min FROM (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS internal_min
        FROM courses WHERE units > 5
    ) w(department, units, displayed_min)
    """
    assert _findings(derived)
    unused = cte.replace("displayed_min FROM w", "units FROM w")
    assert _findings(unused) == []


def test_correlated_scalar_reference_reaches_answer() -> None:
    for scalar in ("(SELECT w.m)", "(SELECT w.m FROM courses c LIMIT 1)"):
        sql = f"""
        WITH w AS (
            SELECT department, units,
                   MIN(units) OVER (PARTITION BY department) AS m
            FROM courses WHERE units > 5
        )
        SELECT department, units, {scalar} AS m FROM w
        """
        assert _findings(sql), scalar
    shadowed = """
    WITH w AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    )
    SELECT department, units,
           (SELECT w.m FROM courses w LIMIT 1) AS m
    FROM w
    """
    assert _findings(shadowed) == []


def test_paid_exemption_needs_a_payment_column(ctx: ToolContext) -> None:
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE {condition}
    ORDER BY units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "across all paid courses.",
    )
    assert loop.submit(ctx, sql.format(condition="units > 0"), "x")[1] is None
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "across all paid courses.",
    )
    assert loop.submit(ctx, sql.format(condition="price > 0"), "x")[1] is not None


def test_every_binding_and_column_list_lineage_controls() -> None:
    # Equated bindings exempt; a status join does not equate departments.
    equated = """
    WITH w AS (
        SELECT department AS d, units
        FROM courses WHERE department = 'math'
    )
    SELECT a.d, a.units, MIN(a.units) OVER (PARTITION BY a.d) AS m
    FROM w z JOIN w a ON z.d = a.d
    """
    assert _findings(equated) == []
    status_join = equated.replace(
        "SELECT department AS d, units", "SELECT department AS d, units, status"
    ).replace("ON z.d = a.d", "ON z.status = a.status")
    assert len(_findings(status_join)) == 1
    # A consumer that drops the column is a dead end, not an exemption.
    dead_end = """
    WITH w AS (
        SELECT department AS d, units, status
        FROM courses WHERE department = 'math'
    ), x AS (SELECT status FROM w)
    SELECT z.d, z.units, MIN(z.units) OVER (PARTITION BY z.d) AS m
    FROM w z JOIN x ON x.status = z.status
    """
    assert len(_findings(dead_end)) == 1
    # Column lists rename lineage by position, both ways.
    listed = """
    WITH f(d, u) AS (
        SELECT department, units FROM courses WHERE department = 'math'
    )
    SELECT d, u, MIN(u) OVER (PARTITION BY d) AS m FROM f
    """
    assert _findings(listed) == []
    swapped = listed.replace("f(d, u)", "f(u, d)").replace(
        "SELECT d, u, MIN(u) OVER (PARTITION BY d)",
        "SELECT u, d, MIN(d) OVER (PARTITION BY d)",
    )
    assert len(_findings(swapped)) == 1


# -- round 5: measure, frame, join and named-window identity --------------


def _hint(ctx: ToolContext, sql: str) -> str:
    return window_population.run_sql_hint(ctx, _findings(sql), 4000)


def test_measure_identity_specific_match_and_mismatch(ctx: ToolContext) -> None:
    # The broad measure is computed correctly; the filtered window
    # measures a different column for a different population.
    sql = """
    SELECT department, units,
           MIN(units) OVER (PARTITION BY department) AS a,
           MIN(price) FILTER (WHERE status = 'active')
               OVER (PARTITION BY department) AS b
    FROM courses ORDER BY units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None
    assert _hint(ctx, sql) == ""
    # The CodeRabbit shape verbatim in spirit: tuition vs materials fee.
    tuition = """
    SELECT department, tuition,
           MIN(tuition) OVER (PARTITION BY department) AS a,
           MIN(materials_fee) FILTER (WHERE remote = TRUE)
               OVER (PARTITION BY department) AS b
    FROM courses ORDER BY tuition DESC LIMIT 5
    """
    _ctx_for(
        ctx,
        "Show the top 5 courses by tuition with the department minimum "
        "tuition across all courses.",
    )
    # tuition/materials_fee are not in the fixture catalog, so judge
    # this shape at the hint/refusal layer rather than loop.submit.
    assert _hint(ctx, tuition) == ""
    assert window_population.submit_refusal(ctx, _findings(tuition), tuition) is None
    # Both narrowed: held, and only the named measure is listed.
    both = sql.replace("FROM courses", "FROM courses WHERE units > 5")
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    observation, submission = loop.submit(ctx, both, "x")
    assert submission is None
    assert "MIN(units)" in observation
    assert "MIN(price)" not in observation


def test_measure_identity_ambiguous_is_advisory(ctx: ToolContext) -> None:
    sql = """
    SELECT department, units,
           MIN(units) OVER (PARTITION BY department) AS a,
           MIN(price) FILTER (WHERE status = 'active')
               OVER (PARTITION BY department) AS b
    FROM courses ORDER BY units DESC LIMIT 3
    """
    # The phrase names no column, so either window could be the measure
    # and one of them is computed over the whole population.
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "across all courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None
    hint = _hint(ctx, sql)
    assert "MIN(price)" in hint
    assert "check whether" in hint
    # Same column, one correct and one filtered: also ambiguous.
    same = sql.replace("MIN(price)", "MIN(units)")
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    assert loop.submit(ctx, same, "x")[1] is not None
    assert "check whether" in _hint(ctx, same)
    # Same column, both filtered: whichever is meant, it is narrowed.
    both_filtered = """
    SELECT department, units,
           MIN(units) FILTER (WHERE status = 'active')
               OVER (PARTITION BY department) AS a,
           MIN(units) FILTER (WHERE price > 5)
               OVER (PARTITION BY department) AS b
    FROM courses ORDER BY units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    observation, submission = loop.submit(ctx, both_filtered, "x")
    assert submission is None
    assert observation.count("MIN(units)") >= 2


def test_measure_identity_renames_and_plain_aggregate_rivals(
    ctx: ToolContext,
) -> None:
    # The measured column reaches the window renamed; its source name
    # still identifies it against an unfiltered rival.
    renamed = """
    WITH f AS (
        SELECT department, units AS credits, price FROM courses
        WHERE units > 5
    )
    SELECT department, credits,
           MIN(credits) OVER (PARTITION BY department) AS a,
           MIN(price) OVER (PARTITION BY department) AS b
    FROM f ORDER BY credits DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    assert loop.submit(ctx, renamed, "x")[1] is None
    # A plain aggregate already computes the broad measure; the filtered
    # window of another column is not held.
    scalar = """
    SELECT department, units,
           (SELECT MIN(units) FROM courses c2
            WHERE c2.department = courses.department) AS a,
           MIN(price) FILTER (WHERE status = 'active')
               OVER (PARTITION BY department) AS b
    FROM courses ORDER BY units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    assert loop.submit(ctx, scalar, "x")[1] is not None
    assert _hint(ctx, scalar) == ""
    # COUNT(*) has no column to match; kind alone still holds it beside
    # a correct minimum.
    counted = """
    SELECT department, units,
           COUNT(*) FILTER (WHERE units > 5)
               OVER (PARTITION BY department) AS n,
           MIN(units) OVER (PARTITION BY department) AS a
    FROM courses ORDER BY units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department count across all courses.",
    )
    assert loop.submit(ctx, counted, "x")[1] is None


def test_measure_terms_stop_at_the_broad_cue() -> None:
    contract = window_scope.WindowContract(
        scope="all",
        measure="min",
        measure_phrase="department minimum tuition across all remote courses",
        display_kind="top_n",
    )
    assert contract.measure_terms == frozenset({"department", "tuition"})


def test_null_guard_loses_exemption_under_positional_frame(
    db: sqlite3.Connection,
) -> None:
    sql = """
    SELECT department, units,
           MIN(units) OVER (
               PARTITION BY department
               ORDER BY COALESCE(units, 8)
               ROWS BETWEEN 1 PRECEDING AND CURRENT ROW
           ) AS m
    FROM courses WHERE units IS NOT NULL
    """
    assert len(_findings(sql)) == 1
    unfiltered = db.execute(sql.replace("WHERE units IS NOT NULL", "")).fetchall()
    filtered = db.execute(sql).fetchall()
    # chem 4, NULL, 12: the NULL row occupies a frame position, so the
    # 12 row's minimum is 12 unfiltered and 4 filtered.
    assert ("chem", 12, 12) in unfiltered
    assert ("chem", 12, 4) in filtered
    groups = sql.replace("ROWS BETWEEN", "GROUPS BETWEEN")
    assert len(_findings(groups)) == 1
    assert ("chem", 12, 4) in db.execute(groups).fetchall()


@pytest.mark.parametrize(
    "frame",
    [
        "",
        "ORDER BY units",
        "ORDER BY units ROWS UNBOUNDED PRECEDING",
        "ORDER BY units ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
        "ORDER BY units ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING",
        "ORDER BY units RANGE BETWEEN 2 PRECEDING AND CURRENT ROW",
        "ORDER BY units RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW "
        "EXCLUDE CURRENT ROW",
        "ORDER BY units GROUPS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
    ],
)
def test_null_guard_keeps_exemption_under_value_frame(frame: str) -> None:
    sql = f"""
    SELECT department, units,
           MIN(units) OVER (PARTITION BY department {frame}) AS m
    FROM courses WHERE units IS NOT NULL
    """
    assert _findings(sql) == [], frame


@pytest.mark.parametrize(
    "frame",
    [
        "ORDER BY units ROWS 1 PRECEDING",
        "ORDER BY units ROWS BETWEEN CURRENT ROW AND 1 FOLLOWING",
        "ORDER BY units ROWS BETWEEN 1 PRECEDING AND UNBOUNDED FOLLOWING",
        "ORDER BY units GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW",
        "ORDER BY units ROWS BETWEEN 1 PRECEDING AND CURRENT ROW EXCLUDE TIES",
    ],
)
def test_null_guard_loses_exemption_under_bounded_frame(frame: str) -> None:
    sql = f"""
    SELECT department, units,
           MIN(units) OVER (PARTITION BY department {frame}) AS m
    FROM courses WHERE units IS NOT NULL
    """
    assert len(_findings(sql)) == 1, frame


def test_filter_null_guard_and_prefilter_frame() -> None:
    # The FILTER guard keeps its exemption even under a bounded frame:
    # the frame rows remain, the aggregate already ignores NULL inputs.
    assert (
        _findings(
            """
        SELECT department, units,
               MIN(units) FILTER (WHERE units IS NOT NULL)
                   OVER (PARTITION BY department ORDER BY units
                         ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS m
        FROM courses
        """
        )
        == []
    )
    # A prefilter CTE removing NULL rows before a bounded frame narrows.
    assert _findings(
        """
        WITH f AS (SELECT * FROM courses WHERE units IS NOT NULL)
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department ORDER BY units
                                ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS m
        FROM f
        """
    )
    for aggregate in ("SUM(units)", "AVG(units)", "COUNT(units)"):
        bounded = f"""
        SELECT department, units,
               {aggregate} OVER (PARTITION BY department ORDER BY units
                                ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS m
        FROM courses WHERE units IS NOT NULL
        """
        assert len(_findings(bounded)) == 1, aggregate
        whole = bounded.replace(
            "ORDER BY units\n                                ROWS BETWEEN 1 PRECEDING AND CURRENT ROW",
            "",
        )
        assert _findings(whole) == [], aggregate


def test_preserved_side_filters_are_row_flow() -> None:
    right = """
    SELECT c.department, c.units,
           MIN(c.units) OVER (PARTITION BY c.department) AS m
    FROM courses a
    RIGHT JOIN (SELECT department, units FROM courses WHERE units > 5) c
      ON a.department = c.department
    """
    assert len(_findings(right)) == 1
    assert _findings(right.replace(" WHERE units > 5", "")) == []
    # FROM is the nullable side of a RIGHT join; its filter does not
    # narrow a window reading only the preserved side.
    nullable_from = """
    SELECT c.department, c.units,
           MIN(c.units) OVER (PARTITION BY c.department) AS m
    FROM (SELECT department, units FROM courses WHERE units > 10) a
    RIGHT JOIN courses c ON a.department = c.department
    """
    assert _findings(nullable_from) == []
    # FULL: a filtered side narrows a window reading that side, not one
    # reading only the other side.
    full_left_read = """
    SELECT a.department, a.units,
           MIN(a.units) OVER (PARTITION BY a.department) AS m
    FROM (SELECT department, units FROM courses WHERE units > 5) a
    FULL JOIN courses b ON a.department = b.department
    """
    assert len(_findings(full_left_read)) == 1
    full_right_read = full_left_read.replace(
        "a.department, a.units", "b.department, b.units"
    ).replace(
        "MIN(a.units) OVER (PARTITION BY a.department)",
        "MIN(b.units) OVER (PARTITION BY b.department)",
    )
    assert _findings(full_right_read) == []
    full_filtered_right = """
    SELECT c.department, c.units,
           MIN(c.units) OVER (PARTITION BY c.department) AS m
    FROM courses a
    FULL JOIN (SELECT department, units FROM courses WHERE units > 5) c
      ON a.department = c.department
    """
    assert len(_findings(full_filtered_right)) == 1
    # LEFT: the nullable side narrows a window reading it.
    left_read = """
    SELECT c.department, b.units,
           MIN(b.units) OVER (PARTITION BY c.department) AS m
    FROM courses c
    LEFT JOIN (SELECT department, units FROM courses WHERE units > 5) b
      ON b.department = c.department
    """
    assert len(_findings(left_read)) == 1


def test_join_chain_preservation_and_cte_body() -> None:
    chain = """
    SELECT b.department, b.units,
           MIN(b.units) OVER (PARTITION BY b.department) AS m
    FROM (SELECT department, units FROM courses WHERE units > 5) a
    RIGHT JOIN courses b ON a.department = b.department
    LEFT JOIN (SELECT department, units FROM courses WHERE units > 6) c
      ON c.department = b.department
    JOIN (SELECT department, units FROM courses WHERE units > 7) e
      ON e.department = b.department
    """
    findings = _findings(chain)
    assert len(findings) == 1
    assert findings[0].filters == ("units > 7",)
    cte_body = """
    WITH j AS (
        SELECT c.department, c.units
        FROM courses a
        RIGHT JOIN (SELECT department, units FROM courses WHERE units > 5) c
          ON a.department = c.department
    )
    SELECT department, units,
           MIN(units) OVER (PARTITION BY department) AS m
    FROM j
    """
    assert len(_findings(cte_body)) == 1


def test_semi_and_anti_join_on() -> None:
    semi = sqlglot.parse_one(
        """
        SELECT c.department, c.units,
               MIN(c.units) OVER (PARTITION BY c.department) AS m
        FROM courses c
        SEMI JOIN courses b ON b.department = c.department AND c.units > 5
        """,
        read="duckdb",
    )
    assert len(window_population.find_shrunk_windows(semi)) == 1
    anti = sqlglot.parse_one(
        """
        SELECT c.department, c.units,
               MIN(c.units) OVER (PARTITION BY c.department) AS m
        FROM courses c
        ANTI JOIN courses b ON b.department = c.department AND c.units > 5
        """,
        read="duckdb",
    )
    assert len(window_population.find_shrunk_windows(anti)) == 1


def test_bare_boolean_filter_narrows() -> None:
    assert (
        len(
            _findings(
                """
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE is_active
        """
            )
        )
        == 1
    )
    assert (
        len(
            _findings(
                """
        SELECT department, units,
               MIN(units) FILTER (WHERE remote)
                   OVER (PARTITION BY department) AS m
        FROM courses
        """
            )
        )
        == 1
    )


def test_post_window_null_guard_uses_direct_argument() -> None:
    coalesce = """
    WITH measured AS (
        SELECT department, units,
               MIN(COALESCE(units, 0)) OVER (PARTITION BY department) AS m
        FROM courses WHERE price > 0
    )
    SELECT department, units, m FROM measured WHERE units IS NOT NULL
    """
    assert _findings(coalesce) == []
    direct = coalesce.replace("MIN(COALESCE(units, 0))", "MIN(units)")
    assert len(_findings(direct)) == 1
    # A prefilter that already null-rejects units makes the outer guard
    # a repeat, not a display restriction.
    implied = coalesce.replace("price > 0", "units > 5")
    assert len(_findings(implied)) == 1


def test_inherited_named_window_partition_and_frame() -> None:
    inherited = """
    SELECT department, units, MIN(units) OVER w AS m FROM courses
    WHERE department = 'math'
    WINDOW base AS (PARTITION BY department), w AS (base ORDER BY units)
    """
    assert _findings(inherited) == []
    assert len(_findings(inherited.replace("department = 'math'", "units > 5"))) == 1
    three = inherited.replace(
        "WINDOW base AS (PARTITION BY department), w AS (base ORDER BY units)",
        "WINDOW a AS (PARTITION BY department), b AS (a), w AS (b ORDER BY units)",
    )
    assert _findings(three) == []
    cycle = inherited.replace(
        "WINDOW base AS (PARTITION BY department), w AS (base ORDER BY units)",
        "WINDOW w AS (x), x AS (w)",
    )
    assert len(_findings(cycle)) == 1
    missing = """
    SELECT department, units, MIN(units) OVER w AS m FROM courses
    WHERE department = 'math'
    """
    assert len(_findings(missing)) == 1
    # A nested subquery's namesake definition does not exempt the outer.
    nested = """
    SELECT department, units, MIN(units) OVER w AS m,
           (SELECT MAX(units) OVER w FROM courses
            WINDOW w AS (PARTITION BY department)) AS x
    FROM courses WHERE department = 'math'
    WINDOW w AS (ORDER BY units)
    """
    assert len(_findings(nested)) == 1
    # Inherited and overriding frames lose the NULL-guard exemption.
    for window_clause in (
        "WINDOW w AS (PARTITION BY department ORDER BY units "
        "ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)",
        "WINDOW base AS (PARTITION BY department ORDER BY units "
        "ROWS BETWEEN 1 PRECEDING AND CURRENT ROW), w AS (base)",
    ):
        framed = f"""
        SELECT department, units, MIN(units) OVER w AS m FROM courses
        WHERE units IS NOT NULL
        {window_clause}
        """
        assert len(_findings(framed)) == 1, window_clause
    overriding = """
    SELECT department, units,
           MIN(units) OVER (w ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS m
    FROM courses WHERE units IS NOT NULL
    WINDOW w AS (PARTITION BY department ORDER BY units)
    """
    assert len(_findings(overriding)) == 1


def test_hint_applies_top_n_exemption(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    paid = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE price > 0
    ORDER BY units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "across all paid courses.",
    )
    assert _hint(ctx, paid) == ""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_WINDOW_POPULATION_CHECK", "hint")
    assert _hint(ctx, paid) == ""
    held = paid.replace("price > 0", "units > 5")
    assert "measures over the wider population" in _hint(ctx, held)
    _ctx_for(ctx, "Show courses with a department minimum.")
    assert "Decide which population" in _hint(ctx, held)


def test_plain_aggregate_input_and_output_are_not_rivals(
    ctx: ToolContext,
) -> None:
    # SUM in a CTE is the window's input, not a rival measure.
    upstream = """
    WITH totals AS (
        SELECT department, SUM(units) AS total FROM courses
        GROUP BY department
    )
    SELECT department, total, MIN(total) OVER () AS best
    FROM totals WHERE total > 20
    """
    _ctx_for(
        ctx,
        "Show departments with total units over 20, with the smallest "
        "department total across all departments.",
    )
    assert loop.submit(ctx, upstream, "x")[1] is None
    # A plain aggregate over the narrowed window's output cannot be
    # the correct broad measure either.
    downstream = """
    WITH w AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    )
    SELECT department, MIN(m) AS best FROM w GROUP BY department
    """
    _ctx_for(ctx, Q_ALL)
    assert loop.submit(ctx, downstream, "x")[1] is None
    # A FILTER conjunct does not null-reject rows for a later guard.
    filtered = """
    WITH measured AS (
        SELECT department, units,
               MIN(COALESCE(units, 0)) FILTER (WHERE units > 5)
                   OVER (PARTITION BY department) AS m
        FROM courses
    )
    SELECT department, units, m FROM measured WHERE units IS NOT NULL
    """
    assert _findings(filtered) == []


def test_plain_aggregate_not_shown_is_no_rival(ctx: ToolContext) -> None:
    # The stats CTE's minimum is never shown; only its average
    # filters. The narrowed window is the displayed measure.
    sql = """
    WITH stats AS (
        SELECT department, AVG(units) AS avg_units,
               MIN(units) AS min_units
        FROM courses GROUP BY department
    )
    SELECT c.department, c.units,
           MIN(c.units) OVER (PARTITION BY c.department) AS min_units
    FROM courses c JOIN stats s ON s.department = c.department
    WHERE c.units > s.avg_units
    """
    _ctx_for(ctx, Q_ALL)
    assert loop.submit(ctx, sql, "x")[1] is None


def test_named_column_without_enumerated_measure_is_advisory(
    ctx: ToolContext,
) -> None:
    # The tuition minimum is computed by FIRST_VALUE, which the gate
    # does not enumerate; the filtered materials-fee window must not
    # be held on kind alone.
    sql = """
    SELECT department, tuition,
           FIRST_VALUE(tuition) OVER (
               PARTITION BY department ORDER BY tuition
           ) AS min_tuition,
           MIN(materials_fee) FILTER (WHERE remote = TRUE)
               OVER (PARTITION BY department) AS b
    FROM courses ORDER BY tuition DESC LIMIT 5
    """
    _ctx_for(
        ctx,
        "Show the top 5 courses by tuition with the department minimum "
        "tuition across all courses.",
    )
    assert window_population.submit_refusal(ctx, _findings(sql), sql) is None
    assert "check whether" in _hint(ctx, sql)


def test_rival_sharing_measured_name_is_not_window_input(
    ctx: ToolContext,
) -> None:
    sql = """
    WITH d AS (
        SELECT department, MIN(units) AS units FROM courses
        GROUP BY department
    )
    SELECT c.department, c.units AS course_units, d.units AS dept_min,
           MIN(c.units) FILTER (WHERE c.status = 'active')
               OVER (PARTITION BY c.department) AS active_min
    FROM courses c JOIN d ON d.department = c.department
    ORDER BY c.units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None


# -- round 6: proofs carried across scopes and populations ------------------


def test_post_window_guard_and_repeat_follow_lineage_not_names() -> None:
    # The inner filter rejects NULL source units; the consumer's units
    # is price renamed, so its guard is a genuine display restriction.
    renamed = """
    WITH measured AS (
        SELECT department, price AS units,
               MIN(COALESCE(price, 0)) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    )
    SELECT department, units, m FROM measured WHERE units IS NOT NULL
    """
    assert _findings(renamed) == []
    same_name = renamed.replace("price AS units", "units").replace(
        "MIN(COALESCE(price, 0))", "MIN(units)"
    )
    assert len(_findings(same_name)) == 1
    # Direct argument, both directions: a namesake rename proves
    # nothing, the renamed direct column itself is still trivial.
    namesake = """
    WITH m AS (
        SELECT department, price AS units,
               MIN(units) OVER (PARTITION BY department) AS mm
        FROM courses WHERE status = 'active'
    )
    SELECT department, units, mm FROM m WHERE units IS NOT NULL
    """
    assert _findings(namesake) == []
    direct = namesake.replace("MIN(units)", "MIN(price)")
    assert len(_findings(direct)) == 1
    # A repeat across a rename is a different column; the same-name
    # repeat is the narrowed population shown again.
    repeat_renamed = """
    WITH m AS (
        SELECT department, price AS units,
               MIN(price) OVER (PARTITION BY department) AS mm
        FROM courses WHERE units > 5
    )
    SELECT department, units, mm FROM m WHERE units > 5
    """
    assert _findings(repeat_renamed) == []
    assert len(_findings(repeat_renamed.replace("price AS units", "units"))) == 1
    # Two hops through a rename still prove the guard.
    two_hop = """
    WITH a AS (SELECT department, units AS u FROM courses),
    m AS (
        SELECT department, u, MIN(u) OVER (PARTITION BY department) AS mm
        FROM a WHERE u > 5
    )
    SELECT department, u, mm FROM m WHERE u IS NOT NULL
    """
    assert len(_findings(two_hop)) == 1


def test_nullable_side_guard_is_display_repeat_is_not() -> None:
    # Filtering the nullable source proves no non-NULL output rows:
    # null-extended rows survive, so the outer guard restricts.
    guard = """
    WITH w AS (
        SELECT c.department, b.units AS units,
               COUNT(*) OVER (PARTITION BY c.department) AS n
        FROM courses c
        LEFT JOIN (SELECT department, units FROM courses WHERE units > 5) b
            ON b.department = c.department
    )
    SELECT department, units, n FROM w WHERE units IS NOT NULL
    """
    assert _findings(guard) == []
    # Identity does carry through: repeating the filter shows exactly
    # the narrowed population.
    repeat = guard.replace("COUNT(*)", "MIN(b.units)").replace(
        "units IS NOT NULL", "units > 5"
    )
    assert len(_findings(repeat)) == 1


def test_plain_rival_population_must_be_the_named_one(
    ctx: ToolContext, db: sqlite3.Connection
) -> None:
    # Both measures are narrowed by the display filter; the rival's
    # empty fingerprint no longer downgrades the hold to a hint.
    narrowed = """
    SELECT c.department, c.units,
           MIN(c.units) OVER (PARTITION BY c.department) AS m,
           (SELECT MIN(s.units) FROM courses s
            WHERE s.department = c.department AND s.units > 5) AS rival
    FROM courses c WHERE c.units > 5 ORDER BY c.units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    assert loop.submit(ctx, narrowed, "x")[1] is None
    rows = db.execute(narrowed.replace("LIMIT 3", "")).fetchall()
    assert ("math", 12, 8, 8) in rows  # broad minimum is 4, both read 8
    # A rival computing the broader population stays ambiguous.
    broad = narrowed.replace(" AND s.units > 5", "")
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    assert loop.submit(ctx, broad, "x")[1] is not None
    assert "check whether" in _hint(ctx, broad)
    # A FILTER-narrowed rival is narrowed too; a null guard is not.
    filtered = narrowed.replace(
        "MIN(s.units) FROM courses s\n            WHERE s.department = c.department AND s.units > 5",
        "MIN(s.units) FILTER (WHERE s.units > 5) FROM courses s\n"
        "            WHERE s.department = c.department",
    )
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    assert loop.submit(ctx, filtered, "x")[1] is None
    guarded = narrowed.replace("s.units > 5", "s.units IS NOT NULL")
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    assert loop.submit(ctx, guarded, "x")[1] is not None
    # A rival narrowed by the named population itself computes the
    # measure the question names, so the tie stays advisory.
    paid = narrowed.replace("s.units > 5", "s.price > 0")
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all paid courses.",
    )
    assert loop.submit(ctx, paid, "x")[1] is not None
    # Grouped rival in a CTE, narrowed before grouping.
    grouped = """
    WITH s AS (
        SELECT department, MIN(units) AS rival FROM courses
        WHERE units > 5 GROUP BY department
    )
    SELECT c.department, c.units,
           MIN(c.units) OVER (PARTITION BY c.department) AS m, s.rival
    FROM courses c JOIN s ON s.department = c.department
    WHERE c.units > 5 ORDER BY c.units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    assert loop.submit(ctx, grouped, "x")[1] is None


def test_nullable_side_multiplicity(db: sqlite3.Connection) -> None:
    counted = """
    SELECT c.department, c.units, a.units AS paired_units,
           COUNT(*) OVER (PARTITION BY c.department) AS n
    FROM (SELECT department, units FROM courses WHERE units > 10) a
    RIGHT JOIN courses c ON a.department = c.department
    ORDER BY c.units DESC LIMIT 3
    """
    assert len(_findings(counted)) == 1
    # The filtered nullable side cuts the math pair count from 9 to 3.
    math = db.execute(
        "SELECT COUNT(*) FROM (SELECT department, units FROM courses "
        "WHERE units > 10) a RIGHT JOIN courses c "
        "ON a.department = c.department WHERE c.department = 'math'"
    ).fetchone()
    assert math == (3,)
    # MIN over the preserved side reads the same set of values.
    assert _findings(counted.replace("COUNT(*)", "MIN(c.units)")) == []
    summed = """
    SELECT c.department, SUM(c.units) OVER (PARTITION BY c.department) AS n
    FROM courses c
    LEFT JOIN (SELECT department, units FROM courses WHERE units > 10) a
        ON a.department = c.department
    ORDER BY c.units DESC LIMIT 3
    """
    assert len(_findings(summed)) == 1
    assert _findings(summed.replace("SUM(c.units)", "COUNT(DISTINCT c.units)")) == []
    # A positional frame moves even for MIN: removed matches shift rows.
    framed = summed.replace(
        "SUM(c.units) OVER (PARTITION BY c.department)",
        "MIN(c.units) OVER (PARTITION BY c.department ORDER BY c.units "
        "ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)",
    )
    assert len(_findings(framed)) == 1
    # An outer join's ON filter on a base-table side does the same.
    on_count = """
    SELECT c.department, COUNT(*) OVER (PARTITION BY c.department) AS n
    FROM courses c
    LEFT JOIN courses a ON a.department = c.department AND a.units > 10
    ORDER BY c.units DESC LIMIT 3
    """
    assert len(_findings(on_count)) == 1
    assert _findings(on_count.replace("COUNT(*)", "MIN(a.units)")) != []
    assert _findings(on_count.replace("COUNT(*)", "MIN(c.units)")) == []
    full = """
    SELECT b.department, COUNT(*) OVER (PARTITION BY b.department) AS n
    FROM (SELECT department, units FROM courses WHERE units > 10) a
    FULL JOIN courses b ON a.department = b.department
    ORDER BY b.units DESC LIMIT 3
    """
    assert len(_findings(full)) == 1
    assert _findings(full.replace("COUNT(*)", "MIN(b.units)")) == []


def test_display_must_name_a_narrower_set_than_the_measure(
    ctx: ToolContext,
) -> None:
    # One population named twice: filtering for paid courses before
    # the minimum is correct and never holds, on either contract path.
    sql = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE price > 0
    """
    _ctx_for(
        ctx,
        "Show paid courses only, with the department minimum across all paid courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None
    extracted = window_scope._grounded(
        window_scope.WindowScope(
            scope="all",
            measure="min",
            measure_phrase="department minimum across all paid courses",
            display_phrase="paid courses",
            display_kind="condition",
        ),
        "List paid courses with the department minimum across all paid courses",
    )
    assert extracted.scope == "unknown"
    # Controls: a genuinely narrower display still states the wider
    # contract, including top-N over the same population.
    for question in (
        "Show the top 3 paid courses with the department minimum "
        "across all paid courses.",
        "Show remote courses only, with the department minimum across "
        "all paid courses.",
        "Show courses over 5 units with the department minimum units "
        "across all courses.",
    ):
        _ctx_for(ctx, question)
        assert window_scope.contract(ctx).scope == "all", question
    _ctx_for(
        ctx,
        "Show remote courses only, with the department minimum across "
        "all paid courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is None


def test_multiplicity_only_finding_advises_never_holds(ctx: ToolContext) -> None:
    # A grouped lookup returns one row per key, so filtering it cannot
    # change multiplicity; nothing proves a hold here.
    lookup = """
    WITH stats AS (
        SELECT department, MAX(units) AS active_max FROM courses
        WHERE status = 'active' GROUP BY department
    )
    SELECT c.department, c.units, s.active_max,
           SUM(c.units) OVER (PARTITION BY c.department) AS dept_total
    FROM courses c LEFT JOIN stats s ON s.department = c.department
    ORDER BY c.units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department total "
        "units across all courses and the department's active maximum.",
    )
    assert loop.submit(ctx, lookup, "x")[1] is not None
    assert "one row per key" in _hint(ctx, lookup)
    # Same for a primary-key style ON filter.
    on_lookup = """
    SELECT c.department, COUNT(*) OVER (PARTITION BY c.department) AS n
    FROM courses c
    LEFT JOIN courses d ON d.department = c.department AND d.status = 'active'
    ORDER BY c.units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department count across all courses.",
    )
    assert loop.submit(ctx, on_lookup, "x")[1] is not None


def test_same_population_padding_does_not_state_wider_contract(
    ctx: ToolContext,
) -> None:
    for question in (
        "List only paid courses along with the department minimum "
        "across all paid courses.",
        "Show only paid courses per department with the minimum units "
        "across all paid courses.",
        "Show paid courses only, but with the department minimum "
        "across all paid courses.",
        "Please show only paid courses with the department minimum "
        "across all paid courses.",
        "Show only paid courses per department with the minimum units "
        "across all paid courses from the catalog.",
        "Show only paid courses with the department minimum across "
        "all paid courses at this school.",
        "Show each paid company only, with the industry maximum "
        "revenue across all paid companies.",
        "Show only the paid ones, with the department minimum across all paid courses.",
    ):
        _ctx_for(ctx, question)
        assert window_scope.contract(ctx).scope == "unknown", question
    _ctx_for(
        ctx,
        "Show remote courses only, with the department minimum across "
        "all courses in the catalog.",
    )
    assert window_scope.contract(ctx).scope == "all"
    # A display sentence before the measure sentence still counts.
    _ctx_for(
        ctx,
        "Show only courses above their department average. Include "
        "the department minimum over all courses.",
    )
    assert window_scope.contract(ctx).scope == "all"


def test_multiplicity_rival_does_not_unlock_hold(ctx: ToolContext) -> None:
    # The broad total is only multiplicity-narrowed, so it is not a
    # proved-narrowed rival for the active total beside it.
    sql = """
    WITH a AS (
        SELECT DISTINCT department,
               SUM(units) OVER (PARTITION BY department) AS active_total
        FROM courses WHERE status = 'active'
    )
    SELECT c.department, c.units,
           SUM(c.units) OVER (PARTITION BY c.department) AS dept_total,
           a.active_total
    FROM courses c LEFT JOIN a ON a.department = c.department
    ORDER BY c.units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department total "
        "units across all courses and the active total per department.",
    )
    findings = _findings(sql)
    assert any(f.advise_only for f in findings)
    assert loop.submit(ctx, sql, "x")[1] is not None


def test_identity_terms_singular_plural_stem_alike(ctx: ToolContext) -> None:
    for singular, plural in (
        ("company", "companies"),
        ("movie", "movies"),
        ("class", "classes"),
        ("employee", "employees"),
        ("warehouse", "warehouses"),
        ("bus", "buses"),
        ("campus", "campuses"),
        ("hero", "heroes"),
        ("course", "courses"),
        ("status", "statuses"),
    ):
        assert window_scope.identity_terms(singular) == window_scope.identity_terms(
            plural
        ), (singular, plural)
    for question in (
        "Show only paid movies with the studio minimum budget across every paid movie.",
        "Show only paid classes with the department minimum fee "
        "across every paid class.",
        "Show each paid employee only, with the department maximum "
        "bonus across all paid employees.",
        "Show each paid warehouse only, with the region minimum rent "
        "across all paid warehouses.",
    ):
        _ctx_for(ctx, question)
        assert window_scope.contract(ctx).scope == "unknown", question


def test_mixed_multiplicity_top_n_advises_not_holds(ctx: ToolContext) -> None:
    # The paid filter defines the named population; the grouped lookup
    # filter is multiplicity-only. Together they advise, never hold.
    sql = """
    WITH stats AS (
        SELECT department, MAX(units) AS active_max FROM courses
        WHERE status = 'active' GROUP BY department
    )
    SELECT c.department, c.units, s.active_max,
           SUM(c.units) OVER (PARTITION BY c.department) AS dept_total
    FROM courses c LEFT JOIN stats s ON s.department = c.department
    WHERE c.price > 0
    ORDER BY c.units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department total "
        "units across all paid courses.",
    )
    findings = _findings(sql)
    assert len(findings) == 1
    assert findings[0].advise_only is False
    assert findings[0].multiplicity_filters == ("status = 'active'",)
    assert loop.submit(ctx, sql, "x")[1] is not None
    assert "one row per key" in _hint(ctx, sql)
    # A proved display threshold mixed with multiplicity still holds:
    # any-multiplicity must not become an escape from the hold.
    held = sql.replace("c.price > 0", "c.units > 5")
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department total "
        "units across all paid courses.",
    )
    assert loop.submit(ctx, held, "x")[1] is None
    # Pure multiplicity, established by the named population: skip,
    # as before the evidence split (no hint at all).
    pure = """
    WITH stats AS (
        SELECT department, MAX(units) AS active_max FROM courses
        WHERE status = 'active' GROUP BY department
    )
    SELECT c.department, c.units, s.active_max,
           SUM(c.units) OVER (PARTITION BY c.department) AS dept_total
    FROM courses c LEFT JOIN stats s ON s.department = c.department
    ORDER BY c.units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department total "
        "units across all active courses.",
    )
    assert loop.submit(ctx, pure, "x")[1] is not None
    assert _hint(ctx, pure) == ""
    # Fingerprint of a held shape is unchanged by the evidence split.
    held_shape = """
    SELECT department, units, MIN(units) OVER (PARTITION BY department) AS m
    FROM courses WHERE units > 5
    """
    assert _findings(held_shape)[0].fingerprint == (
        "MIN(units) OVER (PARTITION BY department)|units > 5"
    )


def test_full_join_on_filter_reads_both_sides(ctx: ToolContext) -> None:
    # An ON filter under FULL only unpairs rows; a minimum reading one
    # side still sees every row of that side.
    one_side = """
    SELECT b.department, b.units,
           MIN(b.units) OVER (PARTITION BY b.department) AS m
    FROM courses a
    FULL JOIN courses b
      ON a.department = b.department AND a.units > 10
    """
    assert _findings(one_side) == []
    other_side = one_side.replace("b.department, b.units", "a.department, a.units")
    other_side = other_side.replace(
        "MIN(b.units) OVER (PARTITION BY b.department)",
        "MIN(a.units) OVER (PARTITION BY a.department)",
    ).replace("a.units > 10", "b.units > 10")
    assert _findings(other_side) == []
    # Reading both sides (here via the partition) is proved narrowing:
    # unmatched rows move into the NULL partition.
    both = one_side.replace("PARTITION BY b.department", "PARTITION BY a.department")
    findings = _findings(both)
    assert len(findings) == 1
    assert findings[0].advise_only is False
    # COUNT(*) moves by pairing alone, even with unique keys, so it
    # advises with pairing wording, not one-row-per-key wording.
    counted = """
    SELECT b.department, COUNT(*) OVER (PARTITION BY b.department) AS n
    FROM courses a
    FULL JOIN courses b
      ON a.department = b.department AND a.units > 10
    """
    findings = _findings(counted)
    assert len(findings) == 1
    assert findings[0].advise_only is True
    assert findings[0].pairing_filters == ("a.units > 10",)
    _ctx_for(
        ctx,
        "Show only courses over 5 units with the department count across all courses.",
    )
    assert loop.submit(ctx, counted, "x")[1] is not None
    hint = _hint(ctx, counted)
    assert "FULL JOIN filter" in hint
    assert "may repeat rows" not in hint
    distinct = counted.replace("COUNT(*)", "COUNT(DISTINCT b.units)")
    assert _findings(distinct) == []


def test_repeat_needs_the_same_row_binding() -> None:
    # The prerequisite is a different row of the same table: its
    # filter restricts displayed rows after the window.
    prereq = """
    WITH w AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    )
    SELECT w.department, w.units, w.m
    FROM w JOIN courses p ON p.department = w.department
    WHERE p.units > 5
    """
    assert _findings(prereq) == []
    assert _findings(prereq.replace("p.units > 5", "p.units > 7")) == []
    same_row = """
    WITH w AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS m
        FROM courses WHERE units > 5
    )
    SELECT department, units, m FROM w WHERE units > 5
    """
    assert len(_findings(same_row)) == 1
    # Scalar repeat with a single enclosing root still counts; with a
    # self-joined enclosing select the binding is ambiguous.
    scalar = """
    WITH r AS (
        SELECT department, units,
               MIN(units) OVER (PARTITION BY department) AS dmin
        FROM courses WHERE units > 5
    )
    SELECT c.department, c.units,
           (SELECT r.dmin FROM r WHERE r.department = c.department
            LIMIT 1) AS dmin
    FROM courses c WHERE c.units > 5
    """
    assert len(_findings(scalar)) == 1
    self_joined = scalar.replace(
        "FROM courses c WHERE c.units > 5",
        "FROM courses c JOIN courses p ON p.department = c.department "
        "WHERE p.units > 5",
    )
    assert _findings(self_joined) == []


def test_display_restriction_beside_measure_clause(ctx: ToolContext) -> None:
    for question in (
        "For courses over 5 units show the department minimum across all courses",
        "List the department minimum across all courses for each course above 5 units",
        "Show only remote paid courses, with the department minimum "
        "across all paid courses",
        "Show only paid math courses with the department minimum "
        "across all paid courses",
        "Show only paid remote courses with the department minimum "
        "across all paid courses",
        "Show courses over 5 units with the department minimum "
        "across all courses for each department",
    ):
        _ctx_for(ctx, question)
        assert window_scope.contract(ctx).scope == "all", question
    for question in (
        "Show only paid courses with the department minimum across all paid courses",
        "Show only these paid courses with the department minimum "
        "across all paid courses",
        "Show only paid courses with the department minimum "
        "across all paid courses for each department",
        "List only paid courses along with the department minimum "
        "across all paid courses.",
        "List only the names of paid courses with the department "
        "minimum across all paid courses.",
        "Show only the matching paid courses with the department "
        "minimum across all paid courses.",
        "List courses above 5 units along with the department "
        "minimum across all courses above 5 units.",
        "Show the top 3 courses above 5 units by units with the "
        "department minimum across all courses above 5 units",
    ):
        _ctx_for(ctx, question)
        assert window_scope.contract(ctx).scope == "unknown", question
    # The extractor path sees the extra qualifier too.
    extracted = window_scope._grounded(
        window_scope.WindowScope(
            scope="all",
            measure="min",
            measure_phrase="department minimum across all paid courses",
            display_phrase="remote paid courses",
            display_kind="condition",
        ),
        "List remote paid courses with the department minimum across all paid courses",
    )
    assert extracted.scope == "all"


def test_plain_rival_outer_on_blocks(ctx: ToolContext) -> None:
    # A plain rival's outer-join ON filter never enters its proved
    # population, so the rival may compute the named measure and the
    # finding advises instead of holding.
    sql = """
    SELECT c.department, c.units,
           MIN(c.units) OVER (PARTITION BY c.department) AS m,
           (SELECT MIN(s.units) FROM courses s
            LEFT JOIN courses t
              ON t.department = s.department AND t.status = 'active'
            WHERE s.department = c.department) AS rival
    FROM courses c WHERE c.units > 5 ORDER BY c.units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department minimum "
        "units across all courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None
    assert "check whether" in _hint(ctx, sql)


def test_full_pairing_top_n_advises_and_sum_multiplicity(
    ctx: ToolContext,
) -> None:
    # Pairing never defines the named population, even when the ON
    # filter's predicate matches the qualifier.
    counted = """
    SELECT b.department, b.units, COUNT(*) OVER () AS n
    FROM courses a
    FULL JOIN courses b
      ON a.department = b.department AND a.status = 'active'
    ORDER BY b.units DESC LIMIT 3
    """
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the course count "
        "across all active courses.",
    )
    assert loop.submit(ctx, counted, "x")[1] is not None
    assert "pair" in _hint(ctx, counted)
    # SUM reading one side is multiplicity, not pairing.
    summed = """
    SELECT b.department, SUM(b.units) OVER (PARTITION BY b.department) AS t
    FROM courses a
    FULL JOIN courses b
      ON a.department = b.department AND a.units > 10
    """
    findings = _findings(summed)
    assert len(findings) == 1
    assert findings[0].multiplicity_filters == ("a.units > 10",)
    assert findings[0].pairing_filters == ()
    # A positional frame moves by pairing alone.
    framed = summed.replace(
        "SUM(b.units) OVER (PARTITION BY b.department)",
        "MIN(b.units) OVER (PARTITION BY b.department ORDER BY b.units "
        "ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)",
    )
    findings = _findings(framed)
    assert len(findings) == 1
    assert findings[0].pairing_filters == ("a.units > 10",)


def test_multiplicity_evidence_keeps_its_source_binding(
    ctx: ToolContext,
) -> None:
    # The CTE filter and the outer filter have the same text but are
    # different bindings: the joined side can still repeat rows, so
    # the multiplicity advice survives beside the proved filter.
    sql = """
    WITH s AS (
        SELECT department, units FROM courses WHERE units > 0
    )
    SELECT c.department, SUM(c.units) OVER (PARTITION BY c.department) AS total
    FROM courses c LEFT JOIN s ON s.department = c.department
    WHERE c.units > 0
    ORDER BY c.units DESC LIMIT 3
    """
    findings = _findings(sql)
    assert len(findings) == 1
    assert findings[0].proved_filters == ("c.units > 0",)
    assert findings[0].multiplicity_filters == ("units > 0",)
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the department total "
        "units across all positive courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is not None
    assert "one row per key" in _hint(ctx, sql)
    # Same select, different qualifier: s.units > 0 in the ON clause
    # is not the proved c.units > 0, so multiplicity advice survives.
    single = """
    SELECT c.department, SUM(c.units) OVER (PARTITION BY c.department) AS total
    FROM courses c
    LEFT JOIN courses s
      ON s.department = c.department AND s.units > 0
    WHERE c.units > 0
    ORDER BY c.units DESC LIMIT 3
    """
    findings = _findings(single)
    assert len(findings) == 1
    assert findings[0].proved_filters == ("c.units > 0",)
    assert findings[0].multiplicity_filters == ("s.units > 0",)
    assert "one row per key" in _hint(ctx, single)


def test_full_join_null_extension_sensitivity(ctx: ToolContext) -> None:
    # A direct minimum ignores the synthetic NULL rows a FULL JOIN
    # filter creates; COALESCE turns them into a real 0.
    base = """
    SELECT b.units, {agg} OVER () AS m
    FROM courses a
    FULL JOIN courses b
      ON a.department = b.department AND a.units > 5
    ORDER BY b.units DESC LIMIT 2
    """
    assert _findings(base.format(agg="MIN(b.units)")) == []
    assert _findings(base.format(agg="COUNT(DISTINCT b.units)")) == []
    # Strict arithmetic stays NULL on synthetic rows.
    assert _findings(base.format(agg="MIN(b.units + 0)")) == []
    for agg in (
        "MIN(COALESCE(b.units, 0))",
        "COUNT(DISTINCT COALESCE(b.units, 0))",
        # Multiplicity-sensitive too, but synthetic 0 rows move
        # these by pairing alone, like COUNT(*).
        "COUNT(COALESCE(b.units, 0))",
        "AVG(COALESCE(b.units, 0))",
    ):
        findings = _findings(base.format(agg=agg))
        assert len(findings) == 1, agg
        assert findings[0].advise_only is True
        assert findings[0].pairing_filters == ("a.units > 5",)
    _ctx_for(
        ctx,
        "Show the top 2 courses by units with the minimum units across all courses.",
    )
    sql = base.format(agg="MIN(COALESCE(b.units, 0))")
    assert loop.submit(ctx, sql, "x")[1] is not None
    assert "FULL JOIN filter" in _hint(ctx, sql)


def test_full_join_later_inner_join_removes_unmatched(
    ctx: ToolContext, db: sqlite3.Connection
) -> None:
    # The later inner join reads the opposite side, so unmatched
    # b rows (a is NULL) never reach the window: the FULL filter
    # narrows the minimum after all.
    sql = """
    SELECT b.department, b.units, MIN(b.units) OVER () AS m
    FROM courses a
    FULL JOIN courses b
      ON a.department = b.department AND a.department = 'math'
    JOIN courses d ON d.department = a.department
    ORDER BY b.units DESC LIMIT 3
    """
    findings = _findings(sql)
    assert len(findings) == 1
    assert findings[0].advise_only is False
    assert findings[0].proved_filters == ("a.department = 'math'",)
    # Oracle: without the ON filter the minimum is the physics 2;
    # with it, only math rows survive the later join.
    rows = db.execute(
        "SELECT MIN(units) FROM courses WHERE department = 'math'"
    ).fetchone()
    assert rows[0] == 4
    _ctx_for(
        ctx,
        "Show the top 3 courses by units with the minimum units across all courses.",
    )
    assert loop.submit(ctx, sql, "x")[1] is None
    # A later LEFT JOIN preserves unmatched rows; a later inner
    # join reading only the read side is ordinary population.
    assert _findings(sql.replace("JOIN courses d", "LEFT JOIN courses d")) == []
    # An anti join keeps exactly the unmatched rows; a semi join
    # removes them like an inner join.
    assert _findings(sql.replace("JOIN courses d", "LEFT ANTI JOIN courses d")) == []
    semi = _findings(sql.replace("JOIN courses d", "LEFT SEMI JOIN courses d"))
    assert len(semi) == 1 and semi[0].advise_only is False
    right = _findings(sql.replace("JOIN courses d", "RIGHT JOIN courses d"))
    assert len(right) == 1 and right[0].advise_only is False
    assert (
        _findings(
            sql.replace("d.department = a.department", "d.department = b.department")
        )
        == []
    )
