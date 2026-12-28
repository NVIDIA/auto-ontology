# SPDX-License-Identifier: Apache-2.0

"""Tests for ranked-evidence NULL eligibility and join-grain validation (#1175).

Exercises the exact synthetic reproduction described in Issue #1175 against
in-memory SQLite databases, checking both deterministic validator decisions
and actual SQLite row populations against Python oracles across:
- sparse NULL measurements (1 measured + 2 unmeasured linked observations)
- explicit requests to include missing/unmeasured values
- 1-to-many join duplication (multiple evidence links per observation)
- window-function top-N queries (ROW_NUMBER / RANK / DENSE_RANK)
- positive control: distinct observations sharing the same metric value
- positive control: detail/event-grain queries projecting link columns
- post-execution row backstop on unprofiled catalogs
- ReAct loop, run_sql hints, episode retry, follow-up reset, and opt-out flag
"""

from __future__ import annotations

import sqlite3

import pytest
import sqlglot
from langchain_core.messages import AIMessage

from auto_ontology.retrieval.text_to_sql.react import loop, ranked_evidence
from auto_ontology.retrieval.text_to_sql.react import run_sql as run_sql_module
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.react.ranked_evidence import RankingProfile
from auto_ontology.retrieval.text_to_sql.tests.react_fakes import (
    FakeCatalog,
    ScriptedModel,
    SQLiteConnector,
    call,
)

TABLES = {
    "observations": ["obs_id", "measured_delta", "flag", "label"],
    "evidence_links": ["link_id", "obs_id", "source"],
}
CATALOG = FakeCatalog(TABLES)

# Sparse variant: 1 measured linked observation (-50) + 2 unmeasured (NULL).
SPARSE_SCRIPT = """
CREATE TABLE observations (
    obs_id INTEGER PRIMARY KEY,
    measured_delta REAL,
    flag INTEGER NOT NULL,
    label TEXT
);
CREATE TABLE evidence_links (
    link_id INTEGER PRIMARY KEY,
    obs_id INTEGER NOT NULL,
    source TEXT
);
INSERT INTO observations VALUES
    (1, -50.0, 0, 'obs_1'),
    (2, NULL,  1, 'obs_2'),
    (3, NULL,  1, 'obs_3'),
    (4, -99.0, 0, 'unlinked_obs');
INSERT INTO evidence_links VALUES
    (101, 1, 'paper_a'),
    (102, 2, 'paper_b'),
    (103, 3, 'paper_c');
"""

# Duplicate variant: obs_1 (-50) has 2 links; obs_2 (-30), obs_3 (-20), obs_4 (-10)
# each have 1 link.
DUPLICATE_SCRIPT = """
CREATE TABLE observations (
    obs_id INTEGER PRIMARY KEY,
    measured_delta REAL,
    flag INTEGER NOT NULL,
    label TEXT
);
CREATE TABLE evidence_links (
    link_id INTEGER PRIMARY KEY,
    obs_id INTEGER NOT NULL,
    source TEXT
);
INSERT INTO observations VALUES
    (1, -50.0, 0, 'obs_1'),
    (2, -30.0, 0, 'obs_2'),
    (3, -20.0, 0, 'obs_3'),
    (4, -10.0, 0, 'obs_4');
INSERT INTO evidence_links VALUES
    (101, 1, 'paper_a'),
    (102, 1, 'paper_b'),
    (103, 2, 'paper_c'),
    (104, 3, 'paper_d'),
    (105, 4, 'paper_e');
"""

# Tied-metric positive control: obs_2 and obs_3 are distinct observations with
# the exact same measured_delta (-30.0); obs_1 (-50.0) still has 2 links.
TIED_SCRIPT = """
CREATE TABLE observations (
    obs_id INTEGER PRIMARY KEY,
    measured_delta REAL,
    flag INTEGER NOT NULL,
    label TEXT
);
CREATE TABLE evidence_links (
    link_id INTEGER PRIMARY KEY,
    obs_id INTEGER NOT NULL,
    source TEXT
);
INSERT INTO observations VALUES
    (1, -50.0, 0, 'obs_1'),
    (2, -30.0, 0, 'obs_2'),
    (3, -30.0, 0, 'obs_3'),
    (4, -10.0, 0, 'obs_4');
INSERT INTO evidence_links VALUES
    (101, 1, 'paper_a'),
    (102, 1, 'paper_b'),
    (103, 2, 'paper_c'),
    (104, 3, 'paper_d'),
    (105, 4, 'paper_e');
"""


def _profiles_from(conn: sqlite3.Connection) -> dict[str, RankingProfile]:
    """Build catalog-equivalent RankingProfiles from SQLite schema + data."""
    profiles: dict[str, RankingProfile] = {}
    for table, columns in TABLES.items():
        info = conn.execute(f"PRAGMA table_info({table})").fetchall()
        pk = [row[1] for row in info if row[5]]
        notnull_map = {row[1].lower(): bool(row[3]) for row in info}
        stats = {}
        for column in columns:
            distinct, total = conn.execute(
                f"SELECT COUNT(DISTINCT {column}), COUNT({column}) FROM {table}"
            ).fetchone()
            ratio = distinct / total if total else None
            is_unique = ratio is not None and ratio >= 0.95
            is_nullable = not (notnull_map[column.lower()] or column in pk)
            stats[column] = (is_unique, ratio, is_nullable)
        profiles[table] = RankingProfile.from_catalog({"pk": pk, "columns": stats})
    return profiles


def _unprofiled_profiles() -> dict[str, RankingProfile]:
    """Catalog with declared PKs but unknown distinct_ratio and is_nullable."""
    return {
        "observations": RankingProfile.from_catalog(
            {
                "pk": ["obs_id"],
                "columns": {
                    "obs_id": (True, None, None),
                    "measured_delta": (None, None, None),
                    "flag": (None, None, None),
                    "label": (None, None, None),
                },
            }
        ),
        "evidence_links": RankingProfile.from_catalog(
            {
                "pk": ["link_id"],
                "columns": {
                    "link_id": (True, None, None),
                    "obs_id": (None, None, None),
                    "source": (None, None, None),
                },
            }
        ),
    }


@pytest.fixture(autouse=True)
def enable_ranked_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_RANKED_EVIDENCE_CHECK", "true")


@pytest.fixture(scope="module")
def sparse_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(SPARSE_SCRIPT)
    return conn


@pytest.fixture(scope="module")
def duplicate_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(DUPLICATE_SCRIPT)
    return conn


@pytest.fixture(scope="module")
def tied_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(TIED_SCRIPT)
    return conn


@pytest.fixture(scope="module")
def sparse_profiles(sparse_db: sqlite3.Connection) -> dict[str, RankingProfile]:
    return _profiles_from(sparse_db)


@pytest.fixture(scope="module")
def duplicate_profiles(duplicate_db: sqlite3.Connection) -> dict[str, RankingProfile]:
    return _profiles_from(duplicate_db)


@pytest.fixture(scope="module")
def tied_profiles(tied_db: sqlite3.Connection) -> dict[str, RankingProfile]:
    return _profiles_from(tied_db)


def _issues(
    sql: str,
    profiles: dict[str, RankingProfile],
    *,
    dialect: str = "sqlite",
    include_missing: bool = False,
) -> list[ranked_evidence.RankedFinding]:
    statement = sqlglot.parse_one(sql, read=dialect)
    return ranked_evidence.find_ranked_issues(
        statement,
        CATALOG,
        lambda table, _schema: profiles.get(table.lower()),
        include_missing=include_missing,
    )


def _make_ctx(
    monkeypatch: pytest.MonkeyPatch,
    script: str,
    profiles: dict[str, RankingProfile],
    *,
    question: str = "Show the 3 worst measured observations that have an evidence link.",
    evidence: str = "",
) -> tuple[ToolContext, SQLiteConnector]:
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: CATALOG)
    monkeypatch.setattr(
        ranked_evidence,
        "ranking_profiles",
        lambda *_: lambda table, _schema: profiles.get(table.lower()),
    )
    connector = SQLiteConnector(script)
    ctx = ToolContext(connectors=[connector], question=question, evidence=evidence)
    for name in TABLES:
        ctx.show_table(None, name)
    return ctx, connector


# -- RankingProfile unit tests -----------------------------------------------


def test_ranking_profile_reads_keys_repeats_and_nullability() -> None:
    profile = RankingProfile.from_catalog(
        {
            "pk": ["OBS_ID"],
            "columns": {
                "obs_id": (True, 1.0, False),
                "measured_delta": (False, 0.5, True),
                "unknown_col": (None, None, None),
            },
        }
    )

    assert profile.pk == ("obs_id",)
    assert profile.unique == frozenset({"obs_id"})
    assert profile.repeats == frozenset({"measured_delta"})
    assert profile.nullable == frozenset({"measured_delta"})
    assert profile.non_null == frozenset({"obs_id"})
    assert "unknown_col" not in profile.nullable
    assert "unknown_col" not in profile.non_null


def test_ranking_profile_accepts_two_tuple_key_shape() -> None:
    profile = RankingProfile.from_catalog(
        {"pk": ["id"], "columns": {"id": (True, 1.0), "fk": (False, 0.2)}}
    )

    assert profile.unique == frozenset({"id"})
    assert profile.repeats == frozenset({"fk"})
    assert profile.nullable == frozenset()
    assert profile.non_null == frozenset({"id"})


# -- question_includes_missing intent detection ------------------------------


@pytest.mark.parametrize(
    "question,evidence,expected",
    [
        ("Show the 3 worst measured observations that have a link.", "", False),
        ("Return top 3 observations, do not include missing measurements.", "", False),
        ("Top 3 orders with missing shipping_date ordered by amount.", "", False),
        (
            "Show the 3 worst linked observations, including unmeasured observations.",
            "",
            True,
        ),
        (
            "List the 3 worst observations even if measured_delta is NULL.",
            "",
            True,
        ),
        (
            "Show the 3 worst measured observations with or without evidence links.",
            "",
            False,
        ),
        (
            "Top 3 observations with or without measurements.",
            "",
            True,
        ),
        (
            "Top 3 observations with or without a measured delta.",
            "",
            True,
        ),
        (
            "Top 3 observations",
            "Keep rows with missing measurements; place nulls last.",
            True,
        ),
        (
            "Show the 3 worst measured observations that have an evidence link. "
            "Exclude unmeasured observations.",
            "Use NULLS LAST.",
            False,
        ),
        (
            "Show the 3 worst measured observations.",
            "Order with NULLS FIRST.",
            False,
        ),
        (
            "Show the 3 worst observations and do not exclude missing values.",
            "",
            True,
        ),
    ],
)
def test_question_includes_missing(
    question: str, evidence: str, expected: bool
) -> None:
    assert ranked_evidence.question_includes_missing(question, evidence) is expected


# -- Check A: Sparse NULL variant --------------------------------------------


NAIVE_SPARSE_SQL = (
    "SELECT o.obs_id, o.measured_delta FROM observations o "
    "WHERE EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
    "ORDER BY o.measured_delta ASC LIMIT 3"
)
NULLS_LAST_SPARSE_SQL = (
    "SELECT o.obs_id, o.measured_delta FROM observations o "
    "WHERE EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
    "ORDER BY o.measured_delta ASC NULLS LAST LIMIT 3"
)
CASE_SORT_SPARSE_SQL = (
    "SELECT o.obs_id, o.measured_delta FROM observations o "
    "WHERE EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
    "ORDER BY CASE WHEN o.measured_delta IS NULL THEN 1 ELSE 0 END, "
    "o.measured_delta ASC LIMIT 3"
)
CLEAN_SPARSE_SQL = (
    "SELECT o.obs_id, o.measured_delta FROM observations o "
    "WHERE o.measured_delta IS NOT NULL "
    "AND EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
    "ORDER BY o.measured_delta ASC LIMIT 3"
)


@pytest.mark.parametrize(
    "sql",
    [
        NAIVE_SPARSE_SQL,
        NULLS_LAST_SPARSE_SQL,
        CASE_SORT_SPARSE_SQL,
        (
            "SELECT o.obs_id, o.measured_delta FROM observations o "
            "WHERE (o.measured_delta < 0 OR o.flag = 1) "
            "AND EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
            "ORDER BY o.measured_delta ASC NULLS LAST LIMIT 3"
        ),
        (
            "WITH linked AS ("
            "  SELECT o.obs_id, o.measured_delta FROM observations o "
            "  WHERE EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id)"
            ") SELECT obs_id, measured_delta FROM linked "
            "ORDER BY measured_delta ASC NULLS LAST LIMIT 3"
        ),
    ],
)
def test_sparse_null_padding_is_refused_and_returns_wrong_row_count(
    sparse_db: sqlite3.Connection,
    sparse_profiles: dict[str, RankingProfile],
    sql: str,
) -> None:
    rows = sparse_db.execute(sql).fetchall()
    # Oracle expects only obs_1 (-50.0); unguarded SQL pads to 3 rows with NULLs.
    assert len(rows) == 3
    assert any(delta is None for _oid, delta in rows)

    findings = _issues(sql, sparse_profiles)
    assert any(f.kind == "null_eligibility" for f in findings)


@pytest.mark.parametrize(
    "sql",
    [
        CLEAN_SPARSE_SQL,
        (
            "SELECT o.obs_id, o.measured_delta FROM observations o "
            "WHERE o.measured_delta < 0 "
            "AND EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
            "ORDER BY o.measured_delta ASC LIMIT 3"
        ),
        (
            "SELECT o.obs_id, o.measured_delta FROM observations o "
            "WHERE (o.measured_delta < -10 OR o.measured_delta > 10) "
            "AND EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
            "ORDER BY o.measured_delta ASC LIMIT 3"
        ),
        (
            "WITH linked AS ("
            "  SELECT o.obs_id, o.measured_delta FROM observations o "
            "  WHERE o.measured_delta IS NOT NULL "
            "  AND EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id)"
            ") SELECT obs_id, measured_delta FROM linked "
            "ORDER BY measured_delta ASC LIMIT 3"
        ),
    ],
)
def test_sparse_with_eligibility_returns_exact_oracle_and_is_accepted(
    sparse_db: sqlite3.Connection,
    sparse_profiles: dict[str, RankingProfile],
    sql: str,
) -> None:
    rows = sparse_db.execute(sql).fetchall()
    assert rows == [(1, -50.0)]
    assert _issues(sql, sparse_profiles) == []


def test_explicit_missing_request_accepts_nulls_last(
    sparse_db: sqlite3.Connection,
    sparse_profiles: dict[str, RankingProfile],
) -> None:
    rows = sparse_db.execute(NULLS_LAST_SPARSE_SQL).fetchall()
    assert rows == [(1, -50.0), (2, None), (3, None)]
    assert _issues(NULLS_LAST_SPARSE_SQL, sparse_profiles, include_missing=True) == []


@pytest.mark.parametrize(
    "sql",
    [
        # Ordering by PK (proven non-null)
        "SELECT o.obs_id, o.measured_delta FROM observations o ORDER BY o.obs_id ASC LIMIT 3",
        # Ordering by COUNT(*) (never NULL)
        (
            "SELECT o.obs_id, COUNT(*) AS cnt FROM observations o "
            "GROUP BY o.obs_id ORDER BY cnt DESC LIMIT 3"
        ),
        # Ordering by COALESCE with a non-null literal
        (
            "SELECT o.obs_id, COALESCE(o.measured_delta, 0) AS d FROM observations o "
            "ORDER BY d ASC LIMIT 3"
        ),
        # Unbounded ORDER BY (no LIMIT and no bounded window)
        "SELECT o.obs_id, o.measured_delta FROM observations o ORDER BY o.measured_delta ASC",
    ],
)
def test_non_nullable_and_unbounded_queries_pass(
    sparse_profiles: dict[str, RankingProfile], sql: str
) -> None:
    assert _issues(sql, sparse_profiles) == []


def test_outer_join_and_structural_nullability_refused_without_filter(
    sparse_profiles: dict[str, RankingProfile],
) -> None:
    # Even though l.obs_id is NOT NULL in evidence_links, LEFT JOIN makes it nullable.
    outer_sql = (
        "SELECT o.obs_id, l.obs_id AS linked_id FROM observations o "
        "LEFT JOIN evidence_links l ON l.obs_id = o.obs_id "
        "ORDER BY l.obs_id ASC NULLS LAST LIMIT 3"
    )
    assert any(
        f.kind == "null_eligibility" for f in _issues(outer_sql, sparse_profiles)
    )

    # NULLIF and CASE without ELSE are structurally nullable.
    nullif_sql = (
        "SELECT o.obs_id, NULLIF(o.flag, 0) AS nz FROM observations o "
        "ORDER BY nz ASC NULLS LAST LIMIT 3"
    )
    assert any(
        f.kind == "null_eligibility" for f in _issues(nullif_sql, sparse_profiles)
    )

    case_no_else = (
        "SELECT o.obs_id, CASE WHEN o.flag = 1 THEN o.obs_id END AS flagged "
        "FROM observations o ORDER BY flagged ASC LIMIT 3"
    )
    assert any(
        f.kind == "null_eligibility" for f in _issues(case_no_else, sparse_profiles)
    )

    # Filtering in WHERE makes the LEFT JOIN column safe.
    outer_filtered = (
        "SELECT o.obs_id, l.obs_id AS linked_id FROM observations o "
        "LEFT JOIN evidence_links l ON l.obs_id = o.obs_id "
        "WHERE l.obs_id IS NOT NULL ORDER BY l.obs_id ASC LIMIT 3"
    )
    assert _issues(outer_filtered, sparse_profiles) == []


def test_tsql_top_and_fetch_first_are_checked(
    sparse_profiles: dict[str, RankingProfile],
) -> None:
    top_sql = (
        "SELECT TOP 3 o.obs_id, o.measured_delta FROM observations o "
        "ORDER BY o.measured_delta ASC"
    )
    fetch_sql = (
        "SELECT o.obs_id, o.measured_delta FROM observations o "
        "ORDER BY o.measured_delta ASC FETCH FIRST 3 ROWS ONLY"
    )
    assert any(
        f.kind == "null_eligibility"
        for f in _issues(top_sql, sparse_profiles, dialect="tsql")
    )
    assert any(
        f.kind == "null_eligibility"
        for f in _issues(fetch_sql, sparse_profiles, dialect="postgres")
    )


# -- Check B: Duplicate link variant & grain preservation --------------------


RAW_JOIN_LIMIT_SQL = (
    "SELECT o.obs_id, o.measured_delta FROM observations o "
    "JOIN evidence_links l ON l.obs_id = o.obs_id "
    "WHERE o.measured_delta IS NOT NULL "
    "ORDER BY o.measured_delta ASC LIMIT 3"
)
PASSTHROUGH_CTE_JOIN_SQL = (
    "WITH links AS (SELECT obs_id FROM evidence_links) "
    "SELECT o.obs_id, o.measured_delta FROM observations o "
    "JOIN links l ON l.obs_id = o.obs_id "
    "WHERE o.measured_delta IS NOT NULL "
    "ORDER BY o.measured_delta ASC LIMIT 3"
)
INNER_JOIN_CTE_OUTER_LIMIT_SQL = (
    "WITH joined AS ("
    "  SELECT o.obs_id, o.measured_delta FROM observations o "
    "  JOIN evidence_links l ON l.obs_id = o.obs_id "
    "  WHERE o.measured_delta IS NOT NULL"
    ") SELECT obs_id, measured_delta FROM joined "
    "ORDER BY measured_delta ASC LIMIT 3"
)


@pytest.mark.parametrize(
    "sql",
    [
        RAW_JOIN_LIMIT_SQL,
        PASSTHROUGH_CTE_JOIN_SQL,
        INNER_JOIN_CTE_OUTER_LIMIT_SQL,
    ],
)
def test_duplicate_join_before_limit_crowds_out_obs3_and_is_refused(
    duplicate_db: sqlite3.Connection,
    duplicate_profiles: dict[str, RankingProfile],
    sql: str,
) -> None:
    rows = duplicate_db.execute(sql).fetchall()
    # Oracle expects [1, 2, 3]; raw join duplicates obs_1 and pushes obs_3 out!
    assert [r[0] for r in rows] == [1, 1, 2]

    findings = _issues(sql, duplicate_profiles)
    assert any(f.kind == "join_fanout_limit" for f in findings)


@pytest.mark.parametrize(
    "sql",
    [
        # EXISTS semi-join
        (
            "SELECT o.obs_id, o.measured_delta FROM observations o "
            "WHERE o.measured_delta IS NOT NULL "
            "AND EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
            "ORDER BY o.measured_delta ASC LIMIT 3"
        ),
        # IN (SELECT ...)
        (
            "SELECT o.obs_id, o.measured_delta FROM observations o "
            "WHERE o.measured_delta IS NOT NULL "
            "AND o.obs_id IN (SELECT obs_id FROM evidence_links) "
            "ORDER BY o.measured_delta ASC LIMIT 3"
        ),
        # Pre-deduplicated subquery
        (
            "SELECT o.obs_id, o.measured_delta FROM observations o "
            "JOIN (SELECT DISTINCT obs_id FROM evidence_links) l ON l.obs_id = o.obs_id "
            "WHERE o.measured_delta IS NOT NULL "
            "ORDER BY o.measured_delta ASC LIMIT 3"
        ),
        # Pre-deduplicated CTE
        (
            "WITH linked AS (SELECT DISTINCT obs_id FROM evidence_links) "
            "SELECT o.obs_id, o.measured_delta FROM observations o "
            "JOIN linked l ON l.obs_id = o.obs_id "
            "WHERE o.measured_delta IS NOT NULL "
            "ORDER BY o.measured_delta ASC LIMIT 3"
        ),
        # Identity-keyed GROUP BY
        (
            "SELECT o.obs_id, o.measured_delta FROM observations o "
            "JOIN evidence_links l ON l.obs_id = o.obs_id "
            "WHERE o.measured_delta IS NOT NULL "
            "GROUP BY o.obs_id, o.measured_delta "
            "ORDER BY o.measured_delta ASC LIMIT 3"
        ),
        # Identity-keyed SELECT DISTINCT
        (
            "SELECT DISTINCT o.obs_id, o.measured_delta FROM observations o "
            "JOIN evidence_links l ON l.obs_id = o.obs_id "
            "WHERE o.measured_delta IS NOT NULL "
            "ORDER BY o.measured_delta ASC LIMIT 3"
        ),
        # Outer identity-keyed SELECT DISTINCT over joined CTE
        (
            "WITH joined AS ("
            "  SELECT o.obs_id, o.measured_delta FROM observations o "
            "  JOIN evidence_links l ON l.obs_id = o.obs_id "
            "  WHERE o.measured_delta IS NOT NULL"
            ") SELECT DISTINCT obs_id, measured_delta FROM joined "
            "ORDER BY measured_delta ASC LIMIT 3"
        ),
    ],
)
def test_grain_preserving_queries_return_exact_oracle_and_pass(
    duplicate_db: sqlite3.Connection,
    duplicate_profiles: dict[str, RankingProfile],
    sql: str,
) -> None:
    rows = duplicate_db.execute(sql).fetchall()
    assert [r[0] for r in rows] == [1, 2, 3]
    assert _issues(sql, duplicate_profiles) == []


def test_pinned_detail_join_is_accepted(
    duplicate_profiles: dict[str, RankingProfile],
) -> None:
    sql = (
        "SELECT o.obs_id, o.measured_delta FROM observations o "
        "JOIN evidence_links l ON l.obs_id = o.obs_id "
        "WHERE o.measured_delta IS NOT NULL AND l.link_id = 101 "
        "ORDER BY o.measured_delta ASC LIMIT 3"
    )
    assert _issues(sql, duplicate_profiles) == []


# -- Window-function top-N variant -------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        # ROW_NUMBER over raw join + outer DISTINCT still drops obs_3
        (
            "WITH r AS ("
            "  SELECT o.obs_id, o.measured_delta, "
            "         ROW_NUMBER() OVER (ORDER BY o.measured_delta ASC) AS rn "
            "  FROM observations o JOIN evidence_links l ON l.obs_id = o.obs_id "
            "  WHERE o.measured_delta IS NOT NULL"
            ") SELECT DISTINCT obs_id, measured_delta FROM r WHERE rn <= 3"
        ),
        # RANK over raw join
        (
            "SELECT obs_id, measured_delta FROM ("
            "  SELECT o.obs_id, o.measured_delta, "
            "         RANK() OVER (ORDER BY o.measured_delta ASC) AS rnk "
            "  FROM observations o JOIN evidence_links l ON l.obs_id = o.obs_id "
            "  WHERE o.measured_delta IS NOT NULL"
            ") t WHERE t.rnk <= 3"
        ),
    ],
)
def test_window_rank_after_fanout_is_refused_and_wrong(
    duplicate_db: sqlite3.Connection,
    duplicate_profiles: dict[str, RankingProfile],
    sql: str,
) -> None:
    rows = duplicate_db.execute(sql).fetchall()
    # Both queries drop obs_3 because obs_1 occupies ranks 1 and 2.
    assert 3 not in {r[0] for r in rows}

    findings = _issues(sql, duplicate_profiles)
    assert any(f.kind == "join_fanout_window" for f in findings)


def test_window_rank_with_qualify_is_checked(
    duplicate_profiles: dict[str, RankingProfile],
) -> None:
    qualify_sql = (
        "SELECT o.obs_id, o.measured_delta FROM observations o "
        "JOIN evidence_links l ON l.obs_id = o.obs_id "
        "QUALIFY ROW_NUMBER() OVER (ORDER BY o.measured_delta ASC) <= 3"
    )
    findings = _issues(qualify_sql, duplicate_profiles, dialect="snowflake")
    kinds = {f.kind for f in findings}
    assert "null_eligibility" in kinds
    assert "join_fanout_window" in kinds


def test_window_rank_over_deduped_source_passes_and_returns_oracle(
    duplicate_db: sqlite3.Connection,
    duplicate_profiles: dict[str, RankingProfile],
) -> None:
    sql = (
        "WITH r AS ("
        "  SELECT o.obs_id, o.measured_delta, "
        "         ROW_NUMBER() OVER (ORDER BY o.measured_delta ASC) AS rn "
        "  FROM observations o "
        "  WHERE o.measured_delta IS NOT NULL "
        "    AND EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id)"
        ") SELECT obs_id, measured_delta FROM r WHERE rn <= 3"
    )
    rows = duplicate_db.execute(sql).fetchall()
    assert [r[0] for r in rows] == [1, 2, 3]
    assert _issues(sql, duplicate_profiles) == []


def test_unbounded_window_rank_is_not_flagged(
    duplicate_profiles: dict[str, RankingProfile],
) -> None:
    sql = (
        "SELECT o.obs_id, o.measured_delta, "
        "       ROW_NUMBER() OVER (ORDER BY o.measured_delta ASC) AS rn "
        "FROM observations o JOIN evidence_links l ON l.obs_id = o.obs_id"
    )
    assert _issues(sql, duplicate_profiles) == []


# -- Positive control 1: Tied metric on distinct observations ----------------


def test_tied_observations_survive_identity_dedup_but_value_only_dedup_is_refused(
    tied_db: sqlite3.Connection,
    tied_profiles: dict[str, RankingProfile],
    duplicate_profiles: dict[str, RankingProfile],
) -> None:
    # Value-only DISTINCT collapses obs_2 (-30) and obs_3 (-30) into one row
    # and pulls obs_4 (-10) into the top 3!
    value_only_distinct = (
        "SELECT DISTINCT o.measured_delta FROM observations o "
        "JOIN evidence_links l ON l.obs_id = o.obs_id "
        "WHERE o.measured_delta IS NOT NULL "
        "ORDER BY o.measured_delta ASC LIMIT 3"
    )
    assert tied_db.execute(value_only_distinct).fetchall() == [
        (-50.0,),
        (-30.0,),
        (-10.0,),
    ]
    for prof in (tied_profiles, duplicate_profiles):
        assert any(
            f.kind == "value_only_dedup" for f in _issues(value_only_distinct, prof)
        )

    # Value-only GROUP BY likewise collapses obs_2 and obs_3.
    value_only_group = (
        "SELECT o.measured_delta FROM observations o "
        "JOIN evidence_links l ON l.obs_id = o.obs_id "
        "WHERE o.measured_delta IS NOT NULL "
        "GROUP BY o.measured_delta "
        "ORDER BY o.measured_delta ASC LIMIT 3"
    )
    for prof in (tied_profiles, duplicate_profiles):
        assert any(
            f.kind == "value_only_dedup" for f in _issues(value_only_group, prof)
        )

    # Identity-keyed DISTINCT preserves BOTH obs_2 and obs_3!
    identity_distinct = (
        "SELECT DISTINCT o.obs_id, o.measured_delta FROM observations o "
        "JOIN evidence_links l ON l.obs_id = o.obs_id "
        "WHERE o.measured_delta IS NOT NULL "
        "ORDER BY o.measured_delta ASC, o.obs_id ASC LIMIT 3"
    )
    assert tied_db.execute(identity_distinct).fetchall() == [
        (1, -50.0),
        (2, -30.0),
        (3, -30.0),
    ]
    assert _issues(identity_distinct, tied_profiles) == []

    # EXISTS semi-join also preserves BOTH obs_2 and obs_3!
    semi_join = (
        "SELECT o.obs_id, o.measured_delta FROM observations o "
        "WHERE o.measured_delta IS NOT NULL "
        "AND EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
        "ORDER BY o.measured_delta ASC, o.obs_id ASC LIMIT 3"
    )
    assert tied_db.execute(semi_join).fetchall() == [
        (1, -50.0),
        (2, -30.0),
        (3, -30.0),
    ]
    assert _issues(semi_join, tied_profiles) == []


# -- Positive control 2: Detail/event grain requested ------------------------


def test_detail_grain_query_projecting_link_id_is_accepted(
    duplicate_db: sqlite3.Connection,
    duplicate_profiles: dict[str, RankingProfile],
) -> None:
    detail_sql = (
        "SELECT l.link_id, o.obs_id, o.measured_delta FROM observations o "
        "JOIN evidence_links l ON l.obs_id = o.obs_id "
        "WHERE o.measured_delta IS NOT NULL "
        "ORDER BY o.measured_delta ASC, l.link_id ASC LIMIT 3"
    )
    rows = duplicate_db.execute(detail_sql).fetchall()
    # Both distinct link events for obs_1 belong when link grain is requested.
    assert rows == [(101, 1, -50.0), (102, 1, -50.0), (103, 2, -30.0)]
    assert _issues(detail_sql, duplicate_profiles) == []


# -- Post-execution row backstop (unprofiled catalog) ------------------------


def test_post_exec_backstop_catches_null_padding_and_caches_on_resubmit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unprofiled = _unprofiled_profiles()
    # Static check stays silent because is_nullable is None.
    assert _issues(NULLS_LAST_SPARSE_SQL, unprofiled) == []

    ctx, connector = _make_ctx(monkeypatch, SPARSE_SCRIPT, unprofiled)

    observation, submission = loop.submit(ctx, NULLS_LAST_SPARSE_SQL, "draft")
    assert submission is None
    assert "NULL in ordering column measured_delta" in observation
    assert len(connector.executed) == 1

    # Unchanged resubmit is accepted and reuses the cached QueryResponse.
    observation2, submission2 = loop.submit(ctx, NULLS_LAST_SPARSE_SQL, "draft")
    assert observation2 == "Accepted."
    assert submission2 is not None
    assert len(connector.executed) == 1


def test_post_exec_backstop_catches_duplicate_pk_and_caches_on_resubmit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unprofiled = _unprofiled_profiles()
    # Static check stays silent because distinct_ratio is None.
    assert _issues(RAW_JOIN_LIMIT_SQL, unprofiled) == []

    ctx, connector = _make_ctx(monkeypatch, DUPLICATE_SCRIPT, unprofiled)

    observation, submission = loop.submit(ctx, RAW_JOIN_LIMIT_SQL, "draft")
    assert submission is None
    assert "repeat observations's identity key (obs_id)" in observation
    assert len(connector.executed) == 1

    # Unchanged resubmit is accepted without re-executing the SQL.
    observation2, submission2 = loop.submit(ctx, RAW_JOIN_LIMIT_SQL, "draft")
    assert observation2 == "Accepted."
    assert submission2 is not None
    assert len(connector.executed) == 1


def test_post_exec_backstop_respects_detail_grain_and_explicit_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unprofiled = _unprofiled_profiles()

    # Detail grain (l.link_id projected) is accepted on first try.
    ctx_detail, _ = _make_ctx(monkeypatch, DUPLICATE_SCRIPT, unprofiled)
    detail_sql = (
        "SELECT l.link_id, o.obs_id, o.measured_delta FROM observations o "
        "JOIN evidence_links l ON l.obs_id = o.obs_id "
        "WHERE o.measured_delta IS NOT NULL "
        "ORDER BY o.measured_delta ASC LIMIT 3"
    )
    obs, sub = loop.submit(ctx_detail, detail_sql, "draft")
    assert obs == "Accepted."
    assert sub is not None

    # Explicit request to include missing measurements is accepted on first try.
    ctx_missing, _ = _make_ctx(
        monkeypatch,
        SPARSE_SCRIPT,
        unprofiled,
        question="Show the 3 worst linked observations, including unmeasured ones.",
    )
    obs2, sub2 = loop.submit(ctx_missing, NULLS_LAST_SPARSE_SQL, "draft")
    assert obs2 == "Accepted."
    assert sub2 is not None


# -- ReAct loop, run_sql hints, episode, follow-up & opt-out -----------------


def test_run_sql_adds_advisory_note_without_blocking(
    monkeypatch: pytest.MonkeyPatch,
    duplicate_profiles: dict[str, RankingProfile],
) -> None:
    ctx, _ = _make_ctx(monkeypatch, DUPLICATE_SCRIPT, duplicate_profiles)

    text = run_sql_module.run_sql(ctx, RAW_JOIN_LIMIT_SQL)
    assert text.startswith("3 rows")
    assert "Note: this ranked query can pad or distort its top-N results" in text

    # Clean query emits no note.
    assert "Note:" not in run_sql_module.run_sql(ctx, CLEAN_SPARSE_SQL)

    # An advisory note does not count as a submit refusal.
    _, submission = loop.submit(ctx, RAW_JOIN_LIMIT_SQL, "draft")
    assert submission is None


def test_submit_refuses_once_then_accepts_unchanged_or_fixed(
    monkeypatch: pytest.MonkeyPatch,
    sparse_profiles: dict[str, RankingProfile],
) -> None:
    ctx, _ = _make_ctx(monkeypatch, SPARSE_SCRIPT, sparse_profiles)
    resubmit = "run this version with final=true"

    obs, sub = loop.submit(ctx, NULLS_LAST_SPARSE_SQL, "draft", resubmit=resubmit)
    assert sub is None
    assert obs.startswith("Not accepted. This ranked query")
    assert obs.endswith(f"{resubmit} again unchanged.")

    # Fixed query passes immediately.
    obs_fixed, sub_fixed = loop.submit(ctx, CLEAN_SPARSE_SQL, "draft")
    assert obs_fixed == "Accepted."
    assert sub_fixed is not None

    # Unchanged resubmit of the previously refused query is accepted.
    obs_again, sub_again = loop.submit(ctx, NULLS_LAST_SPARSE_SQL, "draft")
    assert obs_again == "Accepted."
    assert sub_again is not None


def test_episode_fixes_ranked_query_after_refusal(
    monkeypatch: pytest.MonkeyPatch,
    duplicate_profiles: dict[str, RankingProfile],
) -> None:
    ctx, _ = _make_ctx(monkeypatch, DUPLICATE_SCRIPT, duplicate_profiles)
    fixed_sql = (
        "SELECT o.obs_id, o.measured_delta FROM observations o "
        "WHERE o.measured_delta IS NOT NULL "
        "AND EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
        "ORDER BY o.measured_delta ASC LIMIT 3"
    )
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[call("submit", "1", sql=RAW_JOIN_LIMIT_SQL, response="x")],
            ),
            AIMessage(
                content="",
                tool_calls=[call("submit", "2", sql=fixed_sql, response="x")],
            ),
        ]
    )

    result = loop.run_episode(
        model, ctx, "Show the 3 worst measured observations that have an evidence link."
    )

    assert result.reason == "submitted"
    assert result.submission is not None
    assert result.submission.sql == fixed_sql
    refusal = [t for t in result.trajectory if t["role"] == "tool"][0]["content"]
    assert "evidence_links" in refusal


def test_last_answer_attempt_and_follow_up_reset(
    monkeypatch: pytest.MonkeyPatch,
    sparse_profiles: dict[str, RankingProfile],
) -> None:
    ctx, _ = _make_ctx(monkeypatch, SPARSE_SCRIPT, sparse_profiles)
    ctx.last_answer_attempt = True

    obs, sub = loop.submit(ctx, NULLS_LAST_SPARSE_SQL, "draft")
    assert obs == "Accepted."
    assert sub is not None
    assert not ctx.ranked_evidence_refused

    # Record a refusal, then verify _start_follow_up clears it.
    ctx.last_answer_attempt = False
    assert loop.submit(ctx, NULLS_LAST_SPARSE_SQL, "draft")[1] is None
    assert NULLS_LAST_SPARSE_SQL in ctx.ranked_evidence_refused

    loop._start_follow_up(ctx, "Next question")
    assert not ctx.ranked_evidence_refused


def test_disabling_ranked_evidence_check_turns_off_all_guards(
    monkeypatch: pytest.MonkeyPatch,
    sparse_profiles: dict[str, RankingProfile],
) -> None:
    findings = _issues(NULLS_LAST_SPARSE_SQL, sparse_profiles)
    assert findings
    ctx, _ = _make_ctx(monkeypatch, SPARSE_SCRIPT, sparse_profiles)
    monkeypatch.setenv("TEXT_TO_SQL_REACT_RANKED_EVIDENCE_CHECK", "false")

    def unexpected_lookup(*_args: object) -> None:
        pytest.fail("disabled check must not load ranking profiles")

    monkeypatch.setattr(ranked_evidence, "ranking_profiles", unexpected_lookup)
    assert "Note:" not in run_sql_module.run_sql(ctx, NULLS_LAST_SPARSE_SQL)
    obs, sub = loop.submit(ctx, NULLS_LAST_SPARSE_SQL, "draft")
    assert obs == "Accepted."
    assert sub is not None
    assert ranked_evidence.run_sql_hint(findings, 1000) == ""
    assert ranked_evidence.submit_refusal(ctx, findings, NULLS_LAST_SPARSE_SQL) is None
    assert not ctx.ranked_evidence_refused


def test_failing_profile_lookup_fails_open(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object) -> None:
        raise RuntimeError("store down")

    monkeypatch.setattr(ranked_evidence, "ranking_profiles", lambda *_: broken)
    statement = sqlglot.parse_one(RAW_JOIN_LIMIT_SQL, read="sqlite")

    ctx = ToolContext(connectors=[])
    assert ranked_evidence.safe_find_ranked_issues(statement, CATALOG, ctx, None) == []


# -- Regression tests for narrow SQL edge cases ------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        (
            "WITH links AS (SELECT DISTINCT link_id, obs_id FROM evidence_links) "
            "SELECT o.label, o.measured_delta FROM observations o "
            "JOIN links l ON l.obs_id = o.obs_id "
            "WHERE o.measured_delta IS NOT NULL "
            "ORDER BY o.measured_delta ASC LIMIT 3"
        ),
        (
            "WITH links AS ("
            "  SELECT link_id, obs_id FROM evidence_links GROUP BY link_id, obs_id"
            ") SELECT o.label, o.measured_delta FROM observations o "
            "JOIN links l ON l.obs_id = o.obs_id "
            "WHERE o.measured_delta IS NOT NULL "
            "ORDER BY o.measured_delta ASC LIMIT 3"
        ),
    ],
)
def test_derived_cte_deduping_wrong_columns_still_caught(
    duplicate_db: sqlite3.Connection,
    duplicate_profiles: dict[str, RankingProfile],
    sql: str,
) -> None:
    rows = duplicate_db.execute(sql).fetchall()
    assert [r[0] for r in rows] == ["obs_1", "obs_1", "obs_2"]
    assert any(f.kind == "join_fanout_limit" for f in _issues(sql, duplicate_profiles))


def test_case_expression_guard_preserves_string_literal_case(
    sparse_profiles: dict[str, RankingProfile],
) -> None:
    mismatched_literal_sql = (
        "SELECT o.obs_id, "
        "  CASE WHEN o.label = 'NA' THEN NULL ELSE o.measured_delta END AS d "
        "FROM observations o "
        "WHERE CASE WHEN o.label = 'na' THEN NULL ELSE o.measured_delta END IS NOT NULL "
        "ORDER BY d ASC NULLS LAST LIMIT 3"
    )
    assert any(
        f.kind == "null_eligibility"
        for f in _issues(mismatched_literal_sql, sparse_profiles)
    )

    matching_literal_sql = (
        "SELECT o.obs_id, "
        "  CASE WHEN o.label = 'NA' THEN NULL ELSE o.measured_delta END AS d "
        "FROM observations o "
        "WHERE CASE WHEN o.label = 'NA' THEN NULL ELSE o.measured_delta END IS NOT NULL "
        "ORDER BY d ASC LIMIT 3"
    )
    assert _issues(matching_literal_sql, sparse_profiles) == []


def test_dense_rank_with_outer_identity_distinct_is_accepted(
    duplicate_db: sqlite3.Connection,
    duplicate_profiles: dict[str, RankingProfile],
) -> None:
    safe_dense_rank = (
        "WITH r AS ("
        "  SELECT o.obs_id, o.measured_delta, "
        "         DENSE_RANK() OVER (ORDER BY o.measured_delta ASC) AS dr "
        "  FROM observations o JOIN evidence_links l ON l.obs_id = o.obs_id "
        "  WHERE o.measured_delta IS NOT NULL"
        ") SELECT DISTINCT obs_id, measured_delta FROM r WHERE dr <= 3"
    )
    rows = duplicate_db.execute(safe_dense_rank).fetchall()
    assert [r[0] for r in rows] == [1, 2, 3]
    assert _issues(safe_dense_rank, duplicate_profiles) == []

    # Without outer DISTINCT, duplicate links still emit duplicate rows.
    raw_dense_rank = (
        "WITH r AS ("
        "  SELECT o.obs_id, o.measured_delta, "
        "         DENSE_RANK() OVER (ORDER BY o.measured_delta ASC) AS dr "
        "  FROM observations o JOIN evidence_links l ON l.obs_id = o.obs_id "
        "  WHERE o.measured_delta IS NOT NULL"
        ") SELECT obs_id, measured_delta FROM r WHERE dr <= 3"
    )
    assert any(
        f.kind == "join_fanout_window"
        for f in _issues(raw_dense_rank, duplicate_profiles)
    )

    # Outer value-only DISTINCT still collapses tied observations.
    value_only_dense_rank = (
        "WITH r AS ("
        "  SELECT o.obs_id, o.measured_delta, "
        "         DENSE_RANK() OVER (ORDER BY o.measured_delta ASC) AS dr "
        "  FROM observations o JOIN evidence_links l ON l.obs_id = o.obs_id "
        "  WHERE o.measured_delta IS NOT NULL"
        ") SELECT DISTINCT measured_delta FROM r WHERE dr <= 3"
    )
    assert any(
        f.kind == "value_only_dedup"
        for f in _issues(value_only_dense_rank, duplicate_profiles)
    )


def test_intentional_aggregate_group_ranking_is_accepted(
    duplicate_db: sqlite3.Connection,
    duplicate_profiles: dict[str, RankingProfile],
) -> None:
    agg_group_sql = (
        "SELECT o.label, COUNT(l.link_id) AS n "
        "FROM observations o JOIN evidence_links l ON l.obs_id = o.obs_id "
        "GROUP BY o.label ORDER BY n DESC LIMIT 3"
    )
    rows = duplicate_db.execute(agg_group_sql).fetchall()
    assert rows[0] == ("obs_1", 2)
    assert _issues(agg_group_sql, duplicate_profiles) == []


def test_post_exec_backstop_handles_ordinal_duplicate_aliases_and_window_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unprofiled = _unprofiled_profiles()

    # 1. Ordinal ORDER BY 2 LIMIT 3 catches returned NULLs in column 2.
    ctx1, _ = _make_ctx(monkeypatch, SPARSE_SCRIPT, unprofiled)
    ordinal_sql = (
        "SELECT o.obs_id, o.measured_delta FROM observations o "
        "WHERE EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
        "ORDER BY 2 ASC NULLS LAST LIMIT 3"
    )
    obs1, sub1 = loop.submit(ctx1, ordinal_sql, "draft")
    assert sub1 is None
    assert "NULL in ordering column measured_delta" in obs1

    # 2. Duplicate output aliases (score, score__2): inspects measured_delta (score__2),
    #    not flag (score).
    ctx2, _ = _make_ctx(monkeypatch, SPARSE_SCRIPT, unprofiled)
    dup_alias_sql = (
        "SELECT o.flag AS score, o.measured_delta AS score FROM observations o "
        "WHERE EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
        "ORDER BY o.measured_delta ASC NULLS LAST LIMIT 3"
    )
    obs2, sub2 = loop.submit(ctx2, dup_alias_sql, "draft")
    assert sub2 is None
    assert "NULL in ordering column score__2" in obs2

    # 3. Window ordering column renamed in outer SELECT (measured_delta AS delta).
    ctx3, _ = _make_ctx(monkeypatch, SPARSE_SCRIPT, unprofiled)
    window_alias_sql = (
        "WITH r AS ("
        "  SELECT o.obs_id, o.measured_delta, "
        "         ROW_NUMBER() OVER (ORDER BY o.measured_delta ASC NULLS LAST) AS rn "
        "  FROM observations o "
        "  WHERE EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id)"
        ") SELECT obs_id, measured_delta AS delta FROM r WHERE rn <= 3"
    )
    obs3, sub3 = loop.submit(ctx3, window_alias_sql, "draft")
    assert sub3 is None
    assert "NULL in ordering column delta" in obs3


def test_nulls_last_evidence_hint_does_not_bypass_static_or_post_exec_checks(
    monkeypatch: pytest.MonkeyPatch,
    sparse_profiles: dict[str, RankingProfile],
) -> None:
    exclude_question = (
        "Show the 3 worst measured observations that have an evidence link. "
        "Exclude unmeasured observations."
    )

    # 1. Profiled catalog: placement hint in evidence still stops pre-execution.
    ctx_static, conn_static = _make_ctx(
        monkeypatch,
        SPARSE_SCRIPT,
        sparse_profiles,
        question=exclude_question,
        evidence="Use NULLS LAST.",
    )
    obs_static, sub_static = loop.submit(ctx_static, NULLS_LAST_SPARSE_SQL, "draft")
    assert sub_static is None
    assert "can be NULL" in obs_static
    assert len(conn_static.executed) == 0

    # 2. Unprofiled catalog: placement hint in evidence still stops post-execution.
    ctx_post, conn_post = _make_ctx(
        monkeypatch,
        SPARSE_SCRIPT,
        _unprofiled_profiles(),
        question=exclude_question,
        evidence="Use NULLS LAST.",
    )
    obs_post, sub_post = loop.submit(ctx_post, NULLS_LAST_SPARSE_SQL, "draft")
    assert sub_post is None
    assert "NULL in ordering column measured_delta" in obs_post
    assert len(conn_post.executed) == 1

    # 3. Positive control: explicit inclusion request is still accepted on first submit.
    ctx_inc, _ = _make_ctx(
        monkeypatch,
        SPARSE_SCRIPT,
        sparse_profiles,
        question=(
            "Show the 3 worst linked observations, including unmeasured observations."
        ),
        evidence="Use NULLS LAST.",
    )
    obs_inc, sub_inc = loop.submit(ctx_inc, NULLS_LAST_SPARSE_SQL, "draft")
    assert obs_inc == "Accepted."
    assert sub_inc is not None


def test_power_and_multiplication_share_null_eligibility_boundary(
    monkeypatch: pytest.MonkeyPatch,
    sparse_db: sqlite3.Connection,
    sparse_profiles: dict[str, RankingProfile],
) -> None:
    power_sql = (
        "SELECT o.obs_id FROM observations o "
        "WHERE EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
        "ORDER BY POWER(o.measured_delta, 2) ASC, o.obs_id LIMIT 1"
    )
    mul_sql = (
        "SELECT o.obs_id FROM observations o "
        "WHERE EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
        "ORDER BY o.measured_delta * o.measured_delta ASC, o.obs_id LIMIT 1"
    )

    # Both spellings pick ID 2 (NULL measured_delta) in SQLite.
    assert sparse_db.execute(power_sql).fetchall() == [(2,)]
    assert sparse_db.execute(mul_sql).fetchall() == [(2,)]

    # Both spellings trigger static null_eligibility and refuse on first submit.
    for sql in (power_sql, mul_sql):
        assert any(f.kind == "null_eligibility" for f in _issues(sql, sparse_profiles))
        ctx, conn = _make_ctx(monkeypatch, SPARSE_SCRIPT, sparse_profiles)
        obs, sub = loop.submit(ctx, sql, "draft")
        assert sub is None
        assert "can be NULL" in obs
        assert len(conn.executed) == 0

    # Guarding measured_delta IS NOT NULL accepts both spellings and picks ID 1.
    for expr in ("POWER(o.measured_delta, 2)", "o.measured_delta * o.measured_delta"):
        guarded_sql = (
            "SELECT o.obs_id FROM observations o "
            "WHERE o.measured_delta IS NOT NULL "
            "AND EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
            f"ORDER BY {expr} ASC, o.obs_id LIMIT 1"
        )
        assert sparse_db.execute(guarded_sql).fetchall() == [(1,)]
        assert _issues(guarded_sql, sparse_profiles) == []

    # Filtering on POWER(o.measured_delta, 2) > 0 guards o.measured_delta non-NULL.
    power_pred_sql = (
        "SELECT o.obs_id FROM observations o "
        "WHERE POWER(o.measured_delta, 2) > 0 "
        "AND EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
        "ORDER BY o.measured_delta ASC LIMIT 1"
    )
    assert sparse_db.execute(power_pred_sql).fetchall() == [(1,)]
    assert _issues(power_pred_sql, sparse_profiles) == []

    # Non-null PK inside POWER is accepted; other strict scalar functions on
    # nullable columns (SQRT, LOWER) are flagged until guarded.
    non_null_power_sql = (
        "SELECT o.obs_id FROM observations o ORDER BY POWER(o.obs_id, 2) ASC LIMIT 1"
    )
    assert _issues(non_null_power_sql, sparse_profiles) == []

    sqrt_sql = (
        "SELECT o.obs_id FROM observations o "
        "ORDER BY SQRT(ABS(o.measured_delta)) ASC LIMIT 1"
    )
    assert any(f.kind == "null_eligibility" for f in _issues(sqrt_sql, sparse_profiles))
    lower_sql = (
        "SELECT o.obs_id FROM observations o ORDER BY LOWER(o.label) ASC LIMIT 1"
    )
    assert any(
        f.kind == "null_eligibility" for f in _issues(lower_sql, sparse_profiles)
    )


def test_dense_rank_depending_on_joined_detail_column_is_refused(
    duplicate_db: sqlite3.Connection,
    duplicate_profiles: dict[str, RankingProfile],
) -> None:
    # Ordering DENSE_RANK by l.link_id gives obs_1 ranks 1 and 2, dropping obs_3.
    detail_order_dense_rank = (
        "WITH r AS ("
        "  SELECT o.obs_id, o.measured_delta, "
        "         DENSE_RANK() OVER (ORDER BY o.measured_delta ASC, l.link_id ASC) AS dr "
        "  FROM observations o JOIN evidence_links l ON l.obs_id = o.obs_id "
        "  WHERE o.measured_delta IS NOT NULL"
        ") SELECT DISTINCT obs_id, measured_delta FROM r WHERE dr <= 3"
    )
    rows = duplicate_db.execute(detail_order_dense_rank).fetchall()
    assert [r[0] for r in rows] == [1, 2]
    assert any(
        f.kind == "join_fanout_window"
        for f in _issues(detail_order_dense_rank, duplicate_profiles)
    )

    # Partitioning DENSE_RANK by l.source also depends on the joined detail table.
    detail_part_dense_rank = (
        "WITH r AS ("
        "  SELECT o.obs_id, o.measured_delta, "
        "         DENSE_RANK() OVER (PARTITION BY l.source ORDER BY o.measured_delta ASC) AS dr "
        "  FROM observations o JOIN evidence_links l ON l.obs_id = o.obs_id "
        "  WHERE o.measured_delta IS NOT NULL"
        ") SELECT DISTINCT obs_id, measured_delta FROM r WHERE dr <= 3"
    )
    assert any(
        f.kind == "join_fanout_window"
        for f in _issues(detail_part_dense_rank, duplicate_profiles)
    )


def test_group_by_with_window_rank_still_checks_identity_while_group_agg_passes(
    tied_db: sqlite3.Connection,
    tied_profiles: dict[str, RankingProfile],
    duplicate_profiles: dict[str, RankingProfile],
) -> None:
    # RANK() subclasses AggFunc in sqlglot, so GROUP BY + RANK() OVER must NOT
    # trigger the intentional aggregate-group exemption.
    grouped_window_sql = (
        "WITH r AS ("
        "  SELECT o.measured_delta, "
        "         RANK() OVER (ORDER BY o.measured_delta ASC) AS rn "
        "  FROM observations o JOIN evidence_links l ON l.obs_id = o.obs_id "
        "  WHERE o.measured_delta IS NOT NULL "
        "  GROUP BY o.measured_delta"
        ") SELECT measured_delta FROM r WHERE rn <= 3"
    )
    assert tied_db.execute(grouped_window_sql).fetchall() == [
        (-50.0,),
        (-30.0,),
        (-10.0,),
    ]
    for prof in (tied_profiles, duplicate_profiles):
        assert any(
            f.kind == "value_only_dedup" for f in _issues(grouped_window_sql, prof)
        )

    # A true grouping aggregate nested inside a window ORDER BY stays accepted.
    grouped_agg_window_sql = (
        "WITH r AS ("
        "  SELECT o.label, "
        "         RANK() OVER (ORDER BY COUNT(l.link_id) DESC) AS rn "
        "  FROM observations o JOIN evidence_links l ON l.obs_id = o.obs_id "
        "  GROUP BY o.label"
        ") SELECT label FROM r WHERE rn <= 3"
    )
    assert _issues(grouped_agg_window_sql, duplicate_profiles) == []


def test_post_exec_backstop_alias_precedence_qualifiers_and_dual_stars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unprofiled = _unprofiled_profiles()

    # 1. Output alias `flag` takes precedence over earlier source column `o.flag AS x`.
    ctx1, _ = _make_ctx(monkeypatch, SPARSE_SCRIPT, unprofiled)
    shadowed_alias_sql = (
        "SELECT o.flag AS x, o.measured_delta AS flag FROM observations o "
        "WHERE EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
        "ORDER BY flag ASC NULLS LAST LIMIT 3"
    )
    obs1, sub1 = loop.submit(ctx1, shadowed_alias_sql, "draft")
    assert sub1 is None
    assert "NULL in ordering column flag" in obs1

    # 2. Inner window ORDER BY o.obs_id must NOT match l.obs_id AS linked_id.
    ctx2, _ = _make_ctx(monkeypatch, SPARSE_SCRIPT, unprofiled)
    left_join_window_sql = (
        "WITH r AS ("
        "  SELECT o.obs_id AS id, l.obs_id AS linked_id, "
        "         ROW_NUMBER() OVER (ORDER BY o.obs_id) AS rn "
        "  FROM observations o "
        "  LEFT JOIN evidence_links l ON l.obs_id = o.obs_id"
        ") SELECT id, linked_id FROM r WHERE rn <= 4"
    )
    obs2, sub2 = loop.submit(ctx2, left_join_window_sql, "draft")
    assert obs2 == "Accepted."
    assert sub2 is not None

    # 3. Projection with `*` on both sides of an aliased ordering column when
    #    the base table already has a column with the same name (`score`).
    dual_star_script = """
    CREATE TABLE observations (
        obs_id INTEGER PRIMARY KEY,
        score INTEGER NOT NULL,
        measured_delta REAL,
        flag INTEGER NOT NULL,
        label TEXT
    );
    CREATE TABLE evidence_links (
        link_id INTEGER PRIMARY KEY,
        obs_id INTEGER NOT NULL,
        source TEXT
    );
    INSERT INTO observations VALUES
        (1, 10, -50.0, 0, 'obs_1'),
        (2, 20, NULL,  1, 'obs_2'),
        (3, 30, NULL,  1, 'obs_3');
    INSERT INTO evidence_links VALUES
        (101, 1, 'paper_a'),
        (102, 2, 'paper_b'),
        (103, 3, 'paper_c');
    """
    dual_star_catalog = FakeCatalog(
        {
            "observations": ["obs_id", "score", "measured_delta", "flag", "label"],
            "evidence_links": ["link_id", "obs_id", "source"],
        }
    )
    monkeypatch.setattr(run_sql_module, "catalog_for", lambda *_: dual_star_catalog)
    monkeypatch.setattr(
        ranked_evidence,
        "ranking_profiles",
        lambda *_: lambda table, _schema: unprofiled.get(table.lower()),
    )
    connector = SQLiteConnector(dual_star_script)
    ctx3 = ToolContext(
        connectors=[connector],
        question="Show the 3 worst measured observations that have an evidence link.",
    )
    for name in ("observations", "evidence_links"):
        ctx3.show_table(None, name)

    dual_star_sql = (
        "SELECT o.*, o.measured_delta AS score, o.* FROM observations o "
        "WHERE EXISTS (SELECT 1 FROM evidence_links l WHERE l.obs_id = o.obs_id) "
        "ORDER BY o.measured_delta ASC NULLS LAST LIMIT 3"
    )
    obs3, sub3 = loop.submit(ctx3, dual_star_sql, "draft")
    assert sub3 is None
    assert "NULL in ordering column score__2" in obs3

    # When catalog column widths are unavailable, ambiguous dual-star mapping
    # refuses to inspect the unrelated `o.score` column (returns None instead of
    # guessing `score`).
    stmt = sqlglot.parse_one(dual_star_sql, read="sqlite")
    row_keys = [
        "obs_id",
        "score",
        "measured_delta",
        "flag",
        "label",
        "score__2",
        "obs_id__2",
        "score__3",
        "measured_delta__2",
        "flag__2",
        "label__2",
    ]
    assert ranked_evidence._top_level_order_keys(stmt, row_keys, FakeCatalog({})) == []
    assert ranked_evidence._top_level_order_keys(stmt, row_keys, dual_star_catalog) == [
        "score__2"
    ]
