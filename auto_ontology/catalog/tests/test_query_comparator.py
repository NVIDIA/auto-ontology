# SPDX-FileCopyrightText: Copyright (c) 2026 Hirukadeven07
# SPDX-License-Identifier: Apache-2.0

"""Structural SQL equivalence used to deduplicate query history.

A false "equal" folds one query's text and counters into a different query, so
anything SQL reads by position must survive normalisation.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from auto_ontology.catalog import sql_parse
from auto_ontology.catalog.constants import Labels
from auto_ontology.catalog.parsers.query_comparator import compare_queries


@pytest.mark.parametrize(
    ("sql1", "sql2"),
    [
        pytest.param(
            "SELECT a, b FROM t ORDER BY 1",
            "SELECT a, b FROM t ORDER BY 2",
            id="order-by-ordinal-value",
        ),
        pytest.param(
            "SELECT a, b FROM t ORDER BY 1",
            "SELECT b, a FROM t ORDER BY 1",
            id="order-by-ordinal-target",
        ),
        pytest.param(
            "SELECT a, b, COUNT(*) FROM t GROUP BY 1, 2",
            "SELECT a, b, COUNT(*) FROM t GROUP BY 1, 3",
            id="group-by-ordinal-value",
        ),
        pytest.param(
            "SELECT a, b FROM t UNION SELECT c, d FROM u",
            "SELECT a, b FROM t UNION SELECT d, c FROM u",
            id="union-column-pairing",
        ),
        pytest.param(
            "(SELECT a, b FROM t) UNION ALL (SELECT c, d FROM u)",
            "(SELECT a, b FROM t) UNION ALL (SELECT d, c FROM u)",
            id="parenthesised-union-column-pairing",
        ),
        pytest.param(
            "SELECT a, b FROM t UNION SELECT c, d FROM u ORDER BY 1",
            "SELECT a, b FROM t UNION SELECT c, d FROM u ORDER BY 2",
            id="union-order-by-ordinal",
        ),
        pytest.param(
            "SELECT a, b FROM t EXCEPT SELECT c, d FROM u",
            "SELECT a, b FROM t EXCEPT SELECT d, c FROM u",
            id="except-column-pairing",
        ),
        pytest.param(
            "INSERT INTO t (x, y) SELECT a, b FROM s",
            "INSERT INTO t (x, y) SELECT b, a FROM s",
            id="insert-select-targets",
        ),
        pytest.param(
            "CREATE TABLE z AS SELECT a, b FROM t",
            "CREATE TABLE z AS SELECT b, a FROM t",
            id="create-table-as-layout",
        ),
        pytest.param(
            "WITH w(p, q) AS (SELECT a, b FROM t) SELECT p FROM w",
            "WITH w(p, q) AS (SELECT b, a FROM t) SELECT p FROM w",
            id="cte-column-list",
        ),
        pytest.param(
            "SELECT x FROM (SELECT a, b FROM t) AS s(x, y)",
            "SELECT x FROM (SELECT b, a FROM t) AS s(x, y)",
            id="derived-table-column-list",
        ),
        pytest.param(
            "SELECT * FROM t WHERE (a, b) IN (SELECT a, b FROM u)",
            "SELECT * FROM t WHERE (a, b) IN (SELECT b, a FROM u)",
            id="in-tuple-subquery",
        ),
        pytest.param(
            "INSERT INTO t SELECT * FROM (SELECT a, b FROM s) AS x",
            "INSERT INTO t SELECT * FROM (SELECT b, a FROM s) AS x",
            id="order-leaks-through-outer-star",
        ),
    ],
)
def test_positional_differences_are_kept(sql1: str, sql2: str) -> None:
    assert compare_queries(sql1, sql2, ignore_literals=True) is False


@pytest.mark.parametrize(
    ("sql1", "sql2"),
    [
        pytest.param(
            "SELECT id, name FROM users WHERE created > '2024-01-01'",
            "SELECT name, id FROM users WHERE created > '2025-06-15'",
            id="top-level-reorder-and-literals",
        ),
        pytest.param(
            "SELECT a, b FROM t LIMIT 10",
            "SELECT b, a FROM t LIMIT 20",
            id="limit-value",
        ),
        pytest.param(
            "SELECT s.a FROM (SELECT a, b FROM t) AS s",
            "SELECT s.a FROM (SELECT b, a FROM t) AS s",
            id="derived-table-without-column-list",
        ),
        pytest.param(
            "WITH w AS (SELECT a, b FROM t) SELECT a FROM w",
            "WITH w AS (SELECT b, a FROM t) SELECT a FROM w",
            id="cte-without-column-list",
        ),
        pytest.param(
            "SELECT a FROM t WHERE EXISTS (SELECT x, y FROM u WHERE u.k = t.k)",
            "SELECT a FROM t WHERE EXISTS (SELECT y, x FROM u WHERE u.k = t.k)",
            id="exists-subquery",
        ),
        pytest.param(
            "SELECT a, b FROM t ORDER BY a",
            "SELECT b, a FROM t ORDER BY a",
            id="order-by-name",
        ),
    ],
)
def test_equivalent_queries_still_match(sql1: str, sql2: str) -> None:
    assert compare_queries(sql1, sql2, ignore_literals=True) is True


def test_unparseable_sql_is_not_equal() -> None:
    assert compare_queries("SELECT FROM WHERE (", "SELECT a FROM t") is False


def _single_table_schemas() -> dict[str, MagicMock]:
    """A catalog with one table ``mydb.t`` holding columns ``a``, ``b``, ``c``."""
    schema = MagicMock()
    schema.columns_df = pd.DataFrame(
        [{"table_name": "t", "column_name": c} for c in ("a", "b", "c")]
    )
    schema.table_exists.return_value = True
    schema.get_columns_names.return_value = ["a", "b", "c"]
    schema.get_table_node.return_value = MagicMock(id="node-t", label=Labels.TABLE)
    schema.is_column_in_table.return_value = True
    schema.get_column_node.side_effect = lambda *args, **_: MagicMock(
        id=f"node-{args[-1]}", label=Labels.COLUMN
    )
    return {"mydb": schema}


@pytest.mark.parametrize(
    ("sql1", "sql2", "stored"),
    [
        pytest.param(
            "SELECT a, b FROM mydb.t ORDER BY 1",
            "SELECT a, b FROM mydb.t ORDER BY 2",
            2,
            id="ordinal-variants-stay-apart",
        ),
        pytest.param(
            "SELECT a, b FROM mydb.t WHERE c > 1",
            "SELECT b, a FROM mydb.t WHERE c > 7",
            1,
            id="equivalent-queries-merge",
        ),
    ],
)
def test_query_history_dedup(sql1: str, sql2: str, stored: int) -> None:
    """Two history rows are stored apart unless they are truly the same query."""
    rows = pd.DataFrame(
        [
            {"query_text": sql, "end_time": pd.Timestamp("2026-11-01"), "count": 1}
            for sql in (sql1, sql2)
        ]
    )
    parsed: dict = {}
    with patch.object(sql_parse, "get_sql_by_full_query", return_value=None):
        failed = sql_parse.parse_queries_df(
            ["postgres"],
            parsed,
            rows,
            _single_table_schemas(),
            sqls_tbls_df=pd.DataFrame(),
        )
    assert failed == []
    assert len(parsed) == stored
