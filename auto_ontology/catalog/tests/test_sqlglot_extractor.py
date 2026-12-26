# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for extract_tables_and_columns in sqlglot_extractor."""

from __future__ import annotations

from unittest.mock import MagicMock
import pandas as pd

from auto_ontology.catalog.parsers.sqlglot_extractor import (
    extract_tables_and_columns,
)
from auto_ontology.catalog.sql_parse import parse_query_single


def test_extract_tables_and_columns_count_star_retains_table() -> None:
    """Queries without named columns (e.g. COUNT(*)) must keep the source table."""
    result = extract_tables_and_columns("SELECT COUNT(*) FROM s.t", ["mysql"], {})
    assert "s.t" in result.tables
    assert result.tables["s.t"].columns == set()


def test_extract_tables_and_columns_select_literal_retains_table() -> None:
    """SELECT 1 FROM table retains the table even without column references."""
    result = extract_tables_and_columns("SELECT 1 FROM my_table", ["postgres"], {})
    assert "my_table" in result.tables
    assert result.tables["my_table"].columns == set()


def test_extract_tables_and_columns_with_column() -> None:
    """Queries referencing columns retain both the table and the columns."""
    result = extract_tables_and_columns("SELECT COUNT(col) FROM s.t", ["mysql"], {})
    assert "s.t" in result.tables
    assert result.tables["s.t"].columns == {"col"}


def test_extract_tables_and_columns_bare_columns_per_select() -> None:
    """Without schemas, a bare column belongs to the one table its own SELECT reads."""
    result = extract_tables_and_columns(
        "SELECT a FROM t WHERE b IN (SELECT c FROM u) GROUP BY a HAVING COUNT(d) > 1",
        ["postgres"],
        {},
    )
    assert result.tables["t"].columns == {"a", "b", "d"}
    assert result.tables["u"].columns == {"c"}


def test_extract_tables_and_columns_bare_columns_beside_a_visible_cte() -> None:
    """A CTE a SELECT can see but doesn't read isn't one of its tables."""
    result = extract_tables_and_columns(
        "WITH c AS (SELECT a FROM t), d AS (SELECT b FROM u) SELECT * FROM c CROSS JOIN d",
        ["postgres"],
        {},
    )
    assert result.tables["t"].columns == {"a"}
    assert result.tables["u"].columns == {"b"}


def test_extract_tables_and_columns_subquery_inside_having() -> None:
    """A subquery's own columns aren't taken for the outer HAVING's output names."""
    result = extract_tables_and_columns(
        "SELECT a FROM t GROUP BY a HAVING a IN (SELECT c FROM u)", ["postgres"], {}
    )
    assert result.tables["u"].columns == {"c"}


def test_extract_tables_and_columns_window_order_by_matching_an_output_alias() -> None:
    """An ORDER BY inside a window or WITHIN GROUP isn't a SELECT output clause."""
    window = extract_tables_and_columns(
        "SELECT ROW_NUMBER() OVER (ORDER BY a) AS a FROM t", ["postgres"], {}
    )
    assert window.tables["t"].columns == {"a"}
    within_group = extract_tables_and_columns(
        "SELECT STRING_AGG(b, ',') WITHIN GROUP (ORDER BY a) AS a FROM t",
        ["postgres"],
        {},
    )
    assert within_group.tables["t"].columns == {"a", "b"}


def test_extract_tables_and_columns_aggregate_argument_named_like_an_output() -> None:
    """``SUM(a)`` in HAVING reads the input column a, even beside ``AS a``."""
    result = extract_tables_and_columns(
        "SELECT SUM(b) AS a FROM t HAVING SUM(a) > 1", ["postgres"], {}
    )
    assert result.tables["t"].columns == {"a", "b"}


def test_extract_tables_and_columns_scalar_function_of_an_output_alias() -> None:
    """``ORDER BY ABS(total)`` reads the output alias, not a column of the table."""
    result = extract_tables_and_columns(
        "SELECT SUM(b) AS total, c FROM t GROUP BY c ORDER BY ABS(total)",
        ["postgres"],
        {},
    )
    assert result.tables["t"].columns == {"b", "c"}


def test_extract_tables_and_columns_duplicate_alias_keeps_the_tables() -> None:
    """A query sqlglot can't resolve still returns the tables it names."""
    result = extract_tables_and_columns(
        "SELECT a FROM t AS x JOIN u AS x ON TRUE", ["postgres"], {}
    )
    assert set(result.tables) == {"t", "u"}


def test_extract_tables_and_columns_cte_virtual_tables_excluded() -> None:
    """CTE aliases must not be treated as real source tables."""
    result = extract_tables_and_columns(
        "WITH cte AS (SELECT 1 AS x) SELECT * FROM cte", ["postgres"], {}
    )
    assert result.tables == {}


def test_extract_tables_and_columns_cte_with_count_star_from_real_table() -> None:
    """CTE querying a real table with COUNT(*) retains the real table."""
    result = extract_tables_and_columns(
        "WITH cte AS (SELECT COUNT(*) FROM real_tbl) SELECT * FROM cte",
        ["postgres"],
        {},
    )
    assert "real_tbl" in result.tables
    assert "cte" not in result.tables


def test_extract_tables_and_columns_ctes_reusing_an_alias_resolve_per_scope() -> None:
    """Two CTEs aliasing different tables as `t` keep their own columns."""
    result = extract_tables_and_columns(
        """WITH a AS (SELECT t.order_id, t.amount FROM orders t),
                b AS (SELECT t.customer_id, t.region FROM customers t)
           SELECT * FROM a CROSS JOIN b""",
        ["postgres"],
        {},
    )
    assert result.tables["orders"].columns == {"order_id", "amount"}
    assert result.tables["customers"].columns == {"customer_id", "region"}


def test_extract_tables_and_columns_correlated_subquery_reusing_the_outer_alias() -> (
    None
):
    """A correlated subquery reusing the outer alias resolves in its own scope."""
    result = extract_tables_and_columns(
        """SELECT o.id, c.name
           FROM orders o JOIN customers c ON o.customer_id = c.id
           WHERE NOT EXISTS (SELECT 1 FROM returns o WHERE o.order_id = 42)""",
        ["postgres"],
        {},
    )
    assert result.tables["orders"].columns == {"id", "customer_id"}
    assert result.tables["customers"].columns == {"name", "id"}
    assert result.tables["returns"].columns == {"order_id"}
    assert [
        (j.left_table, j.left_column, j.right_table, j.right_column)
        for j in result.joins
    ] == [("customers", "id", "orders", "customer_id")]


def test_extract_tables_and_columns_derived_alias_shadowing_the_outer_alias() -> None:
    """A derived table reusing the outer alias resolves in its own scope.

    The ``d`` inside the EXISTS subquery is the derived table, not the outer
    ``orders d``: the join must pair ``customers.id`` with the derived
    column's real source, ``returns.customer_id``.
    """
    result = extract_tables_and_columns(
        """SELECT d.id
           FROM orders d
           WHERE EXISTS (
             SELECT 1
             FROM (SELECT d.customer_id FROM returns d) d
             JOIN customers c ON d.customer_id = c.id
           )""",
        ["postgres"],
        {},
    )
    assert result.tables["orders"].columns == {"id"}
    assert result.tables["returns"].columns == {"customer_id"}
    assert result.tables["customers"].columns == {"id"}
    assert [
        (j.left_table, j.left_column, j.right_table, j.right_column)
        for j in result.joins
    ] == [("customers", "id", "returns", "customer_id")]


def test_extract_tables_and_columns_cte_alias_shadowing_the_outer_alias() -> None:
    """A CTE reference reusing the outer alias resolves in its own scope.

    The ``o`` inside the EXISTS subquery is the CTE, not the outer
    ``orders o``: the join must pair ``customers.id`` with the CTE
    column's real source, ``returns.customer_id``.
    """
    result = extract_tables_and_columns(
        """WITH cte AS (SELECT r.customer_id FROM returns r)
           SELECT o.id
           FROM orders o
           WHERE EXISTS (
             SELECT 1 FROM cte o JOIN customers c ON o.customer_id = c.id
           )""",
        ["postgres"],
        {},
    )
    assert result.tables["orders"].columns == {"id"}
    assert result.tables["returns"].columns == {"customer_id"}
    assert result.tables["customers"].columns == {"id"}
    assert [
        (j.left_table, j.left_column, j.right_table, j.right_column)
        for j in result.joins
    ] == [("customers", "id", "returns", "customer_id")]


def test_extract_tables_and_columns_cte_qualified_column_uses_schema_lookup() -> None:
    """A column qualified by a CTE name is still attributed through all_schemas.

    ``events`` is not in the catalog, so ``c.amount`` cannot be resolved by
    qualify.  With a non-empty ``all_schemas`` it falls to the schema-assisted
    lookup, which finds ``amount`` on the one catalogued table the query reads.
    Per-scope alias resolution must not drop that path.
    """
    schema = MagicMock()
    schema.columns_df = pd.DataFrame(
        [
            {"table_name": "orders", "column_name": "id"},
            {"table_name": "orders", "column_name": "amount"},
        ]
    )
    result = extract_tables_and_columns(
        """WITH c AS (SELECT * FROM events e)
           SELECT c.amount FROM c JOIN orders o ON o.id = c.id""",
        ["postgres"],
        {"public": schema},
    )
    assert result.tables["orders"].columns == {"id", "amount"}


def test_extract_tables_and_columns_nested_derived_alias_shadowing_the_outer_alias() -> (
    None
):
    """A nested derived table reusing the outer alias is not the outer table.

    ``t`` inside the derived table ``x`` is ``(SELECT customer_id FROM
    returns) t``, not the outer ``customers t``.  The derived column ``x.v``
    must not be traced back to ``customers``, and no join is paired.
    """
    result = extract_tables_and_columns(
        """SELECT 1
           FROM customers t
           JOIN (SELECT t.customer_id AS v
                 FROM (SELECT customer_id FROM returns) t) x ON t.id = x.v""",
        ["postgres"],
        {},
    )
    assert result.tables["customers"].columns == {"id"}
    assert result.tables["returns"].columns == {"customer_id"}
    assert result.joins == []


def test_extract_tables_and_columns_union_branch_derived_alias_shadowing_another() -> (
    None
):
    """A union branch whose alias is a derived table is not paired with a real table.

    The right branch reads ``d.customer_id`` from the derived table
    ``(SELECT customer_id FROM returns) d``; the left branch's ``d`` is the real
    ``orders d``.  The flat alias map must not turn the right ``d`` into ``orders``.
    """
    result = extract_tables_and_columns(
        """SELECT d.id FROM orders d
           UNION ALL
           SELECT d.customer_id FROM (SELECT customer_id FROM returns) d""",
        ["postgres"],
        {},
    )
    assert result.tables["orders"].columns == {"id"}
    assert result.tables["returns"].columns == {"customer_id"}
    assert result.unions == []


def test_parse_query_single_succeeds_for_count_star() -> None:
    """parse_query_single returns a Query object for COUNT(*) over a catalogued table."""
    schema = MagicMock()
    schema.columns_df = pd.DataFrame([{"table_name": "customers", "column_name": "id"}])
    schema.table_exists.return_value = True
    schema.get_columns_names.return_value = ["id"]
    schema.get_table_node.return_value = MagicMock(id="node-customers")
    schema.is_column_in_table.return_value = True
    schema.get_column_node.return_value = MagicMock(id="node-id")
    schemas = {"mydb": schema}

    query_obj = parse_query_single(
        sql="SELECT COUNT(*) AS n FROM mydb.customers",
        schemas=schemas,
        dialects=["mysql"],
    )
    assert query_obj is not None
    assert query_obj.get_tables_ids() == ["node-customers"]
    assert query_obj.get_column_ids() == []


def test_schema_matches_keep_the_original_catalog_key() -> None:
    schemas = {
        name: MagicMock(columns_df=pd.DataFrame()) for name in ("Sales", "sales")
    }
    for name in schemas:
        result = extract_tables_and_columns(
            f"SELECT 1 FROM [{name}].[orders]", ["fabric"], schemas
        )
        assert result.tables[f"{name}.orders"].schema_name == name
    result = extract_tables_and_columns(
        "SELECT 1 FROM sales.orders", ["fabric"], {"Sales": schemas["Sales"]}
    )
    assert result.tables["Sales.orders"].schema_name == "Sales"


def _orders_schemas(*names: str) -> dict:
    schemas = {}
    for name in names:
        schema = MagicMock()
        schema.columns_df = pd.DataFrame(
            [{"table_name": "orders", "column_name": "id"}]
        )
        schema.table_exists.return_value = True
        schema.get_columns_names.return_value = ["id"]
        schema.get_table_node.return_value = MagicMock(id=f"{name}-orders")
        schema.is_column_in_table.return_value = True
        schema.get_column_node.return_value = MagicMock(id=f"{name}-id", label="Column")
        schemas[name] = schema
    return schemas


def test_equivalent_schema_spellings_share_the_catalog_owner() -> None:
    schemas = _orders_schemas("audit", "sales")
    sql = "SELECT a.id, b.id FROM [Sales].[orders] a CROSS JOIN [SALES].[orders] b"
    result = extract_tables_and_columns(sql, ["fabric"], schemas)
    assert set(result.tables) == {"sales.orders"}
    assert result.tables["sales.orders"].schema_name == "sales"
    query = parse_query_single(sql=sql, schemas=schemas, dialects=["fabric"])
    assert query.get_tables_ids() == ["sales-orders"]


def test_case_distinct_schema_lineage_keeps_tables_columns_and_joins() -> None:
    schemas = _orders_schemas("Sales", "sales")
    sql = "SELECT a.id, b.id FROM [Sales].[orders] a JOIN [sales].[orders] b ON a.id = b.id"
    result = extract_tables_and_columns(sql, ["fabric"], schemas)
    assert set(result.tables) == {"Sales.orders", "sales.orders"}
    assert all(match.columns == {"id"} for match in result.tables.values())
    assert len(result.joins) == 1
    assert {result.joins[0].left_table, result.joins[0].right_table} == set(
        result.tables
    )
    query = parse_query_single(sql=sql, schemas=schemas, dialects=["fabric"])
    assert set(query.get_tables_ids()) == {"Sales-orders", "sales-orders"}
    assert set(query.get_column_ids()) == {"Sales-id", "sales-id"}
    assert query.join_count == 1


def test_ambiguous_qualified_schema_does_not_fall_back_to_an_arbitrary_owner() -> None:
    schemas = _orders_schemas("Sales", "sales")
    sql = "SELECT a.id FROM [SALES].[orders] a"
    result = extract_tables_and_columns(sql, ["fabric"], schemas)
    assert result.tables["SALES.orders"].schema_name is None
    assert parse_query_single(sql=sql, schemas=schemas, dialects=["fabric"]) is None
    for schema in schemas.values():
        schema.get_table_node.assert_not_called()


def test_case_distinct_columns_and_tables_keep_exact_identity() -> None:
    """Quoted identity survives extraction; unquoted folds per dialect.

    Lowercasing handed a quoted ``"Warehouse"`` read to the ``warehouse``
    sibling column, and a join between ``"Stock"`` and ``stock`` to one
    merged table with no join pair.
    """
    result = extract_tables_and_columns(
        'SELECT s."Warehouse", t.ticker FROM shop."Stock" s '
        'JOIN shop.stock t ON s."Id" = t.id',
        ["postgres"],
        {},
    )
    assert result.tables["shop.Stock"].columns == {"Warehouse", "Id"}
    assert result.tables["shop.stock"].columns == {"ticker", "id"}
    assert len(result.joins) == 1
    join = result.joins[0]
    assert (join.left_table, join.left_column) == ("shop.Stock", "Id")
    assert (join.right_table, join.right_column) == ("shop.stock", "id")
    # Unquoted mixed case folds the PostgreSQL way, table and column alike.
    folded = extract_tables_and_columns(
        "SELECT Ticker FROM shop.Stock", ["postgres"], {}
    )
    assert folded.tables["shop.stock"].columns == {"ticker"}


def test_case_insensitive_dialects_keep_mixed_case_columns_and_joins() -> None:
    """qualify() lowercases case-insensitive dialects; maps must agree.

    Normalizing with the gate's keep-spelling rule left pre-qualify maps
    in written case while qualify lowercased the AST, so every exact
    lookup missed and mixed-case tables came back with no columns.
    """
    result = extract_tables_and_columns(
        "SELECT s.Ticker FROM dbo.Stock S JOIN dbo.Orders o ON S.Id = o.Id",
        ["tsql"],
        {},
    )
    assert result.tables["dbo.stock"].columns == {"ticker", "id"}
    assert result.tables["dbo.orders"].columns == {"id"}
    assert len(result.joins) == 1
    cte = extract_tables_and_columns(
        "WITH Recent AS (SELECT Id FROM dbo.Stock) "
        "SELECT r.Id FROM Recent r JOIN dbo.Orders o ON r.Id = o.Id",
        ["duckdb"],
        {},
    )
    assert set(cte.tables) == {"dbo.stock", "dbo.orders"}
    assert len(cte.joins) == 1


def test_star_expansion_keeps_case_distinct_sibling_columns_apart() -> None:
    """The qualify schema dict must not fold catalog keys together."""
    schema = MagicMock()
    schema.columns_df = pd.DataFrame(
        [
            {"table_name": "stock", "column_name": "ticker"},
            {"table_name": "stock", "column_name": "id"},
            {"table_name": "Stock", "column_name": "Warehouse"},
            {"table_name": "Stock", "column_name": "Id"},
        ]
    )
    schema.table_exists.return_value = True
    lower = extract_tables_and_columns(
        "SELECT * FROM shop.stock", ["postgres"], {"shop": schema}
    )
    assert lower.tables["shop.stock"].columns == {"ticker", "id"}
    quoted = extract_tables_and_columns(
        'SELECT * FROM shop."Stock"', ["postgres"], {"shop": schema}
    )
    assert quoted.tables["shop.Stock"].columns == {"Warehouse", "Id"}


def test_using_join_between_unaliased_case_distinct_tables() -> None:
    """qualify() rejects the alias collision halfway; fallback stays exact."""
    result = extract_tables_and_columns(
        'SELECT "Stock"."Warehouse", stock.ticker '
        'FROM shop."Stock" JOIN shop.stock USING (id)',
        ["postgres"],
        {},
    )
    assert len(result.joins) == 1
    assert {result.joins[0].left_table, result.joins[0].right_table} == {
        "shop.Stock",
        "shop.stock",
    }


def test_snowflake_star_expansion_unique_fold() -> None:
    schema = MagicMock()
    schema.columns_df = pd.DataFrame(
        [
            {"table_name": "Stock", "column_name": "Warehouse"},
            {"table_name": "Stock", "column_name": "Id"},
        ]
    )
    schema.table_exists.return_value = True
    result = extract_tables_and_columns(
        "SELECT * FROM shop.Stock", ["snowflake"], {"shop": schema}
    )
    assert result.tables["shop.STOCK"].columns == {"Warehouse", "Id"}


def test_duckdb_using_join_matches_mixed_case_catalog_columns() -> None:
    """Case-insensitive qualification must match unquoted identifiers.

    The catalog holds ``left_table.Id``; the query's unquoted ``id`` is
    the same column on DuckDB. Exact schema keys made qualify() fail in
    USING expansion, and the fallback statement has no Column node for
    ``*`` or the USING name, so both tables recorded no columns.
    """
    schema = MagicMock()
    schema.columns_df = pd.DataFrame(
        [
            {"table_name": "left_table", "column_name": "Id"},
            {"table_name": "left_table", "column_name": "Name"},
            {"table_name": "right_table", "column_name": "id"},
            {"table_name": "right_table", "column_name": "value"},
        ]
    )
    schema.table_exists.return_value = True
    result = extract_tables_and_columns(
        "SELECT * FROM left_table JOIN right_table USING (id)",
        ["duckdb"],
        {"main": schema},
    )
    assert result.tables["left_table"].columns == {"id", "name"}
    assert result.tables["right_table"].columns == {"id", "value"}
    assert len(result.joins) == 1

    # Case-distinct sibling columns in one table keep their exact keys:
    # folding must not merge ``Id`` into ``id`` when both are catalogued.
    schema.columns_df = pd.DataFrame(
        [
            {"table_name": "left_table", "column_name": "Id"},
            {"table_name": "left_table", "column_name": "id"},
            {"table_name": "right_table", "column_name": "id"},
        ]
    )
    siblings = extract_tables_and_columns(
        "SELECT * FROM left_table JOIN right_table USING (id)",
        ["duckdb"],
        {"main": schema},
    )
    assert siblings.tables["left_table"].columns == {"Id", "id"}
    assert siblings.tables["right_table"].columns == {"id"}
