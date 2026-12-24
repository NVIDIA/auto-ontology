# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for extract_tables_and_columns in sqlglot_extractor."""

from __future__ import annotations

from unittest.mock import MagicMock
import pandas as pd
import pytest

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
    """Without metadata, do not invent an input column named like the output."""
    result = extract_tables_and_columns(
        "SELECT SUM(b) AS total, c FROM t GROUP BY c ORDER BY ABS(total)",
        ["postgres"],
        {},
    )
    assert result.tables["t"].columns == {"b", "c"}


@pytest.mark.parametrize(
    ("sort", "expected"),
    [("a DESC", set()), ("(a)", set()), ("ABS(a)", {"a"}), ("a + 1", {"a"})],
)
def test_postgres_order_by_expression_reads_an_input_column(
    sort: str, expected: set[str]
) -> None:
    schema = MagicMock()
    schema.columns_df = pd.DataFrame([{"table_name": "t", "column_name": "a"}])
    result = extract_tables_and_columns(
        f"SELECT 1 AS a FROM public.t ORDER BY {sort}", ["postgres"], {"public": schema}
    )
    assert result.tables["public.t"].columns == expected


@pytest.mark.parametrize(
    ("inner", "expected"),
    [
        ("SELECT 1 AS a FROM u ORDER BY ABS(a) LIMIT 1", {"a"}),
        ("SELECT 1 AS a FROM missing ORDER BY ABS(a) LIMIT 1", set()),
        ("SELECT 1 AS a FROM (SELECT * FROM missing) m ORDER BY ABS(a) LIMIT 1", set()),
        ("SELECT 1 AS a FROM u ORDER BY a LIMIT 1", set()),
    ],
)
def test_bare_sort_input_can_correlate_only_past_known_sources(
    inner: str, expected: set[str]
) -> None:
    schema = MagicMock()
    schema.columns_df = pd.DataFrame(
        [("t", "a"), ("u", "c")], columns=["table_name", "column_name"]
    )
    result = extract_tables_and_columns(
        f"SELECT ({inner}) FROM public.t", ["postgres"], {"public": schema}
    )
    assert result.tables["public.t"].columns == expected


@pytest.mark.parametrize("source,expected", [("public.u", {"a"}), ("missing", set())])
def test_correlated_sort_input_through_set_operations(
    source: str, expected: set[str]
) -> None:
    schema = MagicMock()
    schema.columns_df = pd.DataFrame(
        [("t", "a"), ("u", "b")], columns=["table_name", "column_name"]
    )
    result = extract_tables_and_columns(
        f"""SELECT 1 FROM public.t WHERE EXISTS (
            ((SELECT 1 AS a FROM {source} ORDER BY ABS(a) LIMIT 1)
             UNION ALL SELECT 1 FROM public.u)
            INTERSECT SELECT 1 FROM public.u)""",
        ["postgres"],
        {"public": schema},
    )
    assert result.tables["public.t"].columns == expected


def test_schema_lookup_keeps_bare_and_qualified_uses_of_the_same_table() -> None:
    schema = MagicMock()
    schema.columns_df = pd.DataFrame([{"table_name": "t", "column_name": "a"}])
    result = extract_tables_and_columns(
        "SELECT 1 AS a FROM t WHERE EXISTS (SELECT 1 FROM public.t) ORDER BY ABS(a)",
        ["postgres"],
        {"public": schema},
    )
    assert result.tables["t"].columns == {"a"}
    assert not result.tables["public.t"].columns


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("UPDATE public.t SET a=b", {"a", "b"}),
        ("UPDATE public.t SET a=(SELECT t.b)", {"a", "b"}),
        ("DELETE FROM public.t WHERE a>0", {"a"}),
        ('WITH c AS (SELECT 1 AS d) SELECT "ID" FROM public.t CROSS JOIN c', {"id"}),
    ],
)
def test_scoped_lookup_keeps_unambiguous_inputs(sql: str, expected: set[str]) -> None:
    schema = MagicMock()
    schema.columns_df = pd.DataFrame(
        [{"table_name": "t", "column_name": c} for c in ("a", "b", "ID")]
    )
    result = extract_tables_and_columns(sql, ["postgres"], {"public": schema})
    assert result.tables["public.t"].columns == expected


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


def test_cte_keeps_a_qualified_source_with_the_same_name() -> None:
    result = extract_tables_and_columns(
        "WITH orders AS (SELECT id FROM sales.orders) SELECT id FROM orders",
        ["postgres"],
        {},
    )
    assert set(result.tables) == {"sales.orders"}
    assert result.tables["sales.orders"].columns == {"id"}


@pytest.mark.parametrize(
    ("projection", "outer_sql", "expected"),
    [
        ("customer_id AS buyer", "SELECT orders.buyer FROM orders", {"customer_id"}),
        (
            "customer_id + 1 AS buyer",
            "SELECT orders.buyer FROM orders",
            {"customer_id"},
        ),
        ("1 AS buyer", "SELECT orders.buyer FROM orders", set()),
        ("customer_id", "SELECT orders.customer_id FROM orders", {"customer_id"}),
        ("customer_id", "SELECT orders.buyer FROM orders", {"customer_id"}),
        ("buyer", "SELECT orders.buyer FROM orders", {"buyer"}),
        (
            "customer_id AS buyer",
            "SELECT orders.buyer FROM orders ORDER BY buyer",
            {"customer_id"},
        ),
        (
            "customer_id AS buyer",
            "SELECT orders.buyer FROM orders ORDER BY ABS(buyer)",
            {"customer_id"},
        ),
        ("1 AS buyer", "SELECT orders.buyer FROM orders ORDER BY 1", set()),
    ],
)
def test_cte_output_name_matching_a_catalog_column(
    projection: str, outer_sql: str, expected: set[str]
) -> None:
    schema = MagicMock()
    schema.columns_df = pd.DataFrame(
        [
            {"table_name": "orders", "column_name": "customer_id"},
            {"table_name": "orders", "column_name": "buyer"},
        ]
    )
    result = extract_tables_and_columns(
        f"WITH orders AS (SELECT {projection} FROM sales.orders) {outer_sql}",
        ["postgres"],
        {"sales": schema},
    )
    assert result.tables["sales.orders"].columns == expected


def test_join_through_a_cte_named_after_its_qualified_source() -> None:
    result = extract_tables_and_columns(
        """WITH orders AS (SELECT o.customer_id AS buyer FROM sales.orders o)
           SELECT c.id FROM orders r JOIN customers c ON r.buyer = c.id""",
        ["postgres"],
        {},
    )
    assert set(result.tables) == {"sales.orders", "customers"}
    assert result.tables["sales.orders"].columns == {"customer_id"}
    assert [
        (j.left_table, j.left_column, j.right_table, j.right_column)
        for j in result.joins
    ] == [("customers", "id", "sales.orders", "customer_id")]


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


@pytest.mark.parametrize("known_events", [False, True])
def test_wildcard_cte_columns_stay_with_their_source(known_events: bool) -> None:
    """Only the CTE's own events source can supply c.amount."""
    schema = MagicMock()
    tables = ["orders", "events"] if known_events else ["orders"]
    schema.columns_df = pd.DataFrame(
        [{"table_name": t, "column_name": c} for t in tables for c in ("id", "amount")]
    )
    result = extract_tables_and_columns(
        """WITH c AS (SELECT * FROM events e)
           SELECT c.amount FROM c JOIN orders o ON o.id = c.id""",
        ["postgres"],
        {"public": schema},
    )
    assert result.tables["orders"].columns == {"id"}
    assert result.tables["events"].columns == (
        {"id", "amount"} if known_events else set()
    )


@pytest.mark.parametrize("ref", ["amount", "c.amount", "orders.amount"])
def test_unexpanded_star_blocks_inferred_correlation_only(ref: str) -> None:
    schema = MagicMock()
    schema.columns_df = pd.DataFrame(
        [{"table_name": "orders", "column_name": c} for c in ("id", "amount")]
    )
    result = extract_tables_and_columns(
        f"""WITH c AS (SELECT * FROM missing),
            orders AS (SELECT id FROM sales.orders
                       WHERE EXISTS(SELECT 1 FROM c WHERE {ref} > 0))
            SELECT id FROM orders""",
        ["postgres"],
        {"sales": schema},
    )
    expected = {"id", "amount"} if ref == "orders.amount" else {"id"}
    assert result.tables["sales.orders"].columns == expected


@pytest.mark.parametrize("inner_projection", ["*", "*, 1 AS amount"])
def test_cte_output_names_are_scoped_to_their_definition(inner_projection: str) -> None:
    """The inner c cannot refer to a column on the outer c's source."""
    schema = MagicMock()
    schema.columns_df = pd.DataFrame(
        [{"table_name": "orders", "column_name": c} for c in ("id", "buyer", "amount")]
    )
    result = extract_tables_and_columns(
        f"""WITH c AS (SELECT id AS buyer, 1 AS amount FROM sales.orders)
           SELECT c.buyer FROM c WHERE EXISTS (
               WITH c AS (SELECT {inner_projection} FROM events)
               SELECT 1 FROM c WHERE c.amount > 0
           )""",
        ["postgres"],
        {"sales": schema},
    )
    assert result.tables["sales.orders"].columns == {"id"}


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
