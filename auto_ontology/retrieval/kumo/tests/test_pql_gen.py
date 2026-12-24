# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest
from types import SimpleNamespace

from auto_ontology.retrieval.text_to_sql import chat_sql
from auto_ontology.retrieval.kumo import pql_gen
from auto_ontology.retrieval.kumo.pql_gen import (
    _NeighbourhoodMemo,
    _is_context_capacity_error,
    _is_context_size_limit_error,
    _is_transient_exec_error,
    _predict_resilient,
    _resolve_indices,
    _retry_at_full_neighbourhood,
    _strip_unasked_generic_entity_filter,
    canonicalize_pql_identifiers,
    extract_pql,
    parse_entity,
)
from auto_ontology.retrieval.text_to_sql.react.prompts import custom_prompts_section
from auto_ontology.retrieval.text_to_sql.react import run_sql

# The SDK's client-side per-table row cap (kumorfm.rfm.payload.validate_payload_table_rows).
_ROW_LIMIT_ERROR = (
    "Request batch 0 table 'context.related_tables.GPU_ALLOCATIONS' contains "
    "32,000 rows, exceeding the 10,000-row limit"
)


class _Connector:
    def __init__(self) -> None:
        self.sql = ""

    def execute(self, sql: str) -> pd.DataFrame:
        self.sql = sql
        return pd.DataFrame({"JOB_ID": ["job-1"]})


class _UnexpectedConnector:
    def execute(self, _sql: str) -> pd.DataFrame:
        raise AssertionError("source database should not be queried")


def test_entity_sql_keeps_non_tsql_execution_when_parser_has_no_statement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = _Connector()
    connector.dialect = "postgres"
    monkeypatch.setattr(
        run_sql,
        "check_read_query",
        lambda *_: SimpleNamespace(problems=[], statement=None),
    )
    monkeypatch.setattr(
        chat_sql,
        "execute_chat_sql",
        lambda *_args, **_kwargs: pd.DataFrame({"JOB_ID": ["job-1"]}),
    )

    result = pql_gen._run_entity_sql(connector, "SELECT job_id FROM jobs")

    assert result["JOB_ID"].tolist() == ["job-1"]


def test_extract_pql_ignores_predict_in_explanatory_prose() -> None:
    response = """We need to predict the outcome from the available data.
PREDICT jobs.status FOR EACH jobs.job_id
This query scores every job.
"""

    assert extract_pql(response) == "PREDICT jobs.status FOR EACH jobs.job_id"


def test_extract_pql_rejects_response_without_statement() -> None:
    assert extract_pql("We should predict the likely outcome.") == ""


def test_extract_pql_preserves_fenced_statement() -> None:
    response = """```pql
PREDICT events.status
FOR EACH jobs.job_id
```"""

    assert extract_pql(response) == ("PREDICT events.status\nFOR EACH jobs.job_id")


def test_canonicalize_pql_identifiers_uses_graph_casing() -> None:
    graph_ddl = (
        "JOBS(JOB_ID primary_key, PRIORITY_TIER categorical)  -- PRIMARY KEY (JOB_ID)"
    )

    assert (
        canonicalize_pql_identifiers(
            "PREDICT jobs.priority_tier FOR EACH jobs.job_id",
            graph_ddl,
        )
        == "PREDICT JOBS.PRIORITY_TIER FOR EACH JOBS.JOB_ID"
    )


def test_resolve_indices_queries_canonical_snowflake_identifier() -> None:
    connector = _Connector()
    graph_ddl = (
        "JOBS(JOB_ID primary_key, PRIORITY_TIER categorical)  -- PRIMARY KEY (JOB_ID)"
    )
    pql = canonicalize_pql_identifiers(
        "PREDICT jobs.priority_tier FOR EACH jobs.job_id",
        graph_ddl,
    )

    assert _resolve_indices(
        pql,
        None,
        connector,
        10,
        {"JOBS": '"GPU_FLEET"."JOBS"'},
    ) == (["job-1"], 1)
    assert connector.sql == (
        'SELECT DISTINCT "JOB_ID" FROM "GPU_FLEET"."JOBS" '
        'WHERE "JOB_ID" IS NOT NULL LIMIT 10'
    )


def test_resolve_indices_uses_ids_loaded_into_graph() -> None:
    assert _resolve_indices(
        "PREDICT JOBS.PRIORITY_TIER FOR EACH JOBS.JOB_ID",
        None,
        _UnexpectedConnector(),
        2,
        available_entity_ids={
            "jobs": ["job-in-graph-1", "job-in-graph-2", "job-in-graph-3"]
        },
    ) == (["job-in-graph-1", "job-in-graph-2"], 3)


class _ReadOnlyConnector:
    """Records how the entity SQL was run, like a connector that can refuse writes."""

    dialect = "postgres"
    supports_read_only = True
    supports_statement_timeout = True

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def execute(self, sql: str, **kwargs: object) -> pd.DataFrame:
        self.calls.append((sql, kwargs))
        return pd.DataFrame({"order_id": [1]})


class _SqlServerReadOnlyConnector(_ReadOnlyConnector):
    dialect = "tsql"
    requires_bound_catalog = True

    def __init__(self, bound_catalog: str | None = "Shop") -> None:
        super().__init__()
        self.bound_catalog = bound_catalog


class _FabricTsqlFallbackReadOnlyConnector(_ReadOnlyConnector):
    dialect = "tsql"


@pytest.mark.parametrize(
    "entity_sql",
    [
        "WITH u AS (UPDATE orders SET status = 'x' WHERE order_id = 1 "
        "RETURNING order_id) SELECT order_id FROM u",
        "SELECT order_id INTO stolen FROM orders",
        "SELECT order_id FROM orders FOR UPDATE",
        "SELECT order_id FROM orders WHERE nextval('s') > 0",
        "SELECT order_id FROM orders; DELETE FROM orders",
        "DELETE FROM orders RETURNING order_id",
    ],
)
def test_resolve_indices_refuses_entity_sql_that_writes(entity_sql: str) -> None:
    connector = _ReadOnlyConnector()

    with pytest.raises(ValueError, match="Entity-selection SQL was not run"):
        _resolve_indices(
            "PREDICT orders.status FOR EACH orders.order_id",
            entity_sql,
            connector,
            10,
        )

    assert connector.calls == []


def test_resolve_indices_runs_entity_sql_read_only_and_capped() -> None:
    connector = _ReadOnlyConnector()

    assert _resolve_indices(
        "PREDICT orders.status FOR EACH orders.order_id",
        "SELECT order_id FROM orders WHERE status = 'pending'",
        connector,
        10,
    ) == ([1], 1)
    [(_sql, kwargs)] = connector.calls
    assert kwargs["read_only"] is True
    assert kwargs["timeout_s"] > 0


@pytest.mark.parametrize(
    "sql,table,column",
    [
        (
            "SELECT o.shape.STBuffer(1).ToString() FROM dbo.regions AS o",
            "regions",
            "shape",
        ),
        (
            "SELECT o.payload.value('(/r/@id)[1]', 'int') FROM dbo.orders AS o",
            "orders",
            "payload",
        ),
    ],
)
def test_sql_server_entity_methods_require_verified_base_columns(
    monkeypatch: pytest.MonkeyPatch,
    sql: str,
    table: str,
    column: str,
) -> None:
    from auto_ontology.retrieval.text_to_sql.react import run_sql
    from auto_ontology.retrieval.text_to_sql.tests.react_fakes import FakeCatalog

    connector = _SqlServerReadOnlyConnector()
    with pytest.raises(ValueError, match="Entity-selection SQL was not run"):
        pql_gen._run_entity_sql(connector, sql)
    assert connector.calls == []

    connector.database_name = "Shop"
    monkeypatch.setattr(run_sql, "catalog_for", lambda *_: FakeCatalog({table: ["id"]}))
    with pytest.raises(ValueError, match="Entity-selection SQL was not run"):
        pql_gen._run_entity_sql(connector, sql)
    assert connector.calls == []

    monkeypatch.setattr(
        run_sql, "catalog_for", lambda *_: FakeCatalog({table: [column]})
    )
    pql_gen._run_entity_sql(connector, sql)
    assert len(connector.calls) == 1


@pytest.mark.parametrize(
    ("entity_sql", "table_names"),
    [
        ("SELECT order_id FROM orders", None),
        ("SELECT order_id FROM Shop.dbo.orders", None),
        ("SELECT order_id FROM shop.dbo.orders", None),
        ("SELECT order_id FROM orders", {"orders": "[dbo].[orders]"}),
        (
            "WITH c(payload) AS (SELECT 1) "
            "SELECT c.payload.value('(/r/@id)[1]', 'int') FROM c",
            None,
        ),
        (
            "SELECT d.payload.value('(/r/@id)[1]', 'int') "
            "FROM (SELECT 1) AS d(payload)",
            None,
        ),
        (
            "SELECT a.payload.value('(/r/@id)[1]', 'int') FROM dbo.orders AS o "
            "CROSS APPLY (SELECT 1 AS payload) AS a",
            None,
        ),
        (
            "SELECT a.payload.value('(/r/@id)[1]', 'int') FROM dbo.orders AS o "
            "OUTER APPLY (SELECT 1 AS payload) AS a",
            None,
        ),
        (
            "SELECT a.z.value('(/r/@id)[1]', 'int') FROM dbo.orders AS o "
            "CROSS APPLY (SELECT 1 AS payload) AS a(z)",
            None,
        ),
        (
            "SELECT a.payload.value('(/r/@id)[1]', 'int') FROM (SELECT 1 AS x) AS t "
            "CROSS APPLY (SELECT * FROM (SELECT 1 AS payload) AS inner_t) AS a",
            None,
        ),
    ],
)
def test_sql_server_entity_sql_allows_local_and_bound_catalogs(
    entity_sql: str, table_names: dict[str, str] | None
) -> None:
    connector = _SqlServerReadOnlyConnector()

    assert _resolve_indices(
        "PREDICT orders.status FOR EACH orders.order_id",
        entity_sql,
        connector,
        10,
        table_names=table_names,
    ) == ([1], 1)
    assert len(connector.calls) == 1


@pytest.mark.parametrize(
    ("entity_sql", "table_names"),
    [
        ("SELECT order_id FROM Other.dbo.orders", None),
        ("SELECT OtherDb.dbo.fn_x(1) FROM (SELECT 1 AS dbo) AS otherdb", None),
        ("SELECT OtherDb.dbo.fn_x(1) FROM (SELECT 1 AS Dbo) AS OtherDb", None),
        ("SELECT LinkedServer.Shop.dbo.fn_x(1) FROM dbo.orders AS o", None),
        ("SELECT order_id FROM LinkedServer.Shop.dbo.orders", None),
        ("SELECT order_id FROM orders", {"orders": "[Other].[dbo].[orders]"}),
        (
            "SELECT Other.dbo.fn_x(1) FROM dbo.orders AS o "
            "WHERE EXISTS (SELECT 1 FROM dbo.orders AS Other)",
            None,
        ),
        ("SELECT Other.dbo.fn_x(1) FROM dbo.orders AS Other", None),
        (
            "SELECT (SELECT OtherDb.dbo.fn_x(1)) "
            "UNION ALL "
            "SELECT (SELECT OtherDb.dbo.fn_x(1)) FROM (SELECT 1 AS dbo) AS OtherDb",
            None,
        ),
        ("WITH c(a) AS (SELECT 1 AS dbo) SELECT c.dbo.fn_x(1) FROM c", None),
        (
            "SELECT a.dbo.fn_x(1) FROM dbo.orders AS o "
            "CROSS APPLY (SELECT 1 AS payload) AS a",
            None,
        ),
        (
            "SELECT a.dbo.fn_x(1) FROM dbo.orders AS o "
            "OUTER APPLY (SELECT 1 AS payload) AS a",
            None,
        ),
        (
            "SELECT a.payload.fn_x(1) FROM dbo.orders AS o "
            "OUTER APPLY (SELECT 1 AS payload) AS a(z)",
            None,
        ),
        (
            "SELECT a.v FROM (SELECT 1 AS x) AS t "
            "CROSS APPLY (SELECT OtherDb.dbo.fn_x(1) AS v) AS a "
            "CROSS APPLY (SELECT 1 AS dbo) AS OtherDb",
            None,
        ),
        (
            "SELECT OtherDb.dbo.STLeak() FROM dbo.orders AS o "
            "CROSS APPLY (SELECT * FROM dbo.orders) AS OtherDb",
            None,
        ),
        (
            "SELECT OtherDb.dbo.value('(/r/@id)[1]', 'int') FROM dbo.orders AS o "
            "CROSS APPLY (SELECT * FROM dbo.orders) AS OtherDb",
            None,
        ),
        ("SELECT OtherDb.dbo.STLeak() FROM dbo.orders AS OtherDb", None),
    ],
)
def test_sql_server_entity_sql_rejects_foreign_catalogs_before_execution(
    entity_sql: str, table_names: dict[str, str] | None
) -> None:
    connector = _SqlServerReadOnlyConnector()

    with pytest.raises(ValueError, match="Entity-selection SQL was not run"):
        _resolve_indices(
            "PREDICT orders.status FOR EACH orders.order_id",
            entity_sql,
            connector,
            10,
            table_names=table_names,
        )

    assert connector.calls == []


def test_sql_server_entity_sql_requires_a_verified_catalog_binding() -> None:
    connector = _SqlServerReadOnlyConnector(bound_catalog=None)

    with pytest.raises(
        ValueError, match="Could not verify the SQL Server database binding"
    ):
        _resolve_indices(
            "PREDICT orders.status FOR EACH orders.order_id",
            "SELECT order_id FROM orders",
            connector,
            10,
        )

    assert connector.calls == []


def test_fabric_tsql_fallback_entity_sql_is_not_blocked_without_bound_catalog() -> None:
    connector = _FabricTsqlFallbackReadOnlyConnector()

    assert _resolve_indices(
        "PREDICT orders.status FOR EACH orders.order_id",
        "SELECT order_id FROM orders",
        connector,
        10,
    ) == ([1], 1)
    assert len(connector.calls) == 1


@pytest.mark.parametrize(
    ("function_name", "entity_sql"),
    [
        ("OPENQUERY", "SELECT order_id FROM openquery()"),
        ("OPENROWSET", "SELECT order_id FROM OPENROWSET()"),
        ("OPENDATASOURCE", "SELECT order_id FROM OPENDATASOURCE().sales.orders"),
    ],
)
def test_sql_server_entity_sql_rejects_pass_through_functions(
    function_name: str, entity_sql: str
) -> None:
    connector = _SqlServerReadOnlyConnector()

    with pytest.raises(
        ValueError,
        match=f"SQL Server pass-through function {function_name}",
    ):
        _resolve_indices(
            "PREDICT orders.status FOR EACH orders.order_id",
            entity_sql,
            connector,
            10,
        )

    assert connector.calls == []


def test_row_limit_rejection_is_a_context_capacity_error() -> None:
    """It must reach the neighbourhood backoff, not escape into the PQL regenerate loop."""
    assert _is_context_capacity_error(_ROW_LIMIT_ERROR)


def test_row_limit_rejection_steps_down_instead_of_retrying_at_full() -> None:
    """It is deterministic — the same neighbourhood rebuilds the same oversize table every time."""
    assert _is_context_size_limit_error(_ROW_LIMIT_ERROR)
    assert not _retry_at_full_neighbourhood(_ROW_LIMIT_ERROR)


def test_unrelated_errors_are_not_classified_as_row_limit() -> None:
    assert not _is_context_size_limit_error("Failed to parse query")
    assert not _is_context_capacity_error("Failed to parse query")


_NIM_500_ERROR = (
    "An unexpected exception occurred. Please create an issue at "
    "'https://github.com/kumo-ai/kumo-rfm'. Unexpected server error."
)


def test_nim_internal_error_is_classified_as_infra_not_a_bad_query() -> None:
    """A bare HTTP 500 from the NIM must stop the repair loop, not trigger 5 rewrites."""
    assert _is_transient_exec_error(_NIM_500_ERROR)
    # It must NOT look like a capacity problem, or it would walk the neighbourhood ladder.
    assert not _is_context_capacity_error(_NIM_500_ERROR)


def test_neighbourhood_memo_skips_rungs_already_proven_too_big() -> None:
    calls: list[list[int] | None] = []

    def _fail_until_smallest(num_neighbors: list[int] | None) -> str:
        calls.append(num_neighbors)
        if num_neighbors != [8, 8]:
            raise RuntimeError(_ROW_LIMIT_ERROR)
        return "ok"

    memo = _NeighbourhoodMemo()
    assert _predict_resilient(_fail_until_smallest, memo=memo) == "ok"
    first_pass = list(calls)
    assert first_pass == [None, [24, 24], [16, 16], [8, 8]]

    # Second attempt in the same run must not re-pay the three rejected rungs.
    calls.clear()
    assert _predict_resilient(_fail_until_smallest, memo=memo) == "ok"
    assert calls == [[8, 8]]


def test_neighbourhood_memo_is_not_advanced_by_intermittent_gpu_faults() -> None:
    """CUDA/OOM faults are intermittent — the next attempt must still start at full accuracy."""
    state = {"fail": True}

    def _flaky(num_neighbors: list[int] | None) -> str:
        if state["fail"] and num_neighbors is None:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return "ok"

    memo = _NeighbourhoodMemo()
    assert _predict_resilient(_flaky, memo=memo) == "ok"
    assert memo.floor == 0

    state["fail"] = False
    calls: list[list[int] | None] = []

    def _record(num_neighbors: list[int] | None) -> str:
        calls.append(num_neighbors)
        return "ok"

    assert _predict_resilient(_record, memo=memo) == "ok"
    assert calls == [None]


_QUOTED_PQL = (
    "PREDICT COUNT(ORDERS.*, 0, 30, days) = 0 FOR EACH `My People`.`Customer ID`"
)


def test_parse_entity_reads_a_quoted_name_as_the_data_spells_it() -> None:
    """Entity resolution feeds warehouse SQL and the entity-id map, so the
    backticks must not survive parsing."""
    assert parse_entity(_QUOTED_PQL) == ("My People", "Customer ID")


def test_parse_entity_still_reads_a_bare_name() -> None:
    assert parse_entity(
        "PREDICT COUNT(ORDERS.*, 0, 30, days) = 0 FOR EACH PEOPLE.CUSTOMER_ID"
    ) == ("PEOPLE", "CUSTOMER_ID")


def test_canonicalisation_keeps_the_quoting_a_name_needs() -> None:
    ddl = "My People(Customer ID ID, TIER categorical)"
    assert canonicalize_pql_identifiers(_QUOTED_PQL, ddl) == _QUOTED_PQL


def test_static_lint_reads_through_quotes() -> None:
    """The aggregated table is compared against the entity table, so a quoted
    name has to resolve or every quoted query would look cross-table."""
    pql_gen.validate_pql_static(_QUOTED_PQL)

    with pytest.raises(pql_gen.PqlStaticError, match="can only filter columns"):
        pql_gen.validate_pql_static(
            "PREDICT COUNT(ORDERS.* WHERE `My People`.TIER = 'pro', 0, 30, days) "
            "> 0 FOR EACH `My People`.`Customer ID`"
        )


def test_static_lint_accepts_a_quoted_event_table_that_links_to_the_entity() -> None:
    """Graph edges carry bare names, so a backticked aggregation table has to be
    unquoted before the direct-foreign-key check compares the two."""
    pql_gen.validate_pql_static(
        "PREDICT COUNT(`Sales Orders`.*, 0, 30, days) FOR EACH `Store Locations`.StoreID",
        edges=[("Sales Orders", "_StoreID", "Store Locations")],
    )

    with pytest.raises(pql_gen.PqlStaticError, match="no direct foreign key"):
        pql_gen.validate_pql_static(
            "PREDICT COUNT(`Line Items`.*, 0, 30, days) FOR EACH `Store Locations`.StoreID",
            edges=[("Sales Orders", "_StoreID", "Store Locations")],
        )


def test_unquote_and_quote_round_trip() -> None:
    assert pql_gen.unquote_name("`Customer ID`") == "Customer ID"
    assert pql_gen.unquote_name("CUSTOMER_ID") == "CUSTOMER_ID"
    assert pql_gen.quote_name("Customer ID") == "`Customer ID`"
    assert pql_gen.quote_name("CUSTOMER_ID") == "CUSTOMER_ID"
    assert pql_gen.quote_name("*") == "*"


_TYPE_FILTERED_PQL = (
    "PREDICT COUNT(orders.*, 0, 30, days) = 0 "
    "FOR EACH customers.id WHERE customers.customer_type = 'enterprise'"
)
_UNFILTERED_PQL = "PREDICT COUNT(orders.*, 0, 30, days) = 0 FOR EACH customers.id"
_ORGANIZATION = custom_prompts_section(
    "Report churn over 30 days.",
    [
        {"name": "strategic accounts", "description": "customer_type = 'enterprise'"},
        {"name": "ARR", "description": "annual recurring revenue"},
    ],
)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Which strategic accounts will churn?", _TYPE_FILTERED_PQL),
        ("Which accounts will churn?", _UNFILTERED_PQL),
        ("Which enterprise accounts will churn?", _TYPE_FILTERED_PQL),
        ("Which accounts with high ARR will churn?", _UNFILTERED_PQL),
    ],
)
def test_an_entity_type_filter_stays_only_when_the_question_scopes_it(
    question: str, expected: str
) -> None:
    assert (
        _strip_unasked_generic_entity_filter(
            _TYPE_FILTERED_PQL, question, _ORGANIZATION
        )
        == expected
    )


def test_a_glossary_in_the_instructions_section_does_not_scope_the_filter() -> None:
    organization = custom_prompts_section(
        "- strategic accounts: customer_type = 'enterprise'", None
    )

    assert (
        _strip_unasked_generic_entity_filter(
            _TYPE_FILTERED_PQL, "Which strategic accounts will churn?", organization
        )
        == _UNFILTERED_PQL
    )


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT NEXT VALUE FOR dbo.seq",
        "SELECT NEXT VALUE FOR OtherDb.dbo.seq",
    ],
)
def test_run_entity_sql_rejects_next_value_for_before_execution(
    monkeypatch: pytest.MonkeyPatch, sql: str
) -> None:
    executed: list[str] = []
    connector = SimpleNamespace(
        dialect="tsql",
        database_name="Shop",
        bound_catalog="Shop",
        requires_bound_catalog=True,
    )
    monkeypatch.setattr(
        chat_sql,
        "execute_chat_sql",
        lambda _conn, q, **_kwargs: executed.append(q),
    )

    with pytest.raises(ValueError, match="NEXTVALUEFOR"):
        pql_gen._run_entity_sql(connector, sql)
    assert executed == []


def test_run_entity_sql_allows_ordinary_tsql_select(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector = SimpleNamespace(
        dialect="tsql",
        database_name="Shop",
        bound_catalog="Shop",
        requires_bound_catalog=True,
    )
    monkeypatch.setattr(
        chat_sql,
        "execute_chat_sql",
        lambda *_args, **_kwargs: pd.DataFrame({"id": [1]}),
    )

    result = pql_gen._run_entity_sql(connector, "SELECT id FROM dbo.orders")
    assert result["id"].tolist() == [1]
