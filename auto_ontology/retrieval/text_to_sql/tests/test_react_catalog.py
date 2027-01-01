# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sqlite3
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from auto_ontology.retrieval.text_to_sql.react import catalog as tool
from auto_ontology.retrieval.text_to_sql.react import config
from auto_ontology.retrieval.text_to_sql.react import siblings
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext

ORDERS = {
    "id": "t-orders",
    "name": "orders",
    "schema_name": "sales",
    "database_name": "shop",
    "description": "One row per order",
    "pk": ["order_id"],
    "columns": [
        {"id": "c-order-id", "name": "order_id", "data_type": "INT"},
        {
            "name": "cust_ref",
            "data_type": "INT",
            "description": "Who placed the order",
            "semantic_fk": "crm.customers.customer_id",
        },
        {"name": "amount", "data_type": "REAL"},
        {"name": "discount", "data_type": "REAL"},
    ],
}
CUSTOMERS = {
    "id": "t-customers",
    "name": "customers",
    "schema_name": "crm",
    "database_name": "shop",
    "columns": [
        {"id": "c-customer-id", "name": "customer_id", "data_type": "INT"},
        {
            "name": "status",
            "data_type": "TEXT",
            "sample_values": ["ACTIVE", "CHURNED", "PENDING"],
        },
    ],
}
ELSEWHERE = {**CUSTOMERS, "id": "t-other", "database_name": "other"}
TABLES = {t["id"]: t for t in (ORDERS, CUSTOMERS, ELSEWHERE)}

REVENUE = {
    "id": "a-revenue",
    "label": "SqlAttribute",
    "name": "Revenue",
    "description": "Money kept from paid orders",
    "sql": "SELECT SUM(amount - discount) FROM sales.orders",
    "term_name": "Order",
    "relevant_tables": [{"id": "t-orders"}],
}
STATUS_ATTRIBUTE = {"id": "a-status", "label": "ColumnAttribute", "name": "Status"}
AMOUNT_ATTRIBUTE = {"id": "a-amount", "label": "ColumnAttribute", "name": "Amount"}
CUSTOMER_TERM = {"id": "term-customer", "label": "Term", "name": "Customer"}
ATTRIBUTE_COLUMNS = {
    "a-status": {"col_name": "status", "table_id": "t-customers"},
    "a-amount": {"col_name": "amount", "table_id": "t-orders"},
    "a-elsewhere": {"col_name": "status", "table_id": "t-other"},
}


SEMANTIC_STORE = object()
DATA_STORE = object()


@pytest.fixture(autouse=True)
def stores(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for the two collections the tool opens when it searches.

    Patched rather than passed: the tool opens the store it needs where it
    needs it, so there is no handle to hand it. Sentinels, because a test
    asserts which of the two a search went to, never what it holds.
    """
    monkeypatch.setattr(tool, "get_semantic_objects_retriever", lambda: SEMANTIC_STORE)
    monkeypatch.setattr(tool, "get_data_objects_retriever", lambda: DATA_STORE)


@pytest.fixture(autouse=True)
def attribute_descriptions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render the ``description`` the fake tables carry.

    Which description a column shows is tested on its own, below; everywhere
    else the fake tables set ``description`` only.
    """
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ATTRIBUTE_DESCRIPTIONS", "true")


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """Stub every data-access call the tool makes, recording what it asked."""
    seen: dict[str, list[Any]] = {
        "meaning": [],
        "physical": [],
        "names": [],
        "name_scopes": [],
        "join": [],
    }
    meaning_hits: dict[str, list[dict]] = {
        "how is revenue calculated": [REVENUE],
        "customer status": [STATUS_ATTRIBUTE],
        "order amount": [AMOUNT_ATTRIBUTE, REVENUE, AMOUNT_ATTRIBUTE],
        "customers": [CUSTOMER_TERM],
    }

    def meaning(
        retriever: object,
        query: str,
        list_of_semantic: list[str],
        database_name: str | None,
        per_label_k: dict[str, int],
    ) -> list[dict]:
        # Kept apart by which collection was searched. One search of meaning
        # goes to each, and a test that asked what the semantic layer was
        # sent should not have to count the physical call in between.
        where = "meaning" if retriever is SEMANTIC_STORE else "physical"
        seen[where].append((query, list_of_semantic, database_name))
        return [dict(h) for h in meaning_hits.get(query, [])]

    def names(
        tokens: list[str],
        object_types: set[str],
        *,
        include_description: bool,
        data_ids: list[str] | None,
        limit: int,
    ) -> list[dict]:
        seen["names"].append((tokens, include_description, object_types))
        seen["name_scopes"].append((set(object_types), data_ids))
        if tokens == ["cust_ref"] and "Column" in object_types:
            return [{"id": "c-cust-ref", "label": "Column", "name": "cust_ref"}]
        return []

    def term_tables(
        *, term_ids: list[str] | None, database_name: str | None
    ) -> list[dict]:
        return [
            {"term_id": "term-customer", "table_id": "t-orders", "path": "SEMANTIC_FK"},
            {
                "term_id": "term-customer",
                "table_id": "t-customers",
                "path": "REPRESENTS",
            },
        ]

    def expand(ids_and_labels: list[dict] | None) -> dict[str, dict]:
        return {
            "c-cust-ref": {"name": "cust_ref", "relevant_tables": [{"id": "t-orders"}]}
        }

    def join_path(anchor: str, dest: str) -> list[dict]:
        seen["join"].append((anchor, dest))
        return [
            {
                "source_schema": "sales",
                "source_table": "orders",
                "source_column": "cust_ref",
                "target_schema": "crm",
                "target_table": "customers",
                "target_column": "customer_id",
            }
        ]

    monkeypatch.setattr(tool, "_get_candidates_information", meaning)
    monkeypatch.setattr(tool, "fetch_global_search", names)
    monkeypatch.setattr(tool, "fetch_schema_ids_for_database", lambda _db: [])
    monkeypatch.setattr(tool, "expand_info", expand)
    monkeypatch.setattr(
        tool, "fetch_tables_by_ids", lambda ids: [TABLES[i] for i in ids if i in TABLES]
    )
    monkeypatch.setattr(tool, "find_join_path", join_path)
    monkeypatch.setattr(
        tool,
        "fetch_attr_column_contexts",
        lambda ids, **_: {
            i: ATTRIBUTE_COLUMNS[i] for i in ids if i in ATTRIBUTE_COLUMNS
        },
    )
    monkeypatch.setattr(tool, "fetch_term_table_pairs", term_tables)
    monkeypatch.setattr(siblings, "fetch_table_column_names", lambda _db: [])
    monkeypatch.setattr(tool, "fetch_notes_for_tables", lambda ids: {})
    return seen


def _ctx() -> ToolContext:
    return ToolContext(connectors=[], database_name="shop")


def test_definition_comes_back_with_its_sql_and_its_table(calls: dict) -> None:
    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert "ATTRIBUTE Revenue (of Order) — Money kept from paid orders" in text
    assert "SQL: SELECT SUM(amount - discount) FROM sales.orders" in text
    assert "TABLE sales.orders — One row per order" in text
    assert (
        "cust_ref INT — Who placed the order; references crm.customers.customer_id"
        in text
    )


def test_a_shown_analysis_is_recorded_but_an_attribute_is_not(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis = {
        "id": "an-bulk",
        "label": "CustomAnalysis",
        "name": "bulk_units",
        "description": "Units on bulk lines",
        "sql": "SELECT SUM(amount) FROM sales.orders WHERE discount > 0",
        "relevant_tables": [{"id": "t-orders"}],
    }
    original = tool._get_candidates_information
    monkeypatch.setattr(
        tool,
        "_get_candidates_information",
        lambda r, q, *a, **k: (
            [analysis, REVENUE] if r is SEMANTIC_STORE else original(r, q, *a, **k)
        ),
    )
    ctx = _ctx()
    tool.retrieve(ctx, "how is revenue calculated")

    assert set(ctx.shown_analyses) == {"an-bulk"}
    assert ctx.shown_analyses["an-bulk"]["sql"] == analysis["sql"]


def test_an_analysis_the_limit_dropped_is_not_recorded_as_shown(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With no SQL and no description its block is just ``ANALYSIS bulk_units``,
    # which is also how the "also found" line names it once it is dropped.
    analysis = {
        "id": "an-bulk",
        "label": "CustomAnalysis",
        "name": "bulk_units",
        "relevant_tables": [{"id": "t-orders"}],
    }
    original = tool._get_candidates_information
    monkeypatch.setattr(
        tool,
        "_get_candidates_information",
        lambda r, q, *a, **k: (
            [REVENUE, analysis] if r is SEMANTIC_STORE else original(r, q, *a, **k)
        ),
    )
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "200")
    ctx = _ctx()
    text = tool.retrieve(ctx, "how is revenue calculated")

    assert "ALSO FOUND" in text
    assert text.split("ALSO FOUND")[1].count("ANALYSIS bulk_units") == 1
    assert "an-bulk" not in ctx.shown_analyses


def test_second_search_joins_new_tables_to_ones_already_shown(calls: dict) -> None:
    ctx = _ctx()
    tool.retrieve(ctx, "how is revenue calculated")
    text = tool.retrieve(ctx, "customer status")

    assert "TABLE crm.customers" in text
    assert (
        "status TEXT ← matches the query — values: 'ACTIVE', 'CHURNED', 'PENDING'"
        in text
    )
    assert (
        "JOIN crm.customers ↔ sales.orders: "
        "sales.orders.cust_ref = crm.customers.customer_id"
    ) in text
    assert calls["join"] == [("c-customer-id", "c-order-id")]


_ORDER_TO_CUSTOMER = {
    "source_schema": "sales",
    "source_table": "orders",
    "source_column": "cust_ref",
    "target_schema": "crm",
    "target_table": "customers",
    "target_column": "customer_id",
}
_ORDER_TO_CONTACT = {**_ORDER_TO_CUSTOMER, "source_column": "contact_ref"}


def test_one_join_route_is_shown_unless_more_are_asked_for(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_alternatives(*_args: Any) -> list[list[dict]]:
        raise AssertionError("the default looks for one route only")

    monkeypatch.setattr(tool, "find_join_paths", no_alternatives)
    ctx = _ctx()
    tool.retrieve(ctx, "how is revenue calculated")
    text = tool.retrieve(ctx, "customer status")

    assert "JOIN crm.customers ↔ sales.orders: " in text
    assert tool._OTHER_ROUTE not in text


def test_equally_short_join_routes_are_listed_under_the_first(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, str, int]] = []

    def two_routes(anchor: str, dest: str, limit: int) -> list[list[dict]]:
        asked.append((anchor, dest, limit))
        return [[_ORDER_TO_CUSTOMER], [{**_ORDER_TO_CONTACT, "method": "llm_pick"}]]

    monkeypatch.setenv("TEXT_TO_SQL_REACT_JOIN_ROUTES", "3")
    monkeypatch.setattr(tool, "find_join_paths", two_routes)
    ctx = _ctx()
    tool.retrieve(ctx, "how is revenue calculated")
    text = tool.retrieve(ctx, "customer status")

    assert asked == [("c-customer-id", "c-order-id", 3)]
    assert calls["join"] == []
    assert (
        "JOIN crm.customers ↔ sales.orders: "
        "sales.orders.cust_ref = crm.customers.customer_id\n"
        f"{tool._OTHER_ROUTE}"
        "sales.orders.contact_ref = crm.customers.customer_id /* unverified */"
    ) in text
    # Only the first route is recorded for predict.
    assert ctx.join_paths == [{"path": [_ORDER_TO_CUSTOMER]}]


def test_a_table_only_an_alternative_route_crosses_is_in_view(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    through_contacts = [
        {**_ORDER_TO_CUSTOMER, "target_schema": "crm", "target_table": "contacts"},
        {**_ORDER_TO_CUSTOMER, "source_schema": "crm", "source_table": "contacts"},
    ]
    monkeypatch.setenv("TEXT_TO_SQL_REACT_JOIN_ROUTES", "2")
    monkeypatch.setattr(
        tool,
        "find_join_paths",
        lambda *_args: [[_ORDER_TO_CUSTOMER], through_contacts],
    )
    ctx = _ctx()
    tool.retrieve(ctx, "how is revenue calculated")
    tool.retrieve(ctx, "customer status")

    assert ctx.was_shown("crm", "contacts")
    assert ctx.join_paths == [{"path": [_ORDER_TO_CUSTOMER]}]


def test_the_first_route_is_kept_when_the_alternatives_do_not_fit(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    far = "far_" * 2000
    through_far = [{**_ORDER_TO_CUSTOMER, "target_table": far}]
    monkeypatch.setenv("TEXT_TO_SQL_REACT_JOIN_ROUTES", "2")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "6000")
    monkeypatch.setattr(
        tool, "find_join_paths", lambda *_args: [[_ORDER_TO_CUSTOMER], through_far]
    )
    ctx = _ctx()
    tool.retrieve(ctx, "how is revenue calculated")
    text = tool.retrieve(ctx, "customer status")

    assert (
        "JOIN crm.customers ↔ sales.orders: "
        "sales.orders.cust_ref = crm.customers.customer_id"
    ) in text
    assert tool._OTHER_ROUTE not in text
    assert ctx.join_paths == [{"path": [_ORDER_TO_CUSTOMER]}]
    assert not ctx.deferred_join_pairs
    assert not ctx.was_shown("crm", far)


def test_the_last_line_shortens_a_reducible_block_before_dropping_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tool.config, "max_observation_chars", lambda: 200)
    table, route, definition = "t" * 60, "r" * 100, "d" * 100
    names = {definition: "ATTRIBUTE Revenue"}

    text, kept = tool._cap(
        [table, route, definition], {route: "r" * 20}, names, reducible={route}
    )

    assert kept == {table: table, route: "r" * 20}
    assert "ATTRIBUTE Revenue" in text
    assert len(text) <= 200


def test_the_last_line_still_drops_a_block_that_is_not_reducible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tool.config, "max_observation_chars", lambda: 200)
    table, wide, definition = "t" * 60, "w" * 100, "d" * 100
    names = {definition: "ATTRIBUTE Revenue"}

    _, kept = tool._cap([table, wide, definition], {wide: "w" * 20}, names)

    assert kept == {table: table}


def test_the_last_line_drops_a_block_whose_short_form_does_not_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tool.config, "max_observation_chars", lambda: 200)
    table, route, definition = "t" * 60, "r" * 100, "d" * 100
    names = {definition: "ATTRIBUTE Revenue"}

    text, kept = tool._cap(
        [table, route, definition], {route: "r" * 90}, names, reducible={route}
    )

    assert kept == {table: table}
    assert "1 join or similar lines" in text
    assert len(text) <= 200


@pytest.mark.parametrize(
    ("value", "routes"), [("", 1), ("0", 1), ("2", 2), ("9", 5), ("many", 1)]
)
def test_join_routes_are_between_one_and_five(
    monkeypatch: pytest.MonkeyPatch, value: str, routes: int
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_JOIN_ROUTES", value)
    assert config.join_routes() == routes


def test_a_join_on_padded_values_is_shown_trimmed() -> None:
    hop = {
        "source_schema": "main",
        "source_table": "M_Cast",
        "source_column": "PID",
        "target_schema": "main",
        "target_table": "Person",
        "target_column": "PID",
    }

    assert tool._hop_text(hop) == "main.M_Cast.PID = main.Person.PID"
    assert (
        tool._hop_text({**hop, "trim": True})
        == "TRIM(main.M_Cast.PID) = TRIM(main.Person.PID)"
    )
    typed = {**hop, "source_type": "varchar(20)", "target_type": "text", "trim": True}
    assert tool._hop_text(typed) == "TRIM(main.M_Cast.PID) = TRIM(main.Person.PID)"


_TEXT_TO_INTEGER = {
    "source_schema": "public",
    "source_table": "orders",
    "source_column": "customer_ref",
    "source_type": "character varying",
    "target_schema": "public",
    "target_table": "customers",
    "target_column": "id",
    "target_type": "integer",
}


def test_a_padded_text_key_trims_only_the_text_side() -> None:
    """``TRIM`` takes no integer: the integer side is cast to text instead."""
    assert tool._hop_text({**_TEXT_TO_INTEGER, "trim": True}, "postgres") == (
        "TRIM(public.orders.customer_ref) = CAST(public.customers.id AS TEXT)"
    )


def test_a_text_key_on_an_integer_column_is_compared_as_text() -> None:
    """Postgres refuses ``text = integer`` whether or not the values are padded."""
    assert tool._hop_text({**_TEXT_TO_INTEGER, "trim": False}, "postgres") == (
        "public.orders.customer_ref = CAST(public.customers.id AS TEXT)"
    )


def test_the_cast_names_the_dialects_text_type() -> None:
    assert tool._hop_text(_TEXT_TO_INTEGER, "mysql") == (
        "public.orders.customer_ref = CAST(public.customers.id AS CHAR)"
    )


@pytest.mark.parametrize(
    ("method", "suffix"),
    [
        ("declared", ""),
        ("value_match", ""),
        ("meaning_judged", " /* unverified */"),
        ("llm_pick", " /* unverified */"),
        (None, ""),
    ],
)
def test_a_join_is_marked_unverified_only_when_its_method_is_unbacked(
    method, suffix
) -> None:
    hop = {**_TEXT_TO_INTEGER, "source_type": "integer", "method": method}
    assert tool._hop_text(hop) == (
        f"public.orders.customer_ref = public.customers.id{suffix}"
    )


def test_a_condition_copied_with_its_unverified_mark_still_runs() -> None:
    hop = {**_TEXT_TO_INTEGER, "source_type": "integer", "method": "llm_pick"}
    condition = tool._hop_text(hop)
    db = sqlite3.connect(":memory:")
    db.execute("ATTACH ':memory:' AS public")
    db.execute("CREATE TABLE public.orders (customer_ref INTEGER)")
    db.execute("CREATE TABLE public.customers (id INTEGER)")
    db.execute("INSERT INTO public.orders VALUES (1)")
    db.execute("INSERT INTO public.customers VALUES (1)")

    rows = db.execute(
        "SELECT public.customers.id FROM public.orders "
        f"JOIN public.customers ON {condition} LIMIT 1"
    ).fetchall()

    assert "unverified" in condition
    assert rows == [(1,)]


def test_columns_of_the_same_non_text_type_are_joined_as_they_are() -> None:
    hop = {**_TEXT_TO_INTEGER, "source_type": "bigint", "trim": True}
    assert tool._hop_text(hop, "postgres") == (
        "public.orders.customer_ref = public.customers.id"
    )


def test_the_dialect_is_the_connector_of_the_tables_database() -> None:
    ctx = ToolContext(
        connectors=[
            SimpleNamespace(database_name="a", dialect="mysql"),
            SimpleNamespace(database_name="b", dialect="postgres"),
        ]
    )

    assert tool._dialect(ctx, "b") == "postgres"
    assert tool._dialect(ctx, "gone") == ""
    assert tool._dialect(ToolContext(connectors=[]), "a") == ""


def test_column_notes_go_to_the_column_with_their_id() -> None:
    table = {
        "columns": [
            {"id": "c-upper", "name": "Code"},
            {"id": "c-lower", "name": "code"},
        ]
    }
    note = {"column_id": "c-lower", "column_name": "code", "text": "Zip code."}

    upper, lower = tool._with_notes(table, [note])["columns"]

    assert upper["supplement_notes"] == [] and lower["supplement_notes"] == [note]


def test_retrieve_shows_the_supplement_notes_beside_the_descriptions(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        tool,
        "fetch_notes_for_tables",
        lambda ids: {
            "t-orders": [
                {
                    "column_id": None,
                    "column_name": None,
                    "text": "One row per checkout.",
                },
                {"column_id": "c-amount", "column_name": "amount", "text": "In USD."},
            ]
        },
    )

    lines = tool.retrieve(_ctx(), "how is revenue calculated").splitlines()

    i = next(n for n, line in enumerate(lines) if line.startswith("TABLE sales.orders"))
    assert lines[i + 1 : i + 3] == [
        "  Definitions from the data owner (take precedence):",
        "  - One row per checkout.",
    ]
    j = next(n for n, line in enumerate(lines) if line.startswith("  amount REAL"))
    assert lines[j + 1 : j + 3] == [
        "    Definitions from the data owner (take precedence):",
        "    - amount: In USD.",
    ]
    assert "supplement_notes" not in ORDERS


def test_only_the_first_few_stored_values_of_a_column_are_shown() -> None:
    statuses = ["ACTIVE", "CHURNED", "PENDING", "PAUSED", "TRIAL", "BANNED", "CLOSED"]
    table = {
        **CUSTOMERS,
        "columns": [{"name": "status", "data_type": "TEXT", "sample_values": statuses}],
    }

    text = tool._table_block(table, set(), seen_before=False)

    assert "values: " + ", ".join(repr(s) for s in statuses[:5]) in text
    assert "BANNED" not in text


def test_every_stored_value_is_shown_when_clipping_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CLIP_CATALOG", "false")
    statuses = ["ACTIVE", "CHURNED", "PENDING", "PAUSED", "TRIAL", "BANNED", "CLOSED"]
    table = {
        **CUSTOMERS,
        "columns": [{"name": "status", "data_type": "TEXT", "sample_values": statuses}],
    }

    text = tool._table_block(table, set(), seen_before=False)

    assert "values: " + ", ".join(repr(s) for s in statuses) in text


def test_stored_values_are_left_out_when_the_question_has_value_anchors(
    calls: dict,
) -> None:
    ctx = _ctx()
    ctx.value_anchors_shown = True

    text = tool.retrieve(ctx, "customer status")

    assert "TABLE crm.customers" in text
    assert "status TEXT" in text
    assert "values:" not in text
    assert "ACTIVE" not in text


def test_a_long_description_is_clipped() -> None:
    long = "word " * 60
    table = {
        **CUSTOMERS,
        "description": long,
        "columns": [{"name": "status", "data_type": "TEXT", "description": long}],
    }

    text = tool._table_block(table, set(), seen_before=False)

    clipped = " ".join(long.split())[:159] + "…"
    assert text.count(clipped) == 2


def _text(length: int) -> str:
    """Words of *length* characters once whitespace is collapsed, stored with
    extra spaces and line breaks, as a hand-written description often is."""
    text = ("word " * length)[:length]
    if text.endswith(" "):
        text = text[:-1] + "s"
    return text.replace(" ", "  \n ")


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def test_the_description_clip_is_160_characters_by_default() -> None:
    assert config.max_description_chars() == 160
    whole = tool._definition_block({**REVENUE, "description": _text(160)})
    cut = tool._definition_block({**REVENUE, "description": _text(161)})

    assert _collapsed(_text(160)) in whole
    assert "…" not in whole
    assert _collapsed(_text(161))[:159] + "…" in cut


def test_the_description_clip_follows_its_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_DESCRIPTION_CHARS", "2000")

    def block(length: int) -> str:
        table = {
            **CUSTOMERS,
            "description": _text(length),
            "columns": [
                {"name": "status", "data_type": "TEXT", "description": _text(length)}
            ],
        }
        return tool._table_block(table, set(), seen_before=False)

    whole, cut = block(2000), block(2001)

    assert whole.count(_collapsed(_text(2000))) == 2
    assert "…" not in whole
    assert cut.count(_collapsed(_text(2001))[:1999] + "…") == 2
    assert _collapsed(_text(2001)) not in cut


def test_a_definition_description_follows_the_clip_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_DESCRIPTION_CHARS", "2000")
    whole = tool._definition_block({**REVENUE, "description": _text(2000)})
    cut = tool._definition_block({**REVENUE, "description": _text(2001)})

    assert _collapsed(_text(2000)) in whole
    assert "…" not in whole
    assert _collapsed(_text(2001))[:1999] + "…" in cut


def test_a_long_description_is_shown_whole_when_the_clip_is_raised_and_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_DESCRIPTION_CHARS", "2000")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CLIP_CATALOG", "false")
    whole = tool._definition_block({**REVENUE, "description": _text(3000)})

    assert _collapsed(_text(3000)) in whole
    assert "…" not in whole


def test_a_long_description_is_shown_whole_when_clipping_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CLIP_CATALOG", "false")
    long = "word " * 60
    table = {
        **CUSTOMERS,
        "description": long,
        "columns": [{"name": "status", "data_type": "TEXT", "description": long}],
    }

    text = tool._table_block(table, set(), seen_before=False)

    assert text.count(" ".join(long.split())) == 2
    assert "…" not in text


def test_a_column_flagged_not_useful_is_left_out(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    flagged = {"name": "rtype", "data_type": "TEXT", "is_not_useful": True}
    customers = {**CUSTOMERS, "columns": [*CUSTOMERS["columns"], flagged]}
    monkeypatch.setattr(
        tool,
        "fetch_tables_by_ids",
        lambda ids: [customers for i in ids if i == customers["id"]],
    )
    ctx = _ctx()
    text = tool.retrieve(ctx, "customer status")

    assert "status TEXT" in text
    assert "rtype" not in text
    assert [c["name"] for c in ctx.seen_tables["t-customers"]["columns"]] == [
        "customer_id",
        "status",
    ]


def test_the_primary_key_column_is_marked(calls: dict) -> None:
    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert "  order_id INT PRIMARY KEY\n" in text
    assert "amount REAL PRIMARY KEY" not in text


def test_the_columns_of_a_composite_key_are_not_marked() -> None:
    table = {**ORDERS, "pk": ["order_id", "cust_ref"]}

    text = tool._table_block(table, set(), seen_before=False)

    assert "INT PRIMARY KEY" not in text
    assert "  order_id INT\n" in text
    assert "cust_ref INT — Who placed" in text
    # The key is named once, as a whole, so neither column passes for it alone.
    assert "\n  PRIMARY KEY (order_id, cust_ref)" in text


_COMPOSITE_FK = {
    "table_id": "t1",
    "referenced_table_id": "t9",
    "referenced_schema": "public",
    "referenced_table": "product",
    "pairs": [
        {
            "source_column": "product_id",
            "source_type": "TEXT",
            "target_column": "product_id",
            "target_type": "TEXT",
        },
        {
            "source_column": "region",
            "source_type": "TEXT",
            "target_column": "region",
            "target_type": "TEXT",
        },
    ],
}


def test_a_composite_foreign_key_is_named_as_a_whole() -> None:
    table = {**ORDERS, "composite_fks": [_COMPOSITE_FK]}

    full = tool._table_block(table, set(), seen_before=False)
    short = tool._short_table_block(table, set())

    line = (
        "  FOREIGN KEY (product_id, region) "
        "REFERENCES public.product (product_id, region)"
    )
    assert line in full
    assert line in short


def test_a_hop_over_a_composite_key_joins_on_every_column() -> None:
    hop = {
        "source_schema": "public",
        "source_table": "orders",
        "source_column": "product_id",
        "source_type": "TEXT",
        "target_schema": "public",
        "target_table": "product",
        "target_column": "product_id",
        "target_type": "TEXT",
        "method": "declared",
        "also": [
            {
                "source_column": "region",
                "source_type": "TEXT",
                "target_column": "region",
                "target_type": "TEXT",
            }
        ],
    }

    assert tool._hop_text(hop) == (
        "public.orders.product_id = public.product.product_id "
        "AND public.orders.region = public.product.region"
    )


def test_names_that_need_quoting_are_quoted_in_join_text() -> None:
    hop = {
        "source_table": "Orders",
        "source_column": "Customer ID",
        "source_type": "TEXT",
        "target_table": "Customers",
        "target_column": "Customer ID",
        "target_type": "TEXT",
        "also": [
            {
                "source_column": "Region",
                "source_type": "TEXT",
                "target_column": "Region",
                "target_type": "TEXT",
            }
        ],
    }

    assert tool._hop_text(hop, dialect="mysql") == (
        "Orders.`Customer ID` = Customers.`Customer ID` "
        "AND Orders.Region = Customers.Region"
    )


def test_composite_key_lines_quote_names_that_need_it() -> None:
    table = {
        "pk": ["Order ID", "Line"],
        "composite_fks": [
            {
                "referenced_table": "Customers",
                "pairs": [
                    {"source_column": "Customer ID", "target_column": "Customer ID"},
                    {"source_column": "Region", "target_column": "Region"},
                ],
            }
        ],
    }

    assert tool._composite_key_lines(table) == [
        '  PRIMARY KEY ("Order ID", Line)',
        '  FOREIGN KEY ("Customer ID", Region) REFERENCES Customers '
        '("Customer ID", Region)',
    ]
    # On MySQL double quotes make a string, so the connector's quote is used.
    table.update(name="Orders", columns=[])
    for block in (
        tool._table_block(table, set(), False, dialect="mysql"),
        tool._short_table_block(table, set(), dialect="mysql"),
    ):
        assert "  PRIMARY KEY (`Order ID`, Line)" in block


def test_each_composite_key_pair_is_trimmed_by_its_own_padding() -> None:
    hop = {
        "source_schema": "public",
        "source_table": "orders",
        "source_column": "product_id",
        "source_type": "TEXT",
        "target_schema": "public",
        "target_table": "product",
        "target_column": "product_id",
        "target_type": "TEXT",
        "trim": True,
        "also": [
            {
                "source_column": "region",
                "source_type": "TEXT",
                "target_column": "region",
                "target_type": "TEXT",
                "trim": False,
            },
            {
                "source_column": "site",
                "source_type": "TEXT",
                "target_column": "site",
                "target_type": "TEXT",
                "trim": True,
            },
        ],
    }

    assert tool._hop_text(hop) == (
        "TRIM(public.orders.product_id) = TRIM(public.product.product_id) "
        "AND public.orders.region = public.product.region "
        "AND TRIM(public.orders.site) = TRIM(public.product.site)"
    )


def test_a_column_that_holds_no_value_says_so_first_on_its_line() -> None:
    bare = {"name": "fld_08", "data_type": "TEXT", "sample_values": []}
    described = {
        **bare,
        "description": "Second address line",
        "format": "A9",
        "semantic_fk": "crm.sites.code",
    }

    assert tool._column_line(bare, {}) == f"  fld_08 TEXT — {tool._EMPTY_COLUMN_MARK}"
    assert tool._column_line(described, {}) == (
        f"  fld_08 TEXT — {tool._EMPTY_COLUMN_MARK}; Second address line; "
        "format: A9; references crm.sites.code"
    )
    assert tool._column_line(bare, {}, frozenset({"fld_08"})) == (
        f"  fld_08 TEXT ← matches the query — {tool._EMPTY_COLUMN_MARK}"
    )


@pytest.mark.parametrize(
    ("column", "line"),
    [
        ({"name": "fld_08", "data_type": "TEXT"}, "  fld_08 TEXT"),
        (
            {"name": "fld_08", "data_type": "TEXT", "sample_values": None},
            "  fld_08 TEXT",
        ),
        (
            {"name": "fld_08", "data_type": "TEXT", "sample_values": ["a", "b"]},
            "  fld_08 TEXT — values: 'a', 'b'",
        ),
        # Values that are falsy are still values.
        (
            {"name": "fld_08", "data_type": "INT", "sample_values": [0]},
            "  fld_08 INT — values: 0",
        ),
        (
            {"name": "fld_08", "data_type": "TEXT", "sample_values": [""]},
            "  fld_08 TEXT — values: ''",
        ),
        # Free text in a description is no record.
        (
            {"name": "fld_08", "data_type": "TEXT", "description": "No values yet"},
            "  fld_08 TEXT — No values yet",
        ),
    ],
)
def test_only_the_record_marks_a_column_as_empty(column: dict, line: str) -> None:
    assert tool._column_line(column, {}) == line


_TIERS = ["Low", "Medium", "Medium2", "High", "Highest", "Highest2", "Highest3"]


def test_a_complete_list_is_shown_whole_and_says_so() -> None:
    # Past the 5-value clip: a full list cut to 5 would hide 'Highest2' and
    # 'Highest3' and still read as the column's values.
    column = {
        "name": "tier",
        "data_type": "TEXT",
        "sample_values": _TIERS,
        "sample_values_complete": True,
    }
    assert tool._column_line(column, {}) == (
        "  tier TEXT — values (all when profiled): "
        + ", ".join(repr(t) for t in _TIERS)
    )


def test_a_partial_list_says_it_holds_examples() -> None:
    column = {
        "name": "zone",
        "data_type": "TEXT",
        "sample_values": ["GS-1", "GS-2"],
        "sample_values_complete": False,
    }
    assert tool._column_line(column, {}) == (
        "  zone TEXT — values (examples, not all): 'GS-1', 'GS-2'"
    )


def test_a_shortened_table_marks_its_empty_columns() -> None:
    table = {
        **ORDERS,
        "columns": [
            {"name": "order_id", "data_type": "INT", "sample_values": [1, 2]},
            {"name": "fld_07", "data_type": "TEXT", "sample_values": []},
            {
                "name": "fld_08",
                "data_type": "TEXT",
                "sample_values": [],
                "semantic_fk": "crm.sites.code",
            },
        ],
    }

    lines = tool._short_table_block(table, {"fld_07"}).splitlines()

    assert lines[1:] == [
        "  order_id INT PRIMARY KEY",
        f"  fld_07 TEXT ← matches the query — {tool._EMPTY_COLUMN_MARK}",
        f"  fld_08 TEXT — references crm.sites.code — {tool._EMPTY_COLUMN_MARK}",
    ]


def test_the_mark_stays_when_the_question_has_value_anchors(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stored values give way to the anchors; "this column is empty" is no value."""
    customers = {
        **CUSTOMERS,
        "columns": [
            {"name": "status", "data_type": "TEXT", "sample_values": ["ACTIVE"]},
            {"name": "fax", "data_type": "TEXT", "sample_values": []},
        ],
    }
    monkeypatch.setitem(TABLES, "t-customers", customers)
    ctx = _ctx()
    ctx.value_anchors_shown = True

    text = tool.retrieve(ctx, "customer status")

    assert "ACTIVE" not in text
    assert f"fax TEXT — {tool._EMPTY_COLUMN_MARK}" in text


def test_a_shortened_table_still_marks_its_key() -> None:
    text = tool._short_table_block(ORDERS, set())

    assert "  order_id INT PRIMARY KEY" in text


def test_a_table_already_shown_is_not_repeated_in_full(calls: dict) -> None:
    ctx = _ctx()
    tool.retrieve(ctx, "customer status")
    text = tool.retrieve(ctx, "customer status")

    assert text == (
        "TABLE crm.customers (shown earlier; matched columns only)\n"
        "  status TEXT — values: 'ACTIVE', 'CHURNED', 'PENDING'"
    )


def test_identifier_words_are_also_searched_by_physical_name(calls: dict) -> None:
    text = tool.retrieve(_ctx(), "which orders have cust_ref set")

    by_name = [types for tokens, _, types in calls["names"] if tokens == ["cust_ref"]]
    assert by_name and {"Table", "Column"} <= by_name[0]
    assert "TABLE sales.orders" in text


def test_a_one_word_query_is_also_searched_by_physical_name(calls: dict) -> None:
    tool.retrieve(_ctx(), "custref")

    by_name = [types for tokens, _, types in calls["names"] if tokens == ["custref"]]
    assert any({"Table", "Column"} <= types for types in by_name)


def test_a_hyphenated_word_is_searched_whole_and_not_in_short_pieces(
    calls: dict,
) -> None:
    tool.retrieve(_ctx(), "enrollment K-12 ages 5-17")

    by_name = [tokens for tokens, include_description, _ in calls["names"]]
    assert ["k-12"] in by_name and ["5-17"] in by_name
    assert ["k", "12"] not in by_name and ["5", "17"] not in by_name


def test_a_hyphenated_word_is_searched_in_pieces_when_whole_finds_nothing(
    calls: dict,
) -> None:
    tool.retrieve(_ctx(), "orders by created-at")

    by_name = [tokens for tokens, _, types in calls["names"] if "Column" in types]
    assert by_name == [["created-at"], ["created", "at"]]


def test_pieces_are_not_searched_when_the_whole_word_found_something(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = tool.fetch_global_search

    def names(tokens: list[str], object_types: set[str], **kwargs: Any) -> list[dict]:
        if tokens == ["cust-ref"] and "Column" in object_types:
            original(tokens, object_types, **kwargs)
            return [{"id": "c-cust-ref", "label": "Column", "name": "cust_ref"}]
        return original(tokens, object_types, **kwargs)

    monkeypatch.setattr(tool, "fetch_global_search", names)
    tool.retrieve(_ctx(), "orders by cust-ref")

    assert ["cust", "ref"] not in [tokens for tokens, _, _ in calls["names"]]


def test_a_quoted_name_in_the_query_is_searched_whole(calls: dict) -> None:
    tool.retrieve(_ctx(), "sum of `Enrollment (K-12)` per school")

    by_name = [
        types for tokens, _, types in calls["names"] if tokens == ["enrollment (k-12)"]
    ]
    assert by_name and {"Table", "Column"} <= by_name[0]
    assert ["k-12"] not in [tokens for tokens, _, _ in calls["names"]]


def test_names_the_evidence_quotes_are_searched_on_the_first_call_only(
    calls: dict,
) -> None:
    ctx = ToolContext(
        connectors=[],
        database_name="shop",
        question="Which orders were placed by active customers?",
        evidence='active refers to `status` = "ACTIVE"; the buyer is `cust_ref`',
    )
    tool.retrieve(ctx, "customer status")
    tool.retrieve(ctx, "customer status")

    quoted = [
        (tokens, types)
        for tokens, _, types in calls["names"]
        if tokens in (["status"], ["active"], ["cust_ref"])
    ]
    assert [tokens for tokens, _ in quoted] == [["status"], ["active"], ["cust_ref"]]
    assert all({"Column", "ColumnAttribute"} <= types for _, types in quoted)


def test_a_word_inside_a_quoted_name_is_not_searched_alone_in_that_call(
    calls: dict,
) -> None:
    ctx = ToolContext(
        connectors=[],
        database_name="shop",
        evidence="Total enrollment is `Enrollment (K-12)` + `Enrollment (Ages 5-17)`",
    )
    tool.retrieve(ctx, "school enrollment K-12 ages 5-17")
    first = [tokens for tokens, _, _ in calls["names"]]
    calls["names"].clear()
    tool.retrieve(ctx, "free meals K-12")
    second = [tokens for tokens, _, _ in calls["names"]]

    assert ["enrollment (k-12)"] in first and ["enrollment (ages 5-17)"] in first
    assert ["k-12"] not in first and ["5-17"] not in first
    assert ["k-12"] in second


def test_a_column_the_evidence_quotes_is_shown_though_the_query_never_names_it(
    calls: dict,
) -> None:
    ctx = ToolContext(
        connectors=[],
        database_name="shop",
        evidence="the buyer is `cust_ref`",
    )
    text = tool.retrieve(ctx, "orders by buyer")

    assert "TABLE sales.orders" in text


def test_a_sentence_searches_only_the_semantic_layer_by_name(calls: dict) -> None:
    tool.retrieve(_ctx(), "customer status")

    assert calls["names"] == [
        (
            ["customer", "status"],
            True,
            {"Term", "ColumnAttribute", "SqlAttribute", "CustomAnalysis"},
        )
    ]


def test_an_attribute_brings_back_its_columns_table(calls: dict) -> None:
    text = tool.retrieve(_ctx(), "customer status")

    assert "TABLE crm.customers" in text
    assert (
        "status TEXT ← matches the query — values: 'ACTIVE', 'CHURNED', 'PENDING'"
        in text
    )
    assert "ATTRIBUTE" not in text


def test_a_term_brings_back_the_table_it_represents(calls: dict) -> None:
    text = tool.retrieve(_ctx(), "customers")

    assert "TABLE crm.customers" in text
    assert "TABLE sales.orders" not in text
    assert "TERM" not in text


def test_tables_in_another_database_are_left_out(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        tool,
        "_get_candidates_information",
        lambda *a, **k: [
            {"id": "a-elsewhere", "label": "ColumnAttribute", "name": "Status"}
        ],
    )
    text = tool.retrieve(_ctx(), "status")

    assert text.startswith("No matches for 'status'")


def test_tables_in_another_database_do_not_use_up_the_limit(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tool.config, "max_tables_per_retrieve", lambda: 1)
    monkeypatch.setattr(
        tool,
        "_get_candidates_information",
        lambda *a, **k: [
            {"id": "t-other", "label": "Table", "name": "customers"},
            {"id": "t-customers", "label": "Table", "name": "customers"},
        ],
    )

    text = tool.retrieve(_ctx(), "customers")

    assert "TABLE crm.customers" in text


def test_physical_names_are_searched_in_the_target_database_only(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        tool,
        "fetch_schema_ids_for_database",
        lambda db: ["s-sales", "s-crm"] if db == "shop" else [],
    )

    tool.retrieve(_ctx(), "cust_ref", kinds=["term", "definition"])

    semantic = {tool.LABEL_TERM, tool.LABEL_SQL_ATTRIBUTE}
    assert calls["name_scopes"] == [
        (semantic, None),
        ({tool.Labels.TABLE}, ["s-sales", "s-crm"]),
        (semantic, None),
    ]


def test_names_are_searched_everywhere_without_a_target_database(
    calls: dict,
) -> None:
    ctx = ToolContext(connectors=[])

    tool.retrieve(ctx, "customers")

    assert calls["name_scopes"]
    assert all(data_ids is None for _types, data_ids in calls["name_scopes"])


def test_kinds_narrow_the_search(calls: dict) -> None:
    tool.retrieve(_ctx(), "how is revenue calculated", kinds=["attribute"])
    tool.retrieve(_ctx(), "how is revenue calculated", kinds=["term", "definition"])

    assert calls["meaning"][0][1] == ["ColumnAttribute"]
    assert calls["meaning"][0][2] == "shop"
    assert calls["meaning"][1][1] == ["Term", "SqlAttribute"]


def test_unknown_kinds_search_everything() -> None:
    assert len(tool.resolve_kinds(["nonsense"])) == len(tool.resolve_kinds(None))


def _custom_analysis_flag(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    monkeypatch.setattr(
        tool, "is_flag_enabled", lambda key: on and key == "custom_analysis_enabled"
    )


def test_saved_analyses_are_searched_when_the_flag_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _custom_analysis_flag(monkeypatch, True)

    assert tool.Labels.CUSTOM_ANALYSIS in tool.resolve_kinds(None)
    assert tool.resolve_kinds(["analysis"]) == [tool.Labels.CUSTOM_ANALYSIS]


def test_saved_analyses_are_never_searched_when_the_flag_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _custom_analysis_flag(monkeypatch, False)

    assert tool.Labels.CUSTOM_ANALYSIS not in tool.resolve_kinds(None)
    assert tool.Labels.CUSTOM_ANALYSIS not in tool.resolve_kinds(["analysis", "term"])


def test_asking_only_for_analyses_with_the_flag_off_searches_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _custom_analysis_flag(monkeypatch, False)

    labels = tool.resolve_kinds(["analysis"])

    assert labels
    assert tool.Labels.CUSTOM_ANALYSIS not in labels


_OPAQUE_TABLE = {
    "schema_name": "crm",
    "name": "customers",
    "columns": [
        {"name": "c1", "data_type": "INT"},
        {"name": "c_nm", "data_type": "TEXT"},
        {"name": "fld_07", "data_type": "TEXT"},
    ],
}


def test_a_matched_column_is_tagged_and_the_others_are_not() -> None:
    text = tool._table_block(_OPAQUE_TABLE, {"C_NM"}, False)

    assert text.splitlines() == [
        "TABLE crm.customers",
        "  c1 INT",
        "  c_nm TEXT ← matches the query",
        "  fld_07 TEXT",
    ]


def test_no_column_is_tagged_when_the_search_matched_none() -> None:
    text = tool._table_block(_OPAQUE_TABLE, set(), False)

    assert "matches the query" not in text


def test_a_shortened_table_tags_its_matched_column() -> None:
    text = tool._short_table_block(_OPAQUE_TABLE, {"c_nm"})

    assert "  c_nm TEXT ← matches the query" in text.splitlines()
    assert "  c1 INT" not in text


def test_a_shortened_wide_table_respects_the_column_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_short_table_block must cap like _shown_columns does, not render every match.

    Regression test: the fallback used when the full table block does not fit
    the observation budget selected matched/key/partition/semantic-FK columns
    with no cap at all, so a wide table with many matches could make the
    "shortened" block bigger than the full, capped one it is meant to shrink.
    """
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", "3")
    wide_table = {
        "schema_name": "crm",
        "name": "wide",
        "pk": ["c1"],
        "columns": [{"name": f"c{i}", "data_type": "TEXT"} for i in range(10)],
    }
    matched = {f"c{i}" for i in range(10)}

    text = tool._short_table_block(wide_table, matched)
    kept = [line for line in text.splitlines() if line.strip().startswith("c")]

    assert len(kept) == 3
    assert "… 7 more columns not shown" in text


def test_wide_tables_show_matched_key_and_reference_columns(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", "3")
    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert "order_id INT" in text
    assert "cust_ref INT" in text
    assert "amount REAL" not in text
    assert "… 2 more columns not shown" in text


def test_output_is_capped(calls: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "200")
    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert len(text) < 400
    assert "ALSO FOUND, not shown for space" in text


def test_what_does_not_fit_is_still_named(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "120")
    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert len(text) <= 120
    assert text.endswith(
        "ALSO FOUND, not shown for space — retrieve one by name to see it: "
        "sales.orders, ATTRIBUTE Revenue (of Order)"
    )


def test_a_notice_longer_than_the_limit_is_cut_to_it(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "60")
    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert len(text) <= 60
    assert text.startswith("ALSO FOUND")
    assert text.endswith("…")


def test_a_notice_is_cut_between_names(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "90")
    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert len(text) <= 90
    assert text.endswith("see it: sales.orders…")


def test_the_also_found_line_fits_inside_the_limit(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "200")
    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert len(text) <= 200
    assert "ALSO FOUND" in text


def test_a_table_shown_earlier_is_not_named_again(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx()
    tool.retrieve(ctx, "order amount")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "10")
    text = tool.retrieve(ctx, "order amount")

    assert "sales.orders" not in text


def test_tables_past_the_table_limit_are_named(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_TABLES_PER_RETRIEVE", "1")
    monkeypatch.setattr(
        tool, "_resolve_tables", lambda ctx, hits: (["t-orders", "t-customers"], {})
    )
    text = tool.retrieve(_ctx(), "customers")

    assert "TABLE sales.orders" in text
    assert "TABLE crm.customers" not in text
    assert text.endswith("retrieve one by name to see it: crm.customers")


def test_a_table_shown_shortened_is_not_named_again_past_the_limit(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_TABLES_PER_RETRIEVE", "1")
    monkeypatch.setattr(
        tool, "_resolve_tables", lambda ctx, hits: (["t-orders", "t-customers"], {})
    )
    ctx = _ctx()
    # What an earlier, cramped result leaves behind: the table was named in a
    # shortened block, so it is shown but not in ``seen_tables``.
    ctx.show_table("crm", "customers")

    text = tool.retrieve(ctx, "customers")

    assert "TABLE sales.orders" in text
    assert "TABLE crm.customers" not in text
    assert "ALSO FOUND" not in text


def test_empty_query_is_refused(calls: dict) -> None:
    assert tool.retrieve(_ctx(), "  ").startswith("Error: query is empty")


@pytest.fixture
def physical(calls: dict, monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """Two retrievers: the semantic one finds nothing, the data one finds a
    covered column, an uncovered foreign key and a covered table."""
    seen: dict[str, list] = {"coverage": []}

    def meaning(
        retriever: object,
        query: str,
        list_of_semantic: list[str],
        database_name: str | None,
        per_label_k: dict[str, int],
    ) -> list[dict]:
        if retriever is not DATA_STORE:
            return []
        seen["labels"] = list_of_semantic
        return [
            {
                "id": "c-status",
                "label": "Column",
                "relevant_tables": [{"id": "t-customers"}],
            },
            {
                "id": "c-cust-ref",
                "label": "Column",
                "name": "cust_ref",
                "relevant_tables": [{"id": "t-orders"}],
            },
            {"id": "t-customers", "label": "Table"},
        ]

    def coverage(
        column_ids: list[str], table_ids: list[str]
    ) -> tuple[set[str], set[str]]:
        seen["coverage"].append((column_ids, table_ids))
        return {"c-status"}, {"t-customers"}

    monkeypatch.setattr(tool, "_get_candidates_information", meaning)
    monkeypatch.setattr(tool, "fetch_semantic_coverage", coverage)
    seen["ctx"] = [ToolContext(connectors=[], database_name="shop")]
    return seen


def test_physical_rows_fill_only_what_the_semantic_layer_lacks(physical: dict) -> None:
    text = tool.retrieve(physical["ctx"][0], "who placed the order")

    assert "TABLE sales.orders" in text
    assert "references crm.customers.customer_id" in text
    assert "TABLE crm.customers" not in text


def test_a_kind_searches_its_physical_counterpart(physical: dict) -> None:
    tool.retrieve(physical["ctx"][0], "order reference", kinds=["attribute"])

    assert physical["labels"] == ["Column"]


def test_tables_and_columns_show_only_their_own_names(calls: dict) -> None:
    text = tool.retrieve(_ctx(), "order amount")

    assert "TABLE sales.orders — One row per order" in text
    assert "  cust_ref INT — Who placed the order; references" in text
    assert "[" not in text.split("\n\n")[0]


def test_an_attributes_column_survives_the_wide_table_cut(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", "3")
    text = tool.retrieve(_ctx(), "order amount")

    assert "amount REAL" in text


def test_a_table_found_twice_is_shown_once(calls: dict) -> None:
    text = tool.retrieve(_ctx(), "order amount")

    assert text.count("TABLE sales.orders") == 1


def test_tables_come_before_definitions(calls: dict) -> None:
    text = tool.retrieve(_ctx(), "order amount")

    assert text.index("TABLE sales.orders") < text.index("ATTRIBUTE Revenue")


def test_a_table_the_limit_cut_comes_back_in_full(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx()
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "60")
    cut = tool.retrieve(ctx, "customer status")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "4000")
    again = tool.retrieve(ctx, "customer status")

    assert "TABLE crm.customers" not in cut
    assert "shown earlier" not in again
    assert (
        "status TEXT ← matches the query — values: 'ACTIVE', 'CHURNED', 'PENDING'"
        in again
    )


def test_a_table_too_long_for_the_limit_is_shown_short(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    notes = [
        {"name": f"note_{i}", "data_type": "TEXT", "description": "A free note " * 6}
        for i in range(10)
    ]
    wide = {**ORDERS, "columns": [*ORDERS["columns"], *notes]}
    monkeypatch.setattr(tool, "fetch_tables_by_ids", lambda ids: [wide])
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "400")
    ctx = _ctx()
    text = tool.retrieve(ctx, "order amount")

    assert "TABLE sales.orders — One row per order (shortened to fit)" in text
    assert (
        "  order_id INT PRIMARY KEY\n  cust_ref INT — references crm.customers" in text
    )
    assert "  amount REAL" in text
    assert "note_0" not in text
    assert "… 11 more columns not shown; retrieve sales.orders" in text
    assert ctx.was_shown("sales", "orders")
    assert "t-orders" not in ctx.seen_tables


def test_a_table_the_limit_cut_is_not_in_view(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx()
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", "60")
    tool.retrieve(ctx, "customer status")

    assert not ctx.was_shown("crm", "customers")


def test_a_bridge_on_a_join_route_is_in_view(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    hop = {"source_column": "id", "target_column": "id"}
    monkeypatch.setattr(
        tool,
        "find_join_path",
        lambda _a, _d: [
            {**hop, "source_schema": "sales", "source_table": "orders"}
            | {"target_schema": "sales", "target_table": "order_links"},
            {**hop, "source_schema": "sales", "source_table": "order_links"}
            | {"target_schema": "crm", "target_table": "customers"},
        ],
    )
    ctx = _ctx()
    tool.retrieve(ctx, "how is revenue calculated")
    tool.retrieve(ctx, "customer status")

    assert ctx.was_shown("sales", "order_links")


def test_a_table_only_a_definition_names_is_in_view(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    refunds = {**REVENUE, "sql": "SELECT SUM(r.amount) FROM finance.refunds r"}
    monkeypatch.setattr(
        tool, "_get_candidates_information", lambda *a, **k: [dict(refunds)]
    )
    ctx = _ctx()
    tool.retrieve(ctx, "refunds")

    assert ctx.was_shown("finance", "refunds")
    assert ctx.was_shown("sales", "orders")


def test_a_quoted_table_name_ending_in_punctuation_is_in_view(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    quoted = {**REVENUE, "sql": 'SELECT * FROM finance."refunds$"'}
    monkeypatch.setattr(
        tool, "_get_candidates_information", lambda *a, **k: [dict(quoted)]
    )
    ctx = _ctx()
    tool.retrieve(ctx, "refunds")

    assert ctx.was_shown("finance", "refunds$")
    assert not ctx.was_shown("finance", "refunds")


def test_a_table_named_only_past_the_clipped_sql_is_not_in_view(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    padding = ", ".join(f"c{i}" for i in range(300))
    long_sql = (
        f"SELECT {padding} FROM finance.refunds r "
        "JOIN finance.hidden_ledger h ON h.id = r.id"
    )
    assert long_sql.index("hidden_ledger") > 500
    clipped = {**REVENUE, "sql": long_sql}
    monkeypatch.setattr(
        tool, "_get_candidates_information", lambda *a, **k: [dict(clipped)]
    )
    ctx = _ctx()

    text = tool.retrieve(ctx, "refunds")

    assert "hidden_ledger" not in text
    assert not ctx.was_shown("finance", "hidden_ledger")


def test_a_long_definition_sql_is_shown_whole_when_clipping_is_off(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CLIP_CATALOG", "false")
    padding = ", ".join(f"c{i}" for i in range(300))
    long_sql = (
        f"SELECT {padding} FROM finance.refunds r "
        "JOIN finance.hidden_ledger h ON h.id = r.id"
    )
    long = {**REVENUE, "sql": long_sql}
    monkeypatch.setattr(
        tool, "_get_candidates_information", lambda *a, **k: [dict(long)]
    )
    ctx = _ctx()

    text = tool.retrieve(ctx, "refunds")

    assert "JOIN finance.hidden_ledger h ON h.id = r.id" in text
    assert ctx.was_shown("finance", "hidden_ledger")


ORDERS_ARCHIVE = {
    "id": "t-orders-archive",
    "name": "orders_archive",
    "schema_name": "sales",
    "database_name": "shop",
    "columns": ["order_id", "cust_ref", "amount", "discount", "archived_at"],
}


class CountingConnector:
    database_name = "shop"
    dialect = "mysql"
    supports_statement_timeout = True

    def __init__(self, counts: dict[str, int]) -> None:
        self.counts = counts
        self.sql: list[str] = []
        self.timeouts: list[float | None] = []

    def qualify(self, schema: str | None, table: str) -> str:
        return f"cat.`{schema}`.`{table}`"

    def execute(self, sql: str, timeout_s: float | None = None) -> pd.DataFrame:
        self.sql.append(sql)
        self.timeouts.append(timeout_s)
        table = sql.rsplit(".", 1)[-1].strip("`")
        return pd.DataFrame([[self.counts[table]]])


@pytest.fixture
def with_siblings(calls: dict, monkeypatch: pytest.MonkeyPatch) -> CountingConnector:
    catalog = [
        {**ORDERS, "columns": [c["name"] for c in ORDERS["columns"]]},
        ORDERS_ARCHIVE,
        {**CUSTOMERS, "columns": ["customer_id", "status"]},
        {**ORDERS_ARCHIVE, "id": "t-elsewhere", "database_name": "other"},
    ]
    monkeypatch.setattr(siblings, "fetch_table_column_names", lambda _db: catalog)
    return CountingConnector({"orders": 120, "orders_archive": 950})


def test_a_near_copy_is_named_with_rows_and_differences(
    with_siblings: CountingConnector,
) -> None:
    ctx = ToolContext(connectors=[with_siblings], database_name="shop")
    text = tool.retrieve(ctx, "how is revenue calculated")

    assert (
        "SIMILAR sales.orders (120 rows) ~ sales.orders_archive (950 rows): "
        "4 shared columns; sales.orders has no columns of its own; "
        "only sales.orders_archive has archived_at"
    ) in text
    assert "customers (" not in text
    assert text.count("SIMILAR") == 1
    assert ctx.was_shown("sales", "orders_archive")


def test_a_near_copy_is_named_once_per_episode(
    with_siblings: CountingConnector,
) -> None:
    ctx = ToolContext(connectors=[with_siblings], database_name="shop")
    tool.retrieve(ctx, "how is revenue calculated")
    ctx.seen_tables.clear()
    again = tool.retrieve(ctx, "how is revenue calculated")

    assert "SIMILAR" not in again
    assert len(with_siblings.sql) == 2


def test_a_clipped_sibling_warning_can_be_retrieved_after_the_table_was_shown(
    with_siblings: CountingConnector, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = ToolContext(connectors=[with_siblings], database_name="shop")
    monkeypatch.setattr(tool, "_resolve_tables", lambda *_: (["t-orders"], {}))
    limit = len(tool._table_block(ORDERS, set(), False)) + 80
    monkeypatch.setattr(tool.config, "max_observation_chars", lambda: limit)

    first = tool.retrieve(ctx, "orders")

    assert "t-orders" in ctx.seen_tables
    assert "SIMILAR" not in first
    assert not ctx.sibling_pairs
    monkeypatch.setattr(tool.config, "max_observation_chars", lambda: 4000)
    assert "SIMILAR sales.orders" in tool.retrieve(ctx, "orders")
    assert "SIMILAR" not in tool.retrieve(ctx, "orders")
    assert len(with_siblings.sql) == 2


def test_a_count_is_qualified_by_the_connector_and_capped_in_time(
    with_siblings: CountingConnector, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_SIBLING_COUNT_TIMEOUT_S", "3")
    ctx = ToolContext(connectors=[with_siblings], database_name="shop")
    tool.retrieve(ctx, "how is revenue calculated")

    assert with_siblings.sql == [
        "SELECT COUNT(*) FROM cat.`sales`.`orders`",
        "SELECT COUNT(*) FROM cat.`sales`.`orders_archive`",
    ]
    assert with_siblings.timeouts == [3, 3]


def test_a_table_the_connector_cannot_qualify_is_named_without_a_count(
    with_siblings: CountingConnector, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(schema: str | None, table: str) -> str:
        raise ValueError(f"Trino requires a schema to qualify {table!r}")

    monkeypatch.setattr(with_siblings, "qualify", refuse)
    ctx = ToolContext(connectors=[with_siblings], database_name="shop")
    text = tool.retrieve(ctx, "how is revenue calculated")

    assert "SIMILAR sales.orders ~ sales.orders_archive: 4 shared columns" in text
    assert with_siblings.sql == []


def test_counts_past_the_limit_are_left_off_and_not_cached(
    with_siblings: CountingConnector, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_SIBLING_COUNTS", "1")
    ctx = ToolContext(connectors=[with_siblings], database_name="shop")
    text = tool.retrieve(ctx, "how is revenue calculated")

    assert "SIMILAR sales.orders (120 rows) ~ sales.orders_archive: " in text
    assert len(with_siblings.sql) == 1
    assert "t-orders-archive" not in ctx.row_counts


def test_without_a_database_the_line_has_no_counts(with_siblings: None) -> None:
    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert "SIMILAR sales.orders ~ sales.orders_archive: 4 shared columns" in text


def test_siblings_can_be_turned_off(
    with_siblings: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_SIBLINGS", "false")

    assert "SIMILAR" not in tool.retrieve(_ctx(), "how is revenue calculated")


def test_tables_sharing_only_a_few_columns_are_not_siblings() -> None:
    table = {"id": "a", "columns": ["id", "name", "x1", "x2", "x3", "x4"]}
    other = {"id": "b", "columns": ["id", "name", "y1", "y2", "y3", "y4"]}

    assert siblings.find_siblings(table, [other]) == []


def test_a_lookup_copied_into_a_wide_table_is_not_a_sibling() -> None:
    lookup = {"id": "a", "columns": ["dept_code", "dept_name", "school", "head"]}
    wide = {
        "id": "b",
        "columns": ["dept_code", "dept_name", "school", "head"]
        + [f"measure_{i}" for i in range(10)],
    }

    assert siblings.find_siblings(lookup, [wide]) == []


def test_tables_of_unconnected_databases_are_not_offered() -> None:
    connected = ToolContext(
        connectors=[
            SimpleNamespace(database_name="a"),
            SimpleNamespace(database_name="b"),
        ]
    )

    assert tool._in_database(connected, {"database_name": "a"})
    assert not tool._in_database(connected, {"database_name": "gone"})
    assert tool._in_database(connected, {"name": "no_database_recorded"})


def test_a_single_connection_does_not_offer_another_databases_tables() -> None:
    connected = ToolContext(connectors=[SimpleNamespace(database_name="a")])

    assert tool._in_database(connected, {"database_name": "a"})
    assert not tool._in_database(connected, {"database_name": "gone"})
    assert tool._in_database(connected, {"name": "no_database_recorded"})


# --------------------------------------------------------------------------
# Certified definitions at answer time (#268)
# --------------------------------------------------------------------------


def test_certified_descriptions_and_definitions_are_marked(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    orders = {
        **ORDERS,
        "description_certified": True,
        "columns": [
            {**c, "description_certified": c["name"] == "cust_ref"}
            for c in ORDERS["columns"]
        ],
    }
    monkeypatch.setitem(TABLES, "t-orders", orders)
    monkeypatch.setattr(
        tool,
        "_get_candidates_information",
        lambda *a, **k: [{**REVENUE, "certified": True}],
    )

    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert "TABLE sales.orders — [certified] One row per order" in text
    assert "cust_ref INT — [certified] Who placed the order" in text
    assert (
        "ATTRIBUTE Revenue (of Order) — [certified] Money kept from paid orders" in text
    )


def test_a_certified_definition_comes_before_the_tables(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a wide catalog the limit cuts what comes last, so a certified
    definition placed after the tables was cut and never seen."""
    monkeypatch.setattr(
        tool,
        "_get_candidates_information",
        lambda *a, **k: [{**REVENUE, "certified": True}],
    )

    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert text.index("ATTRIBUTE Revenue") < text.index("TABLE sales.orders")


def test_a_clipped_join_route_can_be_retrieved_after_both_tables_were_shown(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    certified = {
        **REVENUE,
        "certified": True,
        "relevant_tables": [{"id": "t-orders"}, {"id": "t-customers"}],
    }
    monkeypatch.setattr(
        tool,
        "_get_candidates_information",
        lambda r, q, *a, **k: (
            [certified if q == "revenue and customers" else CUSTOMER_TERM]
            if r is SEMANTIC_STORE
            else []
        ),
    )
    ctx = _ctx()
    kept = [
        tool._definition_block(certified),
        tool._table_block(ORDERS, set(), False),
        tool._table_block(CUSTOMERS, set(), False),
    ]
    limit = sum(len(block or "") + 2 for block in kept) + len(tool._missed_line([], 1))
    monkeypatch.setattr(tool.config, "max_observation_chars", lambda: limit)
    first = tool.retrieve(ctx, "revenue and customers")

    assert "[certified]" in first
    assert set(ctx.seen_tables) == {"t-orders", "t-customers"}
    assert not any(line.startswith("JOIN ") for line in first.splitlines())
    assert not ctx.join_paths
    assert len(calls["join"]) == 1

    second = tool.retrieve(ctx, "customers")

    assert any(line.startswith("JOIN ") for line in second.splitlines())
    assert len(ctx.join_paths) == 1
    assert not tool.retrieve(ctx, "customers").startswith("JOIN ")
    assert len(calls["join"]) == 2


@pytest.mark.parametrize("already_deferred", [False, True])
def test_a_clipped_pair_does_not_starve_another_join_route(
    calls: dict, monkeypatch: pytest.MonkeyPatch, already_deferred: bool
) -> None:
    branch = {
        **ORDERS,
        "id": "t-branch",
        "name": "branch",
        "columns": [{**ORDERS["columns"][0], "id": "c-branch-id"}],
    }
    ctx = _ctx()
    ctx.seen_tables.update(
        {"t-customers": CUSTOMERS, "t-orders": ORDERS, "t-branch": branch}
    )
    if already_deferred:
        ctx.deferred_join_pairs = {
            frozenset(("t-customers", "t-orders")): 1,
            frozenset(("t-customers", "t-branch")): 1,
        }
    monkeypatch.setattr(tool, "_JOIN_PAIRS_PER_CALL", 1)
    monkeypatch.setattr(tool.config, "max_observation_chars", lambda: 250)
    monkeypatch.setattr(tool, "_resolve_tables", lambda *_: (["t-customers"], {}))
    find_path = tool.find_join_path

    def path_with_one_oversized_route(anchor: str, dest: str) -> list[dict]:
        hops = find_path(anchor, dest)
        if dest == "c-order-id":
            return [{**hops[0], "source_column": "x" * 500}]
        return hops

    monkeypatch.setattr(tool, "find_join_path", path_with_one_oversized_route)

    assert "not shown" in tool.retrieve(ctx, "customers")
    assert len(calls["join"]) == 1
    assert "JOIN crm.customers ↔ sales.branch" in tool.retrieve(ctx, "customers")
    assert len(calls["join"]) == 2


def test_an_uncertified_definition_still_follows_the_tables(calls: dict) -> None:
    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert text.index("TABLE sales.orders") < text.index("ATTRIBUTE Revenue")


def test_a_certified_definition_comes_before_an_uncertified_one(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Search ranked the uncertified definition first; the reviewed one leads."""
    gross = {**REVENUE, "id": "a-gross", "name": "Gross Revenue"}
    net = {**REVENUE, "id": "a-net", "name": "Net Revenue", "certified": True}
    monkeypatch.setattr(
        tool, "_get_candidates_information", lambda *a, **k: [gross, net]
    )

    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert text.index("ATTRIBUTE Net Revenue") < text.index("ATTRIBUTE Gross Revenue")


def test_the_certified_mark_is_not_part_of_a_definitions_name() -> None:
    """The text before the dash is read back as the name elsewhere."""
    block = tool._definition_block({**REVENUE, "certified": True})
    no_description = tool._definition_block(
        {**REVENUE, "description": "", "certified": True}
    )

    assert block.split("\n")[0].split(" — ")[0] == "ATTRIBUTE Revenue (of Order)"
    assert no_description.split("\n")[0] == "ATTRIBUTE Revenue (of Order) — [certified]"


def _described_customers(monkeypatch: pytest.MonkeyPatch) -> None:
    status = {
        "name": "status",
        "data_type": "TEXT",
        "description": "[attribute] Lifecycle stage of the customer.",
        "description_certified": True,
        "own_description": "Account status code.",
        "own_description_certified": False,
    }
    customers = {**CUSTOMERS, "columns": [CUSTOMERS["columns"][0], status]}
    monkeypatch.setattr(
        tool,
        "fetch_tables_by_ids",
        lambda ids: [customers for i in ids if i == customers["id"]],
    )


def test_a_column_shows_only_its_catalog_description_by_default(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TEXT_TO_SQL_REACT_ATTRIBUTE_DESCRIPTIONS")
    _described_customers(monkeypatch)

    text = tool.retrieve(_ctx(), "customer status")

    assert "— Account status code." in text
    assert "Lifecycle stage" not in text
    assert "[certified]" not in text


def test_the_flag_lets_a_column_show_its_attribute_description(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _described_customers(monkeypatch)

    text = tool.retrieve(_ctx(), "customer status")

    assert "[certified] [attribute] Lifecycle stage of the customer." in text
    assert "Account status code." not in text


# ----------------------------------------------------------------------
# Partition columns
# ----------------------------------------------------------------------

EVENTS = {
    "id": "t-events",
    "name": "events",
    "schema_name": "web",
    "database_name": "shop",
    "description": "One row per page view",
    "pk": ["event_id"],
    "partition_columns": ["event_day"],
    "columns": [
        {"name": "event_id", "data_type": "INT"},
        {"name": "page", "data_type": "TEXT", "description": "Page shown"},
        {"name": "visitor", "data_type": "INT"},
        {"name": "event_day", "data_type": "DATE", "description": "Day of the view"},
        {"name": "event_hour", "data_type": "INT"},
    ],
}
NOTE_ONE = (
    " [partition column: event_day — filter on it only when the question bounds "
    "this column's own values; never invent a filter or guess a value]"
)
NOTE_TWO = (
    " [partition columns: event_day, event_hour — filter on one only when the "
    "question bounds that column's own values; never invent a filter or guess a "
    "value]"
)


def test_a_full_block_states_the_partition_column_before_the_description() -> None:
    text = tool._table_block(EVENTS, set(), False)

    assert text.splitlines() == [
        f"TABLE web.events{NOTE_ONE} — One row per page view",
        "  event_id INT PRIMARY KEY",
        "  page TEXT — Page shown",
        "  visitor INT",
        "  event_day DATE — partition column; Day of the view",
        "  event_hour INT",
    ]


def test_several_partition_columns_are_all_listed_and_marked() -> None:
    table = {**EVENTS, "partition_columns": ["event_day", "event_hour"]}

    text = tool._table_block(table, set(), False)

    assert text.splitlines() == [
        f"TABLE web.events{NOTE_TWO} — One row per page view",
        "  event_id INT PRIMARY KEY",
        "  page TEXT — Page shown",
        "  visitor INT",
        "  event_day DATE — partition column; Day of the view",
        "  event_hour INT — partition column",
    ]


def test_the_note_stands_alone_when_the_table_has_no_description() -> None:
    table = {**EVENTS, "description": None}

    assert tool._table_block(table, set(), False).splitlines()[0] == (
        f"TABLE web.events{NOTE_ONE}"
    )


def test_the_note_is_not_clipped_with_a_long_description() -> None:
    table = {**EVENTS, "description": "word " * 100}

    header = tool._table_block(table, set(), False).splitlines()[0]

    assert header.startswith(f"TABLE web.events{NOTE_ONE} — word word")
    assert header.endswith("…")


def test_a_matched_partition_column_carries_both_marks() -> None:
    text = tool._table_block(EVENTS, {"event_day"}, False)

    assert (
        "  event_day DATE ← matches the query — partition column; Day of the view"
        in text.splitlines()
    )


def test_partition_names_match_columns_whatever_their_case() -> None:
    table = {**EVENTS, "partition_columns": ["EVENT_DAY"]}

    text = tool._table_block(table, set(), False)

    assert "  event_day DATE — partition column; Day of the view" in text.splitlines()


def test_a_shortened_block_states_and_keeps_the_partition_column() -> None:
    text = tool._short_table_block(EVENTS, set())

    assert text.splitlines() == [
        "TABLE web.events [partitioned by: event_day] — One row per page view "
        "(shortened to fit)",
        "  event_id INT PRIMARY KEY",
        "  event_day DATE",
        "  … 3 more columns not shown; retrieve web.events to see all of them",
    ]


def test_an_earlier_shown_block_states_the_partition_column() -> None:
    text = tool._table_block(EVENTS, {"event_day", "page"}, True)

    assert text.splitlines() == [
        "TABLE web.events [partitioned by: event_day] — One row per page view "
        "(shown earlier; matched columns only)",
        "  page TEXT — Page shown",
        "  event_day DATE — partition column; Day of the view",
    ]


def test_a_wide_table_shows_its_partition_column_like_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", "3")

    text = tool._table_block(EVENTS, {"visitor"}, False)

    assert text.splitlines() == [
        f"TABLE web.events{NOTE_ONE} — One row per page view",
        "  visitor INT ← matches the query",
        "  event_id INT PRIMARY KEY",
        "  event_day DATE — partition column; Day of the view",
        "  … 2 more columns not shown; retrieve with a narrower query to see them",
    ]


def test_the_matches_and_the_key_fill_the_cap_before_a_partition_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two matches and a cap of three leave one place, and the key takes it.

    The table line still names the partition column.
    """
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", "3")

    text = tool._table_block(EVENTS, {"page", "visitor"}, False)

    assert text.splitlines() == [
        f"TABLE web.events{NOTE_ONE} — One row per page view",
        "  page TEXT ← matches the query — Page shown",
        "  visitor INT ← matches the query",
        "  event_id INT PRIMARY KEY",
        "  … 2 more columns not shown; retrieve with a narrower query to see them",
    ]


def test_more_matches_than_the_cap_leave_out_the_partition_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", "2")
    table = {**EVENTS, "partition_columns": ["event_day", "event_hour"]}

    text = tool._table_block(table, {"page", "visitor", "event_id"}, False)

    shown = [line.split()[0] for line in text.splitlines()[1:-1]]
    assert shown == ["event_id", "page"]
    assert text.splitlines()[0].startswith(f"TABLE web.events{NOTE_TWO}")


#: A wide table with four partition columns and a reference to another table.
_WIDE = {
    **EVENTS,
    "partition_columns": ["p1", "p2", "p3", "p4"],
    "columns": [
        {"name": "event_id", "data_type": "INT"},
        {"name": "page", "data_type": "TEXT"},
        {"name": "visitor", "data_type": "INT", "semantic_fk": "crm.visitors.id"},
        {"name": "p1", "data_type": "INT"},
        {"name": "p2", "data_type": "INT"},
        {"name": "p3", "data_type": "INT"},
        {"name": "p4", "data_type": "INT"},
        {"name": "other", "data_type": "INT"},
    ],
}


def test_the_partition_columns_take_at_most_half_the_cap_before_the_references(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cap six: a match, the key, three partition columns, the reference."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", "6")

    text = tool._table_block(_WIDE, {"page"}, False)

    shown = [line.split()[0] for line in text.splitlines()[1:-1]]
    assert shown == ["page", "event_id", "p1", "p2", "p3", "visitor"]
    assert "2 more columns not shown" in text.splitlines()[-1]


def test_places_the_references_leave_go_to_the_remaining_partition_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", "7")

    text = tool._table_block(_WIDE, {"page"}, False)

    shown = [line.split()[0] for line in text.splitlines()[1:-1]]
    assert shown == ["page", "event_id", "p1", "p2", "p3", "p4", "visitor"]


def test_a_matched_partition_column_takes_a_place_as_a_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It counts as a match, so the partition share still has its places."""
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", "4")

    text = tool._table_block(_WIDE, {"p4"}, False)

    shown = [line.split()[0] for line in text.splitlines()[1:-1]]
    assert shown == ["p4", "event_id", "p1", "p2"]


def test_a_wide_table_without_the_field_hides_that_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", "3")
    table = {**EVENTS, "partition_columns": None}

    text = tool._table_block(table, {"visitor"}, False)

    assert text.splitlines() == [
        "TABLE web.events — One row per page view",
        "  visitor INT ← matches the query",
        "  event_id INT PRIMARY KEY",
        "  … 3 more columns not shown; retrieve with a narrower query to see them",
    ]


@pytest.mark.parametrize(
    "unset",
    [{}, {"partition_columns": None}, {"partition_columns": []}],
    ids=["no field", "not settled", "not partitioned"],
)
def test_a_table_without_partition_columns_renders_as_before(unset: dict) -> None:
    table = {
        key: value for key, value in EVENTS.items() if key != "partition_columns"
    } | unset

    assert tool._table_block(table, {"page"}, False).splitlines() == [
        "TABLE web.events — One row per page view",
        "  event_id INT PRIMARY KEY",
        "  page TEXT ← matches the query — Page shown",
        "  visitor INT",
        "  event_day DATE — Day of the view",
        "  event_hour INT",
    ]
    assert tool._short_table_block(table, {"page"}).splitlines() == [
        "TABLE web.events — One row per page view (shortened to fit)",
        "  event_id INT PRIMARY KEY",
        "  page TEXT ← matches the query",
        "  … 3 more columns not shown; retrieve web.events to see all of them",
    ]
    assert tool._table_block(table, {"page"}, True).splitlines() == [
        "TABLE web.events — One row per page view (shown earlier; matched columns only)",
        "  page TEXT — Page shown",
    ]


@pytest.mark.parametrize("stored", ["event_day", 7, {"event_day": True}])
def test_a_field_that_is_not_a_list_is_not_rendered(stored: object) -> None:
    table = {**EVENTS, "partition_columns": stored}

    assert "partition" not in tool._table_block(table, set(), False)


@pytest.mark.parametrize(
    "stored", [["gone_col"], ["gone_col", "also_gone"]], ids=["one", "two"]
)
def test_a_stored_name_that_is_no_longer_a_column_is_not_rendered(
    stored: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record can be older than the columns, which are current."""
    stale = {**EVENTS, "partition_columns": stored}
    plain = {key: value for key, value in EVENTS.items() if key != "partition_columns"}

    for matched in (set(), {"page"}, {"gone_col"}):
        assert tool._table_block(stale, matched, False) == tool._table_block(
            plain, matched, False
        )
        assert tool._short_table_block(stale, matched) == tool._short_table_block(
            plain, matched
        )
        assert tool._table_block(stale, matched, True) == tool._table_block(
            plain, matched, True
        )

    # Nor does it take a place among the columns of a wide table.
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_COLUMNS_PER_TABLE", "3")
    assert tool._table_block(stale, {"visitor"}, False) == tool._table_block(
        plain, {"visitor"}, False
    )


def test_of_two_stored_names_the_one_still_a_column_is_rendered() -> None:
    table = {**EVENTS, "partition_columns": ["gone_col", "event_hour"]}

    assert tool._table_block(table, set(), False).splitlines()[0] == (
        "TABLE web.events [partition column: event_hour — filter on it only when "
        "the question bounds this column's own values; never invent a filter or "
        "guess a value] — One row per page view"
    )


def test_a_table_given_without_columns_states_no_partition_column() -> None:
    table = {**EVENTS, "columns": []}

    assert tool._table_block(table, set(), False) == (
        "TABLE web.events — One row per page view"
    )


def test_retrieve_renders_the_partition_column_of_a_found_table(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(TABLES, "t-orders", {**ORDERS, "partition_columns": ["amount"]})
    ctx = _ctx()

    first = tool.retrieve(ctx, "how is revenue calculated")
    again = tool.retrieve(ctx, "order amount")

    note = (
        "[partition column: amount — filter on it only when the question bounds "
        "this column's own values; never invent a filter or guess a value]"
    )
    assert f"TABLE sales.orders {note} — One row per order" in first
    assert "  amount REAL — partition column" in first.splitlines()
    assert (
        "TABLE sales.orders [partitioned by: amount] — One row per order "
        "(shown earlier; matched columns only)\n"
        "  amount REAL — partition column"
    ) in again


def test_retrieve_is_unchanged_for_tables_without_the_field(calls: dict) -> None:
    text = tool.retrieve(_ctx(), "how is revenue calculated")

    assert "partition" not in text
    assert (
        "TABLE sales.orders — One row per order\n  order_id INT PRIMARY KEY\n" in text
    )


def test_the_partition_columns_take_precedence_over_the_not_useful_flag() -> None:
    table = {
        **EVENTS,
        "columns": [
            {"name": "event_id", "data_type": "INT"},
            {"name": "event_day", "data_type": "DATE", "is_not_useful": True},
            {"name": "event_hour", "data_type": "INT", "is_not_useful": True},
        ],
    }

    kept = tool._without_flagged_columns(table)

    assert [c["name"] for c in kept["columns"]] == ["event_id", "event_day"]


def test_a_partition_column_flagged_not_useful_is_still_shown(
    calls: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The flag drops a column from the table, but not one the table line names."""
    flagged = {"name": "load_day", "data_type": "DATE", "is_not_useful": True}
    other = {"name": "rtype", "data_type": "TEXT", "is_not_useful": True}
    customers = {
        **CUSTOMERS,
        "partition_columns": ["load_day"],
        "columns": [*CUSTOMERS["columns"], flagged, other],
    }
    monkeypatch.setattr(
        tool,
        "fetch_tables_by_ids",
        lambda ids: [customers for i in ids if i == customers["id"]],
    )
    ctx = _ctx()

    text = tool.retrieve(ctx, "customer status")

    assert (
        "TABLE crm.customers [partition column: load_day — filter on it only when "
        "the question bounds this column's own values; never invent a filter or "
        "guess a value]"
    ) in text
    assert "  load_day DATE — partition column" in text.splitlines()
    assert "rtype" not in text
    assert [c["name"] for c in ctx.seen_tables["t-customers"]["columns"]] == [
        "customer_id",
        "status",
        "load_day",
    ]
