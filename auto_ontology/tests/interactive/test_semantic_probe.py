# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

from auto_ontology.retrieval.interactive import clarify, semantic_probe
from auto_ontology.retrieval.interactive.coordinator import create_session

_ATTRIBUTES = [("Customer id", "attr-customer"), ("Order total", "attr-total")]
_CONTEXTS = {
    "attr-customer": {"attr_name": "Customer id", "table_id": "t-customers"},
    "attr-total": {"attr_name": "Order total", "table_id": "t-orders"},
}


def _edge(column: str, kind: str = "declared") -> dict[str, str]:
    return {
        "kind": kind,
        "source_table_id": "t-orders",
        "source_table": "orders",
        "source_column": column,
        "target_table_id": "t-customers",
        "target_table": "customers",
        "target_column": "id",
    }


@pytest.fixture
def catalog(monkeypatch):
    edges: list[dict[str, str]] = []
    seen: dict[str, object] = {}

    def fetch_edges(table_ids):
        seen["tables"] = sorted(table_ids)
        return edges

    monkeypatch.setattr(
        semantic_probe,
        "fetch_attr_column_contexts",
        lambda ids, database_name: {i: _CONTEXTS[i] for i in ids if i in _CONTEXTS},
    )
    monkeypatch.setattr(semantic_probe, "fetch_direct_join_edges", fetch_edges)
    return edges, seen


def test_a_single_key_between_two_matched_tables_is_settled(catalog):
    edges, seen = catalog
    edges.append(_edge("customer_id"))

    text = semantic_probe.join_relationships(_ATTRIBUTES, "shop")

    assert seen == {"tables": ["t-customers", "t-orders"]}
    assert text == (
        "- 'Order total' (orders) and 'Customer id' (customers): one relationship, "
        "orders.customer_id = customers.id"
    )


def test_two_keys_between_the_same_tables_are_reported_as_a_choice(catalog):
    edges, _ = catalog
    edges.extend(
        [_edge("billing_customer_id"), _edge("shipping_customer_id", "semantic")]
    )

    text = semantic_probe.join_relationships(_ATTRIBUTES, "shop")

    assert "can be related in 2 ways" in text
    assert "orders.billing_customer_id = customers.id" in text
    assert "orders.shipping_customer_id = customers.id" in text


def test_attributes_on_one_table_need_no_join_lookup(catalog):
    _, seen = catalog
    attributes = [_ATTRIBUTES[0], ("Client id", "attr-customer")]

    assert semantic_probe.join_relationships(attributes, "shop") == ""
    assert seen == {}


def test_matched_attributes_keep_column_attribute_hits_in_this_database(
    monkeypatch, catalog
):
    monkeypatch.setattr(
        semantic_probe,
        "_meaning_hits",
        lambda ctx, query, labels: [
            {"id": "attr-total", "label": "ColumnAttribute"},
            {"id": "attr-elsewhere", "label": "ColumnAttribute"},
            {"id": "attr-total", "label": "ColumnAttribute"},
        ],
    )

    assert semantic_probe.matched_attributes("Total by customer", "shop") == [
        ("Order total", "attr-total")
    ]


_HITS = [{"id": "c-margin", "label": "Column"}]


def test_definitions_render_the_whole_question_and_clip_it(monkeypatch):
    asked: list[str] = []

    def render(ctx, query, hits, *, catalog_only):
        assert catalog_only
        asked.append(query)
        return "TERM margin: revenue minus cost\n" + "x" * 9000

    monkeypatch.setattr(semantic_probe, "render_hits", render)

    text = semantic_probe.semantic_definitions("Margin by region", "db", _HITS)

    assert asked == ["Margin by region"]
    assert text.startswith("TERM margin: revenue minus cost")
    assert len(text) <= semantic_probe._MAX_DEFINITION_CHARS


def test_no_hits_give_no_definitions(monkeypatch):
    monkeypatch.setattr(
        semantic_probe,
        "render_hits",
        lambda ctx, query, hits, **kwargs: "No matches for 'x'.",
    )

    assert semantic_probe.semantic_definitions("x", "db", []) == ""
    assert semantic_probe.semantic_definitions("x", "db", _HITS) == ""


def _frames(monkeypatch, tables: list[dict], columns: list[dict]) -> list[list[str]]:
    asked: list[list[str]] = []

    def fetch(ids):
        asked.append(ids)
        return pd.DataFrame(tables), pd.DataFrame(columns), "cyber"

    monkeypatch.setattr(semantic_probe, "fetch_tables_and_columns_by_node_ids", fetch)
    return asked


def test_descriptions_show_the_matched_columns_whole(monkeypatch):
    long = "JSONB column.\n" + "\n".join(f"field_{i}: BIGINT." for i in range(40))
    monkeypatch.setattr(
        semantic_probe,
        "fetch_attr_column_contexts",
        lambda ids, database_name: {"attr-code": {"col_id": "c-code"}},
    )
    asked = _frames(
        monkeypatch,
        [
            {
                "id": "t-markets",
                "table_name": "markets",
                "description": "Platforms.",
                "database_name": "cyber",
            }
        ],
        [
            {
                "id": "c-compliance",
                "table_name": "markets",
                "column_name": "platform_compliance",
                "data_type": "jsonb",
                "description": long,
                "database_name": "cyber",
            },
            {
                "id": "c-code",
                "table_name": "markets",
                "column_name": "PlatCode",
                "data_type": "text",
                "description": "Platform key.",
                "database_name": "cyber",
            },
            {
                "id": "c-other",
                "table_name": "markets",
                "column_name": "PlatName",
                "data_type": "text",
                "description": "Unmatched.",
                "database_name": "cyber",
            },
        ],
    )
    hits = [
        {"id": "c-compliance", "label": "Column"},
        {"id": "attr-code", "label": "ColumnAttribute"},
        {"id": "t-markets", "label": "Table"},
    ]

    text = semantic_probe.matched_descriptions(hits, "cyber")

    assert asked == [["t-markets", "c-compliance", "c-code"]]
    assert text.startswith("- TABLE markets: Platforms.\n")
    assert (
        "- markets.platform_compliance (jsonb): JSONB column.\n"
        "    (platform_compliance->>'field_0')::bigint BIGINT"
    ) in text
    assert "(platform_compliance->>'field_39')::bigint BIGINT" in text
    assert "- markets.PlatCode (text): Platform key." in text
    assert "Unmatched." not in text


def test_descriptions_leave_out_other_databases_and_empty_ones(monkeypatch):
    _frames(
        monkeypatch,
        [],
        [
            {
                "id": "c-a",
                "table_name": "t",
                "column_name": "a",
                "data_type": "text",
                "description": "Elsewhere.",
                "database_name": "other",
            },
            {
                "id": "c-b",
                "table_name": "t",
                "column_name": "b",
                "data_type": "text",
                "description": None,
                "database_name": "cyber",
            },
        ],
    )
    hits = [{"id": "c-a", "label": "Column"}, {"id": "c-b", "label": "Column"}]

    assert semantic_probe.matched_descriptions(hits, "cyber") == ""


def test_no_matched_columns_or_tables_need_no_lookup(monkeypatch):
    asked = _frames(monkeypatch, [], [])

    assert (
        semantic_probe.matched_descriptions([{"id": "x", "label": "Term"}], "db") == ""
    )
    assert asked == []


def _session():
    return create_session(
        session_id="s1",
        task_id="t1",
        db_name="shop",
        db_schema="",
        external_kb="[]",
        question="Total by customer",
        data_retriever=None,
        semantic_retriever=None,
        connectors=[],
    )


@pytest.fixture
def decide(monkeypatch):
    prompts: list[str] = []
    probes: list[str] = []
    monkeypatch.setattr(clarify, "ground_question_in_kb", lambda *args: ("", {}))

    def probe(question, db_name):
        probes.append(question)
        return "SEMANTIC BLOCK\n\n"

    def invoke(llm, prompt):
        prompts.append(prompt)
        return "PROCEED"

    monkeypatch.setattr(clarify, "semantic_context", probe)
    monkeypatch.setattr(clarify, "safe_invoke_text", invoke)
    return prompts, probes


def test_the_probe_feeds_the_decide_prompt_once_per_question(decide):
    prompts, probes = decide
    session = _session()

    assert clarify.should_clarify(session, llm=None) == (False, None)
    clarify.should_clarify(session, llm=None)

    assert probes == ["Total by customer"]
    assert all(
        "SEMANTIC BLOCK\n\nClarification questions you can still ask" in p
        for p in prompts
    )
    assert "Terms not found in the database schema" not in prompts[0]
