# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_ontology.retrieval.interactive import clarify, semantic_probe
from auto_ontology.retrieval.interactive.coordinator import create_session

_HITS = [
    ("customer", "Customer id (customer)", 0.2, "attr-customer"),
    ("order total", "Order total (order)", 0.2, "attr-total"),
]
_CONTEXTS = {
    "attr-customer": {"table_id": "t-customers"},
    "attr-total": {"table_id": "t-orders"},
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


def test_a_single_key_between_two_term_tables_is_settled(catalog):
    edges, seen = catalog
    edges.append(_edge("customer_id"))

    text = semantic_probe.join_relationships(_HITS, "shop")

    assert seen == {"tables": ["t-customers", "t-orders"]}
    assert text == (
        "- 'order total' (orders) and 'customer' (customers): one relationship, "
        "orders.customer_id = customers.id"
    )


def test_two_keys_between_the_same_tables_are_reported_as_a_choice(catalog):
    edges, _ = catalog
    edges.extend(
        [_edge("billing_customer_id"), _edge("shipping_customer_id", "semantic")]
    )

    text = semantic_probe.join_relationships(_HITS, "shop")

    assert "can be related in 2 ways" in text
    assert "orders.billing_customer_id = customers.id" in text
    assert "orders.shipping_customer_id = customers.id" in text


def test_terms_on_one_table_need_no_join_lookup(catalog):
    _, seen = catalog
    hits = [_HITS[0], ("client", "Customer id", 0.3, "attr-customer")]

    assert semantic_probe.join_relationships(hits, "shop") == ""
    assert seen == {}


def test_definitions_skip_terms_with_no_match_and_clip_long_ones(monkeypatch):
    found = {"margin": "TERM margin: revenue minus cost\n" + "x" * 2000}
    monkeypatch.setattr(
        semantic_probe,
        "information",
        lambda ctx, term: found.get(term, f"No matches for {term!r}."),
    )

    text = semantic_probe.semantic_definitions(["margin", "unknown", "margin"], "db")

    assert text.startswith('"margin":\nTERM margin: revenue minus cost')
    assert "unknown" not in text
    assert len(text) < 800


def _session(**kwargs):
    defaults = dict(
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
    defaults.update(kwargs)
    return create_session(**defaults)


@pytest.fixture
def decide(monkeypatch):
    prompts: list[str] = []
    probes: list[list[str]] = []
    monkeypatch.setattr(
        clarify,
        "_find_unresolvable_entities",
        lambda *args, **kwargs: ([("margin", None)], _HITS, "", set(), {}, set(), []),
    )

    def probe(terms, hits, db_name):
        probes.append(list(terms))
        return "SEMANTIC BLOCK\n\n"

    def invoke(llm, prompt):
        prompts.append(prompt)
        return "PROCEED"

    monkeypatch.setattr(clarify, "semantic_context", probe)
    monkeypatch.setattr(clarify, "safe_invoke_text", invoke)
    return prompts, probes


def test_the_decide_prompt_is_unchanged_without_the_probe(decide):
    prompts, probes = decide

    assert clarify.should_clarify(_session(), llm=None) == (False, None)

    assert probes == []
    assert "SEMANTIC BLOCK" not in prompts[0]
    assert "None\n\nClarification questions you can still ask" in prompts[0]


def test_the_probe_feeds_the_decide_prompt_once_per_question(decide):
    prompts, probes = decide
    session = _session(semantic_probe=True)

    clarify.should_clarify(session, llm=None)
    clarify.should_clarify(session, llm=None)

    assert probes == [["margin", "customer", "order total"]]
    assert all(
        "SEMANTIC BLOCK\n\nClarification questions you can still ask" in p
        for p in prompts
    )
