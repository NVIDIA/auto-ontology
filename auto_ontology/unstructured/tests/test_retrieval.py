# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from unittest.mock import Mock

import numpy as np
import pytest

from auto_ontology.unstructured import extraction, ontology, retrieval
from auto_ontology.unstructured.tests.conftest import (
    make_claim,
    make_def,
    make_passage,
    orthogonal_vectors,
    patch_embed,
)
from auto_ontology.utils.embedding import EmbedParams


Row = tuple[str, str, ontology.Extraction]
Typed = tuple[str, ontology.Kind]


def _def(sid: str, text: str, term: str, kind: ontology.Kind = "metric") -> Row:
    return (sid, text, make_def(term, kind, term, text))


def _rel(sid: str, text: str, s: Typed, p: ontology.Predicate, o: Typed) -> Row:
    return (sid, text, make_claim(s, p, o, text))


def _build(
    mp: pytest.MonkeyPatch,
    invoke: Mock,
    items: list[Row],
    vecs: dict[str, list[float]] | None = None,
) -> ontology.Draft:
    invoke.side_effect = [ext for _, _, ext in items]
    if vecs is not None:
        patch_embed(mp, orthogonal_vectors(vecs, dim=len(next(iter(vecs.values())))))
    return extraction.compile_draft([make_passage(s, t) for s, t, _ in items])


def _axes(*names: str) -> dict[str, list[float]]:
    d = len(names) + 1
    return {n: [float(i == j) for j in range(d)] for i, n in enumerate(names)}


def _g(draft: ontology.Draft, q: str, qv: np.ndarray | None = None) -> list[str]:
    return [r.source_id for r in retrieval.graph_candidates(draft, q, query_vector=qv)]


def test_ppr_ranks_two_hop_bridge_and_downweights_generic_terms(
    models: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    invoke, _ = models
    a, b, g = ("Alpha", "policy"), ("Bridge", "policy"), ("Gamma", "metric")
    gens = [
        _def(f"a_gen_{i:02d}.md", f"Platform {i}.", "Platform", "system")
        for i in range(16)
    ]
    items = [
        _rel("ab.md", "Alpha governs Bridge.", a, "governs", b),
        _rel("bc.md", "Bridge defines Gamma.", b, "defines", g),
        _def("z_c_only.md", "Gamma is capped at 90 days.", "Gamma"),
        *gens,
    ]
    draft = _build(
        monkeypatch, invoke, items, _axes("Alpha", "Bridge", "Gamma", "Platform")
    )
    order = _g(draft, "How does Alpha run on Platform?")
    assert "z_c_only.md" in order and order.index("z_c_only.md") < order.index(
        "a_gen_00.md"
    )

    commons = [
        _def(f"a_c_{i}.md", f"Common {i}.", "Common", "concept") for i in range(8)
    ]
    spec = _build(
        monkeypatch,
        invoke,
        [*commons, _def("z_rare.md", "Rare Metric quarterly.", "Rare Metric")],
        _axes("Common", "Rare Metric"),
    )
    assert _g(spec, "Common and Rare Metric")[0] == "z_rare.md"


def test_dense_linking_and_synonymy_edges(
    models: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    invoke, _ = models
    dense = _build(
        monkeypatch,
        invoke,
        [
            _def("retention.md", "Retention Rate tracks buyers.", "Retention Rate"),
            _def("warehouse.md", "Warehouse tracks slots.", "Warehouse"),
        ],
        {
            "Retention Rate": [1.0, 0.0, 0.0],
            "Warehouse": [0.0, 1.0, 0.0],
            "keep existing buyers": [0.95, 0.0, 0.31225],
            "unrelated topic": [0.4, 0.0, 0.9165],
        },
    )
    assert _g(dense, "keep existing buyers") == ["retention.md"]
    assert _g(dense, "unrelated topic") == []

    syn = _build(
        monkeypatch,
        invoke,
        [
            _def("churn.md", "Churn Rate tracks lost.", "Churn Rate"),
            _def("attrition.md", "Attrition tracks cancels.", "Attrition"),
            _def("inventory.md", "Inventory tracks stock.", "Inventory"),
        ],
        {
            "Churn Rate": [1.0, 0.0, 0.0, 0.0],
            "Attrition": [0.9, 0.43589, 0.0, 0.0],
            "Inventory": [0.0, 0.0, 1.0, 0.0],
        },
    )
    assert not syn.relationships
    assert _g(syn, "Churn Rate", np.array([0.0, 0.0, 0.0, 1.0])) == [
        "churn.md",
        "attrition.md",
    ]


def test_synonymy_edges_cap_top_five_and_match_across_block_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 8 unit vectors all within cosine >= 0.85 of vector 0.
    angles = np.linspace(0.0, 0.4, 8)
    matrix = np.column_stack([np.cos(angles), np.sin(angles)])
    indices = list(range(len(angles)))

    full = retrieval._synonymy_edges(indices, matrix)
    monkeypatch.setattr(retrieval, "_SYNONYMY_BLOCK_SIZE", 3)
    blocked = retrieval._synonymy_edges(indices, matrix)
    assert blocked == full
    # Node 0 is closest to nodes 1..5; node 7 is farthest from 0 and not in 0's top-5.
    assert (0, 1) in blocked
    assert (0, 5) in blocked
    assert (0, 7) not in blocked


def test_old_draft_without_term_vectors_falls_back_to_lexical_seeding(
    models: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    invoke, embed = models
    pol, cust = ("Renewal Policy", "policy"), ("Active Customer", "concept")
    draft = _build(
        monkeypatch,
        invoke,
        [
            _rel(
                "policy.md",
                "Renewal Policy defines Active Customer.",
                pol,
                "defines",
                cust,
            ),
            _def(
                "glossary.md",
                "Active Customer is a paid account.",
                "Active Customer",
                "concept",
            ),
        ],
    )
    payload = json.loads(draft.model_dump_json())
    for term in payload["terms"]:
        term.pop("vector", None)
    legacy = ontology.Draft.model_validate_json(json.dumps(payload))
    assert all(term.vector is None for term in legacy.terms)

    embed.reset_mock()
    monkeypatch.setattr(
        retrieval, "get_embed_params", lambda: EmbedParams("other", "local")
    )
    hits = retrieval.search(legacy, "Renewal Policy", mode="graph", rerank=False)
    assert [h.reference.source_id for h in hits] == ["policy.md", "glossary.md"]
    for q in ("How many active customers churned?", "is_active_customer"):
        assert "glossary.md" in _g(legacy, q)
    embed.assert_not_called()


def test_search_context_returns_expected_triples(
    models: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    invoke, _ = models
    p, c, g = ("Policy", "policy"), ("Customer", "concept"), ("Grace", "policy")
    draft = _build(
        monkeypatch,
        invoke,
        [
            _rel("p1.md", "Policy defines Customer.", p, "defines", c),
            _rel("p2.md", "Customer uses Grace.", c, "uses", g),
            _rel("p3.md", "Policy governs Grace.", p, "governs", g),
            _def("unrelated.md", "Snacks on Fridays.", "Snacks", "concept"),
        ],
        _axes("Policy", "Customer", "Grace", "Snacks"),
    )
    ctx = retrieval.search_context(draft, "Policy", mode="graph", limit=2, rerank=False)
    assert [x.reference.source_id for x in ctx.passages] == ["p1.md", "p3.md"]
    by_id = {term.id: term.name for term in ctx.terms}
    assert set(by_id.values()) == {"Policy", "Customer", "Grace"}
    triples = {
        (by_id[e.subject_id], e.predicate, by_id[e.object_id])
        for e in ctx.relationships
    }
    assert triples == {
        ("Policy", "defines", "Customer"),
        ("Policy", "governs", "Grace"),
        ("Customer", "uses", "Grace"),
    }
    empty = ontology.SearchContext(passages=[], terms=[], relationships=[])
    assert retrieval.search_context(draft, "none", mode="graph", rerank=False) == empty


def test_vector_graph_keyword_hybrid_single_embed_and_model_check(
    compiled: tuple[ontology.Draft, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    draft, embed = compiled
    embed.reset_mock()
    kw = retrieval.search(draft, "activeCustomer", mode="keyword", rerank=False)
    assert kw[0].reference.source_id == "trial.py"
    embed.assert_not_called()

    graph = retrieval.search(
        draft, "Renewal Policy", mode="graph", limit=4, rerank=False
    )
    assert [h.reference.source_id for h in graph] == [
        "policy.md",
        "sales.py",
        "trial.py",
        "glossary.md",
    ]
    embed.assert_called_once()

    embed.reset_mock()
    embed.side_effect = None
    embed.return_value = [[1, 0]]
    vec = retrieval.search(
        draft, "Renewal Policy", mode="vector", limit=1, rerank=False
    )
    assert vec[0].reference.source_id == "products.md"
    assert embed.call_args.args[-1] == "query"

    embed.reset_mock()
    rank = Mock(side_effect=lambda _q, hits, *, top_n, **_: hits[:top_n])
    monkeypatch.setattr(retrieval, "rerank_hits", rank)
    hybrid = retrieval.search(draft, "Renewal Policy", limit=2)
    embed.assert_called_once()
    assert embed.call_args.args[0] == ["Renewal Policy"]
    assert embed.call_args.args[-1] == "query"
    assert hybrid[0].reference.source_id == "policy.md" and len(hybrid) == 2
    assert {i["ref"].source_id for i in rank.call_args.args[1]} == {
        p.reference.source_id for p in draft.passages
    }
    assert (
        retrieval.GENERATORS["vector"](draft, "Renewal Policy")[0].source_id
        == "products.md"
    )
    assert (
        retrieval.GENERATORS["graph"](draft, "Renewal Policy")[0].source_id
        == "policy.md"
    )

    embed.reset_mock()
    other = EmbedParams("other", "local")
    monkeypatch.setattr(retrieval, "get_embed_params", lambda: other)
    with pytest.raises(ValueError, match="Set EMBED_MODEL"):
        retrieval.search(draft, "Active Customer", rerank=False)
    embed.assert_not_called()


def test_search_returns_every_passage_field(
    compiled: tuple[ontology.Draft, Mock],
) -> None:
    draft, _ = compiled
    path = ["Explanation", "Explanation > Planning"]
    draft.passages[3] = draft.passages[3].model_copy(update={"sections": path})
    [hit] = retrieval.search(
        draft, "activeCustomer", mode="keyword", limit=1, rerank=False
    )
    assert hit.reference.source_id == "trial.py" and hit.sections == path
