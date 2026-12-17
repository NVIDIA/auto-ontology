# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from auto_ontology.unstructured.tests.conftest import make_passage

from auto_ontology.unstructured import extraction, sources
from auto_ontology.unstructured.evaluation import Cases, Target, _score, evaluate


def test_evaluation_scores_modes_all_recall_and_dedup(
    tmp_path: Path, models: tuple[Mock, Mock]
) -> None:
    (tmp_path / "policy.md").write_text(
        "# Renewal\n\nActive Customer means a paid invoice in 90 days.\n"
        "\n## Grace Period\n\nTen days.\n",
        "utf-8",
    )
    (tmp_path / "rules.py").write_text(
        "def is_active_customer(days):\n    return days <= 90\n", "utf-8"
    )
    (tmp_path / "other.md").write_text("Product catalogue.\n", "utf-8")
    draft = extraction.compile_draft(
        sources.read_passages(tmp_path, list(tmp_path.iterdir()))
    )
    rel = [
        {"source_id": "policy.md", "quote": "paid invoice"},
        {"source_id": "rules.py", "symbol": "is_active_customer"},
        {"source_id": "missing.md"},
        {"source_id": "policy.md", "section": "Grace Period"},
    ]
    c2 = {"question": "product catalogue", "relevant": [{"source_id": "other.md"}]}
    cases = Cases.model_validate(
        {"cases": [{"question": "active customer rule", "relevant": rel}, c2]}
    )
    report = evaluate(
        draft, cases, modes=("keyword", "keyword", "graph"), limit=2, rerank=False
    )
    assert [s.mode for s in report.scores] == ["keyword", "graph"]
    scores = {s.mode: s for s in report.scores}
    kw = scores["keyword"]
    assert kw.recall == pytest.approx((3 / 4 + 1.0) / 2)
    assert kw.all_recall == pytest.approx(0.5)
    assert kw.precision == pytest.approx((1.0 + 0.5) / 2)
    assert kw.mrr == 1.0 and kw.ndcg == 1.0
    assert scores["graph"].recall == 0.0
    assert report.results[0].first_relevant == {"keyword": 1, "graph": None}
    assert [t.source_id for t in report.unmatched] == ["missing.md"]
    with pytest.raises(ValueError):
        Cases.model_validate(
            {"cases": [{"question": "  ", "relevant": [{"source_id": "policy.md"}]}]}
        )


def test_example_corpus_labels_resolve(models: tuple[Mock, Mock]) -> None:
    root = Path(__file__).parents[3] / "docs" / "examples" / "unstructured-ontology"
    paths = [p for p in root.rglob("*") if p.suffix in {".md", ".py"}]
    draft = extraction.compile_draft(sources.read_passages(root, paths))
    cases = Cases.model_validate(
        yaml.safe_load((root / "cases.yaml").read_text(encoding="utf-8"))
    )
    report = evaluate(draft, cases, modes=("keyword", "graph"), rerank=False)
    assert report.unmatched == []
    names = {term.name for term in draft.terms}
    assert {"Annual Contract Value", "Subscription", "Renewal Policy"} <= names
    acv = next(t for t in draft.terms if t.name == "Annual Contract Value")
    assert {a.name for a in acv.attributes} == {"owner", "tags"}


def test_section_matching_and_split_path_resolution(
    tmp_path: Path, models: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    psg = sources.Passage(
        reference=sources.Reference("document", "a.md", "L1-L2", "r"),
        text="# Explanation\nbody",
        section="Explanation",
        sections=["Explanation", "Explanation > Planning"],
    )
    for sec, ok in [
        ("Plan", False),
        ("Explain", False),
        ("Explanation", True),
        ("Planning", True),
        ("Explanation > Planning", True),
    ]:
        assert Target(source_id="a.md", section=sec).matches(psg) is ok

    monkeypatch.setattr(sources, "_MAX_CHARS", 120)
    doc = tmp_path / "acv.md"
    doc.write_text(
        "# Annual Contract Value\n\n"
        + ("ACV measures recurring subscription revenue. " * 4)
        + "\n\n## Exclusions\n\nOne-time setup fees are excluded.\n",
        encoding="utf-8",
    )
    draft = extraction.compile_draft(sources.read_passages(tmp_path, [doc]))
    tgt = {"source_id": "acv.md", "section": "Annual Contract Value > Exclusions"}
    cases = Cases.model_validate(
        {"cases": [{"question": "one-time setup fees excluded", "relevant": [tgt]}]}
    )
    report = evaluate(draft, cases, modes=("keyword",), limit=2, rerank=False)
    assert report.unmatched == [] and report.scores[0].recall == 1.0


def test_ndcg_never_penalizes_finding_overlapping_labels_sooner() -> None:
    both = make_passage("a.md", "alpha beta")
    first_only = make_passage("a.md", "alpha")
    targets = [Target(source_id="a.md"), Target(source_id="a.md", quote="beta")]

    sooner = _score([both, first_only], targets, limit=2)[4]
    later = _score([first_only, both], targets, limit=2)[4]
    assert sooner == 1.0 and sooner >= later
