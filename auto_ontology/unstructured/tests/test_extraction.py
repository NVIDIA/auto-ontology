# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextvars
import json
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from auto_ontology.server.model_interchange.schemas import ModelTerm
from auto_ontology.unstructured import extraction, ontology, sources
from auto_ontology.unstructured.sources import Passage
from auto_ontology.unstructured.tests.conftest import (
    empty_extraction,
    make_claim,
    make_def,
    make_passage,
)
from auto_ontology.utils.embedding import EmbedParams


def test_compiles_supported_terms_and_keeps_original_glossary_ids_and_evidence(
    compiled: tuple[ontology.Draft, Mock],
) -> None:
    draft, _ = compiled
    assert draft.status == "draft"
    by_name = {t.name: t for t in draft.terms}
    symbols = [t for t in draft.terms if t.kind == "code_symbol"]
    assert len({t.id for t in symbols}) == 2
    assert all(t.suggested_glossary_term_id is None for t in symbols)
    customer, policy = by_name["Active Customer"], by_name["Renewal Policy"]
    assert customer.suggested_glossary_term_id == "customer-id"
    assert policy.suggested_glossary_term_id is None and not policy.definitions
    assert {d.description for d in customer.definitions} == {
        "A paying account",
        "Defined by Renewal Policy",
    }
    assert len(draft.relationships) == 3
    ev = draft.relationships[0].evidence[0]
    excerpt = draft.read(ev.reference)
    assert excerpt is not None and ev.quote in excerpt.text
    assert draft.read(replace(ev.reference, revision="different")) is None


def test_term_vectors_reused_on_unchanged_rebuild_and_code_symbols_unembedded(
    tmp_path: Path, models: tuple[Mock, Mock]
) -> None:
    invoke, embed = models
    (tmp_path / "acv.md").write_text(
        "---\ntitle: Annual Contract Value\naliases: [ACV]\n---\n"
        "Annual Contract Value measures recurring revenue.\n"
    )
    src = "def compute_acv(amount):\n    return amount"
    (tmp_path / "calc.py").write_text(src + "\n")
    passages = sources.read_passages(tmp_path, sorted(tmp_path.iterdir()))
    claim = make_claim(
        ("compute_acv", "code_symbol"), "implements", ("ACV", "metric"), src
    )
    invoke.side_effect = lambda _l, msgs, _s: (
        claim if "compute_acv" in msgs[-1].content else empty_extraction()
    )
    draft = extraction.compile_draft(passages)
    by_name = {t.name: t for t in draft.terms}
    acv = by_name["Annual Contract Value"]
    assert acv.vector is not None and by_name["compute_acv"].vector is None
    assert "Annual Contract Value; ACV" in embed.call_args.args[0]
    assert "compute_acv" not in embed.call_args.args[0]

    embed.reset_mock()
    rebuilt = extraction.compile_draft(draft.passages, previous=draft)
    embed.assert_not_called()
    assert {t.name: t.vector for t in rebuilt.terms}[acv.name] == acv.vector

    extra = make_passage("grace.md", "Grace Period lasts ten days.")
    grace_def = make_def("Grace Period", "policy", "Ten-day window", extra.text)
    invoke.side_effect = lambda _l, msgs, _s: (
        grace_def if "Grace Period" in msgs[-1].content else empty_extraction()
    )
    embed.reset_mock()
    updated = extraction.compile_draft([*draft.passages, extra], previous=draft)
    assert [c.args[0] for c in embed.call_args_list] == [
        [extra.retrieval_text],
        ["Grace Period"],
    ]
    vecs = {t.name: t.vector for t in updated.terms}
    assert vecs[acv.name] == acv.vector and vecs["Grace Period"] is not None


def test_incremental_reuses_moved_code_and_refreshes_changed_and_deleted_evidence(
    compiled: tuple[ontology.Draft, Mock],
    passage: Callable[..., Passage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous, embed = compiled
    old = next(p for p in previous.passages if p.reference.source_id == "sales.py")
    moved = Passage(
        reference=replace(old.reference, locator="L8-L9", revision="next"),
        text=old.text,
        symbol=old.symbol,
    )
    defn = "Active Customer means an account with a posted invoice."
    changed = passage("glossary.md", defn)
    changed.reference = replace(changed.reference, revision="next")
    invoke = Mock(return_value=make_def("Active Customer", "metric", "Posted", defn))
    monkeypatch.setattr(extraction, "invoke_with_structured_output", invoke)
    embed.reset_mock()
    embed.side_effect = None
    embed.return_value = [[0, 1]]

    draft = extraction.compile_draft(
        [changed, moved],
        glossary=[ModelTerm(id="current-id", name="Active Customer")],
        previous=previous,
    )
    invoke.assert_called_once()
    assert json.loads(invoke.call_args.args[1][-1].content)["text"] == defn
    assert embed.call_args_list[0].args[0] == [changed.retrieval_text]
    assert draft.passages[1].vector == old.vector
    assert {t.name for t in draft.terms} == {"Active Customer", "qualifies"}
    customer = next(t for t in draft.terms if t.name == "Active Customer")
    assert customer.suggested_glossary_term_id == "current-id"
    assert [d.quote for d in customer.definitions] == [defn]
    assert draft.relationships[0].evidence[0].reference == moved.reference
    assert draft.read(old.reference) is None

    invoke.reset_mock()
    embed.reset_mock()
    rebuilt = extraction.compile_draft(draft.passages, previous=draft)
    assert rebuilt.passages == draft.passages
    assert extraction.compile_draft([], previous=draft).passages == []
    invoke.assert_not_called()
    embed.assert_not_called()


@pytest.mark.parametrize("role", ["extraction", "embedding"])
def test_incremental_invalidates_only_the_changed_model(
    compiled: tuple[ontology.Draft, Mock], monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    previous, embed = compiled
    old = previous.passages[0]
    p = Passage(reference=old.reference, text=old.text, symbol=old.symbol)
    invoke = Mock(return_value=old.extraction)
    monkeypatch.setattr(extraction, "invoke_with_structured_output", invoke)
    embed.reset_mock()
    embed.side_effect = lambda texts, *_: [[1, 1]] * len(texts)
    if role == "extraction":
        monkeypatch.setattr(extraction, "resolve", lambda *_: "new deployment")
    else:
        params = EmbedParams("nemo-test", "new endpoint")
        monkeypatch.setattr(extraction, "get_embed_params", lambda: params)
    extraction.compile_draft([p], previous=previous)
    assert invoke.call_count == (role == "extraction")
    # Passages, then term names.
    assert embed.call_count == (2 if role == "embedding" else 0)


def test_parallel_extraction_keeps_caller_context_and_per_thread_client(
    tmp_path: Path, models: tuple[Mock, Mock], monkeypatch: pytest.MonkeyPatch
) -> None:
    invoke_mock, _ = models
    marker: contextvars.ContextVar[str] = contextvars.ContextVar("marker", default="")
    clients: dict[int, object] = {}
    used: list[tuple[int, object, str]] = []

    def client() -> object:
        return clients.setdefault(threading.get_ident(), object())

    def invoke(llm: object, *_: object) -> ontology.Extraction:
        used.append((threading.get_ident(), llm, marker.get()))
        return empty_extraction()

    monkeypatch.setattr(extraction, "get_llm_client", client)
    invoke_mock.side_effect = invoke
    for name in "abcdef":
        (tmp_path / f"{name}.md").write_text(f"Text {name}.\n")
    passages = sources.read_passages(tmp_path, list(tmp_path.iterdir()))
    token = marker.set("caller")
    try:
        extraction.compile_draft(passages, workers=4)
    finally:
        marker.reset(token)
    assert len(used) == 6
    assert all(clients[tid] is llm and ctx == "caller" for tid, llm, ctx in used)


def test_plan_build_counts_frontmatter_as_skipped_not_reused(
    tmp_path: Path,
    models: tuple[Mock, Mock],
    _run: Callable[[list[str]], int],
    capsys: pytest.CaptureFixture[str],
) -> None:
    invoke, embed = models
    note = tmp_path / "note.md"
    note.write_text("---\ntitle: ACV\nowner: Finance\n---\nBody text.\n")
    passages = sources.read_passages(tmp_path, [note])
    assert extraction.plan_build(passages) == extraction.BuildPlan(2, 1, 0, 1, 2, 0)
    draft = extraction.compile_draft(passages)
    assert extraction.plan_build(passages, draft) == extraction.BuildPlan(
        2, 0, 1, 1, 0, 2
    )

    invoke.reset_mock()
    embed.reset_mock()
    out = tmp_path / "draft.json"
    argv = [
        "build",
        "--root",
        str(tmp_path),
        "--dry-run",
        "--output",
        str(out),
        str(note),
    ]
    assert _run(argv) == 0 and not out.exists()
    err = capsys.readouterr().err
    assert "2 passages: extract 1 (reuse 0, skip 1), embed 2 (reuse 0)" in err
    # The operator can check exactly which files a live build would send.
    assert f"  {note.name}\n" in err
    invoke.assert_not_called()
    embed.assert_not_called()


def test_passages_are_embedded_before_any_extraction(
    models: tuple[Mock, Mock],
) -> None:
    invoke, embed = models
    embed.side_effect = httpx.ConnectError("embedder down")
    with pytest.raises(httpx.ConnectError):
        extraction.compile_draft([make_passage("a.md", "Grace Period lasts.")])
    invoke.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError("rate limited"),
        RuntimeError("Embedding endpoint returned 0 vector(s) for 1 input(s)."),
    ],
)
def test_a_term_embedding_failure_keeps_the_extraction(
    models: tuple[Mock, Mock], failure: Exception
) -> None:
    invoke, embed = models
    text = "Grace Period lasts ten days."
    invoke.side_effect = lambda *_: make_def("Grace Period", "policy", "Ten days", text)
    passages_only = embed.side_effect
    embed.side_effect = [[[1.0, 0.0]], failure]

    draft = extraction.compile_draft([make_passage("grace.md", text)])

    assert draft.passages[0].vector == [1.0, 0.0]
    assert draft.passages[0].extraction is not None
    assert draft.unembedded_terms == ["Grace Period"]

    invoke.reset_mock()
    embed.reset_mock()
    embed.side_effect = passages_only
    rebuilt = extraction.compile_draft(draft.passages, previous=draft)
    invoke.assert_not_called()
    assert [c.args[0] for c in embed.call_args_list] == [["Grace Period"]]
    assert rebuilt.unembedded_terms == []
