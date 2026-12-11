# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

from auto_ontology.server.model_interchange.schemas import ModelTerm
from auto_ontology.unstructured import extraction, notes, retrieval, sources
from auto_ontology.unstructured.tests.conftest import empty_extraction, make_def

_NOTE = (
    "---\ntitle: Annual Contract Value\naliases: [ACV]\nowner: Finance\n"
    "tags:\n  - revenue\n  - saas\n---\n# Annual Contract Value\n\n"
    "ACV is the yearly value of a [[Subscription]] contract.\n\n"
    "```python\n# Not a heading\n```\n\n## Exclusions\n\n"
    "One-time fees are excluded, as in [[One-Time Fee|setup fees]].\n"
)


def _compile_files(
    root: Path, files: dict[str, str], **kwargs: object
) -> tuple[list[sources.Passage], object]:
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    passages = sources.read_passages(root, sorted(root.rglob("*.md")))
    return passages, extraction.compile_draft(passages, **kwargs)  # type: ignore[arg-type]


def test_markdown_notes_become_linked_terms_with_attributes(
    tmp_path: Path, models: tuple[Mock, Mock]
) -> None:
    invoke, _ = models
    acv_def = make_def("ACV", "metric", "Yearly value", "ACV is the yearly value")
    invoke.side_effect = lambda _l, msgs, _s: (
        acv_def if "ACV is the yearly" in msgs[-1].content else empty_extraction()
    )
    passages, draft = _compile_files(
        tmp_path,
        {
            "acv.md": _NOTE,
            "Subscription.md": "# Subscription\n\nSee [[ACV]] for valuation.\n",
            "README.md": "# Readme\n\nPlain docs.\n",
        },
        glossary=[ModelTerm(id="acv-term", name="acv")],
        workers=3,
    )
    sent = [call.args[1][-1].content for call in invoke.call_args_list]
    assert len(sent) == len(passages) - 1
    assert not any("owner: Finance" in content for content in sent)
    terms = {t.name: t for t in draft.terms}
    assert set(terms) == {"Annual Contract Value", "Subscription", "One-Time Fee"}
    acv = terms["Annual Contract Value"]
    assert acv.kind == "metric" and terms["Subscription"].kind == "concept"
    assert acv.aliases == ["ACV"] and acv.suggested_glossary_term_id == "acv-term"
    assert [d.description for d in acv.definitions] == ["Yearly value"]
    assert {(a.name, a.value, a.quote) for a in acv.attributes} == {
        ("owner", "Finance", "owner: Finance"),
        ("tags", "revenue, saas", "tags:\n  - revenue\n  - saas"),
    }
    assert {e.predicate for e in draft.relationships} == {"links_to"}
    by_id = {t.id: t.name for t in draft.terms}
    links = {
        (by_id[e.subject_id], by_id[e.object_id], e.evidence[0].quote)
        for e in draft.relationships
    }
    assert links == {
        ("Annual Contract Value", "Subscription", "[[Subscription]]"),
        ("Annual Contract Value", "One-Time Fee", "[[One-Time Fee|setup fees]]"),
        ("Subscription", "Annual Contract Value", "[[ACV]]"),
    }
    for e in draft.relationships:
        ex = draft.read(e.evidence[0].reference)
        assert ex is not None and e.evidence[0].quote in ex.text
    hits = retrieval.search(draft, "What does ACV link to?", mode="graph", rerank=False)
    assert {h.reference.source_id for h in hits} == {"acv.md", "Subscription.md"}


def test_note_names_links_and_quotes_resist_collisions(
    tmp_path: Path, models: tuple[Mock, Mock]
) -> None:
    _, draft = _compile_files(
        tmp_path,
        {
            "billing/README.md": "---\nowner: billing\n---\nSee [[Index]].\n",
            "sales/README.md": "---\nowner: sales\n---\nSee [[Index]].\n",
            "Index.md": (
                "---\n'title': Revenue Index\naliases: true\ntags:\n- a\n- b\n---\n"
                "Links: [[billing/README.md]], [[sales/README]], ![[chart.png]].\n"
                "Code `[[not_a_link]]` and df[[col]] and [[ -f x ]].\n"
                "```bash\n[[ also not ]]\n```\n"
            ),
        },
    )
    terms = {t.name: t for t in draft.terms}
    assert set(terms) == {"billing/README", "sales/README", "Revenue Index"}
    index = terms["Revenue Index"]
    assert index.aliases == ["Index"]
    assert {(a.name, a.quote) for a in index.attributes} == {
        ("tags", "tags:\n- a\n- b")
    }
    assert {a.value for a in terms["sales/README"].attributes} == {"sales"}
    by_id = {t.id: t.name for t in draft.terms}
    assert {(by_id[e.subject_id], by_id[e.object_id]) for e in draft.relationships} == {
        ("billing/README", "Revenue Index"),
        ("sales/README", "Revenue Index"),
        ("Revenue Index", "billing/README"),
        ("Revenue Index", "sales/README"),
    }


def test_alias_canonicalization_and_non_delimiter_quotes(
    tmp_path: Path, models: tuple[Mock, Mock]
) -> None:
    _, draft = _compile_files(
        tmp_path,
        {
            "a_plan.md": "---\ntitle: Billing Plan\naliases: [Subscription]\nowner: Billing\n---\nPlan.\n",
            "z_sub.md": "---\ntitle: Subscription\nowner: Sales\n---\nSub.\n",
            "b_acv.md": "---\ntitle: Annual Contract Value\naliases: [ACV]\n---\nRev.\n",
            "s_acv.md": "---\ntitle: Access Control Verification\naliases: [ACV]\n---\nSec.\n",
            "summary.md": "---\ntitle: Summary\n---\nLinks [[Subscription]] and [[ACV]].\n",
            "with_heading.md": "---\nowner: Eng\n---\nIntro.\n\n# Real Heading\n",
            "with_body.md": "---\nowner: Sales\n---\n---\nPlain body line.\n",
            "header_only.md": "---\nowner: Ops\n---\n",
        },
    )
    terms = {t.name: t for t in draft.terms}
    assert [(a.name, a.value) for a in terms["Billing Plan"].attributes] == [
        ("owner", "Billing")
    ]
    assert [(a.name, a.value) for a in terms["Subscription"].attributes] == [
        ("owner", "Sales")
    ]
    by_id = {t.id: t.name for t in draft.terms}
    summary_links = {
        by_id[e.object_id]
        for e in draft.relationships
        if by_id[e.subject_id] == "Summary"
    }
    assert summary_links == {"Subscription", "ACV"}
    assert terms["with_heading"].mentions[0].quote == "# Real Heading"
    assert terms["with_body"].mentions[0].quote == "Plain body line."
    assert terms["header_only"].mentions[0].quote == "owner: Ops"
    for term in terms.values():
        for m in term.mentions:
            ex = draft.read(m.reference)
            assert m.quote != "---" and ex is not None and m.quote in ex.text


def test_markdown_split_fence_sections_inline_code_and_wikilinks(
    tmp_path: Path, models: tuple[Mock, Mock]
) -> None:
    big = tmp_path / "big.md"
    big.write_text(
        "# Intro\n\n```python\n"
        + ("x = 1\n" * 600)
        + "# Not A Heading\n# [[NotALink]]\n```\n\n## Real Section\n\nSee [[RealLink]].\n",
        encoding="utf-8",
    )
    psgs = sources.read_passages(tmp_path, [big])
    assert len(psgs) == 2 and psgs[0].sections == ["Intro"]
    assert psgs[1].sections == ["Intro", "Intro > Real Section"]
    assert sources.sections_in(psgs[1]) == ["Intro", "Intro > Real Section"]
    assert [(q, t) for _, q, t in notes._markdown_notes(psgs)[0].links] == [
        ("[[RealLink]]", "RealLink")
    ]

    inline = tmp_path / "inline.md"
    inline.write_text("# Top\n\n```foo```\n\n## Visible\n\nBody.\n", encoding="utf-8")
    assert sources.sections_in(sources.read_passages(tmp_path, [inline])[0]) == [
        "Top",
        "Top > Visible",
    ]

    links_doc = tmp_path / "links.md"
    links_doc.write_text(
        "```python\n# [[inside_longer_close]]\n````\n"
        "``a `[[inside_inline_code]]` b``\n`foo\n[[inside_multiline_inline]]`\n"
        "| [[Annual Contract Value\\|ACV]] |\n[[First]][[Second]]\n",
        encoding="utf-8",
    )
    found = notes._file_links(sources.read_passages(tmp_path, [links_doc]), None)
    assert [(q, t) for _, q, t in found] == [
        ("[[Annual Contract Value\\|ACV]]", "Annual Contract Value"),
        ("[[First]]", "First"),
        ("[[Second]]", "Second"),
    ]

    legacy = sources.Passage.model_validate_json(
        '{"reference":{"kind":"document","source_id":"old.md","locator":"L1-L2",'
        '"revision":"r"},"text":"# Old\\n## Child\\n","section":"Old"}'
    )
    assert sources.sections_in(legacy) == ["Old", "Old > Child"]
    ref = legacy.reference
    p_a = sources.Passage(reference=ref, text="body", section="A", sections=["A"])
    p_b = sources.Passage(
        reference=ref, text="body", section="A", sections=["A", "A > B"]
    )
    assert extraction._passage_key(p_a) != extraction._passage_key(p_b)
    assert "A > B" not in p_b.retrieval_text


def test_a_link_quote_keeps_its_inline_code_label(tmp_path: Path) -> None:
    doc = tmp_path / "note.md"
    doc.write_text("# Note\n\nSee [[Target|`label`]].\n", encoding="utf-8")
    [psg] = sources.read_passages(tmp_path, [doc])
    [(part, quote, target)] = notes._markdown_notes([psg])[0].links
    assert (quote, target) == ("[[Target|`label`]]", "Target")
    assert quote in part.text
