# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pytest

from auto_ontology.retrieval.evidence import Reference
from auto_ontology.server.model_interchange.schemas import ModelTerm
from auto_ontology.unstructured import extraction, retrieval
from auto_ontology.unstructured.__main__ import main
from auto_ontology.unstructured.ontology import (
    Claim,
    Definition,
    Draft,
    Extraction,
    Kind,
    Name,
    Predicate,
)
from auto_ontology.unstructured.sources import Passage
from auto_ontology.utils.embedding import EmbedParams


def empty_extraction(*_: object) -> Extraction:
    return Extraction(definitions=[], relationships=[])


def make_def(name: str, kind: Kind, desc: str, quote: str) -> Extraction:
    t = Name(name=name, kind=kind)
    return Extraction(
        definitions=[Definition(term=t, description=desc, quote=quote)],
        relationships=[],
    )


def make_claim(
    subj: tuple[str, Kind], pred: Predicate, obj: tuple[str, Kind], quote: str
) -> Extraction:
    s, o = Name(name=subj[0], kind=subj[1]), Name(name=obj[0], kind=obj[1])
    return Extraction(
        definitions=[],
        relationships=[Claim(subject=s, predicate=pred, object=o, quote=quote)],
    )


def git_cmd(root: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)
    return r.stdout.decode().strip()


def git_commit(root: Path, msg: str, *, force: bool = False) -> str:
    git_cmd(root, "add", "-A", *(["-f"] if force else []))
    git_cmd(
        root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", msg
    )
    return git_cmd(root, "rev-parse", "HEAD")


def init_repo(root: Path, files: dict[str, str] | None = None) -> str:
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    items = (
        files
        if files is not None
        else {
            "policy.md": "# Renewal Policy\n\nActive accounts renew yearly.\n",
            "notes.txt": "Plain text glossary note.\n",
            "rules.py": "def qualifies(days: int) -> bool:\n    return days <= 90\n",
            "billing.py": "def invoice_total(amount: int) -> int:\n    return amount\n",
        }
    )
    for rel, content in items.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return git_commit(root, "initial", force=True)


def make_passage(source_id: str, text: str, symbol: str | None = None) -> Passage:
    ref = Reference("code" if symbol else "document", source_id, "L1-L1", "rev")
    return Passage(reference=ref, text=text, symbol=symbol)


def patch_embed(mp: pytest.MonkeyPatch, embed: Mock) -> Mock:
    mp.setattr(extraction, "embed_texts", embed)
    mp.setattr(retrieval, "embed_texts", embed)
    return embed


def patch_embed_params(mp: pytest.MonkeyPatch, params: EmbedParams) -> None:
    mp.setattr(extraction, "get_embed_params", lambda: params)
    mp.setattr(retrieval, "get_embed_params", lambda: params)


def orthogonal_vectors(mapping: dict[str, list[float]], dim: int) -> Mock:
    fallback = [0.0] * (dim - 1) + [1.0]
    return Mock(side_effect=lambda texts, *_: [mapping.get(t, fallback) for t in texts])


@pytest.fixture
def passage() -> Callable[..., Passage]:
    return make_passage


@pytest.fixture
def _run(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[str]], int]:
    def invoke_cli(argv: list[str]) -> int:
        monkeypatch.setattr(sys, "argv", ["unstructured", *argv])
        try:
            main()
        except SystemExit as exc:
            return int(exc.code or 0)
        return 0

    return invoke_cli


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    def vec(text: str) -> list[float]:
        d = hashlib.sha256(text.encode()).digest()
        return [1.0, float(int.from_bytes(d[:4], "big") % 1000 + 1)]

    monkeypatch.setattr(extraction, "get_llm_client", Mock())
    patch_embed_params(monkeypatch, EmbedParams("nemo-test", "local"))
    embed = patch_embed(
        monkeypatch, Mock(side_effect=lambda ts, *_: [vec(t) for t in ts])
    )
    invoke = Mock(side_effect=empty_extraction)
    monkeypatch.setattr(extraction, "invoke_with_structured_output", invoke)
    return invoke, embed


@pytest.fixture
def compiled(models: tuple[Mock, Mock]) -> tuple[Draft, Mock]:
    invoke, embed = models
    doc = "Active Customer means a paying account."
    pol_txt = "Renewal Policy defines Active Customer."
    code = "# Active Customer\nreturn account.has_paid"
    other = "return activeCustomer.has_trial"
    passages = [
        make_passage("glossary.md", doc),
        make_passage("policy.md", pol_txt),
        make_passage("sales.py", code, "qualifies"),
        make_passage("trial.py", other, "qualifies"),
        make_passage("products.md", "This is the product catalogue."),
    ]
    c = Name(kind="metric", name="Active Customer")
    p = Name(kind="policy", name="Renewal Policy")
    s = Name(kind="code_symbol", name="qualifies")
    f = Name(kind="code_symbol", name="invented")
    ac = Name(kind="metric", name="active customer")

    def ext(defs: list[Definition] = [], rels: list[Claim] = []) -> Extraction:
        return Extraction(definitions=defs, relationships=rels)

    invoke.side_effect = [
        ext(
            defs=[
                Definition(term=c, description="A paying account", quote=doc),
                Definition(term=c, description="False", quote="not in text"),
                Definition(term=p, description="False", quote=doc),
            ]
        ),
        ext(
            defs=[
                Definition(
                    term=ac, description="Defined by Renewal Policy", quote=pol_txt
                )
            ],
            rels=[Claim(subject=p, object=c, predicate="defines", quote=pol_txt)],
        ),
        ext(
            rels=[
                Claim(subject=s, object=c, predicate="implements", quote=code),
                Claim(subject=f, object=c, predicate="implements", quote=code),
            ]
        ),
        ext(rels=[Claim(subject=s, object=c, predicate="implements", quote=other)]),
        empty_extraction(),
    ]
    vecs = [[0, 1], [1, 1], [1, 1], [0, 1], [1, 0], [1, 0], [0, 1]]
    embed.side_effect = [vecs[:5], vecs[5:], [[0, 1]]]
    glossary = [
        ModelTerm(id="customer-id", name="  ACTIVE  Customer "),
        ModelTerm(id="policy-a", name="Renewal Policy"),
        ModelTerm(id="policy-b", name="Renewal Policy"),
        ModelTerm(id="unrelated-term", name="qualifies"),
    ]
    draft = extraction.compile_draft(passages, glossary=glossary)
    sent = json.loads(invoke.call_args_list[2].args[1][-1].content)
    assert sent == {"kind": "code", "ast_symbol": "qualifies", "text": code}
    assert embed.call_args.args[-1] == "passage"
    assert "sales.py (qualifies)" in embed.call_args_list[0].args[0][2]
    return Draft.model_validate_json(draft.model_dump_json()), embed
