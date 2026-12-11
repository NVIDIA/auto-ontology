# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure whether each retriever finds the passages a reviewer labeled relevant.

Cases name the evidence by path and, optionally, AST symbol, Markdown section,
or a verbatim quote rather than by line locator, so a label still applies after
an edit moves the passage. Each retrieval mode is scored with the same draft,
questions, and cutoff, before and after reranking.
"""

from __future__ import annotations

import math

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

from auto_ontology.retrieval.evidence import Reference
from auto_ontology.unstructured.ontology import Draft, Mode, _normalized
from auto_ontology.unstructured.retrieval import GENERATORS, MODES, rank
from auto_ontology.unstructured.sources import Passage, sections_in

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _section_matches(target: str, path: str) -> bool:
    want = tuple(_normalized(part) for part in target.split(" > "))
    have = tuple(_normalized(part) for part in path.split(" > "))
    return bool(want) and len(want) <= len(have) and have[-len(want) :] == want


class Target(BaseModel):
    source_id: Text
    symbol: Text | None = None
    section: Text | None = None
    quote: Text | None = None

    def matches(self, passage: Passage) -> bool:
        return (
            passage.reference.source_id == self.source_id
            and (
                self.symbol is None
                or self.symbol == passage.symbol
                or self.symbol in passage.symbols
            )
            and (
                self.section is None
                or any(
                    _section_matches(self.section, path)
                    for path in sections_in(passage)
                )
            )
            and (
                self.quote is None
                or _normalized(self.quote) in _normalized(passage.text)
            )
        )


class Case(BaseModel):
    question: Text
    relevant: list[Target] = Field(min_length=1)


class Cases(BaseModel):
    cases: list[Case] = Field(min_length=1)


class Score(BaseModel):
    mode: Mode
    rerank: bool
    recall: float
    all_recall: float
    precision: float
    mrr: float
    ndcg: float


class CaseResult(BaseModel):
    question: str
    # Keyed "<mode>" or "<mode>+rerank": rank of the first relevant hit, or None.
    first_relevant: dict[str, int | None]
    missed: dict[str, list[Target]]


class Report(BaseModel):
    limit: int
    cases: int
    scores: list[Score]
    results: list[CaseResult]
    # Labels that match no passage in the draft, so no retriever can find them.
    unmatched: list[Target]


def _score(
    hits: list[Passage], targets: list[Target], limit: int
) -> tuple[float, float, float, float, float, int | None, list[Target]]:
    """Recall, all-recall, precision, MRR, and nDCG at *limit*, per label.

    Each label is credited once, at the first hit that matches it, so nDCG
    agrees with recall: a broad label matching many passages cannot inflate
    either, and the ideal ranking puts one hit per label first. A hit that
    finds several labels at once earns each of them, capped at a perfect score,
    so finding every label sooner never scores lower.
    """
    found: set[int] = set()
    gains: list[float] = []
    relevant: list[bool] = []
    for hit in hits:
        matching = {i for i, t in enumerate(targets) if t.matches(hit)}
        relevant.append(bool(matching))
        gains.append(float(len(matching - found)))
        found |= matching
    first = next((i for i, flag in enumerate(relevant, start=1) if flag), None)
    dcg = sum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(limit, len(targets)) + 1))
    missed = [t for i, t in enumerate(targets) if i not in found]
    return (
        len(found) / len(targets),
        # HippoRAG's All-Recall: every label the question needs was retrieved.
        float(not missed),
        sum(relevant) / limit,
        1 / first if first else 0.0,
        min(1.0, dcg / ideal) if ideal else 0.0,
        first,
        missed,
    )


def evaluate(
    draft: Draft,
    cases: Cases,
    *,
    modes: tuple[Mode, ...] = MODES,
    limit: int = 5,
    rerank: bool = True,
) -> Report:
    """Score each mode at *limit*, without reranking and, if asked, with it."""
    if not 1 <= limit <= 25:
        raise ValueError("Give a limit from 1 to 25.")
    modes = tuple(dict.fromkeys(modes))
    if not modes or any(mode not in MODES for mode in modes):
        raise ValueError(f"Choose retrieval modes from {', '.join(MODES)}.")
    if not draft.passages:
        raise ValueError("The draft has no passages to evaluate.")
    by_ref: dict[Reference, Passage] = {p.reference: p for p in draft.passages}
    needed = {
        name for mode in modes for name in (GENERATORS if mode == "hybrid" else [mode])
    }
    runs = [(m, r) for r in ((False, True) if rerank else (False,)) for m in modes]
    totals: dict[tuple[Mode, bool], list[float]] = {run: [0.0] * 5 for run in runs}
    results: list[CaseResult] = []
    unmatched: list[Target] = []
    for case in cases.cases:
        query = case.question.strip()
        unmatched += [
            t
            for t in case.relevant
            if not any(t.matches(p) for p in draft.passages) and t not in unmatched
        ]
        # Each candidate generator runs once per question and is shared by modes.
        rankings = {name: GENERATORS[name](draft, query) for name in sorted(needed)}
        result = CaseResult(question=case.question, first_relevant={}, missed={})
        for mode, reranked in runs:
            refs = rank(draft, query, rankings, mode=mode, limit=limit, rerank=reranked)
            *metrics, first, missed = _score(
                [by_ref[ref] for ref in refs[:limit]], case.relevant, limit
            )
            for i, value in enumerate(metrics):
                totals[mode, reranked][i] += value
            key = f"{mode}+rerank" if reranked else mode
            result.first_relevant[key] = first
            if missed:
                result.missed[key] = missed
        results.append(result)
    count = len(cases.cases)
    return Report(
        limit=limit,
        cases=count,
        scores=[
            Score(
                mode=mode,
                rerank=reranked,
                **dict(
                    zip(
                        ("recall", "all_recall", "precision", "mrr", "ndcg"),
                        (v / count for v in totals[mode, reranked]),
                        strict=True,
                    )
                ),
            )
            for mode, reranked in runs
        ],
        results=results,
        unmatched=unmatched,
    )
