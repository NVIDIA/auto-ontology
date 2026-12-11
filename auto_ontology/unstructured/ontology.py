# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data models and shared helpers for draft ontologies and evidence."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, FiniteFloat

from auto_ontology.retrieval.evidence import Excerpt, Reference
from auto_ontology.unstructured.sources import Passage
from auto_ontology.utils.llm_invoke import StrictLLMOutputModel

Kind = Literal["concept", "metric", "process", "policy", "system", "code_symbol"]
Predicate = Literal["defines", "governs", "implements", "uses", "depends_on", "part_of"]
# Read from Markdown [[links]] rather than extracted by the model.
LinkPredicate = Literal["links_to"]
Mode = Literal["vector", "keyword", "graph", "hybrid"]

_IDENTIFIER_BREAKS = re.compile(r"_+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _normalized(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _split_identifiers(value: str) -> str:
    return _normalized(_IDENTIFIER_BREAKS.sub(" ", value))


class Name(StrictLLMOutputModel):
    name: str = Field(min_length=1, max_length=160)
    kind: Kind


class Definition(StrictLLMOutputModel):
    term: Name
    description: str = Field(min_length=1, max_length=500)
    quote: str = Field(min_length=1, max_length=1500)


class Claim(StrictLLMOutputModel):
    subject: Name
    predicate: Predicate
    object: Name
    quote: str = Field(min_length=1, max_length=1500)


class Extraction(StrictLLMOutputModel):
    definitions: list[Definition] = Field(max_length=12)
    relationships: list[Claim] = Field(max_length=16)


class Support(BaseModel):
    reference: Reference
    quote: str


class DefinitionEvidence(Support):
    description: str


class AttributeEvidence(Support):
    name: str
    value: str


class DraftTerm(BaseModel):
    id: str
    name: str
    kind: Kind
    aliases: list[str] = Field(default_factory=list)
    definitions: list[DefinitionEvidence] = Field(default_factory=list)
    attributes: list[AttributeEvidence] = Field(default_factory=list)
    mentions: list[Support] = Field(default_factory=list)
    suggested_glossary_term_id: str | None = None
    vector: list[FiniteFloat] | None = None


class DraftRelationship(BaseModel):
    subject_id: str
    predicate: Predicate | LinkPredicate
    object_id: str
    evidence: list[Support]


class SearchContext(BaseModel):
    """Retrieved passages together with the ontology terms and triples behind them."""

    passages: list[Passage]
    terms: list[DraftTerm]
    relationships: list[DraftRelationship]


class IndexedPassage(Passage):
    vector: list[FiniteFloat] = Field(min_length=1)
    # None until extraction succeeds; an incremental build retries it.
    extraction: Extraction | None = None


class Draft(BaseModel):
    schema_version: Literal[1] = 1
    status: Literal["draft"] = "draft"
    embedding_model: str
    embedding_signature: str | None = None
    extraction_signature: str | None = None
    source_revision: str | None = None
    chunker_signature: str | None = None
    passages: list[IndexedPassage]
    terms: list[DraftTerm]
    relationships: list[DraftRelationship]

    @property
    def unextracted(self) -> list[Reference]:
        """Passages whose extraction failed, so the draft omits their statements."""
        return [p.reference for p in self.passages if p.extraction is None]

    @property
    def unembedded_terms(self) -> list[str]:
        """Names of non-code terms whose embedding failed, so dense seeding skips them."""
        return [t.name for t in self.terms if t.kind != "code_symbol" and not t.vector]

    def read(self, reference: Reference) -> Excerpt | None:
        """Open evidence in this snapshot, including its exact source revision."""
        for passage in self.passages:
            if reference == passage.reference:
                label = f"{reference.source_id}:{reference.locator.split('@')[0]}"
                if passage.section:
                    label += f" § {passage.section}"
                return Excerpt(label=label, text=passage.text)
        return None


def _checked_matrix(
    vectors: Sequence[Sequence[float] | np.ndarray | None],
) -> np.ndarray:
    if not vectors or any(v is None or len(v) == 0 for v in vectors):
        raise ValueError("The embedding endpoint did not return every vector.")
    matrix = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(matrix, axis=1) if matrix.ndim == 2 else np.array([0.0])
    if matrix.ndim != 2 or not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Embeddings must have finite, nonzero norms.")
    return matrix / norms[:, None]
