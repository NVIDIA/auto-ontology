# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retrieve draft ontology passages via vector, BM25 keyword, PPR graph, and fusion."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable

import numpy as np

from auto_ontology.retrieval.evidence import Reference
from auto_ontology.unstructured.ontology import (
    Draft,
    Mode,
    SearchContext,
    _IDENTIFIER_BREAKS,
    _checked_matrix,
    _normalized,
    _split_identifiers,
)
from auto_ontology.unstructured.sources import Passage
from auto_ontology.utils.embedding import embed_texts, get_embed_params
from auto_ontology.utils.rerank import get_rerank_kwargs, rerank_hits

MODES: tuple[Mode, ...] = ("vector", "keyword", "graph", "hybrid")
_WORD = re.compile(r"\w+")
# HippoRAG-style graph retrieval parameters.
# Asymmetric query-to-term cosine scores sit lower than passage-to-passage
# similarity, so 0.6 links paraphrases without admitting unrelated terms.
_DENSE_SEED_TOP_K = 5
_DENSE_SEED_THRESHOLD = 0.6
_SYNONYMY_THRESHOLD = 0.8
_SYNONYMY_TOP_K = 5
_SYNONYMY_BLOCK_SIZE = 512
_PPR_DAMPING = 0.5
_PPR_MAX_ITER = 50
_PPR_TOLERANCE = 1e-6


def _mentioned(queries: set[str], name: str) -> bool:
    """Whether a query names *name*, as written, as identifier words, or plural."""
    forms = {_normalized(name), _split_identifiers(name)}
    return any(
        form and re.search(rf"(?<!\w){re.escape(form)}(?:e?s)?(?!\w)", query)
        for form in forms
        for query in queries
    )


def _query_vector(
    draft: Draft, query: str, query_vector: np.ndarray | None = None
) -> np.ndarray:
    """Return a unit query vector, embedding *query* if *query_vector* is omitted."""
    if query_vector is not None:
        return _checked_matrix([query_vector])[0]
    params = get_embed_params()
    if params.model_name != draft.embedding_model:
        raise ValueError(
            f"Set EMBED_MODEL to the draft's model: {draft.embedding_model}"
        )
    return _checked_matrix(embed_texts([query], params, "query"))[0]


def _cosine(matrix: np.ndarray, qvec: np.ndarray) -> np.ndarray:
    if matrix.shape[1] != len(qvec):
        raise ValueError("The query embedding dimension differs from the draft.")
    return matrix @ qvec


def _synonymy_edges(
    vector_indices: list[int], term_matrix: np.ndarray
) -> dict[tuple[int, int], float]:
    """Sparse undirected synonymy edges above ``_SYNONYMY_THRESHOLD`` (block-computed)."""
    count = len(vector_indices)
    if count < 2:
        return {}
    edges: dict[tuple[int, int], float] = {}
    for start in range(0, count, _SYNONYMY_BLOCK_SIZE):
        end = min(start + _SYNONYMY_BLOCK_SIZE, count)
        sims = term_matrix[start:end] @ term_matrix.T
        sims[np.arange(end - start), np.arange(start, end)] = -np.inf
        for offset, row in enumerate(sims):
            above = np.flatnonzero(row >= _SYNONYMY_THRESHOLD)
            if above.size > _SYNONYMY_TOP_K:
                above = above[np.argsort(-row[above], kind="stable")[:_SYNONYMY_TOP_K]]
            u = vector_indices[start + offset]
            for pos in above:
                v = vector_indices[int(pos)]
                pair = (u, v) if u < v else (v, u)
                sim = min(float(row[pos]), 1.0)
                if sim > edges.get(pair, 0.0):
                    edges[pair] = sim
    return edges


def _ppr(
    node_count: int,
    personalization: np.ndarray,
    adjacency: dict[tuple[int, int], float],
) -> np.ndarray:
    """Personalized PageRank by sparse power iteration over an undirected graph."""
    if not adjacency:
        return personalization.copy()
    pairs = list(adjacency)
    src = np.array([n for u, v in pairs for n in (u, v)], dtype=np.intp)
    dst = np.array([n for u, v in pairs for n in (v, u)], dtype=np.intp)
    weights = np.repeat(np.fromiter(adjacency.values(), float, len(pairs)), 2)
    degree = np.bincount(src, weights=weights, minlength=node_count)
    probs = weights / degree[src]
    dangling = degree == 0.0
    has_dangling = bool(dangling.any())

    scores = personalization.copy()
    for _ in range(_PPR_MAX_ITER):
        propagated = np.bincount(dst, weights=scores[src] * probs, minlength=node_count)
        dangling_mass = float(scores[dangling].sum()) if has_dangling else 0.0
        updated = (1.0 - _PPR_DAMPING) * personalization + _PPR_DAMPING * (
            propagated + dangling_mass * personalization
        )
        if float(np.abs(updated - scores).sum()) < _PPR_TOLERANCE:
            return updated
        scores = updated
    return scores


def graph_candidates(
    draft: Draft,
    query: str,
    *,
    query_vector: np.ndarray | None = None,
) -> list[Reference]:
    """Rank passages by HippoRAG-style Personalized PageRank over the draft graph."""
    if not draft.terms or not query.strip():
        return []
    node_count = len(draft.terms)
    id_to_idx: dict[str, int] = {}
    queries = {_normalized(query), _split_identifiers(query)}
    seeds = np.zeros(node_count, dtype=float)
    vector_indices: list[int] = []
    passage_terms: dict[Reference, set[int]] = defaultdict(set)
    for idx, term in enumerate(draft.terms):
        id_to_idx[term.id] = idx
        if any(_mentioned(queries, name) for name in (term.name, *term.aliases)):
            seeds[idx] = 1.0
        if term.vector:
            vector_indices.append(idx)
        for support in term.mentions:
            passage_terms[support.reference].add(idx)

    term_matrix: np.ndarray | None = None
    if vector_indices:
        qvec = _query_vector(draft, query, query_vector)
        term_matrix = _checked_matrix([draft.terms[i].vector for i in vector_indices])
        similarities = _cosine(term_matrix, qvec)
        above = np.flatnonzero(similarities >= _DENSE_SEED_THRESHOLD)
        if above.size:
            order = np.argsort(-similarities[above], kind="stable")[:_DENSE_SEED_TOP_K]
            for pos in above[order]:
                term_idx = vector_indices[int(pos)]
                seeds[term_idx] = max(
                    seeds[term_idx], min(float(similarities[pos]), 1.0)
                )

    for idx in np.flatnonzero(seeds > 0.0):
        count = len({s.reference for s in draft.terms[int(idx)].mentions})
        if count > 1:
            seeds[int(idx)] /= count
    if not (total_seed := float(seeds.sum())):
        return []

    adjacency: dict[tuple[int, int], float] = defaultdict(float)
    for edge in draft.relationships:
        u, v = id_to_idx.get(edge.subject_id), id_to_idx.get(edge.object_id)
        for support in edge.evidence:
            if u is not None:
                passage_terms[support.reference].add(u)
            if v is not None:
                passage_terms[support.reference].add(v)
        if u is not None and v is not None and u != v and edge.evidence:
            pair = (u, v) if u < v else (v, u)
            adjacency[pair] += float(len(edge.evidence))
    if term_matrix is not None:
        for pair, sim in _synonymy_edges(vector_indices, term_matrix).items():
            adjacency[pair] += sim

    ppr_scores = _ppr(node_count, seeds / total_seed, adjacency)
    scores = {
        ref: score
        for ref, idxs in passage_terms.items()
        if (score := float(ppr_scores[sorted(idxs)].sum())) > 0.0
    }
    return sorted(scores, key=lambda ref: (-scores[ref], ref.source_id, ref.locator))


def vector_candidates(
    draft: Draft,
    query: str,
    *,
    query_vector: np.ndarray | None = None,
) -> list[Reference]:
    if not draft.passages:
        return []
    qvec = _query_vector(draft, query, query_vector)
    scores = _cosine(_checked_matrix([p.vector for p in draft.passages]), qvec)
    return [draft.passages[i].reference for i in np.argsort(-scores, kind="stable")]


def _tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for word in _WORD.findall(unicodedata.normalize("NFKC", text)):
        parts = _IDENTIFIER_BREAKS.sub(" ", word).split()
        tokens.append(word.casefold())
        if parts != [word]:
            tokens.extend(part.casefold() for part in parts)
    return tokens


def keyword_candidates(draft: Draft, query: str) -> list[Reference]:
    """Rank passage text, paths, and code identifiers by BM25."""
    query_terms = set(_tokens(query))
    if not draft.passages or not query_terms:
        return []
    terms = [Counter(_tokens(p.retrieval_text)) for p in draft.passages]
    lengths = [counts.total() for counts in terms]
    average_length = sum(lengths) / len(lengths)
    if not average_length:
        return []
    frequencies = Counter(
        word for counts in terms for word in counts.keys() & query_terms
    )
    idf = {
        word: math.log1p((len(terms) - freq + 0.5) / (freq + 0.5))
        for word, freq in frequencies.items()
    }
    scores: dict[Reference, float] = {}
    for passage, counts, length in zip(draft.passages, terms, lengths, strict=True):
        # BM25 with k1=1.2 and b=0.75. Discard passages without lexical overlap.
        length_penalty = 1.2 * (0.25 + 0.75 * length / average_length)
        score = sum(
            idf[word] * 2.2 * counts[word] / (counts[word] + length_penalty)
            for word in sorted(counts.keys() & query_terms)
        )
        if score:
            scores[passage.reference] = score
    return sorted(scores, key=scores.__getitem__, reverse=True)


GENERATORS: dict[str, Callable[[Draft, str], list[Reference]]] = {
    "vector": vector_candidates,
    "keyword": keyword_candidates,
    "graph": graph_candidates,
}


def _generators(mode: Mode) -> list[str]:
    if mode not in MODES:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    return list(GENERATORS) if mode == "hybrid" else [mode]


def rank(
    draft: Draft,
    query: str,
    rankings: dict[str, list[Reference]],
    *,
    mode: Mode,
    limit: int,
    rerank: bool,
) -> list[Reference]:
    """Fuse candidate *rankings* by reciprocal rank, then optionally rerank."""
    # Deep enough that a small limit still fuses and reranks a useful pool.
    depth = max(limit * 4, 20)
    scores: Counter[Reference] = Counter()
    for generator in _generators(mode):
        for position, reference in enumerate(rankings[generator][:depth], start=1):
            scores[reference] += 1 / (60 + position)
    refs = [ref for ref, _ in scores.most_common(depth if rerank else limit)]
    if rerank and refs:
        by_ref = {p.reference: p for p in draft.passages}
        hits = [{"ref": ref, "text": by_ref[ref].retrieval_text} for ref in refs]
        ranked = rerank_hits(query, hits, top_n=limit, **get_rerank_kwargs())
        refs = [item["ref"] for item in ranked]
    return refs


def search(
    draft: Draft,
    query: str,
    *,
    mode: Mode = "hybrid",
    limit: int = 5,
    rerank: bool = True,
) -> list[Passage]:
    """Search by vector, keyword, Personalized PageRank over the graph, or fusion."""
    query = query.strip()
    if not query or not 1 <= limit <= 25:
        raise ValueError("Give a nonempty query and a limit from 1 to 25.")
    generators = _generators(mode)
    if not draft.passages:
        return []
    needs_vec = "vector" in generators or (
        "graph" in generators and any(t.vector for t in draft.terms)
    )
    qvec = _query_vector(draft, query) if needs_vec else None
    rankings = {
        name: (
            vector_candidates(draft, query, query_vector=qvec)
            if name == "vector"
            else graph_candidates(draft, query, query_vector=qvec)
            if name == "graph"
            else GENERATORS[name](draft, query)
        )
        for name in generators
    }
    refs = rank(draft, query, rankings, mode=mode, limit=limit, rerank=rerank)
    by_ref = {p.reference: p for p in draft.passages}
    return [
        Passage(
            reference=p.reference,
            text=p.text,
            symbol=p.symbol,
            section=p.section,
            symbols=p.symbols,
            language=p.language,
        )
        for p in (by_ref[ref] for ref in refs)
    ]


def search_context(
    draft: Draft,
    query: str,
    *,
    mode: Mode = "hybrid",
    limit: int = 5,
    rerank: bool = True,
) -> SearchContext:
    """Return matching passages together with their ontology terms and relationships."""
    passages = search(draft, query, mode=mode, limit=limit, rerank=rerank)
    returned_refs = {p.reference for p in passages}
    if not returned_refs:
        return SearchContext(passages=[], terms=[], relationships=[])
    mentioned_ids = {
        t.id
        for t in draft.terms
        if any(s.reference in returned_refs for s in t.mentions)
    }
    relationships = [
        e
        for e in draft.relationships
        if (e.subject_id in mentioned_ids and e.object_id in mentioned_ids)
        or any(s.reference in returned_refs for s in e.evidence)
    ]
    term_ids = mentioned_ids | {
        n for e in relationships for n in (e.subject_id, e.object_id)
    }
    return SearchContext(
        passages=passages,
        terms=[t for t in draft.terms if t.id in term_ids],
        relationships=relationships,
    )
