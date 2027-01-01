# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A vector store returning fixed hits, searched as ``PostgresVDB`` searches."""

from __future__ import annotations

from typing import Any


class FakeVdb:
    """Hits in the order given, which stands in for nearest first.

    Records what each search asked: ``where`` and ``top_k`` for an index
    search, ``within`` for an exact one over an owner's transcripts.
    """

    def __init__(self, hits: list[dict]) -> None:
        self._hits = hits
        self.where: dict | None = None
        self.within: set[tuple[str, str]] | None = None
        self.top_k: int | None = None

    def retrieval(self, vectors: list, top_k: int, **kwargs: Any) -> list[list[dict]]:
        self.where = kwargs.get("where")
        self.top_k = top_k
        return [self._hits[:top_k]]

    def retrieval_within(
        self,
        query: list[float],
        within: set[tuple[str, str]],
        *,
        field: str,
        label: str,
        top_k: int,
    ) -> list[dict]:
        self.within = within
        self.top_k = top_k
        kept = []
        for hit in self._hits:
            metadata = hit.get("metadata") or {}
            pair = (metadata.get("database_name"), metadata.get(field))
            if metadata.get("label") == label and pair in within:
                kept.append(hit)
        return kept[:top_k]
