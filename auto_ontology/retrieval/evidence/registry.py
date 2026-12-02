# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Registry of evidence readers by source kind."""

from __future__ import annotations

from typing import Protocol

from auto_ontology.retrieval.evidence.models import EvidenceRef, EvidenceResult

__all__ = ["EvidenceReader", "open_evidence", "register_reader"]


class EvidenceReader(Protocol):
    """Read an :class:`EvidenceRef` and return an :class:`EvidenceResult`."""

    def __call__(self, ref: EvidenceRef, *, database_name: str) -> EvidenceResult: ...


_readers: dict[str, EvidenceReader] = {}


def register_reader(source_kind: str, reader: EvidenceReader) -> None:
    """Register *reader* as the handler for *source_kind*.

    Called at import time by each source's reader module. The conversation
    reader is registered by :mod:`auto_ontology.retrieval.evidence.__init__`.
    """
    _readers[source_kind] = reader


def open_evidence(ref: EvidenceRef, *, database_name: str) -> EvidenceResult:
    """Open an evidence reference using the registered reader.

    Returns ``available=False`` when no reader is registered for the
    reference's source kind, so the agent can report that the evidence is
    unavailable rather than failing.
    """
    reader = _readers.get(ref.source_kind)
    if reader is None:
        return EvidenceResult(
            label=f"no reader for source kind {ref.source_kind!r}",
            excerpt="",
            available=False,
        )
    return reader(ref, database_name=database_name)


# Register the conversation reader on import.
from auto_ontology.retrieval.evidence.conversation_reader import (  # noqa: E402
    open_conversation_evidence,
)

register_reader("conversation", open_conversation_evidence)
