# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open and cite evidence from unstructured sources.

The shared contract: retrieval returns compact previews with a structured
:class:`EvidenceRef`; the answering agent opens the exact hit it already found
and receives the body that was absent from the preview, then cites the same
reference in its answer.

Each source kind registers a reader that resolves a reference within the
caller's authorized scope. The first implementation covers conversation turns;
documents, logs, and JSON records can plug into the same contract without
changing the agent or the citation format.
"""

from auto_ontology.retrieval.evidence.models import (
    EvidenceRef,
    EvidenceResult,
)
from auto_ontology.retrieval.evidence.registry import (
    open_evidence,
    register_reader,
)

__all__ = [
    "EvidenceRef",
    "EvidenceResult",
    "open_evidence",
    "register_reader",
]
