# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Naming, opening and citing a piece of evidence, across kinds of source.

See :mod:`auto_ontology.retrieval.evidence.reference`.
"""

from __future__ import annotations

from auto_ontology.retrieval.evidence.reference import (
    READERS,
    Citations,
    Excerpt,
    Reader,
    Reference,
    resolve,
    serialize_citations,
)

__all__ = [
    "READERS",
    "Citations",
    "Excerpt",
    "Reader",
    "Reference",
    "resolve",
    "serialize_citations",
]
