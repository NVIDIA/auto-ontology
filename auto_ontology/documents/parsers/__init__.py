# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One parser per format, chosen by :func:`create_parser`."""

from auto_ontology.documents.parsers.base import DocumentParser
from auto_ontology.documents.parsers.registry import create_parser

__all__ = ["DocumentParser", "create_parser"]
