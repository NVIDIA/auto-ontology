# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recognize explicit scale claims during description generation and retrieval."""

import re

# A summary can keep every number and still reverse the meaning of a band.
SCALE_RULE = re.compile(
    r"(?:[<>]=?|[≤≥]|\b(?:above|below|at least|at most|less than|greater than|"
    r"starts? at|between)\b)\s*[-+]?\d"
    r"|\b(?:higher|lower) (?:scores?|values?) (?:means?|indicates?|represents?)\b"
    r"|\b(?:rises?|falls?|increases?|decreases?)\s+as\s+(?:the\s+)?"
    r"(?:score|value)\s+(?:rises?|falls?|increases?|decreases?)\b"
    r"|\b\d+(?:\.\d+)?\s+or\s+(?:more|less|fewer)\s+points?\b"
    r"|\b(?:same|opposite|inverse) (?:directions?|scales?|cutoffs?|thresholds?)\b",
    re.IGNORECASE,
)
