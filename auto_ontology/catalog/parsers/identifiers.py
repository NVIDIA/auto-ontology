# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The one rule for what a written identifier reads as.

Quoted identifiers keep their spelling; unquoted ones fold the way the
dialect folds them (PostgreSQL ``Stock`` reads ``stock``, Snowflake
reads ``STOCK``). Case-insensitive and case-sensitive dialects keep the
spelling and let the catalog's unique-fold fallback resolve it.

The ReAct gate and definition evidence use this instead of
lowercasing or keeping the raw spelling, or case-distinct tables merge
again at that boundary. Query-history extraction follows qualify()'s
own normalization, which agrees on folding dialects and lowercases on
case-insensitive ones.
"""

from __future__ import annotations

from typing import Any

from sqlglot import exp
from sqlglot.dialects.dialect import Dialect, NormalizationStrategy


def effective_name(ident: Any, dialect: str | None) -> str:
    """The name *ident* reads as in *dialect*: quoted exact, unquoted folded."""
    if not isinstance(ident, exp.Identifier):
        return ""
    name = ident.name
    if not name or ident.quoted or not dialect:
        return name
    try:
        strategy = Dialect.get_or_raise(dialect).normalization_strategy
    except ValueError:  # unknown dialect keeps the spelling
        return name
    if strategy is NormalizationStrategy.LOWERCASE:
        return name.lower()
    if strategy is NormalizationStrategy.UPPERCASE:
        return name.upper()
    return name
