# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A vector ``where`` applied to fake hits, as the store applies it."""

from __future__ import annotations

from typing import Any


def matches(metadata: dict[str, Any], where: dict[str, Any]) -> bool:
    """Whether a hit's *metadata* passes *where*, in the store's filter syntax."""
    for key, value in where.items():
        if key == "$and":
            if not all(matches(metadata, part) for part in value):
                return False
        elif key == "$or":
            if not any(matches(metadata, part) for part in value):
                return False
        elif isinstance(value, dict):
            if metadata.get(key) not in value["$in"]:
                return False
        elif metadata.get(key) != value:
            return False
    return True


def owner_filtered(hits: list[dict], where: dict[str, Any] | None) -> list[dict]:
    """*hits* an owner-scoped *where* lets through; others pass unfiltered.

    Only owner-scoped queries are filtered: most fixtures name no memory on
    their hits, and an unscoped query's filter is not what they test.
    """
    if not where or "$and" not in where:
        return hits
    return [hit for hit in hits if matches(hit.get("metadata") or {}, where)]
