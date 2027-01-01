# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for compare_queries in query_comparator."""

from __future__ import annotations

from auto_ontology.catalog.parsers.query_comparator import compare_queries


def test_quoted_columns_compare_distinct() -> None:
    """Genuine quoted identifiers must not be erased as literals.

    ``SELECT "id"`` and ``SELECT "name"`` are different queries even with
    ``ignore_literals=True``; previously both normalised to ``SELECT ?``.
    """
    assert not compare_queries(
        'SELECT "id" FROM t',
        'SELECT "name" FROM t',
        dialect="postgres",
        ignore_literals=True,
    )


def test_quoted_date_literal_still_neutralised() -> None:
    """A quoted value that cannot be a plain column name is still a literal.

    ``"15/12/2024"`` starts with a digit and contains ``/``, so it is
    neutralised and the two queries still compare equal.
    """
    assert compare_queries(
        'SELECT "id" FROM t WHERE x = "15/12/2024"',
        'SELECT "id" FROM t WHERE x = "16/12/2024"',
        dialect="postgres",
        ignore_literals=True,
    )


def test_unquoted_columns_compare_distinct() -> None:
    """Unquoted distinct columns already compared unequal (regression guard)."""
    assert not compare_queries(
        "SELECT id FROM t",
        "SELECT name FROM t",
        dialect="postgres",
        ignore_literals=True,
    )
