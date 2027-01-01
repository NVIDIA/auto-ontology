# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for comparing FK and key columns by their ascending distinct values."""

from __future__ import annotations

import pytest

from auto_ontology.semantic.fk_values import (
    containment,
    contains,
    is_padded,
    is_value_search_ambiguous,
)

_LIMIT = 5


def test_complete_key_list_must_hold_every_fk_value() -> None:
    key = [10, 11, 12]

    assert contains([10, 12], key, limit=_LIMIT)
    assert containment([10, 12, 50], key, limit=_LIMIT) == pytest.approx(2 / 3)
    assert not contains([10, 12, 50], key, limit=_LIMIT)


def test_cut_key_list_ignores_fk_values_beyond_its_range() -> None:
    key = [10, 11, 12, 13, 14]

    assert containment([10, 14, 900, 901], key, limit=_LIMIT) == 1.0
    assert containment([900, 901], key, limit=_LIMIT) is None
    assert not contains([900, 901], key, limit=_LIMIT)


def test_a_few_orphans_still_count_as_contained() -> None:
    key = list(range(100, 120))
    fk = list(range(100, 119)) + [500]

    assert contains(fk, key, limit=50)


def test_numeric_key_matches_numbers_stored_as_text() -> None:
    assert contains(["100", "101"], [100, 101, 102], limit=_LIMIT)
    assert contains([100.0], [100, 101], limit=_LIMIT)


def test_text_key_compares_rendered_values() -> None:
    assert contains([100, 101], ["100", "101", "102"], limit=_LIMIT)
    assert not contains(["A01", "B07"], ["A01", "A02"], limit=_LIMIT)


def test_text_is_compared_trimmed() -> None:
    """``M_Cast.PID`` stores ``" nm0000288"`` for ``Person.PID``'s ``"nm0000288"``."""
    assert contains([" nm0000288", "nm0000305 "], ["nm0000288", "nm0000305"], limit=5)
    assert is_padded([" nm0000288", "nm0000305"])
    assert not is_padded(["nm0000288", 7, None])
    assert not is_padded(None)


def test_a_padded_key_value_does_not_move_where_the_cut_list_ends() -> None:
    """``" z"`` sorts first, so the list ends at ``"a18"``, not at ``"z"``."""
    key = [" z"] + [f"a{i:02d}" for i in range(19)]

    assert containment(["a18", "b00", "b01"], key, limit=20) == 1.0
    assert containment(["z"], key, limit=20) == 1.0
    assert containment(["a18"], [f"a{i:02d}" for i in range(20)], limit=20) == 1.0


def test_only_spaces_count_as_padding() -> None:
    """One-argument SQL ``TRIM`` leaves tabs and newlines in place."""
    assert not contains(["\tabc", "def\n"], ["abc", "def"], limit=5)
    assert not is_padded(["\tabc", "def\n"])


def test_text_range_uses_text_order() -> None:
    key = ["A01", "A02", "A03", "A04", "A05"]

    assert containment(["A01", "Z99"], key, limit=_LIMIT) == 1.0


@pytest.mark.parametrize("fk, key", [(None, [1]), ([], [1]), ([1], None), ([1], [])])
def test_nothing_to_compare(fk: list | None, key: list | None) -> None:
    assert containment(fk, key, limit=_LIMIT) is None
    assert not contains(fk, key, limit=_LIMIT)


@pytest.mark.parametrize(
    ("name", "values", "ambiguous"),
    [
        ("customer_ref", [1, 2, 3], True),
        ("flag", ["Y", "N"], True),
        ("customer_ref", [1, 2, 1000], False),
        ("customer_name", ["Alice Smith"], True),
        ("ProductTitle", ["Widget Pro"], True),
        ("store_code", ["ST-001", "ST-002"], False),
        ("customer_ref", None, True),
    ],
)
def test_value_search_ambiguity(
    name: str, values: list | None, ambiguous: bool
) -> None:
    assert is_value_search_ambiguous(name, values) is ambiguous


@pytest.mark.parametrize(
    "value", [2**53 + 1, str(2**53 + 1), "9007199254740993.0", "9.007199254740993e15"]
)
def test_adjacent_bigint_keys_are_distinct(value: int | str) -> None:
    key = 2**53
    assert containment([value], [key], limit=5) == 0.0
    assert containment([value], [key], limit=1) is None
    assert contains([value], [key + 1], limit=5)


def test_fractional_text_does_not_round_onto_an_integer_key() -> None:
    assert not contains(["9007199254740992.1"], [2**53], limit=5)


def test_nan_ceiling_leaves_only_known_matches_comparable() -> None:
    assert containment(["1.0"], [float("nan")], limit=1) is None
    assert containment(["1.0", "2.0"], [float("nan"), 1], limit=2) == 1.0


def test_int_and_float_keys_still_match_each_other() -> None:
    """Exact int comparison must not stop 1 and 1.0 (or "1") from matching."""
    assert containment([1.0, 2.0], [1, 2, 3], limit=5) == 1.0
    assert containment([1, 2], [1.0, 2.0, 3.0], limit=5) == 1.0
    assert containment(["1", "2.0"], [1, 2, 3], limit=5) == 1.0
    assert containment(["0.1"], [0.1], limit=5) == 1.0
