# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for comparing FK and key columns by their ascending distinct values."""

from __future__ import annotations

import pytest

from auto_ontology.semantic.fk_values import (
    containment,
    contains,
    holds_code_lists,
    is_padded,
    is_value_search_ambiguous,
    looks_like_codes,
    split_code_lists,
)

_LIMIT = 5


@pytest.mark.parametrize(
    "values",
    [
        ["D_ARCH", "D_BIO", "D_CHEM"],
        ["CS-101", "MA-201", "PH-301"],
        ["D_B&CS", "D_DSL:HQ", "D_MIT.NANO"],
        ["ACTIVE", "CLOSED", "PENDING"],
        [" D_ARCH", "D_BIO", None, "D_CHEM"],
        ["D_ARCH", "D_ARCH,D_BIO", "D_BIO, D_CHEM"],
    ],
    ids=[
        "underscore",
        "digits",
        "punctuation",
        "capitals",
        "padded-and-null",
        "lists",
    ],
)
def test_codes_are_recognized(values: list) -> None:
    assert looks_like_codes(values)


def test_code_lists_are_split_into_their_codes() -> None:
    values = ["D_BIO", "D_ARCH,D_BIO", "D_ARCH, D_CHEM"]

    assert holds_code_lists(values)
    assert split_code_lists(values) == ["D_ARCH", "D_BIO", "D_CHEM"]


@pytest.mark.parametrize(
    "values",
    [["D_ARCH", "D_BIO", "D_CHEM"], ["Arch,Bio", "Bio", "Chem"]],
    ids=["single-codes", "word-lists"],
)
def test_values_without_code_lists(values: list) -> None:
    assert not holds_code_lists(values)


@pytest.mark.parametrize(
    "values",
    [
        None,
        ["D_ARCH", "D_BIO"],
        ["Architecture", "Biology", "Chemistry"],
        ["active", "closed", "pending"],
        ["D_ARCH", "D_BIO", "Main Campus"],
        ["101", "102", "103"],
        [101, 102, 103],
        ["2024-01-01", "2024-01-02", "2024-01-03"],
        ["D_" + "X" * 40, "D_BIO", "D_CHEM"],
        ["D_ARCH,", "D_BIO", "D_CHEM"],
    ],
    ids=[
        "none",
        "too-few",
        "words",
        "lower-case",
        "with-spaces",
        "numeric-text",
        "numbers",
        "dates",
        "too-long",
        "empty-list-item",
    ],
)
def test_non_codes_are_rejected(values: list | None) -> None:
    assert not looks_like_codes(values)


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


def test_adjacent_bigint_keys_are_distinct() -> None:
    key = 2**53
    for value in (key + 1, str(key + 1)):
        assert containment([value], [key], limit=5) == 0.0
        assert containment([value], [key], limit=1) is None
    assert contains([str(key + 1)], [key + 1], limit=5)


def test_int_and_float_keys_still_match_each_other() -> None:
    """Exact int comparison must not stop 1 and 1.0 (or "1") from matching."""
    assert containment([1.0, 2.0], [1, 2, 3], limit=5) == 1.0
    assert containment([1, 2], [1.0, 2.0, 3.0], limit=5) == 1.0
    assert containment(["1", "2.0"], [1, 2, 3], limit=5) == 1.0
