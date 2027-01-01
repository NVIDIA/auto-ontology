# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`auto_ontology.retrieval.conversation.cutoff`."""

from __future__ import annotations

from datetime import date

import pytest

from auto_ontology.retrieval.conversation.cutoff import (
    RecordedCutoff,
    admits_nothing,
    parse_cutoff,
    read_recorded,
    recorded_by,
)

MAY_18, MAY_19, MAY_20 = date(2024, 5, 18), date(2024, 5, 19), date(2024, 5, 20)


class TestParseCutoff:
    def test_no_argument_is_no_cutoff(self) -> None:
        assert parse_cutoff() is None
        assert parse_cutoff(" ", "") is None

    def test_through_includes_the_day(self) -> None:
        assert parse_cutoff(recorded_through="2024-05-19") == RecordedCutoff(
            MAY_19, inclusive=True
        )

    def test_before_excludes_the_day(self) -> None:
        assert parse_cutoff(recorded_before="2024-05-19") == RecordedCutoff(
            MAY_19, inclusive=False
        )

    def test_the_stored_style_is_read(self) -> None:
        assert parse_cutoff(recorded_through="May-19-2024") == RecordedCutoff(
            MAY_19, inclusive=True
        )

    @pytest.mark.parametrize(
        "value", ["May 19", "05/19/2024", "2024-02-30", "last week", "2024-05"]
    )
    def test_a_date_that_names_no_one_day_is_an_error(self, value: str) -> None:
        result = parse_cutoff(recorded_through=value)

        assert isinstance(result, str)
        assert result.startswith("Error: recorded_through")
        assert repr(value) in result

    def test_both_arguments_is_an_error(self) -> None:
        result = parse_cutoff("2024-05-19", "2024-05-20")

        assert isinstance(result, str)
        assert "not both" in result


class TestAdmits:
    def test_through_admits_the_day_itself(self) -> None:
        cutoff = RecordedCutoff(MAY_19, inclusive=True)

        assert [cutoff.admits(d) for d in (MAY_18, MAY_19, MAY_20)] == [
            True,
            True,
            False,
        ]

    def test_before_stops_short_of_the_day(self) -> None:
        cutoff = RecordedCutoff(MAY_19, inclusive=False)

        assert [cutoff.admits(d) for d in (MAY_18, MAY_19, MAY_20)] == [
            True,
            False,
            False,
        ]

    def test_undated_evidence_is_never_admitted(self) -> None:
        assert not RecordedCutoff(MAY_19, inclusive=True).admits(None)

    def test_phrase_says_which_kind(self) -> None:
        assert RecordedCutoff(MAY_19, True).phrase() == "recorded through 2024-05-19"
        assert RecordedCutoff(MAY_19, False).phrase() == "recorded before 2024-05-19"


class TestReadRecorded:
    @pytest.mark.parametrize(
        "value", ["May-19-2024", "May-19-2024 ", "May 19, 2024", "2024-05-19"]
    )
    def test_a_stored_date_naming_one_day_is_read(self, value: str) -> None:
        assert read_recorded(value) == MAY_19

    @pytest.mark.parametrize("value", ["05/06/2024", "19/05/2024", "", None])
    def test_a_slash_date_is_not_trusted(self, value: str | None) -> None:
        assert read_recorded(value) is None


class TestRecordedBy:
    def test_a_slash_date_counts_as_undated_and_is_placed_by_a_later_turn(
        self,
    ) -> None:
        bounds = recorded_by({("1", 0): "05/06/2024", ("1", 1): "May-20-2024"})

        assert bounds[("1", 0)] == MAY_20

    def test_a_dated_turn_is_bounded_by_its_own_date(self) -> None:
        assert recorded_by({("1", 0): "May-18-2024"}) == {("1", 0): MAY_18}

    def test_an_undated_turn_is_bounded_by_the_dated_turn_after_it(self) -> None:
        bounds = recorded_by(
            {("1", 5): None, ("1", 6): "May-10-2024", ("1", 7): "May-25-2024"}
        )

        assert bounds[("1", 5)] == date(2024, 5, 10)

    def test_an_undated_turn_with_nothing_dated_after_it_is_unbounded(self) -> None:
        bounds = recorded_by({("1", 6): "May-10-2024", ("1", 7): None})

        assert bounds[("1", 7)] is None

    def test_the_earliest_later_date_bounds_it_when_dates_do_not_rise(self) -> None:
        bounds = recorded_by(
            {("1", 1): None, ("1", 2): "May-20-2024", ("1", 3): "May-12-2024"}
        )

        assert bounds[("1", 1)] == date(2024, 5, 12)

    def test_another_transcript_bounds_nothing(self) -> None:
        bounds = recorded_by({("1", 9): None, ("2", 0): "May-10-2024"})

        assert bounds[("1", 9)] is None


class TestAdmitsNothing:
    BOUNDS = {("1", 0): MAY_18, ("1", 1): MAY_20, ("1", 2): None}

    def test_a_limit_before_every_turn_is_an_error_naming_the_range(self) -> None:
        result = admits_nothing(RecordedCutoff(date(2023, 5, 19), True), self.BOUNDS)

        assert result is not None
        assert result.startswith(
            "Error: no turn in this memory was recorded through 2023-05-19"
        )
        assert "from 2024-05-18 to 2024-05-20" in result

    def test_before_the_first_day_admits_nothing(self) -> None:
        assert admits_nothing(RecordedCutoff(MAY_18, False), self.BOUNDS) is not None

    @pytest.mark.parametrize(
        "cutoff",
        [
            RecordedCutoff(MAY_18, inclusive=True),
            RecordedCutoff(MAY_19, inclusive=False),
            RecordedCutoff(date(2025, 5, 19), inclusive=True),
        ],
    )
    def test_a_limit_that_leaves_a_turn_is_accepted(
        self, cutoff: RecordedCutoff
    ) -> None:
        assert admits_nothing(cutoff, self.BOUNDS) is None

    def test_with_no_dated_turn_there_is_nothing_to_check(self) -> None:
        assert admits_nothing(RecordedCutoff(MAY_19, True), {("1", 0): None}) is None
