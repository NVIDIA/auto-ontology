# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for YYYY.MM.DD and East Asian date format inference (#473)."""

from __future__ import annotations

from auto_ontology.semantic.date_format import infer_date_format


class TestYearFirstDotSeparated:
    def test_yyyy_mm_dd(self) -> None:
        assert infer_date_format(["2024.03.15", "2023.12.31"]) == "YYYY.MM.DD"

    def test_yyyy_mm_dd_with_day_past_twelve(self) -> None:
        """DD.MM.YYYY cannot parse a day > 31, so the year-first reading wins."""
        assert infer_date_format(["2024.03.15", "2024.03.20"]) == "YYYY.MM.DD"

    def test_yyyy_mm_dd_not_confused_with_dd_mm_yyyy(self) -> None:
        """2024.03.15 has DD=2024 under DD.MM.YYYY which is > 31, so only
        YYYY.MM.DD parses."""
        assert infer_date_format(["2024.03.15", "2024.06.01"]) == "YYYY.MM.DD"


class TestEastAsianDateFormats:
    def test_japanese_chinese_full_date(self) -> None:
        assert (
            infer_date_format(["2024年03月15日", "2023年12月31日"]) == "YYYY年MM月DD日"
        )

    def test_japanese_chinese_year_month(self) -> None:
        assert infer_date_format(["2024年03月", "2023年12月"]) == "YYYY年MM月"

    def test_japanese_chinese_unpadded(self) -> None:
        """strptime accepts unpadded month/day in these forms too."""
        assert infer_date_format(["2024年3月15日", "2023年12月1日"]) == "YYYY年MM月DD日"

    def test_korean_full_date(self) -> None:
        assert (
            infer_date_format(["2024년03월15일", "2023년12월31일"]) == "YYYY년MM월DD일"
        )

    def test_korean_year_month(self) -> None:
        assert infer_date_format(["2024년03월", "2023년12월"]) == "YYYY년MM월"

    def test_mixed_notations_yield_nothing(self) -> None:
        """A column mixing ISO and East Asian forms yields no claim."""
        assert infer_date_format(["2024-03-15", "2024年03月15日"]) is None
