# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chart spec construction: which results get a chart, and which fall back."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from auto_ontology.retrieval.text_to_sql.visualization.chart_specs import (
    build_chart_spec,
)
from auto_ontology.retrieval.text_to_sql.visualization.helpers import (
    parse_sql_response_to_dataframe,
)
from auto_ontology.retrieval.text_to_sql.visualization.prompts import PlotRecommendation


def _plot(**kwargs: object) -> PlotRecommendation:
    defaults: dict[str, object] = {"plot_type": "bar", "title": "T"}
    defaults.update(kwargs)
    return PlotRecommendation(**defaults)  # type: ignore[arg-type]


def _wide(x_values: list[str], y_values: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"x": x_values, "sales": y_values})


def test_numeric_y_is_summed_per_category() -> None:
    df = pd.DataFrame(
        {
            "OrderType": ["Promotional", "Non-Promotional"],
            "AverageOrderValue": [3100.5, 2432.75],
        }
    )
    spec = build_chart_spec(
        df, _plot(x="OrderType", y="AverageOrderValue", y_format="currency")
    )

    assert spec is not None
    assert spec["type"] == "bar"
    assert spec["x"]["key"] == "OrderType"
    assert spec["y"] == {"label": "AverageOrderValue", "format": "currency"}
    assert "subtitle" not in spec
    assert spec["series"][0]["key"] == "AverageOrderValue"
    assert spec["data"] == [
        {"OrderType": "Promotional", "AverageOrderValue": 3100.5},
        {"OrderType": "Non-Promotional", "AverageOrderValue": 2432.75},
    ]


def test_bar_aggregation_preserves_row_order_without_alphabetical_resort() -> None:
    """A query returning ranked rows (e.g. ORDER BY revenue DESC) must not be re-sorted A-Z."""
    df = pd.DataFrame(
        {
            "Customer": ["Zulu Corp", "Alpha Inc", "Bravo LLC"],
            "Revenue": [1000, 800, 600],
        }
    )
    spec = build_chart_spec(df, _plot(x="Customer", y="Revenue"))
    assert spec is not None
    assert [d["Customer"] for d in spec["data"]] == [
        "Zulu Corp",
        "Alpha Inc",
        "Bravo LLC",
    ]


def test_grouped_bar_aggregation_with_hue_preserves_x_order() -> None:
    """When a hue dimension is present, the primary category order must match input order."""
    df = pd.DataFrame(
        {
            "Quarter": ["Q3", "Q1", "Q3", "Q1"],
            "Region": ["East", "East", "West", "West"],
            "Sales": [50, 20, 60, 30],
        }
    )
    spec = build_chart_spec(df, _plot(x="Quarter", y="Sales", hue="Region"))
    assert spec is not None
    assert [d["Quarter"] for d in spec["data"]] == ["Q3", "Q1"]


def test_time_series_line_aggregation_preserves_ascending_order_for_ordered_types() -> (
    None
):
    """Ordered types (line, area) sort x ascending so truncation and plotting work chronologically."""
    df = pd.DataFrame(
        {
            "Date": ["2026-03-01", "2026-01-01", "2026-02-01"],
            "Revenue": [300, 100, 200],
        }
    )
    spec = build_chart_spec(df, _plot(x="Date", y="Revenue", plot_type="line"))
    assert spec is not None
    assert [d["Date"] for d in spec["data"]] == [
        "2026-01-01",
        "2026-02-01",
        "2026-03-01",
    ]


# --- results with no numeric measure are listings, not charts ----------------


def test_no_chart_when_y_holds_no_numeric_measure() -> None:
    """ "The phone number of each customer" is a listing; charting it would mean
    inventing a count nobody asked for."""
    df = pd.DataFrame(
        {
            "customername": ["Aakriti", "Bhaamini", "Chandra", "Dana"],
            "phonenumber": ["(216) 555-0100", "(216) 555-0100", "(215) 555-0100", "x"],
        }
    )
    assert build_chart_spec(df, _plot(x="customername", y="phonenumber")) is None


def test_no_chart_for_a_benchmark_to_winner_mapping() -> None:
    df = pd.DataFrame(
        {
            "benchmark_name": ["b1", "b2", "b3", "b4"],
            "gpu_model": ["A100", "A100", "H100", "L40S"],
        }
    )
    assert build_chart_spec(df, _plot(x="benchmark_name", y="gpu_model")) is None


def test_no_chart_when_the_category_axis_already_varies() -> None:
    """The x column repeating does not make a listing chartable.

    "Which category does each customer belong to" named a category on x and a
    customer on y; counting rows per category answers a different question.
    """
    df = pd.DataFrame(
        {
            "customercategoryname": ["Novelty Shop", "Novelty Shop", "Corporate"],
            "customername": ["c1", "c2", "c3"],
        }
    )
    plot = _plot(x="customercategoryname", y="customername")

    assert build_chart_spec(df, plot) is None


def test_no_chart_for_a_one_to_one_mapping() -> None:
    df = pd.DataFrame(
        {"CustomerName": ["c1", "c2", "c3"], "PhoneNumber": ["p1", "p2", "p3"]}
    )
    assert build_chart_spec(df, _plot(x="CustomerName", y="PhoneNumber")) is None


# --- constant measures compare nothing --------------------------------------


def test_no_chart_when_a_real_measure_is_constant() -> None:
    """ "How many phone numbers does each customer have" is 1 for everyone."""
    df = pd.DataFrame(
        {"customername": ["c1", "c2", "c3", "c4"], "phone_count": [1, 1, 1, 1]}
    )
    assert build_chart_spec(df, _plot(x="customername", y="phone_count")) is None


def test_constant_measure_still_charts_as_a_time_series() -> None:
    """A flat line says the metric never moved, which is worth drawing."""
    df = pd.DataFrame(
        {"day": ["2026-01-01", "2026-01-02", "2026-01-03"], "orders": [7, 7, 7]}
    )
    spec = build_chart_spec(df, _plot(plot_type="line", x="day", y="orders"))

    assert spec is not None
    assert spec["type"] == "line"
    assert len(spec["data"]) == 3


def test_varying_measure_is_unaffected() -> None:
    spec = build_chart_spec(_wide(["a", "b", "c"], [1, 1, 2]), _plot(x="x", y="sales"))

    assert spec is not None
    assert len(spec["data"]) == 3


# --- a missing series/x combination is a gap, not a zero ---------------------


def _by_segment(
    rows: list[tuple[str, str, float | int | None]], plot_type: str = "line"
) -> dict[str, Any] | None:
    df = pd.DataFrame(rows, columns=["quarter", "segment", "value"])
    return build_chart_spec(
        df, _plot(plot_type=plot_type, x="quarter", y="value", hue="segment")
    )


@pytest.mark.parametrize("plot_type", ["line", "area", "bar", "hbar"])
@pytest.mark.parametrize("null_row", [False, True])
def test_a_missing_combination_is_null(plot_type: str, null_row: bool) -> None:
    """Enterprise closed nothing in Q3, so it has no win rate, not a 0% one.

    The query may leave that row out or return it with a NULL value.
    """
    rows: list[tuple[str, str, float | int | None]] = [
        ("Q1", "Enterprise", 0.4),
        ("Q1", "SMB", 0.3),
        ("Q2", "Enterprise", 0.5),
        ("Q2", "SMB", 0.33),
        ("Q3", "SMB", 0.35),
        ("Q4", "Enterprise", 0.6),
        ("Q4", "SMB", 0.36),
    ]
    if null_row:
        rows.insert(4, ("Q3", "Enterprise", None))
    spec = _by_segment(rows, plot_type)

    assert spec is not None
    assert spec["data"] == [
        {"quarter": "Q1", "Enterprise": 0.4, "SMB": 0.3},
        {"quarter": "Q2", "Enterprise": 0.5, "SMB": 0.33},
        {"quarter": "Q3", "Enterprise": None, "SMB": 0.35},
        {"quarter": "Q4", "Enterprise": 0.6, "SMB": 0.36},
    ]


def test_a_real_zero_stays_zero_and_integers_stay_integers_beside_a_gap() -> None:
    spec = _by_segment(
        [("Q1", "A", 4), ("Q1", "B", 9007199254740993), ("Q2", "B", 0), ("Q3", "A", 7)]
    )

    assert spec is not None
    # Compared as JSON text because 4 == 4.0 in Python; NaN would raise.
    assert json.dumps(spec["data"], allow_nan=False) == (
        '[{"quarter": "Q1", "A": 4, "B": 9007199254740993}, '
        '{"quarter": "Q2", "A": null, "B": 0}, '
        '{"quarter": "Q3", "A": 7, "B": null}]'
    )


def test_series_cap_ranks_by_total_and_leaves_an_empty_row_as_a_gap() -> None:
    """Q2 only has the smallest series, which the cap of six drops."""
    rows: list[tuple[str, str, float | int | None]] = [
        ("Q1", f"s{i}", i) for i in range(2, 8)
    ]
    spec = _by_segment([*rows, ("Q2", "s1", 1), ("Q3", "s7", 1)])

    assert spec is not None
    assert [s["key"] for s in spec["series"]] == ["s7", "s6", "s5", "s4", "s3", "s2"]
    assert spec["data"][1:] == [
        {"quarter": "Q2", **dict.fromkeys(["s7", "s6", "s5", "s4", "s3", "s2"])},
        {"quarter": "Q3", "s7": 1, **dict.fromkeys(["s6", "s5", "s4", "s3", "s2"])},
    ]


def test_a_series_with_no_value_in_the_kept_rows_is_left_out() -> None:
    """The frontend refuses to draw a spec holding a series with no number."""
    days = [f"d{i:02d}" for i in range(70)]
    live = [(day, "Live", i) for i, day in enumerate(days)]
    spec = _by_segment([("d00", "Old", 5), *live])

    assert spec is not None
    assert spec["subtitle"] == "Last 60 of 70 rows"
    assert [s["key"] for s in spec["series"]] == ["Live"]


@pytest.mark.parametrize(
    ("low", "high", "charted"),
    [(1, 1, False), (1000, 1004, False), (1000, 1006, True), (-1, -1, True)],
)
def test_no_chart_when_only_a_flat_series_is_left(
    low: int, high: int, charted: bool
) -> None:
    """The frontend draws a flat series (spread under 0.5%) as a KPI card.

    That card has no "Show data" or CSV export, so the result table is used.
    """
    live = [(f"d{i:02d}", "Live", high if i % 2 else low) for i in range(70)]
    spec = _by_segment([("d00", "Old", 5), *live])

    assert (spec is not None) is charted


def test_a_series_named_like_the_x_column_does_not_replace_the_axis() -> None:
    """Rows are keyed by column, so both would write the same cell."""
    spec = _by_segment([("Q1", "quarter", 5), ("Q1", "SMB", 3), ("Q2", "SMB", 4)])

    assert spec is not None
    key = next(s["key"] for s in spec["series"] if s["label"] == "quarter")
    assert [row["quarter"] for row in spec["data"]] == ["Q1", "Q2"]
    assert [row[key] for row in spec["data"]] == [5, None]


def test_a_generated_series_key_does_not_reuse_another_series_key() -> None:
    """ "series_1" comes first, so "zz" cannot take that key as its fallback."""
    df = pd.DataFrame(
        [("Q1", "series_1", 5), ("Q1", "zz", 3), ("Q2", "series_1", 4)],
        columns=["zz", "segment", "value"],
    )
    spec = build_chart_spec(
        df, _plot(plot_type="line", x="zz", y="value", hue="segment")
    )

    assert spec is not None
    keys = {s["label"]: s["key"] for s in spec["series"]}
    assert [row["zz"] for row in spec["data"]] == ["Q1", "Q2"]
    assert [row[keys["series_1"]] for row in spec["data"]] == [5, 4]
    assert [row[keys["zz"]] for row in spec["data"]] == [3, None]


def test_no_chart_when_the_kept_rows_hold_no_value_at_all() -> None:
    """Six large series on day one push the only recent series past the cap."""
    rows: list[tuple[str, str, float | int | None]] = [
        ("d00", f"s{i}", 1000) for i in range(6)
    ]
    rows += [(f"d{i:02d}", "Live", 1) for i in range(1, 70)]

    assert _by_segment(rows) is None


# --- truncation must not misrepresent the x axis -----------------------------


def test_truncated_rows_are_disclosed_in_the_subtitle() -> None:
    spec = build_chart_spec(
        _wide([f"c{i:02d}" for i in range(70)], list(range(70))),
        _plot(x="x", y="sales"),
    )

    assert spec is not None
    assert len(spec["data"]) == 60
    assert spec["subtitle"] == "Top 60 of 70 rows"


def test_bar_truncation_keeps_the_largest_rows_in_their_original_order() -> None:
    """A categorical axis is not a ranking, so it must not be re-sorted."""
    labels = [f"c{i:02d}" for i in range(70)]
    spec = build_chart_spec(
        _wide(labels, list(range(70))), _plot(plot_type="bar", x="x", y="sales")
    )

    assert spec is not None
    kept = [row["x"] for row in spec["data"]]
    assert kept == sorted(kept)
    # The 10 smallest values are the ones dropped.
    assert kept == labels[10:]


def test_ranking_truncation_sorts_by_magnitude() -> None:
    labels = [f"c{i:02d}" for i in range(70)]
    spec = build_chart_spec(
        _wide(labels, list(range(70))), _plot(plot_type="hbar", x="x", y="sales")
    )

    assert spec is not None
    values = [row["sales"] for row in spec["data"]]
    assert values == sorted(values, reverse=True)
    assert values[0] == 69


def test_time_series_truncation_keeps_a_contiguous_recent_window() -> None:
    """Reordering or holing a time axis would draw a line that never happened."""
    days = [f"2026-01-{i + 1:02d}" for i in range(70)]
    # Largest values sit at the start, so magnitude ranking would reorder badly.
    spec = build_chart_spec(
        _wide(days, list(range(70, 0, -1))), _plot(plot_type="line", x="x", y="sales")
    )

    assert spec is not None
    assert [row["x"] for row in spec["data"]] == days[10:]
    assert spec["subtitle"] == "Last 60 of 70 rows"


# --- kpi cards tile exactly one row -----------------------------------------


def test_kpi_tiles_a_single_row_result() -> None:
    df = pd.DataFrame({"TotalOrders": [1234]})
    spec = build_chart_spec(df, _plot(plot_type="kpi", title="Total"))

    assert spec == {
        "title": "Total",
        "kpis": [{"label": "TotalOrders", "value": "1,234"}],
    }


def test_kpi_of_a_lone_money_value_is_marked_currency() -> None:
    df = pd.DataFrame({"TotalRevenue": [1234567.5]})
    spec = build_chart_spec(
        df, _plot(plot_type="kpi", title="Revenue", y_format="currency")
    )

    assert spec is not None
    assert spec["kpis"] == [
        {"label": "TotalRevenue", "value": "1,234,567.50", "format": "currency"}
    ]


def test_kpi_is_not_marked_currency_unless_it_is_one_money_value() -> None:
    # Several tiles: the format cannot say which of them is money.
    several = build_chart_spec(
        pd.DataFrame({"Revenue": [100], "Orders": [4]}),
        _plot(plot_type="kpi", title="Totals", y_format="currency"),
    )
    # A single value the model did not ask to show as money.
    plain = build_chart_spec(
        pd.DataFrame({"TotalOrders": [1234]}),
        _plot(plot_type="kpi", title="Total", y_format="number"),
    )
    # A text-only result has no measure to mark.
    text = build_chart_spec(
        pd.DataFrame({"top_salesperson": ["Hudson Onslow"]}),
        _plot(plot_type="kpi", title="Top", y_format="currency"),
    )

    for spec in (several, plain, text):
        assert spec is not None
        assert all("format" not in kpi for kpi in spec["kpis"])


def test_kpi_captions_the_grouping_column_instead_of_tiling_it() -> None:
    """A one-sided comparison must not present its group label as a metric.

    The model asks to compare promotion_status, only one group comes back, and
    the card has to say which one rather than tiling it like a number.
    """
    df = pd.DataFrame(
        {
            "promotion_status": ["Without Promotion"],
            "average_order_value": [2432.7537433711],
        }
    )
    plot = _plot(
        plot_type="kpi",
        x="promotion_status",
        y="average_order_value",
        title="Average Order Value: Promotion vs. No Promotion (H1 2016)",
    )
    spec = build_chart_spec(df, plot)

    assert spec == {
        "title": "Average Order Value: Promotion vs. No Promotion (H1 2016)",
        "subtitle": "promotion_status: Without Promotion",
        "kpis": [{"label": "average_order_value", "value": "2,432.75"}],
    }


def test_kpi_tiles_text_when_the_result_has_no_measure() -> None:
    """A purely textual one-row answer still deserves its value on the card."""
    df = pd.DataFrame({"top_salesperson": ["Hudson Onslow"]})
    spec = build_chart_spec(df, _plot(plot_type="kpi", title="Top Salesperson"))

    assert spec == {
        "title": "Top Salesperson",
        "kpis": [{"label": "top_salesperson", "value": "Hudson Onslow"}],
    }


def test_kpi_is_refused_for_a_multi_row_directory() -> None:
    """Row zero is not the answer to "the phone number of each customer"."""
    df = pd.DataFrame(
        {
            "customername": ["Aakriti Byrraju", "Bhaamini Beniwal", "Chandra Bhat"],
            "phonenumber": ["(216) 555-0100", "(216) 555-0101", "(216) 555-0102"],
        }
    )
    plot = _plot(plot_type="kpi", title="Customer Phone Directory")

    assert build_chart_spec(df, plot) is None


def test_kpi_on_multiple_rows_falls_through_to_a_real_chart() -> None:
    df = pd.DataFrame({"category": ["Gift", "Novelty"], "customers": [120, 402]})
    spec = build_chart_spec(
        df, _plot(plot_type="kpi", x="category", y="customers", title="Customers")
    )

    assert spec is not None
    assert spec["type"] == "bar"
    assert spec["data"] == [
        {"category": "Gift", "customers": 120},
        {"category": "Novelty", "customers": 402},
    ]


def test_missing_columns_skip_the_chart() -> None:
    df = pd.DataFrame({"a": [1], "b": [2]})
    assert build_chart_spec(df, _plot(x="nope", y="b")) is None


def test_line_chart_with_hue_tolerates_mixed_type_x_values() -> None:
    """Ints and strings in x can't be sorted; the chart keeps first-seen order."""
    df = pd.DataFrame(
        {
            "Period": [2, "n/a", 1, 2, "n/a", 1],
            "Region": ["East", "East", "East", "West", "West", "West"],
            "Sales": [10, 20, 30, 40, 50, 60],
        }
    )
    spec = build_chart_spec(
        df, _plot(x="Period", y="Sales", hue="Region", plot_type="line")
    )
    assert spec is not None
    assert [d["Period"] for d in spec["data"]] == [2, "n/a", 1]


# --- text that only looks numeric ---------------------------------------------


def _parsed(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = parse_sql_response_to_dataframe([json.dumps(rows)])
    assert df is not None
    return df


def test_zero_padded_codes_stay_distinct_categories() -> None:
    """ZIP codes are text: '02134' and '2134' are different places."""
    df = _parsed(
        [
            {"zip_code": "02134", "orders": 5},
            {"zip_code": "2134", "orders": 8},
            {"zip_code": "00501", "orders": 1},
        ]
    )
    assert df["zip_code"].tolist() == ["02134", "2134", "00501"]

    spec = build_chart_spec(df, _plot(x="zip_code", y="orders"))

    assert spec is not None
    assert sorted(row["zip_code"] for row in spec["data"]) == [
        "00501",
        "02134",
        "2134",
    ]


def test_only_thousands_separators_are_dropped_from_numeric_text() -> None:
    df = _parsed(
        [
            {"total": "1,234", "ratio": "1,2"},
            {"total": "-12.5", "ratio": "3"},
        ]
    )
    assert df["total"].tolist() == [1234, -12.5]
    assert df["ratio"].tolist() == ["1,2", "3"]


def test_na_sentinel_preserves_a_numeric_column() -> None:
    df = _parsed(
        [
            {"category": "A", "total": "1,234"},
            {"category": "B", "total": "N/A"},
        ]
    )

    assert df.iloc[0]["total"] == 1234
    assert pd.isna(df.iloc[1]["total"])

    spec = build_chart_spec(df, _plot(x="category", y="total"))
    assert spec is not None


def test_large_integer_text_keeps_its_exact_value() -> None:
    df = _parsed([{"identifier": "9007199254740993"}])

    assert df.iloc[0]["identifier"] == 9007199254740993


def test_sql_null_does_not_round_distinct_large_integer_categories() -> None:
    df = _parsed(
        [
            {"identifier": "9007199254740992", "orders": 3},
            {"identifier": "9007199254740993", "orders": 5},
            {"identifier": None, "orders": 7},
        ]
    )

    assert str(df["identifier"].dtype) == "Int64"
    assert df["identifier"].tolist() == [
        9007199254740992,
        9007199254740993,
        pd.NA,
    ]

    spec = build_chart_spec(df, _plot(x="identifier", y="orders"))
    assert spec is not None
    assert spec["data"] == [
        {"identifier": 9007199254740992, "orders": 3},
        {"identifier": 9007199254740993, "orders": 5},
    ]


def test_native_number_and_zero_padded_text_remain_distinct_categories() -> None:
    df = _parsed(
        [
            {"zip_code": 2134, "orders": 3},
            {"zip_code": "2134", "orders": 5},
            {"zip_code": "02134", "orders": 5},
        ]
    )
    assert df["zip_code"].tolist() == ["2134", "2134", "02134"]

    spec = build_chart_spec(df, _plot(x="zip_code", y="orders"))

    assert spec is not None
    assert spec["data"] == [
        {"zip_code": "2134", "orders": 8},
        {"zip_code": "02134", "orders": 5},
    ]
