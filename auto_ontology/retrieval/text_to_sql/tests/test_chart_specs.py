# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chart spec construction: which results get a chart, and which fall back."""

from __future__ import annotations

import json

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


def _monthly() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "month": ["2026-01", "2026-02", "2026-03"],
            "revenue": [110, 101, 113],
            "cost": [38, 34, 40],
        }
    )


@pytest.mark.parametrize(
    ("recommended", "drawn"),
    [
        ("line", "line"),
        ("bar", "grouped-bar"),
        ("grouped-bar", "grouped-bar"),
        ("hbar", "hbar"),
        ("delta", "grouped-bar"),
    ],
)
def test_compared_measures_are_one_series_each(recommended: str, drawn: str) -> None:
    spec = build_chart_spec(
        _monthly(), _plot(plot_type=recommended, x="month", y=["revenue", "cost"])
    )

    assert spec is not None
    assert spec["type"] == drawn
    assert [(s["key"], s["label"]) for s in spec["series"]] == [
        ("revenue", "revenue"),
        ("cost", "cost"),
    ]
    assert spec["series"][0]["color"] != spec["series"][1]["color"]
    assert "label" not in spec["y"]
    assert spec["data"] == [
        {"month": "2026-01", "revenue": 110, "cost": 38},
        {"month": "2026-02", "revenue": 101, "cost": 34},
        {"month": "2026-03", "revenue": 113, "cost": 40},
    ]


@pytest.mark.parametrize("columns", [["C++", "C#"], ["C#", "C++"]])
def test_case_insensitive_matches_keep_punctuation(columns: list[str]) -> None:
    rows = [
        {"month": "Jan", "C++": 10, "C#": 21},
        {"month": "Feb", "C++": 11, "C#": 25},
    ]
    df = pd.DataFrame(rows, columns=["month", *columns])

    spec = build_chart_spec(df, _plot(x="month", y=["c++", "c#"]))

    assert spec is not None
    assert [s["key"] for s in spec["series"]] == ["C++", "C#"]
    assert spec["data"] == rows


@pytest.mark.parametrize(
    "plot",
    [
        {"x": "month", "y": "c"},
        {"x": "month", "y": ["cost", "Cost"]},
        {"x": "month", "y": "cost", "hue": "c"},
        {"x": "c", "y": "cost"},
        {"x": "month", "y": "-"},
    ],
    ids=[
        "ambiguous measure",
        "same column",
        "ambiguous group",
        "ambiguous axis",
        "symbols only",
    ],
)
def test_ambiguous_columns_fall_back_to_the_table(plot: dict[str, object]) -> None:
    df = _monthly().rename(columns={"revenue": "C++"})
    df["C#"] = [1, 2, 3]
    df["%"] = [4, 5, 6]

    assert build_chart_spec(df, _plot(**plot)) is None


def test_repeated_measure_still_matches_a_unique_normalized_name() -> None:
    df = _monthly().rename(columns={"revenue": "Total_Revenue"})
    spec = build_chart_spec(df, _plot(x="month", y=["total revenue", "total revenue"]))

    assert spec is not None
    assert [s["key"] for s in spec["series"]] == ["Total_Revenue"]


def test_missing_value_of_one_measure_is_a_gap_and_keeps_the_other() -> None:
    df = _parsed(
        [
            {"day": 1, "sessions_2025": 249, "sessions_2026": 372},
            {"day": 2, "sessions_2025": None, "sessions_2026": 355},
        ]
    )
    spec = build_chart_spec(
        df, _plot(plot_type="line", x="day", y=["sessions_2025", "sessions_2026"])
    )

    assert spec is not None
    assert spec["data"] == [
        {"day": 1, "sessions_2025": 249, "sessions_2026": 372},
        {"day": 2, "sessions_2025": None, "sessions_2026": 355},
    ]


def test_day_without_any_measure_keeps_its_place_as_a_gap() -> None:
    rows = [
        {"day": 1, "average": 72, "longest": 315},
        {"day": 2, "average": None, "longest": None},
        {"day": 3, "average": 76, "longest": 356},
    ]
    spec = build_chart_spec(
        _parsed(rows), _plot(plot_type="line", x="day", y=["average", "longest"])
    )

    assert spec is not None
    assert spec["data"] == rows


@pytest.mark.parametrize(
    "plot",
    [
        {"y": ["revenue", "region"]},
        {"y": ["revenue", "partly_text"]},
        {"y": ["revenue", "no_such_column"]},
        {"y": ["revenue", "cost"], "hue": "region"},
    ],
    ids=["text column", "partly text", "unknown column", "measures and groups"],
)
def test_measures_one_chart_cannot_show_fall_back_to_the_table(
    plot: dict[str, object],
) -> None:
    df = _monthly().assign(
        region=["North", "South", "North"], partly_text=["38", "pending", "40"]
    )

    assert build_chart_spec(df, _plot(plot_type="line", x="month", **plot)) is None


@pytest.mark.parametrize("hue", [None, "no_such_column"])
def test_measures_of_several_groups_are_not_added_up(hue: str | None) -> None:
    """The averages of two regions, 70 and 60 minutes, must not become 130."""
    df = pd.DataFrame(
        {
            "month": ["2026-01-01", "2026-01-01", "2026-02-01", "2026-02-01"],
            "region": ["Coast", "North", "Coast", "North"],
            "average": [70, 60, 71, 61],
            "longest": [354, 363, 340, 351],
        }
    )
    plot = _plot(plot_type="line", x="month", y=["average", "longest"], hue=hue)

    assert build_chart_spec(df, plot) is None


def test_measure_with_no_value_in_the_kept_rows_falls_back_to_the_table() -> None:
    """A station that closed before the last MAX_ROWS days has nothing to draw."""

    def spec_when_closed_after(day: int) -> dict[str, object] | None:
        rows = [
            {"day": d, "open": 100 + d, "closed": 90 + d if d <= day else None}
            for d in range(1, 101)
        ]
        return build_chart_spec(
            _parsed(rows), _plot(plot_type="line", x="day", y=["open", "closed"])
        )

    assert spec_when_closed_after(41) is not None
    assert spec_when_closed_after(40) is None


@pytest.mark.parametrize(
    ("row_count", "drawn"),
    [(15, "hbar"), (16, "grouped-bar"), (60, "grouped-bar"), (61, None)],
)
def test_ranking_with_several_measures_never_loses_rows(
    row_count: int, drawn: str | None
) -> None:
    """The station with the highest repair cost has the lowest revenue here, so
    keeping the largest values would cut the top of the ranking."""
    rows = [
        {"station": f"S{i}", "repair_cost": 500 - i, "revenue": 1000 + i}
        for i in range(row_count)
    ]
    spec = build_chart_spec(
        _parsed(rows),
        _plot(plot_type="hbar", x="station", y=["repair_cost", "revenue"]),
    )

    if drawn is None:
        assert spec is None
    else:
        assert spec is not None
        assert spec["type"] == drawn
        assert spec["data"] == rows


def test_more_measures_than_the_series_cap_fall_back_to_the_table() -> None:
    names = [f"m{i}" for i in range(7)]
    df = pd.DataFrame({"month": ["a", "b"], **{name: [1, 2] for name in names}})

    assert build_chart_spec(df, _plot(x="month", y=names[:6])) is not None
    assert build_chart_spec(df, _plot(x="month", y=names)) is None
