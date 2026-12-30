# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for value notes: code evidence, missing-value markers, units."""

from __future__ import annotations

import pytest

from auto_ontology.semantic.value_notes import (
    code_evidence,
    code_list_note,
    missing_markers,
    unit_from_name,
    value_notes,
)


def test_code_list_note_names_the_shortest_list() -> None:
    values = ["D_ARCH", "D_ARCH,D_BIO,D_CHEM", "D_ARCH,D_BIO"]

    note = code_list_note(values, "VARCHAR(100)")

    assert note is not None
    assert "(D_ARCH,D_BIO)" in note
    assert "equality join" in note


@pytest.mark.parametrize(
    ("values", "data_type"),
    [
        (["D_ARCH", "D_BIO", "D_CHEM"], "VARCHAR"),
        (["Arch, Bio", "Bio", "Chem"], "VARCHAR"),
        (["D_ARCH,D_BIO", "D_BIO", "D_CHEM"], "INTEGER"),
    ],
    ids=["single-codes", "word-lists", "not-text"],
)
def test_no_code_list_note(values: list, data_type: str) -> None:
    assert code_list_note(values, data_type) is None


def test_value_notes_include_the_code_list_note() -> None:
    rows = [{"depts": v} for v in ("D_ARCH", "D_ARCH,D_BIO", "D_CHEM")]

    notes = value_notes(rows, {"depts": "TEXT"})

    assert "several codes" in (notes["depts"] or "")


_SALES = [
    {"country": "France", "region": "WE", "amount": 100},
    {"country": "Germany", "region": "WE", "amount": 200},
    {"country": "Spain", "region": "WE", "amount": 50},
    {"country": "France", "region": "WE", "amount": 70},
    {"country": "Poland", "region": "CEE", "amount": 80},
    {"country": "Czechia", "region": "CEE", "amount": 40},
] * 3


def test_a_code_is_explained_by_the_column_whose_values_sit_under_it() -> None:
    """OntologyBench: WE and CEE were described as "codes such as WE and CEE"."""
    assert code_evidence(_SALES, "region", ["country"]) == (
        "codes by country — WE: France, Germany, Spain; CEE: Poland, Czechia"
    )


def test_a_partner_whose_values_span_codes_explains_nothing() -> None:
    rows = [
        {"region": "WE", "city": "Paris"},
        {"region": "CEE", "city": "Paris"},
        {"region": "WE", "city": "Lyon"},
        {"region": "CEE", "city": "Lyon"},
    ]
    assert code_evidence(rows, "region", ["city"]) is None


def test_an_identifier_explains_no_code() -> None:
    rows = [{"region": "WE" if i % 2 else "CEE", "ref": f"r{i}"} for i in range(40)]
    assert code_evidence(rows, "region", ["ref"]) is None


def test_long_text_values_are_not_codes() -> None:
    rows = [
        {"region": "Western Europe", "country": "France"},
        {"region": "Central Europe", "country": "Poland"},
    ]
    assert code_evidence(rows, "region", ["country"]) is None


def test_a_one_row_per_code_lookup_is_explained_by_its_name_column() -> None:
    rows = [
        {"code": "WE", "name": "Western Europe"},
        {"code": "CEE", "name": "Central and Eastern Europe"},
    ]
    assert code_evidence(rows, "code", ["name"]) == (
        "codes by name — WE: Western Europe; CEE: Central and Eastern Europe"
    )


def test_a_frequent_minus_one_among_non_negative_values_is_a_marker() -> None:
    values = [-1] * 5 + list(range(20, 60))
    assert missing_markers(values, "integer") == [
        "-1 (11% of rows) lies outside the other values (20 to 59): likely a "
        'special code (such as "not recorded"), not a measurement'
    ]


def test_a_minus_one_inside_the_range_is_data() -> None:
    values = [-1] * 5 + list(range(-30, 30))
    assert missing_markers(values, "integer") == []


def test_9999_far_above_the_rest_is_a_marker() -> None:
    values = [9999] * 4 + list(range(1, 90))
    assert missing_markers(values, "numeric")[0].startswith("9999 (4% of rows)")


def test_a_rare_marker_is_not_reported() -> None:
    values = [-1] + list(range(0, 200))
    assert missing_markers(values, "integer") == []


def test_text_and_date_placeholders_are_markers() -> None:
    assert missing_markers(["N/A"] * 3 + ["Gold"] * 20, "text") == [
        "'N/A' (13% of rows) likely marks a missing value"
    ]
    assert missing_markers(["9999-12-31"] * 3 + ["2024-01-05"] * 20, "date") == [
        "'9999-12-31' (13% of rows) is likely a placeholder date (not set, or "
        "no end), not a real one"
    ]


def test_a_unit_comes_only_from_a_numeric_columns_name() -> None:
    assert unit_from_name("disk_mb", "integer") == "MB"
    assert unit_from_name("LatencyMs", "bigint") == "milliseconds"
    assert unit_from_name("price_usd", "numeric(10,2)") == "USD"
    # GFN Lab: CapacityAvailable states no unit, and none is guessed.
    assert unit_from_name("CapacityAvailable", "integer") is None
    assert unit_from_name("status_ms", "text") is None
    assert unit_from_name("ms", "integer") is None


def test_value_notes_combine_and_leave_a_plain_column_without_one() -> None:
    rows = [dict(row, size_mb=i) for i, row in enumerate(_SALES)]
    notes = value_notes(
        rows,
        {
            "country": "text",
            "region": "text",
            "amount": "integer",
            "size_mb": "integer",
        },
    )
    assert notes["region"].startswith("codes by country — WE: France")
    assert notes["size_mb"] == "unit from the name: MB"
    assert notes["amount"] is None
    assert notes["country"] is None


def test_profiling_reads_notes_from_its_sample_frame() -> None:
    """The profiling sample, with driver labels and NaN gaps, feeds the notes;
    a JSON column is left out."""
    import pandas as pd

    from auto_ontology.semantic.visit_enter import _value_notes

    frame = pd.DataFrame(
        {
            "COUNTRY": [r["country"] for r in _SALES] + [None],
            "REGION": [r["region"] for r in _SALES] + ["WE"],
            "PAYLOAD": [{"a": 1}] * 19,
            "AGE": [-1.0] * 9 + [30.0 + i for i in range(9)] + [float("nan")],
        }
    )
    notes = _value_notes(
        frame,
        {"COUNTRY": "country", "REGION": "region", "PAYLOAD": "payload", "AGE": "age"},
        {
            "country": "text",
            "region": "text",
            "payload": "jsonb",
            "age": "integer",
        },
        {},
    )
    assert notes["region"].startswith("codes by country — WE: France")
    assert notes["age"].startswith("-1 (50% of rows) lies outside the other values")
    assert "payload" not in notes


def test_a_unique_column_is_never_read_as_codes() -> None:
    notes = value_notes(
        _SALES, {"country": "text", "region": "text"}, unique={"region"}
    )
    assert notes["region"] is None


def test_an_enum_column_is_read_as_codes() -> None:
    notes = value_notes(_SALES, {"country": "text", "region": "USER-DEFINED enum"})
    assert notes["region"].startswith("codes by country — WE: France")


def test_an_all_null_column_gets_none_to_clear_its_stored_note() -> None:
    notes = value_notes(_SALES, {"region": "text", "retired": "text"})
    assert notes["retired"] is None


def test_array_values_are_skipped_without_costing_other_notes() -> None:
    rows = [dict(row, tags=["a", "b"]) for row in _SALES]
    notes = value_notes(rows, {"country": "text", "region": "text", "tags": "text[]"})
    assert notes["region"].startswith("codes by country — WE: France")
    assert notes["tags"] is None


def test_a_mostly_unique_partner_explains_no_random_code() -> None:
    """Review repro: random A/I status next to a ~90%-distinct city."""
    import random

    rng = random.Random(0)
    rows = [
        {"status": rng.choice("AI"), "city": f"city{rng.randrange(9000)}"}
        for _ in range(1000)
    ]
    assert code_evidence(rows, "status", ["city"]) is None


def test_a_real_code_is_not_reported_as_a_missing_value() -> None:
    regions = ["NA"] * 40 + ["EU"] * 35 + ["APAC"] * 25
    assert missing_markers(regions, "text") == []
    severity = ["none"] * 30 + ["mild"] * 40 + ["severe"] * 30
    assert missing_markers(severity, "text") == []
    scale = ["none"] * 20 + ["low"] * 30 + ["medium"] * 30 + ["critical"] * 20
    assert missing_markers(scale, "text") == []
    assert missing_markers(["N/A"] * 40 + ["EU"] * 60, "text") == [
        "'N/A' (40% of rows) likely marks a missing value"
    ]


def test_a_marker_survives_a_long_code_list() -> None:
    """Clipping cuts the code list, never the marker before it."""
    countries = [f"Country{i:03d}" for i in range(120)]
    rows = [
        {"country": country, "region": f"R{i % 20}"}
        for i, country in enumerate(countries)
        for _ in range(3)
    ] + [{"country": "Nowhere", "region": "-"}] * 60
    notes = value_notes(rows, {"country": "text", "region": "text"})
    assert notes["region"].startswith("'-' (14% of rows) likely marks a missing value")
    assert "codes by country" in notes["region"]


def test_two_markers_do_not_hide_each_other() -> None:
    values = [-1] * 10 + [-9999] * 10 + list(range(20, 100))
    notes = missing_markers(values, "integer")
    assert [note.split(" ")[0] for note in notes] == ["-1", "-9999"]


def test_only_plain_numeric_types_carry_a_unit() -> None:
    assert unit_from_name("location_km", "point") is None
    assert unit_from_name("sizes_mb", "integer[]") is None
    assert unit_from_name("disk_mb", "int4") == "MB"
    assert unit_from_name("price_usd", "double precision") == "USD"


def test_profiling_drops_nat_like_dropna() -> None:
    import pandas as pd

    from auto_ontology.semantic.visit_enter import _value_notes

    frame = pd.DataFrame(
        {
            "ENDS": [pd.Timestamp("9999-12-31")] * 3
            + [pd.Timestamp(f"2026-01-0{i}") for i in range(1, 7)]
            + [pd.NaT] * 91
        }
    )
    notes = _value_notes(frame, {"ENDS": "ends"}, {"ends": "timestamp"}, {})
    assert notes["ends"].startswith("'9999-12-31")
    assert "(33% of rows)" in notes["ends"]
