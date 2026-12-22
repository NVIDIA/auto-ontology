# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_ontology.retrieval.text_to_sql.react import catalog, jsonb_render

# As stored for archeology_scan.features.feature_analysis.
FEATURE_ANALYSIS = """\
JSONB column. Archaeological feature analysis results including counts, material \
classification, and analysis completion status
Trait_Count: BIGINT. Number of features identified in analysis. Example: 516. Stored \
values in sample rows: 516, 103, 820.
Mat_Kind: TEXT. Material type classification of analyzed features. Possible values: \
Ceramic, Metal, Mixed, Organic, Stone. Stored values in sample rows: 'Organic', \
'Ceramic', 'Mixed'.
Analysis_Status.Hue_Study: TEXT. Color analysis results and classification. Possible \
values: Completed, Not Required, Partial. Stored values in sample rows: 'Partial', \
'Completed', 'Not Required'."""

# As stored for archeology_scan.sites.geo_position.
GEO_POSITION = """\
JSONB column. Geographic positioning data including coordinates, elevation, and \
excavation depth measurements
Geo_X: REAL. Latitude coordinate in decimal degrees. Example: -9.602135. Stored values \
in sample rows: -9.602135, 57.10752, 73.605545.
Height_M: REAL. Altitude above sea level in meters. Example: 4391.4."""


def test_keys_are_parsed_with_path_type_meaning_and_values() -> None:
    parsed = jsonb_render.parse(FEATURE_ANALYSIS, "jsonb")

    assert parsed is not None
    assert parsed.summary.startswith("JSONB column. Archaeological feature analysis")
    assert [k.path for k in parsed.keys] == [
        ("Trait_Count",),
        ("Mat_Kind",),
        ("Analysis_Status", "Hue_Study"),
    ]
    assert [k.type for k in parsed.keys] == ["BIGINT", "TEXT", "TEXT"]
    assert (
        parsed.keys[0].meaning
        == "Number of features identified in analysis. Example: 516"
    )
    assert parsed.keys[1].values == "'Organic', 'Ceramic', 'Mixed'"


def test_expressions_follow_nesting_and_cast_numbers() -> None:
    parsed = jsonb_render.parse(FEATURE_ANALYSIS, "jsonb")
    assert parsed is not None

    labels = [
        jsonb_render.key_label("feature_analysis", "jsonb", k) for k in parsed.keys
    ]

    assert labels == [
        "(feature_analysis->>'Trait_Count')::bigint",
        "feature_analysis->>'Mat_Kind'",
        "feature_analysis->'Analysis_Status'->>'Hue_Study'",
    ]


def test_a_mixed_case_column_name_is_quoted() -> None:
    assert (
        jsonb_render.access_expression("Geo_Position", ("Geo_X",), "REAL")
        == "(\"Geo_Position\"->>'Geo_X')::real"
    )


def test_reserved_names_and_embedded_quotes_are_quoted_safely() -> None:
    assert jsonb_render.access_expression("order", ("Id",), None) == "\"order\"->>'Id'"
    assert jsonb_render.access_expression('a"b', ("Id",), None) == '"a""b"->>\'Id\''
    assert jsonb_render.access_expression("payload", ("Id",), None) == "payload->>'Id'"


def test_json_without_key_lines_and_other_types_are_not_parsed() -> None:
    assert jsonb_render.parse("Free-form payload of the event.", "jsonb") is None
    assert jsonb_render.parse(GEO_POSITION, "text") is None


def test_a_json_column_names_its_keys_by_path_not_postgres_expression() -> None:
    parsed = jsonb_render.parse(GEO_POSITION, "json")
    assert parsed is not None

    assert jsonb_render.key_names("geo_position", "json", parsed) == (
        "geo_position.Geo_X, geo_position.Height_M"
    )


def test_the_sql_view_shows_one_line_per_key_under_the_column() -> None:
    column = {"name": "geo_position", "data_type": "jsonb", "description": GEO_POSITION}

    lines = catalog._column_line(column, {}).splitlines()

    assert lines[0].startswith("  geo_position jsonb — JSONB column. Geographic")
    assert lines[1] == (
        "    (geo_position->>'Geo_X')::real REAL — Latitude coordinate in decimal "
        "degrees. Example: -9.602135; e.g. -9.602135, 57.10752, 73.605545"
    )
    assert lines[2].startswith("    (geo_position->>'Height_M')::real REAL — Altitude")


def test_a_plain_column_is_still_one_line() -> None:
    column = {"name": "site_id", "data_type": "text", "description": "Site code."}

    assert catalog._column_line(column, {}) == "  site_id text — Site code."


def test_the_shortened_block_keeps_the_key_paths() -> None:
    table = {
        "schema_name": "public",
        "name": "sites",
        "pk": ["site_id"],
        "columns": [
            {"name": "site_id", "data_type": "text"},
            {"name": "geo_position", "data_type": "jsonb", "description": GEO_POSITION},
        ],
    }

    block = catalog._short_table_block(table, {"geo_position"})

    assert (
        "  geo_position keys: (geo_position->>'Geo_X')::real, "
        "(geo_position->>'Height_M')::real"
    ) in block.splitlines()


def test_a_long_key_list_is_cut_so_the_shortened_block_still_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = "\n".join(f"Key_{i}: TEXT. Field {i}." for i in range(500))
    table = {
        "schema_name": "public",
        "name": "events",
        "pk": ["event_id"],
        "columns": [
            {"name": "event_id", "data_type": "text"},
            {
                "name": "payload",
                "data_type": "jsonb",
                "description": "JSONB column. Event payload\n" + keys,
            },
            {"name": "notes", "data_type": "text"},
        ],
    }
    monkeypatch.setattr(catalog.config, "max_observation_chars", lambda: 400)

    lines = catalog._short_table_block(table, {"payload"}).splitlines()

    assert len("\n".join(lines)) + 2 <= 400
    assert lines[0].startswith("TABLE public.events")
    assert lines[1].startswith("  event_id")
    assert lines[2].startswith("  payload")
    assert lines[3].startswith("  payload keys: payload->>'Key_0'")
    assert lines[3].endswith("…")
    assert lines[4].startswith("  … 1 more columns not shown")
