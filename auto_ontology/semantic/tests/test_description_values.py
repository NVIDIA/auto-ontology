# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample values taken from column descriptions (``description_sample_values_enabled``)."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

from auto_ontology.semantic.description_values import (
    apply_description_values,
    strip_value_text,
    typed_values,
)
from auto_ontology.semantic.fk_suggester import suggest_potential_foreign_keys
from auto_ontology.semantic.models import (
    DescriptionValues,
    FkAndPkResult,
    FkAndPkWithValuesResult,
    PotentialFkResult,
)
from auto_ontology.semantic.visit_enter import process_table

_MODULE = "auto_ontology.semantic.description_values"
_DAMAGE = (
    "TEXT. Damage assessment evaluation results. **NULL means damage assessment "
    "not conducted or evaluation pending.**. Possible values: Minor, Moderate, Severe."
)


def test_the_passage_is_removed_and_the_description_tidied() -> None:
    assert strip_value_text(_DAMAGE, ["Possible values: Minor, Moderate, Severe."]) == (
        "TEXT. Damage assessment evaluation results. **NULL means damage assessment "
        "not conducted or evaluation pending.**."
    )


def test_a_repeated_passage_is_removed_everywhere() -> None:
    description = (
        "DATE. Date when consent was collected. Example: 13 Sep 2024. "
        "Example: 13 Sep 2024."
    )

    assert (
        strip_value_text(description, ["Example: 13 Sep 2024."])
        == "DATE. Date when consent was collected."
    )


def test_a_passage_copied_without_its_period_leaves_no_stray_one() -> None:
    assert (
        strip_value_text(
            "TEXT. Mode. Possible values: A, B.", ["Possible values: A, B"]
        )
        == "TEXT. Mode."
    )


def test_a_passage_in_the_middle_keeps_one_sentence_break() -> None:
    assert (
        strip_value_text(
            "TEXT. Mode. Possible values: A, B. NULL means unset.",
            ["Possible values: A, B."],
        )
        == "TEXT. Mode. NULL means unset."
    )


def test_text_away_from_the_passage_is_left_as_it_was() -> None:
    description = "TEXT.  Status...  e.g. Req..\n  Indented. Possible values: A, B."

    assert (
        strip_value_text(description, ["Possible values: A, B."])
        == "TEXT.  Status...  e.g. Req..\n  Indented."
    )


def test_a_passage_at_the_start_leaves_no_leading_period() -> None:
    assert strip_value_text("Example: X. Rest.", ["Example: X"]) == "Rest."


def test_a_passage_not_in_the_description_changes_nothing() -> None:
    assert strip_value_text(_DAMAGE, ["Possible values: Minor, Severe."]) is None


def test_numeric_columns_get_numbers_and_others_keep_text() -> None:
    assert typed_values(["5.0", "10.0"], "bigint") == [5, 10]
    assert typed_values(["9007199254740993"], "bigint") == [9007199254740993]
    assert typed_values(["-70", "2.5"], "real") == [-70.0, 2.5]
    assert typed_values(["1.10", "0.12345678901234567891"], "numeric") == [
        "1.10",
        "0.12345678901234567891",
    ]
    assert typed_values(["No", "Yes"], "bigint") == ["No", "Yes"]
    assert typed_values(["1", "2"], "text") == ["1", "2"]
    assert typed_values(["1"], "interval") == ["1"]


def test_values_are_stored_and_descriptions_shortened_in_store_and_context() -> None:
    table = {"id": "t1", "name": "damage"}
    columns = [
        {
            "name": "assess",
            "data_type": "text",
            "description": _DAMAGE,
            "own_description": _DAMAGE,
        },
        {
            "name": "count",
            "data_type": "bigint",
            "description": "x",
            "own_description": None,
        },
        {
            "name": "secret",
            "data_type": "text",
            "own_description": "Possible values: Q.",
        },
        {"name": "payload", "data_type": "jsonb", "own_description": "Example: 1."},
    ]
    entries = [
        DescriptionValues(
            column_name="assess",
            values=["Minor", "Moderate", "Severe"],
            value_text=["Possible values: Minor, Moderate, Severe."],
        ),
        DescriptionValues(column_name="count", values=["1.0", "2.0"], value_text=[]),
        DescriptionValues(
            column_name="secret", values=["Q"], value_text=["Possible values: Q."]
        ),
        DescriptionValues(
            column_name="payload", values=["1"], value_text=["Example: 1."]
        ),
    ]

    with (
        patch(f"{_MODULE}.write_transaction", MagicMock()),
        patch(f"{_MODULE}.store_column_sample_values") as store_samples,
        patch(
            f"{_MODULE}.replace_column_descriptions", return_value=["assess"]
        ) as replace,
    ):
        apply_description_values(table, columns, entries, {"secret"})

    store_samples.assert_called_once_with(
        "t1", {"assess": ["Minor", "Moderate", "Severe"], "count": [1, 2]}
    )
    shortened = _DAMAGE.removesuffix(" Possible values: Minor, Moderate, Severe.")
    replace.assert_called_once_with("t1", {"assess": (_DAMAGE, shortened)})
    assess, count, secret, payload = columns
    assert assess["description"] == assess["own_description"] == shortened
    assert json.loads(assess["sample_values"]) == ["Minor", "Moderate", "Severe"]
    assert json.loads(count["sample_values"]) == [1, 2]
    assert "sample_values" not in secret and "sample_values" not in payload


@patch("auto_ontology.semantic.fk_suggester.get_llm_client", return_value=MagicMock())
@patch("auto_ontology.semantic.fk_suggester.invoke_with_structured_output")
def test_the_fk_call_asks_for_description_values_only_when_told_to(
    mock_invoke: MagicMock, _client: MagicMock
) -> None:
    table = {"id": "t1", "name": "damage", "schema_name": "public"}
    ctx = {
        "columns": [{"name": "assess", "data_type": "text", "description": _DAMAGE}],
        "fks": [],
    }
    mock_invoke.return_value = FkAndPkResult()

    plain = suggest_potential_foreign_keys(table, ctx)

    assert plain.description_values == []
    system, _ = mock_invoke.call_args.args[1]
    assert "produce four outputs" in system.content
    assert "description_values" not in system.content
    assert mock_invoke.call_args.args[2] is FkAndPkResult

    mock_invoke.return_value = FkAndPkWithValuesResult(
        description_values=[
            DescriptionValues(
                column_name="assess",
                values=["Minor", " Minor", "Critical", "Severe", ""],
                value_text=["Possible values: Minor, Moderate, Severe."],
            ),
            DescriptionValues(column_name="ghost", values=["x"]),
            DescriptionValues(column_name="assess", values=["again"]),
        ]
    )

    result = suggest_potential_foreign_keys(table, ctx, extract_description_values=True)

    system, _ = mock_invoke.call_args.args[1]
    assert "produce five outputs" in system.content
    assert "description_values" in system.content
    assert mock_invoke.call_args.args[2] is FkAndPkWithValuesResult
    assert result.description_values == [
        DescriptionValues(
            column_name="assess",
            values=["Minor", "Severe"],
            value_text=["Possible values: Minor, Moderate, Severe."],
        )
    ]


_VISIT = "auto_ontology.semantic.visit_enter"


def _compile_with_values_from_descriptions(
    table: dict[str, Any], ctx: dict[str, Any], suggest: MagicMock
) -> dict[str, MagicMock]:
    """Run ``process_table`` with the flag on; the mocks it reached, by name."""
    with (
        patch(f"{_VISIT}._resolve_connector", return_value=MagicMock()),
        patch(f"{_VISIT}.pii_column_names", return_value={"secret"}),
        patch(f"{_VISIT}.clear_column_values"),
        patch(f"{_VISIT}.calculate_columns_profiling", return_value={}) as profiling,
        patch(f"{_VISIT}.suggest_potential_foreign_keys", suggest),
        patch(f"{_VISIT}._store_key_distinct_values") as keys,
        patch(f"{_VISIT}.column_attribute_specs", return_value=[]),
    ):
        process_table(
            table,
            ctx,
            domain_summary=None,
            database_name="db",
            sample_values_from_descriptions=True,
        )
    return {"profiling": profiling, "keys": keys}


def test_process_table_takes_values_from_descriptions_without_querying() -> None:
    table = {"id": "t1", "name": "damage", "schema_name": "public"}
    ctx = {
        "columns": [
            {"name": "assess", "data_type": "text", "own_description": _DAMAGE},
            {"name": "secret", "data_type": "text", "sample_values": '["s"]'},
        ],
        "fks": [],
    }
    entries = [DescriptionValues(column_name="assess", values=["Minor"])]
    suggest = MagicMock(
        return_value=PotentialFkResult(suggestions=[], description_values=entries)
    )

    with patch(f"{_VISIT}.apply_description_values") as apply:
        mocks = _compile_with_values_from_descriptions(table, ctx, suggest)

    kwargs = mocks["profiling"].call_args.kwargs
    assert kwargs["capture_sample_values"] is False
    assert kwargs["probe_distinct_values"] is False
    assert suggest.call_args.kwargs["extract_description_values"] is True
    apply.assert_called_once_with(table, ctx["columns"], entries, {"secret"})
    mocks["keys"].assert_not_called()


def test_a_recompile_keeps_the_values_an_earlier_compile_took() -> None:
    table = {"id": "t1", "name": "damage", "schema_name": "public"}
    passage = "Possible values: Minor, Moderate, Severe."
    stored: dict[str, Any] = {"description": _DAMAGE, "sample_values": None}

    def _model(_table: dict[str, Any], ctx: dict[str, Any], *_: Any, **__: Any):
        listed = passage in ctx["columns"][0]["own_description"]
        entries = [
            DescriptionValues(
                column_name="assess",
                values=["Minor", "Moderate", "Severe"],
                value_text=[passage],
            )
        ]
        return PotentialFkResult(description_values=entries if listed else [])

    def _store_samples(_table_id: str, samples: dict[str, list[Any]]) -> None:
        stored["sample_values"] = json.dumps(samples["assess"])

    def _replace(_table_id: str, replacements: dict[str, tuple[str, str]]):
        stored["description"] = replacements["assess"][1]
        return list(replacements)

    def _ctx() -> dict[str, Any]:
        column = {"name": "assess", "data_type": "text", **stored}
        return {"columns": [{**column, "own_description": stored["description"]}]}

    with (
        patch(f"{_MODULE}.write_transaction", MagicMock()),
        patch(f"{_MODULE}.store_column_sample_values", side_effect=_store_samples),
        patch(f"{_MODULE}.replace_column_descriptions", side_effect=_replace),
    ):
        _compile_with_values_from_descriptions(table, _ctx(), MagicMock(wraps=_model))
        second = _ctx()
        _compile_with_values_from_descriptions(table, second, MagicMock(wraps=_model))

    assert passage not in stored["description"]
    assert json.loads(stored["sample_values"]) == ["Minor", "Moderate", "Severe"]
    assert json.loads(second["columns"][0]["sample_values"]) == [
        "Minor",
        "Moderate",
        "Severe",
    ]
