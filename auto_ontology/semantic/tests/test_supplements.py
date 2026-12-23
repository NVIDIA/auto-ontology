# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Supplement digest, with the DAL, the model and the writers stubbed."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from auto_ontology.semantic import supplements as sup
from auto_ontology.semantic.supplements import (
    _Classification,
    _ForeignKey,
    _Note,
    _SqlAttribute,
)
from auto_ontology.server.sql_attributes.service import SqlAttributeNameConflict

_PAID = "In balance_v, paid tiers are High and Highest; Low is free."


def _catalog_rows() -> list[dict[str, Any]]:
    def row(table: str, column: str | None, attrs: list[str]) -> dict[str, Any]:
        return {
            "table_id": f"t:{table}",
            "schema_name": "gfn",
            "table_name": table,
            "table_description": None,
            "column_id": f"c:{table}.{column}" if column else None,
            "column_name": column,
            "column_description": None,
            "attribute_ids": attrs,
        }

    return [
        row("balance_v", "zone", ["a:zone"]),
        row("balance_v", "High_SeatsDesired", ["a:high"]),
        row("balance_v", "Highest_SeatsDesired", ["a:highest"]),
        row("balance_v", "Low_SeatsDesired", ["a:low"]),
        row("sessions", "zone_id", []),
        row("zones", "id", ["a:zones.id"]),
        row("empty", None, []),
    ]


def _terms(*, certified: bool = False) -> list[dict[str, Any]]:
    return [
        {
            "table_id": "t:balance_v",
            "term_id": "term:zone",
            "term_name": "Zone",
            "term_description": "A data center zone.",
            "description_certified": False,
        },
        {
            "table_id": "t:balance_v",
            "term_id": "term:seats",
            "term_name": "Seat Demand",
            "term_description": "Seats wanted per tier.",
            "description_certified": certified,
        },
    ]


@pytest.fixture
def dal(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    mocks = {
        "fetch_undigested_supplements": MagicMock(
            return_value=[{"id": "p1", "content": _PAID}]
        ),
        "fetch_supplement_catalog": MagicMock(return_value=_catalog_rows()),
        "fetch_table_terms": MagicMock(return_value=_terms()),
        "fetch_attribute_terms": MagicMock(
            return_value={
                "a:zone": "term:zone",
                "a:high": "term:seats",
                "a:highest": "term:seats",
                "a:low": "term:seats",
            }
        ),
        "fetch_notes_for_tables": MagicMock(return_value={}),
        "fetch_semantic_fk_ends": MagicMock(return_value=[]),
        "fetch_attributes_of_columns": MagicMock(return_value=[]),
        "replace_supplement_notes": MagicMock(return_value=0),
        "mark_supplement_digested": MagicMock(return_value=True),
        "mark_supplement_failed": MagicMock(return_value=True),
        "delete_orphan_supplement_notes": MagicMock(return_value=0),
        "set_attribute_description": MagicMock(return_value=True),
        "set_attribute_description_suggestion": MagicMock(),
        "set_term_description": MagicMock(return_value=True),
        "refresh_term_embeddings": MagicMock(),
        "create_sql_attribute": MagicMock(return_value={"id": "sa1"}),
        "stated_fk_containment": MagicMock(return_value=1.0),
        "merge_semantic_fk": MagicMock(return_value=True),
        "is_cancelled": MagicMock(return_value=False),
        "is_flag_enabled": MagicMock(return_value=True),
        "get_llm_client": MagicMock(),
        "invoke_with_structured_output": MagicMock(return_value=_Classification()),
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(sup, name, mock)
    return mocks


def _classified(dal: dict[str, MagicMock], result: _Classification) -> None:
    dal["invoke_with_structured_output"].return_value = result


def _paid_tiers() -> _SqlAttribute:
    return _SqlAttribute(
        name="Paid Seats Desired",
        description="Seats wanted in the paid tiers.",
        expression=(
            "SELECT SUM(High_SeatsDesired + Highest_SeatsDesired) FROM gfn.balance_v"
        ),
        table="gfn.balance_v",
    )


# --------------------------------------------------------------------------
# start: pull, classify, store notes
# --------------------------------------------------------------------------


def test_nothing_to_digest_asks_nothing(dal) -> None:
    dal["fetch_undigested_supplements"].return_value = []

    digest = sup.start_supplement_digest("gfn")

    assert digest.pending == []
    dal["invoke_with_structured_output"].assert_not_called()
    dal["fetch_supplement_catalog"].assert_not_called()


def test_the_classifier_reads_the_statement_and_the_catalog(dal) -> None:
    sup.start_supplement_digest("gfn")

    prompt = dal["invoke_with_structured_output"].call_args.args[1][1].content
    assert _PAID in prompt
    assert prompt.index("gfn.balance_v") < prompt.index("gfn.sessions")
    assert "columns: zone, High_SeatsDesired" in prompt
    assert "Terms: Zone, Seat Demand" in prompt


def test_notes_are_resolved_and_stored_before_the_tables(dal) -> None:
    _classified(
        dal,
        _Classification(
            notes=[
                _Note(table="gfn.balance_v", text="One row per zone and hour."),
                _Note(
                    table="balance_v",
                    column="high_seatsdesired",
                    text="High is a paid tier.",
                ),
                _Note(
                    table="gfn.balance_v",
                    column="High_SeatsDesired",
                    text="Billed hourly.",
                ),
            ]
        ),
    )

    digest = sup.start_supplement_digest("gfn")

    prompt_id, table_ids, notes = dal["replace_supplement_notes"].call_args.args
    assert prompt_id == "p1"
    assert set(table_ids) == {"t:balance_v", "t:sessions", "t:zones", "t:empty"}
    assert notes == [
        {
            "table_id": "t:balance_v",
            "column_id": None,
            "column_name": None,
            "text": "One row per zone and hour.",
        },
        {
            "table_id": "t:balance_v",
            "column_id": "c:balance_v.High_SeatsDesired",
            "column_name": "High_SeatsDesired",
            "text": "High is a paid tier. Billed hourly.",
        },
    ]
    assert [p.prompt_id for p in digest.pending] == ["p1"]
    assert set(digest.terms_before) == {"t:balance_v"}


def test_names_not_in_the_catalog_are_dropped(dal) -> None:
    _classified(
        dal,
        _Classification(
            notes=[
                _Note(table="gfn.balance_v", text="Kept."),
                _Note(table="gfn.nowhere", text="Dropped."),
                _Note(table="gfn.balance_v", column="nope", text="Dropped."),
            ],
            sql_attributes=[_paid_tiers().model_copy(update={"table": "gfn.nowhere"})],
            foreign_keys=[
                _ForeignKey(column="gfn.sessions.nope", references="gfn.zones.id")
            ],
        ),
    )

    (pending,) = sup.start_supplement_digest("gfn").pending

    assert [n["text"] for n in pending.notes] == ["Kept."]
    assert pending.sql_attributes == [] and pending.foreign_keys == []
    assert pending.dropped == [
        "note on gfn.nowhere",
        "note on gfn.balance_v.nope",
        "SQL attribute 'Paid Seats Desired' on gfn.nowhere",
        "foreign key gfn.sessions.nope -> gfn.zones.id",
    ]


def test_undigested_means_undigested_by_this_database(dal) -> None:
    sup.start_supplement_digest("gfn")

    dal["fetch_undigested_supplements"].assert_called_once_with("gfn")
    dal["delete_orphan_supplement_notes"].assert_called_once()


def test_a_supplement_about_another_database_is_digested_here_as_nothing(dal) -> None:
    _classified(dal, _Classification(notes=[_Note(table="other.t", text="x")]))

    counts = sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    assert counts.supplements == 1
    _, database, _, result = dal["mark_supplement_digested"].call_args.args
    assert database == "gfn" and result["dropped"] == ["note on other.t"]
    dal["mark_supplement_failed"].assert_not_called()


def test_a_failed_classification_is_recorded_and_spares_the_others(dal) -> None:
    dal["fetch_undigested_supplements"].return_value = [
        {"id": "p1", "content": "a"},
        {"id": "p2", "content": "b"},
    ]

    def invoke(_llm, messages, _schema):
        if "Statement:\na\n" in messages[1].content:
            raise RuntimeError("LLM down")
        return _Classification()

    dal["invoke_with_structured_output"].side_effect = invoke

    digest = sup.start_supplement_digest("gfn")

    assert [p.prompt_id for p in digest.pending] == ["p2"]
    dal["mark_supplement_failed"].assert_called_once()
    assert dal["mark_supplement_failed"].call_args.args[:3] == ("p1", "gfn", "a")


# --------------------------------------------------------------------------
# finish: SQL attributes, FKs, descriptions, stamps
# --------------------------------------------------------------------------


def test_a_statement_with_nothing_to_store_is_still_digested(dal) -> None:
    counts = sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    assert counts.supplements == 1
    prompt_id, database, content, result = dal[
        "mark_supplement_digested"
    ].call_args.args
    assert (prompt_id, database, content) == ("p1", "gfn", _PAID)
    assert result["database"] == "gfn"
    assert result["sql_attributes"] == result["notes"] == result["foreign_keys"] == []


def test_an_sql_attribute_joins_the_term_of_the_columns_it_reads(dal) -> None:
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))

    counts = sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    kwargs = dal["create_sql_attribute"].call_args.kwargs
    assert kwargs["term_id"] == "term:seats"
    assert kwargs["connector"] == "gfn"
    assert kwargs["source"] == "supplement"
    assert counts.sql_attributes == 1
    (entry,) = dal["mark_supplement_digested"].call_args.args[3]["sql_attributes"]
    assert entry["id"] == "sa1" and entry["term"] == "Seat Demand"


def test_the_named_term_wins(dal) -> None:
    _classified(
        dal,
        _Classification(
            sql_attributes=[_paid_tiers().model_copy(update={"term": "zone"})]
        ),
    )

    sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    assert dal["create_sql_attribute"].call_args.kwargs["term_id"] == "term:zone"


def test_a_rejected_sql_attribute_is_recorded_not_raised(dal) -> None:
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))
    dal["create_sql_attribute"].side_effect = SqlAttributeNameConflict("taken")

    counts = sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    assert counts.sql_attributes == 0
    (entry,) = dal["mark_supplement_digested"].call_args.args[3]["sql_attributes"]
    assert entry["error"] == "taken"


def test_a_stated_fk_is_written_when_the_key_holds_the_values(dal) -> None:
    _classified(
        dal,
        _Classification(
            foreign_keys=[
                _ForeignKey(column="gfn.sessions.zone_id", references="gfn.zones.id")
            ]
        ),
    )

    counts = sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    column = dal["stated_fk_containment"].call_args.args[1]
    assert column == {"name": "zone_id", "table_name": "sessions", "schema_name": "gfn"}
    src, tgt, evidence = dal["merge_semantic_fk"].call_args.args
    assert (src, tgt) == ("c:sessions.zone_id", "a:zones.id")
    assert evidence.method == "supplement" and evidence.containment == 1.0
    assert counts.foreign_keys == 1


def test_a_stated_fk_the_values_contradict_is_refused(dal) -> None:
    _classified(
        dal,
        _Classification(
            foreign_keys=[
                _ForeignKey(column="gfn.sessions.zone_id", references="gfn.zones.id")
            ]
        ),
    )
    dal["stated_fk_containment"].return_value = 0.4

    counts = sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    dal["merge_semantic_fk"].assert_not_called()
    assert counts.foreign_keys == 0
    (entry,) = dal["mark_supplement_digested"].call_args.args[3]["foreign_keys"]
    assert entry["written"] is False and "40%" in entry["reason"]


def _noted(dal: dict[str, MagicMock]) -> None:
    _classified(
        dal,
        _Classification(
            notes=[
                _Note(
                    table="gfn.balance_v",
                    column="High_SeatsDesired",
                    text="High is a paid tier.",
                )
            ]
        ),
    )
    dal["fetch_notes_for_tables"].return_value = {
        "t:balance_v": [
            {
                "column_id": "c:balance_v.High_SeatsDesired",
                "column_name": "High_SeatsDesired",
                "text": "High is a paid tier.",
            }
        ]
    }


def test_terms_written_before_the_notes_are_rewritten_and_reembedded(dal) -> None:
    _noted(dal)
    rewritten = MagicMock(description="Seats wanted per tier; High is paid.")
    digest = sup.start_supplement_digest("gfn")
    dal["invoke_with_structured_output"].return_value = rewritten

    counts = sup.finish_supplement_digest(digest)

    assert {c.args[0] for c in dal["set_term_description"].call_args_list} == {
        "term:zone",
        "term:seats",
    }
    dal["set_term_description"].assert_any_call(
        "term:seats", "Seats wanted per tier; High is paid."
    )
    dal["refresh_term_embeddings"].assert_any_call(
        "term:seats", refresh_dependent_attrs=False
    )
    assert counts.redescribed == 2
    result = dal["mark_supplement_digested"].call_args.args[3]
    assert result["redescribed"] == ["Seat Demand", "Zone"]


def test_a_certified_term_description_is_left_alone(dal) -> None:
    _noted(dal)
    dal["fetch_table_terms"].return_value = _terms(certified=True)
    digest = sup.start_supplement_digest("gfn")
    dal["invoke_with_structured_output"].return_value = MagicMock(description="new")

    sup.finish_supplement_digest(digest)

    assert [c.args[0] for c in dal["set_term_description"].call_args_list] == [
        "term:zone"
    ]


def test_terms_made_after_the_notes_are_not_rewritten(dal) -> None:
    _noted(dal)
    dal["fetch_table_terms"].return_value = []
    digest = sup.start_supplement_digest("gfn")
    dal["fetch_table_terms"].return_value = _terms()
    dal["invoke_with_structured_output"].return_value = MagicMock(description="new")

    sup.finish_supplement_digest(digest)

    dal["set_term_description"].assert_not_called()


def _described(certified: bool) -> list[dict[str, Any]]:
    return [
        {
            "attribute_id": "a:high",
            "attribute_name": "High Seats Desired",
            "description": "Seats wanted in tier High.",
            "certified": certified,
            "column_id": "c:balance_v.High_SeatsDesired",
            "column_name": "High_SeatsDesired",
            "table_id": "t:balance_v",
            "table_name": "balance_v",
            "term_name": "Seat Demand",
            "term_description": None,
        }
    ]


def test_a_described_attribute_of_a_noted_column_is_rewritten(dal) -> None:
    _noted(dal)
    dal["fetch_table_terms"].return_value = []
    dal["fetch_attributes_of_columns"].return_value = _described(certified=False)
    digest = sup.start_supplement_digest("gfn")
    dal["invoke_with_structured_output"].return_value = MagicMock(
        description="Paid seats wanted in tier High."
    )

    sup.finish_supplement_digest(digest)

    dal["fetch_attributes_of_columns"].assert_called_once_with(
        {"c:balance_v.High_SeatsDesired"}
    )
    dal["set_attribute_description"].assert_called_once_with(
        "a:high", "Paid seats wanted in tier High."
    )
    dal["set_attribute_description_suggestion"].assert_not_called()


def test_a_certified_attribute_gets_a_suggestion(dal) -> None:
    _noted(dal)
    dal["fetch_table_terms"].return_value = []
    dal["fetch_attributes_of_columns"].return_value = _described(certified=True)
    digest = sup.start_supplement_digest("gfn")
    dal["invoke_with_structured_output"].return_value = MagicMock(description="new")

    sup.finish_supplement_digest(digest)

    dal["set_attribute_description"].assert_not_called()
    dal["set_attribute_description_suggestion"].assert_called_once_with("a:high", "new")


def test_a_cancelled_compilation_stamps_nothing(dal) -> None:
    digest = sup.start_supplement_digest("gfn")
    dal["is_cancelled"].return_value = True

    sup.finish_supplement_digest(digest)

    dal["mark_supplement_digested"].assert_not_called()


def test_an_edit_during_the_digest_is_not_counted(dal) -> None:
    dal["mark_supplement_digested"].return_value = False

    counts = sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    assert counts.supplements == 0


# --------------------------------------------------------------------------
# what is left undone is retried, not recorded as digested
# --------------------------------------------------------------------------


def _failed_reason(dal: dict[str, MagicMock]) -> str:
    dal["mark_supplement_digested"].assert_not_called()
    prompt_id, database, content, error, _ = dal[
        "mark_supplement_failed"
    ].call_args.args
    assert (prompt_id, database, content) == ("p1", "gfn", _PAID)
    return error


def _saved_state(dal: dict[str, MagicMock]) -> dict[str, Any]:
    return dal["mark_supplement_failed"].call_args.args[4]


def _retry(dal: dict[str, MagicMock], state: dict[str, Any]) -> None:
    """Make the next digest find the failed one's record, as the DAL returns it."""
    dal["fetch_undigested_supplements"].return_value = [
        {"id": "p1", "content": _PAID, "previous": {"error": "x", "pending": state}}
    ]
    for name in ("mark_supplement_failed", "mark_supplement_digested"):
        dal[name].reset_mock()
    dal["invoke_with_structured_output"].reset_mock()


def test_an_sql_attribute_whose_table_has_no_term_yet_is_retried(dal) -> None:
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))
    digest = sup.start_supplement_digest("gfn")
    dal["fetch_table_terms"].return_value = []

    counts = sup.finish_supplement_digest(digest)

    dal["create_sql_attribute"].assert_not_called()
    assert counts.supplements == 0
    assert "gfn.balance_v has no Term yet" in _failed_reason(dal)


def _stated_fk(dal: dict[str, MagicMock]) -> None:
    _classified(
        dal,
        _Classification(
            foreign_keys=[
                _ForeignKey(column="gfn.sessions.zone_id", references="gfn.zones.id")
            ]
        ),
    )


def test_a_stated_fk_whose_values_could_not_be_compared_is_retried(dal) -> None:
    _stated_fk(dal)
    dal["stated_fk_containment"].return_value = None

    sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    dal["merge_semantic_fk"].assert_not_called()
    assert "values could not be compared" in _failed_reason(dal)


def test_a_stated_fk_to_a_column_that_is_not_a_key_is_refused(dal) -> None:
    _stated_fk(dal)
    dal["stated_fk_containment"].side_effect = sup.NotAKeyError("a:zones.id")

    sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    dal["merge_semantic_fk"].assert_not_called()
    (entry,) = dal["mark_supplement_digested"].call_args.args[3]["foreign_keys"]
    assert entry["reason"] == "the referenced column is not a key"


def test_with_fk_validation_off_the_warehouse_is_not_queried(dal) -> None:
    _stated_fk(dal)
    dal["is_flag_enabled"].return_value = False

    counts = sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    dal["is_flag_enabled"].assert_called_with("semantic_fk_validation_enabled")
    dal["stated_fk_containment"].assert_not_called()
    *_, evidence = dal["merge_semantic_fk"].call_args.args
    assert evidence.method == "supplement" and evidence.containment is None
    assert counts.foreign_keys == 1
    (entry,) = dal["mark_supplement_digested"].call_args.args[3]["foreign_keys"]
    assert entry["validated"] is False


def test_a_failed_description_rewrite_is_retried(dal) -> None:
    _noted(dal)
    digest = sup.start_supplement_digest("gfn")
    dal["invoke_with_structured_output"].side_effect = RuntimeError("LLM down")

    counts = sup.finish_supplement_digest(digest)

    assert counts.supplements == 0
    assert "a description rewrite failed" in _failed_reason(dal)


def test_an_empty_description_rewrite_is_retried(dal) -> None:
    _noted(dal)
    digest = sup.start_supplement_digest("gfn")
    dal["invoke_with_structured_output"].return_value = MagicMock(description=" ")

    sup.finish_supplement_digest(digest)

    dal["set_term_description"].assert_not_called()
    assert "a description rewrite failed" in _failed_reason(dal)


def test_a_term_certified_during_the_digest_is_not_reembedded(dal) -> None:
    _noted(dal)
    digest = sup.start_supplement_digest("gfn")
    dal["invoke_with_structured_output"].return_value = MagicMock(description="new")
    dal["set_term_description"].return_value = False

    counts = sup.finish_supplement_digest(digest)

    dal["refresh_term_embeddings"].assert_not_called()
    assert counts.supplements == 1 and counts.redescribed == 0


# --------------------------------------------------------------------------
# a retry resumes the failed digest: no new classification, no second write
# --------------------------------------------------------------------------


def test_a_retry_redoes_only_what_was_left_undone(dal) -> None:
    written = _paid_tiers()
    waiting = _paid_tiers().model_copy(
        update={"name": "Zone Seats", "table": "gfn.balance_v", "term": "nope"}
    )
    _classified(dal, _Classification(sql_attributes=[written, waiting]))
    dal["create_sql_attribute"].side_effect = [{"id": "sa1"}, RuntimeError("lost")]
    sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))
    state = _saved_state(dal)
    assert [s["entry"] and s["entry"]["id"] for s in state["sql_attributes"]] == [
        "sa1",
        None,
    ]

    _retry(dal, state)
    dal["create_sql_attribute"].reset_mock(side_effect=True)
    dal["create_sql_attribute"].return_value = {"id": "sa2"}
    counts = sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    dal["invoke_with_structured_output"].assert_not_called()
    (call,) = dal["create_sql_attribute"].call_args_list
    assert call.kwargs["name"] == "Zone Seats"
    assert counts.sql_attributes == 1
    result = dal["mark_supplement_digested"].call_args.args[3]
    assert [a["id"] for a in result["sql_attributes"]] == ["sa1", "sa2"]


def test_a_retry_does_not_repeat_finished_description_rewrites(dal) -> None:
    _noted(dal)
    dal["fetch_attributes_of_columns"].return_value = _described(certified=False)
    digest = sup.start_supplement_digest("gfn")

    def rewrite(_llm, messages, _schema):
        if "Column:" in messages[1].content:
            raise RuntimeError("LLM down")
        return MagicMock(description="new")

    dal["invoke_with_structured_output"].side_effect = rewrite
    sup.finish_supplement_digest(digest)
    state = _saved_state(dal)
    assert state["redo"] == ["c:balance_v.High_SeatsDesired"]
    assert state["redescribed"] == ["Seat Demand", "Zone"]

    _retry(dal, state)
    dal["invoke_with_structured_output"].side_effect = None
    dal["invoke_with_structured_output"].return_value = MagicMock(description="new")
    dal["set_term_description"].reset_mock()
    sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    dal["set_term_description"].assert_not_called()
    dal["set_attribute_description"].assert_called_with("a:high", "new")
    result = dal["mark_supplement_digested"].call_args.args[3]
    assert result["redescribed"] == ["High Seats Desired", "Seat Demand", "Zone"]


def test_a_retry_drops_notes_on_tables_no_longer_in_the_catalog(dal) -> None:
    state = {
        "notes": [
            {
                "table_id": "t:gone",
                "column_id": None,
                "column_name": None,
                "text": "x",
            },
            {
                "table_id": "t:zones",
                "column_id": None,
                "column_name": None,
                "text": "Kept.",
            },
        ],
        "dropped": [],
        "sql_attributes": [],
        "foreign_keys": [],
        "redescribed": [],
        "redo": [],
    }
    _retry(dal, state)

    (pending,) = sup.start_supplement_digest("gfn").pending

    assert [n["text"] for n in pending.notes] == ["Kept."]
    assert pending.dropped == ["note on t:gone"]
    dal["invoke_with_structured_output"].assert_not_called()


# --------------------------------------------------------------------------
# a note on a whole table reaches the descriptions of its columns
# --------------------------------------------------------------------------

_USD = "All amounts use USD."


def _attribute(name: str, column: str, *, certified: bool = False) -> dict[str, Any]:
    return {
        "attribute_id": f"a:{name}",
        "attribute_name": name,
        "description": f"The {column}.",
        "certified": certified,
        "column_id": f"c:balance_v.{column}",
        "column_name": column,
        "table_id": "t:balance_v",
        "table_name": "balance_v",
        "term_name": "Seat Demand",
        "term_description": None,
    }


def _table_noted(dal: dict[str, MagicMock], attributes: list[dict[str, Any]]) -> None:
    _classified(dal, _Classification(notes=[_Note(table="gfn.balance_v", text=_USD)]))
    dal["fetch_table_terms"].return_value = []
    dal["fetch_notes_for_tables"].return_value = {
        "t:balance_v": [{"column_id": None, "column_name": None, "text": _USD}]
    }
    _attributes_of(dal, attributes)


def _attributes_of(dal: dict[str, MagicMock], attributes: list[dict[str, Any]]) -> None:
    """Every one of *attributes* for any columns asked about; none for none, as the DAL."""
    dal["fetch_attributes_of_columns"].side_effect = lambda ids: (
        attributes if list(ids) else []
    )


def _batched(dal: dict[str, MagicMock], *rewrites: tuple[str, str]) -> None:
    dal["invoke_with_structured_output"].return_value = sup._AttributeRewrites(
        rewrites=[
            sup._AttributeRewrite(attribute=name, description=text)
            for name, text in rewrites
        ]
    )


def test_a_table_note_rewrites_the_column_descriptions_it_changes(dal) -> None:
    _table_noted(
        dal,
        [
            _attribute("Zone", "zone"),
            _attribute("High Seats", "High_SeatsDesired", certified=True),
            _attribute("Low Seats", "Low_SeatsDesired"),
        ],
    )
    digest = sup.start_supplement_digest("gfn")
    _batched(
        dal,
        ("Low Seats", "Seats wanted in tier Low, priced in USD."),
        ("High Seats", "Seats wanted in tier High, priced in USD."),
        ("Nowhere", "Ignored."),
    )

    counts = sup.finish_supplement_digest(digest)

    (call,) = dal["invoke_with_structured_output"].call_args_list[1:]
    prompt = call.args[1][1].content
    assert _USD in prompt and "- Zone (zone): The zone." in prompt
    dal["set_attribute_description"].assert_called_once_with(
        "a:Low Seats", "Seats wanted in tier Low, priced in USD."
    )
    dal["set_attribute_description_suggestion"].assert_called_once_with(
        "a:High Seats", "Seats wanted in tier High, priced in USD."
    )
    assert counts.redescribed == 1
    result = dal["mark_supplement_digested"].call_args.args[3]
    assert result["redescribed"] == ["Low Seats"]


def test_columns_with_their_own_note_are_rewritten_once(dal) -> None:
    _classified(
        dal,
        _Classification(
            notes=[
                _Note(table="gfn.balance_v", text=_USD),
                _Note(table="gfn.balance_v", column="zone", text="A zone code."),
            ]
        ),
    )
    dal["fetch_table_terms"].return_value = []
    _attributes_of(
        dal, [_attribute("Zone", "zone"), _attribute("Low Seats", "Low_SeatsDesired")]
    )
    digest = sup.start_supplement_digest("gfn")
    _batched(dal)

    sup.finish_supplement_digest(digest)

    batch = next(
        c.args[1][1].content
        for c in dal["invoke_with_structured_output"].call_args_list
        if "Columns:" in c.args[1][1].content
    )
    assert "Low Seats" in batch and "- Zone" not in batch


def test_a_wide_table_is_rewritten_in_batches(dal) -> None:
    _table_noted(dal, [_attribute(f"C{i}", f"c{i}") for i in range(130)])
    digest = sup.start_supplement_digest("gfn")
    _batched(dal)

    sup.finish_supplement_digest(digest)

    batches = dal["invoke_with_structured_output"].call_args_list[1:]
    columns = [c.args[1][1].content.split("Columns:\n")[1] for c in batches]
    assert [len(block.splitlines()) for block in columns] == [60, 60, 10]


def test_a_failed_table_batch_is_retried_without_the_term(dal) -> None:
    _table_noted(dal, [_attribute("Low Seats", "Low_SeatsDesired")])
    dal["fetch_table_terms"].return_value = _terms()
    digest = sup.start_supplement_digest("gfn")

    def rewrite(_llm, messages, schema):
        if schema is sup._AttributeRewrites:
            raise RuntimeError("LLM down")
        return MagicMock(description="new")

    dal["invoke_with_structured_output"].side_effect = rewrite
    sup.finish_supplement_digest(digest)
    state = _saved_state(dal)
    assert state["redo"] == ["attributes:t:balance_v"]

    _retry(dal, state)
    dal["invoke_with_structured_output"].side_effect = None
    _batched(dal, ("Low Seats", "Seats wanted in tier Low, in USD."))
    dal["set_term_description"].reset_mock()
    sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    dal["set_term_description"].assert_not_called()
    result = dal["mark_supplement_digested"].call_args.args[3]
    assert result["redescribed"] == ["Low Seats", "Seat Demand", "Zone"]


# --------------------------------------------------------------------------
# an SQL attribute may read several tables
# --------------------------------------------------------------------------


def _sessions_per_zone() -> _SqlAttribute:
    return _SqlAttribute(
        name="Sessions per zone seat",
        description="Sessions against the seats the zone wants.",
        expression=(
            "SELECT b.zone, COUNT(*) / SUM(b.High_SeatsDesired + "
            "b.Highest_SeatsDesired) FROM gfn.balance_v b "
            "JOIN gfn.sessions s ON s.zone_id = b.zone GROUP BY b.zone"
        ),
        table="gfn.balance_v",
        other_tables=["gfn.sessions"],
    )


def test_the_classifier_sees_the_references_between_tables(dal) -> None:
    dal["fetch_semantic_fk_ends"].return_value = [
        {
            "source_column_id": "c:sessions.zone_id",
            "source_table_name": "sessions",
            "source_column_name": "zone_id",
            "target_attribute_id": "a:zones.id",
            "target_table_name": "zones",
            "target_column_name": "id",
        }
    ]

    sup.start_supplement_digest("gfn")

    prompt = dal["invoke_with_structured_output"].call_args.args[1][1].content
    assert "references: zone_id -> zones.id" in prompt
    dal["fetch_semantic_fk_ends"].assert_called_once_with("gfn")


def test_an_sql_attribute_joining_tables_is_written_on_its_measured_table(dal) -> None:
    _classified(dal, _Classification(sql_attributes=[_sessions_per_zone()]))

    counts = sup.finish_supplement_digest(sup.start_supplement_digest("gfn"))

    kwargs = dal["create_sql_attribute"].call_args.kwargs
    assert "JOIN gfn.sessions" in kwargs["expression"]
    assert kwargs["term_id"] == "term:seats"
    assert counts.sql_attributes == 1
    (entry,) = dal["mark_supplement_digested"].call_args.args[3]["sql_attributes"]
    assert entry["tables"] == ["gfn.balance_v", "gfn.sessions"]


def test_an_sql_attribute_reading_an_unknown_table_is_dropped(dal) -> None:
    attr = _sessions_per_zone().model_copy(update={"other_tables": ["gfn.nowhere"]})
    _classified(dal, _Classification(sql_attributes=[attr]))

    (pending,) = sup.start_supplement_digest("gfn").pending

    assert pending.sql_attributes == []
    assert pending.dropped == [
        "SQL attribute 'Sessions per zone seat' on gfn.balance_v, gfn.nowhere"
    ]


def test_a_retry_saved_before_other_tables_existed_still_resumes(dal) -> None:
    single = _paid_tiers().model_dump()
    del single["other_tables"]
    _retry(
        dal,
        {
            "notes": [],
            "dropped": [],
            "sql_attributes": [{"item": single, "entry": None}],
            "foreign_keys": [],
            "redescribed": [],
            "redo": [],
        },
    )

    (pending,) = sup.start_supplement_digest("gfn").pending

    assert pending.sql_attributes[0].other_tables == []


# --------------------------------------------------------------------------
# a Supplement about several tables is asked once more for joins
# --------------------------------------------------------------------------

_ACROSS = "Seats per session: High_SeatsDesired of balance_v over the rows of sessions."


def _answers(
    dal: dict[str, MagicMock], first: _Classification, joins: list[_SqlAttribute]
) -> None:
    dal["fetch_undigested_supplements"].return_value = [
        {"id": "p1", "content": _ACROSS}
    ]

    def invoke(_llm, _messages, schema):
        return first if schema is _Classification else sup._Joins(sql_attributes=joins)

    dal["invoke_with_structured_output"].side_effect = invoke


def _schemas_asked(dal: dict[str, MagicMock]) -> list[type]:
    return [c.args[2] for c in dal["invoke_with_structured_output"].call_args_list]


def test_a_statement_about_several_tables_is_asked_for_joins(dal) -> None:
    _answers(dal, _Classification(), [_sessions_per_zone()])

    (pending,) = sup.start_supplement_digest("gfn").pending

    assert _schemas_asked(dal) == [_Classification, sup._Joins]
    prompt = dal["invoke_with_structured_output"].call_args.args[1][1].content
    assert "gfn.balance_v" in prompt and "gfn.sessions" in prompt
    assert "gfn.zones" not in prompt
    assert [a.name for a in pending.sql_attributes] == ["Sessions per zone seat"]


def test_a_single_table_answer_to_the_join_question_is_ignored(dal) -> None:
    _answers(dal, _Classification(), [_paid_tiers()])

    (pending,) = sup.start_supplement_digest("gfn").pending

    assert pending.sql_attributes == []


def test_no_join_question_when_the_classification_already_joined(dal) -> None:
    _answers(dal, _Classification(sql_attributes=[_sessions_per_zone()]), [])

    sup.start_supplement_digest("gfn")

    assert _schemas_asked(dal) == [_Classification]


def test_no_join_question_for_a_statement_about_one_table(dal) -> None:
    sup.start_supplement_digest("gfn")

    assert _schemas_asked(dal) == [_Classification]


def test_items_on_two_tables_raise_the_question_without_naming_them(dal) -> None:
    _answers(
        dal,
        _Classification(
            notes=[
                _Note(table="gfn.zones", text="One row per zone."),
                _Note(table="gfn.empty", text="Unused."),
            ]
        ),
        [],
    )
    dal["fetch_undigested_supplements"].return_value = [
        {"id": "p1", "content": "Zones are listed once; the other one is unused."}
    ]

    sup.start_supplement_digest("gfn")

    assert _schemas_asked(dal) == [_Classification, sup._Joins]


def test_a_column_only_one_table_has_counts_as_naming_it(dal) -> None:
    catalog = sup._Catalog(_catalog_rows(), [])

    assert catalog.mentioned("Low_SeatsDesired against zone_id") == {
        "t:balance_v",
        "t:sessions",
    }


def test_a_column_named_like_a_word_does_not_count(dal) -> None:
    catalog = sup._Catalog(_catalog_rows(), [])

    assert catalog.mentioned("the id of each row") == set()
