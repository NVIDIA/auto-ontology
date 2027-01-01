# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Supplement digest, with the DAL, the search, the model and the writers stubbed."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any
from unittest.mock import MagicMock

import pytest

from auto_ontology.semantic import supplements as sup
from auto_ontology.semantic.supplements import (
    _Classification,
    _Contradictions,
    _Definitions,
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


def _terms(*, certified: bool = False, edited: bool = False) -> list[dict[str, Any]]:
    return [
        {
            "table_id": "t:balance_v",
            "term_id": "term:zone",
            "term_name": "Zone",
            "term_description": "A data center zone.",
            "description_certified": False,
            "edited": False,
        },
        {
            "table_id": "t:balance_v",
            "term_id": "term:seats",
            "term_name": "Seat Demand",
            "term_description": "Seats wanted per tier.",
            "description_certified": certified,
            "edited": edited,
        },
    ]


def _drafts(prompt: str) -> _Definitions:
    """The drafts the second phase was shown, handed back unchanged."""
    block = prompt.split("Drafts:\n", 1)[1]
    return _Definitions(
        sql_attributes=[
            _SqlAttribute.model_validate(json.loads(line))
            for line in block.splitlines()
            if line.startswith("{")
        ]
    )


@pytest.fixture
def dal(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    answers: dict[type, Any] = {
        _Classification: _Classification(),
        _Definitions: _drafts,
        _Contradictions: _Contradictions(),
    }

    def invoke(_llm, messages, schema):
        answer = answers[schema]
        if isinstance(answer, Exception):
            raise answer
        return answer(messages[1].content) if callable(answer) else answer

    model = MagicMock(side_effect=invoke)
    model.answers = answers
    mocks = {
        "fetch_undigested_supplements": MagicMock(
            return_value=[{"id": "p1", "content": _PAID}]
        ),
        "fetch_digested_supplements_with_missing_tables": MagicMock(return_value=[]),
        "clear_supplement_digest": MagicMock(return_value=True),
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
        "fetch_curated_attributes_of_columns": MagicMock(return_value=[]),
        "replace_supplement_notes": MagicMock(return_value=set()),
        "mark_supplement_digested": MagicMock(return_value=True),
        "mark_supplement_failed": MagicMock(return_value=True),
        "delete_orphan_supplement_notes": MagicMock(return_value=[]),
        "fetch_term_and_column_attributes_for_embedding": MagicMock(
            return_value=(None, [])
        ),
        "build_semantic_embedder": MagicMock(),
        "to_vdb_records": MagicMock(side_effect=lambda rows: [rows] if rows else []),
        "create_sql_attribute": MagicMock(return_value={"id": "sa1"}),
        "delete_sql_attribute_node": MagicMock(),
        "lock_uncurated_sql_attribute": MagicMock(return_value=True),
        "link_supplement_sql_attribute": MagicMock(),
        "fetch_supplement_sql_attributes": MagicMock(return_value=[]),
        "fetch_orphan_supplement_sql_attributes": MagicMock(return_value=[]),
        "unlink_curated_supplement_sql_attributes": MagicMock(return_value=0),
        "write_transaction": MagicMock(side_effect=nullcontext),
        "term_reembed_lock": MagicMock(side_effect=lambda _term_id: nullcontext()),
        "get_semantic_vdb": MagicMock(),
        "is_cancelled": MagicMock(return_value=False),
        "information": MagicMock(return_value="No matches for 'x'."),
        "get_llm_client": MagicMock(),
        "invoke_with_structured_output": model,
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(sup, name, mock)
    return mocks


def _answer(dal: dict[str, MagicMock], schema: type, answer: Any) -> None:
    """What the model answers for *schema*: a result, an exception to raise, or a function of the prompt."""
    dal["invoke_with_structured_output"].answers[schema] = answer


def _classified(dal: dict[str, MagicMock], result: _Classification) -> None:
    _answer(dal, _Classification, result)


def _prompts(dal: dict[str, MagicMock], schema: type) -> list[str]:
    return [
        c.args[1][1].content
        for c in dal["invoke_with_structured_output"].call_args_list
        if c.args[2] is schema
    ]


def _schemas_asked(dal: dict[str, MagicMock]) -> list[type]:
    return [c.args[2] for c in dal["invoke_with_structured_output"].call_args_list]


def _recorded(dal: dict[str, MagicMock]) -> dict[str, Any]:
    return dal["mark_supplement_digested"].call_args.args[3]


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
# the first phase: search, classify, store notes
# --------------------------------------------------------------------------


def test_nothing_to_digest_asks_nothing(dal: dict[str, MagicMock]) -> None:
    dal["fetch_undigested_supplements"].return_value = []

    counts = sup.digest_supplements("gfn")

    assert counts.supplements == 0
    dal["invoke_with_structured_output"].assert_not_called()
    dal["fetch_supplement_catalog"].assert_not_called()
    dal["information"].assert_not_called()


def test_the_classifier_reads_the_statement_and_the_tables_it_names(
    dal: dict[str, MagicMock],
) -> None:
    sup.digest_supplements("gfn")

    (prompt,) = _prompts(dal, _Classification)
    assert _PAID in prompt
    assert "columns: zone, High_SeatsDesired" in prompt
    assert "Terms: Zone, Seat Demand" in prompt
    assert "gfn.sessions" not in prompt


def test_the_statement_is_searched_whole_and_by_sentence(
    dal: dict[str, MagicMock],
) -> None:
    dal["fetch_undigested_supplements"].return_value = [
        {"id": "p1", "content": "High is paid. Low is free."}
    ]

    sup.digest_supplements("gfn")

    queries = [c.args[1] for c in dal["information"].call_args_list]
    assert queries == ["High is paid. Low is free.", "High is paid.", "Low is free."]
    ctx = dal["information"].call_args.args[0]
    assert ctx.database_name == "gfn" and ctx.connectors == []


def test_what_the_search_shows_reaches_the_classifier_with_its_tables(
    dal: dict[str, MagicMock],
) -> None:
    dal["information"].return_value = (
        "TERM Zone — A data center zone.\n  Stored in: gfn.zones\n\n"
        "COLUMN gfn.sessions.zone_id (text)"
    )

    sup.digest_supplements("gfn")

    (prompt,) = _prompts(dal, _Classification)
    assert "TERM Zone — A data center zone." in prompt
    tables = prompt.split("Tables:\n", 1)[1]
    assert {"gfn.balance_v", "gfn.zones", "gfn.sessions"} <= set(tables.split())
    assert "gfn.empty" not in tables


def test_the_search_results_are_not_repeated(dal: dict[str, MagicMock]) -> None:
    dal["fetch_undigested_supplements"].return_value = [
        {"id": "p1", "content": "High is paid. Low is free."}
    ]
    dal["information"].return_value = "TABLE gfn.zones — Zones."

    sup.digest_supplements("gfn")

    (prompt,) = _prompts(dal, _Classification)
    assert prompt.count("TABLE gfn.zones — Zones.") == 1


def test_with_no_table_found_the_classifier_sees_them_all(
    dal: dict[str, MagicMock],
) -> None:
    dal["fetch_undigested_supplements"].return_value = [
        {"id": "p1", "content": "Seats are counted hourly."}
    ]

    sup.digest_supplements("gfn")

    (prompt,) = _prompts(dal, _Classification)
    assert "gfn.sessions" in prompt and "gfn.zones" in prompt
    assert "(nothing)" in prompt


def test_notes_are_resolved_and_stored(dal: dict[str, MagicMock]) -> None:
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

    sup.digest_supplements("gfn")

    prompt_id, table_ids, notes, content = dal[
        "replace_supplement_notes"
    ].call_args.args
    assert prompt_id == "p1" and content == _PAID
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


def test_names_not_in_the_catalog_are_dropped(dal: dict[str, MagicMock]) -> None:
    _classified(
        dal,
        _Classification(
            notes=[
                _Note(table="gfn.balance_v", text="Kept."),
                _Note(table="gfn.nowhere", text="Dropped."),
                _Note(table="gfn.balance_v", column="nope", text="Dropped."),
            ],
        ),
    )

    sup.digest_supplements("gfn")

    result = _recorded(dal)
    assert [n["text"] for n in result["notes"]] == ["Kept."]
    assert result["dropped"] == [
        "note on gfn.nowhere",
        "note on gfn.balance_v.nope",
    ]


def test_the_tables_not_in_the_catalog_are_recorded_as_missing(
    dal: dict[str, MagicMock],
) -> None:
    _classified(
        dal,
        _Classification(
            notes=[
                _Note(table="gfn.billing", text="In USD."),
                _Note(table="gfn.balance_v", column="nope", text="x"),
            ],
            sql_attributes=[
                _paid_tiers().model_copy(
                    update={"other_tables": ["gfn.Billing", "gfn.plans"]}
                )
            ],
        ),
    )

    sup.digest_supplements("gfn")

    assert _recorded(dal)["missing_tables"] == ["gfn.billing", "gfn.plans"]


def test_nothing_missing_records_no_missing_tables(dal: dict[str, MagicMock]) -> None:
    sup.digest_supplements("gfn")

    assert "missing_tables" not in _recorded(dal)


def test_a_supplement_is_digested_again_once_a_missing_table_exists(
    dal: dict[str, MagicMock],
) -> None:
    dal["fetch_digested_supplements_with_missing_tables"].return_value = [
        {"id": "p0", "missing_tables": ["gfn.nope", "Zones"]},
        {"id": "p9", "missing_tables": ["gfn.nope"]},
    ]
    order: list[str] = []
    dal["clear_supplement_digest"].side_effect = lambda *a: order.append("clear")
    pulled = dal["fetch_undigested_supplements"].return_value
    dal["fetch_undigested_supplements"].side_effect = lambda db: (
        order.append("pull") or pulled
    )

    sup.digest_supplements("gfn")

    dal["clear_supplement_digest"].assert_called_once_with("p0", "gfn")
    assert order == ["clear", "pull"]


def test_with_nothing_missing_the_catalog_is_not_read_for_it(
    dal: dict[str, MagicMock],
) -> None:
    dal["fetch_undigested_supplements"].return_value = []

    sup.digest_supplements("gfn")

    dal["fetch_supplement_catalog"].assert_not_called()
    dal["clear_supplement_digest"].assert_not_called()


def test_a_retry_keeps_the_missing_tables(dal: dict[str, MagicMock]) -> None:
    _retry(
        dal,
        {"notes": [], "dropped": [], "sql_attributes": [], "missing_tables": ["x"]},
    )

    sup.digest_supplements("gfn")

    assert _recorded(dal)["missing_tables"] == ["x"]


def test_undigested_means_undigested_by_this_database(
    dal: dict[str, MagicMock],
) -> None:
    sup.digest_supplements("gfn")

    dal["fetch_undigested_supplements"].assert_called_once_with("gfn")
    dal["delete_orphan_supplement_notes"].assert_called_once()


def test_a_supplement_about_another_database_is_digested_here_as_nothing(
    dal: dict[str, MagicMock],
) -> None:
    _classified(dal, _Classification(notes=[_Note(table="other.t", text="x")]))

    counts = sup.digest_supplements("gfn")

    assert counts.supplements == 1
    _, database, _, result = dal["mark_supplement_digested"].call_args.args
    assert database == "gfn" and result["dropped"] == ["note on other.t"]
    dal["mark_supplement_failed"].assert_not_called()


def test_a_failed_classification_is_recorded_and_spares_the_others(
    dal: dict[str, MagicMock],
) -> None:
    dal["fetch_undigested_supplements"].return_value = [
        {"id": "p1", "content": "a"},
        {"id": "p2", "content": "b"},
    ]

    def classify(prompt: str) -> _Classification:
        if prompt.startswith("Statement:\na\n"):
            raise RuntimeError("LLM down")
        return _Classification()

    _classified(dal, classify)

    counts = sup.digest_supplements("gfn")

    assert counts.supplements == 1
    dal["mark_supplement_failed"].assert_called_once()
    assert dal["mark_supplement_failed"].call_args.args[:3] == ("p1", "gfn", "a")
    assert dal["mark_supplement_digested"].call_args.args[0] == "p2"


# --------------------------------------------------------------------------
# writing: SQL attributes, FKs, descriptions, stamps
# --------------------------------------------------------------------------


def test_a_statement_with_nothing_to_store_is_still_digested(
    dal: dict[str, MagicMock],
) -> None:
    counts = sup.digest_supplements("gfn")

    assert counts.supplements == 1
    prompt_id, database, content, result = dal[
        "mark_supplement_digested"
    ].call_args.args
    assert (prompt_id, database, content) == ("p1", "gfn", _PAID)
    assert result["database"] == "gfn"
    assert result["sql_attributes"] == result["notes"] == []


def test_an_sql_attribute_joins_the_term_of_the_columns_it_reads(
    dal: dict[str, MagicMock],
) -> None:
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))

    counts = sup.digest_supplements("gfn")

    kwargs = dal["create_sql_attribute"].call_args.kwargs
    assert kwargs["term_id"] == "term:seats"
    assert kwargs["connector"] == "gfn"
    assert kwargs["source"] == "supplement"
    assert counts.sql_attributes == 1
    (entry,) = _recorded(dal)["sql_attributes"]
    assert entry["id"] == "sa1" and entry["term"] == "Seat Demand"


def test_the_named_term_wins(dal: dict[str, MagicMock]) -> None:
    _classified(
        dal,
        _Classification(
            sql_attributes=[_paid_tiers().model_copy(update={"term": "zone"})]
        ),
    )

    sup.digest_supplements("gfn")

    assert dal["create_sql_attribute"].call_args.kwargs["term_id"] == "term:zone"


def test_output_aliases_do_not_choose_the_term(dal: dict[str, MagicMock]) -> None:
    expression = (
        "SELECT zone AS High_SeatsDesired, COUNT(*) AS Highest_SeatsDesired "
        "FROM gfn.balance_v GROUP BY zone"
    )
    _classified(
        dal,
        _Classification(
            sql_attributes=[_paid_tiers().model_copy(update={"expression": expression})]
        ),
    )

    sup.digest_supplements("gfn")

    assert dal["create_sql_attribute"].call_args.kwargs["term_id"] == "term:zone"


def test_the_tables_recorded_are_those_the_sql_reads(dal: dict[str, MagicMock]) -> None:
    expression = (
        "SELECT COUNT(*) FROM gfn.balance_v b JOIN gfn.sessions s ON s.zone_id = b.zone"
    )
    _classified(
        dal,
        _Classification(
            sql_attributes=[
                _paid_tiers().model_copy(
                    update={"expression": expression, "other_tables": []}
                )
            ]
        ),
    )

    sup.digest_supplements("gfn")

    (entry,) = _recorded(dal)["sql_attributes"]
    assert entry["tables"] == ["gfn.balance_v", "gfn.sessions"]


def test_a_rejected_sql_attribute_is_recorded_not_raised(
    dal: dict[str, MagicMock],
) -> None:
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))
    dal["create_sql_attribute"].side_effect = SqlAttributeNameConflict("taken")

    counts = sup.digest_supplements("gfn")

    assert counts.sql_attributes == 0
    (entry,) = _recorded(dal)["sql_attributes"]
    assert entry["error"] == "taken"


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


def test_notes_never_rewrite_a_description(dal: dict[str, MagicMock]) -> None:
    _noted(dal)

    counts = sup.digest_supplements("gfn")

    assert _schemas_asked(dal) == [_Classification]
    (call,) = dal["replace_supplement_notes"].call_args_list
    assert [n["text"] for n in call.args[2]] == ["High is a paid tier."]
    assert counts.notes == 1
    assert "redescribed" not in _recorded(dal)


def _row(node_id: str) -> dict[str, Any]:
    return {"text": node_id, "metadata": {"id": node_id, "embedding": [0.1]}}


def _embedded(dal: dict[str, MagicMock], refused: set[str] = frozenset()) -> MagicMock:
    """An embedder that embeds each Term with its one attribute, except *refused* ids."""
    dal["fetch_term_and_column_attributes_for_embedding"].side_effect = lambda tid: (
        {"id": tid, "name": tid, "database_name": "gfn"},
        [{"id": f"a:{tid}"}],
    )
    embedder = dal["build_semantic_embedder"].return_value
    embedder.embed_term_rows.side_effect = lambda term, attrs: [
        _row(i) for i in (term["id"], *(a["id"] for a in attrs)) if i not in refused
    ]
    embedder.vdb.fetch_rows_for_diff.return_value = {
        node: [("old text", None, f"row:{node}")]
        for node in ("term:zone", "a:term:zone", "term:seats", "a:term:seats")
    }
    return embedder


def test_the_terms_of_tables_whose_notes_changed_are_reembedded(
    dal: dict[str, MagicMock],
) -> None:
    _noted(dal)
    dal["replace_supplement_notes"].return_value = {"t:balance_v"}
    embedder = _embedded(dal)
    order: list[str] = []
    embedder.vdb.run.side_effect = lambda *a, **k: order.append("write")
    embedder.vdb.delete_superseded.side_effect = lambda old: order.append("delete")

    @contextmanager
    def lock(term_id: str) -> Iterator[None]:
        order.append(f"lock {term_id}")
        yield
        order.append("unlock")

    dal["term_reembed_lock"].side_effect = lock

    sup.digest_supplements("gfn")

    assert {"t:balance_v"} in [
        set(c.args[0]) for c in dal["fetch_table_terms"].call_args_list
    ]
    assert all(c.kwargs == {"upsert": True} for c in embedder.vdb.run.call_args_list)
    # Each Term is held from reading its notes to writing its rows.
    assert order == [
        "lock term:seats",
        "write",
        "delete",
        "unlock",
        "lock term:zone",
        "write",
        "delete",
        "unlock",
    ]
    deleted = {}
    for c in embedder.vdb.delete_superseded.call_args_list:
        deleted.update(c.args[0])
    assert deleted == {
        "term:zone": ["row:term:zone"],
        "a:term:zone": ["row:a:term:zone"],
        "term:seats": ["row:term:seats"],
        "a:term:seats": ["row:a:term:seats"],
    }
    embedder.vdb.fetch_rows_for_diff.assert_called_once_with(
        "gfn", ["Term", "ColumnAttribute"]
    )
    dal["build_semantic_embedder"].assert_called_once_with("gfn")


def test_an_attribute_the_endpoint_refuses_keeps_its_old_vector(
    dal: dict[str, MagicMock],
) -> None:
    _noted(dal)
    dal["replace_supplement_notes"].return_value = {"t:balance_v"}
    embedder = _embedded(dal, refused={"a:term:zone"})

    sup.digest_supplements("gfn")

    deleted = set()
    for c in embedder.vdb.delete_superseded.call_args_list:
        deleted |= set(c.args[0])
    assert "a:term:zone" not in deleted and "term:zone" in deleted


@pytest.mark.parametrize("failing", ["embed", "write"])
def test_a_failed_reembed_keeps_the_old_vectors(
    dal: dict[str, MagicMock], failing: str
) -> None:
    _noted(dal)
    dal["replace_supplement_notes"].return_value = {"t:balance_v"}
    embedder = _embedded(dal)
    if failing == "embed":
        embedder.embed_term_rows.side_effect = RuntimeError("embed down")
    else:
        embedder.vdb.run.side_effect = RuntimeError("write failed")

    counts = sup.digest_supplements("gfn")

    embedder.vdb.delete_superseded.assert_not_called()
    embedder.vdb.delete_by_id.assert_not_called()
    assert counts.supplements == 1


def _described(certified: bool, edited: bool = False) -> list[dict[str, Any]]:
    return [
        {
            "attribute_id": "a:high",
            "attribute_name": "High Seats Desired",
            "description": "Seats wanted in tier High, all free.",
            "certified": certified,
            "edited": edited,
            "column_id": "c:balance_v.High_SeatsDesired",
            "column_name": "High_SeatsDesired",
            "table_id": "t:balance_v",
            "table_name": "balance_v",
            "term_name": "Seat Demand",
            "term_description": None,
        }
    ]


@pytest.mark.parametrize(
    "described",
    [_described(certified=True), _described(certified=False, edited=True)],
    ids=["certified", "edited"],
)
def test_a_note_contradicting_a_curated_description_is_not_stored(
    dal: dict[str, MagicMock], described: list[dict[str, Any]]
) -> None:
    _noted(dal)
    dal["fetch_curated_attributes_of_columns"].return_value = described
    _answer(dal, _Contradictions, _Contradictions(notes=[1, 7]))

    counts = sup.digest_supplements("gfn")

    dal["fetch_curated_attributes_of_columns"].assert_called_once_with(
        {"c:balance_v.High_SeatsDesired"}
    )
    (prompt,) = _prompts(dal, _Contradictions)
    assert "1. On gfn.balance_v.High_SeatsDesired: High is a paid tier." in prompt
    assert (
        "- attribute High Seats Desired: Seats wanted in tier High, all free." in prompt
    )
    (call,) = dal["replace_supplement_notes"].call_args_list
    assert call.args[2] == []
    assert counts.notes == 0
    assert _recorded(dal)["dropped"] == [
        "note on gfn.balance_v.High_SeatsDesired: contradicts a certified or "
        "edited description"
    ]


def test_a_note_agreeing_with_a_curated_description_is_stored(
    dal: dict[str, MagicMock],
) -> None:
    _noted(dal)
    dal["fetch_curated_attributes_of_columns"].return_value = _described(True)

    counts = sup.digest_supplements("gfn")

    assert _Contradictions in _schemas_asked(dal)
    assert counts.notes == 1 and _recorded(dal)["dropped"] == []


@pytest.mark.parametrize("mark", ["certified", "edited"])
def test_a_table_note_is_checked_against_the_curated_terms_of_its_table(
    dal: dict[str, MagicMock], mark: str
) -> None:
    _classified(
        dal,
        _Classification(
            notes=[
                _Note(table="gfn.balance_v", text="One row per hour."),
                _Note(table="gfn.zones", text="Zone codes."),
            ]
        ),
    )
    dal["fetch_table_terms"].return_value = _terms(**{mark: True})

    sup.digest_supplements("gfn")

    (prompt,) = _prompts(dal, _Contradictions)
    assert "1. On gfn.balance_v: One row per hour." in prompt
    assert "- Term Seat Demand: Seats wanted per tier." in prompt
    assert "Term Zone" not in prompt and "Zone codes." not in prompt


def test_a_failed_check_is_retried_without_classifying_again(
    dal: dict[str, MagicMock],
) -> None:
    _noted(dal)
    dal["fetch_curated_attributes_of_columns"].return_value = _described(True)
    _answer(dal, _Contradictions, RuntimeError("LLM down"))
    dal["replace_supplement_notes"].return_value = {"t:zones"}

    counts = sup.digest_supplements("gfn")

    assert counts.supplements == 0
    assert "checking its notes" in _failed_reason(dal)
    dal["replace_supplement_notes"].assert_called_once_with(
        "p1", sup._Catalog.load("gfn").tables, [], _PAID
    )
    assert {"t:zones"} in [
        set(c.args[0]) for c in dal["fetch_table_terms"].call_args_list
    ]
    dal["replace_supplement_notes"].return_value = set()
    state = _saved_state(dal)
    assert state["checked"] is False and state["defined"] is False
    assert state["notes_stored"] is False

    _retry(dal, state)
    dal["replace_supplement_notes"].reset_mock()
    _answer(dal, _Contradictions, _Contradictions())
    counts = sup.digest_supplements("gfn")

    dal["replace_supplement_notes"].assert_called_once()
    assert _Classification not in _schemas_asked(dal)
    assert _Contradictions in _schemas_asked(dal)
    assert counts.supplements == 1 and counts.notes == 1


def test_a_compilation_cancelled_after_the_classification_stamps_nothing(
    dal: dict[str, MagicMock],
) -> None:
    dal["is_cancelled"].side_effect = lambda: dal["replace_supplement_notes"].called

    sup.digest_supplements("gfn")

    dal["replace_supplement_notes"].assert_called_once()
    dal["mark_supplement_digested"].assert_not_called()


def test_an_edit_during_the_digest_is_not_counted(dal: dict[str, MagicMock]) -> None:
    dal["mark_supplement_digested"].return_value = False

    counts = sup.digest_supplements("gfn")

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
    for name in ("mark_supplement_failed", "mark_supplement_digested", "information"):
        dal[name].reset_mock()
    dal["invoke_with_structured_output"].reset_mock()


def test_an_sql_attribute_whose_table_has_no_term_is_retried(
    dal: dict[str, MagicMock],
) -> None:
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))
    dal["fetch_table_terms"].return_value = []

    counts = sup.digest_supplements("gfn")

    dal["create_sql_attribute"].assert_not_called()
    assert counts.supplements == 0
    assert "gfn.balance_v has no Term" in _failed_reason(dal)


# --------------------------------------------------------------------------
# a retry resumes the failed digest: no new search or model call, no second write
# --------------------------------------------------------------------------


def test_a_retry_redoes_only_what_was_left_undone(dal: dict[str, MagicMock]) -> None:
    written = _paid_tiers()
    waiting = _paid_tiers().model_copy(
        update={
            "name": "Zone Seats",
            "expression": "SELECT SUM(High_SeatsDesired) FROM gfn.balance_v",
            "term": "nope",
        }
    )
    _classified(dal, _Classification(sql_attributes=[written, waiting]))
    dal["create_sql_attribute"].side_effect = [{"id": "sa1"}, RuntimeError("lost")]
    sup.digest_supplements("gfn")
    state = _saved_state(dal)
    assert [s["entry"] and s["entry"]["id"] for s in state["sql_attributes"]] == [
        "sa1",
        None,
    ]
    assert state["notes_stored"] is True

    _retry(dal, state)
    dal["replace_supplement_notes"].reset_mock()
    dal["create_sql_attribute"].reset_mock(side_effect=True)
    dal["create_sql_attribute"].return_value = {"id": "sa2"}
    counts = sup.digest_supplements("gfn")

    # Rewriting the stored notes would bring one back where a person removed it.
    dal["replace_supplement_notes"].assert_not_called()
    dal["invoke_with_structured_output"].assert_not_called()
    dal["information"].assert_not_called()
    (call,) = dal["create_sql_attribute"].call_args_list
    assert call.kwargs["name"] == "Zone Seats"
    assert counts.sql_attributes == 1
    assert [a["id"] for a in _recorded(dal)["sql_attributes"]] == ["sa1", "sa2"]


def _resumed(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "notes": [],
        "dropped": [],
        "sql_attributes": [],
        "foreign_keys": [],
        **state,
    }


def test_a_retry_drops_notes_on_tables_no_longer_in_the_catalog(
    dal: dict[str, MagicMock],
) -> None:
    _retry(
        dal,
        _resumed(
            {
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
                ]
            }
        ),
    )

    sup.digest_supplements("gfn")

    result = _recorded(dal)
    assert [n["text"] for n in result["notes"]] == ["Kept."]
    assert result["dropped"] == ["note on t:gone"]
    dal["invoke_with_structured_output"].assert_not_called()


def test_the_classifier_is_not_asked_for_foreign_keys(
    dal: dict[str, MagicMock],
) -> None:
    assert set(_Classification.model_fields) == {"sql_attributes", "notes"}


def test_a_retry_saved_with_foreign_keys_resumes_without_them(
    dal: dict[str, MagicMock],
) -> None:
    fk = {"column": "gfn.sessions.zone_id", "references": "gfn.zones.id"}
    _retry(dal, _resumed({"foreign_keys": [{"item": fk, "entry": None}]}))

    counts = sup.digest_supplements("gfn")

    assert counts.supplements == 1
    assert "foreign_keys" not in _recorded(dal)
    dal["mark_supplement_failed"].assert_not_called()


def test_a_retry_saved_before_other_tables_existed_still_resumes(
    dal: dict[str, MagicMock],
) -> None:
    single = _paid_tiers().model_dump()
    del single["other_tables"]
    _retry(dal, _resumed({"sql_attributes": [{"item": single, "entry": None}]}))

    sup.digest_supplements("gfn")

    (entry,) = _recorded(dal)["sql_attributes"]
    assert entry["tables"] == ["gfn.balance_v"] and entry["id"] == "sa1"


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


def test_the_classifier_sees_the_references_between_tables(
    dal: dict[str, MagicMock],
) -> None:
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
    dal["fetch_undigested_supplements"].return_value = [
        {"id": "p1", "content": "Each session has a zone_id."}
    ]

    sup.digest_supplements("gfn")

    (prompt,) = _prompts(dal, _Classification)
    assert "references: zone_id -> zones.id" in prompt
    dal["fetch_semantic_fk_ends"].assert_called_once_with("gfn")


def test_an_sql_attribute_joining_tables_is_written_on_its_measured_table(
    dal: dict[str, MagicMock],
) -> None:
    _classified(dal, _Classification(sql_attributes=[_sessions_per_zone()]))

    counts = sup.digest_supplements("gfn")

    kwargs = dal["create_sql_attribute"].call_args.kwargs
    assert "JOIN gfn.sessions" in kwargs["expression"]
    assert kwargs["term_id"] == "term:seats"
    assert counts.sql_attributes == 1
    (entry,) = _recorded(dal)["sql_attributes"]
    assert entry["tables"] == ["gfn.balance_v", "gfn.sessions"]


def test_an_sql_attribute_reading_an_unknown_table_is_dropped(
    dal: dict[str, MagicMock],
) -> None:
    attr = _sessions_per_zone().model_copy(update={"other_tables": ["gfn.nowhere"]})
    _classified(dal, _Classification(sql_attributes=[attr]))

    sup.digest_supplements("gfn")

    dal["create_sql_attribute"].assert_not_called()
    assert _recorded(dal)["dropped"] == [
        "SQL attribute 'Sessions per zone seat' on gfn.balance_v, gfn.nowhere"
    ]


@pytest.mark.parametrize(
    "expression",
    [
        "SELECT * FROM gfn.balance_v WHERE High_SeatsDesired > 0",
        "select distinct b.* from gfn.balance_v b",
    ],
)
def test_a_query_that_only_selects_rows_is_dropped(
    dal: dict[str, MagicMock], expression: str
) -> None:
    attr = _paid_tiers().model_copy(update={"expression": expression})
    _classified(dal, _Classification(sql_attributes=[attr]))
    _answer(dal, _Definitions, _Definitions(sql_attributes=[attr]))

    sup.digest_supplements("gfn")

    dal["create_sql_attribute"].assert_not_called()
    assert _recorded(dal)["dropped"][-1] == (
        f"SQL attribute {attr.name!r}: a filter, not a value"
    )


def test_a_query_computing_per_row_is_kept(dal: dict[str, MagicMock]) -> None:
    attr = _paid_tiers().model_copy(
        update={
            "expression": "SELECT High_SeatsDesired * 2 AS seats FROM gfn.balance_v"
        }
    )
    _classified(dal, _Classification(sql_attributes=[attr]))
    _answer(dal, _Definitions, _Definitions(sql_attributes=[attr]))

    sup.digest_supplements("gfn")

    dal["create_sql_attribute"].assert_called_once()


def test_a_second_query_with_the_same_name_is_dropped(
    dal: dict[str, MagicMock],
) -> None:
    again = _paid_tiers().model_copy(
        update={"expression": "SELECT MAX(High_SeatsDesired) FROM gfn.balance_v"}
    )
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))
    _answer(dal, _Definitions, _Definitions(sql_attributes=[_paid_tiers(), again]))

    sup.digest_supplements("gfn")

    dal["create_sql_attribute"].assert_called_once()
    assert _recorded(dal)["dropped"] == [f"SQL attribute {again.name!r}: repeated"]


def test_a_written_sql_attribute_is_linked_to_its_supplement(
    dal: dict[str, MagicMock],
) -> None:
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))

    sup.digest_supplements("gfn")

    dal["link_supplement_sql_attribute"].assert_called_once_with("p1", "gfn", "sa1")


def test_a_new_text_removes_what_the_old_one_wrote_before_writing(
    dal: dict[str, MagicMock],
) -> None:
    dal["fetch_supplement_sql_attributes"].return_value = ["old1", "old2"]
    order: list[str] = []
    dal["delete_sql_attribute_node"].side_effect = lambda aid: order.append(aid) or {}
    dal["create_sql_attribute"].side_effect = lambda **kw: (
        order.append("create") or {"id": "sa1"}
    )
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))

    sup.digest_supplements("gfn")

    dal["fetch_supplement_sql_attributes"].assert_called_once_with("p1", "gfn")
    assert order == ["old1", "old2", "create"]


def test_a_retry_keeps_what_the_same_text_wrote(dal: dict[str, MagicMock]) -> None:
    _retry(dal, {"notes": [], "dropped": [], "sql_attributes": []})

    sup.digest_supplements("gfn")

    dal["fetch_supplement_sql_attributes"].assert_not_called()
    dal["delete_sql_attribute_node"].assert_not_called()


def test_the_sql_attributes_of_deleted_supplements_are_removed(
    dal: dict[str, MagicMock],
) -> None:
    dal["fetch_orphan_supplement_sql_attributes"].return_value = ["gone1"]
    dal["fetch_undigested_supplements"].return_value = []

    sup.digest_supplements("gfn")

    dal["delete_sql_attribute_node"].assert_called_once_with("gone1")


def test_a_failed_removal_keeps_the_supplement_pending(
    dal: dict[str, MagicMock],
) -> None:
    dal["fetch_supplement_sql_attributes"].return_value = ["old1"]
    dal["delete_sql_attribute_node"].side_effect = RuntimeError("db down")
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))

    counts = sup.digest_supplements("gfn")

    assert counts.supplements == 0
    dal["invoke_with_structured_output"].assert_not_called()
    dal["create_sql_attribute"].assert_not_called()
    args = dal["mark_supplement_failed"].call_args.args
    assert "old1" in args[3] and len(args) == 4


def test_the_old_sql_attributes_go_before_the_searches(
    dal: dict[str, MagicMock],
) -> None:
    order: list[str] = []
    dal["fetch_supplement_sql_attributes"].return_value = ["old1"]
    dal["delete_sql_attribute_node"].side_effect = lambda aid: order.append("delete")
    dal["information"].side_effect = lambda *_, **__: (
        order.append("search") or "No matches for 'x'."
    )

    sup.digest_supplements("gfn")

    assert "search" in order
    assert order.index("delete") < order.index("search")


def test_curated_sql_attributes_are_released_before_any_removal(
    dal: dict[str, MagicMock],
) -> None:
    order: list[str] = []
    dal["unlink_curated_supplement_sql_attributes"].side_effect = lambda: (
        order.append("release") or 1
    )
    dal["fetch_orphan_supplement_sql_attributes"].side_effect = lambda: (
        order.append("find orphans") or ["gone1"]
    )
    dal["delete_sql_attribute_node"].side_effect = lambda aid: order.append("delete")
    dal["fetch_undigested_supplements"].return_value = []

    sup.digest_supplements("gfn")

    assert order == ["release", "find orphans", "delete"]


def test_an_edited_supplement_loses_its_old_notes_before_the_stages(
    dal: dict[str, MagicMock],
) -> None:
    sup.remove_stale_supplements("gfn")

    tables = {row["table_id"] for row in _catalog_rows()}
    dal["replace_supplement_notes"].assert_called_once_with("p1", tables, [])
    dal["fetch_orphan_supplement_sql_attributes"].assert_called_once()


@pytest.mark.parametrize("removal", ["deleted", "edited"])
def test_the_terms_of_tables_that_lost_notes_are_reembedded(
    dal: dict[str, MagicMock], removal: str
) -> None:
    if removal == "deleted":
        dal["fetch_undigested_supplements"].return_value = []
        dal["delete_orphan_supplement_notes"].return_value = ["t:zones", "t:zones"]
    else:
        dal["replace_supplement_notes"].return_value = {"t:zones"}
    dal["fetch_term_and_column_attributes_for_embedding"].return_value = (
        {"id": "term:zone", "name": "Zone", "database_name": "gfn"},
        [],
    )
    embedder = dal["build_semantic_embedder"].return_value
    embedder.embed_term_rows.return_value = [_row("term:zone")]

    sup.remove_stale_supplements("gfn")

    assert set(dal["fetch_table_terms"].call_args.args[0]) == {"t:zones"}
    assert embedder.vdb.run.called


def test_a_supplement_classified_in_its_current_text_keeps_its_notes(
    dal: dict[str, MagicMock],
) -> None:
    _retry(dal, {"notes": [], "dropped": [], "sql_attributes": []})

    sup.remove_stale_supplements("gfn")

    dal["replace_supplement_notes"].assert_not_called()


def test_an_sql_attribute_curated_meanwhile_is_kept(dal: dict[str, MagicMock]) -> None:
    dal["fetch_orphan_supplement_sql_attributes"].return_value = ["gone1"]
    dal["lock_uncurated_sql_attribute"].return_value = False
    dal["fetch_undigested_supplements"].return_value = []

    sup.digest_supplements("gfn")

    dal["get_semantic_vdb"].return_value.delete_by_id.assert_not_called()
    dal["delete_sql_attribute_node"].assert_not_called()


def test_a_failed_embedding_removal_keeps_the_sql_attribute_to_retry(
    dal: dict[str, MagicMock],
) -> None:
    dal["fetch_supplement_sql_attributes"].return_value = ["old1"]
    dal["get_semantic_vdb"].return_value.delete_by_id.side_effect = RuntimeError(
        "vdb down"
    )

    sup.digest_supplements("gfn")

    dal["delete_sql_attribute_node"].assert_not_called()
    assert "old1" in dal["mark_supplement_failed"].call_args.args[3]


def test_a_failure_after_the_sql_attribute_is_written_is_retried(
    dal: dict[str, MagicMock],
) -> None:
    dal["create_sql_attribute"].side_effect = ValueError("expected 1536 dimensions")
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))

    counts = sup.digest_supplements("gfn")

    assert counts.supplements == 0
    assert "retried next compile" in dal["mark_supplement_failed"].call_args.args[3]


def test_a_failed_link_takes_the_sql_attribute_back(dal: dict[str, MagicMock]) -> None:
    dal["link_supplement_sql_attribute"].side_effect = RuntimeError("db down")
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))

    counts = sup.digest_supplements("gfn")

    assert counts.supplements == 0
    dal["get_semantic_vdb"].return_value.delete_by_id.assert_called_once_with("sa1")
    assert "retried next compile" in dal["mark_supplement_failed"].call_args.args[3]


def test_a_query_another_supplement_wrote_is_not_written_again(
    dal: dict[str, MagicMock],
) -> None:
    dal["fetch_undigested_supplements"].return_value = [
        {"id": "p1", "content": "a"},
        {"id": "p2", "content": "b"},
    ]
    aliased = _paid_tiers().model_copy(
        update={
            "name": "Paid seats",
            "expression": "select  SUM( High_SeatsDesired+Highest_SeatsDesired ) AS paid "
            "FROM gfn.balance_v",
        }
    )

    def classify(prompt: str) -> _Classification:
        first = prompt.startswith("Statement:\na\n")
        return _Classification(sql_attributes=[_paid_tiers() if first else aliased])

    _classified(dal, classify)

    sup.digest_supplements("gfn")

    dal["create_sql_attribute"].assert_called_once()
    second = dal["mark_supplement_digested"].call_args_list[1].args[3]
    assert second["sql_attributes"][0]["error"] == (
        "another Supplement's SQL attribute has this query"
    )


# --------------------------------------------------------------------------
# the second phase: the SQL attributes, over every note stored
# --------------------------------------------------------------------------

_ACROSS = "Seats per session: High_SeatsDesired of balance_v over the rows of sessions."


def test_a_drafted_query_is_written_as_the_second_phase_returns_it(
    dal: dict[str, MagicMock],
) -> None:
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))
    fixed = _paid_tiers().model_copy(
        update={"expression": "SELECT SUM(High_SeatsDesired) FROM gfn.balance_v"}
    )
    _answer(dal, _Definitions, _Definitions(sql_attributes=[fixed]))

    sup.digest_supplements("gfn")

    assert _schemas_asked(dal)[-1] is _Definitions
    (prompt,) = _prompts(dal, _Definitions)
    assert json.dumps(_paid_tiers().model_dump()) in prompt
    (call,) = dal["create_sql_attribute"].call_args_list
    assert call.kwargs["expression"] == fixed.expression


def test_the_second_phase_reads_every_note_on_the_tables_involved(
    dal: dict[str, MagicMock],
) -> None:
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))
    dal["fetch_notes_for_tables"].return_value = {
        "t:balance_v": [
            {"column_id": None, "column_name": None, "text": "One row per hour."},
            {
                "column_id": "c:balance_v.Highest_SeatsDesired",
                "column_name": "Highest_SeatsDesired",
                "text": "Highest is a paid tier.",
            },
        ]
    }

    sup.digest_supplements("gfn")

    (prompt,) = _prompts(dal, _Definitions)
    assert "gfn.balance_v - One row per hour." in prompt
    assert "gfn.balance_v - Highest_SeatsDesired: Highest is a paid tier." in prompt
    assert {"t:balance_v"} <= dal["fetch_notes_for_tables"].call_args.args[0]


def test_the_second_phase_runs_after_the_notes_are_stored(
    dal: dict[str, MagicMock],
) -> None:
    _classified(
        dal,
        _Classification(
            notes=[_Note(table="gfn.balance_v", text="High is paid.")],
            sql_attributes=[_paid_tiers()],
        ),
    )
    order: list[str] = []
    dal["replace_supplement_notes"].side_effect = lambda *a: (
        order.append("notes") or set()
    )
    model = dal["invoke_with_structured_output"].side_effect

    def asked(llm: Any, messages: list[Any], schema: type) -> Any:
        order.append(schema.__name__)
        return model(llm, messages, schema)

    dal["invoke_with_structured_output"].side_effect = asked

    sup.digest_supplements("gfn")

    assert order == ["_Classification", "notes", "_Definitions"]
    assert dal["information"].call_count == 2


def test_a_statement_about_several_tables_gets_the_second_phase(
    dal: dict[str, MagicMock],
) -> None:
    dal["fetch_undigested_supplements"].return_value = [
        {"id": "p1", "content": _ACROSS}
    ]
    _answer(dal, _Definitions, _Definitions(sql_attributes=[_sessions_per_zone()]))

    counts = sup.digest_supplements("gfn")

    (prompt,) = _prompts(dal, _Definitions)
    tables = prompt.split("Tables:\n", 1)[1].split("\n\nDrafts:")[0]
    assert "gfn.balance_v" in tables and "gfn.sessions" in tables
    assert "gfn.zones" not in tables
    assert counts.sql_attributes == 1
    (entry,) = _recorded(dal)["sql_attributes"]
    assert entry["tables"] == ["gfn.balance_v", "gfn.sessions"]


def test_no_second_phase_for_a_statement_about_one_table_with_no_query(
    dal: dict[str, MagicMock],
) -> None:
    sup.digest_supplements("gfn")

    assert _schemas_asked(dal) == [_Classification]


def test_items_on_two_tables_get_the_second_phase_without_naming_them(
    dal: dict[str, MagicMock],
) -> None:
    dal["fetch_undigested_supplements"].return_value = [
        {"id": "p1", "content": "Zones are listed once; the other one is unused."}
    ]
    _classified(
        dal,
        _Classification(
            notes=[
                _Note(table="gfn.zones", text="One row per zone."),
                _Note(table="gfn.empty", text="Unused."),
            ]
        ),
    )

    sup.digest_supplements("gfn")

    assert _Definitions in _schemas_asked(dal)


def test_a_failed_second_phase_is_recorded_and_writes_nothing(
    dal: dict[str, MagicMock],
) -> None:
    _classified(
        dal,
        _Classification(
            notes=[_Note(table="gfn.balance_v", text="Kept.")],
            sql_attributes=[_paid_tiers()],
        ),
    )
    _answer(dal, _Definitions, RuntimeError("LLM down"))

    counts = sup.digest_supplements("gfn")

    assert counts.supplements == 0
    dal["replace_supplement_notes"].assert_called_once()
    dal["create_sql_attribute"].assert_not_called()
    prompt_id, _, _, error = dal["mark_supplement_failed"].call_args.args
    assert prompt_id == "p1" and "writing its SQL attributes failed" in error
    dal["mark_supplement_digested"].assert_not_called()


def test_a_query_on_an_unknown_table_from_the_second_phase_is_dropped(
    dal: dict[str, MagicMock],
) -> None:
    _classified(dal, _Classification(sql_attributes=[_paid_tiers()]))
    _answer(
        dal,
        _Definitions,
        _Definitions(
            sql_attributes=[_paid_tiers().model_copy(update={"table": "gfn.nowhere"})]
        ),
    )

    sup.digest_supplements("gfn")

    dal["create_sql_attribute"].assert_not_called()
    assert _recorded(dal)["dropped"] == [
        "SQL attribute 'Paid Seats Desired' on gfn.nowhere"
    ]


# --------------------------------------------------------------------------
# which tables a Supplement is about
# --------------------------------------------------------------------------


def test_a_column_only_one_table_has_counts_as_naming_it(
    dal: dict[str, MagicMock],
) -> None:
    catalog = sup._Catalog(_catalog_rows(), [])

    assert catalog.mentioned("Low_SeatsDesired against zone_id") == {
        "t:balance_v",
        "t:sessions",
    }


def test_a_column_named_like_a_word_does_not_count(dal: dict[str, MagicMock]) -> None:
    catalog = sup._Catalog(_catalog_rows(), [])

    assert catalog.mentioned("the id of each row") == set()


def test_a_column_name_two_tables_share_in_any_case_names_neither() -> None:
    rows = [
        {
            "table_id": "t:o",
            "table_name": "orders",
            "column_id": "c:o",
            "column_name": "AccountID",
        },
        {
            "table_id": "t:e",
            "table_name": "events",
            "column_id": "c:e",
            "column_name": "accountid",
        },
    ]

    assert sup._Catalog(rows, []).mentioned("Use accountid for grouping") == set()


def test_columns_the_text_names_are_listed_before_the_column_cap() -> None:
    rows = [
        {
            "table_id": "t:w",
            "table_name": "wide",
            "column_id": f"c:{i}",
            "column_name": f"col_{i}",
        }
        for i in range(sup._MAX_PROMPT_COLUMNS + 5)
    ]
    last = f"col_{sup._MAX_PROMPT_COLUMNS + 4}"

    prompt = sup._Catalog(rows, []).prompt(f"{last} counts sessions")

    assert f"columns: {last}, col_0," in prompt


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        (
            "SELECT SUM(x) AS total FROM t WHERE zone = 'US'",
            "select  sum(X) as other\nfrom T where ZONE='US'",
            True,
        ),
        (
            "SELECT 1 FROM t WHERE zone = 'US'",
            "SELECT 1 FROM t WHERE zone = 'us'",
            False,
        ),
        ("SELECT CAST(x AS INT) FROM t", "SELECT CAST(x AS BIGINT) FROM t", False),
        ("SELECT 1 FROM t WHERE z = 'a  b'", "SELECT 1 FROM t WHERE z = 'a b'", False),
        (
            "SELECT SUM(v) FROM (SELECT High_SeatsDesired v, Low_SeatsDesired w "
            "FROM gfn.balance_v) q",
            "SELECT SUM(v) FROM (SELECT High_SeatsDesired w, Low_SeatsDesired v "
            "FROM gfn.balance_v) q",
            False,
        ),
        ("SELECT (( 'US'", "SELECT ((\n'US'", True),
        ("SELECT (( 'US'", "SELECT (( 'us'", False),
        ("SELECT (( CAST(x AS INT)", "SELECT (( CAST(x AS BIGINT)", False),
    ],
)
def test_the_query_key_ignores_aliases_and_formatting_only(
    first: str, second: str, same: bool
) -> None:
    assert (sup._query_key(first) == sup._query_key(second)) is same


def test_a_catalog_cut_to_the_prompt_cap_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rows = [
        {"table_id": f"t:{i}", "table_name": f"table_{i}", "column_name": None}
        for i in range(sup._MAX_PROMPT_TABLES + 5)
    ]
    catalog = sup._Catalog(rows, [])

    with caplog.at_level("WARNING", logger=sup.logger.name):
        prompt = catalog.prompt("any text")

    assert prompt.count("table_") == sup._MAX_PROMPT_TABLES
    assert f"{sup._MAX_PROMPT_TABLES} of {sup._MAX_PROMPT_TABLES + 5} tables" in (
        caplog.text
    )


def test_a_catalog_within_the_cap_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING", logger=sup.logger.name):
        sup._Catalog(_catalog_rows(), []).prompt("any text")

    assert caplog.text == ""


def test_a_table_is_named_in_the_search_results_alone_or_before_a_column(
    dal: dict[str, MagicMock],
) -> None:
    catalog = sup._Catalog(_catalog_rows(), [])

    assert catalog.named_in(
        "TABLE gfn.zones — x\nCOLUMN gfn.sessions.zone_id\nmygfn.empty_v, gfn.balance"
    ) == {"t:zones", "t:sessions"}
