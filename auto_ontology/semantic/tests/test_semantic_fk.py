# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for cross-table semantic foreign-key resolution."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from auto_ontology.connectors.duckdb import DuckDBDatabase
from auto_ontology.dal.attributes import SemanticFkEvidence
from auto_ontology.semantic import semantic_fk
from auto_ontology.semantic.embed import _build_rows
from auto_ontology.semantic.models import (
    FkHitSelection,
    SemanticFkJoinDefaultSelection,
)


@pytest.fixture(autouse=True)
def _no_pii_tags() -> Iterator[None]:
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.pii_tagged_column_ids",
            return_value=set(),
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.not_useful_column_ids",
            return_value=set(),
        ),
    ):
        yield


def _hit(
    attr_id: str,
    table_id: str,
    *,
    score: float = 0.5,
    table_name: str = "target_table",
    schema_name: str = "public",
    source_column: str = "id",
) -> dict:
    return {
        "metadata": {
            "id": attr_id,
            "table_id": table_id,
            "table_name": table_name,
            "schema_name": schema_name,
            "source_column": source_column,
            "is_unique": True,
        },
        "_distance": score,
        "text": f"ColumnAttribute {attr_id}",
    }


def test_format_sample_values_handles_legacy_json_string_and_native_list() -> None:
    # Legacy Column nodes still store sample_values as a JSON string.
    assert semantic_fk._format_sample_values('["1", "2"]') == "sample_values: 1, 2"
    # Current writers store a native list.
    assert semantic_fk._format_sample_values(["1", "2"]) == "sample_values: 1, 2"
    assert semantic_fk._format_sample_values(None) == ""
    assert semantic_fk._format_sample_values(["1", None, "2"]) == "sample_values: 1, 2"
    assert (
        semantic_fk._format_sample_values('["1", null, "2"]') == "sample_values: 1, 2"
    )


@pytest.fixture(autouse=True)
def may_write() -> Iterator[MagicMock]:
    """The PII check around a key-value write needs a catalog; allow the write."""
    with patch.object(semantic_fk, "writing_values_of") as guard:
        guard.return_value.__enter__.return_value = True
        guard.return_value.__exit__.return_value = False
        yield guard


def _key_row(
    attr_id: str,
    table_id: str,
    values: list | None,
    *,
    table_name: str = "target_table",
    column_name: str = "id",
) -> dict:
    return {
        "attribute_id": attr_id,
        "column_id": f"{attr_id}-column",
        "column_name": column_name,
        "data_type": "integer",
        "distinct_values": json.dumps(values) if values is not None else None,
        "table_id": table_id,
        "table_name": table_name,
        "schema_name": "public",
    }


def _keys(
    rows: list[dict], connector: MagicMock | None = None
) -> semantic_fk._KeyIndex:
    with patch(
        "auto_ontology.semantic.semantic_fk.fetch_value_key_candidates",
        return_value=rows,
    ):
        return semantic_fk._KeyIndex("database", connector or MagicMock())


def _fk_column(values: list | None, *, name: str = "customer_ref") -> dict:
    return {
        "id": "source-column",
        "name": name,
        "table_id": "table-1",
        "table_name": "orders",
        "schema_name": "public",
        "distinct_values": json.dumps(values) if values is not None else None,
    }


def _retriever(*hits: dict) -> MagicMock:
    retriever = MagicMock()
    retriever.query.side_effect = [list(hits), []]
    return retriever


@patch("auto_ontology.semantic.semantic_fk._llm_pick_hit", return_value="own-key")
def test_vdb_resolution_offers_own_table_keys_but_not_the_column_itself(
    mock_llm_pick: MagicMock,
) -> None:
    itself = _hit("itself", "table-1", source_column="parent_id")
    own_key = _hit("own-key", "table-1", source_column="id")
    other = _hit("other-attr", "table-2")
    retriever = MagicMock()
    retriever.query.side_effect = [[itself, own_key, other], [itself]]
    column = {
        "id": "source-column",
        "name": "parent_id",
        "table_id": "table-1",
        "table_name": "posts",
    }

    selected = semantic_fk._resolve_via_vdb(column, retriever, "database")

    assert selected == "own-key"
    assert mock_llm_pick.call_args.args[1] == [own_key, other]
    assert all(
        call.kwargs["vdb_kwargs"]["where"]["is_unique"] is True
        for call in retriever.query.call_args_list
    )


def test_own_table_candidates_are_marked_for_the_llm() -> None:
    column = {"id": "source-column", "name": "parent_id", "table_id": "table-1"}
    with (
        patch("auto_ontology.semantic.semantic_fk.get_llm_client"),
        patch(
            "auto_ontology.semantic.semantic_fk.invoke_with_structured_output",
            return_value=None,
        ) as invoke,
    ):
        semantic_fk._llm_pick_hit(
            column, [_hit("own-key", "table-1"), _hit("other", "table-2")]
        )

    prompt = invoke.call_args.args[1][1].content
    assert "column_id=own-key [same table] |" in prompt
    assert "column_id=other |" in prompt


def test_self_reference_needs_the_llms_pick_to_be_confirmed() -> None:
    """A table's own dense id holds nearly any integer FK's values."""
    keys = _keys([_key_row("own-key", "table-1", [100, 101, 102])])
    hits = [_hit("own-key", "table-1", score=0.1)]

    assert (
        semantic_fk._confirm_by_values(
            _fk_column([100, 101]), [100, 101], hits, None, keys
        )
        is None
    )
    assert (
        semantic_fk._confirm_by_values(
            _fk_column([100, 101]), [100, 101], hits, "own-key", keys
        )
        == "own-key"
    )


@patch("auto_ontology.semantic.semantic_fk._llm_pick_hit", return_value="picked")
def test_pick_stands_unconfirmed_when_fk_column_has_no_values(
    _mock_llm_pick: MagicMock,
) -> None:
    keys = _keys([_key_row("picked", "table-2", [999])])

    selected = semantic_fk._resolve_via_vdb(
        _fk_column(None), _retriever(_hit("picked", "table-2")), "database", keys
    )

    assert selected == "picked"


@patch("auto_ontology.semantic.semantic_fk._llm_pick_hit", return_value="picked")
def test_llm_pick_is_confirmed_by_values(_mock_llm_pick: MagicMock) -> None:
    keys = _keys(
        [
            _key_row("picked", "table-2", [100, 101, 102]),
            _key_row("closer", "table-3", [100, 101, 102]),
        ]
    )

    selected = semantic_fk._resolve_via_vdb(
        _fk_column([100, 102]),
        _retriever(_hit("closer", "table-3", score=0.1), _hit("picked", "table-2")),
        "database",
        keys,
    )

    assert selected == "picked"


@patch("auto_ontology.semantic.semantic_fk._llm_pick_hit", return_value="picked")
def test_unconfirmed_pick_falls_to_next_hit_by_distance(
    _mock_llm_pick: MagicMock,
) -> None:
    keys = _keys(
        [
            _key_row("picked", "table-2", [900, 901]),
            _key_row("far", "table-3", [100, 101, 102]),
            _key_row("near", "table-4", [100, 101, 102]),
        ]
    )

    with patch(
        "auto_ontology.semantic.semantic_fk._full_counts",
        return_value=semantic_fk._Counts(10, 10),
    ) as full:
        selected = semantic_fk._resolve_via_vdb(
            _fk_column([100, 101]),
            _retriever(
                _hit("picked", "table-2", score=0.1),
                _hit("far", "table-3", score=0.9),
                _hit("near", "table-4", score=0.3),
            ),
            "database",
            keys,
        )

    assert selected == "near"
    assert full.call_args.args[2] == "near"


def test_a_hit_overruling_the_llm_needs_the_full_columns() -> None:
    """``Cards.table_id`` 1, 11, 21… sits inside ``Events.id``'s lowest 1..20."""
    keys = _keys(
        [
            _key_row("events-id", "table-2", list(range(1, 21))),
            _key_row("tables-id", "table-3", list(range(1, 200, 10))),
        ]
    )
    values = list(range(1, 200, 10))
    hits = [
        _hit("events-id", "table-2", score=0.1),
        _hit("tables-id", "table-3", score=0.2),
    ]
    with patch(
        "auto_ontology.semantic.semantic_fk._full_counts",
        side_effect=lambda _keys, _col, attr, **_: {
            "events-id": semantic_fk._Counts(39, 100),
            "tables-id": semantic_fk._Counts(100, 100),
        }[attr],
    ):
        selected = semantic_fk._confirm_by_values(
            _fk_column(values, name="table_id"), values, hits, None, keys
        )

    assert selected == "tables-id"


def test_a_hit_the_full_columns_reject_is_not_offered_again_by_values() -> None:
    """``Events.id`` holds ``Cards.table_id``'s lowest values but 39% of all of them."""
    keys = _keys(
        [
            _key_row("events-id", "table-2", list(range(1, 21))),
            _key_row("tables-id", "table-3", list(range(1, 200, 10))),
        ]
    )
    offered: list[list[str]] = []

    def pick(_col: dict, candidates: list[dict], **kwargs: str) -> str | None:
        if kwargs.get("source") != "matched by values":
            return None
        offered.append([c["metadata"]["id"] for c in candidates])
        return candidates[0]["metadata"]["id"]

    with (
        patch("auto_ontology.semantic.semantic_fk._llm_pick_hit", side_effect=pick),
        patch(
            "auto_ontology.semantic.semantic_fk._full_counts",
            side_effect=lambda _keys, _col, attr, **_: {
                "events-id": semantic_fk._Counts(39, 100)
            }[attr],
        ),
    ):
        selected = semantic_fk._resolve_via_vdb(
            _fk_column(list(range(1, 200, 10)), name="table_id"),
            _retriever(_hit("events-id", "table-2")),
            "database",
            keys,
        )

    assert offered == [["tables-id"]]
    assert selected == "tables-id"


def test_a_capped_count_cannot_let_a_hit_overrule_the_llm() -> None:
    """The first 1,000 FK values may be exactly the ones the key holds."""
    keys = _keys([_key_row("events-id", "table-2", list(range(1, 21)))])
    keys.connector.supports_statement_timeout = False

    def execute(sql: str) -> pd.DataFrame:
        if "LIMIT" in sql:
            return pd.DataFrame({"total": [1000], "matched": [1000]})
        raise TimeoutError("statement timeout")

    keys.connector.execute.side_effect = execute
    values = list(range(1, 200, 10))

    selected = semantic_fk._confirm_by_values(
        _fk_column(values, name="table_id"),
        values,
        [_hit("events-id", "table-2")],
        None,
        keys,
    )

    assert selected is None
    assert keys.connector.execute.call_count == 1


@pytest.mark.parametrize(("matched", "taken"), [(950, True), (100, False)])
def test_a_capped_count_backs_the_pick_but_not_its_chance_check(
    matched: int, taken: bool
) -> None:
    keys = _keys([_key_row("player-id", "table-2", [f"aa{i:02d}" for i in range(20)])])
    values = ["actama99", "adairbi99"]
    with (
        patch(
            "auto_ontology.semantic.semantic_fk._full_counts",
            return_value=semantic_fk._Counts(matched, 1000, complete=False),
        ),
        patch(
            "auto_ontology.semantic.semantic_fk._beats_chance", return_value=True
        ) as beats,
    ):
        selected = semantic_fk._confirm_by_values(
            _fk_column(values),
            values,
            [_hit("player-id", "table-2")],
            "player-id",
            keys,
        )

    assert selected == ("player-id" if taken else None)
    beats.assert_not_called()


def test_a_pick_backed_by_a_capped_count_records_no_containment() -> None:
    keys = _keys([_key_row("player-id", "table-2", [f"aa{i:02d}" for i in range(20)])])
    values = ["actama99", "adairbi99"]
    trace = semantic_fk._Trace()
    with patch(
        "auto_ontology.semantic.semantic_fk._full_counts",
        return_value=semantic_fk._Counts(950, 1000, complete=False),
    ):
        selected = semantic_fk._confirm_by_values(
            _fk_column(values),
            values,
            [_hit("player-id", "table-2")],
            "player-id",
            keys,
            trace=trace,
        )

    assert selected == "player-id"
    assert trace.method == "value_confirmed"
    assert trace.containment is None


def test_pick_beyond_the_stored_values_is_decided_by_the_full_columns() -> None:
    """``manager.player_id`` starts after ``player.player_id``'s 20 lowest ids."""
    key_values = [f"aa{i:02d}" for i in range(20)]
    keys = _keys([_key_row("player-id", "table-2", key_values)])
    values = ["actama99", "adairbi99"]
    hits = [_hit("player-id", "table-2")]

    with patch(
        "auto_ontology.semantic.semantic_fk._full_counts",
        return_value=semantic_fk._Counts(99, 100),
    ):
        assert (
            semantic_fk._confirm_by_values(
                _fk_column(values), values, hits, "player-id", keys
            )
            == "player-id"
        )
    with patch("auto_ontology.semantic.semantic_fk._full_counts", return_value=None):
        assert (
            semantic_fk._confirm_by_values(
                _fk_column(values), values, hits, "player-id", keys
            )
            is None
        )


def test_full_containment_counts_distinct_values_over_both_columns() -> None:
    import sqlite3

    import pandas as pd

    conn = sqlite3.connect(":memory:")
    conn.executescript(
        "CREATE TABLE cards (table_id INTEGER);"
        "INSERT INTO cards VALUES (1), (11), (11), (21), (31), (NULL);"
        "CREATE TABLE events (id INTEGER);"
        "INSERT INTO events VALUES (1), (2), (11);"
    )
    connector = MagicMock()
    connector.dialect = "sqlite"
    connector.qualify.side_effect = lambda _schema, table: f'"{table}"'
    connector.execute.side_effect = lambda sql: pd.read_sql_query(sql, conn)
    keys = _keys(
        [_key_row("events-id", "table-2", [1, 2, 11], table_name="events")],
        connector,
    )
    column = {**_fk_column(None, name="table_id"), "table_name": "cards"}

    assert semantic_fk._full_containment(keys, column, "events-id") == 0.5


def test_full_containment_tests_membership_without_a_left_join() -> None:
    """ClickHouse fills an unmatched LEFT JOIN row with 0, not NULL."""
    connector = MagicMock()
    connector.dialect = "clickhouse"
    connector.qualify.side_effect = lambda _schema, table: table
    column = {**_fk_column(None, name="table_id"), "table_name": "cards"}
    target = {"table_name": "events", "column_name": "id"}

    sql = semantic_fk._containment_sql(connector, column, target, as_text=False)

    assert "LEFT JOIN" not in sql.upper()
    assert " IN (SELECT" in sql


def test_short_values_cannot_confirm_a_hit_the_llm_did_not_pick() -> None:
    """`votes.VoteTypeId` in 1..16 is contained in `comments.Id` by coincidence."""
    keys = _keys([_key_row("comments-id", "table-2", list(range(1, 21)))])
    column = _fk_column([1, 2, 3, 5, 8], name="VoteTypeId")
    hits = [_hit("comments-id", "table-2", score=0.1)]

    assert (
        semantic_fk._confirm_by_values(column, [1, 2, 3, 5, 8], hits, None, keys)
        is None
    )
    assert (
        semantic_fk._confirm_by_values(
            column, [1, 2, 3, 5, 8], hits, "comments-id", keys
        )
        == "comments-id"
    )


def _sqlite_keys(
    script: str, key_row: dict | list[dict]
) -> tuple[semantic_fk._KeyIndex, MagicMock]:
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.executescript(script)
    connector = MagicMock()
    connector.dialect = "sqlite"
    connector.supports_statement_timeout = False
    connector.qualify.side_effect = lambda _schema, table: f'"{table}"'
    connector.execute.side_effect = lambda sql: pd.read_sql_query(sql, conn)
    rows = key_row if isinstance(key_row, list) else [key_row]
    return _keys(rows, connector), connector


def _rows(table: str, values: list) -> str:
    return "".join(f"INSERT INTO {table} VALUES ({v!r});" for v in values)


def test_pick_held_far_more_often_than_chance_stands_below_the_threshold() -> None:
    """Sampled ``parties.case_id`` finds 1-3% of its values in ``collisions``."""
    held = [10**12 * i for i in range(1, 31)]
    orphans = [10**12 * i + 7 for i in range(1, 971)]
    keys, _ = _sqlite_keys(
        "CREATE TABLE collisions (case_id INTEGER);"
        + _rows("collisions", held + [10**12 * i for i in range(31, 41)])
        + "CREATE TABLE parties (case_id INTEGER);"
        + _rows("parties", held + orphans),
        _key_row(
            "case-id",
            "table-2",
            held[:20],
            table_name="collisions",
            column_name="case_id",
        ),
    )
    column = {**_fk_column(None, name="case_id"), "table_name": "parties"}
    values = sorted(held + orphans)[:20]
    hits = [_hit("case-id", "table-2")]

    selected = semantic_fk._confirm_by_values(column, values, hits, "case-id", keys)

    assert selected == "case-id"


@pytest.mark.parametrize(
    ("name", "unchecked"), [("case_id", True), ("owner_ref", False)]
)
def test_a_low_capped_share_is_unchecked_only_if_the_chance_check_could_take_it(
    name: str, unchecked: bool
) -> None:
    """A timeout cut the count to 1,000 values, 40 of them held: too few to
    reject a pick that the full count could still have kept on chance."""
    held = [10**12 * i for i in range(1, 31)]
    orphans = [10**12 * i + 7 for i in range(1, 971)]
    keys, _ = _sqlite_keys(
        "CREATE TABLE collisions (case_id INTEGER);"
        + _rows("collisions", held)
        + "CREATE TABLE parties (case_id INTEGER);"
        + _rows("parties", held + orphans),
        _key_row(
            "case-id",
            "table-2",
            held[:20],
            table_name="collisions",
            column_name="case_id",
        ),
    )
    column = {**_fk_column(None, name=name), "table_name": "parties"}
    trace = semantic_fk._Trace()
    with patch(
        "auto_ontology.semantic.semantic_fk._full_counts",
        return_value=semantic_fk._Counts(40, 1000, complete=False),
    ):
        selected = semantic_fk._confirm_by_values(
            column,
            sorted(held + orphans)[:20],
            [_hit("case-id", "table-2")],
            "case-id",
            keys,
            trace=trace,
        )

    assert selected is None
    assert trace.unchecked is unchecked


def test_pick_held_as_often_as_chance_is_not_taken() -> None:
    """``skills_job_dim.skill_id`` holds 10% of ``skills_dim``'s range, and 10% match."""
    key_values = list(range(0, 260, 10))
    keys, _ = _sqlite_keys(
        "CREATE TABLE skills_dim (skill_id INTEGER);"
        + _rows("skills_dim", key_values)
        + "CREATE TABLE skills_job_dim (skill_id INTEGER);"
        + _rows("skills_job_dim", list(range(260))),
        _key_row(
            "skill-id",
            "table-2",
            key_values[:20],
            table_name="skills_dim",
            column_name="skill_id",
        ),
    )
    column = {**_fk_column(None, name="skill_id"), "table_name": "skills_job_dim"}

    assert (
        semantic_fk._confirm_by_values(
            column, list(range(20)), [_hit("skill-id", "table-2")], "skill-id", keys
        )
        is None
    )


_CUSTOMER_IDS = [20 * i + 7 for i in range(1, 1001)]


def _prospects_or(
    table: str, column: str, key_values: list
) -> tuple[semantic_fk._KeyIndex, dict, list[dict]]:
    """``orders.customer_id``, 3 of its 1,000 values in ``prospects.customer_id``.

    The other hit, ``other``, is *column* of *table*, holding *key_values*.
    """
    prospects = _CUSTOMER_IDS[:3] + [20 * i + 17 for i in range(1, 998)]
    keys, _ = _sqlite_keys(
        "CREATE TABLE orders (customer_id INTEGER);"
        + _rows("orders", _CUSTOMER_IDS)
        + "CREATE TABLE prospects (customer_id INTEGER);"
        + _rows("prospects", prospects)
        + f"CREATE TABLE {table} ({column} INTEGER);"
        + _rows(table, key_values),
        [
            _key_row(
                "prospects",
                "table-2",
                sorted(prospects)[:20],
                table_name="prospects",
                column_name="customer_id",
            ),
            _key_row(
                "other",
                "table-3",
                sorted(key_values)[:20],
                table_name=table,
                column_name=column,
            ),
        ],
    )
    hits = [
        _hit("prospects", "table-2", score=0.2),
        _hit("other", "table-3", score=0.4),
    ]
    return keys, _fk_column(None, name="customer_id"), hits


def test_a_hit_holding_every_value_replaces_a_pick_kept_by_the_chance_check() -> None:
    keys, column, hits = _prospects_or("customers", "customer_id", _CUSTOMER_IDS)
    trace = semantic_fk._Trace()

    selected = semantic_fk._confirm_by_values(
        column, _CUSTOMER_IDS[:20], hits, "prospects", keys, trace=trace
    )

    assert selected == "other"
    assert trace.containment == 1.0
    assert trace.vector_distance == 0.4


def test_a_pick_kept_by_the_chance_check_stands_without_a_better_hit() -> None:
    keys, column, hits = _prospects_or("customers", "customer_id", _CUSTOMER_IDS[:500])
    trace = semantic_fk._Trace()

    selected = semantic_fk._confirm_by_values(
        column, _CUSTOMER_IDS[:20], hits, "prospects", keys, trace=trace
    )

    assert selected == "prospects"
    assert trace.containment == 0.003
    assert trace.vector_distance == 0.2


@pytest.mark.parametrize(("accepted", "taken"), [(True, "other"), (False, "prospects")])
def test_a_dense_unrelated_key_replaces_a_low_share_pick_only_by_meaning(
    accepted: bool, taken: str
) -> None:
    """A dense ``visits.id`` holds every ``customer_id`` whatever they refer to."""
    keys, column, hits = _prospects_or("visits", "id", list(range(1, 20008)))
    trace = semantic_fk._Trace()
    trace.rationale = "the pick's reason"
    with patch(
        "auto_ontology.semantic.semantic_fk._judge_by_meaning",
        return_value=(accepted, "the judgement's reason"),
    ):
        selected = semantic_fk._confirm_by_values(
            column, _CUSTOMER_IDS[:20], hits, "prospects", keys, trace=trace
        )

    assert selected == taken
    assert trace.edge_checked is accepted
    assert (trace.method, trace.rationale) == (
        ("meaning_judged", "the judgement's reason")
        if accepted
        else ("value_confirmed", "the pick's reason")
    )


def test_a_better_hit_without_a_judgement_defers_the_column() -> None:
    keys, column, hits = _prospects_or("visits", "id", list(range(1, 20008)))
    trace = semantic_fk._Trace()
    with patch(
        "auto_ontology.semantic.semantic_fk._judge_by_meaning",
        return_value=(None, "no answer"),
    ):
        selected = semantic_fk._confirm_by_values(
            column, _CUSTOMER_IDS[:20], hits, "prospects", keys, trace=trace
        )

    assert selected == "other"
    assert trace.edge_checked
    assert trace.join_verified is None


def test_a_better_hit_that_is_not_unique_leaves_the_low_share_pick() -> None:
    keys, column, hits = _prospects_or(
        "customers", "customer_id", _CUSTOMER_IDS + _CUSTOMER_IDS[-1:]
    )
    trace = semantic_fk._Trace()

    selected = semantic_fk._confirm_by_values(
        column, _CUSTOMER_IDS[:20], hits, "prospects", keys, trace=trace
    )

    assert selected == "prospects"
    assert trace.containment == 0.003
    assert not trace.edge_checked


def _sampled_customers(
    *, is_pii: bool = False
) -> tuple[dict[str, Any], list[int], list[dict[str, Any]], Any]:
    """An FK whose pick holds 40% of it, and a dense key that holds all of it."""
    fk_values = [10 * i + 1000 for i in range(1, 1001)]
    customers = [v for i, v in enumerate(fk_values) if i % 5 < 2]
    segments = list(range(1, 20001))
    keys, _ = _sqlite_keys(
        "CREATE TABLE orders (customer_id INTEGER);"
        + _rows("orders", fk_values)
        + "CREATE TABLE customers (customer_id INTEGER);"
        + _rows("customers", customers)
        + "CREATE TABLE customer_segments (id INTEGER);"
        + _rows("customer_segments", segments),
        [
            _key_row(
                "customers",
                "table-2",
                customers[:20],
                table_name="customers",
                column_name="customer_id",
            ),
            _key_row(
                "segments",
                "table-3",
                segments[:20],
                table_name="customer_segments",
                column_name="id",
            ),
        ],
    )
    column = _fk_column(None, name="customer_id") | {"is_pii": is_pii}
    hits = [
        _hit("customers", "table-2", score=0.2),
        _hit("segments", "table-3", score=0.4),
    ]
    return column, fk_values, hits, keys


@pytest.mark.parametrize("is_pii", [False, True])
@pytest.mark.parametrize(
    ("accepted", "taken"), [(True, "segments"), (False, "customers")]
)
def test_a_shared_word_does_not_let_a_dense_key_replace_a_low_share_pick(
    accepted: bool, taken: str, is_pii: bool
) -> None:
    """``customer_segments.id`` holds every ``customer_id`` of sampled customers."""
    column, fk_values, hits, keys = _sampled_customers(is_pii=is_pii)
    trace = semantic_fk._Trace()
    with patch(
        "auto_ontology.semantic.semantic_fk._judge_by_meaning",
        return_value=(accepted, "the judgement's reason"),
    ) as judge:
        selected = semantic_fk._confirm_by_values(
            column, fk_values[:20], hits, "customers", keys, trace=trace
        )

    judge.assert_called_once()
    assert selected == taken
    assert trace.method == ("meaning_judged" if accepted else "value_confirmed")
    assert trace.containment == (1.0 if accepted else 0.4)


@pytest.mark.parametrize("failing", ["_range_sql", "_keys_in_range_sql"])
@pytest.mark.parametrize(
    ("error", "taken", "deferred"),
    [
        (TimeoutError("canceled"), "segments", True),
        (ValueError("no such function"), "customers", False),
    ],
)
def test_a_dense_key_does_not_replace_a_pick_when_its_range_is_unknown(
    error: Exception, taken: str, deferred: bool, failing: str
) -> None:
    """A timeout defers the column; after another failure the meaning decides."""
    column, fk_values, hits, keys = _sampled_customers()
    trace = semantic_fk._Trace()
    with (
        patch(f"auto_ontology.semantic.semantic_fk.{failing}", side_effect=error),
        patch(
            "auto_ontology.semantic.semantic_fk._judge_by_meaning",
            return_value=(False, "the judgement's reason"),
        ) as judge,
    ):
        selected = semantic_fk._confirm_by_values(
            column, fk_values[:20], hits, "customers", keys, trace=trace
        )

    assert judge.called is not deferred
    assert selected == taken
    # A returned hit whose check did not finish is never stored.
    assert trace.edge_checked is deferred
    assert trace.join_verified is None


def test_hits_other_than_the_pick_never_stand_below_the_threshold() -> None:
    keys = _keys([_key_row("case-id", "table-2", list(range(100, 120)))])
    with (
        patch(
            "auto_ontology.semantic.semantic_fk._full_counts",
            return_value=semantic_fk._Counts(500, 1000),
        ),
        patch("auto_ontology.semantic.semantic_fk._beats_chance") as beats,
    ):
        selected = semantic_fk._confirm_by_values(
            _fk_column([5000], name="case_id"),
            [5000],
            [_hit("case-id", "table-2")],
            None,
            keys,
        )

    assert selected is None
    beats.assert_not_called()


def _text_key_row(attr_id: str, table: str, column: str, values: list) -> dict:
    return {
        **_key_row(
            attr_id, f"{table}-id", values, table_name=table, column_name=column
        ),
        "data_type": "TEXT",
    }


_SELLERS = [f"S{i:07d}" for i in range(100)]


def _seller_keys(decoy_values: list) -> tuple[semantic_fk._KeyIndex, MagicMock]:
    """`orders.seller_id` finds 40 of its 100 values in `sellers.seller_id`.

    None of them among its lowest, so the stored values cannot decide.
    """
    return _sqlite_keys(
        "CREATE TABLE sellers (seller_id TEXT);"
        + _rows("sellers", _SELLERS[50:90])
        + "CREATE TABLE orders (seller_id TEXT);"
        + _rows("orders", _SELLERS)
        + "CREATE TABLE products (sku TEXT);"
        + _rows("products", decoy_values),
        [
            _text_key_row("seller-id", "sellers", "seller_id", _SELLERS[50:70]),
            _text_key_row("sku", "products", "sku", sorted(decoy_values)[:20]),
        ],
    )


def _seller_pick(
    keys: semantic_fk._KeyIndex, trace: semantic_fk._Trace | None = None
) -> str | None:
    column = {
        **_fk_column(None, name="seller_id"),
        "table_id": "orders-id",
        "table_name": "orders",
    }
    return semantic_fk._confirm_by_values(
        column,
        _SELLERS[:20],
        [_hit("seller-id", "sellers-id")],
        "seller-id",
        keys,
        trace=trace,
    )


def test_text_pick_held_far_more_often_than_an_unrelated_column_stands() -> None:
    keys, _ = _seller_keys([f"P{i:07d}" for i in range(100)])

    assert _seller_pick(keys) == "seller-id"


def test_text_pick_held_as_often_as_an_unrelated_column_is_not_taken() -> None:
    keys, _ = _seller_keys(_SELLERS[:40])

    assert _seller_pick(keys) is None


def test_text_pick_without_an_unrelated_column_to_compare_is_not_taken() -> None:
    keys, _ = _seller_keys(["short"])

    assert _seller_pick(keys) is None


def test_a_timed_out_count_is_retried_capped_and_never_as_text() -> None:
    keys = _keys([_key_row("case-id", "table-2", [1])])
    connector = keys.connector
    connector.supports_statement_timeout = False
    answer = pd.DataFrame({"total": [1000], "matched": [990]})
    connector.execute.side_effect = [TimeoutError("statement timeout"), answer]

    counts = semantic_fk._full_counts(keys, _fk_column([1], name="case_id"), "case-id")

    assert counts == semantic_fk._Counts(990, 1000, complete=False)
    capped = connector.execute.call_args_list[1].args[0]
    assert "LIMIT 1000" in capped and "CAST" not in capped


def test_a_count_that_times_out_capped_gives_up() -> None:
    keys = _keys([_key_row("case-id", "table-2", [1])])
    keys.connector.supports_statement_timeout = False
    keys.connector.execute.side_effect = TimeoutError("statement timeout")

    assert (
        semantic_fk._full_counts(keys, _fk_column([1], name="case_id"), "case-id")
        is None
    )
    assert keys.connector.execute.call_count == 2


def test_a_capped_retry_that_fails_otherwise_is_not_followed_by_a_text_count() -> None:
    keys = _keys([_key_row("case-id", "table-2", [1])])
    keys.connector.supports_statement_timeout = False
    keys.connector.execute.side_effect = [
        TimeoutError("statement timeout"),
        ValueError("syntax error at or near LIMIT"),
    ]

    assert (
        semantic_fk._full_counts(keys, _fk_column([1], name="case_id"), "case-id")
        is None
    )
    assert keys.connector.execute.call_count == 2


def test_an_uncapped_count_that_times_out_gives_up() -> None:
    keys = _keys([_key_row("case-id", "table-2", [1])])
    keys.connector.supports_statement_timeout = False
    keys.connector.execute.side_effect = TimeoutError("statement timeout")

    assert (
        semantic_fk._full_counts(
            keys, _fk_column([1], name="case_id"), "case-id", capped=False
        )
        is None
    )
    assert keys.connector.execute.call_count == 1


def test_a_chance_comparison_that_times_out_is_not_counted_capped() -> None:
    """A capped 5 of 1,000 would set chance at 0.5% against the pick's 40%."""
    keys, connector = _seller_keys(_SELLERS[:40])
    full = connector.execute.side_effect

    def execute(sql: str) -> pd.DataFrame:
        if '"products"' not in sql:
            return full(sql)
        if "LIMIT" in sql:
            return pd.DataFrame({"total": [1000], "matched": [5]})
        raise TimeoutError("statement timeout")

    connector.execute.side_effect = execute

    assert _seller_pick(keys) is None


def test_a_type_mismatch_is_retried_as_text() -> None:
    keys = _keys([_key_row("case-id", "table-2", [1])])
    keys.connector.supports_statement_timeout = False
    answer = pd.DataFrame({"total": [10], "matched": [10]})
    keys.connector.execute.side_effect = [
        ValueError("operator does not exist: integer = text"),
        answer,
    ]

    assert semantic_fk._full_counts(
        keys, _fk_column([1], name="case_id"), "case-id"
    ) == semantic_fk._Counts(10, 10)
    assert "CAST" in keys.connector.execute.call_args_list[1].args[0]


def test_a_timed_out_join_check_is_not_retried_as_text() -> None:
    keys = _keys([_key_row("case-id", "table-2", [1])])
    keys.connector.supports_statement_timeout = False
    keys.connector.execute.side_effect = TimeoutError("statement timeout")

    assert (
        semantic_fk._join_returns_rows(keys, _fk_column([1], name="case_id"), "case-id")
        is None
    )
    assert keys.connector.execute.call_count == 1


def test_a_capped_shifted_count_is_written_in_the_dialect() -> None:
    connector = MagicMock()
    connector.dialect = "tsql"
    connector.qualify.side_effect = lambda _schema, table: table
    column = {**_fk_column(None, name="case_id"), "table_name": "parties"}
    target = {"table_name": "collisions", "column_name": "case_id"}

    sql = semantic_fk._containment_sql(
        connector, column, target, as_text=False, offset=-3, limit=1000
    )

    assert "TOP 1000" in sql and "LIMIT" not in sql
    assert "f.v - 3 IN (SELECT" in sql


def test_a_capped_count_is_written_in_oracle_syntax() -> None:
    connector = MagicMock()
    connector.dialect = "oracle"
    connector.qualify.side_effect = lambda _schema, table: f'"{table}"'
    column = {**_fk_column(None, name="case_id"), "table_name": "parties"}
    target = {"table_name": "collisions", "column_name": "case_id"}

    sql = semantic_fk._containment_sql(
        connector, column, target, as_text=False, limit=1000
    )

    assert "FETCH FIRST 1000 ROWS ONLY" in sql and "LIMIT" not in sql


def test_a_capped_count_keeps_limit_dialect_sql_as_built() -> None:
    connector = MagicMock()
    connector.dialect = "postgres"
    connector.qualify.side_effect = lambda _schema, table: f'"{table}"'
    column = {**_fk_column(None, name="case_id"), "table_name": "parties"}
    target = {"table_name": "collisions", "column_name": "case_id"}

    uncapped = semantic_fk._containment_sql(connector, column, target, as_text=False)
    capped = semantic_fk._containment_sql(
        connector, column, target, as_text=False, limit=1000
    )

    values = 'SELECT DISTINCT "case_id" AS v FROM "parties" WHERE "case_id" IS NOT NULL'
    assert f"({values}) f" in uncapped
    assert f"({values} LIMIT 1000) f" in capped


_PADDED_SCRIPT = (
    "CREATE TABLE person (pid TEXT);"
    "INSERT INTO person VALUES ('nm0000288'), ('nm0000305'), ('nm0000412');"
    "CREATE TABLE m_cast (pid TEXT);"
    "INSERT INTO m_cast VALUES (' nm0000288'), (' nm0000305'), (' nm0000305');"
)


def _padded_keys() -> tuple[semantic_fk._KeyIndex, MagicMock]:
    return _sqlite_keys(
        _PADDED_SCRIPT,
        _key_row(
            "person-pid",
            "table-2",
            ["nm0000288", "nm0000305", "nm0000412"],
            table_name="person",
            column_name="pid",
        ),
    )


def _padded_column() -> dict:
    return {
        **_fk_column([" nm0000288", " nm0000305"], name="pid"),
        "table_name": "m_cast",
    }


def test_padded_text_is_contained_and_joined_trimmed() -> None:
    keys, connector = _padded_keys()

    assert semantic_fk._full_containment(keys, _padded_column(), "person-pid") == 0.0
    assert (
        semantic_fk._full_containment(keys, _padded_column(), "person-pid", trim=True)
        == 1.0
    )
    assert semantic_fk._join_returns_rows(keys, _padded_column(), "person-pid")
    join_sql, duplicate_sql = [
        call.args[0] for call in connector.execute.call_args_list[-2:]
    ]
    assert 'TRIM(CAST(s."pid" AS TEXT)) = TRIM(CAST(t."pid" AS TEXT))' in join_sql
    assert 'GROUP BY TRIM(CAST("pid" AS TEXT)) HAVING COUNT(*) > 1' in duplicate_sql


def test_candidate_unique_in_profile_prefix_can_still_fan_out() -> None:
    connector = DuckDBDatabase(":memory:", read_only=False)
    try:
        connector.execute(
            'CREATE TABLE item ("Item ID" INTEGER, region VARCHAR);'
            "INSERT INTO item SELECT i, 'east' FROM range(1, 1001) r(i);"
            "INSERT INTO item VALUES (1, 'west');"
            'CREATE TABLE orders ("Item Ref" INTEGER, region VARCHAR);'
            "INSERT INTO orders VALUES (1, 'east'), (1, 'west')"
        )
        profile = connector.execute('SELECT "Item ID" FROM item LIMIT 1000')
        assert len(profile) == profile.iloc[:, 0].nunique() == 1000
        assert (
            connector.execute(
                'SELECT COUNT(*) FROM orders s JOIN item t ON s."Item Ref" = t."Item ID"'
            ).iloc[0, 0]
            == 4
        )
        assert (
            connector.execute(
                'SELECT COUNT(*) FROM orders s JOIN item t ON s."Item Ref" = t."Item ID" '
                "AND s.region = t.region"
            ).iloc[0, 0]
            == 2
        )
        target = {
            **_key_row(
                "attr", "table-2", [1], table_name="item", column_name="Item ID"
            ),
            "schema_name": None,
        }
        source = {**_fk_column([1], name="Item Ref"), "schema_name": None}
        with patch(
            "auto_ontology.semantic.semantic_fk.fetch_value_key_candidates",
            return_value=[target],
        ):
            keys = semantic_fk._KeyIndex("database", connector)
        assert not semantic_fk._join_returns_rows(keys, source, "attr")
    finally:
        connector.close()


@pytest.mark.parametrize("insert_duplicate", [False, True])
def test_a_duplicate_inserted_between_sources_rejects_the_later_one(
    insert_duplicate: bool,
) -> None:
    connector = DuckDBDatabase(":memory:", read_only=False)
    try:
        connector.execute(
            "CREATE TABLE item (id INTEGER); INSERT INTO item VALUES (1), (2);"
            "CREATE TABLE orders (ref INTEGER); INSERT INTO orders VALUES (1);"
            "CREATE TABLE returns (ref INTEGER); INSERT INTO returns VALUES (1);"
        )
        target = {
            **_key_row("attr", "table-2", [1, 2], table_name="item", column_name="id"),
            "schema_name": None,
        }
        with patch(
            "auto_ontology.semantic.semantic_fk.fetch_value_key_candidates",
            return_value=[target],
        ):
            keys = semantic_fk._KeyIndex("database", connector, probe=False)
        execute = connector.execute
        with patch.object(connector, "execute", side_effect=execute) as scans:

            def check(table: str) -> bool | None:
                source = {
                    **_fk_column([1], name="ref"),
                    "table_name": table,
                    "schema_name": None,
                }
                return semantic_fk._join_returns_rows(
                    keys, source, "attr", check_fanout=True
                )

            assert check("orders") is True
            if insert_duplicate:
                execute("INSERT INTO item VALUES (1)")
            assert check("returns") is (not insert_duplicate)
        duplicate_scans = [
            c for c in scans.call_args_list if "HAVING" in c.args[0].upper()
        ]
        assert len(duplicate_scans) == 2
    finally:
        connector.close()


@pytest.mark.parametrize(
    ("target_values", "source_values", "accepted"),
    [
        ("(1), (2), (NULL), (NULL)", "(1), (1), (NULL)", True),
        ("(1), (2), (2)", "(1), (1)", False),
        ("('A'), (' A')", "(' A'), (' A')", False),
    ],
    ids=["legitimate-many-to-one", "duplicate-outside-source", "trim-collision"],
)
def test_inferred_join_requires_unique_non_null_target_keys(
    target_values: str, source_values: str, accepted: bool
) -> None:
    padded = "'A'" in target_values
    keys, _ = _sqlite_keys(
        "CREATE TABLE orders (customer_ref); CREATE TABLE target_table (id);"
        f"INSERT INTO orders VALUES {source_values};"
        f"INSERT INTO target_table VALUES {target_values};",
        _key_row("attr", "table-2", ["A", " A"] if padded else [1, 2]),
    )
    source = _fk_column([" A"] if padded else [1])
    assert semantic_fk._join_returns_rows(keys, source, "attr") is accepted


@pytest.mark.parametrize("outcome", [True, False, None])
def test_concurrent_uniqueness_checks_share_one_scan(
    monkeypatch: pytest.MonkeyPatch, outcome: bool | None
) -> None:
    keys = _keys([_key_row("attr", "table-2", [1, 2])])
    waiters = 0
    all_waiting = threading.Event()
    lock = threading.Lock()
    start = threading.Barrier(4)

    class WatchedFuture(Future[Any]):
        def result(self, timeout: float | None = None) -> Any:
            nonlocal waiters
            with lock:
                waiters += 1
                if waiters == 3:
                    all_waiting.set()
            return super().result(timeout=5)

    def scan(*_a: Any) -> pd.DataFrame:
        if not all_waiting.wait(3):
            raise TimeoutError("test did not see three waiters")
        if outcome is None:
            raise TimeoutError("fixture timeout")
        return pd.DataFrame() if outcome else pd.DataFrame({"duplicate_key": [1]})

    run = MagicMock(side_effect=scan)
    monkeypatch.setattr(semantic_fk, "Future", WatchedFuture)
    monkeypatch.setattr(semantic_fk, "execute_fk_check", run)

    def work(_i: int) -> bool | None:
        start.wait(3)
        verdict, error = keys.check_target_key("attr", as_text=True, trim=True)
        assert (error is not None) == (outcome is None)
        return verdict

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(work, range(4))) == [outcome] * 4
    run.assert_called_once()


@pytest.mark.parametrize("retry", [True, False, None])
def test_timeout_allows_one_later_key_check_without_caching_a_rejection(
    retry: bool | None,
) -> None:
    keys = _keys([_key_row("attr", "table-2", [1, 2])])
    second = (
        pd.DataFrame()
        if retry is True
        else (
            pd.DataFrame({"duplicate_key": [1]})
            if retry is False
            else TimeoutError("still busy")
        )
    )
    with patch.object(
        semantic_fk,
        "execute_fk_check",
        side_effect=[TimeoutError("busy"), second, pd.DataFrame()],
    ) as run:
        verdicts = [
            keys.check_target_key("attr", as_text=True, trim=True) for _ in range(3)
        ]
        assert [verdict for verdict, _ in verdicts] == [None, retry, retry]
        # Each keeps its own scan's error; the third finds the attempts spent.
        assert [str(error) for _, error in verdicts] == (
            ["busy"] + (["still busy"] if retry is None else ["None"]) * 2
        )
        assert run.call_count == (3 if retry is True else 2)


def test_unpadded_join_is_not_trimmed() -> None:
    keys, connector = _padded_keys()
    column = {**_fk_column(["nm0000288"], name="pid"), "table_name": "m_cast"}

    assert not semantic_fk._join_returns_rows(keys, column, "person-pid")
    assert "TRIM" not in connector.execute.call_args.args[0]


def test_value_only_search_shortlists_containing_keys_for_the_llm() -> None:
    keys = _keys(
        [
            _key_row("vector-hit", "table-2", [900, 901]),
            _key_row("holder", "table-3", [1000, 1001, 1002], table_name="clients"),
            _key_row("stranger", "table-4", [5000, 5001]),
            _key_row("own-key", "table-1", [1000, 1001, 1002], table_name="orders"),
            _key_row("source", "table-1", [1000, 1001, 1002], table_name="orders"),
        ]
    )
    with patch(
        "auto_ontology.semantic.semantic_fk._llm_pick_hit",
        side_effect=[None, "holder"],
    ) as pick:
        selected = semantic_fk._resolve_via_vdb(
            _fk_column([1000, 1002]),
            _retriever(_hit("vector-hit", "table-2")),
            "database",
            keys,
        )

    assert selected == "holder"
    fallback = pick.call_args_list[1]
    assert [hit["metadata"]["id"] for hit in fallback.args[1]] == ["holder", "own-key"]
    assert fallback.kwargs["system_prompt"] == semantic_fk._VALUE_SYSTEM_PROMPT
    assert "public.clients.id" in fallback.args[1][0]["text"]


def test_value_only_search_runs_without_vector_hits() -> None:
    keys = _keys([_key_row("holder", "table-3", [1000, 1001])])
    with patch(
        "auto_ontology.semantic.semantic_fk._llm_pick_hit", return_value="holder"
    ) as pick:
        selected = semantic_fk._resolve_via_vdb(
            _fk_column([1000, 1001]), _retriever(), "database", keys
        )

    assert selected == "holder"
    pick.assert_called_once()


@pytest.mark.parametrize(
    ("name", "values"),
    [("customer_ref", [1, 2, 3]), ("customer_name", ["Alice", "Bob"])],
    ids=["short-values", "label-column"],
)
def test_value_only_search_skips_ambiguous_columns(name: str, values: list) -> None:
    keys = _keys([_key_row("holder", "table-3", values)])
    with patch("auto_ontology.semantic.semantic_fk._llm_pick_hit") as pick:
        selected = semantic_fk._resolve_via_vdb(
            _fk_column(values, name=name), _retriever(), "database", keys
        )

    assert selected is None
    pick.assert_not_called()


def _families(*members: tuple[str, str, str]) -> semantic_fk._Families:
    return semantic_fk._Families(
        [
            {"table_id": table, "family_id": family, "base_name": base}
            for table, family, base in members
        ]
    )


# table-1 OLD_ROOMS, table-2 NEW_HOTELS, table-3 OLD_HOTELS, table-4 NEW_SPA
_FAMILIES = _families(
    ("table-1", "old", "ROOMS"),
    ("table-2", "new", "HOTELS"),
    ("table-3", "old", "HOTELS"),
    ("table-4", "new", "SPA"),
)


@pytest.mark.parametrize(
    ("source", "target", "crosses"),
    [
        ("table-1", "table-2", True),
        ("table-1", "table-3", False),
        ("table-1", "table-4", False),
        ("table-1", "shared-dimension", False),
        ("standalone", "table-2", False),
    ],
    ids=[
        "own-family-has-a-copy",
        "same-family",
        "own-family-has-no-copy",
        "target-in-no-family",
        "source-in-no-family",
    ],
)
def test_family_crossing(source: str, target: str, crosses: bool) -> None:
    assert _FAMILIES.crosses(source, target) is crosses


def test_a_target_sharing_any_family_is_not_crossing() -> None:
    families = _families(
        ("table-1", "old", "ROOMS"),
        ("table-2", "new", "HOTELS"),
        ("table-2", "old", "HOTELS"),
    )

    assert not families.crosses("table-1", "table-2")


@patch("auto_ontology.semantic.semantic_fk._llm_pick_hit", return_value="same-family")
def test_vector_hits_from_another_family_are_never_offered(
    mock_llm_pick: MagicMock,
) -> None:
    retriever = _retriever(
        _hit("other-family", "table-2", score=0.1),
        _hit("same-family", "table-3", score=0.5),
    )

    selected = semantic_fk._resolve_via_vdb(
        _fk_column(None), retriever, "database", families=_FAMILIES
    )

    assert selected == "same-family"
    assert [h["metadata"]["id"] for h in mock_llm_pick.call_args.args[1]] == [
        "same-family"
    ]


def test_value_only_search_skips_keys_from_another_family() -> None:
    keys = _keys(
        [
            _key_row("other-family", "table-2", [1000, 1001]),
            _key_row("same-family", "table-3", [1000, 1001]),
        ]
    )
    with patch(
        "auto_ontology.semantic.semantic_fk._llm_pick_hit", return_value="same-family"
    ) as pick:
        semantic_fk._resolve_via_vdb(
            _fk_column([1000, 1001]), _retriever(), "database", keys, _FAMILIES
        )

    assert [h["metadata"]["id"] for h in pick.call_args.args[1]] == ["same-family"]


def test_key_index_probes_missing_values_once_and_stores_them() -> None:
    keys = _keys([_key_row("attr", "table-2", None, column_name="code")])
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.probe_ascending_distinct_values",
            return_value=["A01", "A02"],
        ) as probe,
        patch(
            "auto_ontology.semantic.semantic_fk.store_column_distinct_values"
        ) as store,
    ):
        assert keys.values("attr") == ["A01", "A02"]
        assert keys.values("attr") == ["A01", "A02"]

    probe.assert_called_once_with(keys.connector, "public", "target_table", "code")
    store.assert_called_once_with("table-2", {"code": ["A01", "A02"]})
    assert keys.stored()[0][1] == ["A01", "A02"]


def test_key_index_remembers_a_failed_probe() -> None:
    keys = _keys([_key_row("attr", "table-2", None)])
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.probe_ascending_distinct_values",
            return_value=None,
        ) as probe,
        patch(
            "auto_ontology.semantic.semantic_fk.store_column_distinct_values"
        ) as store,
    ):
        assert keys.values("attr") is None
        assert keys.values("attr") is None

    probe.assert_called_once()
    store.assert_not_called()


def _join_keys(*results: object, dialect: str = "postgres") -> semantic_fk._KeyIndex:
    connector = MagicMock(dialect=dialect)
    connector.qualify.side_effect = lambda schema, table: f'"{schema}"."{table}"'
    connector.supports_statement_timeout = False
    connector.execute.side_effect = list(results)
    return _keys([_key_row("attr", "table-2", [1])], connector)


@pytest.mark.parametrize("now_unique", [True, False])
def test_join_validation_rechecks_target_across_sources(now_unique: bool) -> None:
    hit = pd.DataFrame({"hit": [1]})
    keys = _join_keys(
        hit,
        pd.DataFrame({"duplicate_key": []}),
        hit,
        pd.DataFrame({"duplicate_key": [] if now_unique else [23]}),
    )

    assert semantic_fk._join_returns_rows(keys, _fk_column([1]), "attr")
    assert (
        semantic_fk._join_returns_rows(keys, _fk_column([1], name="other_ref"), "attr")
        is now_unique
    )
    join_sql, duplicate_sql, second_join, recheck = [
        call.args[0] for call in keys.connector.execute.call_args_list
    ]
    assert join_sql == (
        'SELECT 1 AS hit FROM "public"."orders" s JOIN "public"."target_table" t '
        'ON s."customer_ref" = t."id" LIMIT 1'
    )
    assert duplicate_sql == (
        'SELECT 1 AS duplicate_key FROM "public"."target_table" WHERE "id" IS NOT NULL '
        'GROUP BY "id" HAVING COUNT(*) > 1 LIMIT 1'
    )
    assert 'ON s."other_ref" = t."id"' in second_join
    assert recheck == duplicate_sql


@pytest.mark.parametrize("full", [True, False])
def test_inferred_join_rechecks_source_multiplicity_after_an_earlier_hit(
    full: bool,
) -> None:
    hit = pd.DataFrame({"hit": [1]})
    keys = _join_keys(
        hit,
        pd.DataFrame(),
        pd.DataFrame([[3, 3, 3]]),
        hit,
        pd.DataFrame(),
        pd.DataFrame([[3, 5, 5]]),
    )
    assert semantic_fk._join_returns_rows(
        keys, _fk_column([1]), "attr", check_fanout=True, full_coverage=full
    )
    assert (
        semantic_fk._join_returns_rows(
            keys,
            _fk_column([1], name="other_ref"),
            "attr",
            check_fanout=True,
            full_coverage=full,
        )
        is False
    )
    assert (
        sum("HAVING" in c.args[0] for c in keys.connector.execute.call_args_list) == 2
    )


@pytest.mark.parametrize("full", [True, False])
def test_inferred_join_allows_partial_coverage_only_when_not_claiming_full(
    full: bool,
) -> None:
    keys = _join_keys(
        pd.DataFrame({"hit": [1]}),
        pd.DataFrame(),
        pd.DataFrame([[3, 3, 2]]),
        dialect="clickhouse",
    )
    assert semantic_fk._join_returns_rows(
        keys, _fk_column([1]), "attr", check_fanout=True, full_coverage=full
    ) is (not full)
    assert keys.connector.execute.call_args.args[0].endswith(
        " SETTINGS join_use_nulls = 1"
    )


def test_oracle_coverage_includes_non_null_space_only_input() -> None:
    keys = _join_keys(pd.DataFrame([[3, 3, 2]]), dialect="oracle")
    keys.connector.text_cast_type = "VARCHAR2(4000)"
    assert (
        semantic_fk._source_matches(
            keys.connector,
            _fk_column([1]),
            {
                "table_name": "target_table",
                "schema_name": "public",
                "column_name": "id",
            },
            as_text=False,
            trim=True,
            full_coverage=True,
        )
        is False
    )
    sql = keys.connector.execute.call_args.args[0]
    assert sql.count('WHERE s."customer_ref" IS NOT NULL') == 2
    assert 'TRIM(CAST(s."customer_ref" AS VARCHAR2(4000)))' in sql


def test_oracle_fanout_check_keeps_aggregates_in_separate_query_blocks() -> None:
    keys = _join_keys(
        pd.DataFrame({"hit": [1]}),
        pd.DataFrame(),
        pd.DataFrame([[3, 3, 3]]),
        dialect="oracle",
    )
    assert semantic_fk._join_returns_rows(
        keys, _fk_column([1]), "attr", check_fanout=True, full_coverage=True
    )
    # Oracle rejects a scalar subquery beside an ungrouped aggregate (ORA-00937).
    assert keys.connector.execute.call_args.args[0] == (
        "SELECT i.inputs, j.joined_rows, j.matched_rows FROM "
        '(SELECT COUNT(*) AS inputs FROM "public"."orders" s WHERE s."customer_ref" IS NOT NULL) i '
        'CROSS JOIN (SELECT COUNT(*) AS joined_rows, COUNT(t."id") AS matched_rows '
        'FROM "public"."orders" s LEFT JOIN "public"."target_table" t '
        'ON s."customer_ref" = t."id" WHERE s."customer_ref" IS NOT NULL) j'
    )


def test_join_validation_uses_the_dialect_row_limit() -> None:
    # A LIMIT the engine rejects reads as "the join could not run", so every
    # inferred link on that engine would be dropped.
    keys = _join_keys(pd.DataFrame({"hit": [1]}), pd.DataFrame(), dialect="oracle")

    assert semantic_fk._join_returns_rows(keys, _fk_column([1]), "attr")
    join_sql, duplicate_sql = [
        call.args[0] for call in keys.connector.execute.call_args_list
    ]
    assert join_sql == (
        'SELECT 1 AS hit FROM "public"."orders" s JOIN "public"."target_table" t '
        'ON s."customer_ref" = t."id" FETCH FIRST 1 ROWS ONLY'
    )
    assert duplicate_sql.endswith(
        'GROUP BY "id" HAVING COUNT(*) > 1 FETCH FIRST 1 ROWS ONLY'
    )


def test_join_validation_defers_a_timeout_on_the_text_retry() -> None:
    keys = _join_keys(ValueError("incompatible types"), TimeoutError("timeout"))
    assert semantic_fk._join_returns_rows(keys, _fk_column([1]), "attr") is None
    assert keys.connector.execute.call_count == 2


def test_join_validation_rejects_an_empty_join_without_retrying() -> None:
    keys = _join_keys(pd.DataFrame({"hit": []}))

    assert semantic_fk._join_returns_rows(keys, _fk_column([1]), "attr") is False
    assert keys.connector.execute.call_count == 1


def test_join_validation_retries_as_text_after_a_type_error() -> None:
    keys = _join_keys(
        RuntimeError("operator does not exist"),
        pd.DataFrame({"hit": [1]}),
        pd.DataFrame(),
    )

    assert semantic_fk._join_returns_rows(keys, _fk_column([1]), "attr")
    _, retry, duplicate_sql = [
        call.args[0] for call in keys.connector.execute.call_args_list
    ]
    assert 'CAST(s."customer_ref" AS TEXT) = CAST(t."id" AS TEXT)' in retry
    assert 'GROUP BY CAST("id" AS TEXT) HAVING COUNT(*) > 1' in duplicate_sql


def test_join_validation_drops_an_unverified_target_without_retrying() -> None:
    keys = _join_keys(pd.DataFrame({"hit": [1]}), TimeoutError("statement timeout"))

    assert not semantic_fk._join_returns_rows(keys, _fk_column([1]), "attr")
    assert keys.connector.execute.call_count == 2


def test_join_validation_casts_to_the_connectors_text_type() -> None:
    # Oracle spells TEXT as CLOB, and ``=`` rejects a CLOB (ORA-22849 on 23ai),
    # so the retry has to ask for a type the engine can compare.
    keys = _join_keys(
        RuntimeError("ORA-01722: invalid number"),
        pd.DataFrame({"hit": [1]}),
        pd.DataFrame(),
        dialect="oracle",
    )
    keys.connector.text_cast_type = "VARCHAR2(4000)"

    assert semantic_fk._join_returns_rows(keys, _fk_column([1]), "attr")
    retry, witness = [
        call.args[0] for call in keys.connector.execute.call_args_list[1:]
    ]
    assert (
        'CAST(s."customer_ref" AS VARCHAR2(4000)) = CAST(t."id" AS VARCHAR2(4000))'
    ) in retry
    assert 'GROUP BY CAST("id" AS VARCHAR2(4000))' in witness
    assert "CLOB" not in retry and "CLOB" not in witness


@pytest.mark.parametrize("trim", [False, True])
def test_trimmed_and_containment_probes_cast_to_the_connectors_text_type(
    trim: bool,
) -> None:
    connector = MagicMock()
    connector.dialect = "oracle"
    connector.text_cast_type = "VARCHAR2(4000)"
    connector.qualify.side_effect = lambda _schema, table: f'"{table}"'
    column = {**_fk_column(None, name="code"), "table_name": "child"}
    target = {"table_name": "parent", "column_name": "code"}

    for sql in (
        semantic_fk._join_probe_sql(connector, column, target, as_text=True, trim=trim),
        semantic_fk._containment_sql(
            connector, column, target, as_text=True, trim=trim, limit=10
        ),
    ):
        assert sql.count("AS VARCHAR2(4000))") == 2
        assert "CLOB" not in sql
        assert ("TRIM(CAST(" in sql) is trim


def test_join_validation_keeps_clickhouse_nullable_text_cast() -> None:
    # Parsing the type in the connector's dialect would read TEXT as a bare
    # ClickHouse String and drop the Nullable() this SQL has always carried.
    keys = _join_keys(
        RuntimeError("type mismatch"),
        pd.DataFrame({"hit": [1]}),
        pd.DataFrame(),
        dialect="clickhouse",
    )
    keys.connector.text_cast_type = "TEXT"

    assert semantic_fk._join_returns_rows(keys, _fk_column([1]), "attr")
    retry, witness = [
        call.args[0] for call in keys.connector.execute.call_args_list[1:]
    ]
    assert "AS Nullable(String))" in retry and "AS Nullable(String))" in witness


def test_join_validation_rejects_when_both_attempts_fail() -> None:
    keys = _join_keys(RuntimeError("bad"), RuntimeError("still bad"))

    assert not semantic_fk._join_returns_rows(keys, _fk_column([1]), "attr")


def test_join_validation_rejects_an_unknown_target() -> None:
    keys = _join_keys()

    assert not semantic_fk._join_returns_rows(keys, _fk_column([1]), "missing")
    keys.connector.execute.assert_not_called()


def _guard_keys(
    *results: object, column_name: str = "cust_id"
) -> semantic_fk._KeyIndex:
    connector = MagicMock(dialect="postgres")
    connector.qualify.side_effect = lambda schema, table: f'"{schema}"."{table}"'
    connector.supports_statement_timeout = False
    connector.execute.side_effect = list(results)
    return _keys(
        [
            _key_row(
                "attr", "table-2", [1], table_name="customers", column_name=column_name
            )
        ],
        connector,
    )


@pytest.mark.parametrize(
    ("fk_name", "key_name", "table_name", "shared"),
    [
        ("customer_ref", "cust_id", "customers", True),
        ("CaptainID", "BowlerID", "Bowlers", False),
        ("prod_category_id", "cust_id", "customers", False),
        ("category_id", "id", "categories", True),
        ("item_code", "item_code", "veg_cat", True),
        ("category_keys", "customer_keys", "customers", False),
        ("category_keys", "id", "categories", True),
    ],
)
def test_names_share_a_word(
    fk_name: str, key_name: str, table_name: str, shared: bool
) -> None:
    assert semantic_fk._names_share_a_word(fk_name, key_name, table_name) is shared


def test_guard_passes_names_that_share_a_word_without_a_query() -> None:
    keys = _guard_keys()

    assert semantic_fk._passes_coincidence_guard(keys, _fk_column([1]), "attr")
    keys.connector.execute.assert_not_called()


@pytest.mark.parametrize("accepted", [True, False])
def test_guard_sends_a_same_named_text_column_to_the_judge(accepted: bool) -> None:
    # book_authors.Name and users.Name can share every first name.
    keys = _guard_keys(column_name="Name")
    col = {**_fk_column(["Ann"], name="Name"), "data_type": "VARCHAR"}

    with patch(
        "auto_ontology.semantic.semantic_fk._judge_by_meaning",
        return_value=(accepted, "reason"),
    ) as judge:
        assert semantic_fk._passes_coincidence_guard(keys, col, "attr") is accepted
    judge.assert_called_once_with(col, "attr", keys.target("attr"))
    keys.connector.execute.assert_not_called()


def test_guard_passes_a_same_named_integer_column_without_the_judge() -> None:
    keys = _guard_keys(column_name="cust_id")
    col = {**_fk_column([1], name="cust_id"), "data_type": "INTEGER"}

    with patch("auto_ontology.semantic.semantic_fk._judge_by_meaning") as judge:
        assert semantic_fk._passes_coincidence_guard(keys, col, "attr")
    judge.assert_not_called()


def test_guard_passes_a_key_that_leaves_gaps_in_the_range() -> None:
    keys = _guard_keys(
        pd.DataFrame({"low": [1], "high": [100]}), pd.DataFrame({"held": [40]})
    )
    col = _fk_column([1], name="prod_category_id")

    with patch("auto_ontology.semantic.semantic_fk._judge_by_meaning") as judge:
        assert semantic_fk._passes_coincidence_guard(keys, col, "attr")
    judge.assert_not_called()


def test_guard_passes_values_that_are_not_integers() -> None:
    keys = _guard_keys(pd.DataFrame({"low": ["A1"], "high": ["Z9"]}))
    col = _fk_column(["A1"], name="prod_category_id")

    with patch("auto_ontology.semantic.semantic_fk._judge_by_meaning") as judge:
        assert semantic_fk._passes_coincidence_guard(keys, col, "attr")
    judge.assert_not_called()
    assert keys.connector.execute.call_count == 1


@pytest.mark.parametrize("accepted", [True, False])
def test_guard_never_reads_a_pii_fks_range(accepted: bool) -> None:
    keys = _guard_keys()
    col = {**_fk_column(None, name="prod_category_id"), "is_pii": True}

    with patch(
        "auto_ontology.semantic.semantic_fk._judge_by_meaning",
        return_value=(accepted, "rationale"),
    ):
        assert semantic_fk._passes_coincidence_guard(keys, col, "attr") is accepted
    keys.connector.execute.assert_not_called()


@pytest.mark.parametrize("accepted", [True, False])
def test_guard_leaves_a_dense_key_with_unrelated_names_to_the_judge(
    accepted: bool,
) -> None:
    keys = _guard_keys(
        pd.DataFrame({"low": [203], "high": [205]}), pd.DataFrame({"held": [3]})
    )
    col = _fk_column([203, 205], name="prod_category_id")

    with patch(
        "auto_ontology.semantic.semantic_fk._judge_by_meaning",
        return_value=(accepted, "reason"),
    ) as judge:
        assert semantic_fk._passes_coincidence_guard(keys, col, "attr") is accepted
    judge.assert_called_once_with(col, "attr", keys.target("attr"))
    range_sql, count_sql = (c.args[0] for c in keys.connector.execute.call_args_list)
    assert range_sql == (
        'SELECT MIN("prod_category_id") AS low, MAX("prod_category_id") AS high '
        'FROM "public"."orders" WHERE "prod_category_id" IS NOT NULL'
    )
    assert count_sql == (
        'SELECT COUNT(DISTINCT "cust_id") AS held FROM "public"."customers" '
        'WHERE "cust_id" BETWEEN 203 AND 205'
    )


@pytest.mark.parametrize(
    ("low", "high", "judged"),
    [
        (Decimal("203"), Decimal("205"), True),
        (Decimal("203.0"), Decimal("205"), True),
        (Decimal("1.5"), Decimal("205"), False),
        (Decimal("203.0000000000000000001"), Decimal("205"), False),
        (Decimal("NaN"), Decimal("205"), False),
    ],
)
def test_guard_reads_the_range_of_a_numeric_fk(
    low: Decimal, high: Decimal, judged: bool
) -> None:
    keys = _guard_keys(
        pd.DataFrame({"low": [low], "high": [high]}), pd.DataFrame({"held": [3]})
    )
    col = _fk_column([203, 205], name="prod_category_id")

    with patch(
        "auto_ontology.semantic.semantic_fk._judge_by_meaning",
        return_value=(False, "reason"),
    ) as judge:
        assert semantic_fk._passes_coincidence_guard(keys, col, "attr") is not judged
    assert judge.called is judged


def test_an_edge_the_meaning_keeps_is_traced_as_meaning_judged() -> None:
    keys = _guard_keys(
        pd.DataFrame({"low": [203], "high": [205]}), pd.DataFrame({"held": [3]})
    )
    trace = semantic_fk._Trace(
        method="value_confirmed",
        containment=1.0,
        vector_distance=0.2,
        join_verified=True,
        rationale="the pick's reason",
    )

    with patch(
        "auto_ontology.semantic.semantic_fk._judge_by_meaning",
        return_value=(True, " a category row per value "),
    ):
        assert semantic_fk._passes_coincidence_guard(
            keys, _fk_column([203, 205], name="prod_category_id"), "attr", trace=trace
        )

    assert trace.evidence() == SemanticFkEvidence(
        method="meaning_judged",
        containment=1.0,
        vector_distance=0.2,
        join_verified=True,
        rationale="a category row per value",
    )


def test_an_edge_whose_names_share_a_word_keeps_its_traced_method() -> None:
    trace = semantic_fk._Trace(method="value_confirmed", rationale="pick")

    assert semantic_fk._passes_coincidence_guard(
        _guard_keys(), _fk_column([1]), "attr", trace=trace
    )
    assert (trace.method, trace.rationale) == ("value_confirmed", "pick")


def test_guard_passes_when_the_range_query_fails() -> None:
    keys = _guard_keys(RuntimeError("bad"))
    col = _fk_column([1], name="prod_category_id")

    with patch("auto_ontology.semantic.semantic_fk._judge_by_meaning") as judge:
        assert semantic_fk._passes_coincidence_guard(keys, col, "attr")
    judge.assert_not_called()


def test_judgement_shows_descriptions_but_no_values() -> None:
    context = {
        "attr": {
            "attr_name": "Customer ID",
            "attr_description": "Identifies a customer.",
            "table_description": "One row per customer.",
            "term_name": "Customer",
        }
    }
    col = {
        **_fk_column([203, 205], name="prod_category_id"),
        "description": "Category of the product.",
        "sample_values": ["203", "205"],
    }
    target = {"table_name": "customers", "column_name": "cust_id"}
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_attr_column_contexts",
            return_value=context,
        ),
        patch("auto_ontology.semantic.semantic_fk.get_llm_client"),
        patch(
            "auto_ontology.semantic.semantic_fk.invoke_with_structured_output",
            return_value=semantic_fk.FkMeaningJudgement(
                references=False, rationale="a category is not a customer"
            ),
        ) as invoke,
    ):
        assert semantic_fk._judge_by_meaning(col, "attr", target) == (
            False,
            "a category is not a customer",
        )
    prompt = invoke.call_args.args[1][1].content
    assert "orders.prod_category_id: Category of the product." in prompt
    assert "Table customers (Customer): One row per customer." in prompt
    assert "Key column cust_id: Customer ID: Identifies a customer." in prompt
    assert "203" not in prompt


def test_a_failed_judgement_rejects_the_edge() -> None:
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_attr_column_contexts",
            return_value={},
        ),
        patch("auto_ontology.semantic.semantic_fk.get_llm_client"),
        patch(
            "auto_ontology.semantic.semantic_fk.invoke_with_structured_output",
            side_effect=RuntimeError("429"),
        ),
    ):
        accepted, _ = semantic_fk._judge_by_meaning(
            _fk_column([1]), "attr", {"table_name": "customers", "column_name": "id"}
        )
    assert not accepted


def test_column_attribute_embedding_includes_physical_table() -> None:
    rows = _build_rows(
        "database",
        {},
        [
            {
                "id": "attr-1",
                "name": "Tag id",
                "term_name": "Tag",
                "source_column": "id",
                "table_id": "table-1",
                "table_name": "tags",
                "is_unique": True,
            }
        ],
    )

    assert rows[0]["metadata"]["table_id"] == "table-1"
    assert rows[0]["metadata"]["table_name"] == "tags"
    assert rows[0]["metadata"]["is_unique"] is True
    assert rows[0]["metadata"]["content_metadata"]["table_id"] == "table-1"
    assert rows[0]["metadata"]["content_metadata"]["table_name"] == "tags"
    assert rows[0]["metadata"]["content_metadata"]["is_unique"] is True


def test_resolution_logs_candidate_progress(caplog: pytest.LogCaptureFixture) -> None:
    candidates = [
        {"id": "col-1", "name": "customer_id", "table_name": "orders"},
        {"id": "col-2", "name": "product_id", "table_name": "order_items"},
    ]
    caplog.set_level(logging.INFO, logger=semantic_fk.__name__)

    with (
        patch(
            "auto_ontology.semantic.semantic_fk.find_unlinked_fk_columns",
            return_value=candidates,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk._build_retriever",
            return_value=MagicMock(),
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_table_families",
            return_value={},
        ),
        patch(
            "auto_ontology.semantic.semantic_fk._resolve_connector", return_value=None
        ),
        patch("auto_ontology.semantic.semantic_fk._resolve_via_vdb", return_value=None),
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
            return_value=[],
        ),
    ):
        assert semantic_fk.resolve_semantic_fks("database") == 0

    assert "Resolving semantic FK edges… (1/2): orders.customer_id" in caplog.messages
    assert (
        "Resolving semantic FK edges… (2/2): order_items.product_id" in caplog.messages
    )


def _join_group_row(column_id: str, column_name: str) -> dict:
    return {
        "source_table_id": "orders-table",
        "source_table_name": "orders",
        "source_table_description": "Customer orders.",
        "source_column_id": column_id,
        "source_column_name": column_name,
        "source_column_description": f"The {column_name} role.",
        "target_attribute_id": "customer-attribute",
        "target_attribute_name": "Customer ID",
        "target_table_id": "customers-table",
        "target_table_name": "customers",
        "target_table_description": "Customers.",
        "target_column_id": "customer-id",
        "target_column_name": "id",
        "target_column_description": "Customer identifier.",
        "use_in_join_paths": True,
    }


def test_single_semantic_fk_is_default_without_llm() -> None:
    group = [_join_group_row("customer-id-column", "customer_id")]
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
            return_value=group,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.set_semantic_fk_join_defaults"
        ) as set_default,
        patch("auto_ontology.semantic.semantic_fk.get_llm_client") as get_llm_client,
    ):
        assert semantic_fk.select_semantic_fk_join_defaults("database") == 1

    get_llm_client.assert_not_called()
    set_default.assert_called_once_with(
        [("customer-id-column", "customer-attribute")],
        {("customer-id-column", "customer-attribute")},
    )


def test_llm_selects_default_from_parallel_semantic_fks() -> None:
    group = [
        _join_group_row("billing-column", "billing_customer_id"),
        _join_group_row("customer-column", "customer_id"),
    ]
    result = SemanticFkJoinDefaultSelection(
        selected_relationship_id="r2",
        rationale="The unqualified customer relationship.",
    )
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
            return_value=group,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.get_llm_client",
            return_value=object(),
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.invoke_with_structured_output",
            return_value=result,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.set_semantic_fk_join_defaults"
        ) as set_default,
    ):
        semantic_fk.select_semantic_fk_join_defaults("database")

    set_default.assert_called_once_with(
        [
            ("billing-column", "customer-attribute"),
            ("customer-column", "customer-attribute"),
        ],
        {("customer-column", "customer-attribute")},
    )


def test_invalid_llm_selection_uses_deterministic_default() -> None:
    group = [
        _join_group_row("z-column", "z_customer_id"),
        _join_group_row("a-column", "a_customer_id"),
    ]
    result = SemanticFkJoinDefaultSelection(
        selected_relationship_id="r9",
        rationale="Invalid.",
    )
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
            return_value=group,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.get_llm_client",
            return_value=object(),
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.invoke_with_structured_output",
            return_value=result,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.set_semantic_fk_join_defaults"
        ) as set_default,
    ):
        semantic_fk.select_semantic_fk_join_defaults("database")

    set_default.assert_called_once_with(
        [
            ("z-column", "customer-attribute"),
            ("a-column", "customer-attribute"),
        ],
        {("a-column", "customer-attribute")},
    )


def test_missing_llm_uses_deterministic_default() -> None:
    group = [
        _join_group_row("z-column", "z_customer_id"),
        _join_group_row("a-column", "a_customer_id"),
    ]
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
            return_value=group,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.get_llm_client",
            side_effect=EnvironmentError("not configured"),
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.set_semantic_fk_join_defaults"
        ) as set_default,
    ):
        semantic_fk.select_semantic_fk_join_defaults("database")

    set_default.assert_called_once_with(
        [
            ("z-column", "customer-attribute"),
            ("a-column", "customer-attribute"),
        ],
        {("a-column", "customer-attribute")},
    )


def _pair_row(
    source: str, target: str, *, declared: bool = False, attribute: str | None = None
) -> dict:
    source_table, source_column = source.split(".")
    target_table, target_column = target.split(".")
    return {
        "source_table_id": f"{source_table}-table",
        "source_table_name": source_table,
        "source_table_description": None,
        "source_column_id": f"{source}-column",
        "source_column_name": source_column,
        "source_column_description": None,
        "target_attribute_id": attribute or f"{target}-attribute",
        "target_attribute_name": target,
        "target_table_id": f"{target_table}-table",
        "target_table_name": target_table,
        "target_table_description": None,
        "target_column_id": f"{target}-column",
        "target_column_name": target_column,
        "target_column_description": None,
        "use_in_join_paths": True,
        "is_declared_fk": declared,
    }


def test_declared_fk_wins_over_an_inferred_one_in_the_other_direction() -> None:
    rows = [
        _pair_row("cards.tcgplayerProductId", "foreign_data.id"),
        _pair_row("foreign_data.uuid", "cards.uuid", declared=True),
    ]
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
            return_value=rows,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.set_semantic_fk_join_defaults"
        ) as set_defaults,
        patch("auto_ontology.semantic.semantic_fk.get_llm_client") as get_llm_client,
    ):
        assert semantic_fk.select_semantic_fk_join_defaults("database") == 1

    get_llm_client.assert_not_called()
    set_defaults.assert_called_once_with(
        [
            ("cards.tcgplayerProductId-column", "foreign_data.id-attribute"),
            ("foreign_data.uuid-column", "cards.uuid-attribute"),
        ],
        {("foreign_data.uuid-column", "cards.uuid-attribute")},
    )


@pytest.mark.parametrize("raced_again", [False, True])
def test_stale_winner_retries_only_unchanged_table_pairs(raced_again: bool) -> None:
    first = _pair_row("orders.buyer", "customers.id")
    second = _pair_row("orders.sku", "products.id")
    with (
        patch.object(
            semantic_fk,
            "fetch_semantic_fk_join_groups",
            side_effect=[[first, second], [second]],
        ),
        patch.object(
            semantic_fk,
            "set_semantic_fk_join_defaults",
            side_effect=[False, not raced_again],
        ) as write,
    ):
        assert semantic_fk.select_semantic_fk_join_defaults("database") == int(
            not raced_again
        )
    assert write.call_count == 2
    key = ("orders.sku-column", "products.id-attribute")
    assert write.call_args.args == ([key], {key})


def test_second_conflict_does_not_cancel_an_independent_default() -> None:
    rows = [
        _pair_row("orders.buyer", "customers.id"),
        _pair_row("orders.sku", "products.id"),
        _pair_row("orders.site", "locations.id"),
    ]

    def persist(edges: list[tuple[str, str]], enabled: set[tuple[str, str]]) -> bool:
        return {key[0] for key in enabled} == {"orders.site-column"}

    with (
        patch.object(
            semantic_fk, "fetch_semantic_fk_join_groups", side_effect=[rows, rows[1:]]
        ),
        patch.object(
            semantic_fk, "set_semantic_fk_join_defaults", side_effect=persist
        ) as write,
    ):
        assert semantic_fk.select_semantic_fk_join_defaults("database") == 1
    # First batch, refreshed batch, then each independent half.
    assert write.call_count == 4


def test_retry_does_not_split_transitively_shared_choices() -> None:
    rows = [
        _pair_row("orders.code", "east.id", attribute="code"),
        _pair_row("orders.code", "west.id", attribute="code"),
        _pair_row("orders.ref", "west.id", attribute="ref"),
        _pair_row("orders.ref", "north.id", attribute="ref"),
    ]
    with (
        patch.object(
            semantic_fk, "fetch_semantic_fk_join_groups", side_effect=[rows, rows[1:]]
        ),
        patch.object(semantic_fk, "get_llm_client", side_effect=EnvironmentError),
        patch.object(
            semantic_fk, "set_semantic_fk_join_defaults", return_value=False
        ) as write,
    ):
        assert semantic_fk.select_semantic_fk_join_defaults("database") == 0
    write.assert_called_once()


def test_each_table_pair_gets_its_own_default() -> None:
    rows = [
        _pair_row("orders.customer_id", "customers.id"),
        _pair_row("orders.customer_email", "customers.email"),
        _pair_row("orders.product_id", "products.id"),
    ]
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
            return_value=rows,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.get_llm_client",
            side_effect=EnvironmentError("not configured"),
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.set_semantic_fk_join_defaults"
        ) as set_defaults,
    ):
        assert semantic_fk.select_semantic_fk_join_defaults("database") == 2

    _edges, enabled = set_defaults.call_args.args
    assert enabled == {
        ("orders.customer_email-column", "customers.email-attribute"),
        ("orders.product_id-column", "products.id-attribute"),
    }


def test_llm_chooses_only_among_declared_fks_when_several_are_declared() -> None:
    rows = [
        _pair_row("matches.home_team_id", "teams.id", declared=True, attribute="team"),
        _pair_row("matches.away_team_id", "teams.id", declared=True, attribute="team"),
        _pair_row("matches.winner_ref", "teams.id", attribute="team"),
    ]
    result = SemanticFkJoinDefaultSelection(
        selected_relationship_id="r1", rationale="Home team."
    )
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
            return_value=rows,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.get_llm_client",
            return_value=object(),
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.invoke_with_structured_output",
            return_value=result,
        ) as invoke,
        patch(
            "auto_ontology.semantic.semantic_fk.set_semantic_fk_join_defaults"
        ) as set_defaults,
    ):
        semantic_fk.select_semantic_fk_join_defaults("database")

    prompt = invoke.call_args.args[1][1].content
    assert "home_team_id" in prompt and "away_team_id" in prompt
    assert "winner_ref" not in prompt
    _edges, enabled = set_defaults.call_args.args
    assert enabled == {("matches.home_team_id-column", "team")}


def test_resolution_always_normalizes_join_defaults() -> None:
    with (
        patch(
            "auto_ontology.semantic.semantic_fk._resolve_semantic_fks",
            return_value=3,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.select_semantic_fk_join_defaults"
        ) as select_defaults,
    ):
        assert semantic_fk.resolve_semantic_fks("database") == 3

    select_defaults.assert_called_once_with("database")


def _run_inferred_resolution(
    *,
    join_ok: bool | None,
    prevented: bool = False,
    guard_ok: bool = True,
    resolve: Callable[..., str] | None = None,
    deferred: set[str] | None = None,
) -> tuple[int, MagicMock, MagicMock, MagicMock]:
    candidates = [{"id": "col-1", "name": "customer_ref", "table_name": "orders"}]
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.find_unlinked_fk_columns",
            return_value=candidates,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk._build_retriever",
            return_value=MagicMock(),
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_table_families",
            return_value={},
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.is_flag_enabled",
            side_effect=lambda key: not prevented,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk._resolve_connector",
            return_value=MagicMock(),
        ) as resolve_connector,
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_value_key_candidates",
            return_value=[],
        ),
        patch(
            "auto_ontology.semantic.semantic_fk._resolve_via_vdb",
            return_value="attr",
            side_effect=resolve,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk._join_returns_rows",
            return_value=join_ok,
        ) as join,
        patch(
            "auto_ontology.semantic.semantic_fk._passes_coincidence_guard",
            return_value=guard_ok,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.merge_semantic_fk", return_value=True
        ) as merge,
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
            return_value=[],
        ),
    ):
        created = semantic_fk.resolve_semantic_fks(
            "database", deferred_column_ids=deferred
        )
    return created, resolve_connector, join, merge


def test_inferred_fk_is_stored_when_the_join_returns_rows() -> None:
    created, _connector, join, merge = _run_inferred_resolution(join_ok=True)

    assert created == 1
    join.assert_called_once()
    merge.assert_called_once_with("col-1", "attr", None)


def test_inferred_fk_is_dropped_when_the_join_returns_nothing() -> None:
    created, _connector, _join, merge = _run_inferred_resolution(join_ok=False)

    assert created == 0
    merge.assert_not_called()


def test_inconclusive_inferred_key_defers_the_source_column() -> None:
    deferred: set[str] = set()
    created, _, _, merge = _run_inferred_resolution(join_ok=None, deferred=deferred)
    assert created == 0
    assert deferred == {"col-1"}
    merge.assert_not_called()


def test_inferred_fk_is_dropped_when_the_coincidence_guard_rejects_it() -> None:
    created, _connector, _join, merge = _run_inferred_resolution(
        join_ok=True, guard_ok=False
    )

    assert created == 0
    merge.assert_not_called()


def test_an_fk_that_was_already_checked_is_not_checked_again() -> None:
    created, _connector, join, merge = _run_inferred_resolution(
        join_ok=False,
        guard_ok=False,
        resolve=_tracing(edge_checked=True, join_verified=True),
    )

    assert created == 1
    join.assert_not_called()
    merge.assert_called_once()


def test_an_fk_whose_earlier_check_did_not_finish_defers_the_column() -> None:
    deferred: set[str] = set()
    created, _connector, join, merge = _run_inferred_resolution(
        join_ok=True, resolve=_tracing(edge_checked=True), deferred=deferred
    )

    assert created == 0
    assert deferred == {"col-1"}
    join.assert_not_called()
    merge.assert_not_called()


def test_prevented_db_queries_store_the_pick_without_validation() -> None:
    created, resolve_connector, join, merge = _run_inferred_resolution(
        join_ok=False, prevented=True
    )

    assert created == 1
    resolve_connector.assert_not_called()
    join.assert_not_called()
    merge.assert_called_once_with("col-1", "attr", None)


@pytest.mark.parametrize(
    ("name", "target"),
    [("customer_id", "customers-id"), ("parent_id", "orders-id")],
    ids=["other-table", "self-reference"],
)
def test_declared_fk_is_trusted_without_a_join(name: str, target: str) -> None:
    candidates = [
        {
            "id": "col-1",
            "name": name,
            "table_name": "orders",
            "table_id": "orders-table",
            "fk_target_col_id": target,
        }
    ]
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.find_unlinked_fk_columns",
            return_value=candidates,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.find_column_attribute_by_column_id",
            return_value="attr",
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.merge_semantic_fk", return_value=True
        ) as merge,
        patch("auto_ontology.semantic.semantic_fk._join_returns_rows") as join,
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
            return_value=[],
        ),
    ):
        assert semantic_fk.resolve_semantic_fks("database") == 1

    merge.assert_called_once_with(
        "col-1", "attr", SemanticFkEvidence(method="declared")
    )
    join.assert_not_called()


def test_declared_fk_onto_the_column_itself_is_rejected() -> None:
    candidates = [
        {
            "id": "col-1",
            "name": "id",
            "table_name": "orders",
            "table_id": "orders-table",
            "fk_target_col_id": "col-1",
        }
    ]
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.find_unlinked_fk_columns",
            return_value=candidates,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.merge_semantic_fk", return_value=True
        ) as merge,
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
            return_value=[],
        ),
    ):
        assert semantic_fk.resolve_semantic_fks("database") == 0

    merge.assert_not_called()


def test_declared_fk_into_a_not_useful_column_is_not_inferred_elsewhere() -> None:
    candidates = [
        {
            "id": "orders-customer-id",
            "name": "customer_id",
            "table_name": "orders",
            "table_id": "orders-table",
            "fk_target_col_id": "customers-id",
        }
    ]
    with (
        patch(
            "auto_ontology.semantic.semantic_fk.find_unlinked_fk_columns",
            return_value=candidates,
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.not_useful_column_ids",
            return_value={"customers-id"},
        ),
        patch(
            "auto_ontology.semantic.semantic_fk.find_column_attribute_by_column_id"
        ) as find_attr,
        patch("auto_ontology.semantic.semantic_fk._build_retriever") as retriever,
        patch("auto_ontology.semantic.semantic_fk.merge_semantic_fk") as merge,
        patch(
            "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
            return_value=[],
        ),
    ):
        assert semantic_fk.resolve_semantic_fks("database") == 0

    find_attr.assert_not_called()
    retriever.assert_not_called()
    merge.assert_not_called()


def test_build_retriever_reads_embed_settings_when_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Settings resolve per call, not at import (`python -m` loads `.env` after)."""
    monkeypatch.setattr(semantic_fk, "get_semantic_vdb", lambda: MagicMock())
    monkeypatch.setattr(
        semantic_fk,
        "get_embed_params",
        lambda: SimpleNamespace(
            model_name="m", embed_invoke_url="http://e", api_key=""
        ),
    )
    assert semantic_fk._build_retriever("db") is None

    monkeypatch.setattr(
        semantic_fk,
        "get_embed_params",
        lambda: SimpleNamespace(
            model_name="m", embed_invoke_url="http://e", api_key="k"
        ),
    )
    assert semantic_fk._build_retriever("db") is not None


# --------------------------------------------------------------------------
# Evidence recorded on each resolution path
# --------------------------------------------------------------------------


def _llm_answers(
    *selections: FkHitSelection,
) -> tuple[AbstractContextManager[Any], AbstractContextManager[Any]]:
    """Patch the model so successive picks return *selections* in order."""
    return (
        patch("auto_ontology.semantic.semantic_fk.get_llm_client"),
        patch(
            "auto_ontology.semantic.semantic_fk.invoke_with_structured_output",
            side_effect=list(selections),
        ),
    )


def test_unchecked_pick_records_llm_pick_with_distance_and_reason() -> None:
    trace = semantic_fk._Trace()
    client, invoke = _llm_answers(
        FkHitSelection(selected_id="picked", rationale="  name and type match ")
    )
    with client, invoke:
        selected = semantic_fk._resolve_via_vdb(
            _fk_column([100, 101]),
            _retriever(_hit("picked", "table-2", score=0.25)),
            "database",
            trace=trace,
        )

    assert selected == "picked"
    assert trace.evidence() == SemanticFkEvidence(
        method="llm_pick", vector_distance=0.25, rationale="name and type match"
    )


def test_confirmed_pick_records_containment_and_keeps_the_reason() -> None:
    keys = _keys([_key_row("picked", "table-2", [100, 101, 102])])
    trace = semantic_fk._Trace()
    client, invoke = _llm_answers(
        FkHitSelection(selected_id="picked", rationale="references the key")
    )
    with client, invoke:
        selected = semantic_fk._resolve_via_vdb(
            _fk_column([100, 102]),
            _retriever(_hit("picked", "table-2", score=0.4)),
            "database",
            keys,
            trace=trace,
        )

    assert selected == "picked"
    assert trace.evidence() == SemanticFkEvidence(
        method="value_confirmed",
        containment=1.0,
        vector_distance=0.4,
        rationale="references the key",
    )


def test_a_hit_confirmed_instead_of_the_pick_drops_the_pick_s_reason() -> None:
    keys = _keys(
        [
            _key_row("picked", "table-2", [900, 901]),
            _key_row("near", "table-4", [100, 101, 102]),
        ]
    )
    trace = semantic_fk._Trace()
    client, invoke = _llm_answers(
        FkHitSelection(selected_id="picked", rationale="argues for picked")
    )
    with (
        client,
        invoke,
        patch(
            "auto_ontology.semantic.semantic_fk._full_counts",
            return_value=semantic_fk._Counts(19, 20),
        ),
    ):
        selected = semantic_fk._resolve_via_vdb(
            _fk_column([100, 101]),
            _retriever(
                _hit("picked", "table-2", score=0.1),
                _hit("near", "table-4", score=0.3),
            ),
            "database",
            keys,
            trace=trace,
        )

    assert selected == "near"
    assert trace.evidence() == SemanticFkEvidence(
        method="value_confirmed", containment=0.95, vector_distance=0.3
    )


def test_a_pick_confirmed_over_the_full_columns_records_their_share() -> None:
    """The stored values are cut at the key's lowest 20, so the full count decides."""
    keys = _keys([_key_row("picked", "table-2", list(range(2, 42, 2)))])
    trace = semantic_fk._Trace()
    with patch(
        "auto_ontology.semantic.semantic_fk._full_counts",
        return_value=semantic_fk._Counts(47, 50),
    ):
        selected = semantic_fk._confirm_by_values(
            _fk_column([3, 4, 30], name="customer_id"),
            [3, 4, 30],
            [_hit("picked", "table-2", score=0.2)],
            "picked",
            keys,
            trace=trace,
        )

    assert selected == "picked"
    assert trace.method == "value_confirmed"
    assert trace.containment == pytest.approx(0.94)
    assert trace.vector_distance == 0.2


def test_a_pick_kept_by_the_chance_check_records_its_low_share() -> None:
    keys = _keys([_key_row("case-id", "table-2", list(range(2, 42, 2)))])
    trace = semantic_fk._Trace()
    with (
        patch(
            "auto_ontology.semantic.semantic_fk._full_counts",
            return_value=semantic_fk._Counts(30, 100),
        ),
        patch("auto_ontology.semantic.semantic_fk._beats_chance", return_value=True),
    ):
        selected = semantic_fk._confirm_by_values(
            _fk_column([3, 4, 30], name="case_id"),
            [3, 4, 30],
            [_hit("case-id", "table-2", score=0.2)],
            "case-id",
            keys,
            trace=trace,
        )

    assert selected == "case-id"
    assert trace.method == "value_confirmed"
    assert trace.containment == pytest.approx(0.3)


def test_value_only_match_records_its_share_and_its_own_reason() -> None:
    keys = _keys(
        [
            _key_row("vector-hit", "table-2", [900, 901]),
            _key_row("holder", "table-3", [1000, 1001, 1002, 1003]),
        ]
    )
    trace = semantic_fk._Trace()
    client, invoke = _llm_answers(
        FkHitSelection(selected_id="vector-hit", rationale="looks like it"),
        FkHitSelection(selected_id="holder", rationale="holds every value"),
    )
    with client, invoke:
        selected = semantic_fk._resolve_via_vdb(
            _fk_column([1000, 1003]),
            _retriever(_hit("vector-hit", "table-2", score=0.2)),
            "database",
            keys,
            trace=trace,
        )

    assert selected == "holder"
    assert trace.evidence() == SemanticFkEvidence(
        method="value_match", containment=1.0, rationale="holds every value"
    )


def test_an_ambiguous_column_confirming_the_pick_keeps_its_distance() -> None:
    keys = _keys([_key_row("comments-id", "table-2", list(range(1, 21)))])
    column = _fk_column([1, 2, 3, 5, 8], name="VoteTypeId")
    trace = semantic_fk._Trace()

    selected = semantic_fk._confirm_by_values(
        column,
        [1, 2, 3, 5, 8],
        [_hit("comments-id", "table-2", score=0.1)],
        "comments-id",
        keys,
        trace=trace,
    )

    assert selected == "comments-id"
    assert trace.vector_distance == 0.1


def test_an_empty_trace_has_no_evidence() -> None:
    assert semantic_fk._Trace().evidence() is None


def _tracing(**fields: Any) -> Callable[..., str]:
    def resolve(*_args: Any, trace: semantic_fk._Trace, **_kwargs: Any) -> str:
        for name, value in fields.items():
            setattr(trace, name, value)
        return "attr"

    return resolve


def test_an_unvalidated_fk_is_stored_with_the_evidence_its_resolution_traced() -> None:
    created, _connector, join, merge = _run_inferred_resolution(
        join_ok=False,
        prevented=True,
        resolve=_tracing(
            method="llm_pick", vector_distance=0.2, rationale="named after the key"
        ),
    )

    assert created == 1
    join.assert_not_called()
    merge.assert_called_once_with(
        "col-1",
        "attr",
        SemanticFkEvidence(
            method="llm_pick", vector_distance=0.2, rationale="named after the key"
        ),
    )


def test_an_inferred_fk_whose_join_returned_rows_records_it() -> None:
    created, _connector, _join, merge = _run_inferred_resolution(
        join_ok=True,
        resolve=_tracing(method="value_confirmed", containment=0.9),
    )

    assert created == 1
    merge.assert_called_once_with(
        "col-1",
        "attr",
        SemanticFkEvidence(
            method="value_confirmed", containment=0.9, join_verified=True
        ),
    )


def test_a_marker_phrase_echoed_from_the_sql_is_not_a_timeout() -> None:
    """A type mismatch that echoes the statement must still retry as text."""
    sql = 'SELECT 1 FROM a JOIN b ON a."the connection is closed" = b.id'
    exc = ValueError(f"operator does not exist: integer = text\nLINE 1: {sql}")

    assert semantic_fk._gave_up(exc, sql) is False
    assert semantic_fk._gave_up(exc) is True  # without the statement it misfires
    assert semantic_fk._gave_up(ValueError("the connection is closed"), "SELECT 1")


def test_a_column_named_like_a_timeout_does_not_give_up() -> None:
    """A type mismatch on ``customer_timeout_ms`` is the SQL, not the warehouse."""
    sql = 'SELECT DISTINCT "customer_timeout_ms" AS v FROM "orders"'
    mismatch = ValueError(
        "operator does not exist: integer = text\n"
        'LINE 1: ...SELECT DISTINCT "customer_timeout_ms" AS v FROM "ord...'
    )

    assert semantic_fk._gave_up(mismatch, sql) is False
    assert semantic_fk._gave_up(
        ValueError("canceling statement due to statement timeout"), sql
    )


def test_only_requested_keys_are_probed() -> None:
    from auto_ontology.semantic import visit_enter

    connector = MagicMock(dialect="postgres", database_name="lazy")
    connector.qualify.return_value = "public.target_table"
    connector.execute.return_value = pd.DataFrame({"id": [1]})
    with (
        patch.object(
            visit_enter, "_sampling_breaker", visit_enter._SamplingCircuitBreaker()
        ),
        patch.object(semantic_fk, "store_column_distinct_values") as store,
    ):
        keys = _keys(
            [_key_row(n, "t", None, column_name=n) for n in "abcdef"], connector
        )
        # Only f is requested at first. The five earlier names cost nothing.
        assert keys.values("f") == [1]
        assert connector.execute.call_count == 1
        for n in "abcde":
            assert keys.values(n) == [1]
        assert connector.execute.call_count == store.call_count == 6


def test_failed_key_write_is_retried_without_repeating_the_query() -> None:
    from auto_ontology.semantic import visit_enter

    connector = MagicMock(dialect="postgres", database_name="retry")
    connector.qualify.return_value = "public.target_table"
    connector.execute.return_value = pd.DataFrame({"id": [1]})
    keys = _keys([_key_row("attr", "t", None)], connector)
    with (
        patch.object(
            visit_enter, "_sampling_breaker", visit_enter._SamplingCircuitBreaker()
        ),
        patch.object(
            semantic_fk,
            "store_column_distinct_values",
            side_effect=[RuntimeError("write failed"), None],
        ) as store,
    ):
        with pytest.raises(RuntimeError, match="write failed"):
            keys.values("attr")
        assert keys.stored() == []
        assert keys.values("attr") == keys.values("attr") == [1]
        assert keys.stored()[0][1] == [1]
        assert store.call_count == 2
        connector.execute.assert_called_once()


def test_concurrent_key_lookups_share_the_read_and_write() -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from auto_ontology.semantic import visit_enter

    connector = MagicMock(dialect="postgres", database_name="lazy")
    connector.qualify.return_value = "public.target_table"
    connector.execute.return_value = pd.DataFrame({"id": [1]})
    keys = _keys([_key_row("attr", "t", None)], connector)
    both_missed = Barrier(2)

    def synchronized_probe(*args: Any) -> list[Any] | None:
        both_missed.wait(timeout=5)
        return visit_enter.probe_ascending_distinct_values(*args)

    with (
        patch.object(
            visit_enter, "_sampling_breaker", visit_enter._SamplingCircuitBreaker()
        ),
        patch.object(
            semantic_fk, "probe_ascending_distinct_values", synchronized_probe
        ),
        patch.object(semantic_fk, "store_column_distinct_values") as store,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        assert list(pool.map(keys.values, ["attr", "attr"])) == [[1], [1]]
    connector.execute.assert_called_once()
    store.assert_called_once_with("t", {"id": [1]})


def test_unqualified_candidate_does_not_break_other_key_probes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from auto_ontology.semantic import visit_enter

    def qualify(schema: str | None, table: str) -> str:
        if not schema:
            raise ValueError("schema required")
        return f"{schema}.{table}"

    connector = MagicMock(dialect="trino", database_name="lazy")
    connector.qualify.side_effect = qualify
    connector.execute.return_value = pd.DataFrame({"id": [1]})
    missing = _key_row("bad", "one", None, table_name="missing")
    missing["schema_name"] = None
    breaker = visit_enter._SamplingCircuitBreaker()
    with (
        patch.object(visit_enter, "_sampling_breaker", breaker),
        patch.object(semantic_fk, "store_column_distinct_values"),
    ):
        keys = _keys([missing, _key_row("ok", "two", None)], connector)
        assert keys.values("bad") is None
        assert keys.values("ok") == [1]
        connector.execute.assert_called_once()
        breaker.report_probes("lazy")
        assert "missing.id" in caplog.text and "schema required" in caplog.text


@pytest.fixture
def fk_run() -> Iterator[Any]:
    """A run of its own: a fresh breaker, and no catalog behind the key index."""
    from auto_ontology.semantic import visit_enter

    breaker = visit_enter._SamplingCircuitBreaker()
    with (
        patch.object(visit_enter, "_sampling_breaker", breaker),
        patch.object(semantic_fk, "store_column_distinct_values") as store,
    ):
        yield SimpleNamespace(breaker=breaker, store=store)


def _warehouse(*, probe: Any, counts: tuple[int, int] | Exception) -> MagicMock:
    """Answers the key probe with *probe* and the containment count with *counts*."""

    def execute(sql: str, **_: Any) -> pd.DataFrame:
        answer = probe if sql.startswith("SELECT DISTINCT") else counts
        if isinstance(answer, Exception):
            raise answer
        if answer is probe:
            return pd.DataFrame({"id": probe})
        return pd.DataFrame([{"total": counts[0], "matched": counts[1]}])

    connector = MagicMock(dialect="postgres", database_name="shop")
    connector.qualify.side_effect = lambda schema, table: f"{schema}.{table}"
    connector.execute.side_effect = execute
    return connector


def test_fk_checks_stop_when_their_time_budget_is_spent(
    fk_run: Any, caplog: pytest.LogCaptureFixture
) -> None:
    from auto_ontology.semantic import visit_enter

    connector = _warehouse(probe=[1], counts=(10, 10))
    keys = _keys([_key_row("attr", "t", [1])], connector)
    clock = iter(range(0, 10_000_000, 1000))  # each check takes 2,000 s
    with (
        patch.object(visit_enter, "_MAX_FK_CHECK_SECONDS", 3600),
        patch.object(visit_enter.time, "monotonic", lambda: next(clock)),
    ):
        answers = [
            semantic_fk._full_counts(keys, _fk_column([1]), "attr") for _ in range(10)
        ]
        assert not semantic_fk._join_returns_rows(keys, _fk_column([1]), "attr")
        # The probes have a budget of their own, which the checks left alone.
        assert visit_enter.probe_ascending_distinct_values(
            connector, "public", "other", "id"
        ) == [1]

    assert [answer is not None for answer in answers] == [True] * 2 + [False] * 8
    assert connector.execute.call_count == 3  # two counts and the probe
    fk_run.breaker.report_probes("shop")
    assert (
        "FK containment check on public.orders.customer_ref -> public.target_table.id"
        in (caplog.text)
    )
    assert "FK join" in caplog.text and "FK check time budget exhausted" in caplog.text
    fk_run.breaker.reset("shop")
    assert semantic_fk._full_counts(keys, _fk_column([1]), "attr") is not None


def test_a_refused_range_check_leaves_the_edge_to_the_next_run(fk_run: Any) -> None:
    from auto_ontology.semantic import visit_enter

    connector = _warehouse(probe=[1], counts=(1, 1))
    keys = _keys([_key_row("attr", "t", [1], table_name="comments")], connector)
    fk_run.breaker._fk_check_seconds["shop"] = visit_enter._MAX_FK_CHECK_SECONDS
    with patch.object(semantic_fk, "_judge_by_meaning") as judge:
        col = _fk_column([1], name="type")
        assert semantic_fk._passes_coincidence_guard(keys, col, "attr") is False
    judge.assert_not_called()
    connector.execute.assert_not_called()
    assert visit_enter.deferred_fk_column_ids("shop") == {"source-column"}


def test_a_column_the_budget_refused_is_left_to_the_next_run(fk_run: Any) -> None:
    from auto_ontology.semantic import visit_enter

    timing_out = _warehouse(probe=[1], counts=TimeoutError("cancelled"))
    keys = _keys([_key_row("attr", "t", [1])], timing_out)
    assert semantic_fk._full_counts(keys, _fk_column([1]), "attr") is None
    assert visit_enter.deferred_fk_column_ids("Shop") == frozenset()  # it was tried

    fk_run.breaker._fk_check_seconds["shop"] = visit_enter._MAX_FK_CHECK_SECONDS
    assert not semantic_fk._join_returns_rows(keys, _fk_column([1]), "attr")
    assert visit_enter.deferred_fk_column_ids("Shop") == {"source-column"}
    fk_run.breaker.reset("shop")
    assert visit_enter.deferred_fk_column_ids("shop") == frozenset()


def _resolve_orders(
    connector: MagicMock, key_values: list | None = [1]
) -> tuple[int, set[str], MagicMock]:
    """Resolve one FK whose key was picked already, with the real join checks."""
    keys = _keys([_key_row("attr", "t", key_values)], connector)
    deferred: set[str] = set()
    with (
        patch.object(
            semantic_fk,
            "find_unlinked_fk_columns",
            return_value=[_fk_column([1])],
        ),
        patch.object(semantic_fk, "_build_retriever", return_value=MagicMock()),
        patch.object(semantic_fk, "fetch_table_families", return_value=[]),
        patch.object(semantic_fk, "is_flag_enabled", return_value=True),
        patch.object(semantic_fk, "_resolve_connector", return_value=connector),
        patch.object(semantic_fk, "_KeyIndex", return_value=keys),
        patch.object(semantic_fk, "_resolve_via_vdb", return_value="attr"),
        patch.object(semantic_fk, "_passes_coincidence_guard", return_value=True),
        patch.object(semantic_fk, "merge_semantic_fk", return_value=True) as merge,
        patch.object(semantic_fk, "select_semantic_fk_join_defaults"),
    ):
        created = semantic_fk.resolve_semantic_fks("Shop", deferred_column_ids=deferred)
    return created, deferred, merge


_JOIN_ANSWERS = {
    "AS hit": pd.DataFrame({"hit": [1]}),
    "AS duplicate_key": pd.DataFrame(),
    "AS joined_rows": pd.DataFrame([[1, 1, 1]]),
}


def _join_warehouse(**replaced: Any) -> MagicMock:
    """Passes every join check, except those *replaced* by query marker."""
    connector = _warehouse(probe=[1], counts=(1, 1))
    answers = {**_JOIN_ANSWERS, **replaced}

    def execute(sql: str, **_: Any) -> pd.DataFrame:
        answer = next(a for marker, a in answers.items() if marker in sql)
        if isinstance(answer, Exception):
            raise answer
        return answer

    connector.execute.side_effect = execute
    return connector


_OUT_OF_MEMORY = RuntimeError("Code: 241. Exception: (MEMORY_LIMIT_EXCEEDED)")


@pytest.mark.parametrize(
    ("answer", "waits"),
    [
        (TimeoutError("cancelled"), True),
        (_OUT_OF_MEMORY, True),
        (RuntimeError("cannot compare the two types"), False),
        (pd.DataFrame(), False),
    ],
)
def test_only_a_join_the_warehouse_gave_up_on_leaves_the_column_waiting(
    fk_run: Any, answer: Any, waits: bool
) -> None:
    created, deferred, merge = _resolve_orders(_join_warehouse(**{"AS hit": answer}))

    assert created == 0
    merge.assert_not_called()
    assert deferred == ({"source-column"} if waits else set())


@pytest.mark.parametrize(
    ("marker", "summary"),
    [
        (
            "AS duplicate_key",
            "FK key uniqueness check on "
            "public.orders.customer_ref -> public.target_table.id",
        ),
        (
            "AS joined_rows",
            "FK join check on public.orders.customer_ref -> public.target_table.id",
        ),
    ],
)
def test_the_key_and_fanout_checks_are_in_the_compile_summary(
    fk_run: Any, caplog: pytest.LogCaptureFixture, marker: str, summary: str
) -> None:
    connector = _join_warehouse(**{marker: TimeoutError("cancelled")})
    created, deferred, merge = _resolve_orders(connector)

    assert created == 0 and deferred == {"source-column"}
    merge.assert_not_called()
    fk_run.breaker.report_probes("shop")
    assert summary in caplog.text


@pytest.mark.parametrize("allowed", [1, 2])
def test_the_key_and_fanout_checks_count_toward_the_fk_budget(
    fk_run: Any, allowed: int
) -> None:
    from auto_ontology.semantic import visit_enter

    connector = _join_warehouse()
    clock = iter(range(0, 1_000_000, 1000))  # each check takes 2,000 s
    with (
        patch.object(visit_enter, "_MAX_FK_CHECK_SECONDS", 2000 * allowed),
        patch.object(visit_enter.time, "monotonic", lambda: next(clock)),
    ):
        created, deferred, merge = _resolve_orders(connector)

    assert connector.execute.call_count == allowed
    assert created == 0 and deferred == {"source-column"}
    merge.assert_not_called()


@pytest.mark.parametrize("failing", ["pii_tagged_column_ids", "_store_key_values"])
def test_a_catalog_error_while_reading_the_key_leaves_the_column_waiting(
    fk_run: Any, failing: str
) -> None:
    """The warehouse is healthy, so the column would be linked if it could be read."""
    connector = _join_warehouse(**{"SELECT DISTINCT": pd.DataFrame({"id": [1]})})
    lookups = iter([set()])  # the run's own lookup works, the live one does not

    def failing_lookup(_ids: list[str]) -> set[str]:
        for found in lookups:
            return found
        raise RuntimeError("catalog unavailable")

    broken = (
        failing_lookup
        if failing == "pii_tagged_column_ids"
        else MagicMock(side_effect=RuntimeError("catalog unavailable"))
    )
    with (
        patch.object(semantic_fk, "pii_tagged_column_ids", return_value=set()),
        patch.object(semantic_fk, failing, broken),
    ):
        created, deferred, merge = _resolve_orders(connector, key_values=None)

    assert created == 0 and deferred == {"source-column"}
    merge.assert_not_called()


def test_skipped_checks_of_namesakes_in_two_schemas_are_both_counted(
    fk_run: Any,
) -> None:
    connector = _warehouse(probe=[1], counts=(1, 1))
    target = _key_row("attr", "t", [1])
    for schema in ("eu", "us"):
        semantic_fk._record_fk_failure(
            connector,
            "FK join",
            {**_fk_column([1]), "schema_name": schema},
            {**target, "schema_name": schema},
            TimeoutError("cancelled"),
        )

    assert {skip[1] for skip in fk_run.breaker._probe_skips["shop"]} == {
        "eu.orders",
        "us.orders",
    }


def test_a_join_out_of_memory_is_not_repeated_as_text(fk_run: Any) -> None:
    connector = _join_warehouse(**{"AS hit": _OUT_OF_MEMORY})
    _resolve_orders(connector)
    assert connector.execute.call_count == 1


def test_a_count_out_of_memory_is_retried_over_fewer_values(fk_run: Any) -> None:
    connector = _warehouse(probe=[1], counts=(10, 10))
    answer = connector.execute.side_effect
    failures = iter([_OUT_OF_MEMORY])

    def execute(sql: str, **kwargs: Any) -> pd.DataFrame:
        for failure in failures:
            raise failure
        return answer(sql, **kwargs)

    connector.execute.side_effect = execute
    keys = _keys([_key_row("attr", "t", [1])], connector)

    assert semantic_fk._full_counts(keys, _fk_column([1]), "attr") is not None
    first, second = (call.args[0] for call in connector.execute.call_args_list)
    assert "LIMIT" not in first and "LIMIT" in second


def test_a_linked_column_no_longer_waits(fk_run: Any) -> None:
    from auto_ontology.semantic import visit_enter

    connector = _join_warehouse()
    visit_enter.defer_fk_column(connector, "source-column")  # an earlier check

    created, deferred, _ = _resolve_orders(connector)

    assert created == 1 and deferred == set()


def test_a_capped_retry_the_budget_refuses_leaves_the_column_waiting(
    fk_run: Any,
) -> None:
    from auto_ontology.semantic import visit_enter

    connector = _warehouse(probe=[1], counts=TimeoutError("cancelled"))
    keys = _keys([_key_row("attr", "t", [1])], connector)
    limit = visit_enter._MAX_FK_CHECK_SECONDS
    clock = iter([0, limit])  # the full count alone spends the budget
    with patch.object(visit_enter.time, "monotonic", lambda: next(clock, limit)):
        assert semantic_fk._full_counts(keys, _fk_column([1]), "attr") is None

    assert connector.execute.call_count == 1
    assert visit_enter.deferred_fk_column_ids("shop") == {"source-column"}
    visit_enter.settle_fk_column(connector, "source-column")
    assert visit_enter.deferred_fk_column_ids("shop") == frozenset()


def test_values_of_a_key_tagged_pii_meanwhile_are_dropped(
    fk_run: Any, may_write: MagicMock
) -> None:
    may_write.return_value.__enter__.return_value = False
    connector = _warehouse(probe=[888], counts=(1, 1))
    keys = _keys([_key_row("attr", "t", None)], connector)

    assert keys.values("attr") is None
    assert keys.stored() == []
    # Nor does the run's shared probe result keep them.
    (probe,) = fk_run.breaker._probes["shop"].values()
    assert probe.result() is None
    may_write.assert_called_once_with("attr-column")
    fk_run.store.assert_not_called()


def test_a_key_tagged_pii_during_the_run_is_not_read(fk_run: Any) -> None:
    connector = _warehouse(probe=[888], counts=(1, 1))
    keys = _keys([_key_row("attr", "t", None)], connector)

    with patch.object(semantic_fk, "pii_tagged_column_ids", side_effect=set):
        assert keys.values("attr") is None

    connector.execute.assert_not_called()
    fk_run.store.assert_not_called()
    assert keys.stored() == []


def test_a_failed_uniqueness_scan_names_every_source_it_left_waiting(
    fk_run: Any,
) -> None:
    """The third source finds the attempts spent, and is not linked either."""
    connector = _join_warehouse(**{"AS duplicate_key": TimeoutError("cancelled")})
    keys = _keys([_key_row("attr", "t", [1])], connector)
    for schema in ("eu", "us", "apac"):
        source = {**_fk_column([1]), "schema_name": schema}
        assert semantic_fk._join_returns_rows(keys, source, "attr") is None

    assert {skip[:2] for skip in fk_run.breaker._probe_skips["shop"]} == {
        ("FK key uniqueness", "eu.orders"),
        ("FK key uniqueness", "us.orders"),
        ("FK key uniqueness", "apac.orders"),
    }
    scans = [c for c in connector.execute.call_args_list if "duplicate_key" in c[0][0]]
    assert len(scans) == semantic_fk._TARGET_UNIQUENESS_ATTEMPTS


@pytest.mark.parametrize("pick", ["attr", None])
@pytest.mark.parametrize(
    ("counts", "waits"),
    [
        (TimeoutError("cancelled"), True),
        (_OUT_OF_MEMORY, True),
        ((10, 0), False),
        (RuntimeError("cannot compare the two types"), False),
    ],
)
def test_only_a_count_that_did_not_finish_leaves_the_column_waiting(
    fk_run: Any, counts: Any, waits: bool, pick: str | None
) -> None:
    """The key's stored values end below the FK's, so the full columns decide."""
    connector = _warehouse(probe=[1], counts=counts)
    lowest = list(range(semantic_fk.KEY_DISTINCT_VALUES_LIMIT))
    keys = _keys([_key_row("attr", "t", lowest)], connector)
    source = _fk_column([5000, 7001, 9002])
    deferred: set[str] = set()
    with (
        patch.object(semantic_fk, "find_unlinked_fk_columns", return_value=[source]),
        patch.object(
            semantic_fk, "_build_retriever", return_value=_retriever(_hit("attr", "t"))
        ),
        patch.object(semantic_fk, "fetch_table_families", return_value=[]),
        patch.object(semantic_fk, "is_flag_enabled", return_value=True),
        patch.object(semantic_fk, "_resolve_connector", return_value=connector),
        patch.object(semantic_fk, "_KeyIndex", return_value=keys),
        patch.object(semantic_fk, "_llm_pick_hit", return_value=pick),
        patch.object(semantic_fk, "merge_semantic_fk") as merge,
        patch.object(semantic_fk, "select_semantic_fk_join_defaults"),
    ):
        semantic_fk.resolve_semantic_fks("Shop", deferred_column_ids=deferred)

    connector.execute.assert_called()
    merge.assert_not_called()
    assert deferred == ({"source-column"} if waits else set())


def test_a_pick_without_a_finished_chance_comparison_is_undecided() -> None:
    keys, connector = _seller_keys(_SELLERS[:40])
    full = connector.execute.side_effect

    def execute(sql: str) -> pd.DataFrame:
        if '"products"' in sql:
            raise TimeoutError("statement timeout")
        return full(sql)

    connector.execute.side_effect = execute
    trace = semantic_fk._Trace()

    assert _seller_pick(keys, trace=trace) is None
    assert trace.unchecked


def test_a_read_that_finishes_after_the_key_is_tagged_pii_is_dropped(
    fk_run: Any,
) -> None:
    """A second caller sees the tag while the first caller's read is running."""
    connector = _warehouse(probe=[888], counts=(1, 1))
    keys = _keys([_key_row("attr", "t", None)], connector)
    answer = connector.execute.side_effect

    def execute(sql: str, **kwargs: Any) -> pd.DataFrame:
        with patch.object(
            semantic_fk, "pii_tagged_column_ids", return_value={"attr-column"}
        ):
            assert keys.values("attr") is None
        return answer(sql, **kwargs)

    connector.execute.side_effect = execute
    with patch.object(semantic_fk, "pii_tagged_column_ids", return_value=set()):
        assert keys.values("attr") is None

    (probe,) = fk_run.breaker._probes["shop"].values()
    assert probe.result() is None
    fk_run.store.assert_not_called()
