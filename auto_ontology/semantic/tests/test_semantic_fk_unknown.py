# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic regressions for inconclusive same-name key checks."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from auto_ontology.semantic import semantic_fk
from auto_ontology.semantic.tests.test_semantic_fk import _zone_key, _zone_source


@pytest.mark.parametrize("initial", [None, False, True])
def test_same_name_join_deferral_and_retry(initial: bool | None) -> None:
    keys = MagicMock()
    keys.targets.return_value = [_zone_key("zones", "ZoneName", "attr")]
    with (
        patch.object(semantic_fk, "_resolve_semantic_fks", return_value=0),
        patch.object(semantic_fk, "is_flag_enabled", return_value=True),
        patch.object(semantic_fk, "_resolve_connector", return_value=MagicMock()),
        patch.object(semantic_fk, "_KeyIndex", return_value=keys),
        patch.object(semantic_fk, "fetch_table_families", return_value=[]),
        patch.object(
            semantic_fk,
            "find_named_columns_without_semantic_fk",
            return_value=[_zone_source("sessions")],
        ),
        patch.object(
            semantic_fk,
            "_full_counts",
            return_value=SimpleNamespace(matched=2, total=2),
        ),
        patch.object(semantic_fk, "_join_returns_rows", side_effect=[initial, True]),
        patch.object(semantic_fk, "_judge_by_meaning", return_value=(True, "zones")),
        patch.object(semantic_fk, "merge_semantic_fk", return_value=True) as merge,
        patch.object(semantic_fk, "select_semantic_fk_join_defaults"),
    ):
        deferred: set[str] = set()
        assert semantic_fk.resolve_semantic_fks(
            "database", deferred_column_ids=deferred
        ) == int(initial is True)
        assert deferred == ({"sessions.ZoneName"} if initial is None else set())
        assert merge.call_count == int(initial is True)
        # A fresh compile retries the unconsumed column after the transient failure.
        retry_deferred: set[str] = set()
        assert (
            semantic_fk.resolve_semantic_fks(
                "database", deferred_column_ids=retry_deferred
            )
            == 1
        )
        assert retry_deferred == set()
        assert merge.call_count == int(initial is True) + 1


@pytest.mark.parametrize(
    ("reverse", "expected"), [(None, None), (True, None), (False, "attr")]
)
def test_master_key_requires_confirmed_reverse_noncontainment(
    reverse: bool | None,
    expected: str | None,
) -> None:
    rows = [
        _zone_key("zones", "ZoneName", "attr"),
        _zone_key("stats", "ZoneName", "stats-attr"),
    ]

    def counts(_keys: object, source: dict, target: str, **_kw: object) -> object:
        if source["table_name"] == "stats":
            return SimpleNamespace(matched=2, total=2)
        if reverse is None:
            return None
        return SimpleNamespace(matched=3 if reverse else 2, total=3)

    with patch.object(semantic_fk, "_full_counts", side_effect=counts):
        master = semantic_fk._master_key(MagicMock(), rows)
    assert (master["attribute_id"] if master else None) == expected


@pytest.mark.parametrize("excluded", [{"zones", "stats"}, {"stats"}])
def test_unavailable_election_requires_a_possible_target(excluded: set[str]) -> None:
    keys = MagicMock()
    keys.targets.return_value = [
        _zone_key(t, "ZoneName", t) for t in ("zones", "stats")
    ]
    sources = [_zone_source(t) for t in ("zones", "sessions")]
    deferred: set[str] = set()
    with (
        patch.object(semantic_fk, "fetch_table_families", return_value=[]),
        patch.object(
            semantic_fk,
            "find_named_columns_without_semantic_fk",
            side_effect=lambda _, names: [c for c in sources if c["name"] in names],
        ),
        patch.object(
            semantic_fk, "execute_capped", side_effect=TimeoutError("warehouse")
        ),
    ):
        assert (
            semantic_fk.link_same_named_text_keys(
                "db",
                keys,
                excluded_table_ids=frozenset(excluded),
                deferred_column_ids=deferred,
            )
            == 0
        )
    assert deferred == (set() if "zones" in excluded else {"sessions.ZoneName"})


@pytest.mark.parametrize("outcome", ["timeout", "tie", "empty"])
def test_target_election_defers_only_unavailable_names(outcome: str) -> None:
    import pandas as pd

    keys = MagicMock()
    keys.targets.return_value = [
        _zone_key("zones", "ZoneName", "attr"),
        _zone_key("stats", "ZoneName", "stats-attr"),
    ]
    sources = [_zone_source(name) for name in ("hosts", "sessions", "excluded")]
    healthy = False

    def counts(_connector: object, sql: str) -> pd.DataFrame:
        if not healthy and outcome == "timeout":
            raise TimeoutError("warehouse")
        if not healthy and outcome == "empty":
            return pd.DataFrame([[0, 0]])
        return pd.DataFrame([[3, 2 if healthy and sql == "zones" else 3]])

    with (
        patch.object(semantic_fk, "fetch_table_families", return_value=[]),
        patch.object(
            semantic_fk,
            "find_named_columns_without_semantic_fk",
            side_effect=lambda _db, names: [c for c in sources if c["name"] in names],
        ),
        patch.object(
            semantic_fk,
            "_containment_sql",
            side_effect=lambda _db, col, *args, **kwargs: col["table_name"],
        ),
        patch.object(semantic_fk, "execute_capped", side_effect=counts),
        patch.object(semantic_fk, "_join_returns_rows", return_value=True),
        patch.object(semantic_fk, "_judge_by_meaning", return_value=(True, "zones")),
        patch.object(semantic_fk, "merge_semantic_fk", return_value=True) as merge,
    ):
        deferred: set[str] = set()
        assert (
            semantic_fk.link_same_named_text_keys(
                "db",
                keys,
                excluded_table_ids=frozenset({"excluded"}),
                deferred_column_ids=deferred,
            )
            == 0
        )
        merge.assert_not_called()
        assert deferred == (
            {"hosts.ZoneName", "sessions.ZoneName"} if outcome == "timeout" else set()
        )
        healthy = True
        assert (
            semantic_fk.link_same_named_text_keys(
                "db",
                keys,
                excluded_table_ids=frozenset({"excluded"}),
                deferred_column_ids=set(),
            )
            == 2
        )
        assert [call.args[1] for call in merge.call_args_list] == ["attr", "attr"]


@pytest.mark.parametrize("outcome", ["timeout", "empty", "mismatch"])
def test_only_unavailable_containment_defers_a_same_name_key(outcome: str) -> None:
    import pandas as pd

    keys = MagicMock()
    keys.targets.return_value = [_zone_key("zones", "ZoneName", "attr")]
    first = {
        "timeout": TimeoutError("warehouse"),
        "empty": pd.DataFrame([[0, 0]]),
        "mismatch": pd.DataFrame([[2, 1]]),
    }[outcome]
    with (
        patch.object(semantic_fk, "fetch_table_families", return_value=[]),
        patch.object(
            semantic_fk,
            "find_named_columns_without_semantic_fk",
            return_value=[_zone_source("sessions")],
        ),
        patch.object(semantic_fk, "_containment_sql", return_value="SELECT 1"),
        patch.object(
            semantic_fk, "execute_capped", side_effect=[first, pd.DataFrame([[2, 2]])]
        ),
        patch.object(semantic_fk, "_join_returns_rows", return_value=True),
        patch.object(semantic_fk, "_judge_by_meaning", return_value=(True, "zones")),
        patch.object(semantic_fk, "merge_semantic_fk", return_value=True) as merge,
    ):
        deferred: set[str] = set()
        assert (
            semantic_fk.link_same_named_text_keys(
                "db", keys, deferred_column_ids=deferred
            )
            == 0
        )
        merge.assert_not_called()
        assert deferred == ({"sessions.ZoneName"} if outcome == "timeout" else set())
        assert (
            semantic_fk.link_same_named_text_keys("db", keys, deferred_column_ids=set())
            == 1
        )
        merge.assert_called_once()
