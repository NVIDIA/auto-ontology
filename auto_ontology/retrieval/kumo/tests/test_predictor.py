# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from auto_ontology.retrieval.kumo.predictor import (
    TableUnavailable,
    _deduplicate_inferred_links,
    _load_relevant_frames,
)


@dataclass(frozen=True)
class _Column:
    name: str


@dataclass(frozen=True)
class _Table:
    primary_key: _Column


@dataclass(frozen=True)
class _Edge:
    src_table: str
    fkey: str
    dst_table: str


class _Graph:
    def __init__(self) -> None:
        self.edges = [
            _Edge("JOB_OUTCOMES", "restart_of_job_id", "JOBS"),
            _Edge("JOB_OUTCOMES", "job_id", "JOBS"),
            _Edge("JOBS", "project_id", "PROJECTS"),
        ]
        self.tables = {
            "JOBS": _Table(_Column("job_id")),
            "PROJECTS": _Table(_Column("project_id")),
        }

    def __getitem__(self, table: str) -> _Table:
        return self.tables[table]

    def unlink(self, src_table: str, fkey: str, dst_table: str) -> None:
        self.edges.remove(_Edge(src_table, fkey, dst_table))


def test_deduplicate_inferred_links_prefers_destination_primary_key_name() -> None:
    graph = _Graph()

    assert _deduplicate_inferred_links(graph) == 1
    assert graph.edges == [
        _Edge("JOB_OUTCOMES", "job_id", "JOBS"),
        _Edge("JOBS", "project_id", "PROJECTS"),
    ]


def test_table_from_a_database_without_a_live_connector_is_refused() -> None:
    """Never read a table through another database's connector.

    The row belongs to a rejected database; the survivor has a
    same-named table. Falling back to the first connector would read
    the survivor's rows under the rejected row's identity.
    """
    executed: list[str] = []
    survivor = SimpleNamespace(
        database_name="shop",
        execute=lambda sql: executed.append(sql),
    )
    spend = SimpleNamespace(check_deadline=lambda _label: None)

    with pytest.raises(TableUnavailable, match="no live connector"):
        _load_relevant_frames(
            [survivor],
            [
                {
                    "name": "orders",
                    "schema_name": "public",
                    "database_name": "warehouse",
                }
            ],
            spend,  # type: ignore[arg-type]
        )
    assert executed == []
