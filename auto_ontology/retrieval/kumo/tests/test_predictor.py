# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import pandas as pd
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


class _Spend:
    def check_deadline(self, _stage: str) -> None:
        pass


class _Connector:
    def __init__(self, database_name: str) -> None:
        self.database_name = database_name
        self.statements: list[str] = []

    def execute(self, sql: str) -> pd.DataFrame:
        self.statements.append(sql)
        return pd.DataFrame({"id": [1]})


def test_a_table_whose_database_has_no_connector_is_refused() -> None:
    other = _Connector("sales")
    table = {"name": "orders", "schema_name": "public", "database_name": "gone"}

    with pytest.raises(TableUnavailable):
        _load_relevant_frames([other], [table], _Spend())
    assert other.statements == []
