# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import pandas as pd

from auto_ontology.retrieval.kumo.predictor import (
    _clear_inconsistent_entity_times,
    _drop_catalog_text_columns,
)


@dataclass
class _Column:
    name: str
    stype: str


class _Table:
    def __init__(
        self,
        columns: list[_Column],
        *,
        primary_key: str,
        time_column: str | None = None,
    ) -> None:
        self.columns = columns
        self.primary_key = self._column(primary_key)
        self.time_column = self._column(time_column) if time_column else None
        self.end_time_column = None

    def _column(self, name: str) -> _Column:
        return next(column for column in self.columns if column.name == name)

    @property
    def primary_key_columns(self) -> list[_Column]:
        return [self.primary_key]

    def remove_column(self, name: str) -> None:
        self.columns = [column for column in self.columns if column.name != name]


@dataclass(frozen=True)
class _Edge:
    src_table: str
    fkey: str
    dst_table: str


class _Graph:
    def __init__(self) -> None:
        self.tables = {
            "rental": _Table(
                [
                    _Column("rental_id", "ID"),
                    _Column("rental_date", "timestamp"),
                    _Column("customer_id", "ID"),
                    _Column("note", "text"),
                ],
                primary_key="rental_id",
                time_column="rental_date",
            ),
            "customer": _Table(
                [
                    _Column("customer_id", "ID"),
                    _Column("create_date", "timestamp"),
                    _Column("first_name", "text"),
                ],
                primary_key="customer_id",
                time_column="create_date",
            ),
        }
        self.edges = [_Edge("rental", "customer_id", "customer")]

    def __getitem__(self, name: str) -> _Table:
        return self.tables[name]


def test_inferred_entity_time_is_cleared_when_related_events_predate_it() -> None:
    graph = _Graph()
    frames = {
        "rental": pd.DataFrame({"rental_date": ["2005-05-24", "2005-08-16"]}),
        "customer": pd.DataFrame({"create_date": ["2006-02-14"]}),
    }

    assert _clear_inconsistent_entity_times(graph, frames) == 1
    assert graph["customer"].time_column is None
    assert graph["rental"].time_column.name == "rental_date"


def test_consistent_entity_time_is_retained() -> None:
    graph = _Graph()
    frames = {
        "rental": pd.DataFrame({"rental_date": ["2005-05-24"]}),
        "customer": pd.DataFrame({"create_date": ["2005-01-01"]}),
    }

    assert _clear_inconsistent_entity_times(graph, frames) == 0
    assert graph["customer"].time_column.name == "create_date"


def test_catalog_compat_drops_only_unprotected_text_features() -> None:
    graph = _Graph()

    assert _drop_catalog_text_columns(graph) == 2
    assert [column.name for column in graph["rental"].columns] == [
        "rental_id",
        "rental_date",
        "customer_id",
    ]
    assert [column.name for column in graph["customer"].columns] == [
        "customer_id",
        "create_date",
    ]
