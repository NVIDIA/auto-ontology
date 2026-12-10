# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
import time

import pandas as pd
import pytest

from auto_ontology.retrieval.interactive import sql_postprocess


class _Connector:
    dialect = "postgres"
    database_name = "alien"

    def __init__(self, columns: pd.DataFrame, release: threading.Event | None = None):
        self._columns = columns
        self._release = release
        self.executed: list[str] = []

    def get_columns(self) -> pd.DataFrame:
        if self._release is not None:
            self._release.wait(5)
        return self._columns

    def execute(self, sql: str, **_kwargs: object) -> pd.DataFrame:
        self.executed.append(sql)
        return pd.DataFrame({"column_name": ["Signal_Strength"]})


_COLUMNS = pd.DataFrame(
    {
        "table_schema": ["public", "public", "other"],
        "column_name": ["Noise", "label", "elsewhere"],
        "data_type": ["real", "text", "double precision"],
    }
)


def test_real_columns_come_from_schema_introspection() -> None:
    connector = _Connector(_COLUMNS)

    assert sql_postprocess.real_column_names(connector) == {"noise"}
    assert connector.executed == []


def test_a_connector_that_takes_a_timeout_has_the_server_cancel_the_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sql_postprocess, "get_sql_query_timeout_seconds", lambda: 7.0)

    class Cancelled(_Connector):
        def __init__(self) -> None:
            super().__init__(_COLUMNS)
            self.timeouts: list[float | None] = []

        def get_columns(self, timeout_s: float | None = None) -> pd.DataFrame:
            self.timeouts.append(timeout_s)
            raise TimeoutError("canceling statement due to statement timeout")

    connector = Cancelled()

    assert sql_postprocess.real_column_names(connector) == {"signal_strength"}
    assert connector.timeouts == [7.0]
    assert len(connector.executed) == 1


def test_a_slow_column_lookup_falls_back_within_the_query_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sql_postprocess, "get_sql_query_timeout_seconds", lambda: 0.1)
    release = threading.Event()
    connector = _Connector(_COLUMNS, release)

    started = time.monotonic()
    names = sql_postprocess.real_column_names(connector)
    elapsed = time.monotonic() - started
    release.set()

    assert names == {"signal_strength"}
    assert len(connector.executed) == 1
    assert elapsed < 2
