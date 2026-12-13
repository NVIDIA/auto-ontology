# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for how :func:`auto_ontology.catalog.write.populate_db` treats unreadable relations."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pandas as pd
import pytest

from auto_ontology.catalog import write


def _parse_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    db_node = SimpleNamespace(replace_id=lambda _id: None)
    monkeypatch.setattr(
        write.schemas_parser, "parse_df", lambda *a, **kw: ({}, db_node)
    )


@pytest.mark.parametrize(
    "existing", [(None, None), ("db-1", False)], ids=["new", "no-schemas"]
)
def test_first_ingest_with_only_unreadable_relations_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, existing: tuple[str | None, bool | None]
) -> None:
    _parse_nothing(monkeypatch)
    monkeypatch.setattr(write, "db_exists", lambda _node: existing)

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("nothing may be written for a source with no readable relation")

    monkeypatch.setattr(write, "update_node_property", unexpected)
    monkeypatch.setattr(write, "add_schema", unexpected)
    monkeypatch.setattr(write, "get_schemas_ids_and_names", unexpected)

    schemas = write.populate_db(
        pd.DataFrame(), pd.DataFrame(), "shop", 1, frozenset({("shop", "orders")})
    )

    assert schemas == {}


def test_unlisted_tables_beside_unreadable_ones_are_dropped_in_one_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _parse_nothing(monkeypatch)
    monkeypatch.setattr(write, "db_exists", lambda _node: ("db-1", True))
    monkeypatch.setattr(
        write,
        "get_schemas_ids_and_names",
        lambda _db: [{"schema_id": "s-1", "schema_name": "archive"}],
    )
    monkeypatch.setattr(
        write,
        "get_schema_tables",
        lambda _db, _schema: pd.DataFrame(
            {"id": ["t-1", "t-2", "t-3"], "table_name": ["orders", "old", "older"]}
        ),
    )
    monkeypatch.setattr(
        write,
        "update_node_property",
        lambda *_: pytest.fail("nothing was read, so the source was not pulled"),
    )
    monkeypatch.setattr(
        write, "delete_schema", lambda _id: pytest.fail("the schema must survive")
    )
    transactions: list[list[str]] = []

    @contextmanager
    def transaction() -> Iterator[None]:
        transactions.append([])
        yield

    def delete_table(table_id: str) -> None:
        assert transactions, "deleted outside a transaction"
        transactions[-1].append(table_id)

    monkeypatch.setattr(write, "write_transaction", transaction)
    monkeypatch.setattr(write, "delete_table", delete_table)

    write.populate_db(
        pd.DataFrame(), pd.DataFrame(), "shop", 1, frozenset({("archive", "orders")})
    )

    assert transactions == [["t-2", "t-3"]]
