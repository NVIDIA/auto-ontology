# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The lazy join-route search and ``find_join_paths`` answer as the old code did.

``_find_table_join_hops`` ranks every edge of the database and walks the whole
graph; it stays as the reference. ``_LazyJoinRoutes`` must return its answer
hop for hop, and ``find_join_paths`` must return what ``find_join_path`` returns
for each pair while reading the edges once.

DB-free: ``store()`` and the column lookups are stubbed.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import pytest

from auto_ontology.dal import attributes as a


def _edge(
    fk: str,
    owner: str,
    col: str | None = None,
    method: str = "declared",
    key: bool = True,
    **measures: Any,
) -> dict:
    return {
        "fk_table_id": fk,
        "fk_column_id": col or f"{fk}.{owner}_id",
        "owner_table_id": owner,
        "owner_column_id": f"{owner}.id",
        "owner_is_key": key,
        "method": method,
        "containment": measures.get("containment"),
        "vector_distance": measures.get("distance"),
        "join_verified": measures.get("verified"),
    }


def _snowflake(seed: int, n: int = 40) -> list[dict]:
    """A random tree of tables plus chords and parallel edges, with mixed evidence."""
    rnd = random.Random(seed)
    methods = [*a.SEMANTIC_FK_METHOD_ORDER, None]

    def edge(i: int, j: int, col: str) -> dict:
        return _edge(
            f"t{i}",
            f"t{j}",
            col,
            rnd.choice(methods),
            rnd.random() < 0.8,
            containment=rnd.choice([None, 0.5, 1.0]),
            distance=rnd.choice([None, 0.1, 0.2]),
            verified=rnd.choice([None, True, False]),
        )

    parent = [0] + [rnd.randrange(max(0, i - 6), i) for i in range(1, n)]
    rows = [edge(i, parent[i], f"t{i}.p") for i in range(1, n)]
    for k in range(n // 4):
        i = rnd.randrange(1, n)
        rows.append(edge(i, rnd.randrange(i), f"t{i}.x{k}"))
        rows.append(edge(i, parent[i], f"t{i}.y{k}"))
    return rows


# Pendant endpoints, a pendant that cannot be crossed, a cycle, equal-evidence
# routes, parallel edges, islands and a self-loop.
_EDGE_CASES = {
    "chain": [_edge("a", "b"), _edge("b", "c"), _edge("c", "d")],
    "pendant_ends": [
        _edge("p", "a"),
        _edge("a", "b"),
        _edge("b", "c"),
        _edge("q", "c"),
    ],
    "pendant_away": [_edge("a", "p", key=False), _edge("a", "b"), _edge("b", "c")],
    "non_key_reverse": [_edge("a", "b", key=False), _edge("b", "c", key=False)],
    "cycle": [_edge("a", "b"), _edge("b", "c"), _edge("c", "a"), _edge("c", "d")],
    "ties": [
        _edge("s", "x1"),
        _edge("s", "x2"),
        _edge("x1", "t"),
        _edge("x2", "t"),
        _edge("s", "x3", method="name"),
        _edge("x3", "t", method="name"),
    ],
    "parallel": [_edge("a", "b", "a.one"), _edge("a", "b", "a.two", method="name")],
    "islands": [_edge("a", "b"), _edge("c", "d")],
    "self_loop": [_edge("a", "a"), _edge("a", "b")],
}


class _Store:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.reads = 0

    def query_read(self, _statement: Any, parameters: dict | None = None) -> list[dict]:
        self.reads += 1
        return [dict(row) for row in self.rows]


SetRows = Callable[[list[dict]], _Store]


def _tables(rows: list[dict]) -> list[str]:
    return sorted(
        {r["fk_table_id"] for r in rows} | {r["owner_table_id"] for r in rows}
    )


@pytest.fixture
def set_rows(monkeypatch: pytest.MonkeyPatch) -> SetRows:
    def install(rows: list[dict]) -> _Store:
        stub = _Store(rows)
        monkeypatch.setattr(a, "store", lambda: stub)
        return stub

    return install


@pytest.mark.parametrize("depth", [1, 2, 6, 30])
@pytest.mark.parametrize(
    "rows",
    [*_EDGE_CASES.values(), *(_snowflake(seed) for seed in range(3))],
    ids=[*_EDGE_CASES, "snowflake0", "snowflake1", "snowflake2"],
)
def test_lazy_search_equals_whole_graph_search(
    set_rows: SetRows, monkeypatch: pytest.MonkeyPatch, rows: list[dict], depth: int
) -> None:
    """Every ordered pair, plus an unknown table, one instance answering all."""
    set_rows(rows)
    monkeypatch.setattr(a, "MAX_PATH_DEPTH", depth)
    lazy = a._LazyJoinRoutes([dict(row) for row in rows])
    tables = [*_tables(rows), "missing"]
    for start in tables:
        for end in tables:
            assert lazy.query(start, end) == a._find_table_join_hops(
                start, end, "db"
            ), (start, end)


@pytest.mark.parametrize("key", [True, False])
@pytest.mark.parametrize("depth", [10, 30])
def test_meeting_table_found_at_a_smaller_opposite_depth(
    set_rows: SetRows, monkeypatch: pytest.MonkeyPatch, key: bool, depth: int
) -> None:
    """Review of #1042: the route s-a1-u1-t with hubs on both sides is still found.

    The claim was that a table first reached from one side at depth 2 but
    already seen from the other side at depth 1 is dropped. It cannot be: a
    table first seen from both sides is a meeting only when the two balls were
    disjoint before the step, so every shortest route is longer than
    ``ahead + behind`` and a table meeting at ``ahead + 1`` has opposite depth
    exactly ``behind``.
    """
    edges = [
        ("s", "a1"),
        ("s", "a2"),
        ("s", "a3"),
        ("a1", "u1"),
        ("u1", "t"),
        ("w1", "u1"),
        ("w2", "u1"),
        ("w3", "u1"),
    ]
    rows = [_edge(fk, owner, key=key) for fk, owner in edges]
    set_rows(rows)
    monkeypatch.setattr(a, "MAX_PATH_DEPTH", depth)
    lazy = a._LazyJoinRoutes([dict(row) for row in rows])
    for start in _tables(rows):
        for end in _tables(rows):
            assert lazy.query(start, end) == a._find_table_join_hops(
                start, end, "db"
            ), (start, end)
    assert [hop[0] for hop in lazy.query("s", "t")] == [
        "s.a1_id",
        "a1.u1_id",
        "u1.t_id",
    ]


def _columns(monkeypatch: pytest.MonkeyPatch, rows: list[dict]) -> list[list[str]]:
    """Stub the column lookups and record each lookup's ids. Column ``c_<table>``
    stands for its table; table ``t0`` is in another database."""
    calls: list[list[str]] = []
    endpoints = {
        f"c_{table}": {
            "table_id": table,
            "database_id": "other" if table == "t0" else "db",
        }
        for table in _tables(rows)
    }

    def contexts(ids: list[str]) -> dict[str, dict]:
        calls.append(list(ids))
        return {
            i: endpoints.get(i)
            or {"database_name": "d", "schema_name": "s", "table_name": f"of {i}"}
            for i in ids
            if i in endpoints or not i.startswith("c_")
        }

    monkeypatch.setattr(a, "fetch_col_table_contexts", contexts)
    monkeypatch.setattr(
        a,
        "_join_columns",
        lambda ids: (
            {i: f"n:{i}" for i in ids},
            {i: "int" for i in ids},
            {i for i in ids if i.endswith(".p")},
        ),
    )
    return calls


def test_batch_equals_pair_by_pair_and_reads_once(
    set_rows: SetRows, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _snowflake(5)
    store = set_rows(rows)
    calls = _columns(monkeypatch, rows)
    tables = _tables(rows)
    rnd = random.Random(1)
    pairs = [(f"c_{rnd.choice(tables)}", f"c_{rnd.choice(tables)}") for _ in range(30)]
    # The same column, an unknown column, and a pair across databases.
    pairs += [("c_t3", "c_t3"), ("c_t3", "c_missing"), ("c_t1", "c_t0")]
    want = [a.find_join_path(*pair) for pair in pairs]
    assert any(want) and [] in want

    store.reads = 0
    calls.clear()
    assert a.find_join_paths(pairs) == want
    assert store.reads == 1
    assert len(calls) == 2  # the endpoints, then the columns of every hop


def test_batch_of_nothing_reads_nothing(
    set_rows: SetRows, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = set_rows([_edge("a", "b")])
    calls = _columns(monkeypatch, store.rows)
    assert a.find_join_paths([]) == []
    assert a.find_join_paths([("c_a", "c_a")]) == [[]]
    assert store.reads == 0 and calls == []


def test_a_pair_that_fails_does_not_discard_the_others(
    set_rows: SetRows, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of #1042: ranking the edges of one pair's tables raises, and only
    that pair gets ``[]``; the other pair in the batch keeps its route."""
    rows = [
        _edge("a", "b"),
        _edge("b", "c"),
        _edge("z", "y", containment="not a number"),
    ]
    set_rows(rows)
    _columns(monkeypatch, rows)
    alone = a.find_join_paths([("c_a", "c_c")])
    assert alone != [[]]
    assert a.find_join_paths([("c_a", "c_c"), ("c_z", "c_y")]) == [*alone, []]


def test_a_failed_shared_context_read_falls_back_per_route(
    set_rows: SetRows, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review of #1042: the read of the routes' table names fails when it spans
    both routes of a batch (as a failed read does, returning ``{}``); each route
    is then decorated by its own read, as ``find_join_path`` would have done."""
    rows = [_edge("a", "b"), _edge("b", "c"), _edge("x", "y"), _edge("y", "z")]
    set_rows(rows)
    calls = _columns(monkeypatch, rows)
    working = a.fetch_col_table_contexts

    def failing(ids: list[str]) -> dict[str, dict]:
        if any(i.startswith("a.") for i in ids) and any(
            i.startswith("x.") for i in ids
        ):
            calls.append(list(ids))
            return {}
        return working(ids)

    monkeypatch.setattr(a, "fetch_col_table_contexts", failing)
    pairs = [("c_a", "c_c"), ("c_x", "c_z")]
    want = [a.find_join_path(*pair) for pair in pairs]
    assert all(want) and all(hop["source_table"] for hops in want for hop in hops)
    assert a.find_join_paths(pairs) == want


@pytest.mark.parametrize("lookup", ["contexts", "columns"])
def test_a_large_batch_stays_under_the_bind_parameter_limit(
    monkeypatch: pytest.MonkeyPatch, lookup: str
) -> None:
    """Review of #1042: PostgreSQL refuses a statement with more than 65,535
    bind parameters, and ``fetch_col_table_contexts`` swallows the error, so a
    batch of 40,000 pairs got no routes. The ids are looked up in chunks."""
    from sqlalchemy.dialects import postgresql

    from auto_ontology.dal import datasources

    seen: list[str] = []

    class Limited:
        def query_read(
            self, statement: Any, parameters: dict | None = None
        ) -> list[dict]:
            compiled = statement.compile(
                dialect=postgresql.dialect(),
                compile_kwargs={"render_postcompile": True},
            )
            if len(compiled.params) > 65_535:
                raise RuntimeError("the number of bind parameters exceeds 65535")
            seen.extend(v for v in compiled.params.values() if isinstance(v, str))
            return []

    monkeypatch.setattr(datasources, "store", lambda: Limited())
    monkeypatch.setattr(a, "store", lambda: Limited())
    ids = [f"col{i}" for i in range(80_000)]
    if lookup == "contexts":
        datasources.fetch_col_table_contexts(ids)
    else:
        a._join_columns(ids)
    assert set(seen) == set(ids)
