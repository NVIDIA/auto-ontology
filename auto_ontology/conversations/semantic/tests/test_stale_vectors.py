# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A rebuild drops the vectors of the graph it replaces.

``replace_graph`` gives every node a new id, so the next embed never overwrites
the previous build's vectors; they have to be found and deleted by id.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from auto_ontology import vdb
from auto_ontology.conversations.semantic import pipeline
from auto_ontology.conversations.semantic import store as semantic_store
from auto_ontology.conversations.semantic.paths import path_rows

NODES = [
    {"id": "n1", "name": "weather app", "description": None, "kinds": ["object"]},
    {"id": "n2", "name": "localstorage", "description": None, "kinds": ["object"]},
    {"id": "n3", "name": "cache on disk", "description": None, "kinds": ["fact"]},
]
EDGES = [
    {
        "source_id": "n1",
        "target_id": "n2",
        "type": "knowledge",
        "role": "built_with",
        "statement": "weather app built with localstorage",
        "turn_indexes": [0],
    },
    {
        "source_id": "n3",
        "target_id": "n2",
        "type": "semantic",
        "role": "unrelated",
        "statement": None,
        "turn_indexes": [1],
    },
]


class _VDB:
    def __init__(self, deleted: list[str], *, fail: bool = False) -> None:
        self.deleted = deleted
        self.fail = fail

    def delete_by_id(self, vector_id: str) -> int:
        if self.fail:
            raise RuntimeError("vector store down")
        self.deleted.append(vector_id)
        return 1


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(semantic_store, "fetch_nodes", lambda *_, **__: NODES)
    monkeypatch.setattr(semantic_store, "fetch_edges", lambda *_, **__: EDGES)


def test_finds_every_node_and_path_of_the_old_graph(stored: None) -> None:
    nodes, paths = pipeline._stale_vectors(database_name="beam", conversation_id="2")

    assert nodes == ["n1", "n2", "n3"]
    # ``unrelated`` is never embedded, so it has no vector to find.
    assert paths == [row["id"] for row in path_rows(NODES, EDGES)]
    assert len(paths) == 1


def test_nothing_stored_means_nothing_to_forget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(semantic_store, "fetch_nodes", lambda *_, **__: [])

    assert pipeline._stale_vectors(database_name="beam", conversation_id="2") == (
        [],
        [],
    )


def test_deletes_node_and_path_vectors_by_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    node_deleted: list[str] = []
    path_deleted: list[str] = []
    monkeypatch.setattr(
        vdb, "get_conversation_semantic_vdb", lambda **_: _VDB(node_deleted)
    )
    monkeypatch.setattr(vdb, "get_one_hop_path_vdb", lambda **_: _VDB(path_deleted))

    pipeline._forget_vectors(
        database_name="beam", node_ids=["n1", "n2"], path_ids=["p1"]
    )

    assert node_deleted == ["n1", "n2"]
    assert path_deleted == ["p1"]


def test_a_failing_collection_does_not_stop_the_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path_deleted: list[str] = []
    monkeypatch.setattr(
        vdb, "get_conversation_semantic_vdb", lambda **_: _VDB([], fail=True)
    )
    monkeypatch.setattr(vdb, "get_one_hop_path_vdb", lambda **_: _VDB(path_deleted))

    pipeline._forget_vectors(database_name="beam", node_ids=["n1"], path_ids=["p1"])

    assert path_deleted == ["p1"]


class _Down:
    def delete_by_conversation(self, *_: object) -> int:
        raise RuntimeError("vector store down")

    def run(self, *_: object, **__: object) -> int:
        raise RuntimeError("vector store down")


class _WriteDown:
    def __init__(self) -> None:
        self.deleted = False
        self.replaced = False

    def delete_by_conversation(self, *_: object) -> int:
        self.deleted = True
        return 0

    def run(self, *_: object, **__: object) -> int:
        raise RuntimeError("vector store down")

    def replace_conversation(self, *_: object, **__: object) -> int:
        self.replaced = True
        raise RuntimeError("vector store down")


class _ConcurrentWrite:
    """A failed incremental write must preserve another writer's committed row."""

    def __init__(self) -> None:
        self.vectors = ["unchanged-knowledge-path-vector", "concurrent-build-vector"]

    def delete_by_conversation(self, *_: object) -> int:
        self.vectors.clear()
        return 1

    def run(self, *_: object, **__: object) -> int:
        raise RuntimeError("incremental vector write failed")


def test_a_vector_write_that_fails_is_reported_rather_than_counted(
    monkeypatch: pytest.MonkeyPatch, stored: None
) -> None:
    import auto_ontology.utils as utils
    from auto_ontology.utils import embedding

    nodes, paths = _WriteDown(), _WriteDown()
    monkeypatch.setattr(vdb, "get_conversation_semantic_vdb", lambda **_: nodes)
    monkeypatch.setattr(vdb, "get_one_hop_path_vdb", lambda **_: paths)
    monkeypatch.setattr(utils, "get_embed_params", lambda: None)
    monkeypatch.setattr(
        embedding, "embed_texts", lambda texts, *_, **__: [[0.1] * 4 for _ in texts]
    )
    rows = [{**node, "turn_indexes": [0], "vector": [0.1] * 4} for node in NODES]

    assert (
        pipeline._embed(
            database_name="beam", conversation_id="2", stored=rows, reset=True
        )
        is None
    )
    assert (
        pipeline._embed_paths(database_name="beam", conversation_id="2", reset=True)
        is None
    )
    assert nodes.replaced and paths.replaced
    assert nodes.deleted and paths.deleted


def test_a_failed_incremental_path_write_keeps_other_vectors(
    monkeypatch: pytest.MonkeyPatch, stored: None
) -> None:
    import auto_ontology.utils as utils
    from auto_ontology.utils import embedding

    paths = _ConcurrentWrite()
    monkeypatch.setattr(vdb, "get_one_hop_path_vdb", lambda **_: paths)
    monkeypatch.setattr(utils, "get_embed_params", lambda: None)
    monkeypatch.setattr(
        embedding, "embed_texts", lambda texts, *_, **__: [[0.1] * 4 for _ in texts]
    )

    assert (
        pipeline._embed_paths(database_name="beam", conversation_id="2", reset=False)
        is None
    )
    assert paths.vectors == [
        "unchanged-knowledge-path-vector",
        "concurrent-build-vector",
    ]


class _Claim:
    """Stands in for the build's write transaction, which holds its claim."""

    def __init__(self) -> None:
        self.held = False

    @contextmanager
    def transaction(self) -> Iterator[None]:
        self.held = True
        try:
            yield
        finally:
            self.held = False


@pytest.fixture
def claim(monkeypatch: pytest.MonkeyPatch) -> _Claim:
    claim = _Claim()
    monkeypatch.setattr(pipeline, "write_transaction", claim.transaction)
    return claim


class _Watched:
    def __init__(self, claim: _Claim | None = None) -> None:
        self.calls: list[str] = []
        self.claim = claim

    def _call(self, name: str) -> None:
        held = self.claim is not None and self.claim.held
        self.calls.append(f"{name} (held)" if held else name)

    def delete_by_conversation(self, *_: object) -> int:
        self._call("delete")
        return 0

    def delete_by_id(self, *_: object) -> int:
        self._call("delete")
        return 1

    def run(self, *_: object, **__: object) -> int:
        self._call("run")
        return 0

    def replace_conversation(
        self, records: list, *, database_name: str, conversation_id: str
    ) -> int:
        assert records
        assert (database_name, conversation_id) == ("beam", "2")
        self._call("replace")
        return 0


def test_a_build_that_lost_its_claim_touches_no_vectors(
    monkeypatch: pytest.MonkeyPatch, stored: None, claim: _Claim
) -> None:
    import auto_ontology.utils as utils
    from auto_ontology.dal.conversation_uploads import BuildSupersededError
    from auto_ontology.utils import embedding

    nodes, paths = _Watched(), _Watched()
    monkeypatch.setattr(vdb, "get_conversation_semantic_vdb", lambda **_: nodes)
    monkeypatch.setattr(vdb, "get_one_hop_path_vdb", lambda **_: paths)
    monkeypatch.setattr(utils, "get_embed_params", lambda: None)
    monkeypatch.setattr(
        embedding, "embed_texts", lambda texts, *_, **__: [[0.1] * 4 for _ in texts]
    )
    rows = [{**node, "turn_indexes": [0], "vector": [0.1] * 4} for node in NODES]

    with pytest.raises(BuildSupersededError):
        pipeline._embed(
            database_name="beam",
            conversation_id="2",
            stored=rows,
            reset=True,
            still_ours=lambda: False,
        )
    with pytest.raises(BuildSupersededError):
        pipeline._embed_paths(
            database_name="beam",
            conversation_id="2",
            reset=True,
            still_ours=lambda: False,
        )

    assert nodes.calls == paths.calls == []


def test_a_rebuild_with_nothing_to_embed_still_clears_the_old_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes, paths = _Watched(), _Watched()
    monkeypatch.setattr(vdb, "get_conversation_semantic_vdb", lambda **_: nodes)
    monkeypatch.setattr(vdb, "get_one_hop_path_vdb", lambda **_: paths)
    monkeypatch.setattr(semantic_store, "fetch_nodes", lambda *_, **__: [])
    monkeypatch.setattr(semantic_store, "fetch_edges", lambda *_, **__: [])

    assert (
        pipeline._embed(
            database_name="beam", conversation_id="2", stored=[], reset=True
        )
        == 0
    )
    assert (
        pipeline._embed_paths(database_name="beam", conversation_id="2", reset=True)
        == 0
    )
    assert nodes.calls == paths.calls == ["delete"]


def test_nothing_to_embed_without_a_reset_touches_no_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes, paths = _Watched(), _Watched()
    monkeypatch.setattr(vdb, "get_conversation_semantic_vdb", lambda **_: nodes)
    monkeypatch.setattr(vdb, "get_one_hop_path_vdb", lambda **_: paths)
    monkeypatch.setattr(semantic_store, "fetch_nodes", lambda *_, **__: [])
    monkeypatch.setattr(semantic_store, "fetch_edges", lambda *_, **__: [])

    pipeline._embed(database_name="beam", conversation_id="2", stored=[], reset=False)
    pipeline._embed_paths(database_name="beam", conversation_id="2", reset=False)

    assert nodes.calls == paths.calls == []


def test_old_vectors_that_cannot_be_cleared_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vdb, "get_conversation_semantic_vdb", lambda **_: _Down())
    monkeypatch.setattr(vdb, "get_one_hop_path_vdb", lambda **_: _Down())
    monkeypatch.setattr(semantic_store, "fetch_nodes", lambda *_, **__: [])
    monkeypatch.setattr(semantic_store, "fetch_edges", lambda *_, **__: [])

    assert (
        pipeline._embed(
            database_name="beam", conversation_id="2", stored=[], reset=True
        )
        is None
    )
    assert (
        pipeline._embed_paths(database_name="beam", conversation_id="2", reset=True)
        is None
    )


def test_a_build_that_lost_its_claim_clears_nothing(
    monkeypatch: pytest.MonkeyPatch, claim: _Claim
) -> None:
    from auto_ontology.dal.conversation_uploads import BuildSupersededError

    nodes = _Watched()
    monkeypatch.setattr(vdb, "get_conversation_semantic_vdb", lambda **_: nodes)

    with pytest.raises(BuildSupersededError):
        pipeline._embed(
            database_name="beam",
            conversation_id="2",
            stored=[],
            reset=True,
            still_ours=lambda: False,
        )
    assert nodes.calls == []


def test_every_vector_write_runs_while_the_claim_is_held(
    monkeypatch: pytest.MonkeyPatch, stored: None, claim: _Claim
) -> None:
    import auto_ontology.utils as utils
    from auto_ontology.utils import embedding

    nodes, paths = _Watched(claim), _Watched(claim)
    monkeypatch.setattr(vdb, "get_conversation_semantic_vdb", lambda **_: nodes)
    monkeypatch.setattr(vdb, "get_one_hop_path_vdb", lambda **_: paths)
    monkeypatch.setattr(utils, "get_embed_params", lambda: None)
    monkeypatch.setattr(
        embedding, "embed_texts", lambda texts, *_, **__: [[0.1] * 4 for _ in texts]
    )
    rows = [{**node, "turn_indexes": [0], "vector": [0.1] * 4} for node in NODES]
    ours = {"still_ours": lambda: True, "database_name": "beam", "conversation_id": "2"}

    pipeline._embed(stored=rows, reset=True, **ours)
    pipeline._embed_paths(reset=True, **ours)
    assert nodes.calls == paths.calls == ["replace (held)"]

    nodes.calls.clear()
    paths.calls.clear()
    pipeline._embed(stored=rows, reset=False, **ours)
    pipeline._embed_paths(reset=False, **ours)
    assert nodes.calls == paths.calls == ["run (held)"]

    nodes.calls.clear()
    pipeline._embed(stored=[], reset=True, **ours)
    assert nodes.calls == ["delete (held)"]

    nodes.calls.clear()
    paths.calls.clear()
    monkeypatch.setattr(pipeline, "_check_writable", lambda _nodes: None)
    monkeypatch.setattr(pipeline, "_stale_vectors", lambda **_: (["n1"], ["p1"]))
    monkeypatch.setattr(pipeline, "_replace_graph", lambda *_: {})
    pipeline._write_graph(SimpleNamespace(nodes=[]), reset_vectors=False, **ours)
    assert nodes.calls == paths.calls == ["delete (held)"]
