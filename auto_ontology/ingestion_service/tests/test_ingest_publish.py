# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A refresh replaces the live catalog only when it is complete.

Regression for #788: the live index used to be cleared on the first usable
chunk, so an embedding failure part-way left a partial catalog and the run
still logged success.
"""

from __future__ import annotations

from typing import Any

import pytest

import auto_ontology.ingestion_service.ingest as mod


def _row(node: str, text: str = "some text") -> dict[str, Any]:
    return {
        "text": text,
        "path": f"auto_ontology:{node}",
        "metadata": {"id": node, "label": "Table", "name": node},
    }


def _embedded(*nodes: str) -> list[dict[str, Any]]:
    rows = []
    for node in nodes:
        row = _row(node)
        row["metadata"]["embedding"] = [0.1, 0.2]
        rows.append(row)
    return rows


class _FakeVDB:
    def __init__(self) -> None:
        self.run_calls: list[tuple[int, str | None]] = []
        self.published: tuple[str, str, int] | None = None
        self.discarded: list[str] = []
        self.purged = 0
        self.closed = False

    def purge_stale_pending(self, older_than_s: float) -> int:
        self.purged += 1
        return 0

    def run(self, records: list, *, database_name: str | None = None) -> int:
        count = sum(len(batch) for batch in records)
        self.run_calls.append((count, database_name))
        return count

    def publish_pending(self, pending: str, database: str, expected_rows: int) -> int:
        self.published = (pending, database, expected_rows)
        return expected_rows

    def discard_pending(self, pending: str) -> int:
        self.discarded.append(pending)
        return 0

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def vdb(monkeypatch: pytest.MonkeyPatch) -> _FakeVDB:
    fake = _FakeVDB()
    monkeypatch.setattr(mod, "get_data_vdb", lambda **kw: fake)
    monkeypatch.setattr(mod, "embed_chunk_size", lambda params: 1024)
    return fake


def _chunks(monkeypatch: pytest.MonkeyPatch, *chunks: Any) -> None:
    """Make the embed step yield *chunks*; an exception instance is raised."""

    def _gen(rows: Any, params: Any, label: str = "") -> Any:
        for chunk in chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    monkeypatch.setattr(mod, "batch_embed_chunks", _gen)


def test_complete_refresh_is_published(
    vdb: _FakeVDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    _chunks(monkeypatch, _embedded("1", "2"), _embedded("3"))

    written = mod._embed_and_publish([_row("1"), _row("2"), _row("3")], {}, "db")

    assert written == 3
    assert vdb.published is not None
    pending, database, rows = vdb.published
    assert (database, rows) == ("db", 3)
    # Every chunk went in under the pending name, never under the live one.
    assert {name for _, name in vdb.run_calls} == {pending}
    assert vdb.discarded == []
    assert vdb.closed


def test_later_chunk_failure_keeps_the_live_catalog(
    vdb: _FakeVDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    _chunks(monkeypatch, _embedded("1", "2"), RuntimeError("endpoint died"))

    with pytest.raises(RuntimeError, match="endpoint died"):
        mod._embed_and_publish([_row("1"), _row("2"), _row("3")], {}, "db")

    assert vdb.published is None
    assert len(vdb.discarded) == 1
    assert vdb.closed


def test_a_chunk_that_embedded_nothing_fails_the_refresh(
    vdb: _FakeVDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The embed step skips a refused chunk instead of raising."""
    _chunks(monkeypatch, _embedded("1", "2"))  # row 3's chunk never came back

    with pytest.raises(RuntimeError, match="1 of 3 row"):
        mod._embed_and_publish([_row("1"), _row("2"), _row("3")], {}, "db")

    assert vdb.published is None
    assert len(vdb.discarded) == 1


def test_a_row_with_no_text_does_not_block_the_refresh(
    vdb: _FakeVDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It can never be written, so it is not something the refresh is short of."""
    _chunks(monkeypatch, _embedded("1"))

    written = mod._embed_and_publish([_row("1"), _row("2", text="  ")], {}, "db")

    assert written == 1
    assert vdb.published is not None


def test_same_count_but_different_rows_is_still_incomplete(
    vdb: _FakeVDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A count would pass this; the identities do not match."""
    _chunks(monkeypatch, _embedded("1", "9"))

    with pytest.raises(RuntimeError, match="incomplete"):
        mod._embed_and_publish([_row("1"), _row("2")], {}, "db")

    assert vdb.published is None


def test_nothing_to_write_leaves_the_store_alone(
    vdb: _FakeVDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    _chunks(monkeypatch)

    assert mod._embed_and_publish([], {}, "db") == 0

    assert vdb.run_calls == [] and vdb.published is None and vdb.purged == 0


def _many(count: int) -> list[dict[str, Any]]:
    return [_row(str(i)) for i in range(count)]


def test_one_unembeddable_row_in_a_large_catalog_does_not_freeze_it(
    vdb: _FakeVDB, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _chunks(monkeypatch, _embedded(*[str(i) for i in range(199)]))

    written = mod._embed_and_publish(_many(200), {}, "db")

    assert written == 199
    assert vdb.published is not None
    assert "without 1 of 200" in caplog.text


def test_a_refused_chunk_in_a_large_catalog_still_fails(
    vdb: _FakeVDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tolerance is for stray rows, not for a whole chunk the endpoint refused."""
    _chunks(monkeypatch, _embedded(*[str(i) for i in range(150)]))

    with pytest.raises(RuntimeError, match="50 of 200"):
        mod._embed_and_publish(_many(200), {}, "db")

    assert vdb.published is None


def test_the_failure_names_the_missing_rows(
    vdb: _FakeVDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    _chunks(monkeypatch, _embedded("1"))

    with pytest.raises(RuntimeError, match="e.g. 2, 3"):
        mod._embed_and_publish([_row("1"), _row("2"), _row("3")], {}, "db")


def test_same_named_rows_in_two_schemas_are_two_rows(
    vdb: _FakeVDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_id(schema: str, embedded: bool) -> dict[str, Any]:
        row = _row("x")
        row["metadata"].update(id=None, name="orders", schema_name=schema)
        if embedded:
            row["metadata"]["embedding"] = [0.1]
        return row

    _chunks(monkeypatch, [no_id("a", True)])

    with pytest.raises(RuntimeError, match="1 of 2"):
        mod._embed_and_publish([no_id("a", False), no_id("b", False)], {}, "db")


def test_the_tolerance_never_covers_a_whole_chunk(
    vdb: _FakeVDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a big catalog 1% exceeds a chunk; a refused chunk must still fail."""
    monkeypatch.setattr(mod, "embed_chunk_size", lambda params: 50)
    expected = _many(10_000)  # 1% would be 100, more than one 50-row chunk

    _chunks(monkeypatch, _embedded(*[str(i) for i in range(10_000 - 50)]))
    with pytest.raises(RuntimeError, match="50 of 10000"):
        mod._embed_and_publish(expected, {}, "db")
    assert vdb.published is None

    # Short of a whole chunk is still tolerated.
    _chunks(monkeypatch, _embedded(*[str(i) for i in range(10_000 - 49)]))
    assert mod._embed_and_publish(expected, {}, "db") == 10_000 - 49


def test_the_startup_sweep_removes_stale_rows(
    vdb: _FakeVDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    ages: list[float] = []
    vdb.purge_stale_pending = lambda older_than_s: ages.append(older_than_s) or 3  # type: ignore[method-assign]

    assert mod.sweep_stale_pending() == 3

    assert ages == [mod._STARTUP_STALE_PENDING_S]
    assert vdb.closed


def test_a_failing_startup_sweep_does_not_stop_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(**kwargs: Any) -> Any:
        raise RuntimeError("postgres is down")

    monkeypatch.setattr(mod, "get_data_vdb", broken)

    assert mod.sweep_stale_pending() == 0
