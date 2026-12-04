# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The "finished successfully" lines must mean it, and only when it did.

These logs exist to answer one operational question from a pod log: did the
ingest / semantic pass actually complete? That is only worth anything if the
line cannot appear after a failure. Both schedulers deliberately swallow
per-item exceptions so one bad connection does not stop the rest, which is
exactly what made the previous bare ``ingest: finished`` useless — it printed
whether every connection ingested or every one of them threw.

So each pipeline is tested twice: once succeeding, once failing.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

import httpx
import pytest

from auto_ontology.ingestion_service.data_scheduler import DataScheduler
from auto_ontology.ingestion_service.semantic_scheduler import SemanticScheduler


class _Connector:
    def __init__(self, name: str) -> None:
        self.database_name = name


def _messages(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(record.getMessage() for record in caplog.records)


def _stub_rules(monkeypatch: pytest.MonkeyPatch, rules: Any = None) -> list[bool]:
    """Neutralise the rule replay, and report whether it ran.

    Stubbed like the compilation itself: it reads the rules out of Postgres,
    which these tests have no database for, and it is each caller's decision
    to replay them that is under test here rather than the rules' own
    behaviour. The returned list has an entry per call, so "the rules ran" and
    "the rules did not" are both checkable.
    """
    import auto_ontology.ingestion_service.rules as mod

    ran: list[bool] = []

    def _default() -> tuple[int, int]:
        ran.append(True)
        return 0, 0

    monkeypatch.setattr(mod, "reapply_rules", rules or _default)
    return ran


# --------------------------------------------------------------------------
# run_ingest
# --------------------------------------------------------------------------


@pytest.fixture
def _stub_ingest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neutralise everything run_ingest touches except the logging."""
    import auto_ontology.ingestion_service.ingest as mod

    from contextlib import nullcontext

    monkeypatch.setattr(mod, "try_connection_work_lock", lambda name: nullcontext(True))
    monkeypatch.setattr(mod, "can_ingest_unrevisioned", lambda name, catalog: True)
    monkeypatch.setattr(mod, "apply_file_pii_rules", lambda name: None)
    monkeypatch.setattr(mod, "get_embed_params", lambda: {})
    monkeypatch.setattr(mod, "ingest_catalog", lambda c: ([1, 2, 3], [1, 2]))
    monkeypatch.setattr(mod, "is_flag_enabled", lambda key: True)
    from auto_ontology.pii_detection.service import PiiTaggingResult

    monkeypatch.setattr(mod, "detect_and_tag_pii", lambda columns: PiiTaggingResult())
    monkeypatch.setattr(mod, "run_pii_propagation", lambda label, **kwargs: True)
    monkeypatch.setattr(mod, "CatalogEmbeddingRowsOp", lambda **kw: lambda pair: pair)
    monkeypatch.setattr(
        mod, "batch_embed_chunks", lambda rows, params, label="": iter(())
    )


def test_run_ingest_logs_success_with_counts(
    _stub_ingest: None, caplog: pytest.LogCaptureFixture
) -> None:
    from auto_ontology.ingestion_service.ingest import run_ingest

    with caplog.at_level(logging.INFO):
        run_ingest(_Connector("pagila"))

    text = _messages(caplog)
    assert "Data ingestion started for database pagila" in text
    assert "Data ingestion finished successfully for database pagila" in text
    # The counts come from the catalog frames, not from the embed step.
    assert "3 table(s), 2 column(s)" in text


def test_run_ingest_logs_the_empty_embed_case(
    _stub_ingest: None, caplog: pytest.LogCaptureFixture
) -> None:
    """An empty embed result used to log nothing at all."""
    from auto_ontology.ingestion_service.ingest import run_ingest

    with caplog.at_level(logging.INFO):
        run_ingest(_Connector("pagila"))

    assert "nothing written to pgvector" in _messages(caplog)


@pytest.mark.parametrize(("expected", "written"), [(2, 0), (2, 1), (2, 2), (0, 0)])
def test_file_revision_requires_every_embedding(
    expected: int, written: int, _stub_ingest: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import nullcontext
    from unittest.mock import Mock
    import auto_ontology.ingestion_service.ingest as mod

    import pandas as pd

    monkeypatch.setattr(
        mod, "ingest_catalog", lambda c: (pd.DataFrame({"id": [1]}), pd.DataFrame())
    )
    source = _Connector("orders")
    source.file_revision = "snapshot"
    monkeypatch.setattr(mod, "try_connection_work_lock", lambda name: nullcontext(True))
    monkeypatch.setattr(
        mod, "begin_file_ingest", lambda name, revision, **kwargs: revision
    )
    acknowledge = Mock()
    monkeypatch.setattr(mod, "finish_file_ingest", acknowledge)
    monkeypatch.setattr(
        mod, "CatalogEmbeddingRowsOp", lambda **kw: lambda pair: range(expected)
    )
    embedded = [
        {"metadata": {"embedding": [0.3]}, "text": str(i)} for i in range(written)
    ]
    monkeypatch.setattr(
        mod,
        "batch_embed_chunks",
        lambda *args, **kw: iter([embedded]) if embedded else iter(()),
    )
    monkeypatch.setattr(
        mod, "get_data_vdb", lambda **kw: Mock(run=lambda records: len(records[0]))
    )

    if written < expected:
        with pytest.raises(
            RuntimeError, match=f"{written}/{expected} expected embedding"
        ):
            mod.run_ingest(source)
        acknowledge.assert_not_called()
    else:
        mod.run_ingest(source)
        acknowledge.assert_called_once_with("orders", "snapshot")


@pytest.mark.parametrize("name", ["", "  "])
def test_reset_requires_a_name_before_admission(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock
    import auto_ontology.ingestion_service.ingest as mod

    slots = Mock()
    monkeypatch.setattr(mod, "_reset_slots", slots)
    with pytest.raises(ValueError, match="database name is required"):
        mod.trigger_delete_ingest(name, only_if_detached=True)
    slots.acquire.assert_not_called()


def test_reset_resources_are_released_after_busy_lock_and_start_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    from threading import BoundedSemaphore
    from unittest.mock import Mock
    from auto_ontology.infra.connection_work import ConnectionWorkBusy
    import auto_ontology.ingestion_service.ingest as mod

    slots = BoundedSemaphore(1)
    monkeypatch.setattr(mod, "_reset_slots", slots)
    lock = Mock(return_value=nullcontext(False))
    monkeypatch.setattr(mod, "try_connection_work_lock", lock)
    with pytest.raises(ConnectionWorkBusy, match="busy"):
        mod.trigger_delete_ingest("orders")
    lock.assert_called_once_with("orders")
    assert slots.acquire(blocking=False)
    with pytest.raises(ConnectionWorkBusy, match="busy"):
        mod.trigger_delete_ingest("other")
    lock.assert_called_once()
    slots.release()
    lock.return_value = nullcontext(True)
    monkeypatch.setattr(
        mod.threading, "Thread", Mock(side_effect=RuntimeError("cannot start"))
    )
    with pytest.raises(RuntimeError, match="cannot start"):
        mod.trigger_delete_ingest("orders")
    assert slots.acquire(blocking=False)
    slots.release()


def test_run_ingest_logs_no_success_when_extraction_raises(
    _stub_ingest: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import auto_ontology.ingestion_service.ingest as mod

    def _boom(connector: Any) -> Any:
        raise RuntimeError("catalog extraction failed")

    monkeypatch.setattr(mod, "ingest_catalog", _boom)

    with caplog.at_level(logging.INFO), pytest.raises(RuntimeError):
        mod.run_ingest(_Connector("pagila"))

    assert "finished successfully" not in _messages(caplog)


def test_run_ingest_tags_persisted_columns_before_embedding(
    _stub_ingest: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import auto_ontology.ingestion_service.ingest as mod

    order: list[str] = []

    def ingest(_connector: Any) -> tuple[list[int], list[int]]:
        order.append("catalog")
        return [1], [2]

    def detect(_columns: Any) -> None:
        order.append("pii")

    def embedding_rows(**_kwargs: Any) -> Any:
        def build(pair: Any) -> Any:
            order.append("embedding")
            return pair

        return build

    def propagate(_label: str) -> None:
        order.append("propagate")

    monkeypatch.setattr(mod, "ingest_catalog", ingest)
    monkeypatch.setattr(mod, "detect_and_tag_pii", detect)
    monkeypatch.setattr(mod, "run_pii_propagation", propagate)
    monkeypatch.setattr(mod, "CatalogEmbeddingRowsOp", embedding_rows)

    mod.run_ingest(_Connector("pagila"))

    assert order == ["catalog", "pii", "propagate", "embedding"]


def test_detection_failure_still_propagates_pii_to_attributes(
    _stub_ingest: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import auto_ontology.ingestion_service.ingest as mod

    propagated: list[str] = []

    def fail(_columns: Any) -> None:
        raise RuntimeError("classifier unavailable")

    monkeypatch.setattr(mod, "detect_and_tag_pii", fail)
    monkeypatch.setattr(mod, "run_pii_propagation", propagated.append)

    mod.run_ingest(_Connector("pagila"))

    assert propagated == ["pagila"]


def test_propagation_failure_is_contained(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import auto_ontology.ingestion_service.pii as pii_mod

    def boom(*, database_name: str | None = None) -> None:
        raise RuntimeError("db down")

    monkeypatch.setattr(pii_mod, "propagate_pii_to_attributes", boom)

    with caplog.at_level(logging.INFO):
        pii_mod.run_pii_propagation("ingest")

    assert "could not propagate PII tags to attributes" in _messages(caplog)


def test_run_ingest_skips_pii_when_disabled(
    _stub_ingest: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import auto_ontology.ingestion_service.ingest as mod

    pii_runs: list[str] = []
    monkeypatch.setattr(mod, "is_flag_enabled", lambda key: False)
    monkeypatch.setattr(
        mod, "detect_and_tag_pii", lambda _columns: pii_runs.append("detect")
    )
    monkeypatch.setattr(
        mod, "run_pii_propagation", lambda _label: pii_runs.append("propagate")
    )

    with caplog.at_level(logging.INFO):
        mod.run_ingest(_Connector("pagila"))

    assert pii_runs == []
    assert "PII detection skipped for database pagila" in _messages(caplog)
    assert "Data ingestion finished successfully for database pagila" in _messages(
        caplog
    )


def test_pii_failure_does_not_fail_catalog_ingestion(
    _stub_ingest: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import auto_ontology.ingestion_service.ingest as mod

    def fail(_columns: Any) -> None:
        raise RuntimeError("classifier unavailable")

    monkeypatch.setattr(mod, "detect_and_tag_pii", fail)

    with caplog.at_level(logging.INFO):
        mod.run_ingest(_Connector("pagila"))

    text = _messages(caplog)
    assert "PII detection failed for database pagila" in text
    assert "Unprocessed columns will be retried on the next ingest" in text
    assert "Data ingestion finished successfully for database pagila" in text


def test_settings_file_notification_is_bound_to_its_saved_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import secrets
    from unittest.mock import Mock
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from auto_ontology.infra import file_ingest_grant
    from auto_ontology.ingestion_service import router as routes
    from auto_ontology.server.ingestion import proxy

    app = FastAPI()
    app.include_router(routes.router)
    client = TestClient(app)
    monkeypatch.setenv("AUTH_SECRET", secrets.token_hex(32))
    revision = {"orders": "first", "archive": "other"}
    monkeypatch.setattr(proxy, "current_file_revision", revision.get)
    monkeypatch.setattr(routes, "current_file_revision", revision.get)
    worker = Mock()
    monkeypatch.setattr(routes, "trigger_ingest", worker)
    forwarded: dict = {}

    def post(url: str, *, json: dict, headers: dict, timeout: float) -> httpx.Response:
        forwarded.update(headers)
        return client.post("/ingest", json=json, headers=headers)

    monkeypatch.setattr(proxy.httpx, "post", post)
    proxy.trigger_ingest({"database": "orders", "type": "sqlite"})
    worker.assert_called_once_with(
        {"database": "orders", "type": "sqlite"}, file_revision="first"
    )
    worker.reset_mock()
    assert client.post("/ingest", json={"database": "orders"}).status_code == 403
    assert (
        client.post(
            "/ingest", json={"database": "archive"}, headers=forwarded
        ).status_code
        == 403
    )
    revision["orders"] = "replacement"
    assert (
        client.post(
            "/ingest", json={"database": "orders"}, headers=forwarded
        ).status_code
        == 403
    )
    assert file_ingest_grant.HEADER in forwarded
    worker.assert_not_called()
    assert client.post("/ingest", json={"database": "warehouse"}).status_code == 202
    worker.assert_called_once_with({"database": "warehouse"}, file_revision=None)


def test_trigger_ingest_re_applies_the_rules(
    _stub_ingest: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither scheduler covers this path, so it has to replay them itself.

    Creating a connection asks the ingestion service for an ingest and not for
    a compilation, so without this the database that was just ingested carries
    no rule's tags until a scheduler tick hours later.
    """
    import auto_ontology.ingestion_service.ingest as mod

    from contextlib import nullcontext

    monkeypatch.setattr(
        mod,
        "open_notified_connector",
        lambda name, revision: nullcontext(_Connector("pagila")),
    )
    pii_runs: list[bool] = []
    monkeypatch.setattr(
        mod, "detect_and_tag_pii", lambda _columns: pii_runs.append(True)
    )
    ran = _stub_rules(monkeypatch)

    mod.trigger_ingest({"database": "pagila"})
    for thread in threading.enumerate():
        if thread.name == "ingest-pagila":
            thread.join(timeout=10)

    assert ran == [True]
    assert pii_runs == [True]


# --------------------------------------------------------------------------
# DataScheduler
# --------------------------------------------------------------------------


def _patch_data_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    connectors: list[_Connector],
    run: Any,
    *,
    semantic_enabled: bool = False,
) -> list[bool]:
    import auto_ontology.ingestion_service.data_scheduler as mod

    monkeypatch.setattr(mod, "retry_detached_resets", lambda: None)
    monkeypatch.setattr(mod, "invalidate_connectors_cache", lambda: None)
    monkeypatch.setattr(mod, "get_ingestion_connectors", lambda: connectors)

    def run_successfully(connector: _Connector, *, scheduled: bool) -> bool:
        assert scheduled
        run(connector)
        return True

    monkeypatch.setattr(mod, "run_ingest", run_successfully)
    monkeypatch.setattr(mod, "is_flag_enabled", lambda key: semantic_enabled)
    return _stub_rules(monkeypatch)


def test_scheduler_retries_removals_with_no_configured_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock
    import auto_ontology.ingestion_service.data_scheduler as mod

    _patch_data_scheduler(monkeypatch, [], lambda c: None)
    retry = Mock()
    monkeypatch.setattr(mod, "retry_detached_resets", retry)
    asyncio.run(DataScheduler()._run_once())
    retry.assert_called_once_with()


def test_data_scheduler_reports_success_tally(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _patch_data_scheduler(
        monkeypatch, [_Connector("a"), _Connector("b")], lambda c: None
    )

    with caplog.at_level(logging.INFO):
        asyncio.run(DataScheduler()._run_once())

    assert "ingest: finished successfully — 2 connection(s)" in _messages(caplog)


def test_data_scheduler_does_not_claim_success_when_all_fail(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The regression the tally was added for."""

    def _boom(connector: Any) -> None:
        raise RuntimeError("nope")

    _patch_data_scheduler(monkeypatch, [_Connector("a"), _Connector("b")], _boom)

    with caplog.at_level(logging.INFO):
        asyncio.run(DataScheduler()._run_once())

    text = _messages(caplog)
    assert "finished successfully" not in text
    assert "finished with errors — 0 of 2 connection(s) succeeded, 2 failed" in text


def test_data_scheduler_partial_failure_is_reported_as_such(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _sometimes(connector: Any) -> None:
        if connector.database_name == "b":
            raise RuntimeError("nope")

    _patch_data_scheduler(monkeypatch, [_Connector("a"), _Connector("b")], _sometimes)

    with caplog.at_level(logging.INFO):
        asyncio.run(DataScheduler()._run_once())

    text = _messages(caplog)
    assert "finished successfully" not in text
    assert "1 of 2 connection(s) succeeded, 1 failed" in text


# --------------------------------------------------------------------------
# Tagging rules, at the end of an ingest pass
# --------------------------------------------------------------------------
#
# Only when semantic compilation is off. With it on, the semantic pass replays
# the rules against both layers at once, which is the better moment; with it
# off there is no such pass, and without this the deployment would label the
# catalog once per rule, when the rule was created, and never again.


def test_ingest_pass_re_applies_the_rules_when_compilation_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran = _patch_data_scheduler(
        monkeypatch, [_Connector("a")], lambda c: None, semantic_enabled=False
    )

    asyncio.run(DataScheduler()._run_once())

    assert ran == [True]


def test_ingest_pass_leaves_the_rules_to_the_semantic_pass_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran = _patch_data_scheduler(
        monkeypatch, [_Connector("a")], lambda c: None, semantic_enabled=True
    )

    asyncio.run(DataScheduler()._run_once())

    assert ran == []


def test_a_failure_to_re_apply_does_not_fail_the_ingest(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _boom() -> tuple[int, int]:
        raise RuntimeError("no database")

    _patch_data_scheduler(monkeypatch, [_Connector("a")], lambda c: None)
    _stub_rules(monkeypatch, _boom)

    with caplog.at_level(logging.INFO):
        asyncio.run(DataScheduler()._run_once())

    text = _messages(caplog)
    assert "could not re-apply tagging rules" in text
    assert "ingest: finished successfully — 1 connection(s)" in text


# --------------------------------------------------------------------------
# SemanticScheduler
# --------------------------------------------------------------------------


#: Filled by the stubbed PII propagation; reset by each ``_patch_semantic_scheduler``.
_PROPAGATED: list[bool] = []


def _patch_semantic_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    databases: list[str],
    run: Any,
    rules: Any = None,
) -> list[bool]:
    """Neutralise the pass's dependencies, and report whether rules ran."""
    import auto_ontology.ingestion_service.semantic_scheduler as mod

    monkeypatch.setattr(mod, "is_flag_enabled", lambda key: True)
    monkeypatch.setattr(mod, "resolve_database_names", lambda: databases)
    monkeypatch.setattr(mod, "run_semantic_compilation", run)

    async def _record_propagation(_label: str) -> None:
        _PROPAGATED.append(True)

    _PROPAGATED.clear()
    monkeypatch.setattr(mod, "run_pii_propagation_in_thread", _record_propagation)
    return _stub_rules(monkeypatch, rules)


def test_semantic_scheduler_reports_success_and_table_total(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _patch_semantic_scheduler(monkeypatch, ["pagila", "chinook"], lambda db: 7)

    with caplog.at_level(logging.INFO):
        asyncio.run(SemanticScheduler()._run_once())

    text = _messages(caplog)
    assert "Finished semantic compilation successfully for database pagila" in text
    # 7 per database, summed across both.
    assert "semantic: finished successfully — 2 database(s), 14 table(s)" in text
    # The "nothing to compile" note belongs only on a pass that compiled nothing.
    assert "no table needed compiling" not in text


def test_semantic_scheduler_explains_a_zero_table_pass(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A settled catalog compiles nothing, but the pass is not therefore idle.

    The count is tables that *needed* compiling, while the elapsed time also
    covers the FK / SqlAttribute / bridge-table stages, which run every pass. A
    bare "0 table(s) ... in 620.7s" reads as a stall or a failed run, so the
    zero case has to say why.
    """
    _patch_semantic_scheduler(monkeypatch, ["pagila", "chinook"], lambda db: 0)

    with caplog.at_level(logging.INFO):
        asyncio.run(SemanticScheduler()._run_once())

    text = _messages(caplog)
    assert (
        "semantic: finished successfully — 2 database(s), 0 table(s) compiled" in text
    )
    assert "no table needed compiling" in text
    assert (
        "Finished semantic compilation successfully for database pagila: "
        "0 table(s) compiled" in text
    )
    # The explanation belongs on the summary only -- once, not once per database.
    assert text.count("no table needed compiling") == 1


def test_semantic_scheduler_does_not_claim_success_when_one_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _sometimes(database_name: str) -> int:
        if database_name == "chinook":
            raise RuntimeError("nope")
        return 7

    _patch_semantic_scheduler(monkeypatch, ["pagila", "chinook"], _sometimes)

    with caplog.at_level(logging.INFO):
        asyncio.run(SemanticScheduler()._run_once())

    text = _messages(caplog)
    assert "semantic: finished successfully" not in text
    assert "1 of 2 database(s) succeeded, 1 failed" in text


def test_failed_tables_record_the_pass_as_failed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Tables lost mid-pass (a network drop, say) make the recorded outcome failed.

    The table loop used to swallow each table's exception and count it like a
    skipped table, so the database "compiled", the scheduler logged success and
    the history row read ``succeeded`` with tables missing.
    """
    import auto_ontology.ingestion_service.semantic_scheduler as mod
    from auto_ontology.dal.schema import RUN_FAILED
    from auto_ontology.semantic.pipeline import TableCompilationError

    def _lost_tables(database_name: str) -> int:
        raise TableCompilationError(["sales.orders"], compiled=50, total=51)

    _patch_semantic_scheduler(monkeypatch, ["wideworldimporters"], _lost_tables)
    finished: list[tuple[int | None, str | None]] = []
    monkeypatch.setattr(mod, "record_run_start", lambda: 7)
    monkeypatch.setattr(
        mod,
        "record_run_finish",
        lambda run_id, outcome: finished.append((run_id, outcome)),
    )

    with caplog.at_level(logging.INFO):
        asyncio.run(SemanticScheduler()._run_once())

    text = _messages(caplog)
    assert finished == [(7, RUN_FAILED)]
    assert "semantic: finished successfully" not in text
    assert "1 failed" in text
    assert "50 table(s) processed" in text
    # The failed tables are named in the logged exception, not left to a count.
    assert "1 of 51 table(s) failed to compile: sales.orders" in caplog.text


def test_semantic_scheduler_disabled_run_claims_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A disabled pass returns early and must not log a completion."""
    import auto_ontology.ingestion_service.semantic_scheduler as mod

    monkeypatch.setattr(mod, "is_flag_enabled", lambda key: False)

    with caplog.at_level(logging.INFO):
        asyncio.run(SemanticScheduler()._run_once())

    assert "finished successfully" not in _messages(caplog)


# --------------------------------------------------------------------------
# Tagging rules, at the end of a semantic pass
# --------------------------------------------------------------------------
#
# A rule labels both layers, so this pass is the only point at which the
# catalog and the semantic layer it labels are both current. What the tests
# below pin is *when* it runs: after a completed pass, not after one that was
# cut short, since a stop leaves the semantic layer half written and labels
# applied against half of it would be taken back on the next pass.


def test_a_completed_pass_re_applies_the_rules(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ran = _patch_semantic_scheduler(monkeypatch, ["pagila"], lambda db: 7)

    with caplog.at_level(logging.INFO):
        asyncio.run(SemanticScheduler()._run_once())

    assert ran == [True]


def test_rules_still_run_when_one_database_failed_to_compile(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The pass ran to the end; what it managed to write is worth labelling."""

    def _sometimes(database_name: str) -> int:
        if database_name == "chinook":
            raise RuntimeError("nope")
        return 7

    ran = _patch_semantic_scheduler(monkeypatch, ["pagila", "chinook"], _sometimes)

    with caplog.at_level(logging.INFO):
        asyncio.run(SemanticScheduler()._run_once())

    assert ran == [True]


def test_a_stopped_pass_does_not_re_apply_the_rules(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Stopped at a database boundary, so the semantic layer is half written."""
    ran = _patch_semantic_scheduler(monkeypatch, ["pagila", "chinook"], lambda db: 7)
    scheduler = SemanticScheduler()
    scheduler.abort()

    with caplog.at_level(logging.INFO):
        asyncio.run(scheduler._run_once())

    assert ran == []


def test_a_disabled_pass_does_not_re_apply_the_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran = _patch_semantic_scheduler(monkeypatch, ["pagila"], lambda db: 7)
    import auto_ontology.ingestion_service.semantic_scheduler as mod

    monkeypatch.setattr(mod, "is_flag_enabled", lambda key: False)

    asyncio.run(SemanticScheduler()._run_once())

    assert ran == []


def test_a_completed_pass_propagates_pii_to_the_new_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attributes are created by compilation, after the ingest that tagged
    their columns, so this pass has to carry the PII tag onto them."""
    _patch_semantic_scheduler(monkeypatch, ["pagila"], lambda db: 7)

    asyncio.run(SemanticScheduler()._run_once())

    assert _PROPAGATED == [True]


def test_a_stopped_pass_does_not_propagate_pii(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_semantic_scheduler(monkeypatch, ["pagila"], lambda db: 7)
    scheduler = SemanticScheduler()
    scheduler.abort()

    asyncio.run(scheduler._run_once())

    assert _PROPAGATED == []


def test_a_pass_stopped_during_its_last_database_skips_post_compilation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = SemanticScheduler()

    def stop_during_compile(_database_name: str) -> int:
        scheduler.abort()
        return 7

    rules = _patch_semantic_scheduler(monkeypatch, ["pagila"], stop_during_compile)

    asyncio.run(scheduler._run_once())

    assert _PROPAGATED == []
    assert rules == []


def test_a_failure_to_re_apply_does_not_fail_the_compilation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Otherwise a rules outage would put a red state on the settings page
    against a compilation that in fact succeeded."""

    def _boom() -> tuple[int, int]:
        raise RuntimeError("no database")

    _patch_semantic_scheduler(monkeypatch, ["pagila"], lambda db: 7, rules=_boom)

    with caplog.at_level(logging.INFO):
        asyncio.run(SemanticScheduler()._run_once())

    text = _messages(caplog)
    assert "could not re-apply tagging rules" in text
    assert "semantic: finished successfully — 1 database(s)" in text
