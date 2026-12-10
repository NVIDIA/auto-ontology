# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified entry point for semantic layer compilation."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from auto_ontology.catalog.semantic_report import build_semantic_report
from auto_ontology.dal.catalog_refreshes import (
    RefreshLockLost,
    ensure_lock_held,
    key_checkpoint,
    lock_refresh,
    pending_semantic_report,
    unresolved_refresh_reviews,
    write_semantic_report,
)
from auto_ontology.dal.model_interchange import fetch_semantic_inventory
from auto_ontology.dal.semantic_reconciliation import (
    complete_semantic_refreshes,
    pending_declared_fk_sources,
    pending_semantic_refreshes,
)
from auto_ontology.dal.session import write_transaction
from auto_ontology.dal.terms import fetch_fallback_term_names_for_database
from auto_ontology.infra.feature_flags import is_flag_enabled
from auto_ontology.semantic.attribute_descriptions import describe_column_attributes
from auto_ontology.semantic.bridge_tables import build_bridge_tables_sql_attributes
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.domain import DomainSummary, load_domain_summary
from auto_ontology.semantic.embed import build_semantic_embedder
from auto_ontology.semantic.extension_tables import resolve_extension_tables
from auto_ontology.semantic.semantic_fk import resolve_semantic_fks
from auto_ontology.semantic.term_families import resolve_term_families
from auto_ontology.semantic.unmatched_fks import attach_unmatched_fk_columns

from auto_ontology.semantic.pipeline import (
    TableCompilationError,
    compile_semantic_layer,
)
from auto_ontology.utils.llm_invoke import limit_inflight

logger = logging.getLogger(__name__)

# Semantic compilation runs tables in parallel and fans out again within each,
# so its request rate is a product rather than a sum and can outrun what the
# endpoint will serve -- previously seen as HTTP 503 ResourceExhausted. The
# bound lives here, applied for the duration of a compilation, rather than at
# the shared invoke call site where it also throttled callers that already
# limit their own concurrency.
SEMANTIC_LLM_MAX_INFLIGHT = int(os.environ.get("SEMANTIC_LLM_MAX_INFLIGHT", "6"))
_FALLBACK_TERM_LOG_LIMIT = 20


def _report_fallback_terms(database_name: str) -> None:
    """Name stored placeholders after every stage that can create a Term."""
    try:
        fallback_terms = fetch_fallback_term_names_for_database(database_name)
    except Exception:
        # A summary, never a reason to fail the compilation it describes.
        logger.warning("Could not count placeholder Terms", exc_info=True)
        return
    if fallback_terms:
        displayed_terms = fallback_terms[:_FALLBACK_TERM_LOG_LIMIT]
        remaining = len(fallback_terms) - len(displayed_terms)
        logger.warning(
            "%d placeholder Term(s) stored where a model step failed: %s%s",
            len(fallback_terms),
            displayed_terms,
            f" and {remaining} more" if remaining else "",
        )


def run_semantic_compilation(
    database_name: str,
    *,
    domain_summary: DomainSummary | None = None,
) -> int:
    """Compile semantic taxonomy, embed all nodes into the VDB, then resolve FK edges.

    Returns the number of tables processed. Incomplete first-time semantic
    vectors are reported and stay queued for retry, along with any sources
    that need reconciliation to resolve a declared FK into them. Other table
    failures raise :class:`~auto_ontology.semantic.pipeline.TableCompilationError`
    after the later stages have run.
    """
    with (
        limit_inflight(SEMANTIC_LLM_MAX_INFLIGHT),
        lock_refresh(database_name) as lock,
    ):
        if key_checkpoint(database_name) is not None:
            raise RuntimeError(f"Catalog refresh has not completed for {database_name}")
        refreshes = pending_semantic_refreshes(database_name)
        receipt = pending_semantic_report(database_name)
        deferred_embeddings: dict[str, str] = {}
        try:
            count = _run_semantic_compilation(
                database_name,
                domain_summary=domain_summary,
                refreshes=refreshes,
                deferred_embeddings=deferred_embeddings,
            )
            # A refresh may have taken over the queue and receipt meanwhile.
            ensure_lock_held(lock, database_name)
            if is_cancelled():
                if receipt is not None:
                    write_semantic_report(receipt, {"status": "cancelled"})
            elif receipt is not None or refreshes:
                pending_table_ids = set(deferred_embeddings)
                if pending_table_ids:
                    pending_table_ids.update(
                        pending_declared_fk_sources(
                            _reconciled_table_ids(refreshes), pending_table_ids
                        )
                    )
                with write_transaction():
                    if receipt is not None and pending_table_ids:
                        write_semantic_report(
                            receipt,
                            {
                                "status": "pending",
                                "table_ids": sorted(pending_table_ids),
                                "pending_embedding_tables": sorted(
                                    deferred_embeddings.values()
                                ),
                            },
                        )
                    elif receipt is not None:
                        baseline = receipt["semantic_baseline"]
                        result = build_semantic_report(
                            {
                                **baseline,
                                "incompatible": unresolved_refresh_reviews(
                                    baseline["incompatible"]
                                ),
                            },
                            fetch_semantic_inventory(database_name),
                        )
                        write_semantic_report(receipt, result, final=True)
                    complete_semantic_refreshes(
                        [
                            job
                            for job in refreshes
                            if job["table_id"] not in pending_table_ids
                        ]
                    )
            return count
        except Exception as exc:
            if not isinstance(exc, RefreshLockLost):
                ensure_lock_held(lock, database_name)
            if receipt is not None and not isinstance(exc, RefreshLockLost):
                failure: dict[str, Any] = {
                    "status": "failed",
                    "error": type(exc).__name__,
                }
                if isinstance(exc, TableCompilationError):
                    failure["failed_tables"] = exc.failed_tables
                try:
                    write_semantic_report(receipt, failure)
                except RefreshLockLost:
                    raise
                except Exception:
                    logger.exception(
                        "Could not record reconciliation failure for %s", database_name
                    )
            raise


def _reconciled_table_ids(
    refreshes: list[dict[str, Any]] | None,
) -> frozenset[str]:
    return frozenset(
        job["table_id"]
        for job in refreshes or ()
        if job["name"] is not None and job["previous_term_ids"]
    )


def _run_semantic_compilation(
    database_name: str,
    *,
    domain_summary: DomainSummary | None = None,
    refreshes: list[dict[str, Any]] | None = None,
    deferred_embeddings: dict[str, str] | None = None,
) -> int:
    """Body of :func:`run_semantic_compilation`, run under the concurrency bound."""
    if deferred_embeddings is None:
        deferred_embeddings = {}
    summary = domain_summary or load_domain_summary(database_name)

    started = time.monotonic()
    embedder = build_semantic_embedder(database_name)

    logger.info("=" * 60)
    logger.info(
        "Semantic compilation (database=%r)",
        database_name,
    )
    logger.info("=" * 60)

    # A failed table must fail the pass, but the stages below still run: they
    # build on the tables that did compile. The error is re-raised once those
    # stages are done (or skipped by a cancellation). A failed table is retried
    # on the next pass if it has no Term or an unfinished catalog refresh.
    table_failure: TableCompilationError | None = None
    try:
        count = compile_semantic_layer(
            database_name,
            domain_summary=summary,
            embedder=embedder,
            refreshes=refreshes,
            deferred_embeddings=deferred_embeddings,
        )
    except TableCompilationError as exc:
        table_failure = exc
        count = exc.compiled
    failed_table_ids = table_failure.failed_table_ids if table_failure else frozenset()
    # A table that will retry may be the best inferred target for a column
    # on any table in this source. Writing an inferred edge or a plain
    # attribute now would take that column out of the retry's candidate pool.
    incomplete_fk_targets = bool(deferred_embeddings) or any(
        job["table_id"] in failed_table_ids for job in refreshes or ()
    )

    logger.info("=" * 60)
    logger.info("Semantic compilation finished — %d table visits", count)
    logger.info("=" * 60)

    # The stages below are the long tail — FK resolution alone has run
    # past 300s on one database — and none of them is required for the Terms
    # just written to be usable. A cancelled pass skips straight to the summary
    # rather than spending minutes on work nobody is waiting for.
    if is_cancelled():
        _report_fallback_terms(database_name)
        logger.info(
            "Semantic compilation cancelled (database=%r) — skipping the term "
            "family, extension-table, FK, unmatched-FK, SqlAttribute, bridge-table and "
            "attribute-description stages; "
            "%d table(s) "
            "compiled in %.1fs",
            database_name,
            count,
            time.monotonic() - started,
        )
        if table_failure is not None:
            raise table_failure
        return count

    later_stage = "term family resolution"
    try:
        family_count = 0
        if is_flag_enabled("term_families_enabled"):
            logger.info("=" * 60)
            logger.info("Resolving term families…")
            logger.info("=" * 60)
            family_count = resolve_term_families(database_name, embedder)
            logger.info("Term families found: %d", family_count)
        else:
            logger.info("Skipping term families — term_families_enabled is off")

        later_stage = "extension-table resolution"
        # Must precede FK resolution, which would otherwise link the demoted
        # keys' columns again from scratch.
        logger.info("=" * 60)
        logger.info("Resolving extension tables…")
        logger.info("=" * 60)
        extension_count = resolve_extension_tables(database_name, embedder)
        logger.info("Extension tables demoted: %d", extension_count)

        later_stage = "semantic FK resolution"
        logger.info("=" * 60)
        logger.info("Resolving semantic FK edges…")
        logger.info("=" * 60)
        # Retained plain attributes do not block declared FKs whose source
        # or target was rebuilt after catalog drift.
        reconciled_table_ids = _reconciled_table_ids(refreshes)
        fk_count = resolve_semantic_fks(
            database_name,
            reconciled_table_ids=reconciled_table_ids,
            excluded_table_ids=failed_table_ids,
            infer=not incomplete_fk_targets,
        )
        logger.info("Semantic FK edges created: %d", fk_count)

        later_stage = "unmatched FK attachment"
        unmatched_count = 0
        if incomplete_fk_targets:
            logger.info("Deferring FK inference and attachment until table retry")
        else:
            logger.info("=" * 60)
            logger.info("Attaching unmatched FK columns…")
            logger.info("=" * 60)
            unmatched_count = attach_unmatched_fk_columns(
                database_name,
                embedder,
                domain_summary=summary,
                excluded_table_ids=failed_table_ids,
            )
            logger.info("Unmatched FK columns attached: %d", unmatched_count)
            if unmatched_count and not is_cancelled():
                # A newly attached column can itself be a declared FK target.
                # Resolve it while the source still has reconciliation scope.
                later_stage = "declared FK resolution after unmatched attachment"
                attached_fk_count = resolve_semantic_fks(
                    database_name,
                    reconciled_table_ids=reconciled_table_ids,
                    excluded_table_ids=failed_table_ids,
                    infer=False,
                )
                fk_count += attached_fk_count
                logger.info(
                    "Declared FK edges resolved after attachment: %d", attached_fk_count
                )

        later_stage = "SqlAttribute suggestion"
        attr_count = 0
        if is_flag_enabled("sql_attributes_from_history_enabled"):
            from auto_ontology.semantic.sql_attribute_suggester import (
                suggest_sql_attributes,
            )

            logger.info("=" * 60)
            logger.info("Suggesting SqlAttributes from query history…")
            logger.info("=" * 60)
            attr_count = suggest_sql_attributes(database_name)
            logger.info("New SqlAttribute nodes written: %d", attr_count)
        else:
            logger.info(
                "Skipping SqlAttributes from query history — "
                "sql_attributes_from_history_enabled is off"
            )

        later_stage = "bridge-table SqlAttribute construction"
        bridge_table_count = 0
        if incomplete_fk_targets:
            logger.info("Deferring bridge tables until FK inference can run")
        elif is_flag_enabled("bridge_tables_enabled"):
            logger.info("=" * 60)
            logger.info("Building bridge tables sql attributes")
            logger.info("=" * 60)
            bridge_table_count = build_bridge_tables_sql_attributes(database_name)
            logger.info("Bridge tables built: %d", bridge_table_count)
        else:
            logger.info("Skipping bridge tables — bridge_tables_enabled is off")

        later_stage = "ColumnAttribute description"
        described_count = 0
        if is_flag_enabled("description_generation_enabled"):
            logger.info("=" * 60)
            logger.info("Describing ColumnAttributes…")
            logger.info("=" * 60)
            described_count = describe_column_attributes(database_name)
            logger.info("ColumnAttributes described: %d", described_count)
        else:
            logger.info(
                "Skipping ColumnAttribute descriptions — "
                "description_generation_enabled is off"
            )
    except RefreshLockLost:
        raise
    except Exception as later_error:
        if table_failure is not None:
            logger.exception(
                "Semantic post-processing failed during %s after %d table "
                "compilation failure(s); remaining stages were skipped",
                later_stage,
                len(table_failure.failed_tables),
            )
            # Preserve the partial table count for the scheduler and retain
            # the post-processing failure as the chained cause.
            raise table_failure from later_error
        raise
    finally:
        # unmatched-FK can create a fallback Term after the table-by-table pass.
        # Read the database at the end of the complete Term-producing sequence.
        _report_fallback_terms(database_name)

    # One line carrying every stage's result. Until now the last thing a
    # completed compilation logged was the bridge-table count, which is a stage
    # result and not a verdict — there was no way to tell a finished run from one
    # that died after the bridge-table stage. Every stage above propagates its
    # exceptions, so reaching this means every stage completed -- but only a
    # pass with no failed or deferred table is a full success.
    if table_failure is not None:
        verdict, level = (
            f"with {len(table_failure.failed_tables)} failed table(s)",
            logging.ERROR,
        )
    elif deferred_embeddings:
        verdict, level = "with incomplete semantic vectors", logging.WARNING
    else:
        verdict, level = "successfully", logging.INFO
    logger.info("=" * 60)
    logger.log(
        level,
        "Semantic calculation finished %s (database=%r) — "
        "%d table(s), %d term family(ies), %d extension table(s), "
        "%d semantic FK edge(s), %d unmatched FK column(s) attached, "
        "%d SqlAttribute(s), %d bridge table(s), "
        "%d ColumnAttribute(s) described in %.1fs",
        verdict,
        database_name,
        count,
        family_count,
        extension_count,
        fk_count,
        unmatched_count,
        attr_count,
        bridge_table_count,
        described_count,
        time.monotonic() - started,
    )
    logger.info("=" * 60)

    if table_failure is not None:
        raise table_failure
    return count
