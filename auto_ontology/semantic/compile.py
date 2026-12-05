# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified entry point for semantic layer compilation."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import time

from auto_ontology.dal.terms import fetch_fallback_term_names_for_database
from auto_ontology.infra.feature_flags import is_flag_enabled
from auto_ontology.semantic.attribute_descriptions import describe_column_attributes
from auto_ontology.semantic.bridge_tables import build_bridge_tables_sql_attributes
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.domain import DomainSummary, load_domain_summary
from auto_ontology.semantic.embed import (
    build_semantic_embedder,
    embed_semantic_database,
)
from auto_ontology.semantic.extension_tables import resolve_extension_tables
from auto_ontology.semantic.semantic_fk import resolve_semantic_fks
from auto_ontology.semantic.term_families import resolve_term_families
from auto_ontology.semantic.unmatched_fks import attach_unmatched_fk_columns

from auto_ontology.semantic.pipeline import (
    TableCompilationError,
    compile_semantic_layer,
)
from auto_ontology.utils.llm_invoke import limit_inflight, structured_cooldown_scope

logger = logging.getLogger(__name__)

# Semantic compilation runs tables in parallel and fans out again within each,
# so its request rate is a product rather than a sum and can outrun what the
# endpoint will serve -- previously seen as HTTP 503 ResourceExhausted. The
# bound lives here, applied for the duration of a compilation, rather than at
# the shared invoke call site where it also throttled callers that already
# limit their own concurrency.
SEMANTIC_LLM_MAX_INFLIGHT = int(os.environ.get("SEMANTIC_LLM_MAX_INFLIGHT", "6"))
_FALLBACK_TERM_LOG_LIMIT = 20


@dataclass(frozen=True)
class SemanticRunResult:
    """A completed database pass and the model work it could not finish."""

    tables_compiled: int
    partial_failures: int = 0
    failure_detail: str = ""

    @property
    def complete(self) -> bool:
        return self.partial_failures == 0


def _report_fallback_terms(database_name: str) -> list[str]:
    """Name stored placeholders after every stage that can create a Term."""
    try:
        fallback_terms = fetch_fallback_term_names_for_database(database_name)
    except Exception:
        # A summary, never a reason to fail the compilation it describes.
        logger.warning("Could not count placeholder Terms", exc_info=True)
        return []
    if fallback_terms:
        displayed_terms = fallback_terms[:_FALLBACK_TERM_LOG_LIMIT]
        remaining = len(fallback_terms) - len(displayed_terms)
        logger.warning(
            "%d placeholder Term(s) stored where a model step failed: %s%s",
            len(fallback_terms),
            displayed_terms,
            f" and {remaining} more" if remaining else "",
        )
    return fallback_terms


def run_semantic_compilation(
    database_name: str,
    *,
    domain_summary: DomainSummary | None = None,
) -> SemanticRunResult:
    """Compile semantic taxonomy, embed all nodes into the VDB, then resolve FK edges.

    Returns the table count and any exhausted model stages. Raises
    :class:`~auto_ontology.semantic.pipeline.TableCompilationError` when any
    table failed, after the later stages have run over the tables that did
    compile.
    """
    with (
        limit_inflight(SEMANTIC_LLM_MAX_INFLIGHT),
        structured_cooldown_scope(f"semantic:{database_name}"),
    ):
        return _run_semantic_compilation(database_name, domain_summary=domain_summary)


def _run_semantic_compilation(
    database_name: str,
    *,
    domain_summary: DomainSummary | None = None,
) -> SemanticRunResult:
    """Body of :func:`run_semantic_compilation`, run under the concurrency bound."""
    summary = domain_summary or load_domain_summary(database_name)

    started = time.monotonic()
    embedder = build_semantic_embedder(database_name, reset=False)

    logger.info("=" * 60)
    logger.info(
        "Semantic compilation (database=%r)",
        database_name,
    )
    logger.info("=" * 60)

    # A failed table must fail the pass, but the stages below still run: they
    # build on the tables that did compile. The error is re-raised once those
    # stages are done (or skipped by a cancellation). A failed table is retried
    # on the next pass only if it has no Term; see TableCompilationError.
    table_failure: TableCompilationError | None = None
    partial_failures = 0
    failure_detail: list[str] = []
    fallback_term_names: list[str] = []
    try:
        count = compile_semantic_layer(
            database_name,
            domain_summary=summary,
            embedder=embedder,
        )
    except TableCompilationError as exc:
        table_failure = exc
        count = exc.compiled

    logger.info("=" * 60)
    logger.info("Semantic compilation finished — %d table visits", count)
    logger.info("=" * 60)

    # Tables that already had Terms were deliberately skipped above, but their
    # source-owned sample values may have changed during ingest. Refresh the
    # embodied semantic layer by id without recompiling or replacing curated
    # Terms.
    if not is_cancelled():
        try:
            refreshed = embed_semantic_database(database_name)
            logger.info("Semantic value vectors refreshed: %d", refreshed)
        except Exception:
            logger.warning(
                "Could not refresh existing semantic value vectors for %s",
                database_name,
                exc_info=True,
            )

    # The stages below are the long tail — FK resolution alone has run
    # past 300s on one database — and none of them is required for the Terms
    # just written to be usable. A cancelled pass skips straight to the summary
    # rather than spending minutes on work nobody is waiting for.
    if is_cancelled():
        fallback_term_names = _report_fallback_terms(database_name)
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
        return SemanticRunResult(count, partial_failures, "; ".join(failure_detail))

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
        fk_count = resolve_semantic_fks(database_name)
        logger.info("Semantic FK edges created: %d", fk_count)

        later_stage = "unmatched FK attachment"
        logger.info("=" * 60)
        logger.info("Attaching unmatched FK columns…")
        logger.info("=" * 60)
        unmatched_count = attach_unmatched_fk_columns(
            database_name, embedder, domain_summary=summary
        )
        logger.info("Unmatched FK columns attached: %d", unmatched_count)

        later_stage = "SqlAttribute suggestion"
        attr_count = 0
        if is_flag_enabled("sql_attributes_from_history_enabled"):
            from auto_ontology.semantic.sql_attribute_suggester import (
                suggest_sql_attributes,
            )

            logger.info("=" * 60)
            logger.info("Suggesting SqlAttributes from query history…")
            logger.info("=" * 60)
            attr_run = suggest_sql_attributes(database_name)
            attr_count = attr_run.written
            logger.info("New SqlAttribute nodes written: %d", attr_count)
            if attr_run.failed_terms:
                partial_failures += attr_run.failed_terms
                failure_detail.append(
                    f"{attr_run.failed_terms} SqlAttribute term(s) failed: "
                    + ", ".join(attr_run.failed_term_names[:20])
                )
            elif attr_run.cancelled:
                partial_failures += 1
                failure_detail.append(
                    "SqlAttribute suggestions deferred for the rest of this pass "
                    "after the LLM endpoint entered its rate-limit cooldown"
                )
        else:
            logger.info(
                "Skipping SqlAttributes from query history — "
                "sql_attributes_from_history_enabled is off"
            )

        later_stage = "bridge-table SqlAttribute construction"
        bridge_table_count = 0
        if is_flag_enabled("bridge_tables_enabled"):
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
            description_run = describe_column_attributes(database_name)
            described_count = description_run.written
            logger.info("ColumnAttributes described: %d", described_count)
            if description_run.failed_batches:
                partial_failures += description_run.failed_attributes
                failure_detail.append(
                    f"{description_run.failed_batches} description batch(es) failed "
                    f"for {description_run.failed_attributes} attribute(s): "
                    + ", ".join(description_run.failed_names[:20])
                )
        else:
            logger.info(
                "Skipping ColumnAttribute descriptions — "
                "description_generation_enabled is off"
            )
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
        fallback_term_names = _report_fallback_terms(database_name)

    if fallback_term_names:
        partial_failures += len(fallback_term_names)
        failure_detail.append(
            f"{len(fallback_term_names)} placeholder Term(s) require retry: "
            + ", ".join(fallback_term_names[:20])
        )

    # One line carrying every stage's result. Until now the last thing a
    # completed compilation logged was the bridge-table count, which is a stage
    # result and not a verdict — there was no way to tell a finished run from one
    # that died after the bridge-table stage. Every stage above propagates its
    # exceptions, so reaching this means every stage completed -- but only a
    # pass with no failed table is a success.
    if table_failure is not None:
        verdict = f"with {len(table_failure.failed_tables)} failed table(s)"
    elif partial_failures:
        verdict = f"partially: {partial_failures} unfinished model item(s)"
    else:
        verdict = "successfully"
    log_level = (
        logging.INFO
        if table_failure is None and not partial_failures
        else logging.WARNING
        if partial_failures and table_failure is None
        else logging.ERROR
    )
    logger.info("=" * 60)
    logger.log(
        log_level,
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
    if failure_detail:
        logger.warning("Semantic partial failures: %s", "; ".join(failure_detail))
    logger.info("=" * 60)

    if table_failure is not None:
        raise table_failure
    return SemanticRunResult(count, partial_failures, "; ".join(failure_detail))
