# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate saved SQL for a review, and give pre-tracking certifications one.

Kept apart from :mod:`auto_ontology.dal.sql_attribute_reviews`, which
:mod:`auto_ontology.dal.sql_attributes` imports: parsing needs that module's
error type and the catalog's schemas.
"""

import logging
from typing import Any

from auto_ontology.dal.catalog_review_lock import (
    CatalogReviewConflict,
    lock_review_sources,
)
from auto_ontology.dal.session import write_transaction
from auto_ontology.dal.sql_attribute_reviews import (
    lock_review_target,
    record_review,
    record_unreviewable,
    review_exists,
    review_sources,
    untracked_certified,
    untracked_certified_by_id,
)
from auto_ontology.dal.sql_attributes import SqlAttributeSqlError
from auto_ontology.server.sql_utils import get_dialects, get_schemas, validate_sql

logger = logging.getLogger(__name__)


def _single_source(sources: list[tuple[str, str | None]]) -> tuple[str, str | None]:
    if len(sources) > 1:
        raise ValueError(
            "The same SQL text is linked to tables in more than one source "
            f"({', '.join(name for name, _ in sources)}), so the source to "
            "review it against is ambiguous. Change the SQL text, for example "
            "by qualifying its tables with their schema, then certify it again."
        )
    if not sources:
        raise ValueError("Review requires SQL linked to one catalog source")
    return sources[0]


def _validate(expression: str, dialects: list[str], schemas: dict) -> Any:
    query = validate_sql(expression, dialects, schemas)
    # A review records every table the SQL reads, so one the catalog lacks
    # would leave the bindings incomplete.
    if query.unresolved_tables:
        raise SqlAttributeSqlError(
            "SQL references tables the catalog does not have: "
            f"{', '.join(query.unresolved_tables)}. Use the tables of its source; "
            "if the source schema changed, re-ingest it first."
        )
    return query


def validate_for_review(attr_id: str, expression: str | None) -> tuple[str, str, Any]:
    """Lock publication before reading the catalog to parse the saved SQL."""
    if not expression:
        raise ValueError("Review requires SQL linked to one catalog source")
    sources = review_sources(attr_id, expression)
    database_name, dialect = _single_source(sources)
    lock_review_sources([database_name])
    # Source discovery preceded the publication lock; a refresh that finished
    # in between may have removed the statement links used to pick this source.
    if review_sources(attr_id, expression) != sources:
        raise CatalogReviewConflict(
            "The SQL's catalog source changed while it was being reviewed. "
            "Retry certification."
        )
    query = _validate(
        expression,
        [dialect] if dialect else get_dialects(database_name),
        get_schemas(database_name),
    )
    return expression, database_name, query


def backfill_reviews(
    database_name: str, *, flag_invalid: bool, retry: list[str] | None = None
) -> dict[str, list[str]]:
    """Record a baseline for certified SQL of *database_name* that predates reviews.

    Run before a refresh writes the catalog, so the bindings captured are
    those the certification has been served against so far, and the refresh
    that follows can tell what it changed.

    SQL that does not validate is flagged incompatible only with
    *flag_invalid*; otherwise it is left untracked and reported as deferred.
    The refresh may be what adds the table it lacks, so the pass before it
    defers and the pass after it, against the refreshed catalog, flags. That
    pass gets the deferred ids as *retry*: a refresh that drops the table
    also cascades away the links it would otherwise find them by.

    SQL linked to more than one source is invalid as above when it fails
    against any of them. When it validates against all of them it stays
    untracked and is reported as skipped, as one review cannot bind several
    sources and it could not be certified now.

    An attribute that fails otherwise is logged and reported as failed, so it
    does not stop the rest; the next refresh retries it.

    Returns ``{"recorded": [...], "flagged": [...], "deferred": [...],
    "skipped": [...], "failed": [...]}``.
    """
    result: dict[str, list[str]] = {
        "recorded": [],
        "flagged": [],
        "deferred": [],
        "skipped": [],
        "failed": [],
    }
    rows = untracked_certified(database_name)
    found = {row["id"] for row in rows}
    rows += untracked_certified_by_id(
        [attr_id for attr_id in retry or () if attr_id not in found], database_name
    )
    # Loaded once per source rather than per attribute: a catalog snapshot is
    # the whole source's tables and columns.
    catalogs: dict[str, tuple[list[str], dict]] = {}
    for row in rows:
        try:
            outcome = _backfill_one(row, catalogs, flag_invalid=flag_invalid)
        except Exception:  # noqa: BLE001 — one attribute must not stop the rest
            logger.exception(
                "Could not record a review baseline for SQL attribute %s", row["id"]
            )
            outcome = "failed"
        if outcome is not None:
            result[outcome].append(row["id"])
    return result


def _catalog(
    source_name: str, catalogs: dict[str, tuple[list[str], dict]]
) -> tuple[list[str], dict]:
    if source_name not in catalogs:
        catalogs[source_name] = (
            get_dialects(source_name),
            get_schemas(source_name),
        )
    return catalogs[source_name]


def _validate_everywhere(
    expression: str,
    sources: list[tuple[str, str | None]],
    catalogs: dict[str, tuple[list[str], dict]],
) -> Any:
    """Parse *expression* against each of *sources*; the parse when there is one.

    Raises ``SqlAttributeSqlError`` when it fails against any of them: the
    statement is shared by text, so a definition linked to a source it no
    longer fits may be served for that source. Raises ``ValueError`` when it
    validates against several, as one review cannot bind them all.
    """
    queries = []
    for source_name, dialect in sources:
        source_dialects, schemas = _catalog(source_name, catalogs)
        queries.append(
            _validate(expression, [dialect] if dialect else source_dialects, schemas)
        )
    if len(queries) > 1:
        raise ValueError("SQL validates against more than one of its sources")
    return queries[0]


def _backfill_one(
    row: dict[str, Any],
    catalogs: dict[str, tuple[list[str], dict]],
    *,
    flag_invalid: bool,
) -> str | None:
    """Baseline one untracked attribute; the :func:`backfill_reviews` key it lands in.

    ``None`` when a review appeared meanwhile and nothing was written.
    """
    attr_id, expression = row["id"], row["expression"]
    # A refresh that drops the tables of the source the row was found in
    # cascades its links away, leaving only other sources' links, if any. That
    # source is still validated, or SQL it no longer fits would be recorded
    # against the others alone.
    sources = review_sources(attr_id, expression)
    if row["database_name"] not in {name for name, _ in sources}:
        sources.append((row["database_name"], None))
    try:
        query = _validate_everywhere(expression, sources, catalogs)
    except ValueError:
        return "skipped"
    except SqlAttributeSqlError:
        if not flag_invalid:
            return "deferred"
        if record_unreviewable(
            attr_id, expression, row["database_id"], row["database_name"]
        ):
            return "flagged"
        return None
    try:
        with write_transaction():
            locked = lock_review_target(attr_id)
            if locked is None or locked["expression"] != expression:
                return "skipped"
            # A review written since discovery is newer than this baseline,
            # and replacing it would clear a flag a refresh just set.
            if review_exists(attr_id):
                return None
            record_review(
                attr_id, expression, query.get_tables_ids(), query.get_column_ids()
            )
    except (SqlAttributeSqlError, ValueError):
        if not flag_invalid:
            return "deferred"
        if record_unreviewable(
            attr_id, expression, row["database_id"], row["database_name"]
        ):
            return "flagged"
        return None
    return "recorded"
