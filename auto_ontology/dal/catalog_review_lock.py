# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serialize certifications with source catalog publication, not extraction."""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Literal

import psycopg
from sqlalchemy import Text, func, literal
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store
from auto_ontology.infra.refresh_fence import (
    PUBLICATION_WRITE_NAMESPACE,
    RefreshLockLost,
    catalog_publication_fence,
)

_PUBLICATION_LOCK_NAMESPACE = 0x414F4350  # AOCP: Auto-Ontology catalog publication.
KEY_REVIEW_EXEMPTIONS = "key_review_exemptions"
KEY_REVIEW_SPANS = "key_review_spans"
KEY_REVIEW_BASELINE = "key_review_baseline"


class CatalogReviewConflict(RuntimeError):
    """A certification could not bind a stable catalog; retry the request."""


@contextmanager
def lock_catalog_publication(
    connection: psycopg.Connection, database_name: str
) -> Iterator[None]:
    """Keep certification out from checkpoint creation through reconciliation.

    Use the refresh's dedicated session: catalog writer threads and the
    reconciliation transaction need separate connections. Wait for in-flight
    certifications to commit before taking the catalog baseline.
    """
    key = (_PUBLICATION_LOCK_NAMESPACE, database_name)
    connection.execute("SELECT pg_advisory_lock(%s, hashtext(%s))", key)
    try:
        with catalog_publication_fence():
            yield
    finally:
        if not connection.closed:
            try:
                connection.execute("SELECT pg_advisory_unlock(%s, hashtext(%s))", key)
            except psycopg.Error as exc:
                raise RefreshLockLost(
                    f"Lost the catalog refresh lock for {database_name}"
                ) from exc


def lock_review_sources(database_names: Iterable[str]) -> None:
    """Keep the chosen catalogs stable until the certification commits.

    Called inside the certification transaction, before validating bindings.
    Do not wait with a pooled connection while catalog writers need the pool.
    """
    names = sorted(set(database_names))
    if not names:
        return
    rows = store().query_read(
        "SELECT name FROM unnest(CAST(:names AS text[])) AS name "
        "WHERE NOT pg_try_advisory_xact_lock_shared(:namespace, hashtext(name))",
        {"names": names, "namespace": _PUBLICATION_LOCK_NAMESPACE},
    )
    if not rows:
        # If the coordinator disconnected, its previously admitted publication
        # transaction may still be committing. The shared session-lock check
        # above prevents a new publication from entering while we check this.
        rows = store().query_read(
            """
            SELECT name FROM unnest(CAST(:names AS text[])) AS name
            WHERE EXISTS (
                SELECT 1 FROM pg_locks AS l
                WHERE l.locktype = 'advisory' AND l.granted AND l.objsubid = 2
                  AND l.database =
                      (SELECT oid FROM pg_database WHERE datname = current_database())
                  AND l.classid = CAST(:namespace AS oid)
                  AND l.objid = CAST((CAST(hashtext(name) AS bigint) & 4294967295) AS oid)
            )
            """,
            {"names": names, "namespace": PUBLICATION_WRITE_NAMESPACE},
        )
    if rows:
        raise CatalogReviewConflict(
            f"Catalog publication is in progress for {rows[0]['name']!r}. "
            "Retry certification after the refresh."
        )


def exempt_review_from_pending_key_check(
    database_names: Iterable[str],
    kind: Literal["column_attributes", "sql_attributes"],
    attr_id: str,
) -> None:
    """Record which published catalog a review acknowledges.

    A review with the shared lock can see a checkpoint only after its writer
    released the exclusive lock. The number of closed spans identifies the
    active span: the review covers this span and its predecessors, but not a
    later publication. The value commits with the review.
    """
    checkpoint = s.catalog_refresh_checkpoint
    exemptions = checkpoint.c.baseline[KEY_REVIEW_EXEMPTIONS]
    span = func.coalesce(
        func.jsonb_array_length(checkpoint.c.baseline[KEY_REVIEW_SPANS]), 0
    )
    # Shared attributes may touch several pending checkpoints. Lock checkpoint
    # rows in the same order in every certification transaction.
    for name in sorted(set(database_names)):
        store().query_write(
            checkpoint.update()
            .where(
                checkpoint.c.database_name == name,
                checkpoint.c.baseline.has_key(KEY_REVIEW_EXEMPTIONS),
            )
            .values(
                baseline=func.jsonb_set(
                    checkpoint.c.baseline,
                    literal([KEY_REVIEW_EXEMPTIONS, kind], ARRAY(Text)),
                    func.coalesce(exemptions[kind], literal({}, JSONB)).op("||")(
                        func.jsonb_build_object(literal(attr_id, Text), span)
                    ),
                )
            )
        )
