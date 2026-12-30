# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""API route handlers for what the Supplements' digests added to the layer.

The Supplements themselves are Prisma's ``frontend.acronyms``, written by the
frontend; this reads what the semantic compile derived from them.
"""

from __future__ import annotations

from fastapi import APIRouter

from auto_ontology.dal import supplements as dal
from auto_ontology.server.responses import SupplementEnrichmentListResponse

router = APIRouter()


@router.get("/supplements/enrichments", response_model=SupplementEnrichmentListResponse)
def list_supplement_enrichments() -> dict:
    """Return, per digested Supplement, the pages its digest enriched.

    A Supplement appears once its digest left a note or wrote a SQL attribute
    in some database; the lists name the Terms, ColumnAttributes and
    SqlAttributes that show or are that output, and the catalog tables and
    columns it noted, with the ids each page is addressed by.
    """
    enrichments = dal.fetch_supplement_enrichments()
    return {"data": enrichments, "count": len(enrichments)}
