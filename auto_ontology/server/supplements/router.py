# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""API route handlers for what the Supplements' digests added to the layer.

The Supplements themselves are Prisma's ``frontend.acronyms``, written by the
frontend; this reads what the semantic compile derived from them, and lets a
person remove a note they reject.
"""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

from auto_ontology.dal import supplements as dal
from auto_ontology.semantic.supplements import reembed_tables, remove_supplement_note
from auto_ontology.server.responses import (
    IdResponse,
    SupplementEnrichmentListResponse,
    SupplementNoteListResponse,
)

router = APIRouter()


@router.get("/supplements/enrichments", response_model=SupplementEnrichmentListResponse)
def list_supplement_enrichments() -> dict:
    """Return, per digested Supplement, the pages its digest enriched.

    A Supplement appears once some database digested it, with empty lists
    when nothing it added is left, or while a note or SQL attribute of an
    earlier digest remains; the lists name the Terms, ColumnAttributes and
    SqlAttributes that show or are that output, and the catalog tables and
    columns it noted, with the ids each page is addressed by.
    """
    enrichments = dal.fetch_supplement_enrichments()
    return {"data": enrichments, "count": len(enrichments)}


@router.get("/supplements/notes", response_model=SupplementNoteListResponse)
def list_supplement_notes(
    table_id: str | None = Query(default=None, description="A table's own notes."),
    column_id: str | None = Query(default=None, description="A column's notes."),
) -> dict:
    """Return the Supplements' notes on one catalog table or column.

    Exactly one of *table_id* and *column_id* is given. A table's notes are
    those on the table and on its columns, these with ``column_name``.
    """
    if (table_id is None) == (column_id is None):
        raise HTTPException(
            status_code=422, detail="Give exactly one of table_id and column_id"
        )
    notes = (
        dal.fetch_supplement_notes_of_table(table_id)
        if table_id is not None
        else dal.fetch_supplement_notes_of_column(column_id)
    )
    return {"data": notes, "count": len(notes)}


@router.delete("/supplements/notes/{note_id}", response_model=IdResponse)
def delete_supplement_note(
    note_id: str,
    background: BackgroundTasks,
    page_id: str = Query(
        description=(
            "The node whose page the note is removed from: its table, or one "
            "of the table's Terms for a table note; its table, its column, or "
            "one of the column's ColumnAttributes for a column note."
        )
    ),
) -> dict:
    """Remove one note from one page, leaving it on its other pages.

    Removed from the last of its pages, the note is deleted. Either way it
    stays removed until its Supplement's text changes and is digested again.
    The Terms that embed the table's notes are re-embedded after the answer.
    404 when there is no such note, 422 when it does not show on that page.
    """
    try:
        removed = remove_supplement_note(note_id, page_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if removed is None:
        raise HTTPException(
            status_code=404, detail=f"Supplement note {note_id!r} not found"
        )
    background.add_task(reembed_tables, {removed["table_id"]})
    return {"data": {"id": note_id}}
