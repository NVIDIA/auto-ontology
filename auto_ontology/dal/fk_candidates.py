# SPDX-FileCopyrightText: Copyright (c) 2026, souljoy
# SPDX-License-Identifier: Apache-2.0

"""Store and read the latest relationship screening decision per column."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.dal.schema import catalog_column, semantic_fk_candidate as candidates
from auto_ontology.dal.session import IN_QUERY_BATCH, store, write_transaction

if TYPE_CHECKING:
    from collections.abc import Sequence

    from auto_ontology.semantic.models import FkScreeningDecision


def replace_fk_screening_decisions(
    run_id: int, decisions: Sequence[FkScreeningDecision]
) -> None:
    """Replace this stage's results in bulk. A late older run cannot overwrite them."""
    # Stable lock order for overlapping runs. The index predicate is literal so
    # PostgreSQL can infer the partial index as the conflict target.
    rows = [
        {
            "column_id": decision.column_id,
            "run_id": run_id,
            "stage": "screening",
            "outcome": decision.outcome,
            "reason": decision.reason,
            "measurements": {"rationale": decision.rationale}
            if decision.rationale
            else {},
        }
        for decision in sorted(decisions, key=lambda decision: decision.column_id)
    ]
    if not rows:
        return
    with write_transaction():
        for offset in range(0, len(rows), IN_QUERY_BATCH):
            statement = insert(candidates).values(
                rows[offset : offset + IN_QUERY_BATCH]
            )
            proposed = statement.excluded
            store().query_write(
                statement.on_conflict_do_update(
                    index_elements=[candidates.c.column_id],
                    index_where=text("stage = 'screening'"),
                    set_={
                        "run_id": proposed.run_id,
                        "outcome": proposed.outcome,
                        "reason": proposed.reason,
                        "measurements": proposed.measurements,
                    },
                    where=candidates.c.run_id <= proposed.run_id,
                )
            )


def fetch_fk_screening_decisions(table_id: str) -> list[dict[str, Any]]:
    """Read the latest screening result for each assessed column in a table."""
    return store().query_read(
        select(
            candidates.c.column_id,
            catalog_column.c.name.label("column_name"),
            candidates.c.run_id,
            candidates.c.stage,
            candidates.c.outcome,
            candidates.c.reason,
            candidates.c.measurements,
        )
        .join(catalog_column, catalog_column.c.id == candidates.c.column_id)
        .where(catalog_column.c.table_id == table_id, candidates.c.stage == "screening")
        .order_by(catalog_column.c.ordinal_position, catalog_column.c.name)
    )
