# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add supplement_note_hidden

The pages a person removed a Supplement's note from: a note shows on several
(a table note on its table's and its Terms' pages, a column note on its
table's, its column's and its ColumnAttributes'), and removing it from one
leaves the others.

Revision ID: b7d4e2a9c135
Revises: a6c1e9d4f203
Create Date: 2026-12-30 15:30:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "b7d4e2a9c135"
down_revision: Union[str, Sequence[str], None] = "a6c1e9d4f203"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "supplement_note_hidden",
        sa.Column(
            "note_id",
            sa.Text(),
            sa.ForeignKey("supplement_note.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("page_id", sa.Text(), primary_key=True),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("supplement_note_hidden")
