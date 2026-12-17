# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""add semantic fk review

Downgrading this revision is lossy: reviewed semantic FKs lose their
``reviewed`` method and attribution (``reviewed_by`` / ``reviewed_at``),
pending embedding-repair markers are dropped, and the older release's
semantic compilation may then delete attributes only a review protected.
The FK edges and their measured evidence survive. Because that loss is
silent otherwise, ``downgrade()`` refuses while reviewed rows or pending
markers exist unless the operator passes
``-x acknowledge_data_loss=1``. Supported rollback is restoring the
pre-upgrade backup or rolling forward; see DEPLOYMENT.md.

Revision ID: 56c2f2a8e15e
Revises: 16e650fb237e
Create Date: 2026-12-09

"""

from collections.abc import Sequence

from alembic import context, op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "56c2f2a8e15e"
down_revision: str | Sequence[str] | None = "16e650fb237e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_METHOD_CHECK = (
    "method IS NULL OR method IN "
    "('declared', 'llm_pick', 'value_confirmed', 'value_match', "
    "'meaning_judged', 'extension_key', 'reviewed')"
)


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "column__semantic_fk", sa.Column("reviewed_by", sa.Text(), nullable=True)
    )
    op.add_column(
        "column__semantic_fk",
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.drop_constraint(
        op.f("ck_column__semantic_fk_method_value"),
        "column__semantic_fk",
        type_="check",
    )
    op.create_check_constraint(
        op.f("ck_column__semantic_fk_method_value"),
        "column__semantic_fk",
        _METHOD_CHECK,
    )
    op.add_column(
        "column_attribute",
        sa.Column(
            "embedding_repair_pending",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )


def downgrade() -> None:
    """Downgrade schema, refusing silent loss of reviews.

    Reviewed edges and pending embedding-repair markers cannot be
    represented by the older schema, so downgrading drops them. Refuse
    while any exist unless the operator explicitly acknowledges the
    loss with ``-x acknowledge_data_loss=1``.
    """
    acknowledged = context.get_x_argument(as_dictionary=True).get(
        "acknowledge_data_loss"
    ) in {"1", "true", "yes"}
    if not acknowledged:
        if context.is_offline_mode():
            raise RuntimeError(
                "downgrading 56c2f2a8e15e drops reviewed semantic FK "
                "method/attribution and pending embedding-repair markers; "
                "pass -x acknowledge_data_loss=1 to proceed "
                "(offline mode cannot count existing rows)"
            )
        bind = op.get_bind()
        # Lock before counting so a review or pending marker written
        # between the count and the column drops cannot slip through.
        bind.execute(
            sa.text(
                "LOCK TABLE column__semantic_fk, column_attribute "
                "IN ACCESS EXCLUSIVE MODE"
            )
        )
        reviewed = bind.execute(
            sa.text(
                "SELECT count(*) FROM column__semantic_fk WHERE method = 'reviewed'"
            )
        ).scalar_one()
        pending = bind.execute(
            sa.text(
                "SELECT count(*) FROM column_attribute WHERE embedding_repair_pending"
            )
        ).scalar_one()
        if reviewed or pending:
            raise RuntimeError(
                "downgrading 56c2f2a8e15e would drop "
                f"{reviewed} reviewed semantic FK(s) and "
                f"{pending} pending embedding-repair marker(s); "
                "restore the pre-upgrade backup or roll forward instead, "
                "or pass -x acknowledge_data_loss=1 to proceed"
            )
    op.drop_constraint(
        op.f("ck_column__semantic_fk_method_value"),
        "column__semantic_fk",
        type_="check",
    )
    # A reviewed edge has no legacy method: convert it before the old
    # constraint returns, or the constraint rejects the row. The edge and
    # its measured evidence survive; only the review itself goes away with
    # the review columns below.
    op.execute("UPDATE column__semantic_fk SET method = NULL WHERE method = 'reviewed'")
    op.create_check_constraint(
        op.f("ck_column__semantic_fk_method_value"),
        "column__semantic_fk",
        "method IS NULL OR method IN "
        "('declared', 'llm_pick', 'value_confirmed', 'value_match', "
        "'meaning_judged', 'extension_key')",
    )
    op.drop_column("column__semantic_fk", "reviewed_at")
    op.drop_column("column__semantic_fk", "reviewed_by")
    op.drop_column("column_attribute", "embedding_repair_pending")
