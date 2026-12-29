# SPDX-License-Identifier: Apache-2.0

"""Merge the Hologres connector type and Slack migration histories."""

revision = "a8c2f620492b"
down_revision = ("183e7af496e2", "e2a9c4f7b318")
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Join both heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
