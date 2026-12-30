# SPDX-License-Identifier: Apache-2.0

"""Merge the Hologres and column value notes migration histories."""

revision = "98825b14cf2f"
down_revision = ("a8c2f620492b", "a6c1e9d4f203")
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Join both heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
