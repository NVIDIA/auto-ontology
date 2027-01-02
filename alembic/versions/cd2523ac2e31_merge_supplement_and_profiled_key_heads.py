# SPDX-FileCopyrightText: Copyright (c) 2027, Kiko0301.
# SPDX-License-Identifier: Apache-2.0

"""Merge supplement and profiled key heads

Revision ID: cd2523ac2e31
Revises: b7d4e2a9c135, 2d5f6b09a07b
Create Date: 2027-01-02 11:20:46.171635

"""

revision: str = "cd2523ac2e31"
down_revision: tuple[str, str] = ("b7d4e2a9c135", "2d5f6b09a07b")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two revision heads without further schema changes."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
