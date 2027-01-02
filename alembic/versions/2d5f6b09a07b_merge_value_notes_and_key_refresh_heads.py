# SPDX-FileCopyrightText: Copyright (c) 2026, Kiko0301.
# SPDX-License-Identifier: Apache-2.0

"""Merge value notes and key refresh heads

Revision ID: 2d5f6b09a07b
Revises: a6c1e9d4f203, d5d901336c17
Create Date: 2026-12-31 11:08:26.065967

"""

revision: str = "2d5f6b09a07b"
down_revision: tuple[str, str] = ("a6c1e9d4f203", "d5d901336c17")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two revision heads without further schema changes."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
