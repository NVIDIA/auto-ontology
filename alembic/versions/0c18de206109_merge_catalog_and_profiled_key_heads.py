# SPDX-FileCopyrightText: Copyright (c) 2026, Kiko0301.
# SPDX-License-Identifier: Apache-2.0

"""Merge catalog and profiled key heads

Revision ID: 0c18de206109
Revises: e2a9c4f7b318, e6dd22766900
Create Date: 2026-12-29 10:50:16.604862

"""

revision: str = "0c18de206109"
down_revision: tuple[str, str] = ("e2a9c4f7b318", "e6dd22766900")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two revision heads without further schema changes."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
