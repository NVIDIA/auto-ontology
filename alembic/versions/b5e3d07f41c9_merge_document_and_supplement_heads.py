# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge the document tables and supplement heads

Revision ID: b5e3d07f41c9
Revises: 8d2f5a7c90be, 4e8b1f0c6a27
Create Date: 2026-12-29 16:00:00.000000

"""

revision: str = "b5e3d07f41c9"
down_revision: tuple[str, str] = ("8d2f5a7c90be", "4e8b1f0c6a27")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
