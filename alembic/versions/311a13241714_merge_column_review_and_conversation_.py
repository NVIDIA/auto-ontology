# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge column review and conversation upload heads

Revision ID: 311a13241714
Revises: 6d6520ce3847, b5ca55d25e55
Create Date: 2026-12-09 11:40:40.592294

"""

revision: str = "311a13241714"
down_revision: tuple[str, str] = ("6d6520ce3847", "b5ca55d25e55")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
