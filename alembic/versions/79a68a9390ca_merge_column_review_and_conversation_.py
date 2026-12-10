# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge column review and conversation upload build heartbeat heads

Revision ID: 79a68a9390ca
Revises: 311a13241714, 7a48e4e4fdf6
Create Date: 2026-12-09 14:20:46.491851

"""

revision: str = "79a68a9390ca"
down_revision: tuple[str, str] = ("311a13241714", "7a48e4e4fdf6")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
