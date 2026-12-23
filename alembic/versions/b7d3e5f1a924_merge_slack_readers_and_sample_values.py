# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge Slack channel readers and column sample values heads

Revision ID: b7d3e5f1a924
Revises: aae383cd5250, c4e7a2d9b815
Create Date: 2026-12-23 12:30:00.000000

"""

revision: str = "b7d3e5f1a924"
down_revision: tuple[str, str] = ("aae383cd5250", "c4e7a2d9b815")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
