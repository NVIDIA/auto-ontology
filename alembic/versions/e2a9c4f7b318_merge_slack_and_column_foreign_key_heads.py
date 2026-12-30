# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge Slack connector and column foreign key constraint heads

Revision ID: e2a9c4f7b318
Revises: b7d3e5f1a924, d81f3c6a2b47
Create Date: 2026-12-28 11:30:00.000000

"""

revision: str = "e2a9c4f7b318"
down_revision: tuple[str, str] = ("b7d3e5f1a924", "d81f3c6a2b47")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
