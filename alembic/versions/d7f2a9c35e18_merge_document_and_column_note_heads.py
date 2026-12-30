# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge the document tables and column value note heads

Revision ID: d7f2a9c35e18
Revises: b5e3d07f41c9, a6c1e9d4f203
Create Date: 2026-12-30 10:00:00.000000

"""

revision: str = "d7f2a9c35e18"
down_revision: tuple[str, str] = ("b5e3d07f41c9", "a6c1e9d4f203")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
