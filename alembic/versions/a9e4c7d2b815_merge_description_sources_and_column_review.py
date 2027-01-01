# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge description sources and column review heads

Revision ID: a9e4c7d2b815
Revises: 311a13241714, f3d8b2c61a47
Create Date: 2026-12-09 14:20:00.000000

"""

revision: str = "a9e4c7d2b815"
down_revision: tuple[str, str] = ("311a13241714", "f3d8b2c61a47")
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade() -> None:
    """Join the two heads without changing the schema."""


def downgrade() -> None:
    """Restore the separate heads without changing the schema."""
