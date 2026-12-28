# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM chart recommendations for SQL results (client renders ResultChart specs)."""

from auto_ontology.retrieval.text_to_sql.visualization.analyze import (
    Visualization,
    analyze_and_visualize,
)

__all__ = ["Visualization", "analyze_and_visualize"]
