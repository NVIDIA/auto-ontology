# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uploaded documents: parse, chunk, embed and search.

No model writes anything at ingest; the only model calls are the embedder and,
for pdf pages and pictures inside Office files, the page reader.
"""
