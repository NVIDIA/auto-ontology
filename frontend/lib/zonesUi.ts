// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Whether zones are shown anywhere in the UI: the Settings page and nav entry,
 * and the Zones rows and sections on terms, attributes and the exploration
 * graph. Off for now. Only the UI is hidden; the API routes, types and data
 * layer are untouched, so flipping this back on restores everything.
 */
export const ZONES_UI_ENABLED = false;
