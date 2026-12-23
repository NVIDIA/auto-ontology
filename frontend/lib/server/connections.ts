// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Server reads of the connections API that more than one component makes in
 * the same render.
 *
 * Import these from server components only — `cache()` is React's per-request
 * memo, and it has nothing to memoize in a browser.
 */

import { cache } from 'react';

import { connectionsApi } from '@/api/connections';

/**
 * Whether connections come from `CONNECTION_STRINGS` rather than the UI.
 *
 * The Connections page picks its read-only view by it, and the Configuration
 * page treats it as "databases connected". `cache()` answers every caller in
 * one render pass from the same read, so two of them cannot disagree.
 */
export const readConnectionsEnvSource = cache(() => connectionsApi.isEnvSource());
