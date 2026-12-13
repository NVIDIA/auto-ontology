// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// datasources.getCatalogRefreshes — what the latest catalog refreshes of a source changed.
export const GET = withPermission({ catalog: ['read'] })((req) => proxyToBackend(req));
