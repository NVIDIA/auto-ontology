// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// What each Supplement's digest enriched: the Terms, ColumnAttributes,
// SqlAttributes, tables and columns the Supplements list links to.
export const GET = withPermission({ acronym: ['read'] })(async (req) => proxyToBackend(req));
