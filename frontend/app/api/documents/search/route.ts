// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// The passages of the uploaded documents closest to a query, to check what an
// upload made searchable (admin only). For API callers; no page reads it.
export const GET = withPermission({ conversationUpload: ['read'] })((req, { user }) =>
	proxyToBackend(req, { userId: user.id }),
);
