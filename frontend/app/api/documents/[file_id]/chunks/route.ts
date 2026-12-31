// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// The passages a document was split into, in reading order, to check what was
// read from the file (admin only). For API callers; no page reads it.
export const GET = withPermission({ conversationUpload: ['read'] })((req, { user }) =>
	proxyToBackend(req, { userId: user.id }),
);
