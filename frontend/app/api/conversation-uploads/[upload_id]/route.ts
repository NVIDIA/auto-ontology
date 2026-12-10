// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';
import { withTagAuthors } from '@/lib/tagAuthors';

// One uploaded conversation and its status (admin only).
export const GET = withPermission({ conversationUpload: ['read'] })(async (req) =>
	withTagAuthors(await proxyToBackend(req)),
);

// conversationUploadsApi.delete — remove the conversation's turns, graph and
// vectors, and its scope when nothing else uses it (admin only).
export const DELETE = withPermission({ conversationUpload: ['manage'] })((req, { user }) =>
	proxyToBackend(req, { userId: user.id }),
);
