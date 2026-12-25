// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';
import { withTagAuthors } from '@/lib/tagAuthors';

// One uploaded file and its status (admin only). The identity goes down because
// an app chat's memory is visible only to its owner.
export const GET = withPermission({ conversationUpload: ['read'] })(async (req, { user }) =>
	withTagAuthors(await proxyToBackend(req, { userId: user.id })),
);

// documentsApi.delete — remove a document with its text and vectors, or a
// conversation with its turns, graph and vectors, and the scope when nothing
// else uses it (admin only).
export const DELETE = withPermission({ conversationUpload: ['manage'] })((req, { user }) =>
	proxyToBackend(req, { userId: user.id }),
);
