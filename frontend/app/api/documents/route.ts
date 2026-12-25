// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';
import { withTagAuthors } from '@/lib/tagAuthors';

// documentsApi.list — one page of the uploaded files, documents and
// conversations alike, and their status (admin only), searched, filtered and
// ordered by the backend; the query string goes down as it came. The uploaders
// come back resolved to names: the File Management page is the only reader, and
// it shows who uploaded each file. App chats' memory is not listed.
export const GET = withPermission({ conversationUpload: ['read'] })(async (req, { user }) =>
	withTagAuthors(await proxyToBackend(req, { userId: user.id })),
);

// documentsApi.upload — upload one file into a memory scope (admin only): a
// document everyone on the scope can search, or a conversation transcript. The
// identity goes down so the backend records the uploader. The file is streamed
// through, which also needs this path left out of the matcher in proxy.ts.
export const POST = withPermission({ conversationUpload: ['manage'] })(async (req, { user }) =>
	withTagAuthors(await proxyToBackend(req, { userId: user.id, streamBody: true })),
);
