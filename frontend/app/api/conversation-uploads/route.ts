// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';
import { withTagAuthors } from '@/lib/tagAuthors';

// conversationUploadsApi.list — every uploaded conversation and its status
// (admin only). The uploaders come back resolved to names: the File Management
// page is the only reader, and it shows who uploaded each file. The identity
// goes down because an app chat's memory is listed only to its owner.
export const GET = withPermission({ conversationUpload: ['read'] })(async (req, { user }) =>
	withTagAuthors(await proxyToBackend(req, { userId: user.id })),
);

// conversationUploadsApi.upload — upload one conversation file into a memory
// scope (admin only): it writes memory that every chat on the scope reads. The
// identity goes down so the backend records the uploader.
export const POST = withPermission({ conversationUpload: ['manage'] })(async (req, { user }) =>
	withTagAuthors(await proxyToBackend(req, { userId: user.id })),
);
