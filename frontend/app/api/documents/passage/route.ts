// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// The passage of a document that a chat answer cites. For everyone who uses
// chat, unlike document search: opening one takes the hash of its text, which
// only an answer or an admin's search gives out.
export const GET = withPermission({ chat: ['use'] })((req, { user }) =>
	proxyToBackend(req, { userId: user.id }),
);
