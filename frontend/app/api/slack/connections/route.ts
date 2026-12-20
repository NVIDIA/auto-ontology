// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// slackApi.connections / connect (admin only). The identity goes down: the backend
// records who connected the workspace.
export const GET = withPermission({ slackConnection: ['read'] })((req, { user }) =>
	proxyToBackend(req, { userId: user.id }),
);
export const POST = withPermission({ slackConnection: ['manage'] })((req, { user }) =>
	proxyToBackend(req, { userId: user.id }),
);
