// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// slackApi.setEnabled / remove (admin only).
export const PATCH = withPermission({ slackConnection: ['manage'] })((req, { user }) =>
	proxyToBackend(req, { userId: user.id }),
);
export const DELETE = withPermission({ slackConnection: ['manage'] })((req, { user }) =>
	proxyToBackend(req, { userId: user.id }),
);
