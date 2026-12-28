// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// slackApi.channels / choose (admin only). The identity goes down: the caller owns
// what the channel teaches.
export const GET = withPermission({ slackConnection: ['read'] })((req, { user }) =>
	proxyToBackend(req, { userId: user.id }),
);
export const POST = withPermission({ slackConnection: ['manage'] })((req, { user }) =>
	proxyToBackend(req, { userId: user.id }),
);
