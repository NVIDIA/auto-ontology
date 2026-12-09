// SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// Read a previous removal outcome without issuing another delete.
export const GET = withPermission({ connection: ['manage'] })((req, { user }) =>
	proxyToBackend(req, { fileGrantUserId: user.id }),
);
