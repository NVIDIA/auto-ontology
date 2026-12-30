// SPDX-FileCopyrightText: Copyright (c) 2026 deepinsight coder
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// Remove a connection but keep the data ingested from it (admin only). To remove
// the data as well, use DELETE instead, not afterwards: it finds nothing once the
// connection is detached. API only: the Connections page has no control for it.
export const POST = withPermission({ connection: ['manage'] })((req, { user }) =>
	proxyToBackend(req, { userId: user.id }),
);
