// SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// Remove only the connection version shown in the confirmation dialog.
export const DELETE = withPermission({ connection: ['manage'] })((req, { user }) =>
	proxyToBackend(req, { fileGrantUserId: user.id }),
);
