// SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

export const POST = withPermission({ connection: ['manage'] })((req, { user }) =>
	proxyToBackend(req, { streamBody: true, fileGrantUserId: user.id }),
);

export const GET = withPermission({ connection: ['manage'] })((req, { user }) =>
	proxyToBackend(req, { fileGrantUserId: user.id }),
);

// A file such as uploads.sqlite has this literal route as its connection URL.
export { DELETE, PUT } from '../[database_name]/route';
