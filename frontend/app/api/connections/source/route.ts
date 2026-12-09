// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// connectionsApi.isEnvSource — whether connections come from env config.
export const GET = withPermission({ connection: ['read'] })((req) => proxyToBackend(req));

// A file such as source.sqlite has this literal route as its connection URL.
export { DELETE, PUT } from '../[database_name]/route';
