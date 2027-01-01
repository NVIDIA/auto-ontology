// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// connectionsApi.getEnv — CONNECTION_STRINGS entries with credentials masked.
export const GET = withPermission({ connection: ['read'] })((req) => proxyToBackend(req));
