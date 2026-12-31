// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// Suggested first questions for the empty chat, built by the backend from the
// connected semantic layer.
export const GET = withPermission({ chat: ['use'] })(async (req) => proxyToBackend(req));
