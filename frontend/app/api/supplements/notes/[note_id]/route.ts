// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { withPermission } from '@/auth/with-auth';
import { proxyToBackend } from '@/auth/proxy-backend';

// Removing a note edits what a Supplement contributed, so it takes what editing one does.
export const DELETE = withPermission({ acronym: ['update'] })(async (req) => proxyToBackend(req));
