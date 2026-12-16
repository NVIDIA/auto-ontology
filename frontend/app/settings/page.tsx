// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { redirect } from 'next/navigation';

// Settings is admin-only (enforced by layout.tsx). Connections is always in the
// nav — read-only when it comes from CONNECTION_STRINGS — so land there.
export default function SettingsPage() {
	redirect('/settings/connections');
}
