// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from 'react';
import { redirect } from 'next/navigation';
import { ZONES_UI_ENABLED } from '@/lib/zonesUi';

// Zones are hidden for now. Dropping the nav entry is not enough: a bookmark or
// a typed URL would still open the page, so send it to the first visible section.
export default function ZonesSettingsLayout({ children }: { children: ReactNode }) {
	if (!ZONES_UI_ENABLED) {
		redirect('/settings/tags');
	}
	return children;
}
