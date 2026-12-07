// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { redirect } from 'next/navigation';
import { ConnectionsView } from '@/components/connectionsPage/ConnectionsView';
import { readConnectionsEnvSource } from '@/lib/server/connections';
import { ZONES_UI_ENABLED } from '@/lib/zonesUi';

export default async function ConnectionsSettingsPage() {
	// Connections from CONNECTION_STRINGS are fixed by config and cannot be
	// created, edited or removed here, which is why SettingsNav hides this
	// section. Hiding the link is not enough on its own: a bookmark or a typed
	// URL would still reach a page whose every action is a dead end.
	const envManaged = await readConnectionsEnvSource();
	if (envManaged === true) {
		redirect(ZONES_UI_ENABLED ? '/settings/zones' : '/settings/tags');
	}

	return (
		<main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto bg-surface-system p-10">
			<div className="mx-auto flex w-full max-w-[900px] flex-1 flex-col">
				<ConnectionsView />
			</div>
		</main>
	);
}
