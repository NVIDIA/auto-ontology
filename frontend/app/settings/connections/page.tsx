// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { redirect } from 'next/navigation';
import { Icon, IconName } from '@/common/icons';
import { ConnectionsView } from '@/components/connectionsPage/ConnectionsView';
import { readConnectionsEnvSource } from '@/lib/server/connections';

export default async function ConnectionsSettingsPage() {
	// Connections from CONNECTION_STRINGS are fixed by config and cannot be
	// created, edited or removed here, which is why SettingsNav hides this
	// section. Hiding the link is not enough on its own: a bookmark or a typed
	// URL would still reach a page whose every action is a dead end.
	const envManaged = await readConnectionsEnvSource();
	if (envManaged === true) {
		redirect('/settings/zones');
	}

	return (
		<main className="min-h-0 min-w-0 flex-1 overflow-y-auto bg-surface-system px-7 pt-[100px] pb-6 sm:px-10 sm:pb-7">
			<div className="mx-auto w-full max-w-[900px] space-y-5">
				<div className="flex items-center gap-3">
					<Icon name={IconName.Connection} className="h-6 w-6 shrink-0 text-body" />
					<h1 className="text-xl font-semibold text-heading">Connections</h1>
				</div>
				<ConnectionsView />
			</div>
		</main>
	);
}
