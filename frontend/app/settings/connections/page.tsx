// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { connectionsApi } from '@/api/connections';
import { ConnectionsView } from '@/components/connectionsPage/ConnectionsView';
import { EnvConnectionsSection } from '@/components/connectionsPage/EnvConnectionsSection';
import { readConnectionsEnvSource } from '@/lib/server/connections';

export default async function ConnectionsSettingsPage() {
	const envManaged = await readConnectionsEnvSource();
	const envConnections = envManaged === true ? await connectionsApi.getEnv() : null;

	return (
		<main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto bg-surface-system p-10">
			<div className="mx-auto flex w-full max-w-[900px] flex-1 flex-col">
				<ConnectionsView
					envSection={
						// A list that could not be read is left out rather than shown as an error row.
						envConnections && !envConnections.error ? (
							<EnvConnectionsSection connectionStrings={envConnections.data} />
						) : null
					}
				/>
			</div>
		</main>
	);
}
