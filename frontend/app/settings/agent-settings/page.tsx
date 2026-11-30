// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { requireAdmin } from '@/auth/auth-guards';
import { SQL_QUERY_TIMEOUT_SECONDS_KEY, isFlagEnabled } from '@/lib/configurations';
import { getPrisma } from '@/lib/prisma';
import { readSqlQueryTimeout } from '@/lib/sqlQueryTimeout';
import { AgentSettingsForm } from './AgentSettingsForm';

const AgentSettingsPage = async () => {
	await requireAdmin();
	// Fetch on the server so the toggle and the timeout render in the correct
	// state on first paint, with no client-side flash.
	const [isVisualizationEnabled, timeoutRow] = await Promise.all([
		isFlagEnabled('visualization_enabled'),
		getPrisma().configuration.findUnique({ where: { key: SQL_QUERY_TIMEOUT_SECONDS_KEY } }),
	]);
	return (
		<AgentSettingsForm
			initialVisualization={isVisualizationEnabled}
			initialTimeoutSeconds={readSqlQueryTimeout(timeoutRow?.value)}
		/>
	);
};

export default AgentSettingsPage;
