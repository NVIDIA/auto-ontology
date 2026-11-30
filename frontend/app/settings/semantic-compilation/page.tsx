// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { connectionsApi } from '@/api/connections';
import { requireAdmin } from '@/auth/auth-guards';
import { isFlagEnabled } from '@/lib/configurations';
import { readConnectionsEnvSource } from '@/lib/server/connections';
import { SemanticCompilationForm } from './SemanticCompilationForm';

const SemanticCompilationPage = async () => {
	await requireAdmin();
	// Fetch on the server so the toggles (and the connected-database hint)
	// render in the correct state on first paint, with no client-side flash.
	const [isSemanticCompilationEnabled, isDistinctValueProbingEnabled, connections, isEnvSource] =
		await Promise.all([
			isFlagEnabled('semantic_compilation_enabled'),
			isFlagEnabled('distinct_value_probing_enabled'),
			connectionsApi.getAll(),
			readConnectionsEnvSource(),
		]);
	// `connections.count` only reflects UI-managed connections (stored on the
	// catalog database row / Vault) — it's always 0 when connections instead
	// come from CONNECTION_STRINGS, since that path never writes either. Treat
	// env-managed mode as "databases connected" too, otherwise this would tell
	// an operator to "connect a data source" they already configured.
	const hasDatabases = (!connections.error && connections.count > 0) || isEnvSource === true;
	return (
		<SemanticCompilationForm
			initialEnabled={isSemanticCompilationEnabled}
			// Resolved through the registry reader so this first paint cannot
			// disagree with the ingestion service about what the stored value
			// (or its absence) means.
			initialProbingEnabled={isDistinctValueProbingEnabled}
			hasDatabases={hasDatabases}
		/>
	);
};

export default SemanticCompilationPage;
