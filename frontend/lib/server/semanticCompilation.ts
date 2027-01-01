// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { buildGatewayHeaders } from './gatewayAuth';

const PYTHON_API_URL = process.env.PYTHON_API_URL ?? 'http://127.0.0.1:3001';

/**
 * Kick off a compilation run now; the ingestion service also starts its
 * scheduler on this call, so enabling takes effect without a restart.
 *
 * Best-effort: a save of `semantic_compilation_enabled` must still succeed if
 * the ingestion service is down, and the scheduler picks the flag up on its
 * next boot.
 */
export async function triggerSemanticCompilation(): Promise<void> {
	try {
		await fetch(`${PYTHON_API_URL}/api/semantic-compilation/trigger`, {
			method: 'POST',
			headers: { Accept: 'application/json', ...buildGatewayHeaders() },
		});
	} catch {
		// Swallowed on purpose; see above.
	}
}
