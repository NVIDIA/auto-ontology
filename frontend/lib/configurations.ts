// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { getPrisma } from '@/lib/prisma';
import { FEATURE_FLAG_DEFAULTS, readFlag, type FeatureFlagKey } from '@/lib/featureFlags';

/** Key in the `configurations` table written by Settings > Configuration. */
export const VISUALIZATION_ENABLED_KEY = 'visualization_enabled';

/**
 * Key written by the SQL Query Timeout field on Settings > Configuration. Its
 * default, bounds and parser live in `@/lib/sqlQueryTimeout`, which is free of
 * Prisma so the settings page and the OpenAPI generator can import them.
 */
export const SQL_QUERY_TIMEOUT_SECONDS_KEY = 'sql_query_timeout_seconds';

/** Key written by the Distinct Column Sample Values toggle on Settings > Configuration. */
export const DISTINCT_VALUE_PROBING_ENABLED_KEY = 'distinct_value_probing_enabled';

/** Key written by the PII Detection toggle on Settings > Configuration. */
export const PII_DETECTION_ENABLED_KEY = 'pii_detection_enabled';

/**
 * Whether the registered flag `key` is on. A missing row falls back to the
 * registry default (`featureFlags.generated.ts`), so every flag reads the same
 * here as in the Python reader's `is_flag_enabled`.
 */
export async function isFlagEnabled(key: FeatureFlagKey): Promise<boolean> {
	const row = await getPrisma().configuration.findUnique({ where: { key } });
	return readFlag(key, row?.value);
}

/** Every registered flag's current value, resolved like `isFlagEnabled` in one query. */
export async function getAllFlags(): Promise<Record<FeatureFlagKey, boolean>> {
	const keys = Object.keys(FEATURE_FLAG_DEFAULTS) as FeatureFlagKey[];
	const rows = await getPrisma().configuration.findMany({ where: { key: { in: keys } } });
	const stored = new Map(rows.map((row) => [row.key, row.value]));
	return Object.fromEntries(keys.map((key) => [key, readFlag(key, stored.get(key))])) as Record<
		FeatureFlagKey,
		boolean
	>;
}
