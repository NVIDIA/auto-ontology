// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { getPrisma } from '@/lib/prisma';
import { readFlag, type FeatureFlagKey } from '@/lib/featureFlags';

/** Key in the `configurations` table written by Settings > Agent Settings. */
export const VISUALIZATION_ENABLED_KEY = 'visualization_enabled';

/**
 * Key written by the SQL Query Timeout field on Settings > Agent Settings. Its
 * default, bounds and parser live in `@/lib/sqlQueryTimeout`, which is free of
 * Prisma so the settings page and the OpenAPI generator can import them.
 */
export const SQL_QUERY_TIMEOUT_SECONDS_KEY = 'sql_query_timeout_seconds';

/** Key written by the Distinct Value Scanning toggle on Settings > Semantic Compilation. */
export const DISTINCT_VALUE_PROBING_ENABLED_KEY = 'distinct_value_probing_enabled';

/** Key written by the PII Detection toggle on Settings > PII Settings. */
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
