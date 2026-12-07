// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Feature-flag reader backed by the registry in `featureFlags.generated.ts`,
 * which is generated from `auto_ontology/infra/feature_flags.json`. Each flag
 * carries its own default there, so callers never pass one.
 *
 * Kept free of Prisma and Next-runtime imports so client components and the
 * OpenAPI generator can import it.
 */

import {
	FEATURE_FLAG_DEFAULTS,
	FEATURE_FLAG_ENV_ALIASES,
	type FeatureFlagKey,
} from '@/lib/featureFlags.generated';

export {
	FEATURE_FLAG_DEFAULTS,
	FEATURE_FLAG_DETAILS,
	FEATURE_FLAG_ENV_ALIASES,
} from '@/lib/featureFlags.generated';
export type { FeatureFlagDetails, FeatureFlagKey } from '@/lib/featureFlags.generated';

/** Whether `key` names a registered flag; narrows untrusted input such as a request body. */
export function isFeatureFlagKey(key: unknown): key is FeatureFlagKey {
	return typeof key === 'string' && Object.hasOwn(FEATURE_FLAG_DEFAULTS, key);
}

const ENV_TRUE = new Set(['1', 'true', 'yes', 'on']);
const ENV_FALSE = new Set(['0', 'false', 'no', 'off']);

function readEnvFlag(name: string): boolean | undefined {
	const raw = process.env[name]?.trim().toLowerCase();
	if (raw === undefined) return undefined;
	if (ENV_TRUE.has(raw)) return true;
	if (ENV_FALSE.has(raw)) return false;
	return undefined;
}

/**
 * Resolve a registered flag the way `is_flag_enabled` in
 * `auto_ontology/infra/feature_flags.py` does, first decision wins:
 *
 * 1. the stored `configurations` value, if it is `"true"` / `"false"`
 *    (trimmed, case-insensitive);
 * 2. the env var named after the key in upper case, if it is
 *    `1/true/yes/on` or `0/false/no/off`;
 * 3. the registry default.
 *
 * Both layers must resolve the same way or they disagree about a flag. The env
 * step only sees the variable on the server; the frontend container gets the
 * same environment as the backend.
 */
export function readFlag(key: FeatureFlagKey, value: string | null | undefined): boolean {
	const stored = value?.trim().toLowerCase();
	if (stored === 'true') return true;
	if (stored === 'false') return false;

	const fromEnv = readEnvFlag(key.toUpperCase());
	if (fromEnv !== undefined) return fromEnv;
	const alias = FEATURE_FLAG_ENV_ALIASES[key];
	const aliasValue = alias == null ? undefined : process.env[alias]?.trim().toLowerCase();
	if (aliasValue !== undefined) return !ENV_FALSE.has(aliasValue);

	return FEATURE_FLAG_DEFAULTS[key];
}
