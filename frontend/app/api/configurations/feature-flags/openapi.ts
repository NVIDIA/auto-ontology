// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { z } from 'zod';
import type { OpenApiRoute } from '@/types/openapi';

// Exported so route.ts enforces exactly what this spec advertises, rather than
// the two drifting apart. The key is checked against the registry in the
// handler, since zod here would need the generated key list.
export const featureFlagBody = z.object({
	key: z.string().describe('A key from `auto_ontology/infra/feature_flags.json`.'),
	enabled: z.boolean(),
});

const featureFlagSchema = z.object({ key: z.string(), enabled: z.boolean() });

export const openapi: OpenApiRoute = {
	get: {
		responses: {
			200: {
				description:
					'Every registered flag with its current value: the stored row, else ' +
					'its env var, else the registry default.',
				schema: z.object({ flags: z.array(featureFlagSchema) }),
			},
		},
	},
	put: {
		body: {
			description:
				'`enabled` must be a boolean. Turning `semantic_compilation_enabled` on ' +
				'also triggers a compilation run, as its own route does.',
			schema: featureFlagBody,
		},
		responses: {
			200: { description: 'The stored flag.', schema: featureFlagSchema },
			400: {
				description:
					'Body is not JSON, `key` is not a registered flag, or `enabled` is not a boolean.',
			},
		},
	},
};
