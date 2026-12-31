// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { z } from 'zod';
import { errorSchema, promptDatabaseSchema, promptSchema } from '@/lib/openapiSchemas';
import type { OpenApiRoute } from '@/types/openapi';

export const openapi: OpenApiRoute = {
	get: {
		responses: {
			200: {
				description: 'Every custom prompt, in no particular order.',
				schema: z.array(promptSchema),
			},
		},
	},
	post: {
		body: {
			description:
				'An omitted `content` creates an empty prompt; an omitted `database` scopes it to every database.',
			schema: z.object({
				content: z.string().optional(),
				database: promptDatabaseSchema.optional(),
			}),
		},
		responses: {
			201: { description: 'The created prompt.', schema: promptSchema },
			400: { description: '`database` is neither a string nor null.', schema: errorSchema },
		},
	},
};
