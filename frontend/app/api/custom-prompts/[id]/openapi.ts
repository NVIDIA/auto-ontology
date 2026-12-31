// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { z } from 'zod';
import { errorSchema, promptDatabaseSchema, promptSchema } from '@/lib/openapiSchemas';
import type { OpenApiRoute } from '@/types/openapi';

const pathParams = z.object({
	id: z.string().describe('Custom prompt id.'),
});

export const openapi: OpenApiRoute = {
	get: {
		path: pathParams,
		responses: {
			200: { description: 'The prompt.', schema: promptSchema },
			404: { description: 'No prompt with that id.', schema: errorSchema },
		},
	},
	patch: {
		path: pathParams,
		body: {
			description:
				'`content` and `database` are writable; an omitted field keeps its value and a non-string `content` is ignored. A changed text or scope makes the next semantic compile of every database in scope digest it again, and a database left out of scope drops what it gave.',
			schema: z.object({
				content: z.string().optional(),
				database: promptDatabaseSchema.optional(),
			}),
		},
		responses: {
			200: { description: 'The updated prompt.', schema: promptSchema },
			400: { description: '`database` is neither a string nor null.', schema: errorSchema },
			404: { description: 'No prompt with that id.', schema: errorSchema },
			409: {
				description:
					'Other saves kept changing the prompt between this save’s read and write.',
				schema: errorSchema,
			},
		},
	},
	delete: {
		path: pathParams,
		responses: {
			204: { description: 'Deleted, or already gone. No body.' },
		},
	},
};
