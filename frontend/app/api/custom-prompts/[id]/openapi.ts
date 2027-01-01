// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { z } from 'zod';
import { errorSchema, promptSchema } from '@/lib/openapiSchemas';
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
				'Only `content` is writable; a non-string value is ignored. Changed content makes every database’s next semantic compile digest it again.',
			schema: z.object({ content: z.string().optional() }),
		},
		responses: {
			200: { description: 'The updated prompt.', schema: promptSchema },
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
