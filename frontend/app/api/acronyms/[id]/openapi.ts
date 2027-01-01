// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { z } from 'zod';
import { acronymSchema, errorSchema } from '@/lib/openapiSchemas';
import type { OpenApiRoute } from '@/types/openapi';

const pathParams = z.object({
	id: z.string().describe('Acronym id.'),
});

export const acronymPatchBody = z.object({
	name: z.string().optional().catch(undefined),
	description: z.string().optional().catch(undefined),
});

export const openapi: OpenApiRoute = {
	patch: {
		path: pathParams,
		body: {
			description:
				'Both fields are optional; non-string values are ignored. A changed name or description makes every database’s next semantic compile digest it again.',
			schema: acronymPatchBody,
		},
		responses: {
			200: { description: 'The updated acronym.', schema: acronymSchema },
			400: { description: 'The body is not a JSON object.', schema: errorSchema },
			404: { description: 'No acronym with that id.', schema: errorSchema },
			409: {
				description:
					'Other saves kept changing the acronym between this save’s read and write.',
				schema: errorSchema,
			},
		},
	},
	delete: {
		path: pathParams,
		responses: {
			204: { description: 'Deleted. No body.' },
			// DELETE calls Prisma directly, which raises on a missing row; nothing
			// maps that to a 404, so an unknown id surfaces as a framework 500.
			500: {
				description:
					'The acronym does not exist (the Prisma error is not mapped to a 404).',
			},
		},
	},
};
