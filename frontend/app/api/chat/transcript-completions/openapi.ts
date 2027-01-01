// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

import { z } from 'zod';
import type { OpenApiRoute } from '@/types/openapi';

export const openapi: OpenApiRoute = {
	post: {
		body: {
			description:
				'A one-shot question about the signed-in caller’s readable transcripts. No SQL connector is required.',
			schema: z
				.object({
					question: z.string().min(1),
					conversation_ids: z.array(z.string().trim().min(1)).min(1).max(64),
				})
				.strict(),
		},
	},
};
