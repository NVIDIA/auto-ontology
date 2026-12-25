// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { z } from 'zod';
import type { OpenApiRoute } from '@/types/openapi';

// The handler forwards the parsed body to FastAPI verbatim, so the shape is the
// backend's `ChatRequest`. It is restated here rather than merged from
// `docs/openapi/backend.json` because this hand-rolled streaming proxy also
// enforces conversation permissions before forwarding the body.
export const openapi: OpenApiRoute = {
	post: {
		body: {
			description:
				'SQL plus a formatted answer, streamed as SSE. When the answer has an ' +
				'executed result, the backend also generates and persists a chart (or ' +
				'fallback table) and streams it back on this same connection as its own ' +
				'`charts` event — no follow-up call needed. Reuse one `conversation_id` for ' +
				'follow-up turns; an unknown UUID creates a conversation, while an ID owned ' +
				'by another user returns 404. Omitting `conversation_id` runs the question ' +
				'statelessly, with no history and no chart step.',
			schema: z.object({
				question: z.string().min(1),
				evidence: z.string().nullish(),
				conversation_id: z.string().uuid().nullish(),
				target_db: z.string().nullish(),
				prediction: z.boolean().nullish(),
				deadline_s: z
					.number()
					.gt(0)
					.max(3600)
					.nullish()
					.describe(
						'Seconds the server may spend on this question before it stops the run. ' +
							'Omit it, or send null, for no overall limit.',
					),
			}),
		},
		responses: {
			200: {
				description:
					'Server-sent events; the stream ends with `data: [DONE]`. A run that ' +
					'reaches its `deadline_s` ends with one `error` event and no answer: ' +
					'`{"type": "error", "code": "deadline_exceeded", "message": "Agent failed: ...", ' +
					'"deadline_s": 60}`.',
				contentType: 'text/event-stream',
				schema: z.string(),
			},
			409: {
				description:
					'Relayed from the backend: a run is already in flight for this ' +
					'conversation, or the semantic layer has not been compiled yet.',
				schema: z.object({ detail: z.string() }),
			},
		},
	},
};
