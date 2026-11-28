// SPDX-License-Identifier: Apache-2.0

import { z } from 'zod';
import type { OpenApiRoute } from '@/types/openapi';

export const openapi: OpenApiRoute = {
	get: {
		path: z.object({ asset: z.enum(['logo', 'favicon']) }),
		responses: {
			200: {
				description: 'The uploaded branding image.',
				contentType: 'image/*',
				schema: z.string().meta({ format: 'binary' }),
			},
			404: { description: 'The requested uploaded image does not exist.' },
		},
	},
};
