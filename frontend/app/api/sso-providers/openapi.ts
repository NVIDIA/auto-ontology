// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { z } from 'zod';
import type { OpenApiRoute } from '@/types/openapi';

export const openapi: OpenApiRoute = {
	get: {
		responses: {
			200: {
				description:
					'Registered SSO providers, secrets excluded — enough for the login page ' +
					'to decide whether to offer "Sign in with SSO".',
				schema: z.object({
					providers: z.array(
						z.object({
							provider_id: z.string(),
							issuer: z.string(),
							domain: z.string(),
						}),
					),
				}),
			},
		},
	},
	put: {
		body: {
			description: 'The provider settings and the endpoints discovered from the issuer.',
			schema: z.object({
				issuer: z.string(),
				client_id: z.string(),
				client_secret: z.string(),
				discovery: z.object({
					issuer: z.string(),
					authorization_endpoint: z.string(),
					token_endpoint: z.string(),
					userinfo_endpoint: z.string().nullable(),
					jwks_uri: z.string().nullable(),
					discovery_endpoint: z.string(),
				}),
			}),
		},
		responses: {
			200: {
				description:
					'The provider was created or replaced in one transaction; existing user links are kept.',
				schema: z.object({ provider_id: z.string(), issuer_changed: z.boolean() }),
			},
			400: { description: 'The settings are invalid.' },
			500: { description: 'The write failed; the previous provider is unchanged.' },
		},
	},
};
