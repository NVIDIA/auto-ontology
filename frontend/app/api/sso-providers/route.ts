// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NextResponse } from 'next/server';
import { getPrisma } from '@/lib/prisma';
import { z } from 'zod';
import { withPermission, withPublic } from '@/auth/with-auth';
import { replaceSsoProvider } from '@/lib/sso/replace-provider';

const httpsUrl = z.url().refine((value) => value.startsWith('https://'), 'Must use https.');

const replaceBody = z.object({
	issuer: httpsUrl,
	client_id: z.string().min(1),
	client_secret: z.string().min(1),
	discovery: z.object({
		issuer: z.string(),
		authorization_endpoint: httpsUrl,
		token_endpoint: httpsUrl,
		userinfo_endpoint: httpsUrl.nullable(),
		jwks_uri: httpsUrl.nullable(),
		discovery_endpoint: httpsUrl,
	}),
});

/**
 * Public list of registered SSO providers, carrying no secrets.
 *
 * The login page reads it to decide whether to show the "Sign in with SSO"
 * option, so it has to answer before anyone is authenticated.
 */
export const GET = withPublic(async () => {
	const rows = await getPrisma().ssoProvider.findMany({
		select: { providerId: true, issuer: true, domain: true },
	});
	// `providerId` is Better Auth's column name; the API publishes snake_case.
	const providers = rows.map(({ providerId, issuer, domain }) => ({
		provider_id: providerId,
		issuer,
		domain,
	}));
	return NextResponse.json({ providers });
});

/**
 * Set the SSO provider, creating it or replacing the one in place, admin-only.
 *
 * One transaction, and the existing row is updated rather than deleted and
 * re-registered: a failure leaves the previous provider working, and the
 * account links that bind users to it survive. Better Auth's own
 * delete-provider drops those links, and its update-provider refuses to change
 * the client ID or endpoints while any exist.
 */
export const PUT = withPermission({ sso: ['manage'] })(async (req, { user }) => {
	const parsed = replaceBody.safeParse(await req.json().catch(() => null));
	if (!parsed.success) {
		return NextResponse.json({ error: 'Invalid SSO provider settings.' }, { status: 400 });
	}
	try {
		const { issuerChanged } = await replaceSsoProvider(getPrisma(), parsed.data, user.id);
		return NextResponse.json({ provider_id: 'sso', issuer_changed: issuerChanged });
	} catch {
		return NextResponse.json(
			{ error: 'Failed to save the SSO provider. The previous one is unchanged.' },
			{ status: 500 },
		);
	}
});
