// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { SsoProviderInput } from '@/types/sso';

/** Only one provider is supported; its id is the providerId segment of the native callback. */
export const SSO_PROVIDER_ID = 'sso';

type ProviderRow = { id: string; issuer: string; oidcConfig: string | null };

/** The slice of a Prisma transaction client this module uses. */
export type SsoTx = {
	ssoProvider: {
		findUnique: (args: {
			where: { providerId: string };
			select: { id: true; issuer: true; oidcConfig: true };
		}) => Promise<ProviderRow | null>;
		update: (args: {
			where: { id: string };
			data: { issuer: string; oidcConfig: string };
		}) => Promise<unknown>;
		create: (args: {
			data: {
				id: string;
				providerId: string;
				issuer: string;
				domain: string;
				oidcConfig: string;
				userId: string;
			};
		}) => Promise<unknown>;
	};
};

export type SsoDb = { $transaction: <T>(fn: (tx: SsoTx) => Promise<T>) => Promise<T> };

const parseConfig = (raw: string | null): Record<string, unknown> => {
	if (!raw) return {};
	try {
		const parsed: unknown = JSON.parse(raw);
		return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : {};
	} catch {
		return {};
	}
};

/**
 * Replace the single SSO provider in one transaction.
 *
 * The row is updated in place and keeps its `providerId`, so the `account`
 * rows that bind users to it are never touched — they are keyed by that id,
 * and Better Auth's `deleteProvider` is what used to cascade them away. A
 * failure rolls back to the previous provider: there is no window with none.
 *
 * Fields this form does not set (mapping, overrideUserInfo, ...) are carried
 * over from the existing config.
 */
export const replaceSsoProvider = (
	db: SsoDb,
	input: SsoProviderInput,
	userId: string,
	newId: () => string = () => crypto.randomUUID(),
): Promise<{ issuerChanged: boolean }> =>
	db.$transaction(async (tx) => {
		const existing = await tx.ssoProvider.findUnique({
			where: { providerId: SSO_PROVIDER_ID },
			select: { id: true, issuer: true, oidcConfig: true },
		});
		const { discovery } = input;
		const oidcConfig = JSON.stringify({
			tokenEndpointAuthentication: 'client_secret_basic',
			overrideUserInfo: false,
			...parseConfig(existing?.oidcConfig ?? null),
			issuer: input.issuer,
			clientId: input.client_id,
			clientSecret: input.client_secret,
			authorizationEndpoint: discovery.authorization_endpoint,
			tokenEndpoint: discovery.token_endpoint,
			userInfoEndpoint: discovery.userinfo_endpoint ?? undefined,
			jwksEndpoint: discovery.jwks_uri ?? undefined,
			discoveryEndpoint: discovery.discovery_endpoint,
			scopes: ['openid', 'profile', 'email'],
			pkce: true,
		});

		if (existing) {
			await tx.ssoProvider.update({
				where: { id: existing.id },
				data: { issuer: input.issuer, oidcConfig },
			});
			return { issuerChanged: existing.issuer !== input.issuer };
		}

		await tx.ssoProvider.create({
			data: {
				id: newId(),
				providerId: SSO_PROVIDER_ID,
				issuer: input.issuer,
				// Domain routing is unused.
				domain: '',
				oidcConfig,
				userId,
			},
		});
		return { issuerChanged: false };
	});
