// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { authClient } from '@/auth/auth-client';
import { requests } from '@/api/requests';
import type { SsoDiscovery, SsoProviderInput, SsoReplaceResult } from '@/types/sso';

export type SsoProvider = {
	provider_id: string;
	issuer: string;
	domain: string;
	/** Only on the admin page's server fetch; the public list never carries it. */
	client_id?: string;
};

type DiscoverResult = { discovery: SsoDiscovery; error: null } | { discovery: null; error: string };

export const authApi = {
	/** Public list of configured providers (no secrets). */
	listProviders: async (): Promise<SsoProvider[]> => {
		const res = await fetch('/api/sso-providers').catch(() => null);
		const data = res ? await res.json().catch(() => null) : null;
		return data?.providers ?? [];
	},

	/**
	 * Resolve an issuer's OIDC endpoints via the server-side discovery helper, so
	 * the provider can be registered with `skipDiscovery` (no trustedOrigins
	 * needed for public IdPs). Returns `{ discovery }` or `{ error }`.
	 */
	discover: async (issuer: string): Promise<DiscoverResult> => {
		const res = await fetch(`/api/sso-discovery?issuer=${encodeURIComponent(issuer)}`).catch(
			() => null,
		);
		const body = res ? await res.json().catch(() => null) : null;
		if (!res || !res.ok || !body) {
			return {
				discovery: null,
				error: body?.error ?? 'Could not fetch the provider configuration from the issuer.',
			};
		}
		return { discovery: body as SsoDiscovery, error: null };
	},

	/**
	 * Create or replace the provider in one server-side transaction: a failure
	 * keeps the previous provider, and existing user links survive.
	 */
	replaceProvider: (input: SsoProviderInput) =>
		requests.put<SsoReplaceResult>('/sso-providers', input),

	deleteProvider: (providerId: string) => authClient.sso.deleteProvider({ providerId }),

	/** Email/password sign-in (the local bootstrap-admin fallback). */
	signInWithPassword: (email: string, password: string) =>
		authClient.signIn.email({ email, password }),

	/** Start the OIDC sign-in redirect for a registered provider. */
	signInWithProvider: (providerId: string, callbackURL: string) =>
		authClient.signIn.sso({ providerId, callbackURL }),
};
