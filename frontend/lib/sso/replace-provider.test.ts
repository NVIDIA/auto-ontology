// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import type { SsoProviderInput } from '@/types/sso';
import { replaceSsoProvider, SSO_PROVIDER_ID, type SsoDb, type SsoTx } from './replace-provider';

type Row = { id: string; providerId: string; issuer: string; oidcConfig: string | null };

/** In-memory stand-in whose `$transaction` rolls back on throw, like Postgres. */
const fakeDb = (rows: Row[], opts: { failOn?: 'update' | 'create' } = {}) => {
	const state = { rows: rows.map((row) => ({ ...row })), accountsTouched: 0 };
	const db: SsoDb = {
		$transaction: async <T>(fn: (tx: SsoTx) => Promise<T>) => {
			const snapshot = state.rows.map((row) => ({ ...row }));
			const tx: SsoTx = {
				ssoProvider: {
					findUnique: async ({ where }) => {
						const row = state.rows.find((r) => r.providerId === where.providerId);
						return row ? { ...row } : null;
					},
					update: async ({ where, data }) => {
						const row = state.rows.find((r) => r.id === where.id)!;
						Object.assign(row, data);
						if (opts.failOn === 'update') throw new Error('write failed');
					},
					create: async ({ data }) => {
						state.rows.push({ ...data });
						if (opts.failOn === 'create') throw new Error('write failed');
					},
				},
			};
			try {
				return await fn(tx);
			} catch (error) {
				state.rows = snapshot;
				throw error;
			}
		},
	};
	return { db, state };
};

const input = (over: Partial<SsoProviderInput> = {}): SsoProviderInput => ({
	issuer: 'https://idp.example.com',
	client_id: 'new-id',
	client_secret: 'new-secret',
	discovery: {
		issuer: 'https://idp.example.com',
		authorization_endpoint: 'https://idp.example.com/auth',
		token_endpoint: 'https://idp.example.com/token',
		userinfo_endpoint: null,
		jwks_uri: 'https://idp.example.com/jwks',
		discovery_endpoint: 'https://idp.example.com/.well-known/openid-configuration',
	},
	...over,
});

const existing: Row = {
	id: 'row-1',
	providerId: SSO_PROVIDER_ID,
	issuer: 'https://idp.example.com',
	oidcConfig: JSON.stringify({ clientId: 'old', clientSecret: 'old', mapping: { id: 'sub' } }),
};

describe('replaceSsoProvider', () => {
	it('updates in place: same row id and providerId, so account links survive', async () => {
		const { db, state } = fakeDb([existing]);
		const result = await replaceSsoProvider(db, input(), 'user-1');
		expect(result).toEqual({ issuerChanged: false });
		expect(state.rows).toHaveLength(1);
		expect(state.rows[0].id).toBe('row-1');
		expect(state.rows[0].providerId).toBe(SSO_PROVIDER_ID);
		const config = JSON.parse(state.rows[0].oidcConfig!);
		expect(config).toMatchObject({
			clientId: 'new-id',
			clientSecret: 'new-secret',
			mapping: { id: 'sub' },
			pkce: true,
		});
	});

	it('reports an issuer change', async () => {
		const { db, state } = fakeDb([existing]);
		const result = await replaceSsoProvider(
			db,
			input({ issuer: 'https://other.example.com' }),
			'user-1',
		);
		expect(result.issuerChanged).toBe(true);
		expect(state.rows[0].issuer).toBe('https://other.example.com');
	});

	it('creates the provider when none exists', async () => {
		const { db, state } = fakeDb([]);
		const result = await replaceSsoProvider(db, input(), 'user-1', () => 'fresh-id');
		expect(result).toEqual({ issuerChanged: false });
		expect(state.rows).toEqual([
			expect.objectContaining({ id: 'fresh-id', providerId: SSO_PROVIDER_ID }),
		]);
	});

	it('keeps the previous provider when the write fails midway', async () => {
		const { db, state } = fakeDb([existing], { failOn: 'update' });
		await expect(replaceSsoProvider(db, input(), 'user-1')).rejects.toThrow('write failed');
		expect(state.rows).toEqual([existing]);
	});

	it('leaves no half-written provider when the first create fails', async () => {
		const { db, state } = fakeDb([], { failOn: 'create' });
		await expect(replaceSsoProvider(db, input(), 'user-1')).rejects.toThrow('write failed');
		expect(state.rows).toEqual([]);
	});
});
