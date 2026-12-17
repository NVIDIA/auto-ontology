// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
	buildInternalIdentityHeaders,
	INTERNAL_USER_HEADER,
	INTERNAL_USER_SIGNATURE_HEADER,
	signInternalUser,
} from './internalIdentity';

const originalInternalSecret = process.env.AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET;
const originalAuthSecret = process.env.AUTH_SECRET;

beforeEach(() => {
	delete process.env.AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET;
	delete process.env.AUTH_SECRET;
});

afterEach(() => {
	if (originalInternalSecret === undefined) {
		delete process.env.AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET;
	} else {
		process.env.AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET = originalInternalSecret;
	}
	if (originalAuthSecret === undefined) {
		delete process.env.AUTH_SECRET;
	} else {
		process.env.AUTH_SECRET = originalAuthSecret;
	}
});

describe('internalIdentity', () => {
	it('signs with AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET matching Python vectors', () => {
		process.env.AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET = 'super-secret-key';
		process.env.AUTH_SECRET = '';

		expect(buildInternalIdentityHeaders('admin-1')).toEqual({
			[INTERNAL_USER_HEADER]: 'admin-1',
			[INTERNAL_USER_SIGNATURE_HEADER]:
				'a7bf926f1ea579fae9b1a064a434fa7f215df562b64b1039d8f0acd91f49661d',
		});

		process.env.AUTH_SECRET = 'other-auth-secret';
		expect(signInternalUser('user:special/123+é')).toBe(
			'695c45dcb06f575afbd7a09e3c6d08e09902932186b0e98e68e81e4d80914919',
		);
	});

	it('derives a key from AUTH_SECRET when internal secret is unset or empty', () => {
		process.env.AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET = '';
		process.env.AUTH_SECRET = 'better-auth-secret-42';
		expect(signInternalUser('admin-1')).toBe(
			'f128faf46d6a4bf512c2aaf8b6116112dce7bb299c954e45a9b3ff3f0c6757bc',
		);

		delete process.env.AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET;
		expect(signInternalUser('viewer-99')).toBe(
			'c8bc3b44b1b03b0593e713f072a6ce745535ae8ceb471750c637e9def2654c5e',
		);
	});

	it('fails closed when no secret is set or internal secret is blank', () => {
		expect(() => signInternalUser('admin-1')).toThrow();

		process.env.AUTH_SECRET = 'better-auth-secret-42';
		process.env.AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET = '   ';
		expect(() => signInternalUser('admin-1')).toThrow();
	});

	it('rejects blank, padded, or control-character user ids', () => {
		process.env.AUTO_ONTOLOGY_INTERNAL_AUTH_SECRET = 'super-secret-key';

		for (const bad of ['', '   ', ' admin-1', 'admin-1 ', 'admin-1\n', 'admin\x001']) {
			expect(() => signInternalUser(bad)).toThrow();
		}
	});
});
