// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, describe, expect, it, vi } from 'vitest';
import { buildGatewayHeaders, deriveGatewayToken, GATEWAY_TOKEN_HEADER } from './gatewayAuth';

afterEach(() => vi.unstubAllEnvs());

describe('gateway token', () => {
	// The same vector is asserted in auto_ontology/infra/tests/test_gateway_auth.py.
	// If one side changes how the token is derived, both tests fail.
	it('matches the backend derivation for a known secret', () => {
		expect(deriveGatewayToken('a-long-test-secret')).toBe(
			'1c25e07888233181080913d6a290a98c88f17ace4cf8b4360fb4a20bf7d88fc1',
		);
	});

	it('is not the secret', () => {
		const token = deriveGatewayToken('a-long-test-secret');
		expect(token).not.toContain('a-long-test-secret');
	});

	it('is sent under the gateway header when the secret is set', () => {
		vi.stubEnv('AUTH_SECRET', 'a-long-test-secret');
		expect(buildGatewayHeaders()).toEqual({
			[GATEWAY_TOKEN_HEADER]: deriveGatewayToken('a-long-test-secret'),
		});
	});

	it('trims only ASCII whitespace from the secret, as the backend does', () => {
		vi.stubEnv('AUTH_SECRET', ' \t secret\r\n');
		expect(buildGatewayHeaders()[GATEWAY_TOKEN_HEADER]).toBe(deriveGatewayToken('secret'));
		// U+FEFF is trimmed by String.prototype.trim() but not by Python's strip().
		vi.stubEnv('AUTH_SECRET', '\ufeffsecret');
		expect(buildGatewayHeaders()[GATEWAY_TOKEN_HEADER]).toBe(
			deriveGatewayToken('\ufeffsecret'),
		);
	});

	it('is omitted, not empty, when there is no secret', () => {
		vi.stubEnv('AUTH_SECRET', '   ');
		expect(buildGatewayHeaders()).toEqual({});
	});
});
