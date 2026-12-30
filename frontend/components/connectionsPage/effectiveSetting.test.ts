// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { ConnectionType } from '../../enums/connection';
import { effectiveSetting } from './effectiveSetting';

describe('Hologres credential reuse', () => {
	it('treats missing sslmode as require and distinguishes verification changes', () => {
		const mode = (value?: string) =>
			effectiveSetting(ConnectionType.HOLOGRES, 'sslmode', value, 'warehouse.example.com');
		expect(mode()).toBe('require');
		expect(mode('')).toBe(mode('require'));
		expect(mode('verify-full')).not.toBe(mode());
		expect(mode('verify-ca')).not.toBe(mode('verify-full'));
	});
	it('treats a missing port as 80 and distinguishes an explicit override', () => {
		const port = (value?: string) =>
			effectiveSetting(ConnectionType.HOLOGRES, 'port', value, 'warehouse.example.com');
		expect(port()).toBe('80');
		expect(port('')).toBe(port('80'));
		expect(port('8080')).not.toBe(port(''));
	});
});

describe('PrestoDB credential reuse', () => {
	const port = (host: string, value: string) =>
		effectiveSetting(ConnectionType.PRESTO, 'port', value, host);

	it.each([
		['https://presto.example.com/', '443'],
		['HTTPS://presto.example.com', '443'],
		['http://presto.example.com', '80'],
		['HtTp://presto.example.com/', '80'],
		['https://[2001:db8::1]', '443'],
		['[2001:db8::1]', '8080'],
		['presto.example.com:8080', '8080'],
		['https://[2001:db8::1]:9443', '9443'],
		['https://presto.example.com:443', '443'],
		['presto.example.com:08080', '8080'],
	])('uses the effective port when clearing the field for %s', (host, expected) => {
		expect(port(host, '')).toBe(expected);
		expect(port(host, expected)).toBe(expected);
	});

	it('detects a destination change when an override is cleared', () => {
		const host = '[2001:db8::1]:9443';
		expect(port(host, '8080')).not.toBe(port(host, ''));
		expect(port('https://presto.example.com', '8080')).not.toBe(
			port('https://presto.example.com', ''),
		);
	});
});
