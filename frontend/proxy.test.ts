// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { unstable_doesMiddlewareMatch as doesProxyMatch } from 'next/experimental/testing/server';
import { describe, expect, it } from 'vitest';
import { config } from './proxy';

const matches = (url: string): boolean => doesProxyMatch({ config, url });

describe('proxy matcher', () => {
	it('leaves the upload route out, so Next does not cut its body off', () => {
		expect(matches('/api/documents')).toBe(false);
		expect(matches('/api/documents?replace=true')).toBe(false);
	});

	it('still runs on every page and on the other API routes', () => {
		for (const url of [
			'/chat',
			'/settings/file-management',
			'/api/documents/1',
			'/api/documents-other',
			'/api/tags',
		])
			expect(matches(url)).toBe(true);
	});
});
