// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import type { Prompt } from '@/api/settings';
import {
	clearsDigest,
	isDatabaseField,
	normalizeDatabase,
	promptsAfterFailedCreate,
} from './customPrompts';

const prompt = (id: string, content: string) => ({ id, content, database: null }) as Prompt;

describe('promptsAfterFailedCreate', () => {
	it('adopts the reload when the create committed', () => {
		const current = [prompt('a', 'mine')];
		expect(promptsAfterFailedCreate(current, 'mine')).toBe(current);
	});

	it('keeps the create intent when the reload only holds someone else’s prompt', () => {
		expect(promptsAfterFailedCreate([prompt('b', 'theirs')], 'mine')).toBeNull();
	});

	it('keeps the create intent when the reload is empty', () => {
		expect(promptsAfterFailedCreate([], 'mine')).toBeNull();
	});
});

describe('clearsDigest', () => {
	const high = { content: 'Paid tiers are High.', database: null };

	it('clears the digest when the text changed', () => {
		expect(clearsDigest(high, { ...high, content: 'Paid tiers are High and Highest.' })).toBe(
			true,
		);
	});

	it('keeps the digest when the same text is saved again', () => {
		expect(clearsDigest(high, { ...high })).toBe(false);
	});

	it('clears the digest when the prompt moves to another database', () => {
		expect(clearsDigest(high, { ...high, database: 'gfn' })).toBe(true);
		expect(clearsDigest({ ...high, database: 'gfn' }, high)).toBe(true);
	});
});

describe('database field', () => {
	it('accepts an absent field, null or a name', () => {
		expect([undefined, null, 'gfn'].every(isDatabaseField)).toBe(true);
		expect([1, {}, ['gfn']].some(isDatabaseField)).toBe(false);
	});

	it('stores a blank name as every database', () => {
		expect(normalizeDatabase('  ')).toBeNull();
		expect(normalizeDatabase(null)).toBeNull();
		expect(normalizeDatabase(' gfn ')).toBe('gfn');
	});
});
