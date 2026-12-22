// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import type { Prompt } from '@/api/settings';
import { clearsDigest, promptsAfterFailedCreate } from './customPrompts';

const prompt = (id: string, content: string) => ({ id, content }) as Prompt;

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
	it('clears the digest when the text changed', () => {
		expect(clearsDigest('Paid tiers are High.', 'Paid tiers are High and Highest.')).toBe(true);
	});

	it('keeps the digest when the same text is saved again', () => {
		expect(clearsDigest('Paid tiers are High.', 'Paid tiers are High.')).toBe(false);
	});

	it('clears it when there is no current text', () => {
		expect(clearsDigest(undefined, 'x')).toBe(true);
	});
});
