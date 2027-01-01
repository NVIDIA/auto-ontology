// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { timeAgo } from './relativeTime';

const NOW = new Date('2026-06-15T12:00:00Z');
const ago = (seconds: number): string => new Date(NOW.getTime() - seconds * 1000).toISOString();

describe('timeAgo', () => {
	it('says Never when nothing was ever saved', () => {
		expect(timeAgo(null, NOW)).toBe('Never');
		expect(timeAgo('not a date', NOW)).toBe('Never');
	});

	it('counts in the largest whole unit', () => {
		expect(timeAgo(ago(30), NOW)).toBe('Just now');
		expect(timeAgo(ago(5 * 60), NOW)).toBe('5 minutes ago');
		expect(timeAgo(ago(3600), NOW)).toBe('1 hour ago');
		expect(timeAgo(ago(23 * 3600), NOW)).toBe('23 hours ago');
		expect(timeAgo(ago(7 * 86400), NOW)).toBe('1 week ago');
		expect(timeAgo(ago(70 * 86400), NOW)).toBe('2 months ago');
		expect(timeAgo(ago(2 * 31536000), NOW)).toBe('2 years ago');
	});
});
