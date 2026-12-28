// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { formatCategories } from './renderers/axis';
import { computeDomain, niceCeil, tickCount, ticks } from './scale';

describe('niceCeil', () => {
	it('rounds up to a readable bound', () => {
		expect(niceCeil(224_000)).toBe(250_000);
		expect(niceCeil(207_300 * 1.08)).toBe(250_000);
		expect(niceCeil(3)).toBe(3);
		expect(niceCeil(0)).toBe(1);
	});
});

describe('computeDomain', () => {
	it('starts counts at zero', () => {
		expect(computeDomain([10, 40])).toEqual({ min: 0, max: 50 });
	});

	it('zooms a line whose values sit well above zero', () => {
		expect(computeDomain([108, 150, 231], false, true)).toEqual({ min: 100, max: 250 });
	});

	it('does not zoom data that really starts near zero', () => {
		expect(computeDomain([5, 150, 231], false, true).min).toBe(0);
	});

	it('does not zoom bars or percentages', () => {
		expect(computeDomain([102, 231]).min).toBe(0);
		expect(computeDomain([0.4, 0.5], true, true)).toEqual({ min: 0, max: 1 });
	});
});

describe('ticks', () => {
	it('lands every tick on a round number', () => {
		expect(tickCount(0, 250_000)).toBe(5);
		expect(ticks(100, 250)).toEqual([100, 125, 150, 175, 200, 225, 250]);
		expect(ticks(0, 200)).toEqual([0, 50, 100, 150, 200]);
	});
});

describe('formatCategories', () => {
	it('reads an axis of month starts as months', () => {
		expect(formatCategories(['2013-01-01', '2013-02-01T00:00:00.000', '2013-07'])).toEqual([
			'Jan 2013',
			'Feb 2013',
			'Jul 2013',
		]);
	});

	it('keeps the day of a month start on a daily axis', () => {
		expect(formatCategories(['2026-10-31', '2026-11-01T00:00:00.000', '2026-11-02'])).toEqual([
			'31 Oct 2026',
			'1 Nov 2026',
			'2 Nov 2026',
		]);
	});

	it('shows the time on an hourly axis', () => {
		const hours = [
			'2026-12-18T00:00:00.000',
			'2026-12-18T17:00:00.000',
			'2026-12-18 18:30:00+02:00',
		];
		expect(formatCategories(hours)).toEqual([
			'18 Dec 2026, 00:00',
			'18 Dec 2026, 17:00',
			'18 Dec 2026, 18:30',
		]);
		expect(formatCategories(hours, true)).toEqual(['00:00', '17:00', '18:30']);
		expect(formatCategories(['2026-12-18T23:00:00', '2026-12-19T01:00:00'], true)).toEqual([
			'18 Dec 23:00',
			'19 Dec 01:00',
		]);
	});

	it('leaves everything else alone', () => {
		expect(formatCategories(['Black and orange tape', '2013', '2013-13-01'])).toEqual([
			'Black and orange tape',
			'2013',
			'2013-13-01',
		]);
	});
});
